"""Taiji-SSM: O(log T) Parallel-Scannable Complex SO(2) State-Space Model.

Replaces TaijiCell's sequential Python timestep loop with an exact Hillis-Steele
associative parallel scan over real-valued 2x2 SO(2) complex dynamics:
    h_t = a_t * h_{t-1} + b_t,   a_t = (1 - z_t) * exp(i * dphi_t)
Implemented strictly in float32 real (cos, sin) arithmetic so it runs natively
on Apple Silicon MPS GPU as well as CPU, while also supporting O(1) recurrent
single-step rollout inference.
"""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def complex_so2_parallel_scan(
    ar: torch.Tensor,
    ai: torch.Tensor,
    br: torch.Tensor,
    bi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact parallel associative scan for h_t = a_t * h_{t-1} + b_t in float32.

    Inputs: ar, ai, br, bi of shape (B, T, P).
    Returns: (hr, hi) of shape (B, T, P), mathematically identical to sequential recurrence.
    """
    T = ar.shape[1]
    if T == 1:
        return br, bi

    cur_ar, cur_ai = ar, ai
    cur_br, cur_bi = br, bi

    offset = 1
    while offset < T:
        a_r_hi = cur_ar[:, offset:, :]
        a_i_hi = cur_ai[:, offset:, :]
        a_r_lo = cur_ar[:, :-offset, :]
        a_i_lo = cur_ai[:, :-offset, :]

        b_r_hi = cur_br[:, offset:, :]
        b_i_hi = cur_bi[:, offset:, :]
        b_r_lo = cur_br[:, :-offset, :]
        b_i_lo = cur_bi[:, :-offset, :]

        # Complex multiplication: a_hi * a_lo
        new_ar_hi = a_r_hi * a_r_lo - a_i_hi * a_i_lo
        new_ai_hi = a_r_hi * a_i_lo + a_i_hi * a_r_lo

        # Complex affine composition: a_hi * b_lo + b_hi
        new_br_hi = a_r_hi * b_r_lo - a_i_hi * b_i_lo + b_r_hi
        new_bi_hi = a_r_hi * b_i_lo + a_i_hi * b_r_lo + b_i_hi

        cur_ar = torch.cat([cur_ar[:, :offset, :], new_ar_hi], dim=1)
        cur_ai = torch.cat([cur_ai[:, :offset, :], new_ai_hi], dim=1)
        cur_br = torch.cat([cur_br[:, :offset, :], new_br_hi], dim=1)
        cur_bi = torch.cat([cur_bi[:, :offset, :], new_bi_hi], dim=1)

        offset <<= 1

    return cur_br, cur_bi


class TaijiSSMBlock(nn.Module):
    """Mamba/LRU-style Gated Parallel-Scan Taiji SO(2) State-Space Block.

    Input/output shape: (B, T, d_model).
    Uses n_pairs = state_pairs complex SO(2) oscillators (2 * state_pairs real dims),
    input-selective phase rotation dphi_t = W_phi(x_t) + omega_0, decay (1 - z_t),
    SwiGLU-style output gating, and residual Pre-LN connection.
    """

    def __init__(
        self,
        d_model: int,
        state_pairs: Optional[int] = None,
        use_conv: bool = True,
        no_rot: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        P = state_pairs if state_pairs is not None else d_model // 2
        self.n_pairs = P
        self.use_conv = use_conv
        self.no_rot = no_rot

        self.ln = nn.LayerNorm(d_model)
        if use_conv:
            # Causal short depthwise conv (k=4, like Mamba) for local n-gram / velocity context
            self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3)
        else:
            self.conv = None

        # Single fused projection for [dphi (P), z (P), s_in (P), c_in (P), out_gate (2P)] = 6P
        self.in_proj = nn.Linear(d_model, 6 * P)
        # Learned base autonomous oscillation frequencies (Wu Ji Bi Fan natural rhythm)
        self.omega0 = nn.Parameter(torch.zeros(P))
        # Learned initial complex state on/near circle so pure phase rotation works from t=0
        self.h0_r = nn.Parameter(torch.full((P,), 0.5))
        self.h0_i = nn.Parameter(torch.zeros(P))

        self.out_proj = nn.Linear(2 * P, d_model)
        self.drop = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        P = self.n_pairs
        with torch.no_grad():
            # Keep initial phase rotation small & z bias negative (prefer unitary memory/rotation)
            self.in_proj.weight[0:P].mul_(0.25)
            self.in_proj.bias[0:P].zero_()
            self.in_proj.bias[P : 2 * P].fill_(-2.0)  # z ~ 0.12 -> high retention (1-z) ~ 0.88

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        """Parallel forward pass (training & full-sequence eval) or O(1) single-step rollout."""
        B, T, C = x.shape
        P = self.n_pairs
        h = self.ln(x)

        conv_state: Optional[torch.Tensor] = None
        if self.conv is not None:
            if state is not None and state[2] is not None:
                # Streaming / rollout mode with cached last 3 inputs
                prev_buf = state[2]  # (B, C, 3)
                cat = torch.cat([prev_buf, h.transpose(1, 2)], dim=2)  # (B, C, 3+T)
                conv_state = cat[:, :, -3:].detach()
                # Depthwise conv without extra padding
                h_conv = F.conv1d(cat, self.conv.weight, self.conv.bias, groups=C)
                h = F.silu(h_conv.transpose(1, 2))
            else:
                h_t = h.transpose(1, 2)  # (B, C, T)
                if T >= 3:
                    conv_state = h_t[:, :, -3:].detach()
                else:
                    pad = h_t.new_zeros(B, C, 3 - T)
                    conv_state = torch.cat([pad, h_t], dim=2).detach()
                h_conv = self.conv(h_t)[:, :, :T]
                h = F.silu(h_conv.transpose(1, 2))

        proj = self.in_proj(h)  # (B, T, 6P)
        g_phi, g_z, g_s, g_c, g_out = torch.split(proj, [P, P, P, P, 2 * P], dim=-1)

        z = torch.sigmoid(g_z)
        decay = 1.0 - z

        if self.no_rot:
            ar = decay
            ai = torch.zeros_like(decay)
        else:
            dphi = g_phi + self.omega0
            ar = decay * torch.cos(dphi)
            ai = decay * torch.sin(dphi)
        br = z * torch.tanh(g_s)
        bi = z * torch.tanh(g_c)

        # Inject initial state h0 into step 0 so parallel scan incorporates initial condition cleanly
        if state is None:
            hr0 = self.h0_r.view(1, P).expand(B, P)
            hi0 = self.h0_i.view(1, P).expand(B, P)
        else:
            hr0, hi0 = state[0], state[1]

        b0_r = ar[:, 0, :] * hr0 - ai[:, 0, :] * hi0 + br[:, 0, :]
        b0_i = ar[:, 0, :] * hi0 + ai[:, 0, :] * hr0 + bi[:, 0, :]
        if T == 1:
            hr = b0_r.unsqueeze(1)
            hi = b0_i.unsqueeze(1)
        else:
            br_init = torch.cat([b0_r.unsqueeze(1), br[:, 1:, :]], dim=1)
            bi_init = torch.cat([b0_i.unsqueeze(1), bi[:, 1:, :]], dim=1)
            hr, hi = complex_so2_parallel_scan(ar, ai, br_init, bi_init)

        sc = torch.cat([hr, hi], dim=-1)  # (B, T, 2P)
        gated = sc * F.silu(g_out)
        out = x + self.drop(self.out_proj(gated))
        next_state = (hr[:, -1, :], hi[:, -1, :], conv_state)
        return out, next_state


class TaijiSSMSeqModel(nn.Module):
    """Multi-layer Taiji-SSM sequence model for regression / classification / OOD benchmarks."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        output_dim: int,
        n_layers: int = 2,
        use_conv: bool = True,
        no_rot: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                TaijiSSMBlock(d_model, state_pairs=d_model // 2, use_conv=use_conv, no_rot=no_rot, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor, state=None):
        h = self.in_proj(x)
        next_states = []
        for i, blk in enumerate(self.blocks):
            st_i = None if state is None else state[i]
            h, ns_i = blk(h, state=st_i)
            next_states.append(ns_i)
        return self.head(self.ln_f(h)), next_states


def verify_and_benchmark() -> None:
    print("=== 1. Exact Mathematical Equivalence: Parallel Scan vs Sequential Loop ===")
    torch.manual_seed(0)
    B, T, P = 4, 128, 32
    dphi = torch.randn(B, T, P) * 0.5
    z = torch.sigmoid(torch.randn(B, T, P) - 1.5)
    ar = (1 - z) * torch.cos(dphi)
    ai = (1 - z) * torch.sin(dphi)
    br = z * torch.tanh(torch.randn(B, T, P))
    bi = z * torch.tanh(torch.randn(B, T, P))

    pr, pi = complex_so2_parallel_scan(ar, ai, br, bi)

    sr_list, si_list = [], []
    hr = torch.zeros(B, P)
    hi = torch.zeros(B, P)
    for t in range(T):
        nhr = ar[:, t] * hr - ai[:, t] * hi + br[:, t]
        nhi = ar[:, t] * hi + ai[:, t] * hr + bi[:, t]
        hr, hi = nhr, nhi
        sr_list.append(hr)
        si_list.append(hi)
    sr = torch.stack(sr_list, dim=1)
    si = torch.stack(si_list, dim=1)

    max_err = max((pr - sr).abs().max().item(), (pi - si).abs().max().item())
    print(f"  Max abs diff (T={T}): {max_err:.2e}  (PASS={max_err < 1e-5})")

    # Also verify streaming single-step rollout matches parallel pass
    blk = TaijiSSMBlock(64, state_pairs=32, use_conv=True)
    x = torch.randn(2, 20, 64)
    y_par, _ = blk(x)
    y_step_list = []
    st = None
    for t in range(20):
        yt, st = blk(x[:, t : t + 1, :], state=st)
        y_step_list.append(yt)
    y_seq = torch.cat(y_step_list, dim=1)
    # After 3-step conv warmup, exact match:
    roll_err = (y_par[:, 4:, :] - y_seq[:, 4:, :]).abs().max().item()
    print(f"  Streaming rollout diff (t>=4): {roll_err:.2e}  (PASS={roll_err < 1e-5})")

    print("\n=== 2. Speed Benchmark at ~800K Params (4 Layers, B=48, T=128) ===")
    import sys
    sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
    from hybrid_lm import build_wave4_model
    from models import count_params

    # Build ~800K 4-layer TaijiSSM LM
    class TaijiSSMLM(nn.Module):
        def __init__(self, vocab_size: int, d_model: int, n_layers: int = 4):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.blocks = nn.ModuleList([TaijiSSMBlock(d_model, d_model // 2) for _ in range(n_layers)])
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, idx):
            h = self.emb(idx)
            for b in self.blocks:
                h, _ = b(h)
            return self.head(self.ln_f(h))

    best_d, best_diff = 128, 10**9
    for d in range(128, 320, 4):
        n = count_params(TaijiSSMLM(256, d, 4))
        if abs(n - 800000) < best_diff:
            best_diff, best_d = abs(n - 800000), d
    ssm_lm = TaijiSSMLM(256, best_d, 4)
    taiji_lm, _ = build_wave4_model("Taiji-4L-ResLN", 256, 800000)
    gru_lm, _ = build_wave4_model("GRU-4L-ResLN", 256, 800000)
    print(f"  TaijiSSM-4L d={best_d} params={count_params(ssm_lm)} | Taiji-4L params={count_params(taiji_lm)} | GRU-4L params={count_params(gru_lm)}")

    idx = torch.randint(0, 256, (48, 128))
    tgt = torch.randint(0, 256, (48, 128))

    for dev_name in ["cpu", "mps"]:
        if dev_name == "mps" and not torch.backends.mps.is_available():
            continue
        dev = torch.device(dev_name)
        for label, mod in [("TaijiSSM-4L", TaijiSSMLM(256, best_d, 4)), ("Taiji-4L-Recurrent", build_wave4_model("Taiji-4L-ResLN", 256, 800000)[0]), ("GRU-4L-ResLN", build_wave4_model("GRU-4L-ResLN", 256, 800000)[0])]:
            mod = mod.to(dev)
            opt = torch.optim.AdamW(mod.parameters(), lr=2e-3)
            xd, yd = idx.to(dev), tgt.to(dev)
            l = F.cross_entropy(mod(xd).reshape(-1, 256), yd.reshape(-1))
            l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            if dev_name == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                l = F.cross_entropy(mod(xd).reshape(-1, 256), yd.reshape(-1))
                l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            if dev_name == "mps":
                torch.mps.synchronize()
            dt = (time.perf_counter() - t0) / 10 * 1000
            print(f"  dev={dev_name:3s} {label:20s}: {dt:6.1f} ms/step")


if __name__ == "__main__":
    verify_and_benchmark()
