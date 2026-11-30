"""Models for YiCellLab: YiCell (Polarity-Instability State Cell) + parameter-matched baselines."""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class YiCell(nn.Module):
    """Four-valued I Ching Polarity-Instability recurrent cell.

    State per channel:
      s in [-1, 1]: Polarity (Yin = -1, Yang = +1)
      u >= 0:       Tension / instability (Young = 0, Old ~ theta)

    Modes:
      - "full":    Full polarity + tension + saturation pressure + sign flip + discharge
      - "no_flip": Replaces (1 - 2*f) with standard forgetting (1 - f)
      - "no_sat":  Fixes intrinsic saturation pressure alpha = 0
    """

    def __init__(self, input_dim: int, hidden_dim: int, mode: str = "full"):
        super().__init__()
        if mode not in ("full", "no_flip", "no_sat"):
            raise ValueError(f"Unknown YiCell mode: {mode}")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mode = mode

        # Single fused linear for [gamma, delta_u, z, s_tilde]
        self.gates = nn.Linear(input_dim + 2 * hidden_dim, 4 * hidden_dim)

        # Learned per-channel physical parameters
        # theta > 0 (init ~ 1.0): flip threshold
        self.theta_raw = nn.Parameter(torch.full((hidden_dim,), 0.37))  # softplus(0.37)+0.1 ~= 1.0
        # beta > 0 (init ~ 3.0): flip sharpness
        self.beta_raw = nn.Parameter(torch.full((hidden_dim,), 2.41))   # softplus(2.41)+0.5 ~= 3.0
        # alpha >= 0 (init ~ 0.15): Wu Ji Bi Fan saturation pressure
        if mode == "no_sat":
            self.register_buffer("alpha_raw", None)
        else:
            self.alpha_raw = nn.Parameter(torch.full((hidden_dim,), -1.82))  # softplus(-1.82) ~= 0.15

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        H = self.hidden_dim
        with torch.no_grad():
            # gamma bias = +1.0 (retain tension by default, analogous to LSTM forget bias)
            self.gates.bias[0:H].fill_(1.0)
            # delta_u bias = -1.5 (low passive input tension unless driven)
            self.gates.bias[H:2 * H].fill_(-1.5)
            # z bias = -0.5 (prefer memory/flip over overwrite unless driven)
            self.gates.bias[2 * H:3 * H].fill_(-0.5)

    def get_physical_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        theta = F.softplus(self.theta_raw) + 0.1
        beta = F.softplus(self.beta_raw) + 0.5
        if self.mode == "no_sat":
            alpha = torch.zeros_like(theta)
        else:
            alpha = F.softplus(self.alpha_raw)
        return theta, beta, alpha

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_traces: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        """Run YiCell over a sequence x: (B, T, input_dim)."""
        B, T, _ = x.shape
        H = self.hidden_dim
        if state is None:
            s = x.new_zeros(B, H)
            u = x.new_zeros(B, H)
        else:
            s, u = state

        theta, beta, alpha = self.get_physical_params()
        two_theta = 2.0 * theta

        # Precompute input projection once across all timesteps for speed
        W = self.gates.weight  # (4H, input_dim + 2H)
        b = self.gates.bias
        W_x = W[:, : self.input_dim]
        W_su = W[:, self.input_dim :]
        x_proj = F.linear(x, W_x, b)  # (B, T, 4H)

        outputs = []
        trace_s = [] if return_traces else None
        trace_u = [] if return_traces else None
        trace_f = [] if return_traces else None

        for t in range(T):
            su = torch.cat([s, u], dim=-1)
            raw = x_proj[:, t, :] + F.linear(su, W_su)
            g_gamma, g_du, g_z, g_s = raw.chunk(4, dim=-1)

            gamma = torch.sigmoid(g_gamma)
            delta_u = torch.sigmoid(g_du)
            z = torch.sigmoid(g_z)
            s_tilde = torch.tanh(g_s)

            # 1. Tension accumulation with smooth soft-cap at 2*theta
            u_raw = gamma * u + alpha * (s * s) + delta_u
            u_pre = two_theta - F.softplus(two_theta - u_raw, beta=5.0)

            # 2. Thresholded flip gate
            f = torch.sigmoid(beta * (u_pre - theta))

            # 3. Polarity update (sign reversal vs ablation)
            if self.mode == "no_flip":
                keep_factor = 1.0 - f
            else:
                keep_factor = 1.0 - 2.0 * f
            s = (1.0 - z) * (keep_factor * s) + z * s_tilde

            # 4. Refractory tension discharge
            u = (1.0 - f) * u_pre

            outputs.append(s)
            if return_traces:
                trace_s.append(s)
                trace_u.append(u)
                trace_f.append(f)

        out = torch.stack(outputs, dim=1)  # (B, T, H)
        traces = None
        if return_traces:
            traces = {
                "s": torch.stack(trace_s, dim=1),
                "u": torch.stack(trace_u, dim=1),
                "f": torch.stack(trace_f, dim=1),
            }
        return out, (s, u), traces


class TaijiCell(nn.Module):
    """YiCell-V2: 2D Taiji SO(2) Phase-Circle Polarity-Instability Cell.

    Fixes V1's 1D zero-crossing dead zone and partial-discharge trap by moving
    polarity from a 1D segment [-1, 1] onto a 2D circle (s, c) rotated by a
    strictly unitary SO(2) matrix R(Delta_phi): norm is preserved (1.000) at
    every angle, including mid-transition (90 deg).

    Modes:
      - "taiji_full":       Thresholded tension u + modular subtractive discharge + SO(2) rotation by pi*f
      - "taiji_continuous": Direct SO(2) phase-circle velocity (signed input + saturation drift alpha*(s^2+c^2))
      - "taiji_norot":      Ablation with same 2D state + tension u + modular discharge, but NO SO(2) rotation
    """

    def __init__(self, input_dim: int, n_pairs: int, mode: str = "taiji_full"):
        super().__init__()
        if mode not in ("taiji_full", "taiji_continuous", "taiji_norot", "taiji_cont_nosat", "taiji_cont_norot"):
            raise ValueError(f"Unknown TaijiCell mode: {mode}")
        self.input_dim = input_dim
        self.n_pairs = n_pairs
        self.hidden_dim = 2 * n_pairs
        self.mode = mode

        if mode in ("taiji_continuous", "taiji_cont_nosat"):
            # Gates: [delta_phi (P), z (P), s_tilde (P), c_tilde (P)] = 4P
            self.gates = nn.Linear(input_dim + 2 * n_pairs, 4 * n_pairs)
            if mode == "taiji_cont_nosat":
                self.register_buffer("alpha_raw", None)
            else:
                self.alpha_raw = nn.Parameter(torch.full((n_pairs,), -1.82))  # softplus ~ 0.15
            self.register_buffer("theta_raw", None)
            self.register_buffer("beta_raw", None)
        elif mode == "taiji_cont_norot":
            # Pure 2D gated control with NO rotation and NO tension buffer: [z (P), s_tilde (P), c_tilde (P)] = 3P
            self.gates = nn.Linear(input_dim + 2 * n_pairs, 3 * n_pairs)
            self.register_buffer("alpha_raw", None)
            self.register_buffer("theta_raw", None)
            self.register_buffer("beta_raw", None)
        else:
            # Gates: [gamma (P), delta_u (P), z (P), s_tilde (P), c_tilde (P)] = 5P
            self.gates = nn.Linear(input_dim + 3 * n_pairs, 5 * n_pairs)
            # theta > 0 (init ~ 1.0)
            self.theta_raw = nn.Parameter(torch.full((n_pairs,), 0.37))   # softplus(0.37)+0.1 ~= 1.0
            # beta > 0 (init ~ 3.0)
            self.beta_raw = nn.Parameter(torch.full((n_pairs,), 2.41))    # softplus(2.41)+0.5 ~= 3.0
            # alpha >= 0 (init ~ 0.15)
            self.alpha_raw = nn.Parameter(torch.full((n_pairs,), -1.82))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        P = self.n_pairs
        with torch.no_grad():
            if self.mode in ("taiji_continuous", "taiji_cont_nosat"):
                # Keep initial rotation angle small near zero so memory starts unitary
                self.gates.weight[0:P].mul_(0.25)
                # z bias = -1.0 (default preserve/rotate over overwrite)
                self.gates.bias[P : 2 * P].fill_(-1.0)
            elif self.mode == "taiji_cont_norot":
                self.gates.bias[0:P].fill_(-1.0)
            else:
                # gamma bias = +1.0 (high default tension retention)
                self.gates.bias[0:P].fill_(1.0)
                # delta_u bias = -0.8 (low passive leak, healthy gradient into theta/alpha/beta)
                self.gates.bias[P : 2 * P].fill_(-0.8)
                # z bias = -1.0 (prefer unitary rotation/memory over overwrite)
                self.gates.bias[2 * P : 3 * P].fill_(-1.0)

    def get_physical_params(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        if self.alpha_raw is None:
            alpha = torch.zeros(self.n_pairs, device=self.gates.weight.device, dtype=self.gates.weight.dtype)
        else:
            alpha = F.softplus(self.alpha_raw)
        if self.mode in ("taiji_continuous", "taiji_cont_nosat", "taiji_cont_norot"):
            return None, None, alpha
        theta = F.softplus(self.theta_raw) + 0.1
        beta = F.softplus(self.beta_raw) + 0.5
        return theta, beta, alpha

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        return_traces: bool = False,
    ):
        B, T, _ = x.shape
        P = self.n_pairs
        if state is None:
            s = x.new_zeros(B, P)
            c = x.new_zeros(B, P)
            u = x.new_zeros(B, P)
        else:
            s, c, u = state

        theta, beta, alpha = self.get_physical_params()
        W = self.gates.weight
        b = self.gates.bias
        W_x = W[:, : self.input_dim]
        W_h = W[:, self.input_dim :]
        x_proj = F.linear(x, W_x, b)

        outputs = []
        trace_s = [] if return_traces else None
        trace_c = [] if return_traces else None
        trace_u = [] if return_traces else None
        trace_f = [] if return_traces else None

        if self.mode in ("taiji_continuous", "taiji_cont_nosat"):
            for t in range(T):
                sc = torch.cat([s, c], dim=-1)
                raw = x_proj[:, t, :] + F.linear(sc, W_h)
                g_phi, g_z, g_s, g_c = raw.chunk(4, dim=-1)

                r2 = s * s + c * c
                dphi = g_phi if self.mode == "taiji_cont_nosat" else (g_phi + alpha * r2)
                cos_p = torch.cos(dphi)
                sin_p = torch.sin(dphi)

                s_rot = cos_p * s - sin_p * c
                c_rot = sin_p * s + cos_p * c

                z = torch.sigmoid(g_z)
                s_tilde = torch.tanh(g_s)
                c_tilde = torch.tanh(g_c)

                s = (1.0 - z) * s_rot + z * s_tilde
                c = (1.0 - z) * c_rot + z * c_tilde

                outputs.append(torch.cat([s, c], dim=-1))
                if return_traces:
                    trace_s.append(s)
                    trace_c.append(c)
                    trace_u.append(r2)
                    trace_f.append(dphi / math.pi)
        elif self.mode == "taiji_cont_norot":
            for t in range(T):
                sc = torch.cat([s, c], dim=-1)
                raw = x_proj[:, t, :] + F.linear(sc, W_h)
                g_z, g_s, g_c = raw.chunk(3, dim=-1)

                z = torch.sigmoid(g_z)
                s_tilde = torch.tanh(g_s)
                c_tilde = torch.tanh(g_c)

                s = (1.0 - z) * s + z * s_tilde
                c = (1.0 - z) * c + z * c_tilde

                outputs.append(torch.cat([s, c], dim=-1))
                if return_traces:
                    trace_s.append(s)
                    trace_c.append(c)
                    trace_u.append(s * s + c * c)
                    trace_f.append(torch.zeros_like(s))
        else:
            three_theta = 3.0 * theta
            for t in range(T):
                scu = torch.cat([s, c, u], dim=-1)
                raw = x_proj[:, t, :] + F.linear(scu, W_h)
                g_gamma, g_du, g_z, g_s, g_c = raw.chunk(5, dim=-1)

                gamma = torch.sigmoid(g_gamma)
                # Linear positive accumulation for large inputs, ~0 passive leak when negative
                delta_u = F.softplus(g_du, beta=5.0)
                r2 = s * s + c * c
                u_raw = gamma * u + alpha * r2 + delta_u
                # Smooth cap at 3*theta (linear well past theta)
                u_pre = three_theta - F.softplus(three_theta - u_raw, beta=5.0)

                f = torch.sigmoid(beta * (u_pre - theta))

                if self.mode == "taiji_norot":
                    s_rot = s
                    c_rot = c
                else:
                    angle = math.pi * f
                    cos_p = torch.cos(angle)
                    sin_p = torch.sin(angle)
                    s_rot = cos_p * s - sin_p * c
                    c_rot = sin_p * s + cos_p * c

                z = torch.sigmoid(g_z)
                s_tilde = torch.tanh(g_s)
                c_tilde = torch.tanh(g_c)

                s = (1.0 - z) * s_rot + z * s_tilde
                c = (1.0 - z) * c_rot + z * c_tilde

                # Modular subtractive discharge: preserves excess overshoot tension!
                u = F.relu(u_pre - f * theta)

                outputs.append(torch.cat([s, c], dim=-1))
                if return_traces:
                    trace_s.append(s)
                    trace_c.append(c)
                    trace_u.append(u)
                    trace_f.append(f)

        out = torch.stack(outputs, dim=1)  # (B, T, 2P)
        traces = None
        if return_traces:
            traces = {
                "s": torch.stack(trace_s, dim=1),
                "c": torch.stack(trace_c, dim=1),
                "u": torch.stack(trace_u, dim=1),
                "f": torch.stack(trace_f, dim=1),
            }
        return out, (s, c, u), traces


class TaijiSeqModel(nn.Module):
    def __init__(self, input_dim: int, n_pairs: int, output_dim: int, mode: str = "taiji_full"):
        super().__init__()
        self.cell = TaijiCell(input_dim, n_pairs, mode=mode)
        self.head = nn.Linear(2 * n_pairs, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        state=None,
        return_traces: bool = False,
    ):
        h, next_state, traces = self.cell(x, state=state, return_traces=return_traces)
        y = self.head(h)
        if return_traces:
            return y, next_state, traces
        return y, next_state


class YiSeqModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, mode: str = "full"):
        super().__init__()
        self.cell = YiCell(input_dim, hidden_dim, mode=mode)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_traces: bool = False,
    ):
        h, next_state, traces = self.cell(x, state=state, return_traces=return_traces)
        y = self.head(h)
        if return_traces:
            return y, next_state, traces
        return y, next_state


class GRUSeqModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None):
        h, next_state = self.rnn(x, state)
        return self.head(h), next_state


class LSTMSeqModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        # Standard forget gate bias = +1.0 for fair baseline
        with torch.no_grad():
            H = hidden_dim
            self.rnn.bias_ih_l0[H:2 * H].fill_(1.0)
            self.rnn.bias_hh_l0[H:2 * H].fill_(0.0)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, state=None):
        h, next_state = self.rnn(x, state)
        return self.head(h), next_state


def _apply_rope(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q, k of shape (B, n_heads, T, head_dim)."""
    _, _, T, D = q.shape
    half = D // 2
    device = q.device
    dtype = q.dtype
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    pos = torch.arange(T, device=device, dtype=dtype)
    angles = torch.outer(pos, inv_freq)  # (T, half)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    def rot(t: torch.Tensor) -> torch.Tensor:
        t1 = t[..., :half]
        t2 = t[..., half : 2 * half]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return rot(q), rot(k)


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, nh, T, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope(q, k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(attn)
        x = x + self.ff(self.ln2(x))
        return x


class TinyTransformerModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        output_dim: int,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: Optional[int] = None,
    ):
        super().__init__()
        ff = d_ff if d_ff is not None else 2 * d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model, n_heads, ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor, state=None):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h)), None


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _match_width(
    builder: Callable[[int], nn.Module],
    target_params: int,
    step: int = 1,
    min_w: int = 8,
    max_w: int = 256,
) -> Tuple[int, int]:
    best_w = min_w
    best_diff = 10**9
    best_n = 0
    for w in range(min_w, max_w + 1, step):
        n = count_params(builder(w))
        diff = abs(n - target_params)
        if diff < best_diff:
            best_diff = diff
            best_w = w
            best_n = n
    return best_w, best_n


def build_model(
    name: str,
    input_dim: int,
    output_dim: int,
    target_params: int = 45000,
) -> Tuple[nn.Module, int]:
    """Construct a model parameter-matched to ~target_params."""
    if name == "GRU":
        w, _ = _match_width(lambda h: GRUSeqModel(input_dim, h, output_dim), target_params)
        m = GRUSeqModel(input_dim, w, output_dim)
    elif name == "LSTM":
        w, _ = _match_width(lambda h: LSTMSeqModel(input_dim, h, output_dim), target_params)
        m = LSTMSeqModel(input_dim, w, output_dim)
    elif name == "TinyTransformer":
        # d_model must be divisible by 2 * n_heads = 8 for RoPE; fine-tune d_ff for exact parity
        best_cfg = (48, 96)
        best_diff = 10**9
        for d in range(24, 96, 8):
            for ff in range(d, 4 * d + 1, 4):
                n = count_params(TinyTransformerModel(input_dim, d, output_dim, n_layers=2, n_heads=4, d_ff=ff))
                diff = abs(n - target_params)
                if diff < best_diff:
                    best_diff = diff
                    best_cfg = (d, ff)
        m = TinyTransformerModel(input_dim, best_cfg[0], output_dim, n_layers=2, n_heads=4, d_ff=best_cfg[1])
    elif name == "YiCell-Full":
        w, _ = _match_width(lambda h: YiSeqModel(input_dim, h, output_dim, mode="full"), target_params)
        m = YiSeqModel(input_dim, w, output_dim, mode="full")
    elif name == "YiCell-NoFlip":
        w, _ = _match_width(lambda h: YiSeqModel(input_dim, h, output_dim, mode="no_flip"), target_params)
        m = YiSeqModel(input_dim, w, output_dim, mode="no_flip")
    elif name == "YiCell-NoSat":
        w, _ = _match_width(lambda h: YiSeqModel(input_dim, h, output_dim, mode="no_sat"), target_params)
        m = YiSeqModel(input_dim, w, output_dim, mode="no_sat")
    elif name == "Taiji-Full":
        w, _ = _match_width(lambda p: TaijiSeqModel(input_dim, p, output_dim, mode="taiji_full"), target_params)
        m = TaijiSeqModel(input_dim, w, output_dim, mode="taiji_full")
    elif name == "Taiji-Continuous":
        w, _ = _match_width(lambda p: TaijiSeqModel(input_dim, p, output_dim, mode="taiji_continuous"), target_params)
        m = TaijiSeqModel(input_dim, w, output_dim, mode="taiji_continuous")
    elif name == "Taiji-Cont-NoSat":
        w, _ = _match_width(lambda p: TaijiSeqModel(input_dim, p, output_dim, mode="taiji_cont_nosat"), target_params)
        m = TaijiSeqModel(input_dim, w, output_dim, mode="taiji_cont_nosat")
    elif name == "Taiji-Cont-NoRot":
        w, _ = _match_width(lambda p: TaijiSeqModel(input_dim, p, output_dim, mode="taiji_cont_norot"), target_params)
        m = TaijiSeqModel(input_dim, w, output_dim, mode="taiji_cont_norot")
    elif name == "Taiji-NoRot":
        w, _ = _match_width(lambda p: TaijiSeqModel(input_dim, p, output_dim, mode="taiji_norot"), target_params)
        m = TaijiSeqModel(input_dim, w, output_dim, mode="taiji_norot")
    else:
        raise ValueError(f"Unknown model name: {name}")
    return m, count_params(m)
