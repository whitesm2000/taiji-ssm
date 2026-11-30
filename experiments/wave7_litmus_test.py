"""Wave 7 Litmus Test: Modern Baselines (LRU & Differential Transformer) + Chunked Phase-Locked Taiji.

Tests the two decisive questions for whether our findings are genuinely novel/publishable:
  1. Modern Baselines:
     - LRU (Orvieto et al. 2023): Complex diagonal Linear Recurrent Unit with exp(-exp(nu)+i*exp(theta))
       and gamma = sqrt(1 - |a|^2) normalization, parallel-scanned on MPS.
     - DiffAttn (Ye et al. 2024/2025): Differential Transformer attention
       (softmax(Q1 K1^T) - lambda * softmax(Q2 K2^T)) V with RMSNorm head scaling.
  2. Speed vs. Phase-Locking Tradeoff:
     - Taiji-Chunked (C=16): Exact parallel SO(2) scan inside 16-step chunks + nonlinear closed-loop
       phase-locking feedback (including Wu Ji Bi Fan alpha * r^2) at chunk boundaries.

Benchmarks (1-to-1 comparable with Waves 1-6, exact same fixed eval sets & param budgets):
  - Task B (Threshold Reversal 4x OOD T=256, ~45K params, 3 seeds)
  - UCI HAR Real Human Walking 32-Step Closed-Loop IMU Rollout (~45K params, 3 seeds)
  - Single-Epoch enwik8 (~800K params, 2 seeds, T=128 ID & T=512 OOD, MPS GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hybrid_lm import CausalAttnBlock, TaijiBlock, effective_rank, load_enwik8_20m
from models import _apply_rope, _match_width, count_params
from stress_tests import sample_lm_batch
from taiji_ssm import complex_so2_parallel_scan
from tasks import TASK_SPECS, sample_batch
from train_eval import compute_loss, evaluate_task, make_fixed_eval_sets, set_seed
from wave6_ssm_and_motion import eval_imu_closed_loop, load_uci_har


# ---------- 1. Published Baseline: LRU (Orvieto et al., ICML 2023) ----------

class LRUBlock(nn.Module):
    """Linear Recurrent Unit (Orvieto et al. 2023) in real float32 parallel scan."""

    def __init__(self, d_model: int, state_pairs: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        P = state_pairs if state_pairs is not None else d_model // 2
        self.n_pairs = P
        self.ln = nn.LayerNorm(d_model)

        # Standard LRU ring initialization: r in [0.8, 0.99], theta in [0, pi/4]
        u1 = torch.rand(P)
        r_init = torch.sqrt(u1 * (0.99**2 - 0.80**2) + 0.80**2)
        nu_log = torch.log(-torch.log(r_init))
        theta_log = torch.log(torch.rand(P) * (math.pi / 4.0) + 1e-3)
        self.nu_log = nn.Parameter(nu_log)
        self.theta_log = nn.Parameter(theta_log)
        self.gamma_log = nn.Parameter(torch.log(torch.sqrt(1.0 - r_init**2)))

        # Complex B projection (d -> 2P) + skip D + GLU output mixing (standard LRU block)
        self.B_proj = nn.Linear(d_model, 2 * P)
        self.C_proj = nn.Linear(2 * P, d_model)
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.gate_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        P = self.n_pairs
        h_in = self.ln(x)

        nu = torch.exp(self.nu_log)
        mag = torch.exp(-nu)  # in (0, 1)
        theta = torch.exp(self.theta_log)
        gamma = torch.exp(self.gamma_log)

        ar = (mag * torch.cos(theta)).view(1, 1, P).expand(B, T, P)
        ai = (mag * torch.sin(theta)).view(1, 1, P).expand(B, T, P)

        bu = self.B_proj(h_in)
        br, bi = bu.chunk(2, dim=-1)
        br = br * gamma
        bi = bi * gamma

        if state is not None:
            hr0, hi0 = state
            b0_r = ar[:, 0] * hr0 - ai[:, 0] * hi0 + br[:, 0]
            b0_i = ar[:, 0] * hi0 + ai[:, 0] * hr0 + bi[:, 0]
            if T == 1:
                hr, hi = b0_r.unsqueeze(1), b0_i.unsqueeze(1)
            else:
                br = torch.cat([b0_r.unsqueeze(1), br[:, 1:]], dim=1)
                bi = torch.cat([b0_i.unsqueeze(1), bi[:, 1:]], dim=1)
                hr, hi = complex_so2_parallel_scan(ar, ai, br, bi)
        else:
            hr, hi = complex_so2_parallel_scan(ar, ai, br, bi)

        y = self.C_proj(torch.cat([hr, hi], dim=-1)) + h_in * self.D_skip
        y = y * torch.sigmoid(self.gate_proj(h_in))
        return x + self.drop(y), (hr[:, -1], hi[:, -1])


class LRUSeqModel(nn.Module):
    def __init__(self, input_dim: int, d_model: int, output_dim: int, n_layers: int = 2):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([LRUBlock(d_model, d_model // 2) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor, state=None):
        h = self.in_proj(x)
        next_st = []
        for i, blk in enumerate(self.blocks):
            st_i = None if state is None else state[i]
            h, ns_i = blk(h, state=st_i)
            next_st.append(ns_i)
        return self.head(self.ln_f(h)), next_st


# ---------- 2. Published Baseline: Differential Transformer Block (Ye et al. 2024/2025) ----------

class DiffAttnBlock(nn.Module):
    """Differential Transformer Attention: (softmax(Q1 K1^T) - lambda * softmax(Q2 K2^T)) V."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, layer_idx: int = 0):
        super().__init__()
        assert d_model % (2 * n_heads) == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.half_head_dim = d_model // (2 * n_heads)
        self.head_dim = d_model // n_heads

        self.ln1 = nn.LayerNorm(d_model)
        # Q1, Q2 share d_model; K1, K2 share d_model; V has d_model -> exact same 3*d_model QKV size!
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        # Standard DiffAttn lambda parameterization (Ye et al.)
        lam_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        self.lam_init = lam_init
        self.lam_q1 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
        self.lam_k1 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
        self.lam_q2 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
        self.lam_k2 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
        self.subln = nn.LayerNorm(self.head_dim)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, 2 * self.n_heads, self.half_head_dim).transpose(1, 2)
        k = k.view(B, T, 2 * self.n_heads, self.half_head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k)

        q1, q2 = q[:, : self.n_heads], q[:, self.n_heads :]
        k1, k2 = k[:, : self.n_heads], k[:, self.n_heads :]

        a1 = F.scaled_dot_product_attention(q1, k1, v, is_causal=True)
        a2 = F.scaled_dot_product_attention(q2, k2, v, is_causal=True)

        lam = torch.exp((self.lam_q1 * self.lam_k1).sum()) - torch.exp((self.lam_q2 * self.lam_k2).sum()) + self.lam_init
        attn = (a1 - lam * a2)
        attn = self.subln(attn) * (1.0 - self.lam_init)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)

        x = x + self.proj(attn)
        x = x + self.ff(self.ln2(x))
        return x


# ---------- 3. Chunked Phase-Locked Taiji (Parallel Scan Inside Chunks + Closed-Loop PLL at Boundaries) ----------

class ChunkedTaijiBlock(nn.Module):
    """Semi-parallel Chunked Phase-Locked Taiji SO(2) block.

    - Inside each chunk of size C (default 16): exact O(log C) parallel SO(2) scan on GPU.
    - At each chunk boundary: nonlinear closed-loop Phase-Locked Loop (PLL) feedback from
      (s_prev, c_prev) + Wu Ji Bi Fan saturation term alpha * r^2 injects phase correction
      and write modulation across the chunk, preventing cumulative open-loop phase drift!
    """

    def __init__(
        self,
        d_model: int,
        state_pairs: Optional[int] = None,
        chunk_size: int = 16,
        use_conv: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        P = state_pairs if state_pairs is not None else d_model // 2
        self.n_pairs = P
        self.chunk_size = chunk_size
        self.use_conv = use_conv

        self.ln = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3) if use_conv else None

        # Input projection for [dphi (P), z (P), s_in (P), c_in (P), out_gate (2P)] = 6P
        self.in_proj = nn.Linear(d_model, 6 * P)
        # Closed-loop boundary PLL feedback from chunk-boundary state [s, c] (2P) -> [phi_corr (P), z_corr (P), s_corr (P), c_corr (P)] = 4P
        self.pll_proj = nn.Linear(2 * P, 4 * P)
        # Wu Ji Bi Fan saturation phase correction per pair
        self.alpha_raw = nn.Parameter(torch.full((P,), -2.2))  # softplus ~ 0.10
        self.h0_r = nn.Parameter(torch.full((P,), 0.5))
        self.h0_i = nn.Parameter(torch.zeros(P))

        self.out_proj = nn.Linear(2 * P, d_model)
        self.drop = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        P = self.n_pairs
        with torch.no_grad():
            self.in_proj.weight[0:P].mul_(0.25)
            self.in_proj.bias[0:P].zero_()
            self.in_proj.bias[P : 2 * P].fill_(-1.8)
            self.pll_proj.weight.mul_(0.25)
            self.pll_proj.bias.zero_()

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        B, T, C = x.shape
        P = self.n_pairs
        h = self.ln(x)

        conv_state: Optional[torch.Tensor] = None
        if self.conv is not None:
            if state is not None and state[2] is not None:
                prev_buf = state[2]
                cat = torch.cat([prev_buf, h.transpose(1, 2)], dim=2)
                conv_state = cat[:, :, -3:].detach()
                h = F.silu(F.conv1d(cat, self.conv.weight, self.conv.bias, groups=C).transpose(1, 2))
            else:
                h_t = h.transpose(1, 2)
                if T >= 3:
                    conv_state = h_t[:, :, -3:].detach()
                else:
                    conv_state = torch.cat([h_t.new_zeros(B, C, 3 - T), h_t], dim=2).detach()
                h = F.silu(self.conv(h_t)[:, :, :T].transpose(1, 2))

        proj = self.in_proj(h)  # (B, T, 6P)
        g_phi, g_z, g_s, g_c, g_out = torch.split(proj, [P, P, P, P, 2 * P], dim=-1)

        if state is None:
            hr_prev = self.h0_r.view(1, P).expand(B, P)
            hi_prev = self.h0_i.view(1, P).expand(B, P)
        else:
            hr_prev, hi_prev = state[0], state[1]

        alpha = F.softplus(self.alpha_raw)
        cs = self.chunk_size
        out_r_chunks = []
        out_i_chunks = []

        for start in range(0, T, cs):
            end = min(start + cs, T)
            L = end - start

            # Closed-loop PLL feedback from previous chunk boundary state
            r2 = hr_prev * hr_prev + hi_prev * hi_prev
            pll = self.pll_proj(torch.cat([hr_prev, hi_prev], dim=-1))
            phi_c, z_c, s_c, c_c = pll.chunk(4, dim=-1)

            # Broadcast chunk-level PLL correction smoothly across the chunk
            dphi = g_phi[:, start:end] + (phi_c + alpha * r2).unsqueeze(1)
            z = torch.sigmoid(g_z[:, start:end] + z_c.unsqueeze(1))
            decay = 1.0 - z

            ar = decay * torch.cos(dphi)
            ai = decay * torch.sin(dphi)
            br = z * torch.tanh(g_s[:, start:end] + s_c.unsqueeze(1))
            bi = z * torch.tanh(g_c[:, start:end] + c_c.unsqueeze(1))

            # Inject boundary state into step 0 of chunk
            b0_r = ar[:, 0] * hr_prev - ai[:, 0] * hi_prev + br[:, 0]
            b0_i = ar[:, 0] * hi_prev + ai[:, 0] * hr_prev + bi[:, 0]
            if L == 1:
                hr_c = b0_r.unsqueeze(1)
                hi_c = b0_i.unsqueeze(1)
            else:
                br_in = torch.cat([b0_r.unsqueeze(1), br[:, 1:]], dim=1)
                bi_in = torch.cat([b0_i.unsqueeze(1), bi[:, 1:]], dim=1)
                hr_c, hi_c = complex_so2_parallel_scan(ar, ai, br_in, bi_in)

            out_r_chunks.append(hr_c)
            out_i_chunks.append(hi_c)
            hr_prev = hr_c[:, -1]
            hi_prev = hi_c[:, -1]

        hr = torch.cat(out_r_chunks, dim=1)
        hi = torch.cat(out_i_chunks, dim=1)
        gated = torch.cat([hr, hi], dim=-1) * F.silu(g_out)
        out = x + self.drop(self.out_proj(gated))
        return out, (hr_prev, hi_prev, conv_state)


class ChunkedTaijiSeqModel(nn.Module):
    def __init__(self, input_dim: int, d_model: int, output_dim: int, n_layers: int = 2, chunk_size: int = 16, use_conv: bool = True):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [ChunkedTaijiBlock(d_model, d_model // 2, chunk_size=chunk_size, use_conv=use_conv) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor, state=None):
        h = self.in_proj(x)
        next_st = []
        for i, blk in enumerate(self.blocks):
            st_i = None if state is None else state[i]
            h, ns_i = blk(h, state=st_i)
            next_st.append(ns_i)
        return self.head(self.ln_f(h)), next_st


# ---------- 4. Unified 4-Layer ~800K LM Builder for Wave 7 Litmus ----------

class LitmusLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, schedule: List[str], n_heads: int = 4, d_ff: Optional[int] = None, chunk_size: int = 16):
        super().__init__()
        self.d_model = d_model
        ff = d_ff if d_ff is not None else 2 * d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        blocks = []
        for idx, kind in enumerate(schedule):
            if kind == "lru":
                blocks.append(LRUBlock(d_model, d_model // 2))
            elif kind == "diff":
                blocks.append(DiffAttnBlock(d_model, n_heads, ff, layer_idx=idx))
            elif kind == "ying":
                blocks.append(CausalAttnBlock(d_model, n_heads, ff, ying=True))
            elif kind == "taiji":
                blocks.append(TaijiBlock(d_model, mode="taiji_continuous"))
            elif kind == "chunked":
                blocks.append(ChunkedTaijiBlock(d_model, d_model // 2, chunk_size=chunk_size, use_conv=True))
            else:
                raise ValueError(kind)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, return_layer_states: bool = False):
        h = self.emb(idx)
        states = []
        for blk in self.blocks:
            if isinstance(blk, (LRUBlock, ChunkedTaijiBlock)):
                h, _ = blk(h)
            else:
                h = blk(h)
            if return_layer_states:
                states.append(h)
        logits = self.head(self.ln_f(h))
        if return_layer_states:
            return logits, states
        return logits


def build_litmus_lm(name: str, vocab_size: int = 256, target_params: int = 800000) -> Tuple[LitmusLM, int]:
    schedules = {
        "LRU-4L": ["lru", "lru", "lru", "lru"],
        "Transformer-Diff": ["diff", "diff", "diff", "diff"],
        "TaijiChunked-4L": ["chunked", "chunked", "chunked", "chunked"],
        "Hybrid-TaijiChunked-Ying": ["chunked", "ying", "chunked", "ying"],
        "Hybrid-Taiji-Diff": ["taiji", "diff", "taiji", "diff"],
    }
    sched = schedules[name]
    has_attn = any(k in ("diff", "ying") for k in sched)
    best_cfg, best_diff = (160, 320), 10**9
    if has_attn:
        # d_model divisible by 4 * n_heads = 16 for DiffAttn half-head RoPE
        for d in range(112, 240, 16):
            for ff in range(d, 4 * d + 1, 8):
                n = count_params(LitmusLM(vocab_size, d, sched, n_heads=4, d_ff=ff))
                if abs(n - target_params) < best_diff:
                    best_diff, best_cfg = abs(n - target_params), (d, ff)
        m = LitmusLM(vocab_size, best_cfg[0], sched, n_heads=4, d_ff=best_cfg[1])
    else:
        for d in range(128, 300, 4):
            n = count_params(LitmusLM(vocab_size, d, sched))
            if abs(n - target_params) < best_diff:
                best_diff, best_cfg = abs(n - target_params), (d, 2 * d)
        m = LitmusLM(vocab_size, best_cfg[0], sched)
    return m, count_params(m)


def build_litmus_seq(name: str, input_dim: int, output_dim: int, target_params: int = 45000, use_conv: bool = True) -> Tuple[nn.Module, int]:
    if name == "LRU":
        w, _ = _match_width(lambda d: LRUSeqModel(input_dim, d, output_dim, n_layers=2), target_params, step=2, min_w=16, max_w=220)
        m = LRUSeqModel(input_dim, w, output_dim, n_layers=2)
    elif name == "Taiji-Chunked":
        w, _ = _match_width(lambda d: ChunkedTaijiSeqModel(input_dim, d, output_dim, n_layers=2, chunk_size=8, use_conv=use_conv), target_params, step=2, min_w=16, max_w=180)
        m = ChunkedTaijiSeqModel(input_dim, w, output_dim, n_layers=2, chunk_size=8, use_conv=use_conv)
    else:
        raise ValueError(name)
    return m, count_params(m)


# ---------- Suites ----------

def run_smoke() -> None:
    print("=== Wave 7 Litmus Parameter Parity & MPS Speed ===")
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = torch.randint(0, 256, (48, 128), device=dev)
    y = torch.randint(0, 256, (48, 128), device=dev)
    for name in ["LRU-4L", "Transformer-Diff", "TaijiChunked-4L", "Hybrid-TaijiChunked-Ying", "Hybrid-Taiji-Diff"]:
        m, n = build_litmus_lm(name, 256, 800000)
        run_dev = torch.device("cpu") if name == "Hybrid-Taiji-Diff" else dev
        m = m.to(run_dev)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        xd, yd = x.to(run_dev), y.to(run_dev)
        l = F.cross_entropy(m(xd).reshape(-1, 256), yd.reshape(-1))
        l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if run_dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            l = F.cross_entropy(m(xd).reshape(-1, 256), yd.reshape(-1))
            l.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        if run_dev.type == "mps":
            torch.mps.synchronize()
        ms = (time.perf_counter() - t0) / 10 * 1000
        print(f"  {name:26s} d={m.d_model:3d} p={n:7d} dev={run_dev.type:3s} speed={ms:6.1f} ms/step")

    print("\n--- Seq Model Parity (~45K) ---")
    for name in ["LRU", "Taiji-Chunked"]:
        m_b, nb = build_litmus_seq(name, 2, 2, 45000, use_conv=False)
        m_w, nw = build_litmus_seq(name, 6, 6, 45000, use_conv=True)
        print(f"  {name:16s} TaskB={nb}  UCI_Walk={nw}")


def run_litmus_seq(seeds: List[int]) -> List[Dict[str, Any]]:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    runs = []

    # 1. Task B (threshold_reversal, exact same fixed eval sets as Waves 1-6)
    eval_sets = make_fixed_eval_sets("threshold_reversal", eval_batch=256)
    print(f"\n>>> Litmus 1: Task B (threshold_reversal, 4x OOD T=256) on {dev}")
    for mname in ["LRU", "Taiji-Chunked"]:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_litmus_seq(mname, 2, 2, 45000, use_conv=False)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1200, eta_min=3e-4)
            rng = np.random.default_rng(seed * 997 + 31)
            t0 = time.perf_counter()
            m.train()
            for _ in range(1200):
                x, y, mask = sample_batch("threshold_reversal", 64, 64, rng)
                x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = compute_loss(m(x)[0], y, mask, "bce")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            metrics = evaluate_task(m, "threshold_reversal", eval_sets, dev)
            runs.append({"task": "threshold_reversal", "model": mname, "seed": seed, "params": n_params, "elapsed_s": round(elapsed, 2), "metrics": metrics})
            print(f"  {mname:16s} seed={seed} p={n_params:5d} time={elapsed:5.1f}s | T64={metrics['acc_T64']:.4f} T256={metrics['acc_T256']:.4f} tail256={metrics['tail_acc_T256']:.4f}", flush=True)

    # 2. UCI HAR Real Human Walking 32-Step Closed-Loop IMU Rollout
    X_tr, y_tr, X_te, y_te = load_uci_har()
    walk_tr = X_tr[y_tr < 3][:, :, :6]
    walk_te = X_te[y_te < 3][:, :, :6][:256]
    print(f"\n>>> Litmus 2: UCI HAR Real Walking 32-Step IMU Rollout on {dev}")
    for mname in ["LRU", "Taiji-Chunked"]:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_litmus_seq(mname, 6, 6, 45000, use_conv=True)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 709 + 5)
            t0 = time.perf_counter()
            m.train()
            for _ in range(800):
                idx = rng.integers(0, len(walk_tr), size=64)
                xb = walk_tr[idx].to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(m(xb[:, :-1])[0], xb[:, 1:])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            metrics = eval_imu_closed_loop(m, walk_te.to(dev), warmup=96)
            runs.append({"task": "uci_har_walk_forecast", "model": mname, "seed": seed, "params": n_params, "elapsed_s": round(elapsed, 2), "metrics": metrics})
            print(f"  {mname:16s} seed={seed} p={n_params:5d} time={elapsed:5.1f}s | mse1={metrics['mse_1step']:.4f} mse32={metrics['mse_rollout32']:.4f} cos={metrics['waveform_cos']:.4f}", flush=True)

    return runs


def run_litmus_enwik8(models: List[str], seeds: List[int], steps: int = 1200) -> List[Dict[str, Any]]:
    train_arr, val_arr, vocab_size = load_enwik8_20m()
    val_128 = sample_lm_batch(val_arr, 160, 128, np.random.default_rng(40001))
    val_512 = sample_lm_batch(val_arr, 64, 512, np.random.default_rng(40002))
    runs = []
    print(f"\n>>> Litmus 3: Single-Epoch enwik8 (~800K, 1200 steps) models={models}")
    for name in models:
        dev = torch.device("cpu") if name == "Hybrid-Taiji-Diff" else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        v128_x, v128_y = val_128[0].to(dev), val_128[1].to(dev)
        v512_x, v512_y = val_512[0].to(dev), val_512[1].to(dev)
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_litmus_lm(name, vocab_size, 800000)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 2027 + 7)
            t0 = time.perf_counter()
            m.train()
            last_bpc = 0.0
            for _ in range(steps):
                x, y = sample_lm_batch(train_arr, 48, 128, rng)
                x, y = x.to(dev), y.to(dev)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(x).reshape(-1, vocab_size), y.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step()
                last_bpc = float(loss.item()) / math.log(2)
            if dev.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            m.eval()
            with torch.no_grad():
                logits128, states = m(v128_x, return_layer_states=True)
                l128 = F.cross_entropy(logits128.reshape(-1, vocab_size), v128_y.reshape(-1)).item()
                l512 = F.cross_entropy(m(v512_x).reshape(-1, vocab_size), v512_y.reshape(-1)).item()
                rr = [round(effective_rank(st) / m.d_model, 4) for st in states]
            metrics = {"bpc_T128": l128 / math.log(2), "bpc_T512": l512 / math.log(2), "final_rank_ratio": rr[-1]}
            runs.append({
                "task": "enwik8", "model": name, "seed": seed, "d_model": m.d_model,
                "params": n_params, "device": dev.type, "elapsed_s": round(elapsed, 2),
                "train_bpc": round(last_bpc, 4), "layer_erank_ratios": rr, "metrics": metrics,
            })
            print(f"  {name:26s} seed={seed} d={m.d_model:3d} p={n_params:6d} dev={dev.type:3s} time={elapsed:5.1f}s | BPC128={metrics['bpc_T128']:.4f} BPC512={metrics['bpc_T512']:.4f} ranks={rr}", flush=True)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["smoke", "seq", "enwik8_mps", "enwik8_cpu"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == "smoke":
        run_smoke()
        return
    if args.suite == "seq":
        runs = run_litmus_seq(args.seeds)
    elif args.suite == "enwik8_mps":
        runs = run_litmus_enwik8(["LRU-4L", "Transformer-Diff", "TaijiChunked-4L", "Hybrid-TaijiChunked-Ying"], args.seeds[:2])
    elif args.suite == "enwik8_cpu":
        runs = run_litmus_enwik8(["Hybrid-Taiji-Diff"], args.seeds[:2])
    else:
        raise ValueError(args.suite)

    p = out_dir / f"wave7_{args.suite}.json"
    p.write_text(json.dumps({"suite": args.suite, "runs": runs}, indent=2))
    print(f"\nSaved {p}")


if __name__ == "__main__":
    main()
