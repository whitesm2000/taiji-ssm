"""Wave 3: Surgical Ablations + 3 Hard Stress-Test Benchmarks for Taiji-Continuous.

Benchmarks:
  1. task_b_ablation:
     Exact Task B (threshold_reversal) surgical controls: Taiji-Cont-NoSat (alpha=0) and
     Taiji-Cont-NoRot (same 2P cell without SO(2) rotation), comparable 1-to-1 with V1/V2.
  2. s4_group:
     Non-Abelian S4 permutation group state tracking (24 states; identity + 6 swaps).
     Train T=24, evaluate exact full-permutation accuracy at T=24, T=96 (4x OOD), T=256 (10.7x OOD).
  3. noisy_coupled_motion:
     Coupled two-frequency nonlinear relaxation/posture oscillator with cadence shifts,
     fatigue coupling, and Gaussian sensor noise (sigma=0.03). Evaluate 120-step closed-loop
     autoregressive rollout MSE + fast/slow phase sign accuracy.
  4. char_lm:
     2-layer stacked ~150K-param Character-Level Language Model on Tiny Shakespeare (90/10 split).
     Train T=128, evaluate validation BPC at T=128 (ID) and T=512 (4x OOD).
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

from models import (
    CausalTransformerBlock,
    TaijiCell,
    TinyTransformerModel,
    _match_width,
    build_model,
    count_params,
)
from tasks import sample_threshold_reversal
from train_eval import compute_loss, evaluate_task, make_fixed_eval_sets, set_seed

STRESS_MODELS = [
    "GRU",
    "LSTM",
    "TinyTransformer",
    "Taiji-Continuous",
    "Taiji-Cont-NoSat",
    "Taiji-Cont-NoRot",
]

# ---------- 2-Layer Stacked Character LM Models (~150K Params) ----------

class StackedTaijiLM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, n_pairs: int, mode: str, n_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        in_d = emb_dim
        for _ in range(n_layers):
            self.layers.append(TaijiCell(in_d, n_pairs, mode=mode))
            self.norms.append(nn.LayerNorm(2 * n_pairs))
            in_d = 2 * n_pairs
        self.head = nn.Linear(2 * n_pairs, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        for i, (cell, ln) in enumerate(zip(self.layers, self.norms)):
            out, _, _ = cell(h)
            out = ln(out)
            h = out + h if i > 0 and h.shape == out.shape else out
        return self.head(h)


class StackedRNNLM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, kind: str = "GRU", n_layers: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        cls = nn.GRU if kind == "GRU" else nn.LSTM
        self.rnn = cls(emb_dim, hidden_dim, num_layers=n_layers, batch_first=True)
        if kind == "LSTM":
            with torch.no_grad():
                for l in range(n_layers):
                    b_ih = getattr(self.rnn, f"bias_ih_l{l}")
                    b_hh = getattr(self.rnn, f"bias_hh_l{l}")
                    b_ih[hidden_dim : 2 * hidden_dim].fill_(1.0)
                    b_hh[hidden_dim : 2 * hidden_dim].fill_(0.0)
        self.ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.emb(idx))
        return self.head(self.ln(h))


class StackedTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_ff: int, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([CausalTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


def build_lm_model(name: str, vocab_size: int, target_params: int = 150000) -> Tuple[nn.Module, int]:
    emb_dim = 48
    if name == "GRU":
        w, _ = _match_width(lambda h: StackedRNNLM(vocab_size, emb_dim, h, "GRU"), target_params, min_w=32, max_w=256)
        m = StackedRNNLM(vocab_size, emb_dim, w, "GRU")
    elif name == "LSTM":
        w, _ = _match_width(lambda h: StackedRNNLM(vocab_size, emb_dim, h, "LSTM"), target_params, min_w=32, max_w=256)
        m = StackedRNNLM(vocab_size, emb_dim, w, "LSTM")
    elif name == "TinyTransformer":
        best_cfg, best_diff = (80, 200), 10**9
        for d in range(48, 128, 8):
            for ff in range(d, 4 * d + 1, 8):
                n = count_params(StackedTransformerLM(vocab_size, d, ff, n_layers=2, n_heads=4))
                if abs(n - target_params) < best_diff:
                    best_diff = abs(n - target_params)
                    best_cfg = (d, ff)
        m = StackedTransformerLM(vocab_size, best_cfg[0], best_cfg[1], n_layers=2, n_heads=4)
    elif name == "Taiji-Continuous":
        w, _ = _match_width(lambda p: StackedTaijiLM(vocab_size, emb_dim, p, "taiji_continuous"), target_params, min_w=16, max_w=160)
        m = StackedTaijiLM(vocab_size, emb_dim, w, "taiji_continuous")
    elif name == "Taiji-Cont-NoSat":
        w, _ = _match_width(lambda p: StackedTaijiLM(vocab_size, emb_dim, p, "taiji_cont_nosat"), target_params, min_w=16, max_w=160)
        m = StackedTaijiLM(vocab_size, emb_dim, w, "taiji_cont_nosat")
    elif name == "Taiji-Cont-NoRot":
        w, _ = _match_width(lambda p: StackedTaijiLM(vocab_size, emb_dim, p, "taiji_cont_norot"), target_params, min_w=16, max_w=180)
        m = StackedTaijiLM(vocab_size, emb_dim, w, "taiji_cont_norot")
    else:
        raise ValueError(name)
    return m, count_params(m)


# ---------- Stress Test 1: Non-Abelian S4 Group State Tracking ----------

S4_SWAPS = [
    None,     # 0: identity
    (0, 1),   # 1
    (0, 2),   # 2
    (0, 3),   # 3
    (1, 2),   # 4
    (1, 3),   # 5
    (2, 3),   # 6
]


def sample_s4_group(
    batch_size: int, seq_len: int, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Input: one-hot swap symbol (B, T, 7). Target: 4-slot permutation indices (B, T, 4) in {0..3}."""
    ops = rng.integers(0, len(S4_SWAPS), size=(batch_size, seq_len))
    x = np.zeros((batch_size, seq_len, len(S4_SWAPS)), dtype=np.float32)
    y = np.zeros((batch_size, seq_len, 4), dtype=np.int64)
    perm = np.broadcast_to(np.arange(4, dtype=np.int64), (batch_size, 4)).copy()

    for t in range(seq_len):
        op_t = ops[:, t]
        x[np.arange(batch_size), t, op_t] = 1.0
        for code, sw in enumerate(S4_SWAPS):
            if sw is None:
                continue
            mask = op_t == code
            if np.any(mask):
                a, b = sw
                tmp = perm[mask, a].copy()
                perm[mask, a] = perm[mask, b]
                perm[mask, b] = tmp
        y[:, t, :] = perm

    return torch.from_numpy(x), torch.from_numpy(y)


def run_s4_group(models: List[str], seeds: List[int], steps: int, target_params: int = 60000) -> List[Dict[str, Any]]:
    eval_lens = [24, 96, 256]
    eval_sets = {
        L: sample_s4_group(256, L, np.random.default_rng(20000 + i)) for i, L in enumerate(eval_lens)
    }
    runs = []
    print(f"\n>>> Stress Test 1: s4_group (Non-Abelian S4, 24 states, steps={steps}, params~{target_params})")
    for mname in models:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_model(mname, input_dim=7, output_dim=16, target_params=target_params)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
            rng = np.random.default_rng(seed * 1009 + 11)
            t0 = time.perf_counter()
            m.train()
            last_loss = 0.0
            for _ in range(steps):
                x, y = sample_s4_group(64, 24, rng)
                opt.zero_grad(set_to_none=True)
                logits, _ = m(x)
                B, T, _ = logits.shape
                loss = F.cross_entropy(logits.view(B * T * 4, 4), y.view(B * T * 4))
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                last_loss = float(loss.item())
            elapsed = time.perf_counter() - t0

            m.eval()
            metrics: Dict[str, float] = {}
            with torch.no_grad():
                for L, (ex, ey) in eval_sets.items():
                    logits, _ = m(ex)
                    B, T, _ = logits.shape
                    pred = logits.view(B, T, 4, 4).argmax(dim=-1)
                    exact = (pred == ey).all(dim=-1).float()  # full permutation exact match
                    metrics[f"perm_acc_T{L}"] = exact.mean().item()
                    tail = max(1, L // 4)
                    metrics[f"tail_perm_T{L}"] = exact[:, -tail:].mean().item()

            runs.append({
                "task": "s4_group",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "final_train_loss": round(last_loss, 4),
                "metrics": metrics,
            })
            mstr = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"  {mname:18s} seed={seed} params={n_params:5d} time={elapsed:5.1f}s loss={last_loss:.4f} | {mstr}", flush=True)
    return runs


# ---------- Stress Test 2: Noisy Coupled Multi-Frequency Motion (120-Step Rollout) ----------

def _coupled_motion_rk4(x1, y1, x2, y2, cad, kick, dt: float = 0.07):
    mu = 2.5

    def f(a1, b1, a2, b2):
        # Cadence + fatigue coupling modulates fast oscillation speed
        w = np.clip(0.85 + 0.45 * cad - 0.20 * a2, 0.4, 2.0)
        da1 = w * mu * (a1 - (a1**3) / 3.0 - b1) + 0.30 * a2 + kick
        db1 = w * a1 / mu
        da2 = 0.35 * (b2 - 0.15 * (a2**3)) + 0.25 * a1
        db2 = -0.35 * a2 - 0.15 * b2 + 0.15 * (a1**2 - 0.8)
        return da1, db1, da2, db2

    k1 = f(x1, y1, x2, y2)
    k2 = f(x1 + 0.5*dt*k1[0], y1 + 0.5*dt*k1[1], x2 + 0.5*dt*k1[2], y2 + 0.5*dt*k1[3])
    k3 = f(x1 + 0.5*dt*k2[0], y1 + 0.5*dt*k2[1], x2 + 0.5*dt*k2[2], y2 + 0.5*dt*k2[3])
    k4 = f(x1 + dt*k3[0], y1 + dt*k3[1], x2 + dt*k3[2], y2 + dt*k3[3])
    nx1 = np.clip(x1 + (dt/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]), -4.0, 4.0)
    ny1 = np.clip(y1 + (dt/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]), -4.0, 4.0)
    nx2 = np.clip(x2 + (dt/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2]), -4.0, 4.0)
    ny2 = np.clip(y2 + (dt/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3]), -4.0, 4.0)
    return nx1, ny1, nx2, ny2


def sample_noisy_coupled_motion(
    batch_size: int, seq_len: int, rng: np.random.Generator, obs_noise: float = 0.03
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Input: (B, T, 6) = [noisy x1,y1,x2,y2, cadence_cmd, kick]. Target: clean next [x1,y1,x2,y2]."""
    x1 = rng.uniform(-1.8, 1.8, size=batch_size)
    y1 = rng.uniform(-1.2, 1.2, size=batch_size)
    x2 = rng.uniform(-1.0, 1.0, size=batch_size)
    y2 = rng.uniform(-1.0, 1.0, size=batch_size)
    cad = rng.uniform(0.0, 1.0, size=batch_size)
    z0 = np.zeros(batch_size)
    for _ in range(30):
        x1, y1, x2, y2 = _coupled_motion_rk4(x1, y1, x2, y2, cad, z0)

    inp = np.zeros((batch_size, seq_len, 6), dtype=np.float32)
    tgt = np.zeros((batch_size, seq_len, 4), dtype=np.float32)
    scales = np.array([2.2, 2.0, 1.8, 1.8], dtype=np.float32)

    for t in range(seq_len):
        # Occasional smooth cadence regime change
        chg = rng.random(batch_size) < 0.03
        cad = np.where(chg, rng.uniform(0.0, 1.0, size=batch_size), cad)
        has_kick = rng.random(batch_size) < 0.04
        kick = np.where(has_kick, rng.uniform(-2.0, 2.0, size=batch_size), 0.0)
        nx1, ny1, nx2, ny2 = _coupled_motion_rk4(x1, y1, x2, y2, cad, kick)

        cur_clean = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32) / scales
        nxt_clean = np.stack([nx1, ny1, nx2, ny2], axis=-1).astype(np.float32) / scales
        noisy = cur_clean + rng.normal(0.0, obs_noise, size=cur_clean.shape).astype(np.float32)

        inp[:, t, :4] = noisy
        inp[:, t, 4] = cad.astype(np.float32)
        inp[:, t, 5] = (kick / 2.0).astype(np.float32)
        tgt[:, t, :] = nxt_clean
        x1, y1, x2, y2 = nx1, ny1, nx2, ny2

    return torch.from_numpy(inp), torch.from_numpy(tgt)


@torch.no_grad()
def eval_coupled_motion_rollout(model: nn.Module, x: torch.Tensor, y: torch.Tensor, warmup: int = 30) -> Dict[str, float]:
    model.eval()
    B, T, _ = x.shape
    roll_steps = T - warmup
    pred_tf, _ = model(x)
    mse_1 = F.mse_loss(pred_tf[:, warmup:, :], y[:, warmup:, :]).item()

    preds = []
    if isinstance(model, TinyTransformerModel):
        buf = x[:, :warmup, :].clone()
        out, _ = model(buf)
        cur = out[:, -1, :]
        for step in range(roll_steps):
            ti = warmup + step
            nxt_in = torch.cat([cur, x[:, ti, 4:6]], dim=-1).unsqueeze(1)
            buf = torch.cat([buf, nxt_in], dim=1)
            out, _ = model(buf)
            cur = out[:, -1, :]
            preds.append(cur)
    else:
        out_w, state = model(x[:, :warmup, :])
        cur = out_w[:, -1, :]
        for step in range(roll_steps):
            ti = warmup + step
            nxt_in = torch.cat([cur, x[:, ti, 4:6]], dim=-1).unsqueeze(1)
            out_s, state = model(nxt_in, state=state)
            cur = out_s[:, -1, :]
            preds.append(cur)

    pred_r = torch.stack(preds, dim=1).clamp(-10.0, 10.0)
    true_r = y[:, warmup:, :]
    mse_r = F.mse_loss(pred_r, true_r).item()
    fast_phase = ((pred_r[:, :, 0] > 0) == (true_r[:, :, 0] > 0)).float().mean().item()
    slow_phase = ((pred_r[:, :, 2] > 0) == (true_r[:, :, 2] > 0)).float().mean().item()
    return {
        "mse_1step": mse_1,
        "mse_rollout120": mse_r,
        "fast_phase_acc": fast_phase,
        "slow_phase_acc": slow_phase,
    }


def run_noisy_coupled_motion(models: List[str], seeds: List[int], steps: int, target_params: int = 45000) -> List[Dict[str, Any]]:
    # Eval length 150 = 30 noisy warmup + 120-step closed-loop rollout
    eval_x, eval_y = sample_noisy_coupled_motion(128, 150, np.random.default_rng(30000))
    runs = []
    print(f"\n>>> Stress Test 2: noisy_coupled_motion (120-step noisy closed-loop rollout, steps={steps}, params~{target_params})")
    for mname in models:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_model(mname, input_dim=6, output_dim=4, target_params=target_params)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
            rng = np.random.default_rng(seed * 1013 + 29)
            t0 = time.perf_counter()
            m.train()
            last_loss = 0.0
            for _ in range(steps):
                x, y = sample_noisy_coupled_motion(64, 80, rng)
                opt.zero_grad(set_to_none=True)
                pred, _ = m(x)
                loss = F.mse_loss(pred, y)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                last_loss = float(loss.item())
            elapsed = time.perf_counter() - t0
            metrics = eval_coupled_motion_rollout(m, eval_x, eval_y, warmup=30)
            runs.append({
                "task": "noisy_coupled_motion",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "final_train_loss": round(last_loss, 5),
                "metrics": metrics,
            })
            mstr = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"  {mname:18s} seed={seed} params={n_params:5d} time={elapsed:5.1f}s loss={last_loss:.5f} | {mstr}", flush=True)
    return runs


# ---------- Stress Test 3: 2-Layer Character-Level LM (Tiny Shakespeare) ----------

def load_shakespeare(path: str = "data/tinyshakespeare.txt"):
    text = Path(path).read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def sample_lm_batch(arr: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    idx = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
    x = np.stack([arr[i : i + seq_len] for i in idx])
    y = np.stack([arr[i + 1 : i + seq_len + 1] for i in idx])
    return torch.from_numpy(x), torch.from_numpy(y)


def run_char_lm(models: List[str], seeds: List[int], steps: int, target_params: int = 150000) -> List[Dict[str, Any]]:
    train_arr, val_arr, vocab_size = load_shakespeare()
    # Fixed held-out validation chunks at T=128 (ID) and T=512 (4x OOD)
    val_128 = sample_lm_batch(val_arr, 128, 128, np.random.default_rng(40001))
    val_512 = sample_lm_batch(val_arr, 64, 512, np.random.default_rng(40002))
    runs = []
    print(f"\n>>> Stress Test 3: char_lm (Tiny Shakespeare 2-layer, vocab={vocab_size}, steps={steps}, params~{target_params})")
    for mname in models:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_lm_model(mname, vocab_size, target_params=target_params)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
            rng = np.random.default_rng(seed * 1019 + 43)
            t0 = time.perf_counter()
            m.train()
            last_loss = 0.0
            for _ in range(steps):
                x, y = sample_lm_batch(train_arr, 48, 128, rng)
                opt.zero_grad(set_to_none=True)
                logits = m(x)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                last_loss = float(loss.item())
            elapsed = time.perf_counter() - t0

            m.eval()
            with torch.no_grad():
                l128 = F.cross_entropy(m(val_128[0]).reshape(-1, vocab_size), val_128[1].reshape(-1)).item()
                l512 = F.cross_entropy(m(val_512[0]).reshape(-1, vocab_size), val_512[1].reshape(-1)).item()
            metrics = {
                "bpc_T128": l128 / math.log(2),
                "bpc_T512": l512 / math.log(2),
                "ppl_T128": math.exp(l128),
                "ppl_T512": math.exp(l512),
            }
            runs.append({
                "task": "char_lm",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "final_train_bpc": round(last_loss / math.log(2), 4),
                "metrics": metrics,
            })
            mstr = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"  {mname:18s} seed={seed} params={n_params:6d} time={elapsed:5.1f}s train_bpc={last_loss/math.log(2):.3f} | {mstr}", flush=True)
    return runs


# ---------- Surgical Control on Task B (Exact Match to V1/V2) ----------

def run_task_b_ablation(seeds: List[int], steps: int = 1200) -> List[Dict[str, Any]]:
    eval_sets = make_fixed_eval_sets("threshold_reversal", eval_batch=256)
    models = ["Taiji-Cont-NoSat", "Taiji-Cont-NoRot"]
    runs = []
    print(f"\n>>> Surgical Control: task_b_ablation (threshold_reversal, steps={steps}, params~45000)")
    for mname in models:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_model(mname, input_dim=2, output_dim=2, target_params=45000)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
            rng = np.random.default_rng(seed * 997 + 1 * 31)  # identical RNG to train_eval.py Task B
            t0 = time.perf_counter()
            m.train()
            last_loss = 0.0
            for _ in range(steps):
                x, y, mask = sample_threshold_reversal(64, 64, rng)
                opt.zero_grad(set_to_none=True)
                logits, _ = m(x)
                loss = compute_loss(logits, y, mask, "bce")
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
                last_loss = float(loss.item())
            elapsed = time.perf_counter() - t0
            metrics = evaluate_task(m, "threshold_reversal", eval_sets, torch.device("cpu"))
            runs.append({
                "task": "threshold_reversal",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "final_train_loss": round(last_loss, 4),
                "metrics": metrics,
            })
            mstr = " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if not k.startswith("loss_"))
            print(f"  {mname:18s} seed={seed} params={n_params:5d} time={elapsed:5.1f}s loss={last_loss:.4f} | {mstr}", flush=True)
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["smoke", "task_b_ablation", "s4_group", "noisy_coupled_motion", "char_lm"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.suite == "smoke":
        print("=== Stress-Test Parameter Parity ===")
        for label, fn in [
            ("s4_group (60K)", lambda m: build_model(m, 7, 16, 60000)[1]),
            ("motion (45K)", lambda m: build_model(m, 6, 4, 45000)[1]),
            ("char_lm (150K)", lambda m: build_lm_model(m, 65, 150000)[1]),
        ]:
            row = [f"{m}:{fn(m)}" for m in STRESS_MODELS]
            print(f"  {label:16s} | " + "  ".join(row))
        # Quick forward/backward check on char_lm + s4_group
        x_s4, y_s4 = sample_s4_group(8, 24, np.random.default_rng(0))
        m_s4, _ = build_model("Taiji-Continuous", 7, 16, 60000)
        l = F.cross_entropy(m_s4(x_s4)[0].view(-1, 4), y_s4.view(-1))
        l.backward()
        print("  s4_group grad ok:", all(torch.isfinite(p.grad).all().item() for p in m_s4.parameters() if p.grad is not None))

        tr, _, vs = load_shakespeare()
        xl, yl = sample_lm_batch(tr, 8, 64, np.random.default_rng(0))
        ml, _ = build_lm_model("Taiji-Continuous", vs, 150000)
        ll = F.cross_entropy(ml(xl).view(-1, vs), yl.view(-1))
        ll.backward()
        print("  char_lm grad ok:", all(torch.isfinite(p.grad).all().item() for p in ml.parameters() if p.grad is not None))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == "task_b_ablation":
        runs = run_task_b_ablation(args.seeds, steps=args.steps)
    elif args.suite == "s4_group":
        runs = run_s4_group(STRESS_MODELS, args.seeds, steps=args.steps)
    elif args.suite == "noisy_coupled_motion":
        runs = run_noisy_coupled_motion(STRESS_MODELS, args.seeds, steps=args.steps)
    elif args.suite == "char_lm":
        runs = run_char_lm(STRESS_MODELS, args.seeds, steps=args.steps)
    else:
        raise ValueError(args.suite)

    out_path = out_dir / f"stress_{args.suite}.json"
    out_path.write_text(json.dumps({"suite": args.suite, "runs": runs}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
