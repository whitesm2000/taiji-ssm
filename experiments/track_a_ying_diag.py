"""Track A Wave 1: Local Diagnostic Litmus Test of Symplectic Dual-Polarity Attention (Ying Attention).

Tests the exact novelty & mechanism of Ying Attention against 2025-2026 baselines:
  1. Std       : Standard RoPE Causal Attention  softmax(+S) V
  2. Diff      : Differential Transformer (Ye et al., ICLR 2025)
                 (softmax(S1) - lambda * softmax(S2)) V + per-head RMSNorm
  3. Cog       : Cog Attention (Lv et al., ICLR 2025, arXiv:2411.07176)
                 sign(S) * softmax(|S|) V  (direct negative attention weights)
  4. Ying-NoJ  : RMSNorm(softmax(+S) V + lambda_h * softmax(-S) V)  [ablates symplectic J]
  5. Ying-J    : RMSNorm(softmax(+S) V + lambda_h * softmax(-S) (J V)) [zero-init lambda + RMSNorm]

Evaluated on BOTH Pure 4-Layer Transformers AND Hybrid-TaijiSSM-4L backbones (100% MPS GPU) across:
  - Task 1: Single-Epoch enwik8 LM (~2.5M params, T=256 ID & T=1024 4x OOD, 3 seeds)
  - Task 2: Controlled Proactive Interference (PI-KV: repeated key overwrites, exact latest accuracy & stale-ghost rate, 3 seeds)
  - Task 3: Multi-Query Associative Recall under Distractors (MQAR, ID T=192 & OOD T=384, 3 seeds)

Kill-or-Scale Gate:
  SCALE to 50M-125M H100 only if Ying-J beats Std, Diff, Cog, AND Ying-NoJ across 3 seeds on
  at least one of {OOD LM, PI-KV, MQAR} without regressing ID perplexity.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hybrid_lm import load_enwik8_20m
from models import _apply_rope, count_params
from stress_tests import sample_lm_batch
from taiji_ssm import TaijiSSMBlock
from train_eval import set_seed


ATTN_VARIANTS = ["Std", "Diff", "Cog", "Ying-NoJ", "Ying-J"]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _symplectic_j(x: torch.Tensor) -> torch.Tensor:
    """90-degree orthogonal symplectic operator J([a, b]) = [-b, a] matching RoPE half-split."""
    half = x.shape[-1] // 2
    a = x[..., :half]
    b = x[..., half : 2 * half]
    return torch.cat([-b, a], dim=-1)


def _cog_attention_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Cog Attention (Lv et al., ICLR 2025): sign(S) * softmax(|S|) V with causal mask.

    Uses exact numerically stable signed-magnitude softmax:
      w_ij = sign(s_ij) * exp(|s_ij| - m_i) / sum_{j<=i} exp(|s_ij| - m_i)
    where s_ij = (q_i . k_j) / sqrt(d_h).
    """
    B, nh, T, hd = q.shape
    scale = 1.0 / math.sqrt(hd)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, nh, T, T)
    causal = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)

    abs_s = scores.abs().masked_fill(causal, float("-inf"))
    # Numerically stable softmax over |S|
    attn_mag = F.softmax(abs_s, dim=-1)
    # Apply sign(S) on valid causal entries (sign(0) -> +1 to avoid dead zeros)
    sgn = torch.where(scores >= 0.0, 1.0, -1.0)
    attn_signed = attn_mag * sgn
    return torch.matmul(attn_signed, v)


class UnifiedAttnBlock(nn.Module):
    """Pre-LN Causal Attention + FFN supporting Std, Diff, Cog, Ying-NoJ, Ying-J."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        variant: str = "Std",
        layer_idx: int = 0,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert variant in ATTN_VARIANTS, f"Unknown variant: {variant}"
        assert d_model % (2 * n_heads) == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.half_head_dim = self.head_dim // 2
        self.variant = variant

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        if variant == "Diff":
            self.lam_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
            self.lam_q1 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
            self.lam_k1 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
            self.lam_q2 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
            self.lam_k2 = nn.Parameter(torch.randn(self.half_head_dim) * 0.1)
            self.subln = RMSNorm(self.head_dim)
        elif variant in ("Ying-NoJ", "Ying-J"):
            # Zero-init residual gate so step 0 matches standard attention cleanly
            self.ying_lambda = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
            self.subln = RMSNorm(self.head_dim)

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, nh, T, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if self.variant == "Std":
            q, k = _apply_rope(q, k)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif self.variant == "Cog":
            q, k = _apply_rope(q, k)
            attn = _cog_attention_causal(q, k, v)
        elif self.variant == "Diff":
            # Split Q and K into two half-head-dim channels, apply RoPE to each
            q1, q2 = q.chunk(2, dim=-1)
            k1, k2 = k.chunk(2, dim=-1)
            q1, k1 = _apply_rope(q1, k1)
            q2, k2 = _apply_rope(q2, k2)
            a1 = F.scaled_dot_product_attention(q1, k1, v, is_causal=True)
            a2 = F.scaled_dot_product_attention(q2, k2, v, is_causal=True)
            lam = (
                torch.exp(torch.sum(self.lam_q1 * self.lam_k1))
                - torch.exp(torch.sum(self.lam_q2 * self.lam_k2))
                + self.lam_init
            )
            attn = self.subln(a1 - lam * a2) * (1.0 - self.lam_init)
        elif self.variant == "Ying-NoJ":
            q, k = _apply_rope(q, k)
            a_pos = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a_neg = F.scaled_dot_product_attention(-q, k, v, is_causal=True)
            attn = self.subln(a_pos + self.ying_lambda * a_neg)
        elif self.variant == "Ying-J":
            q, k = _apply_rope(q, k)
            a_pos = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a_neg = F.scaled_dot_product_attention(-q, k, _symplectic_j(v), is_causal=True)
            attn = self.subln(a_pos + self.ying_lambda * a_neg)
        else:
            raise ValueError(self.variant)

        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class TrackAModel(nn.Module):
    """4-layer Pure Transformer or Hybrid-TaijiSSM model with swappable attention variant."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        backbone: str,  # "Pure" or "Hybrid-SSM"
        variant: str,
        n_layers: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.backbone = backbone
        self.variant = variant
        self.emb = nn.Embedding(vocab_size, d_model)
        blocks = []
        attn_idx = 0
        for i in range(n_layers):
            if backbone == "Hybrid-SSM" and (i % 2 == 0):
                blocks.append(TaijiSSMBlock(d_model, state_pairs=d_model // 2, no_rot=False, dropout=dropout))
            else:
                blocks.append(
                    UnifiedAttnBlock(d_model, n_heads, d_ff, variant=variant, layer_idx=attn_idx, dropout=dropout)
                )
                attn_idx += 1
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        for blk in self.blocks:
            if isinstance(blk, TaijiSSMBlock):
                h, _ = blk(h)
            else:
                h = blk(h)
        return self.head(self.ln_f(h))


def build_matched_model(
    vocab_size: int,
    backbone: str,
    variant: str,
    target_params: int,
    n_heads: int = 4,
    n_layers: int = 4,
) -> Tuple[TrackAModel, int]:
    best_cfg = (128, 256)
    best_diff = 10**12
    step = 2 * n_heads
    for d in range(64, 512, step):
        ff = 2 * d
        m = TrackAModel(vocab_size, d, n_heads, ff, backbone, variant, n_layers=n_layers)
        n = count_params(m)
        diff = abs(n - target_params)
        if diff < best_diff:
            best_diff = diff
            best_cfg = (d, ff)
        if n > target_params * 1.4:
            break
    # Fine-tune d_ff around best d_model
    d_best = best_cfg[0]
    for ff in range(max(step, d_best), 4 * d_best + 1, step):
        m = TrackAModel(vocab_size, d_best, n_heads, ff, backbone, variant, n_layers=n_layers)
        n = count_params(m)
        diff = abs(n - target_params)
        if diff < best_diff:
            best_diff = diff
            best_cfg = (d_best, ff)
    model = TrackAModel(vocab_size, best_cfg[0], n_heads, best_cfg[1], backbone, variant, n_layers=n_layers)
    return model, count_params(model)


# ==================== Task 2: Controlled Proactive Interference (PI-KV) ====================
# Vocab layout:
#   0: PAD / noise base (0..15 = distractors)
#   16..31: KEYS (16 keys)
#   32..47: VALUES (16 values)
#   48: QUERY marker token
# Sequence structure:
#   Series of writes [K, V] interleaved with random distractors; each key is written 3-6 times
#   with DIFFERENT values (creating severe proactive interference). At the end: [QUERY, K, ?] -> latest V.

PI_VOCAB = 64
PI_NOISE_LO, PI_NOISE_HI = 0, 16
PI_KEY_LO, PI_KEY_HI = 16, 32
PI_VAL_LO, PI_VAL_HI = 32, 48
PI_QUERY_TOK = 48


def sample_pi_kv_batch(
    batch_size: int,
    seq_len: int,
    n_writes: int,
    n_queries: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[set]]]:
    """Generate PI-KV batch with exact latest-value targets AND stale-value sets for ghost-error tracking."""
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    stale_sets: List[List[set]] = []

    n_keys = PI_KEY_HI - PI_KEY_LO
    n_vals = PI_VAL_HI - PI_VAL_LO
    q_span = 3 * n_queries
    body_len = seq_len - q_span

    for b in range(batch_size):
        seq = rng.integers(PI_NOISE_LO, PI_NOISE_HI, size=seq_len)
        # Pick 8 active keys per sequence so each key gets overwritten ~n_writes/8 times (heavy PI!)
        active_keys = rng.choice(np.arange(PI_KEY_LO, PI_KEY_HI), size=8, replace=False)
        # Place write pairs [K, V] at non-overlapping even positions in body
        avail_pos = np.arange(0, body_len - 2, 2)
        write_pos = np.sort(rng.choice(avail_pos, size=min(n_writes, len(avail_pos)), replace=False))

        history: Dict[int, List[int]] = {int(k): [] for k in active_keys}
        for idx_w, pos in enumerate(write_pos):
            # Ensure every active key gets written multiple times
            k = int(active_keys[idx_w % len(active_keys)]) if idx_w < 2 * len(active_keys) else int(rng.choice(active_keys))
            # Pick a NEW value distinct from the immediately previous value for this key
            prev = history[k][-1] if history[k] else -1
            v = int(rng.integers(PI_VAL_LO, PI_VAL_HI))
            while v == prev:
                v = int(rng.integers(PI_VAL_LO, PI_VAL_HI))
            seq[pos] = k
            seq[pos + 1] = v
            history[k].append(v)

        # Build queries at the tail: [QUERY, K, V_latest] -> predict V_latest at position of K
        q_keys = rng.choice(active_keys, size=n_queries, replace=False)
        b_stale = []
        cursor = body_len
        for qk in q_keys:
            qk_int = int(qk)
            latest_v = history[qk_int][-1]
            stale_v = set(history[qk_int][:-1]) - {latest_v}
            seq[cursor] = PI_QUERY_TOK
            seq[cursor + 1] = qk_int
            seq[cursor + 2] = latest_v
            # Autoregressive target at index cursor+1 predicts seq[cursor+2] = latest_v
            y[b, cursor + 1] = latest_v
            b_stale.append(stale_v)
            cursor += 3
        x[b] = seq
        stale_sets.append(b_stale)

    return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(0), stale_sets


@torch.no_grad()
def eval_pi_kv(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    stale_sets: List[List[set]],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    logits = model(x.to(device))  # (B, T, V)
    preds = logits.argmax(dim=-1).cpu()
    y_cpu = y.cpu()
    mask = y_cpu != -100

    total = int(mask.sum().item())
    correct = int((preds[mask] == y_cpu[mask]).sum().item())

    # Count how many wrong predictions picked a STALE (superseded) value of that exact key
    wrong = 0
    stale_hits = 0
    B = x.shape[0]
    for b in range(B):
        q_indices = torch.where(mask[b])[0].tolist()
        for qi, pos in enumerate(q_indices):
            pred_tok = int(preds[b, pos].item())
            true_tok = int(y_cpu[b, pos].item())
            if pred_tok != true_tok:
                wrong += 1
                if pred_tok in stale_sets[b][qi]:
                    stale_hits += 1

    acc = 100.0 * correct / max(1, total)
    ghost_rate = 100.0 * stale_hits / max(1, total)
    ghost_share = 100.0 * stale_hits / max(1, wrong) if wrong > 0 else 0.0
    return {
        "acc": round(acc, 2),
        "stale_ghost_pct": round(ghost_rate, 2),
        "stale_share_of_errors": round(ghost_share, 2),
    }


# ==================== Task 3: Multi-Query Associative Recall (MQAR) ====================
# 24 unique key-value pairs buried among noise, 8 queries at tail.
MQAR_VOCAB = 96
MQAR_NOISE_LO, MQAR_NOISE_HI = 0, 16
MQAR_KEY_LO, MQAR_KEY_HI = 16, 48   # 32 unique keys
MQAR_VAL_LO, MQAR_VAL_HI = 48, 80   # 32 unique values
MQAR_QUERY_TOK = 80


def sample_mqar_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    n_queries: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    q_span = 3 * n_queries
    body_len = seq_len - q_span

    for b in range(batch_size):
        seq = rng.integers(MQAR_NOISE_LO, MQAR_NOISE_HI, size=seq_len)
        keys = rng.choice(np.arange(MQAR_KEY_LO, MQAR_KEY_HI), size=n_pairs, replace=False)
        vals = rng.integers(MQAR_VAL_LO, MQAR_VAL_HI, size=n_pairs)
        avail_pos = np.arange(0, body_len - 2, 2)
        write_pos = np.sort(rng.choice(avail_pos, size=n_pairs, replace=False))
        kv = {}
        for k, v, pos in zip(keys, vals, write_pos):
            seq[pos] = int(k)
            seq[pos + 1] = int(v)
            kv[int(k)] = int(v)
        q_keys = rng.choice(keys, size=n_queries, replace=False)
        cursor = body_len
        for qk in q_keys:
            qk_int = int(qk)
            seq[cursor] = MQAR_QUERY_TOK
            seq[cursor + 1] = qk_int
            seq[cursor + 2] = kv[qk_int]
            y[b, cursor + 1] = kv[qk_int]
            cursor += 3
        x[b] = seq
    return torch.from_numpy(x), torch.from_numpy(y)


# ==================== Training Loops ====================

def run_pi_and_mqar(
    device: torch.device,
    seeds: List[int],
    steps: int = 700,
    batch_size: int = 64,
    target_params: int = 500_000,
) -> Dict[str, Any]:
    print(f"\n=== Track A: PI-KV & MQAR ({target_params//1000}K params, {steps} steps, seeds={seeds}) ===")
    # Fixed eval sets
    eval_rng = np.random.default_rng(9991)
    pi_id_x, pi_id_y, _, pi_id_stale = sample_pi_kv_batch(256, seq_len=160, n_writes=40, n_queries=8, rng=eval_rng)
    pi_ood_x, pi_ood_y, _, pi_ood_stale = sample_pi_kv_batch(256, seq_len=320, n_writes=80, n_queries=8, rng=eval_rng)
    mq_id_x, mq_id_y = sample_mqar_batch(256, seq_len=160, n_pairs=20, n_queries=8, rng=eval_rng)
    mq_ood_x, mq_ood_y = sample_mqar_batch(256, seq_len=320, n_pairs=28, n_queries=8, rng=eval_rng)

    out: Dict[str, Any] = {"PI-KV": {}, "MQAR": {}}

    for task in ("PI-KV", "MQAR"):
        vocab = PI_VOCAB if task == "PI-KV" else MQAR_VOCAB
        for backbone in ("Pure", "Hybrid-SSM"):
            for variant in ATTN_VARIANTS:
                key = f"{backbone}-{variant}"
                runs = []
                for seed in seeds:
                    set_seed(seed)
                    model, n_params = build_matched_model(vocab, backbone, variant, target_params, n_heads=4, n_layers=4)
                    model = model.to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
                    rng = np.random.default_rng(seed * 313 + (1 if task == "PI-KV" else 2))

                    t0 = time.perf_counter()
                    model.train()
                    for _ in range(steps):
                        if task == "PI-KV":
                            bx, by, _, _ = sample_pi_kv_batch(batch_size, seq_len=160, n_writes=40, n_queries=8, rng=rng)
                        else:
                            bx, by = sample_mqar_batch(batch_size, seq_len=160, n_pairs=20, n_queries=8, rng=rng)
                        bx, by = bx.to(device), by.to(device)
                        opt.zero_grad(set_to_none=True)
                        logits = model(bx)
                        loss = F.cross_entropy(logits.reshape(-1, vocab), by.reshape(-1), ignore_index=-100)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        sched.step()
                    if device.type == "mps":
                        torch.mps.synchronize()
                    dt = time.perf_counter() - t0

                    if task == "PI-KV":
                        res_id = eval_pi_kv(model, pi_id_x, pi_id_y, pi_id_stale, device)
                        res_ood = eval_pi_kv(model, pi_ood_x, pi_ood_y, pi_ood_stale, device)
                        rec = {
                            "seed": seed,
                            "params": n_params,
                            "time_s": round(dt, 2),
                            "id_acc": res_id["acc"],
                            "id_ghost": res_id["stale_ghost_pct"],
                            "ood_acc": res_ood["acc"],
                            "ood_ghost": res_ood["stale_ghost_pct"],
                        }
                    else:
                        model.eval()
                        with torch.no_grad():
                            p_id = model(mq_id_x.to(device)).argmax(dim=-1).cpu()
                            m_id = mq_id_y != -100
                            id_acc = 100.0 * (p_id[m_id] == mq_id_y[m_id]).float().mean().item()
                            p_ood = model(mq_ood_x.to(device)).argmax(dim=-1).cpu()
                            m_ood = mq_ood_y != -100
                            ood_acc = 100.0 * (p_ood[m_ood] == mq_ood_y[m_ood]).float().mean().item()
                        rec = {
                            "seed": seed,
                            "params": n_params,
                            "time_s": round(dt, 2),
                            "id_acc": round(id_acc, 2),
                            "ood_acc": round(ood_acc, 2),
                        }
                    # Record learned ying lambdas if present
                    lams = []
                    for blk in model.blocks:
                        if isinstance(blk, UnifiedAttnBlock) and hasattr(blk, "ying_lambda"):
                            lams.append([round(float(v), 3) for v in blk.ying_lambda.detach().cpu().flatten().tolist()])
                    if lams:
                        rec["ying_lambdas"] = lams
                    runs.append(rec)

                id_mean = float(np.mean([r["id_acc"] for r in runs]))
                id_std = float(np.std([r["id_acc"] for r in runs]))
                ood_mean = float(np.mean([r["ood_acc"] for r in runs]))
                ood_std = float(np.std([r["ood_acc"] for r in runs]))
                summary = {
                    "params": runs[0]["params"],
                    "id_acc_mean": round(id_mean, 2),
                    "id_acc_std": round(id_std, 2),
                    "ood_acc_mean": round(ood_mean, 2),
                    "ood_acc_std": round(ood_std, 2),
                    "runs": runs,
                }
                if task == "PI-KV":
                    summary["id_ghost_mean"] = round(float(np.mean([r["id_ghost"] for r in runs])), 2)
                    summary["ood_ghost_mean"] = round(float(np.mean([r["ood_ghost"] for r in runs])), 2)
                    print(
                        f"  [{task:5s}] {key:20s} params={runs[0]['params']:6d} "
                        f"ID={id_mean:5.2f}±{id_std:4.2f}% (ghost={summary['id_ghost_mean']:4.1f}%) | "
                        f"OOD={ood_mean:5.2f}±{ood_std:4.2f}% (ghost={summary['ood_ghost_mean']:4.1f}%) "
                        f"[{runs[0]['time_s']:.1f}s/seed]"
                    )
                else:
                    print(
                        f"  [{task:5s}] {key:20s} params={runs[0]['params']:6d} "
                        f"ID={id_mean:5.2f}±{id_std:4.2f}% | OOD={ood_mean:5.2f}±{ood_std:4.2f}% "
                        f"[{runs[0]['time_s']:.1f}s/seed]"
                    )
                out[task][key] = summary
    return out


def run_enwik8_scale(
    device: torch.device,
    seeds: List[int],
    steps: int = 800,
    batch_size: int = 32,
    target_params: int = 2_500_000,
) -> Dict[str, Any]:
    print(f"\n=== Track A: Single-Epoch enwik8 ({target_params//1000}K params, T=256->1024, {steps} steps, seeds={seeds}) ===")
    train_arr, val_arr, vocab_size = load_enwik8_20m()
    ev_rng = np.random.default_rng(777)
    val_256 = sample_lm_batch(val_arr, 64, 256, ev_rng)
    val_1024 = sample_lm_batch(val_arr, 16, 1024, ev_rng)
    v256_x, v256_y = val_256[0].to(device), val_256[1].to(device)
    v1024_x, v1024_y = val_1024[0].to(device), val_1024[1].to(device)

    out: Dict[str, Any] = {}
    for backbone in ("Pure", "Hybrid-SSM"):
        for variant in ATTN_VARIANTS:
            key = f"{backbone}-{variant}"
            runs = []
            for seed in seeds:
                set_seed(seed)
                model, n_params = build_matched_model(vocab_size, backbone, variant, target_params, n_heads=4, n_layers=4)
                model = model.to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
                rng = np.random.default_rng(seed * 4099 + 11)

                t0 = time.perf_counter()
                model.train()
                for _ in range(steps):
                    bx, by = sample_lm_batch(train_arr, batch_size, 256, rng)
                    bx, by = bx.to(device), by.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(bx).reshape(-1, vocab_size), by.reshape(-1))
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                if device.type == "mps":
                    torch.mps.synchronize()
                dt = time.perf_counter() - t0

                model.eval()
                with torch.no_grad():
                    bpc_256 = F.cross_entropy(model(v256_x).reshape(-1, vocab_size), v256_y.reshape(-1)).item() / math.log(2)
                    bpc_1024 = F.cross_entropy(model(v1024_x).reshape(-1, vocab_size), v1024_y.reshape(-1)).item() / math.log(2)

                rec = {
                    "seed": seed,
                    "params": n_params,
                    "time_s": round(dt, 2),
                    "bpc_256": round(bpc_256, 4),
                    "bpc_1024": round(bpc_1024, 4),
                }
                lams = []
                for blk in model.blocks:
                    if isinstance(blk, UnifiedAttnBlock) and hasattr(blk, "ying_lambda"):
                        lams.append([round(float(v), 3) for v in blk.ying_lambda.detach().cpu().flatten().tolist()])
                if lams:
                    rec["ying_lambdas"] = lams
                runs.append(rec)

            m256 = float(np.mean([r["bpc_256"] for r in runs]))
            s256 = float(np.std([r["bpc_256"] for r in runs]))
            m1024 = float(np.mean([r["bpc_1024"] for r in runs]))
            s1024 = float(np.std([r["bpc_1024"] for r in runs]))
            out[key] = {
                "params": runs[0]["params"],
                "bpc_256_mean": round(m256, 4),
                "bpc_256_std": round(s256, 4),
                "bpc_1024_mean": round(m1024, 4),
                "bpc_1024_std": round(s1024, 4),
                "runs": runs,
            }
            print(
                f"  [enwik8] {key:20s} params={runs[0]['params']:7d} "
                f"ID(256)={m256:.4f}±{s256:.4f} | OOD(1024)={m1024:.4f}±{s1024:.4f} "
                f"[{runs[0]['time_s']:.1f}s/seed]"
            )
    return out


def plot_results(data: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    colors = {
        "Std": "#64748b",
        "Diff": "#f59e0b",
        "Cog": "#8b5cf6",
        "Ying-NoJ": "#06b6d4",
        "Ying-J": "#ef4444",
    }
    x = np.arange(len(ATTN_VARIANTS))

    for row, backbone in enumerate(["Pure", "Hybrid-SSM"]):
        # Col 0: enwik8 ID vs OOD
        ax = axes[row, 0]
        id_v = [data["enwik8"][f"{backbone}-{v}"]["bpc_256_mean"] for v in ATTN_VARIANTS]
        id_e = [data["enwik8"][f"{backbone}-{v}"]["bpc_256_std"] for v in ATTN_VARIANTS]
        ood_v = [data["enwik8"][f"{backbone}-{v}"]["bpc_1024_mean"] for v in ATTN_VARIANTS]
        ax.bar(x - 0.18, id_v, width=0.35, yerr=id_e, label="ID T=256", color=[colors[v] for v in ATTN_VARIANTS], alpha=0.9, capsize=3)
        ax.bar(x + 0.18, ood_v, width=0.35, label="4x OOD T=1024", color=[colors[v] for v in ATTN_VARIANTS], alpha=0.45, hatch="//")
        ax.set_xticks(x); ax.set_xticklabels(ATTN_VARIANTS, fontsize=9)
        ax.set_ylabel("BPC (lower better)")
        p_m = data["enwik8"][f"{backbone}-Std"]["params"] / 1e6
        ax.set_title(f"{backbone} — enwik8 ({p_m:.1f}M, 3 seeds)")
        ax.set_ylim(bottom=max(1.5, min(id_v) - 0.15))
        if row == 0:
            ax.legend(fontsize=8)

        # Col 1: PI-KV Accuracy (ID & OOD)
        ax = axes[row, 1]
        id_a = [data["PI-KV"][f"{backbone}-{v}"]["id_acc_mean"] for v in ATTN_VARIANTS]
        id_ae = [data["PI-KV"][f"{backbone}-{v}"]["id_acc_std"] for v in ATTN_VARIANTS]
        ood_a = [data["PI-KV"][f"{backbone}-{v}"]["ood_acc_mean"] for v in ATTN_VARIANTS]
        ood_ae = [data["PI-KV"][f"{backbone}-{v}"]["ood_acc_std"] for v in ATTN_VARIANTS]
        ax.bar(x - 0.18, id_a, width=0.35, yerr=id_ae, label="ID T=160", color=[colors[v] for v in ATTN_VARIANTS], alpha=0.9, capsize=3)
        ax.bar(x + 0.18, ood_a, width=0.35, yerr=ood_ae, label="2x OOD T=320", color=[colors[v] for v in ATTN_VARIANTS], alpha=0.45, hatch="//", capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(ATTN_VARIANTS, fontsize=9)
        ax.set_ylabel("Latest-Val Accuracy % (higher better)")
        ax.set_title(f"{backbone} — Proactive Interference (PI-KV)")
        ax.set_ylim(0, 105)
        if row == 0:
            ax.legend(fontsize=8)

        # Col 2: MQAR Accuracy (ID & OOD)
        ax = axes[row, 2]
        id_m = [data["MQAR"][f"{backbone}-{v}"]["id_acc_mean"] for v in ATTN_VARIANTS]
        id_me = [data["MQAR"][f"{backbone}-{v}"]["id_acc_std"] for v in ATTN_VARIANTS]
        ood_m = [data["MQAR"][f"{backbone}-{v}"]["ood_acc_mean"] for v in ATTN_VARIANTS]
        ood_me = [data["MQAR"][f"{backbone}-{v}"]["ood_acc_std"] for v in ATTN_VARIANTS]
        ax.bar(x - 0.18, id_m, width=0.35, yerr=id_me, label="ID T=160", color=[colors[v] for v in ATTN_VARIANTS], alpha=0.9, capsize=3)
        ax.bar(x + 0.18, ood_m, width=0.35, yerr=ood_me, label="2x OOD T=320", color=[colors[v] for v in ATTN_VARIANTS], alpha=0.45, hatch="//", capsize=3)
        ax.set_xticks(x); ax.set_xticklabels(ATTN_VARIANTS, fontsize=9)
        ax.set_ylabel("Recall Accuracy % (higher better)")
        ax.set_title(f"{backbone} — Associative Recall (MQAR)")
        ax.set_ylim(0, 105)
        if row == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Track A Wave 1: Ying Symplectic Attention vs. Std / DiffAttn (ICLR'25) / CogAttn (ICLR'25) / Ying-NoJ", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lm-steps", type=int, default=600)
    ap.add_argument("--synth-steps", type=int, default=600)
    ap.add_argument("--lm-params", type=int, default=2_500_000)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Track A Device: {device}")

    if args.smoke:
        args.seeds = [0]
        args.lm_steps = 15
        args.synth_steps = 15
        args.lm_params = 500_000

    synth_res = run_pi_and_mqar(device, args.seeds, steps=args.synth_steps, batch_size=64, target_params=500_000)
    lm_res = run_enwik8_scale(device, args.seeds, steps=args.lm_steps, batch_size=32, target_params=args.lm_params)

    full = {"PI-KV": synth_res["PI-KV"], "MQAR": synth_res["MQAR"], "enwik8": lm_res}
    res_dir = Path(__file__).parent / "results"
    res_dir.mkdir(exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_json = res_dir / f"track_a_ying_diag{suffix}.json"
    out_png = res_dir / f"track_a_ying_diag{suffix}.png"
    out_json.write_text(json.dumps(full, indent=2))
    plot_results(full, out_png)
    print(f"\nSaved Track A results to {out_json} and {out_png}")


if __name__ == "__main__":
    main()
