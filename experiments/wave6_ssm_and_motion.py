"""Wave 6: Parallel-Scan Taiji-SSM + Real Human Motion Benchmarks (UCI HAR & RepCoach).

Suites:
  1. ssm_ood:
     TaijiSSM vs TaijiSSM-NoRot (real positive-eigenvalue diagonal SSM) on Task A
     (16x OOD Parity T=512) and Task B (4x OOD Threshold Reversal T=256), ~45K params, 3 seeds.
  2. ssm_enwik8:
     TaijiSSM-4L, TaijiSSM-4L-NoRot, and Hybrid-TaijiSSM-Ying on single-epoch enwik8
     (18MB train / 2MB val, ~800K params, 2 seeds, MPS GPU), directly comparable to Wave 5.
  3. uci_har:
     Real 9-axis 50Hz human IMU dataset (UCI HAR, 7352 train / 2947 test, held-out subjects):
     (a) 6-class raw-IMU activity classification;
     (b) 32-step closed-loop cyclical walking IMU forecasting (Walking / Upstairs / Downstairs).
  4. repcoach_squat:
     Real RepCoach goblet-squat 2D pose trajectories (3 clips, 8 core joints = 16 dims):
     train on clips 1 & 2, evaluate 40-frame closed-loop rollout on held-out clip 3.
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

from hybrid_lm import CausalAttnBlock, effective_rank, load_enwik8_20m
from models import TinyTransformerModel, _match_width, build_model, count_params
from stress_tests import sample_lm_batch
from taiji_ssm import TaijiSSMBlock, TaijiSSMSeqModel
from tasks import TASK_SPECS, sample_batch
from train_eval import compute_loss, evaluate_task, make_fixed_eval_sets, set_seed

MOTION_MODELS = [
    "GRU",
    "LSTM",
    "TinyTransformer",
    "Taiji-Continuous",
    "TaijiSSM",
    "TaijiSSM-NoRot",
]


def build_any_seq_model(
    name: str,
    input_dim: int,
    output_dim: int,
    target_params: int = 45000,
    use_conv: bool = True,
) -> Tuple[nn.Module, int]:
    if name in ("TaijiSSM", "TaijiSSM-NoRot"):
        no_rot = name == "TaijiSSM-NoRot"
        w, _ = _match_width(
            lambda d: TaijiSSMSeqModel(input_dim, d, output_dim, n_layers=2, use_conv=use_conv, no_rot=no_rot),
            target_params,
            step=2,
            min_w=16,
            max_w=192,
        )
        m = TaijiSSMSeqModel(input_dim, w, output_dim, n_layers=2, use_conv=use_conv, no_rot=no_rot)
        return m, count_params(m)
    return build_model(name, input_dim, output_dim, target_params=target_params)


# ---------- Suite 1: TaijiSSM on OOD Tasks A & B ----------

def run_ssm_ood(seeds: List[int], steps: int = 1200, device_str: str = "mps") -> List[Dict[str, Any]]:
    dev = torch.device(device_str if (device_str == "cpu" or torch.backends.mps.is_available()) else "cpu")
    runs = []
    for task_name in ["parity_flipflop", "threshold_reversal"]:
        spec = TASK_SPECS[task_name]
        eval_sets = make_fixed_eval_sets(task_name, eval_batch=256)
        print(f"\n>>> Suite 1 (ssm_ood): {task_name} on {dev}")
        for mname in ["TaijiSSM", "TaijiSSM-NoRot"]:
            for seed in seeds:
                set_seed(seed)
                # Pure point-wise SSM (use_conv=False) to strictly test state tracking
                m, n_params = build_any_seq_model(mname, spec.input_dim, spec.output_dim, 45000, use_conv=False)
                m = m.to(dev)
                opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
                rng = np.random.default_rng(seed * 997 + (0 if task_name == "parity_flipflop" else 31))
                t0 = time.perf_counter()
                m.train()
                last_loss = 0.0
                for _ in range(steps):
                    x, y, mask = sample_batch(task_name, 64, spec.train_len, rng)
                    x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
                    opt.zero_grad(set_to_none=True)
                    logits, _ = m(x)
                    loss = compute_loss(logits, y, mask, spec.loss_type)
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    last_loss = float(loss.item())
                if dev.type == "mps":
                    torch.mps.synchronize()
                elapsed = time.perf_counter() - t0
                metrics = evaluate_task(m, task_name, eval_sets, dev)
                runs.append({
                    "task": task_name,
                    "model": mname,
                    "seed": seed,
                    "params": n_params,
                    "elapsed_s": round(elapsed, 2),
                    "final_train_loss": round(last_loss, 4),
                    "metrics": metrics,
                })
                mstr = " ".join(f"{k}={v:.4f}" for k, v in metrics.items() if not k.startswith("loss_"))
                print(f"  {mname:16s} seed={seed} params={n_params:5d} time={elapsed:5.1f}s | {mstr}", flush=True)
    return runs


# ---------- Suite 2: TaijiSSM & Hybrid-TaijiSSM-Ying on Single-Epoch enwik8 (~800K, MPS) ----------

class UnifiedSSMLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, schedule: List[str], n_heads: int = 4, d_ff: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.schedule = schedule
        ff = d_ff if d_ff is not None else 2 * d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        blocks = []
        for kind in schedule:
            if kind == "ssm":
                blocks.append(TaijiSSMBlock(d_model, state_pairs=d_model // 2, use_conv=True, no_rot=False))
            elif kind == "ssm_norot":
                blocks.append(TaijiSSMBlock(d_model, state_pairs=d_model // 2, use_conv=True, no_rot=True))
            elif kind == "ying":
                blocks.append(CausalAttnBlock(d_model, n_heads, ff, ying=True))
            elif kind == "attn":
                blocks.append(CausalAttnBlock(d_model, n_heads, ff, ying=False))
            else:
                raise ValueError(kind)
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, return_layer_states: bool = False):
        h = self.emb(idx)
        states = []
        for blk in self.blocks:
            if isinstance(blk, TaijiSSMBlock):
                h, _ = blk(h)
            else:
                h = blk(h)
            if return_layer_states:
                states.append(h)
        logits = self.head(self.ln_f(h))
        if return_layer_states:
            return logits, states
        return logits


def build_ssm_lm(name: str, vocab_size: int = 256, target_params: int = 800000) -> Tuple[UnifiedSSMLM, int]:
    schedules = {
        "TaijiSSM-4L": ["ssm", "ssm", "ssm", "ssm"],
        "TaijiSSM-4L-NoRot": ["ssm_norot", "ssm_norot", "ssm_norot", "ssm_norot"],
        "Hybrid-TaijiSSM-Ying": ["ssm", "ying", "ssm", "ying"],
        "Hybrid-TaijiSSM-Attn": ["ssm", "attn", "ssm", "attn"],
    }
    sched = schedules[name]
    has_attn = any(k in ("attn", "ying") for k in sched)
    best_cfg, best_diff = (160, 320), 10**9
    if has_attn:
        for d in range(112, 240, 8):
            for ff in range(d, 4 * d + 1, 8):
                n = count_params(UnifiedSSMLM(vocab_size, d, sched, n_heads=4, d_ff=ff))
                if abs(n - target_params) < best_diff:
                    best_diff, best_cfg = abs(n - target_params), (d, ff)
        m = UnifiedSSMLM(vocab_size, best_cfg[0], sched, n_heads=4, d_ff=best_cfg[1])
    else:
        for d in range(128, 280, 4):
            n = count_params(UnifiedSSMLM(vocab_size, d, sched))
            if abs(n - target_params) < best_diff:
                best_diff, best_cfg = abs(n - target_params), (d, 2 * d)
        m = UnifiedSSMLM(vocab_size, best_cfg[0], sched)
    return m, count_params(m)


def run_ssm_enwik8(seeds: List[int], steps: int = 1200, device_str: str = "mps") -> List[Dict[str, Any]]:
    dev = torch.device(device_str if (device_str == "cpu" or torch.backends.mps.is_available()) else "cpu")
    train_arr, val_arr, vocab_size = load_enwik8_20m()
    val_128 = sample_lm_batch(val_arr, 160, 128, np.random.default_rng(40001))
    val_512 = sample_lm_batch(val_arr, 64, 512, np.random.default_rng(40002))
    v128_x, v128_y = val_128[0].to(dev), val_128[1].to(dev)
    v512_x, v512_y = val_512[0].to(dev), val_512[1].to(dev)

    runs = []
    print(f"\n>>> Suite 2 (ssm_enwik8): Single-Epoch enwik8 (~800K) on {dev}")
    for name in ["TaijiSSM-4L-NoRot", "TaijiSSM-4L", "Hybrid-TaijiSSM-Attn", "Hybrid-TaijiSSM-Ying"]:
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_ssm_lm(name, vocab_size, 800000)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 2027 + 7)  # identical batch stream to Wave 5!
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
                opt.step()
                sched.step()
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
            metrics = {
                "bpc_T128": l128 / math.log(2),
                "bpc_T512": l512 / math.log(2),
                "ppl_T128": math.exp(l128),
                "ppl_T512": math.exp(l512),
                "final_rank_ratio": rr[-1],
            }
            runs.append({
                "task": "enwik8",
                "model": name,
                "seed": seed,
                "d_model": m.d_model,
                "params": n_params,
                "device": dev.type,
                "elapsed_s": round(elapsed, 2),
                "train_bpc": round(last_bpc, 4),
                "layer_erank_ratios": rr,
                "metrics": metrics,
            })
            print(
                f"  {name:22s} seed={seed} d={m.d_model:3d} p={n_params:6d} time={elapsed:5.1f}s "
                f"| train={last_bpc:.3f} BPC128={metrics['bpc_T128']:.4f} BPC512={metrics['bpc_T512']:.4f} ranks={rr}",
                flush=True,
            )
    return runs


# ---------- Suite 3: Real Human Motion — UCI HAR 9-Axis IMU ----------

def load_uci_har(base: str = "data/uci_har/UCI HAR Dataset"):
    signals = [
        "body_acc_x", "body_acc_y", "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z",
    ]
    base_p = Path(base)

    def load_split(split: str):
        arrs = [np.loadtxt(base_p / split / "Inertial Signals" / f"{s}_{split}.txt", dtype=np.float32) for s in signals]
        X = np.stack(arrs, axis=-1)  # (N, 128, 9)
        y = np.loadtxt(base_p / split / f"y_{split}.txt", dtype=np.int64) - 1  # 0..5
        return X, y

    X_tr, y_tr = load_split("train")
    X_te, y_te = load_split("test")
    # Standardize per channel using train stats only
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr = (X_tr - mean) / std
    X_te = (X_te - mean) / std
    return torch.from_numpy(X_tr), torch.from_numpy(y_tr), torch.from_numpy(X_te), torch.from_numpy(y_te)


@torch.no_grad()
def eval_imu_closed_loop(model: nn.Module, x_6: torch.Tensor, warmup: int = 96) -> Dict[str, float]:
    """Closed-loop 32-step rollout on real walking 6-axis IMU (body_acc + body_gyro)."""
    model.eval()
    B, T, D = x_6.shape
    roll_steps = T - warmup
    inp = x_6[:, :-1, :]
    tgt = x_6[:, 1:, :]
    pred_tf, _ = model(inp)
    mse_1 = F.mse_loss(pred_tf[:, warmup - 1 :, :], tgt[:, warmup - 1 :, :]).item()

    preds = []
    if isinstance(model, TinyTransformerModel):
        buf = x_6[:, :warmup, :].clone()
        out, _ = model(buf)
        cur = out[:, -1, :]
        preds.append(cur)
        for _ in range(roll_steps - 1):
            buf = torch.cat([buf, cur.unsqueeze(1)], dim=1)
            out, _ = model(buf)
            cur = out[:, -1, :]
            preds.append(cur)
    else:
        out_w, st = model(x_6[:, :warmup, :])
        cur = out_w[:, -1, :]
        preds.append(cur)
        for _ in range(roll_steps - 1):
            out_s, st = model(cur.unsqueeze(1), state=st)
            cur = out_s[:, -1, :]
            preds.append(cur)

    pred_r = torch.stack(preds, dim=1).clamp(-10.0, 10.0)
    true_r = x_6[:, warmup:, :]
    mse_r = F.mse_loss(pred_r, true_r).item()
    # Cosine similarity across flattened rollout window (waveform/phase fidelity)
    cos = F.cosine_similarity(pred_r.reshape(B, -1), true_r.reshape(B, -1), dim=-1).mean().item()
    return {"mse_1step": mse_1, "mse_rollout32": mse_r, "waveform_cos": cos}


def run_uci_har(seeds: List[int]) -> List[Dict[str, Any]]:
    X_tr, y_tr, X_te, y_te = load_uci_har()
    runs = []

    # 3A: 6-Class Raw IMU Activity Classification (held-out subjects)
    print(f"\n>>> Suite 3A (uci_har_cls): Raw 128x9 IMU Activity Classification (train={len(X_tr)}, test={len(X_te)})")
    for mname in MOTION_MODELS:
        dev = torch.device("mps") if (torch.backends.mps.is_available() and mname in ("TinyTransformer", "TaijiSSM", "TaijiSSM-NoRot")) else torch.device("cpu")
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_any_seq_model(mname, input_dim=9, output_dim=6, target_params=45000, use_conv=True)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-3)
            steps = 700
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 701 + 3)
            t0 = time.perf_counter()
            m.train()
            for _ in range(steps):
                idx = rng.integers(0, len(X_tr), size=64)
                xb = X_tr[idx].to(dev)
                yb = y_tr[idx].to(dev)
                opt.zero_grad(set_to_none=True)
                logits_seq, _ = m(xb)
                # Mean pool over second half of window (t=64..128) for clean sequence classification
                logits = logits_seq[:, 64:, :].mean(dim=1)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0

            m.eval()
            preds_all = []
            with torch.no_grad():
                for i in range(0, len(X_te), 256):
                    ls, _ = m(X_te[i : i + 256].to(dev))
                    preds_all.append(ls[:, 64:, :].mean(dim=1).argmax(dim=-1).cpu())
            preds = torch.cat(preds_all)
            acc = (preds == y_te).float().mean().item()
            dyn_mask = y_te < 3  # Walking, Upstairs, Downstairs (cyclical locomotion)
            dyn_acc = (preds[dyn_mask] == y_te[dyn_mask]).float().mean().item()
            runs.append({
                "task": "uci_har_cls",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "metrics": {"test_acc": acc, "dynamic_walk_acc": dyn_acc},
            })
            print(f"  {mname:18s} seed={seed} p={n_params:5d} dev={dev.type:3s} time={elapsed:5.1f}s | test_acc={acc*100:.2f}% walk_acc={dyn_acc*100:.2f}%", flush=True)

    # 3B: Cyclical Walking 32-Step Closed-Loop IMU Forecasting (6-axis body_acc + body_gyro)
    walk_tr = X_tr[y_tr < 3][:, :, :6]  # (3285, 128, 6)
    walk_te = X_te[y_te < 3][:, :, :6]  # (1387, 128, 6)
    eval_sub = walk_te[:256]
    print(f"\n>>> Suite 3B (uci_har_walk_forecast): 32-Step Closed-Loop Real Walking IMU Rollout (train={len(walk_tr)}, eval={len(eval_sub)})")
    for mname in MOTION_MODELS:
        dev = torch.device("mps") if (torch.backends.mps.is_available() and mname in ("TinyTransformer", "TaijiSSM", "TaijiSSM-NoRot")) else torch.device("cpu")
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_any_seq_model(mname, input_dim=6, output_dim=6, target_params=45000, use_conv=True)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
            steps = 800
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 709 + 5)
            t0 = time.perf_counter()
            m.train()
            for _ in range(steps):
                idx = rng.integers(0, len(walk_tr), size=64)
                xb = walk_tr[idx].to(dev)
                opt.zero_grad(set_to_none=True)
                pred, _ = m(xb[:, :-1, :])
                loss = F.mse_loss(pred, xb[:, 1:, :])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            metrics = eval_imu_closed_loop(m, eval_sub.to(dev), warmup=96)
            runs.append({
                "task": "uci_har_walk_forecast",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "metrics": metrics,
            })
            print(
                f"  {mname:18s} seed={seed} p={n_params:5d} dev={dev.type:3s} time={elapsed:5.1f}s "
                f"| mse1={metrics['mse_1step']:.4f} mse32={metrics['mse_rollout32']:.4f} cos={metrics['waveform_cos']:.4f}",
                flush=True,
            )
    return runs


# ---------- Suite 4: Real RepCoach Goblet-Squat Pose Rollout ----------

CORE_JOINTS = [
    "leftHip", "rightHip", "leftKnee", "rightKnee",
    "leftAnkle", "rightAnkle", "leftShoulder", "rightShoulder",
]


def load_repcoach_clips(clips_dir: str = "data/squat_clips") -> List[np.ndarray]:
    cdir = Path(clips_dir)
    clips = []
    for p in sorted(cdir.glob("*.poses.jsonl")):
        frames = []
        for line in p.read_text().splitlines():
            obj = json.loads(line)
            if "p" not in obj:
                continue
            pd = obj["p"]
            vec = []
            ok = True
            for j in CORE_JOINTS:
                if j not in pd:
                    ok = False
                    break
                vec.extend([float(pd[j][0]), float(pd[j][1])])
            if ok:
                frames.append(vec)
        arr = np.array(frames, dtype=np.float32)  # (T, 16)
        # Per-clip standardize so camera viewpoint scale/offset is invariant across clips
        arr = (arr - arr.mean(axis=0, keepdims=True)) / (arr.std(axis=0, keepdims=True) + 1e-5)
        clips.append(arr)
    return clips


def run_repcoach_squat(seeds: List[int]) -> List[Dict[str, Any]]:
    clips = load_repcoach_clips()
    train_clips = clips[:2]  # 20261005 back + sideways goblet squat sets
    test_clip = clips[2]     # 20261006 facing goblet squat set (held-out clip!)

    # Slice non-overlapping / strided 100-frame eval windows from held-out clip (60 warmup -> 40-frame rollout)
    eval_wins = np.stack([test_clip[i : i + 100] for i in range(0, len(test_clip) - 100, 12)], axis=0)
    eval_t = torch.from_numpy(eval_wins)
    print(f"\n>>> Suite 4 (repcoach_squat): Real RepCoach Goblet-Squat 40-Frame Closed-Loop Rollout (train_frames={sum(len(c) for c in train_clips)}, heldout_windows={len(eval_wins)})")

    runs = []
    for mname in MOTION_MODELS:
        dev = torch.device("mps") if (torch.backends.mps.is_available() and mname in ("TinyTransformer", "TaijiSSM", "TaijiSSM-NoRot")) else torch.device("cpu")
        for seed in seeds:
            set_seed(seed)
            m, n_params = build_any_seq_model(mname, input_dim=16, output_dim=16, target_params=45000, use_conv=True)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-3)
            steps = 700
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 719 + 11)
            t0 = time.perf_counter()
            m.train()
            for _ in range(steps):
                batch = []
                for _ in range(48):
                    c = train_clips[int(rng.integers(0, len(train_clips)))]
                    s0 = int(rng.integers(0, len(c) - 101))
                    batch.append(c[s0 : s0 + 100])
                xb = torch.from_numpy(np.stack(batch, axis=0)).to(dev)
                opt.zero_grad(set_to_none=True)
                pred, _ = m(xb[:, :-1, :])
                loss = F.mse_loss(pred, xb[:, 1:, :])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                sched.step()
            if dev.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0

            # Closed-loop 40-frame rollout on held-out clip 3
            m.eval()
            with torch.no_grad():
                xd = eval_t.to(dev)
                warmup = 60
                roll = 40
                pred_tf, _ = m(xd[:, :-1, :])
                mse1 = F.mse_loss(pred_tf[:, warmup - 1 :, :], xd[:, warmup:, :]).item()
                preds = []
                if isinstance(m, TinyTransformerModel):
                    buf = xd[:, :warmup, :].clone()
                    out, _ = m(buf)
                    cur = out[:, -1, :]
                    preds.append(cur)
                    for _ in range(roll - 1):
                        buf = torch.cat([buf, cur.unsqueeze(1)], dim=1)
                        out, _ = m(buf)
                        cur = out[:, -1, :]
                        preds.append(cur)
                else:
                    out_w, st = m(xd[:, :warmup, :])
                    cur = out_w[:, -1, :]
                    preds.append(cur)
                    for _ in range(roll - 1):
                        out_s, st = m(cur.unsqueeze(1), state=st)
                        cur = out_s[:, -1, :]
                        preds.append(cur)
                pred_r = torch.stack(preds, dim=1).clamp(-10.0, 10.0)
                true_r = xd[:, warmup:, :]
                mse40 = F.mse_loss(pred_r, true_r).item()
                # Hip-y trajectory cosine similarity (squat depth phase!) — joints 0,1 y-coords are cols 1, 3
                hip_cos = F.cosine_similarity(
                    pred_r[:, :, [1, 3]].reshape(len(xd), -1),
                    true_r[:, :, [1, 3]].reshape(len(xd), -1),
                    dim=-1,
                ).mean().item()
            metrics = {"mse_1step": mse1, "mse_rollout40": mse40, "hip_depth_cos": hip_cos}
            runs.append({
                "task": "repcoach_squat",
                "model": mname,
                "seed": seed,
                "params": n_params,
                "elapsed_s": round(elapsed, 2),
                "metrics": metrics,
            })
            print(
                f"  {mname:18s} seed={seed} p={n_params:5d} dev={dev.type:3s} time={elapsed:5.1f}s "
                f"| mse1={mse1:.4f} mse40={mse40:.4f} hip_cos={hip_cos:.4f}",
                flush=True,
            )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["ssm_ood", "ssm_enwik8", "uci_har", "repcoach_squat"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == "ssm_ood":
        runs = run_ssm_ood(args.seeds, steps=args.steps)
    elif args.suite == "ssm_enwik8":
        runs = run_ssm_enwik8(args.seeds, steps=args.steps)
    elif args.suite == "uci_har":
        runs = run_uci_har(args.seeds)
    elif args.suite == "repcoach_squat":
        runs = run_repcoach_squat(args.seeds)
    else:
        raise ValueError(args.suite)

    out_path = out_dir / f"wave6_{args.suite}.json"
    out_path.write_text(json.dumps({"suite": args.suite, "runs": runs}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
