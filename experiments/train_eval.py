"""Train, evaluate, and ablate YiCell vs parameter-matched baselines across 4 tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import TaijiSeqModel, TinyTransformerModel, YiSeqModel, build_model, count_params
from tasks import TASK_SPECS, sample_batch

ALL_MODELS = [
    "GRU",
    "LSTM",
    "TinyTransformer",
    "YiCell-Full",
    "YiCell-NoFlip",
    "YiCell-NoSat",
    "Taiji-Full",
    "Taiji-Continuous",
    "Taiji-NoRot",
]

ALL_TASKS = [
    "parity_flipflop",
    "threshold_reversal",
    "relaxation_oscillator",
    "selective_copy",
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def compute_loss(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss_type: str
) -> torch.Tensor:
    if loss_type == "bce":
        per = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=-1)
        return (per * mask).sum() / mask.sum().clamp_min(1.0)
    if loss_type == "mse":
        per = F.mse_loss(logits, target, reduction="none").mean(dim=-1)
        return (per * mask).sum() / mask.sum().clamp_min(1.0)
    if loss_type == "ce":
        B, T, V = logits.shape
        per = F.cross_entropy(logits.reshape(B * T, V), target.reshape(B * T), reduction="none").view(B, T)
        return (per * mask).sum() / mask.sum().clamp_min(1.0)
    raise ValueError(f"Unknown loss_type: {loss_type}")


@torch.no_grad()
def evaluate_closed_loop_oscillator(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    warmup: int = 30,
) -> Dict[str, float]:
    """Closed-loop autoregressive rollout after `warmup` ground-truth steps.

    x: (B, T, 3) = [x_t, y_t, kick_t]
    y: (B, T, 2) = [x_{t+1}, y_{t+1}]
    """
    model.eval()
    B, T, _ = x.shape
    rollout_steps = T - warmup

    # 1-step teacher-forced MSE on full sequence
    pred_tf, _ = model(x)
    mse_1step = F.mse_loss(pred_tf[:, warmup:, :], y[:, warmup:, :]).item()

    # Closed-loop rollout
    preds = []
    if isinstance(model, TinyTransformerModel):
        buf = x[:, :warmup, :].clone()
        # Predict step warmup-1 -> first rollout state
        out, _ = model(buf)
        cur_xy = out[:, -1, :]  # prediction for y[:, warmup-1] = state at t=warmup
        for step in range(rollout_steps):
            t_idx = warmup + step
            next_in = torch.cat([cur_xy, x[:, t_idx : t_idx + 1, 2:3].squeeze(1)], dim=-1).unsqueeze(1)
            buf = torch.cat([buf, next_in], dim=1)
            out, _ = model(buf)
            cur_xy = out[:, -1, :]
            preds.append(cur_xy)
    else:
        # Recurrent models: process warmup, then step-by-step
        out_w, state = model(x[:, :warmup, :])
        cur_xy = out_w[:, -1, :]  # predicts state at t=warmup
        for step in range(rollout_steps):
            t_idx = warmup + step
            next_in = torch.cat([cur_xy, x[:, t_idx, 2:3]], dim=-1).unsqueeze(1)
            out_s, state = model(next_in, state=state)
            cur_xy = out_s[:, -1, :]
            preds.append(cur_xy)

    pred_roll = torch.stack(preds, dim=1)  # (B, rollout_steps, 2)
    true_roll = y[:, warmup:, :]
    # Clamp exploding predictions so MSE stays finite/reportable
    pred_roll_clamped = pred_roll.clamp(-20.0, 20.0)
    mse_roll = F.mse_loss(pred_roll_clamped, true_roll).item()
    # Sign agreement on x-coordinate (polarity phase accuracy during rollout)
    sign_acc = ((pred_roll[:, :, 0] > 0) == (true_roll[:, :, 0] > 0)).float().mean().item()
    return {
        "mse_1step": mse_1step,
        "mse_rollout50": mse_roll,
        "phase_sign_acc": sign_acc,
    }


@torch.no_grad()
def evaluate_task(
    model: nn.Module,
    task_name: str,
    eval_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    spec = TASK_SPECS[task_name]
    metrics: Dict[str, float] = {}

    for seq_len, (x, y, mask) in eval_sets.items():
        x_d, y_d, m_d = x.to(device), y.to(device), mask.to(device)
        if task_name == "relaxation_oscillator":
            res = evaluate_closed_loop_oscillator(model, x_d, y_d, warmup=30)
            metrics.update(res)
            continue

        logits, _ = model(x_d)
        loss = compute_loss(logits, y_d, m_d, spec.loss_type).item()
        metrics[f"loss_T{seq_len}"] = loss

        if spec.loss_type == "bce":
            preds = (logits > 0.0).float()
            acc = (preds == y_d).float().mean().item()
            metrics[f"acc_T{seq_len}"] = acc
            # Also track final quarter accuracy to reveal drift at long horizons
            tail = max(1, seq_len // 4)
            tail_acc = (preds[:, -tail:, :] == y_d[:, -tail:, :]).float().mean().item()
            metrics[f"tail_acc_T{seq_len}"] = tail_acc
        elif spec.loss_type == "ce":
            preds = logits.argmax(dim=-1)
            valid = m_d > 0.5
            tok_acc = (preds[valid] == y_d[valid]).float().mean().item()
            # Sequence exact match on all recalled tokens
            B = y_d.shape[0]
            seq_ok = 0
            for b in range(B):
                vb = valid[b]
                if torch.all(preds[b, vb] == y_d[b, vb]):
                    seq_ok += 1
            metrics[f"tok_acc_T{seq_len}"] = tok_acc
            metrics[f"seq_acc_T{seq_len}"] = seq_ok / B

    return metrics


def make_fixed_eval_sets(task_name: str, eval_batch: int = 256) -> Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    spec = TASK_SPECS[task_name]
    sets = {}
    for idx, L in enumerate(spec.eval_lens):
        rng = np.random.default_rng(10000 + 100 * ALL_TASKS.index(task_name) + idx)
        sets[L] = sample_batch(task_name, eval_batch, L, rng)
    return sets


def train_one(
    model_name: str,
    task_name: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    target_params: int,
    eval_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    capture_trace: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    spec = TASK_SPECS[task_name]
    model, n_params = build_model(model_name, spec.input_dim, spec.output_dim, target_params=target_params)
    model = model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    train_rng = np.random.default_rng(seed * 997 + ALL_TASKS.index(task_name) * 31)
    t0 = time.perf_counter()
    loss_curve: List[Tuple[int, float]] = []

    model.train()
    for step in range(1, steps + 1):
        x, y, mask = sample_batch(task_name, batch_size, spec.train_len, train_rng)
        x, y, mask = x.to(device), y.to(device), mask.to(device)

        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = compute_loss(logits, y, mask, spec.loss_type)
        if not torch.isfinite(loss):
            return {
                "model": model_name,
                "task": task_name,
                "seed": seed,
                "params": n_params,
                "nan_at_step": step,
                "metrics": {},
                "elapsed_s": time.perf_counter() - t0,
            }
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            loss_curve.append((step, float(loss.item())))

    elapsed = time.perf_counter() - t0
    metrics = evaluate_task(model, task_name, eval_sets, device)

    result: Dict[str, Any] = {
        "model": model_name,
        "task": task_name,
        "seed": seed,
        "params": n_params,
        "elapsed_s": round(elapsed, 2),
        "final_train_loss": loss_curve[-1][1],
        "loss_curve": loss_curve,
        "metrics": metrics,
    }

    if isinstance(model, (YiSeqModel, TaijiSeqModel)):
        theta, beta, alpha = model.cell.get_physical_params()
        stats: Dict[str, float] = {
            "alpha_mean": float(alpha.mean().item()),
            "alpha_max": float(alpha.max().item()),
        }
        if theta is not None and beta is not None:
            stats.update({
                "theta_mean": float(theta.mean().item()),
                "theta_std": float(theta.std().item()),
                "beta_mean": float(beta.mean().item()),
                "beta_max": float(beta.max().item()),
            })
        result["yicell_stats"] = stats
        if capture_trace:
            model.eval()
            L = spec.train_len
            x0, y0, _ = eval_sets[L]
            with torch.no_grad():
                pred0, _, traces = model(x0[:2].to(device), return_traces=True)
            tsamp = {
                "x": x0[0].cpu().numpy().tolist(),
                "y": y0[0].cpu().numpy().tolist(),
                "pred": pred0[0].cpu().numpy().tolist(),
                "s": traces["s"][0].cpu().numpy().tolist(),
                "u": traces["u"][0].cpu().numpy().tolist(),
                "f": traces["f"][0].cpu().numpy().tolist(),
                "alpha": alpha.detach().cpu().numpy().tolist(),
            }
            if "c" in traces:
                tsamp["c"] = traces["c"][0].cpu().numpy().tolist()
            if theta is not None:
                tsamp["theta"] = theta.detach().cpu().numpy().tolist()
            result["trace_sample"] = tsamp

    return result


def run_smoke_test(target_params: int = 45000) -> None:
    print("=== Parameter Parity & Gradient Flow Smoke Test ===")
    for task_name in ALL_TASKS:
        spec = TASK_SPECS[task_name]
        row = []
        for mname in ALL_MODELS:
            m, n = build_model(mname, spec.input_dim, spec.output_dim, target_params=target_params)
            row.append(f"{mname}:{n}")
        print(f"  {task_name:22s} | " + "  ".join(row))

    print("\n=== Gradient Flow Check (YiCell-Full) ===")
    spec = TASK_SPECS["threshold_reversal"]
    m, _ = build_model("YiCell-Full", spec.input_dim, spec.output_dim, target_params=target_params)
    rng = np.random.default_rng(0)
    x, y, mask = sample_batch("threshold_reversal", 16, spec.train_len, rng)
    logits, _ = m(x)
    loss = compute_loss(logits, y, mask, spec.loss_type)
    loss.backward()
    for name, p in m.named_parameters():
        g = p.grad
        norm = float(g.norm().item()) if g is not None else -1.0
        finite = bool(torch.isfinite(g).all().item()) if g is not None else False
        print(f"  {name:24s} shape={str(list(p.shape)):14s} grad_norm={norm:.6f} finite={finite}")

    print("\n=== Speed Benchmark: CPU vs MPS (20 steps, B=64, T=64) ===")
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    for dev in devices:
        for mname in ["GRU", "TinyTransformer", "YiCell-Full"]:
            m, _ = build_model(mname, 2, 2, target_params=target_params)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
            x, y, mask = sample_batch("threshold_reversal", 64, 64, np.random.default_rng(42))
            x, y, mask = x.to(dev), y.to(dev), mask.to(dev)
            # warmup
            l = compute_loss(m(x)[0], y, mask, "bce")
            l.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if dev.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                l = compute_loss(m(x)[0], y, mask, "bce")
                l.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            if dev.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
            print(f"  device={dev.type:4s} model={mname:16s} 20_steps={dt:.3f}s ({dt/20*1000:.1f} ms/step)")


def summarize_results(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for task in ALL_TASKS:
        summary[task] = {}
        for model in ALL_MODELS:
            sub = [r for r in runs if r["task"] == task and r["model"] == model and r.get("metrics")]
            if not sub:
                continue
            keys = list(sub[0]["metrics"].keys())
            mstats: Dict[str, Dict[str, float]] = {}
            for k in keys:
                vals = [r["metrics"][k] for r in sub]
                mstats[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }
            mstats["_params"] = {"mean": float(sub[0]["params"]), "std": 0.0}
            mstats["_time_s"] = {"mean": float(np.mean([r["elapsed_s"] for r in sub])), "std": 0.0}
            summary[task][model] = mstats
    return summary


def print_summary_table(summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 88)
    print("YICELL LAB SUMMARY (mean +/- std across seeds)")
    print("=" * 88)
    for task, mdict in summary.items():
        print(f"\n--- {task}: {TASK_SPECS[task].description} ---")
        if not mdict:
            print("  (no results)")
            continue
        first_m = next(iter(mdict.values()))
        metric_keys = [k for k in first_m.keys() if not k.startswith("_") and not k.startswith("loss_")]
        header = f"{'Model':17s} | {'Params':6s} | " + " | ".join(f"{k:16s}" for k in metric_keys)
        print(header)
        print("-" * len(header))
        for model in ALL_MODELS:
            if model not in mdict:
                continue
            ms = mdict[model]
            p = int(ms["_params"]["mean"])
            cols = []
            for k in metric_keys:
                mean, std = ms[k]["mean"], ms[k]["std"]
                if "mse" in k:
                    cols.append(f"{mean:7.4f} +/-{std:6.4f}")
                else:
                    cols.append(f"{mean*100:6.2f}% +/-{std*100:5.2f}")
            print(f"{model:17s} | {p:6d} | " + " | ".join(cols))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--target-params", type=int, default=45000)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.smoke:
        run_smoke_test(target_params=args.target_params)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Running YiCellLab on device={device} | tasks={args.tasks} | models={args.models} | seeds={args.seeds} | steps={args.steps}")

    all_runs: List[Dict[str, Any]] = []
    traces: Dict[str, Any] = {}

    for task_name in args.tasks:
        eval_sets = make_fixed_eval_sets(task_name, eval_batch=256)
        task_steps = args.steps if task_name != "selective_copy" else int(args.steps * 1.5)
        print(f"\n>>> Task: {task_name} (steps={task_steps})")
        for model_name in args.models:
            for seed in args.seeds:
                cap = (model_name in ("YiCell-Full", "Taiji-Full", "Taiji-Continuous") and seed == args.seeds[0])
                res = train_one(
                    model_name=model_name,
                    task_name=task_name,
                    seed=seed,
                    steps=task_steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    target_params=args.target_params,
                    eval_sets=eval_sets,
                    device=device,
                    capture_trace=cap,
                )
                if "trace_sample" in res:
                    traces[f"{task_name}__{model_name}"] = res.pop("trace_sample")
                all_runs.append(res)
                # Compact live progress line
                mstr = " ".join(
                    f"{k}={v:.4f}" for k, v in res.get("metrics", {}).items() if not k.startswith("loss_")
                )
                print(
                    f"  {model_name:16s} seed={seed} params={res['params']:5d} "
                    f"time={res['elapsed_s']:5.1f}s train_loss={res.get('final_train_loss', -1):.4f} | {mstr}",
                    flush=True,
                )

    summary = summarize_results(all_runs)
    print_summary_table(summary)

    suffix = f"_{args.tag}" if args.tag else ""
    (out_dir / f"runs{suffix}.json").write_text(json.dumps({"runs": all_runs, "summary": summary}, indent=2))
    (out_dir / f"yicell_traces{suffix}.json").write_text(json.dumps(traces))
    print(f"\nSaved results to {out_dir / f'runs{suffix}.json'} and {out_dir / f'yicell_traces{suffix}.json'}")


if __name__ == "__main__":
    main()
