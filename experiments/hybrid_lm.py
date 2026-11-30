"""Wave 4: ~800K-Param 4-Layer Language Models — Taiji Scaling, Ying Dual-Polarity Attention, & Hybrids.

Models (all strictly parameter-matched to ~800K trainable params, 4 layers, Pre-LN + Residual):
  1. Transformer-Std:    4x Standard Causal Attention + FFN (RoPE)
  2. Transformer-Ying:   4x Complementary Ying Dual-Polarity Attention + FFN (RoPE)
     - Reads BOTH aligned tokens softmax(+S) V AND anti-aligned tokens softmax(-S) (J V)
       with zero extra Q/K/V parameters (only 1 learned scalar lambda per head).
  3. GRU-4L-ResLN:       4x GRU + LayerNorm + Residual
  4. Taiji-4L-ResLN:     4x Taiji-Continuous SO(2) + LayerNorm + Residual
  5. Hybrid-Taiji-Attn:  [Taiji -> StdAttn+FFN -> Taiji -> StdAttn+FFN]
  6. Hybrid-Taiji-Ying:  [Taiji -> YingAttn+FFN -> Taiji -> YingAttn+FFN]

Evaluates:
  - Held-out Tiny Shakespeare Validation BPC & PPL at T=128 (ID) and T=512 (4x OOD)
  - Layer-by-layer effective representation rank (singular-value entropy) to measure rank collapse
  - Qualitative Shakespeare generation sample from trained models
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

from models import TaijiCell, _apply_rope, count_params
from stress_tests import load_shakespeare, sample_lm_batch
from train_eval import set_seed

WAVE4_MODELS = [
    "Transformer-Std",
    "Transformer-Ying",
    "GRU-4L-ResLN",
    "Taiji-4L-ResLN",
    "Hybrid-Taiji-Attn",
    "Hybrid-Taiji-Ying",
]


def _symplectic_j(x: torch.Tensor) -> torch.Tensor:
    """Apply 90-deg orthogonal symplectic operator J([a, b]) = [-b, a] on last dim."""
    half = x.shape[-1] // 2
    a = x[..., :half]
    b = x[..., half : 2 * half]
    return torch.cat([-b, a], dim=-1)


class CausalAttnBlock(nn.Module):
    """Causal attention block supporting standard attention or Ying Dual-Polarity Attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, ying: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ying = ying

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        if ying:
            # Per-head learned coupling weight for anti-aligned complementary channel
            self.ying_lambda = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.20))

        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, nh, T, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = _apply_rope(q, k)

        if not self.ying:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Yang channel: standard resonant attraction softmax(+S) V
            attn_yang = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            # Yin channel: complementary anti-aligned attention softmax(-S) (J V)
            # Zero extra Q/K/V weights; uses exact opposite-polarity logits -Q K^T / sqrt(d)
            attn_yin = F.scaled_dot_product_attention(-q, k, _symplectic_j(v), is_causal=True)
            attn = attn_yang + self.ying_lambda * attn_yin

        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.proj(attn))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class TaijiBlock(nn.Module):
    """Pre-LN Residual Taiji-Continuous SO(2) block (d_model = 2 * n_pairs)."""

    def __init__(self, d_model: int, mode: str = "taiji_continuous", dropout: float = 0.0):
        super().__init__()
        assert d_model % 2 == 0
        self.ln = nn.LayerNorm(d_model)
        self.cell = TaijiCell(d_model, d_model // 2, mode=mode)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.cell(self.ln(x))
        return x + self.drop(out)


class GRUBlock(nn.Module):
    """Pre-LN Residual GRU block for exact apples-to-apples comparison."""

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.rnn = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.ln(x))
        return x + self.drop(out)


class Unified4LayerLM(nn.Module):
    """Unified 4-layer Pre-LN Residual LM supporting pure and hybrid block schedules."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        schedule: List[str],  # e.g. ["taiji", "attn", "taiji", "attn"]
        n_heads: int = 4,
        d_ff: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.schedule = schedule
        ff = d_ff if d_ff is not None else 2 * d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.emb_drop = nn.Dropout(dropout)
        blocks = []
        for kind in schedule:
            if kind == "attn":
                blk = CausalAttnBlock(d_model, n_heads, ff, ying=False)
                blk.drop = nn.Dropout(dropout)
                blocks.append(blk)
            elif kind == "ying":
                blk = CausalAttnBlock(d_model, n_heads, ff, ying=True)
                blk.drop = nn.Dropout(dropout)
                blocks.append(blk)
            elif kind == "taiji":
                blocks.append(TaijiBlock(d_model, mode="taiji_continuous", dropout=dropout))
            elif kind == "gru":
                blocks.append(GRUBlock(d_model, dropout=dropout))
            else:
                raise ValueError(f"Unknown block kind: {kind}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, return_layer_states: bool = False):
        h = self.emb_drop(self.emb(idx))
        states = []
        for blk in self.blocks:
            h = blk(h)
            if return_layer_states:
                states.append(h)
        logits = self.head(self.ln_f(h))
        if return_layer_states:
            return logits, states
        return logits


def build_wave4_model(
    name: str, vocab_size: int, target_params: int = 800000, dropout: float = 0.0
) -> Tuple[Unified4LayerLM, int]:
    schedules = {
        "Transformer-Std": ["attn", "attn", "attn", "attn"],
        "Transformer-Ying": ["ying", "ying", "ying", "ying"],
        "GRU-4L-ResLN": ["gru", "gru", "gru", "gru"],
        "Taiji-4L-ResLN": ["taiji", "taiji", "taiji", "taiji"],
        "Hybrid-Taiji-Attn": ["taiji", "attn", "taiji", "attn"],
        "Hybrid-Taiji-Ying": ["taiji", "ying", "taiji", "ying"],
        "Hybrid-GRU-Attn": ["gru", "attn", "gru", "attn"],
    }
    sched = schedules[name]
    has_attn = any(k in ("attn", "ying") for k in sched)

    best_cfg = (128, 256)
    best_diff = 10**9
    if has_attn:
        # d_model divisible by 2 * n_heads = 8 for RoPE & symplectic J
        for d in range(96, 256, 8):
            for ff in range(d, 4 * d + 1, 8):
                n = count_params(Unified4LayerLM(vocab_size, d, sched, n_heads=4, d_ff=ff))
                diff = abs(n - target_params)
                if diff < best_diff:
                    best_diff = diff
                    best_cfg = (d, ff)
        m = Unified4LayerLM(vocab_size, best_cfg[0], sched, n_heads=4, d_ff=best_cfg[1], dropout=dropout)
    else:
        for d in range(96, 320, 2):
            n = count_params(Unified4LayerLM(vocab_size, d, sched))
            diff = abs(n - target_params)
            if diff < best_diff:
                best_diff = diff
                best_cfg = (d, 2 * d)
        m = Unified4LayerLM(vocab_size, best_cfg[0], sched, dropout=dropout)
    return m, count_params(m)


@torch.no_grad()
def effective_rank(h: torch.Tensor) -> float:
    """Roy & Vetterli effective rank: exp(entropy(normalized singular values)) of (N, D)."""
    x = h.detach().float().reshape(-1, h.shape[-1])
    x = x - x.mean(dim=0, keepdim=True)
    # Sample at most 1024 tokens for fast exact SVD
    if x.shape[0] > 1024:
        x = x[:1024]
    s = torch.linalg.svdvals(x.cpu())
    p = s / s.sum().clamp_min(1e-12)
    p = p.clamp_min(1e-12)
    ent = -(p * p.log()).sum().item()
    return float(math.exp(ent))


@torch.no_grad()
def generate_sample(model: nn.Module, prompt_ids: List[int], itos: Dict[int, str], max_new: int = 200, temp: float = 0.8, device: torch.device = torch.device("cpu")) -> str:
    model.eval()
    ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    gen = list(prompt_ids)
    for _ in range(max_new):
        logits = model(ctx[:, -128:])[:, -1, :] / temp
        probs = F.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        gen.append(nxt)
        ctx = torch.cat([ctx, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return "".join(itos[i] for i in gen)


def run_smoke(target_params: int = 800000) -> None:
    train_arr, _, vocab_size = load_shakespeare()
    print(f"=== Wave 4 Parameter Parity (~{target_params}) ===")
    for name in WAVE4_MODELS:
        m, n = build_wave4_model(name, vocab_size, target_params)
        print(f"  {name:20s} d_model={m.d_model:3d} params={n:7d}")

    print("\n=== Speed Benchmark: CPU vs MPS (10 steps, B=48, T=128) ===")
    x, y = sample_lm_batch(train_arr, 48, 128, np.random.default_rng(0))
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    for dev in devs:
        for name in ["Transformer-Std", "Transformer-Ying", "GRU-4L-ResLN", "Taiji-4L-ResLN", "Hybrid-Taiji-Ying"]:
            m, _ = build_wave4_model(name, vocab_size, target_params)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
            xd, yd = x.to(dev), y.to(dev)
            # warmup
            l = F.cross_entropy(m(xd).reshape(-1, vocab_size), yd.reshape(-1))
            l.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            if dev.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                l = F.cross_entropy(m(xd).reshape(-1, vocab_size), yd.reshape(-1))
                l.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
            if dev.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
            print(f"  dev={dev.type:4s} {name:20s} 10_steps={dt:.3f}s ({dt/10*1000:.1f} ms/step)")


def load_enwik8_20m(path: str = "data/enwik8_20m.bin"):
    raw = np.fromfile(path, dtype=np.uint8).astype(np.int64)
    # 18M bytes train + 2M bytes held-out val -> strictly single-epoch for 1200*48*128 = 7.37M bytes!
    return raw[:18_000_000], raw[18_000_000:], 256


def train_and_eval_one(
    name: str,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    target_params: int,
    device: torch.device,
    train_arr: np.ndarray,
    val_128: Tuple[torch.Tensor, torch.Tensor],
    val_512: Tuple[torch.Tensor, torch.Tensor],
    vocab_size: int,
    itos: Optional[Dict[int, str]],
    stoi: Optional[Dict[str, int]],
    dropout: float = 0.0,
) -> Dict[str, Any]:
    set_seed(seed)
    m, n_params = build_wave4_model(name, vocab_size, target_params, dropout=dropout)
    m = m.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = np.random.default_rng(seed * 2027 + 7)

    v128_x, v128_y = val_128[0].to(device), val_128[1].to(device)
    v512_x, v512_y = val_512[0].to(device), val_512[1].to(device)

    t0 = time.perf_counter()
    m.train()
    curve = []
    for step in range(1, steps + 1):
        x, y = sample_lm_batch(train_arr, batch_size, 128, rng)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x).reshape(-1, vocab_size), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, steps // 4, steps // 2, 3 * steps // 4, steps):
            curve.append((step, round(float(loss.item()) / math.log(2), 4)))
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0

    m.eval()
    with torch.no_grad():
        logits128, layer_states = m(v128_x, return_layer_states=True)
        l128 = F.cross_entropy(logits128.reshape(-1, vocab_size), v128_y.reshape(-1)).item()
        l512 = F.cross_entropy(m(v512_x).reshape(-1, vocab_size), v512_y.reshape(-1)).item()
        # Normalize effective rank by d_model so widths are directly comparable (0..1 ratio)
        eranks = [round(effective_rank(st), 2) for st in layer_states]
        erank_ratios = [round(r / m.d_model, 4) for r in eranks]

    ying_lambdas = []
    for blk in m.blocks:
        if isinstance(blk, CausalAttnBlock) and blk.ying:
            ying_lambdas.append([round(float(v), 4) for v in blk.ying_lambda.detach().cpu().flatten().tolist()])

    sample_txt = ""
    if seed == 0 and itos is not None and stoi is not None:
        prompt = [stoi[c] for c in "ROMEO:\n"]
        sample_txt = generate_sample(m, prompt, itos, max_new=180, temp=0.8, device=device)

    return {
        "model": name,
        "seed": seed,
        "d_model": m.d_model,
        "params": n_params,
        "dropout": dropout,
        "device": device.type,
        "elapsed_s": round(elapsed, 2),
        "train_bpc_curve": curve,
        "metrics": {
            "bpc_T128": l128 / math.log(2),
            "bpc_T512": l512 / math.log(2),
            "ppl_T128": math.exp(l128),
            "ppl_T512": math.exp(l512),
            "final_rank_ratio": erank_ratios[-1],
        },
        "layer_eranks": eranks,
        "layer_erank_ratios": erank_ratios,
        "ying_lambdas": ying_lambdas,
        "sample": sample_txt,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dataset", type=str, default="shakespeare", choices=["shakespeare", "enwik8"])
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--models", nargs="+", default=WAVE4_MODELS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--target-params", type=int, default=800000)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if args.smoke:
        run_smoke(args.target_params)
        return

    if args.dataset == "shakespeare":
        text = Path("data/tinyshakespeare.txt").read_text(encoding="utf-8")
        chars = sorted(list(set(text)))
        stoi: Optional[Dict[str, int]] = {ch: i for i, ch in enumerate(chars)}
        itos: Optional[Dict[int, str]] = {i: ch for i, ch in enumerate(chars)}
        train_arr, val_arr, vocab_size = load_shakespeare()
    else:
        stoi, itos = None, None
        train_arr, val_arr, vocab_size = load_enwik8_20m()

    val_128 = sample_lm_batch(val_arr, 160, 128, np.random.default_rng(40001))
    val_512 = sample_lm_batch(val_arr, 64, 512, np.random.default_rng(40002))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []

    for name in args.models:
        if args.device == "auto":
            dev = torch.device("mps") if (torch.backends.mps.is_available() and name.startswith("Transformer-")) else torch.device("cpu")
        else:
            dev = torch.device(args.device)
        for seed in args.seeds:
            res = train_and_eval_one(
                name=name, seed=seed, steps=args.steps, batch_size=args.batch_size,
                lr=args.lr, target_params=args.target_params, device=dev,
                train_arr=train_arr, val_128=val_128, val_512=val_512,
                vocab_size=vocab_size, itos=itos, stoi=stoi, dropout=args.dropout,
            )
            runs.append(res)
            m = res["metrics"]
            tr_end = res["train_bpc_curve"][-1][1]
            print(
                f"  [{args.dataset} d={args.dropout}] {name:18s} seed={seed} dim={res['d_model']:3d} params={res['params']:7d} "
                f"time={res['elapsed_s']:5.1f}s | train={tr_end:.3f} BPC128={m['bpc_T128']:.4f} BPC512={m['bpc_T512']:.4f} "
                f"rank_ratios={res['layer_erank_ratios']}",
                flush=True,
            )

    suffix = f"_{args.tag}" if args.tag else ""
    out_path = out_dir / f"wave5_{args.dataset}{suffix}.json"
    out_path.write_text(json.dumps({"dataset": args.dataset, "dropout": args.dropout, "runs": runs}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
