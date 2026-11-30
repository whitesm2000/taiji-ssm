"""Four controlled benchmark tasks for YiCellLab.

Task A (parity_flipflop):
  4-channel sparse toggle / running parity. Train T=32, eval T=32, 128, 512.
  Tests exact discrete polarity switching & OOD length generalization.

Task B (threshold_reversal):
  2-channel continuous stress accumulation with hidden modulo-threshold polarity flips
  (Wu Ji Bi Fan: accumulated pressure crosses K_c -> regime flips sign & resets).
  Train T=64, eval T=64, 256.

Task C (relaxation_oscillator):
  Stiff driven Van der Pol relaxation oscillator (slow tension buildup, fast snap reversal)
  with sparse external kicks. Teacher-forced training on T=80; eval 1-step MSE and
  50-step closed-loop autoregressive rollout MSE (after 30-step warmup).

Task D (selective_copy):
  Regression guard: non-flipping selective delayed recall (store 6 tokens at random sparse
  positions, recall in order at end of sequence). Verifies YiCell doesn't regress on
  ordinary monotonic memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch


@dataclass
class TaskSpec:
    name: str
    input_dim: int
    output_dim: int
    loss_type: str  # "bce" | "mse" | "ce"
    train_len: int
    eval_lens: List[int]
    description: str


TASK_SPECS: Dict[str, TaskSpec] = {
    "parity_flipflop": TaskSpec(
        name="parity_flipflop",
        input_dim=4,
        output_dim=4,
        loss_type="bce",
        train_len=32,
        eval_lens=[32, 128, 512],
        description="4-ch sparse toggle running parity (train 32, OOD 128 & 512)",
    ),
    "threshold_reversal": TaskSpec(
        name="threshold_reversal",
        input_dim=2,
        output_dim=2,
        loss_type="bce",
        train_len=64,
        eval_lens=[64, 256],
        description="2-ch continuous stress accumulation + hidden threshold polarity flip",
    ),
    "relaxation_oscillator": TaskSpec(
        name="relaxation_oscillator",
        input_dim=3,   # [x_t, y_t, kick_{t+1}]
        output_dim=2,  # [x_{t+1}, y_{t+1}]
        loss_type="mse",
        train_len=80,
        eval_lens=[80],
        description="Driven stiff Van der Pol oscillator (30 warmup -> 50-step rollout)",
    ),
    "selective_copy": TaskSpec(
        name="selective_copy",
        input_dim=10,  # 8 token one-hot + store_flag + recall_flag
        output_dim=8,  # 8-class token prediction
        loss_type="ce",
        train_len=48,
        eval_lens=[48],
        description="Selective delayed recall of 6 sparse tokens (regression guard)",
    ),
}


def sample_parity_flipflop(
    batch_size: int, seq_len: int, rng: np.random.Generator, toggle_prob: float = 0.25
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (x, y, mask). x: (B, T, 4) in {0, 1}, y: (B, T, 4) running parity in {0, 1}."""
    toggles = (rng.random((batch_size, seq_len, 4)) < toggle_prob).astype(np.float32)
    parity = (np.cumsum(toggles, axis=1) % 2).astype(np.float32)
    mask = np.ones((batch_size, seq_len), dtype=np.float32)
    return torch.from_numpy(toggles), torch.from_numpy(parity), torch.from_numpy(mask)


def sample_threshold_reversal(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    thresholds: Tuple[float, float] = (2.0, 3.5),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2 independent channels: continuous stress x_t in [0.05, 0.55].
    When cumulative stress crosses K_c, polarity flips (0 <-> 1) and stress resets modulo K_c.
    """
    x = rng.uniform(0.05, 0.55, size=(batch_size, seq_len, 2)).astype(np.float32)
    y = np.zeros((batch_size, seq_len, 2), dtype=np.float32)
    K = np.array(thresholds, dtype=np.float32)[None, :]  # (1, 2)
    acc = np.zeros((batch_size, 2), dtype=np.float32)
    state = np.zeros((batch_size, 2), dtype=np.float32)

    for t in range(seq_len):
        acc += x[:, t, :]
        flips = acc >= K
        state = np.where(flips, 1.0 - state, state)
        acc = np.where(flips, acc - K, acc)
        y[:, t, :] = state

    mask = np.ones((batch_size, seq_len), dtype=np.float32)
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


def _vdp_rk4_step(x: np.ndarray, y: np.ndarray, kick: np.ndarray, mu: float, dt: float):
    def f(xv, yv):
        dx = mu * (xv - (xv**3) / 3.0 - yv) + kick
        dy = xv / mu
        return dx, dy

    k1x, k1y = f(x, y)
    k2x, k2y = f(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y)
    k3x, k3y = f(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y)
    k4x, k4y = f(x + dt * k3x, y + dt * k3y)
    nx = x + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
    ny = y + (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
    return nx, ny


def sample_relaxation_oscillator(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    mu: float = 3.0,
    dt: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Driven stiff Van der Pol oscillator.
    Input at step t:  [x_t / 2.2, y_t / 2.0, kick_t / 2.5]
    Target at step t: [x_{t+1} / 2.2, y_{t+1} / 2.0]
    """
    # Burn-in 40 steps from random phase so trajectories sit near limit cycle
    x = rng.uniform(-2.0, 2.0, size=(batch_size,)).astype(np.float64)
    y = rng.uniform(-1.5, 1.5, size=(batch_size,)).astype(np.float64)
    zero = np.zeros_like(x)
    for _ in range(40):
        x, y = _vdp_rk4_step(x, y, zero, mu, dt)

    inp = np.zeros((batch_size, seq_len, 3), dtype=np.float32)
    tgt = np.zeros((batch_size, seq_len, 2), dtype=np.float32)

    for t in range(seq_len):
        has_kick = rng.random(batch_size) < 0.06
        kick = np.where(has_kick, rng.uniform(-2.5, 2.5, size=batch_size), 0.0)
        nx, ny = _vdp_rk4_step(x, y, kick, mu, dt)
        # Clip extreme numerical excursions if any
        nx = np.clip(nx, -3.5, 3.5)
        ny = np.clip(ny, -3.5, 3.5)

        inp[:, t, 0] = (x / 2.2).astype(np.float32)
        inp[:, t, 1] = (y / 2.0).astype(np.float32)
        inp[:, t, 2] = (kick / 2.5).astype(np.float32)
        tgt[:, t, 0] = (nx / 2.2).astype(np.float32)
        tgt[:, t, 1] = (ny / 2.0).astype(np.float32)
        x, y = nx, ny

    mask = np.ones((batch_size, seq_len), dtype=np.float32)
    return torch.from_numpy(inp), torch.from_numpy(tgt), torch.from_numpy(mask)


def sample_selective_copy(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    n_items: int = 6,
    vocab_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Selective delayed recall:
    First (seq_len - n_items) steps: random tokens; exactly n_items positions have store_flag=1.
    Last n_items steps: recall_flag=1; model must output the n_items stored tokens in FIFO order.
    """
    assert seq_len >= n_items + 10
    prefix_len = seq_len - n_items
    x = np.zeros((batch_size, seq_len, vocab_size + 2), dtype=np.float32)
    y = np.zeros((batch_size, seq_len), dtype=np.int64)
    mask = np.zeros((batch_size, seq_len), dtype=np.float32)

    for b in range(batch_size):
        tokens = rng.integers(0, vocab_size, size=prefix_len)
        store_pos = np.sort(rng.choice(prefix_len, size=n_items, replace=False))
        for t in range(prefix_len):
            x[b, t, tokens[t]] = 1.0
        for p in store_pos:
            x[b, p, vocab_size] = 1.0  # store flag
        for idx, p in enumerate(store_pos):
            rt = prefix_len + idx
            x[b, rt, vocab_size + 1] = 1.0  # recall flag
            y[b, rt] = tokens[p]
            mask[b, rt] = 1.0

    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)


def sample_batch(
    task_name: str, batch_size: int, seq_len: int, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if task_name == "parity_flipflop":
        return sample_parity_flipflop(batch_size, seq_len, rng)
    if task_name == "threshold_reversal":
        return sample_threshold_reversal(batch_size, seq_len, rng)
    if task_name == "relaxation_oscillator":
        return sample_relaxation_oscillator(batch_size, seq_len, rng)
    if task_name == "selective_copy":
        return sample_selective_copy(batch_size, seq_len, rng)
    raise ValueError(f"Unknown task: {task_name}")
