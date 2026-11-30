"""Dual-Polarity Symplectic Ying Attention (FlashAttention-compatible).

Computes both standard attractive ("Yang") attention and opposite-polarity ("Yin")
attention via two native O(T)-memory FlashAttention calls using (-Q) K^T = -(Q K^T):
    Attn_Ying(Q, K, V) = softmax(+Q K^T / sqrt(d)) V
                       + lambda_h * softmax(-Q K^T / sqrt(d)) (J V)
adding only H scalar parameters per attention layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def symplectic_j(x: torch.Tensor) -> torch.Tensor:
    """90-degree symplectic rotation J(a, b) = (-b, a) across paired head channels."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, T, D = q.shape
    half = D // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)
    cos = ang.cos()[None, None, :, :].to(q.dtype)
    sin = ang.sin()[None, None, :, :].to(q.dtype)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t[..., :half] * cos - t[..., half:] * sin, t[..., :half] * sin + t[..., half:] * cos], dim=-1)

    return _rot(q), _rot(k)


class YingAttentionBlock(nn.Module):
    """Causal RoPE Attention Block with optional Dual-Polarity Ying branch.

    Args:
        d_model: Hidden width.
        n_heads: Number of attention heads.
        d_ff: Feed-forward inner dimension (defaults to 2 * d_model).
        ying: Enable opposite-polarity softmax(-S) branch.
        use_symplectic_j: Apply 90-deg symplectic rotation J to Yin values.
        use_head_rmsnorm: Apply per-head RMSNorm (recommended for retrieval/PI tasks).
        lambda_init: Initial value of per-head scalar ying_lambda (0.20 for LM, 0.0 w/ RMSNorm).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int | None = None,
        ying: bool = True,
        use_symplectic_j: bool = True,
        use_head_rmsnorm: bool = False,
        lambda_init: float = 0.20,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ying = ying
        self.use_symplectic_j = use_symplectic_j
        ff = d_ff if d_ff is not None else 2 * d_model

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.head_norm = RMSNorm(self.head_dim) if use_head_rmsnorm else None
        if ying:
            self.ying_lambda = nn.Parameter(torch.full((1, n_heads, 1, 1), lambda_init))
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(), nn.Linear(ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = apply_rope(q, k)

        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.ying:
            v_yin = symplectic_j(v) if self.use_symplectic_j else v
            a_yin = F.scaled_dot_product_attention(-q, k, v_yin, is_causal=True)
            a = a + self.ying_lambda.to(a.dtype) * a_yin
        if self.head_norm is not None:
            a = self.head_norm(a)

        x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.ff(self.ln2(x))
        return x
