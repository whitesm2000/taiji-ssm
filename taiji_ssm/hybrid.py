"""Hybrid TaijiPLL / TaijiSSM + Ying Dual-Polarity Attention Language Model."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from .scan import TaijiSSMBlock
from .triton_pll import TaijiPLLBlock
from .ying_attention import YingAttentionBlock


class HybridTaijiLM(nn.Module):
    """Interleaved 1:1 Hybrid Language Model ([Taiji -> YingAttention] x (n_layers // 2))."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        d_ff: int | None = None,
        backbone: Literal["taiji_pll", "taiji_ssm"] = "taiji_pll",
        ying: bool = True,
        use_symplectic_j: bool = True,
        use_head_rmsnorm: bool = False,
        pll_expand: float = 1.5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        blocks = []
        for idx in range(n_layers):
            if idx % 2 == 0:
                if backbone == "taiji_pll":
                    blocks.append(TaijiPLLBlock(d_model, expand=pll_expand, use_conv=True))
                elif backbone == "taiji_ssm":
                    blocks.append(TaijiSSMBlock(d_model, use_conv=True))
                else:
                    raise ValueError(f"Unknown backbone: {backbone}")
            else:
                blocks.append(
                    YingAttentionBlock(
                        d_model,
                        n_heads=n_heads,
                        d_ff=d_ff,
                        ying=ying,
                        use_symplectic_j=use_symplectic_j,
                        use_head_rmsnorm=use_head_rmsnorm,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.emb(idx)
        for blk in self.blocks:
            if isinstance(blk, (TaijiPLLBlock, TaijiSSMBlock)):
                h, _ = blk(h)
            else:
                h = blk(h)
        return self.head(self.ln_f(h))
