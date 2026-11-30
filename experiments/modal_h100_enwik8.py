"""Wave 8 (Modal Hopper Cloud Validation): Triton Fused TaijiPLL + Official Mamba-2 + 16M enwik8 Scaling.

Run:
  Smoke / warm steady-state throughput benchmark:
    modal run experiments/modal_h100_enwik8.py --mode smoke

  Full validation (fanned out across parallel Hopper GPUs):
    modal run experiments/modal_h100_enwik8.py --mode full
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

app = modal.App("yicell-taiji-validation")

# Pre-baked CUDA image with PyTorch 2.7 (cxx11abiTRUE), Triton, and prebuilt mamba-ssm + causal-conv1d wheels
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .pip_install(
        "torch==2.7.1",
        "numpy>=1.26",
        "einops",
        "packaging",
        "transformers>=4.46,<5.0",
    )
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl",
        extra_options="--no-deps",
    )
)

vol = modal.Volume.from_name("yicell-validation-data", create_if_missing=True)
DATA_DIR = Path("/data")


# ==============================================================================
# 1. Custom Hand-Written Triton Fused Closed-Loop TaijiPLL Kernels (top-level)
# ==============================================================================

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

if triton is not None:
    @triton.jit
    def _taiji_pll_fwd_kernel(
        gp_ptr, z_ptr, st_ptr, ct_ptr,
        ws_ptr, wc_ptr, alpha_ptr, h0s_ptr, h0c_ptr,
        os_ptr, oc_ptr,
        B, T, P,
        stride_b, stride_t, stride_p,
        BLOCK_P: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_p = tl.program_id(1)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs_p < P

        ws = tl.load(ws_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        wc = tl.load(wc_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(h0s_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(h0c_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)

        base = pid_b * stride_b + offs_p * stride_p
        for t in range(0, T):
            idx = base + t * stride_t
            gp = tl.load(gp_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            st = tl.load(st_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            ct = tl.load(ct_ptr + idx, mask=mask, other=0.0).to(tl.float32)

            r2 = s * s + c * c
            phi = gp + ws * s + wc * c + alpha * r2
            co = tl.cos(phi)
            si = tl.sin(phi)
            s_rot = co * s - si * c
            c_rot = si * s + co * c
            d = 1.0 - z
            s = d * s_rot + z * st
            c = d * c_rot + z * ct

            tl.store(os_ptr + idx, s, mask=mask)
            tl.store(oc_ptr + idx, c, mask=mask)

    @triton.jit
    def _taiji_pll_bwd_kernel(
        gp_ptr, z_ptr, st_ptr, ct_ptr,
        ws_ptr, wc_ptr, alpha_ptr, h0s_ptr, h0c_ptr,
        os_ptr, oc_ptr,
        dos_ptr, doc_ptr,
        dgp_ptr, dz_ptr, dst_ptr, dct_ptr,
        dws_b_ptr, dwc_b_ptr, dalpha_b_ptr, dh0s_b_ptr, dh0c_b_ptr,
        B, T, P,
        stride_b, stride_t, stride_p,
        BLOCK_P: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_p = tl.program_id(1)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs_p < P

        ws = tl.load(ws_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        wc = tl.load(wc_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        alpha = tl.load(alpha_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        h0s = tl.load(h0s_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)
        h0c = tl.load(h0c_ptr + offs_p, mask=mask, other=0.0).to(tl.float32)

        ds_next = tl.zeros([BLOCK_P], dtype=tl.float32)
        dc_next = tl.zeros([BLOCK_P], dtype=tl.float32)
        acc_ws = tl.zeros([BLOCK_P], dtype=tl.float32)
        acc_wc = tl.zeros([BLOCK_P], dtype=tl.float32)
        acc_alpha = tl.zeros([BLOCK_P], dtype=tl.float32)

        base = pid_b * stride_b + offs_p * stride_p
        for rev in range(0, T):
            t = T - 1 - rev
            idx = base + t * stride_t

            # Load previous state (s, c)
            if t > 0:
                prev_idx = base + (t - 1) * stride_t
                s = tl.load(os_ptr + prev_idx, mask=mask, other=0.0).to(tl.float32)
                c = tl.load(oc_ptr + prev_idx, mask=mask, other=0.0).to(tl.float32)
            else:
                s = h0s
                c = h0c

            gp = tl.load(gp_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            st = tl.load(st_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            ct = tl.load(ct_ptr + idx, mask=mask, other=0.0).to(tl.float32)

            ds = tl.load(dos_ptr + idx, mask=mask, other=0.0).to(tl.float32) + ds_next
            dc = tl.load(doc_ptr + idx, mask=mask, other=0.0).to(tl.float32) + dc_next

            r2 = s * s + c * c
            phi = gp + ws * s + wc * c + alpha * r2
            co = tl.cos(phi)
            si = tl.sin(phi)
            s_rot = co * s - si * c
            c_rot = si * s + co * c
            d = 1.0 - z

            dst = z * ds
            dct = z * dc
            dz = ds * (st - s_rot) + dc * (ct - c_rot)

            ds_rot = d * ds
            dc_rot = d * dc
            dphi = -ds_rot * c_rot + dc_rot * s_rot

            tl.store(dgp_ptr + idx, dphi, mask=mask)
            tl.store(dz_ptr + idx, dz, mask=mask)
            tl.store(dst_ptr + idx, dst, mask=mask)
            tl.store(dct_ptr + idx, dct, mask=mask)

            acc_ws += dphi * s
            acc_wc += dphi * c
            acc_alpha += dphi * r2

            ds_next = (co * ds_rot + si * dc_rot) + dphi * (ws + 2.0 * alpha * s)
            dc_next = (-si * ds_rot + co * dc_rot) + dphi * (wc + 2.0 * alpha * c)

        # Store per-batch parameter grads to (B, P) buffer, reduced cleanly in PyTorch
        bp_idx = pid_b * P + offs_p
        tl.store(dws_b_ptr + bp_idx, acc_ws, mask=mask)
        tl.store(dwc_b_ptr + bp_idx, acc_wc, mask=mask)
        tl.store(dalpha_b_ptr + bp_idx, acc_alpha, mask=mask)
        tl.store(dh0s_b_ptr + bp_idx, ds_next, mask=mask)
        tl.store(dh0c_b_ptr + bp_idx, dc_next, mask=mask)


# ==============================================================================
# Remote Helpers & Models (imported inside Modal GPU container)
# ==============================================================================

def _build_remote_code():
    """Define models, datasets, and runners inside the GPU container."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _TaijiPLLFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gp, z, st, ct, ws, wc, alpha, h0s, h0c):
            gp = gp.contiguous().float()
            z = z.contiguous().float()
            st = st.contiguous().float()
            ct = ct.contiguous().float()
            ws = ws.contiguous().float()
            wc = wc.contiguous().float()
            alpha = alpha.contiguous().float()
            h0s = h0s.contiguous().float()
            h0c = h0c.contiguous().float()

            B, T, P = gp.shape
            os = torch.empty_like(gp)
            oc = torch.empty_like(gp)
            BLOCK_P = 64
            grid = (B, triton.cdiv(P, BLOCK_P))
            _taiji_pll_fwd_kernel[grid](
                gp, z, st, ct, ws, wc, alpha, h0s, h0c, os, oc,
                B, T, P, gp.stride(0), gp.stride(1), gp.stride(2),
                BLOCK_P=BLOCK_P,
            )
            ctx.save_for_backward(gp, z, st, ct, ws, wc, alpha, h0s, h0c, os, oc)
            return os, oc

        @staticmethod
        def backward(ctx, dos, doc):
            gp, z, st, ct, ws, wc, alpha, h0s, h0c, os, oc = ctx.saved_tensors
            dos = dos.contiguous().float()
            doc = doc.contiguous().float()
            B, T, P = gp.shape

            dgp = torch.empty_like(gp)
            dz = torch.empty_like(z)
            dst = torch.empty_like(st)
            dct = torch.empty_like(ct)
            dws_b = torch.empty((B, P), device=gp.device, dtype=torch.float32)
            dwc_b = torch.empty((B, P), device=gp.device, dtype=torch.float32)
            dalpha_b = torch.empty((B, P), device=gp.device, dtype=torch.float32)
            dh0s_b = torch.empty((B, P), device=gp.device, dtype=torch.float32)
            dh0c_b = torch.empty((B, P), device=gp.device, dtype=torch.float32)

            BLOCK_P = 64
            grid = (B, triton.cdiv(P, BLOCK_P))
            _taiji_pll_bwd_kernel[grid](
                gp, z, st, ct, ws, wc, alpha, h0s, h0c, os, oc, dos, doc,
                dgp, dz, dst, dct, dws_b, dwc_b, dalpha_b, dh0s_b, dh0c_b,
                B, T, P, gp.stride(0), gp.stride(1), gp.stride(2),
                BLOCK_P=BLOCK_P,
            )
            return (
                dgp, dz, dst, dct,
                dws_b.sum(dim=0), dwc_b.sum(dim=0), dalpha_b.sum(dim=0),
                dh0s_b.sum(dim=0), dh0c_b.sum(dim=0),
            )

    def taiji_pll_triton(gp, z, st, ct, ws, wc, alpha, h0s, h0c):
        return _TaijiPLLFunction.apply(gp, z, st, ct, ws, wc, alpha, h0s, h0c)

    def taiji_pll_reference(gp, z, st, ct, ws, wc, alpha, h0s, h0c):
        B, T, P = gp.shape
        s = h0s.unsqueeze(0).expand(B, P)
        c = h0c.unsqueeze(0).expand(B, P)
        os_l, oc_l = [], []
        for t in range(T):
            r2 = s * s + c * c
            phi = gp[:, t] + ws * s + wc * c + alpha * r2
            co, si = torch.cos(phi), torch.sin(phi)
            s_rot = co * s - si * c
            c_rot = si * s + co * c
            d = 1.0 - z[:, t]
            s = d * s_rot + z[:, t] * st[:, t]
            c = d * c_rot + z[:, t] * ct[:, t]
            os_l.append(s)
            oc_l.append(c)
        return torch.stack(os_l, dim=1), torch.stack(oc_l, dim=1)

    # ------------------------------------------------------------------
    # 2. Building Blocks (TaijiPLL, Mamba2, YingAttn, DiffAttn, StdAttn)
    # ------------------------------------------------------------------
    class TaijiPLLBlock(nn.Module):
        """Fused Triton Closed-Loop Taiji SO(2) + Wu Ji Bi Fan alpha*r^2 block."""

        def __init__(self, d_model: int, expand: float = 1.0, use_conv: bool = True, dropout: float = 0.0):
            super().__init__()
            P = max(16, int((d_model * expand) // 2))
            self.d_model = d_model
            self.n_pairs = P
            self.use_conv = use_conv
            self.ln = nn.LayerNorm(d_model)
            self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3) if use_conv else None
            # Single parallel GEMM: [g_phi (P), g_z (P), g_s (P), g_c (P), g_out (2P)] = 6P
            self.in_proj = nn.Linear(d_model, 6 * P)
            # Closed-loop per-pair PLL parameters (all kept in Triton SRAM registers!)
            self.ws = nn.Parameter(torch.zeros(P))
            self.wc = nn.Parameter(torch.zeros(P))
            self.alpha_raw = nn.Parameter(torch.full((P,), -2.2))  # softplus ~ 0.10
            self.h0s = nn.Parameter(torch.full((P,), 0.5))
            self.h0c = nn.Parameter(torch.zeros(P))
            self.out_proj = nn.Linear(2 * P, d_model)
            self.drop = nn.Dropout(dropout)
            with torch.no_grad():
                self.in_proj.weight[0:P].mul_(0.25)
                self.in_proj.bias[0:P].zero_()
                self.in_proj.bias[P : 2 * P].fill_(-1.8)

        def forward(self, x: torch.Tensor, state=None):
            B, T, C = x.shape
            P = self.n_pairs
            h = self.ln(x)
            conv_state = None
            if self.conv is not None:
                if state is not None and state[2] is not None:
                    cat = torch.cat([state[2], h.transpose(1, 2)], dim=2)
                    conv_state = cat[:, :, -3:].detach()
                    h = F.silu(F.conv1d(cat, self.conv.weight, self.conv.bias, groups=C).transpose(1, 2))
                else:
                    ht = h.transpose(1, 2)
                    conv_state = (ht[:, :, -3:] if T >= 3 else torch.cat([ht.new_zeros(B, C, 3 - T), ht], dim=2)).detach()
                    h = F.silu(self.conv(ht)[:, :, :T].transpose(1, 2))

            proj = self.in_proj(h)
            gp, gz, gs, gc, gout = torch.split(proj, [P, P, P, P, 2 * P], dim=-1)
            z = torch.sigmoid(gz)
            st = torch.tanh(gs)
            ct = torch.tanh(gc)
            alpha = F.softplus(self.alpha_raw)

            if state is None and x.is_cuda:
                os, oc = taiji_pll_triton(gp, z, st, ct, self.ws, self.wc, alpha, self.h0s, self.h0c)
            else:
                s = self.h0s.unsqueeze(0).expand(B, P) if state is None else state[0]
                c = self.h0c.unsqueeze(0).expand(B, P) if state is None else state[1]
                os_l, oc_l = [], []
                for t in range(T):
                    r2 = s * s + c * c
                    phi = gp[:, t] + self.ws * s + self.wc * c + alpha * r2
                    co, si = torch.cos(phi), torch.sin(phi)
                    s_rot = co * s - si * c
                    c_rot = si * s + co * c
                    d = 1.0 - z[:, t]
                    s = d * s_rot + z[:, t] * st[:, t]
                    c = d * c_rot + z[:, t] * ct[:, t]
                    os_l.append(s)
                    oc_l.append(c)
                os = torch.stack(os_l, dim=1)
                oc = torch.stack(oc_l, dim=1)

            sc = torch.cat([os, oc], dim=-1).to(x.dtype)
            out = x + self.drop(self.out_proj(sc * F.silu(gout)))
            return out, (os[:, -1].detach(), oc[:, -1].detach(), conv_state)

    def _apply_rope(q, k):
        _, _, T, D = q.shape
        half = D // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
        pos = torch.arange(T, device=q.device, dtype=torch.float32)
        ang = torch.outer(pos, inv_freq)
        cos = ang.cos()[None, None, :, :].to(q.dtype)
        sin = ang.sin()[None, None, :, :].to(q.dtype)
        def rot(t):
            return torch.cat([t[..., :half] * cos - t[..., half:] * sin, t[..., :half] * sin + t[..., half:] * cos], dim=-1)
        return rot(q), rot(k)

    def _symplectic_j(x):
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    class CausalAttnBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, ying: bool = False):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.ying = ying
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            if ying:
                self.ying_lambda = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.20))
            self.ln2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x):
            B, T, C = x.shape
            h = self.ln1(x)
            qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            q, k = _apply_rope(q, k)
            if not self.ying:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                a_yang = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                a_yin = F.scaled_dot_product_attention(-q, k, _symplectic_j(v), is_causal=True)
                a = a_yang + self.ying_lambda.to(a_yang.dtype) * a_yin
            x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
            x = x + self.ff(self.ln2(x))
            return x

    class DiffAttnBlock(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, layer_idx: int = 0):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.half_hd = self.head_dim // 2
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.lam_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
            self.lam_q1 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
            self.lam_k1 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
            self.lam_q2 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
            self.lam_k2 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
            self.subln = nn.LayerNorm(self.head_dim)
            self.ln2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        def forward(self, x):
            B, T, C = x.shape
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(B, T, 2 * self.n_heads, self.half_hd).transpose(1, 2)
            k = k.view(B, T, 2 * self.n_heads, self.half_hd).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k)
            a1 = F.scaled_dot_product_attention(q[:, :self.n_heads], k[:, :self.n_heads], v, is_causal=True)
            a2 = F.scaled_dot_product_attention(q[:, self.n_heads:], k[:, self.n_heads:], v, is_causal=True)
            lam = (torch.exp((self.lam_q1 * self.lam_k1).sum()) - torch.exp((self.lam_q2 * self.lam_k2).sum()) + self.lam_init).to(a1.dtype)
            attn = self.subln(a1 - lam * a2) * (1.0 - self.lam_init)
            x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, T, C))
            x = x + self.ff(self.ln2(x))
            return x

    from mamba_ssm import Mamba2

    class Mamba2Block(nn.Module):
        def __init__(self, d_model: int, d_state: int = 64, headdim: int = 32, expand: int = 2):
            super().__init__()
            self.ln = nn.LayerNorm(d_model)
            # Ensure (d_model * expand) divisible by headdim
            hd = headdim
            while (d_model * expand) % hd != 0 and hd > 8:
                hd //= 2
            self.mamba = Mamba2(d_model=d_model, d_state=d_state, d_conv=4, expand=expand, headdim=hd)

        def forward(self, x):
            return x + self.mamba(self.ln(x))

    class ScaleLM(nn.Module):
        def __init__(self, vocab_size: int, d_model: int, schedule: List[str], n_heads: int = 8, d_ff: Optional[int] = None, pll_expand: float = 1.5):
            super().__init__()
            self.d_model = d_model
            ff = d_ff if d_ff is not None else 2 * d_model
            self.emb = nn.Embedding(vocab_size, d_model)
            blocks = []
            for idx, kind in enumerate(schedule):
                if kind == "attn":
                    blocks.append(CausalAttnBlock(d_model, n_heads, ff, ying=False))
                elif kind == "ying":
                    blocks.append(CausalAttnBlock(d_model, n_heads, ff, ying=True))
                elif kind == "diff":
                    blocks.append(DiffAttnBlock(d_model, n_heads, ff, layer_idx=idx))
                elif kind == "mamba2":
                    blocks.append(Mamba2Block(d_model))
                elif kind == "taiji_pll":
                    blocks.append(TaijiPLLBlock(d_model, expand=pll_expand, use_conv=True))
                else:
                    raise ValueError(kind)
            self.blocks = nn.ModuleList(blocks)
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, idx: torch.Tensor):
            h = self.emb(idx)
            for blk in self.blocks:
                if isinstance(blk, TaijiPLLBlock):
                    h, _ = blk(h)
                else:
                    h = blk(h)
            return self.head(self.ln_f(h))

    def count_params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    def build_scale_lm(name: str, target_params: int = 16_000_000) -> Tuple[nn.Module, int]:
        schedules = {
            "Transformer-Std": ["attn"] * 8,
            "Transformer-Diff": ["diff"] * 8,
            "Mamba2-8L": ["mamba2"] * 8,
            "TaijiPLL-8L": ["taiji_pll"] * 8,
            "Hybrid-Mamba2-Attn": ["mamba2", "attn"] * 4,
            "Hybrid-Mamba2-Ying": ["mamba2", "ying"] * 4,
            "Hybrid-TaijiPLL-Std": ["taiji_pll", "attn"] * 4,
            "Hybrid-TaijiPLL-Ying": ["taiji_pll", "ying"] * 4,
        }
        sched = schedules[name]
        n_attn = sum(1 for k in sched if k in ("attn", "ying", "diff"))
        best_cfg, best_diff = (512, 1024), 10**12
        # Attention models use d in {384, 512, 640} so head_dim & half_hd are multiples of 8 (FlashAttention)
        d_grid = [384, 512, 640] if n_attn > 0 else list(range(480, 625, 16))
        for d in d_grid:
            if n_attn > 0:
                base_n = count_params(ScaleLM(256, d, sched, n_heads=8, d_ff=2 * d))
                # Each +1 in d_ff adds n_attn * (2*d + 1) params (Linear(d,ff) + Linear(ff,d))
                per_ff = n_attn * (2 * d + 1)
                est_ff = int(round((2 * d + (target_params - base_n) / per_ff) / 64.0)) * 64
                if d <= est_ff <= 4 * d:
                    n = count_params(ScaleLM(256, d, sched, n_heads=8, d_ff=est_ff))
                    if abs(n - target_params) < best_diff:
                        best_diff, best_cfg = abs(n - target_params), (d, est_ff)
            else:
                n = count_params(ScaleLM(256, d, sched, n_heads=8, d_ff=2 * d))
                if abs(n - target_params) < best_diff:
                    best_diff, best_cfg = abs(n - target_params), (d, 2 * d)
        m = ScaleLM(256, best_cfg[0], sched, n_heads=8, d_ff=best_cfg[1])
        return m, count_params(m)

    # Small ~45K seq models for Task B & UCI HAR comparison (TaijiPLL vs Mamba2!)
    class SmallSeqWrapper(nn.Module):
        def __init__(self, kind: str, input_dim: int, d_model: int, output_dim: int, use_conv: bool = True):
            super().__init__()
            self.kind = kind
            self.in_proj = nn.Linear(input_dim, d_model)
            if kind == "TaijiPLL":
                self.blocks = nn.ModuleList([TaijiPLLBlock(d_model, expand=1.0, use_conv=use_conv) for _ in range(2)])
            elif kind == "Mamba2":
                self.blocks = nn.ModuleList([Mamba2Block(d_model, d_state=32, headdim=16, expand=2) for _ in range(2)])
            else:
                raise ValueError(kind)
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, output_dim)

        def forward(self, x, state=None):
            h = self.in_proj(x)
            ns = []
            for i, blk in enumerate(self.blocks):
                if isinstance(blk, TaijiPLLBlock):
                    h, s_i = blk(h, state=None if state is None else state[i])
                    ns.append(s_i)
                else:
                    h = blk(h)
            return self.head(self.ln_f(h)), (ns if ns else None)

    def build_small_seq(kind: str, input_dim: int, output_dim: int, target_params: int = 45000, use_conv: bool = True):
        step = 8 if kind == "Mamba2" else 2
        best_d, best_diff = 32, 10**9
        for d in range(24, 160, step):
            n = count_params(SmallSeqWrapper(kind, input_dim, d, output_dim, use_conv=use_conv))
            if abs(n - target_params) < best_diff:
                best_diff, best_d = abs(n - target_params), d
        m = SmallSeqWrapper(kind, input_dim, best_d, output_dim, use_conv=use_conv)
        return m, count_params(m)

    return {
        "taiji_pll_triton": taiji_pll_triton,
        "taiji_pll_reference": taiji_pll_reference,
        "build_scale_lm": build_scale_lm,
        "build_small_seq": build_small_seq,
        "count_params": count_params,
    }


def _ensure_enwik8() -> Tuple[Any, Any, Any]:
    """Download official 100MB enwik8 into Modal Volume once; standard 90M/5M/5M split."""
    import urllib.request
    import zipfile
    import numpy as np

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = DATA_DIR / "enwik8"
    if not bin_path.exists() or bin_path.stat().st_size < 99_000_000:
        zip_path = DATA_DIR / "enwik8.zip"
        for url in ("https://data.deepai.org/enwik8.zip", "https://mattmahoney.net/dc/enwik8.zip"):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as f:
                    f.write(resp.read())
                break
            except Exception as e:
                print(f"Download attempt failed for {url}: {e}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("enwik8", DATA_DIR)
        vol.commit()
    raw = np.fromfile(str(bin_path), dtype=np.uint8).astype(np.int64)
    return raw[:90_000_000], raw[90_000_000:95_000_000], raw[95_000_000:100_000_000]


@app.function(image=image, gpu="H100", timeout=600, volumes={"/data": vol})
def run_smoke_gpu() -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    ns = _build_remote_code()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    # 1. Exact forward + backward gradcheck of Triton TaijiPLL vs PyTorch reference
    torch.manual_seed(0)
    B, T, P = 4, 64, 96
    inputs_a = [
        (torch.randn(B, T, P, device=dev) * 0.4).requires_grad_(True),
        torch.sigmoid(torch.randn(B, T, P, device=dev) - 1.5).detach().requires_grad_(True),
        torch.tanh(torch.randn(B, T, P, device=dev)).detach().requires_grad_(True),
        torch.tanh(torch.randn(B, T, P, device=dev)).detach().requires_grad_(True),
        (torch.randn(P, device=dev) * 0.2).requires_grad_(True),
        (torch.randn(P, device=dev) * 0.2).requires_grad_(True),
        (torch.rand(P, device=dev) * 0.2).requires_grad_(True),
        torch.full((P,), 0.5, device=dev, requires_grad=True),
        torch.zeros(P, device=dev, requires_grad=True),
    ]
    inputs_b = [t.detach().clone().requires_grad_(True) for t in inputs_a]

    os_t, oc_t = ns["taiji_pll_triton"](*inputs_a)
    os_r, oc_r = ns["taiji_pll_reference"](*inputs_b)
    fwd_err = max((os_t - os_r).abs().max().item(), (oc_t - oc_r).abs().max().item())

    g_os = torch.randn_like(os_t)
    g_oc = torch.randn_like(oc_t)
    (os_t * g_os + oc_t * g_oc).sum().backward()
    (os_r * g_os + oc_r * g_oc).sum().backward()
    names = ["gp", "z", "st", "ct", "ws", "wc", "alpha", "h0s", "h0c"]
    bwd_errs = {n: float((a.grad - b.grad).abs().max().item()) for n, a, b in zip(names, inputs_a, inputs_b)}
    max_bwd_err = max(bwd_errs.values())
    print(f"Triton TaijiPLL verify: fwd_err={fwd_err:.2e}, max_bwd_err={max_bwd_err:.2e}, per_grad={bwd_errs}")
    assert fwd_err < 1e-4 and max_bwd_err < 2e-3, f"Grad mismatch! fwd={fwd_err}, bwd={bwd_errs}"

    # 2. Download/verify official 100MB enwik8 in Volume
    tr, dv, te = _ensure_enwik8()
    print(f"Official enwik8 ready: train={len(tr)}, dev={len(dv)}, test={len(te)}")

    # 3. Benchmark parameter parity + warm steady-state H100 bf16 throughput (tokens/sec) for all 8 ~16M models
    models = [
        "Transformer-Std",
        "Transformer-Diff",
        "Mamba2-8L",
        "TaijiPLL-8L",
        "Hybrid-Mamba2-Attn",
        "Hybrid-Mamba2-Ying",
        "Hybrid-TaijiPLL-Std",
        "Hybrid-TaijiPLL-Ying",
    ]
    x = torch.randint(0, 256, (32, 512), device=dev)
    y = torch.randint(0, 256, (32, 512), device=dev)
    bench = []
    for name in models:
        m, n_p = ns["build_scale_lm"](name, 16_000_000)
        m = m.to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        for _ in range(10):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(40):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 40 * 1000
        tok_s = int((32 * 512) / (ms / 1000.0))
        row = {"model": name, "d_model": m.d_model, "params": n_p, "ms_per_step": round(ms, 2), "tok_per_sec": tok_s}
        bench.append(row)
        print(f"  {name:22s} d={m.d_model:3d} params={n_p:9d} | {ms:6.2f} ms/step | {tok_s:8d} tok/s")

    return {"gpu": torch.cuda.get_device_name(0), "fwd_err": fwd_err, "max_bwd_err": max_bwd_err, "bwd_errs": bwd_errs, "bench": bench}


@app.function(image=image, gpu="H100", timeout=1800, volumes={"/data": vol})
def run_enwik8_16m_one(model_name: str, seed: int, steps: int = 3500) -> Dict[str, Any]:
    """Train one ~16M-param 8-layer model on official 90M enwik8 (bf16, T=512, eval T=512 & 4x OOD T=2048)."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ns = _build_remote_code()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_arr, dev_arr, test_arr = _ensure_enwik8()
    m, n_params = ns["build_scale_lm"](model_name, 16_000_000)
    m = m.to(dev)

    B, T = 32, 512  # 16,384 bytes/step -> 3500 steps = 57.3M unique bytes (0.64 epochs, zero memorization!)
    lr = 1.5e-3
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 150

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(seed * 4099 + 17)

    def sample_chunk(arr, bs, seq_len, r):
        idx = r.integers(0, len(arr) - seq_len - 1, size=bs)
        x = np.stack([arr[i : i + seq_len] for i in idx])
        y = np.stack([arr[i + 1 : i + seq_len + 1] for i in idx])
        return torch.from_numpy(x).to(dev, non_blocking=True), torch.from_numpy(y).to(dev, non_blocking=True)

    # Fixed held-out eval sets on official dev/test splits
    eval_512 = [sample_chunk(test_arr, 32, 512, np.random.default_rng(70000 + i)) for i in range(8)]
    eval_2048 = [sample_chunk(test_arr, 8, 2048, np.random.default_rng(80000 + i)) for i in range(8)]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    m.train()
    curve = []
    for step in range(1, steps + 1):
        x, y = sample_chunk(train_arr, B, T, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (500, 1000, 2000, 3000, steps):
            curve.append((step, round(float(loss.item()) / math.log(2), 4)))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    tok_per_sec = int((steps * B * T) / elapsed)

    m.eval()
    with torch.no_grad():
        l512_vals = []
        for ex, ey in eval_512:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l512_vals.append(F.cross_entropy(m(ex).reshape(-1, 256), ey.reshape(-1)).item())
        l2048_vals = []
        for ex, ey in eval_2048:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l2048_vals.append(F.cross_entropy(m(ex).reshape(-1, 256), ey.reshape(-1)).item())

    bpc512 = float(np.mean(l512_vals)) / math.log(2)
    bpc2048 = float(np.mean(l2048_vals)) / math.log(2)
    res = {
        "task": "enwik8_16m",
        "model": model_name,
        "seed": seed,
        "d_model": m.d_model,
        "params": n_params,
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "tok_per_sec": tok_per_sec,
        "train_curve": curve,
        "metrics": {"bpc_T512": round(bpc512, 4), "bpc_T2048": round(bpc2048, 4)},
    }
    print(f"[DONE] {model_name:22s} seed={seed} p={n_params:8d} time={elapsed:5.1f}s ({tok_per_sec:7d} tok/s) | BPC512={bpc512:.4f} BPC2048={bpc2048:.4f}")
    return res


@app.function(image=image, gpu="H100", timeout=900, volumes={"/data": vol})
def run_small_mamba2_vs_taijipll() -> List[Dict[str, Any]]:
    """Run Mamba2 vs Triton TaijiPLL (~45K params, 3 seeds) on Task B OOD T=256 and UCI HAR Walking."""
    import subprocess
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ns = _build_remote_code()
    dev = torch.device("cuda")
    runs = []

    # --- Task B: Hidden Threshold Reversal (identical RNG & thresholds (2.0, 3.5) to local suite!) ---
    def sample_tb(bs, seq_len, rng):
        x = rng.uniform(0.05, 0.55, size=(bs, seq_len, 2)).astype(np.float32)
        y = np.zeros((bs, seq_len, 2), dtype=np.float32)
        K = np.array([[2.0, 3.5]], dtype=np.float32)
        acc = np.zeros((bs, 2), dtype=np.float32)
        st = np.zeros((bs, 2), dtype=np.float32)
        for t in range(seq_len):
            acc += x[:, t, :]
            flips = acc >= K
            st = np.where(flips, 1.0 - st, st)
            acc = np.where(flips, acc - K, acc)
            y[:, t, :] = st
        return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)

    eval64 = sample_tb(256, 64, np.random.default_rng(10100))
    eval256 = sample_tb(256, 256, np.random.default_rng(10101))

    for kind in ["Mamba2", "TaijiPLL"]:
        for seed in [0, 1, 2]:
            torch.manual_seed(seed); np.random.seed(seed)
            m, n_p = ns["build_small_seq"](kind, 2, 2, 45000, use_conv=False)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1200, eta_min=3e-4)
            rng = np.random.default_rng(seed * 997 + 31)
            t0 = time.perf_counter()
            m.train()
            for _ in range(1200):
                x, y = sample_tb(64, 64, rng)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(m(x)[0], y)
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            m.eval()
            with torch.no_grad():
                p64 = (m(eval64[0])[0] > 0).float()
                p256 = (m(eval256[0])[0] > 0).float()
                a64 = (p64 == eval64[1]).float().mean().item()
                a256 = (p256 == eval256[1]).float().mean().item()
                tail256 = (p256[:, -64:] == eval256[1][:, -64:]).float().mean().item()
            runs.append({"task": "threshold_reversal", "model": kind, "seed": seed, "params": n_p, "elapsed_s": round(elapsed, 2),
                         "metrics": {"acc_T64": a64, "acc_T256": a256, "tail_acc_T256": tail256}})
            print(f"[TaskB] {kind:10s} seed={seed} p={n_p:5d} time={elapsed:4.1f}s | T64={a64:.4f} T256={a256:.4f} tail256={tail256:.4f}")

    # --- UCI HAR Real Human Walking 32-Step IMU Rollout ---
    har_dir = DATA_DIR / "uci_har" / "UCI HAR Dataset"
    if not har_dir.exists():
        import urllib.request
        import zipfile
        (DATA_DIR / "uci_har").mkdir(parents=True, exist_ok=True)
        z = DATA_DIR / "uci_har" / "uci_har.zip"
        req = urllib.request.Request("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(z, "wb") as f:
            f.write(resp.read())
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(DATA_DIR / "uci_har")
        with zipfile.ZipFile(DATA_DIR / "uci_har" / "UCI HAR Dataset.zip", "r") as zf:
            zf.extractall(DATA_DIR / "uci_har")
        vol.commit()

    sigs = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z"]
    def load_s(sp):
        arrs = [np.loadtxt(har_dir / sp / "Inertial Signals" / f"{s}_{sp}.txt", dtype=np.float32) for s in sigs]
        X = np.stack(arrs, axis=-1)
        y = np.loadtxt(har_dir / sp / f"y_{sp}.txt", dtype=np.int64) - 1
        return X, y
    X_tr, y_tr = load_s("train")
    X_te, y_te = load_s("test")
    mu, sd = X_tr.mean(axis=(0, 1), keepdims=True), X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    walk_tr = torch.from_numpy(((X_tr - mu) / sd)[y_tr < 3]).to(dev)
    walk_te = torch.from_numpy(((X_te - mu) / sd)[y_te < 3][:256]).to(dev)

    for kind in ["Mamba2", "TaijiPLL"]:
        for seed in [0, 1, 2]:
            torch.manual_seed(seed); np.random.seed(seed)
            m, n_p = ns["build_small_seq"](kind, 6, 6, 45000, use_conv=True)
            m = m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800, eta_min=2.5e-4)
            rng = np.random.default_rng(seed * 709 + 5)
            t0 = time.perf_counter()
            m.train()
            for _ in range(800):
                idx = rng.integers(0, len(walk_tr), size=64)
                xb = walk_tr[idx]
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(m(xb[:, :-1])[0], xb[:, 1:])
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            m.eval()
            with torch.no_grad():
                pred_tf = m(walk_te[:, :-1])[0]
                mse1 = F.mse_loss(pred_tf[:, 95:], walk_te[:, 96:]).item()
                # Closed-loop 32-step rollout (step-by-step for TaijiPLL, prefix replay for Mamba2)
                preds = []
                if kind == "TaijiPLL":
                    ow, st = m(walk_te[:, :96])
                    cur = ow[:, -1]
                    preds.append(cur)
                    for _ in range(31):
                        os_step, st = m(cur.unsqueeze(1), state=st)
                        cur = os_step[:, -1]
                        preds.append(cur)
                else:
                    buf = walk_te[:, :96].clone()
                    cur = m(buf)[0][:, -1]
                    preds.append(cur)
                    for _ in range(31):
                        buf = torch.cat([buf, cur.unsqueeze(1)], dim=1)
                        cur = m(buf)[0][:, -1]
                        preds.append(cur)
                pred_r = torch.stack(preds, dim=1).clamp(-10.0, 10.0)
                true_r = walk_te[:, 96:]
                mse32 = F.mse_loss(pred_r, true_r).item()
                cos = F.cosine_similarity(pred_r.reshape(len(walk_te), -1), true_r.reshape(len(walk_te), -1), dim=-1).mean().item()
            runs.append({"task": "uci_har_walk_forecast", "model": kind, "seed": seed, "params": n_p, "elapsed_s": round(elapsed, 2),
                         "metrics": {"mse_1step": mse1, "mse_rollout32": mse32, "waveform_cos": cos}})
            print(f"[UCIWalk] {kind:10s} seed={seed} p={n_p:5d} time={elapsed:4.1f}s | mse1={mse1:.4f} mse32={mse32:.4f} cos={cos:.4f}")

    return runs


@app.local_entrypoint()
def main(mode: str = "smoke", steps: int = 3500):
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        res = run_smoke_gpu.remote()
        (out_dir / "wave8_modal_smoke.json").write_text(json.dumps(res, indent=2))
        print("\n=== SMOKE PASSED ===")
        print(json.dumps(res, indent=2))
        return

    if mode == "full":
        models = [
            "Transformer-Std",
            "Transformer-Diff",
            "Mamba2-8L",
            "TaijiPLL-8L",
            "Hybrid-Mamba2-Attn",
            "Hybrid-Mamba2-Ying",
            "Hybrid-TaijiPLL-Std",
            "Hybrid-TaijiPLL-Ying",
        ]
        jobs = [(m, s, steps) for m in models for s in [0, 1, 2]]
        print(f"Launching {len(jobs)} ~16M enwik8 H100 runs + small Mamba2/TaijiPLL OOD & UCI HAR job in parallel...")

        small_handle = run_small_mamba2_vs_taijipll.spawn()
        lm_results = list(run_enwik8_16m_one.starmap(jobs))
        small_results = small_handle.get()

        out_path = out_dir / "wave8_modal_full.json"
        out_path.write_text(json.dumps({"enwik8_16m": lm_results, "small_mamba2_taijipll": small_results}, indent=2))
        print(f"\nSaved full Modal validation results to {out_path}")
        return

    raise ValueError(f"Unknown mode: {mode}")
