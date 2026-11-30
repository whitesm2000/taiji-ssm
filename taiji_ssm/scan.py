"""O(log T) Hillis-Steele Complex SO(2) Parallel-Scan State-Space Block (Taiji-SSM)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def complex_so2_parallel_scan(
    ar: torch.Tensor,
    ai: torch.Tensor,
    br: torch.Tensor,
    bi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) parallel associative scan for h_t = a_t * h_{t-1} + b_t in real float32.

    Args:
        ar, ai, br, bi: Tensors of shape (B, T, P).
    Returns:
        (hr, hi) of shape (B, T, P), mathematically identical to sequential recurrence.
    """
    T = ar.shape[1]
    if T == 1:
        return br, bi

    cur_ar, cur_ai, cur_br, cur_bi = ar, ai, br, bi
    offset = 1
    while offset < T:
        a_r_hi, a_i_hi = cur_ar[:, offset:, :], cur_ai[:, offset:, :]
        a_r_lo, a_i_lo = cur_ar[:, :-offset, :], cur_ai[:, :-offset, :]
        b_r_hi, b_i_hi = cur_br[:, offset:, :], cur_bi[:, offset:, :]
        b_r_lo, b_i_lo = cur_br[:, :-offset, :], cur_bi[:, :-offset, :]

        new_ar_hi = a_r_hi * a_r_lo - a_i_hi * a_i_lo
        new_ai_hi = a_r_hi * a_i_lo + a_i_hi * a_r_lo
        new_br_hi = a_r_hi * b_r_lo - a_i_hi * b_i_lo + b_r_hi
        new_bi_hi = a_r_hi * b_i_lo + a_i_hi * b_r_lo + b_i_hi

        cur_ar = torch.cat([cur_ar[:, :offset, :], new_ar_hi], dim=1)
        cur_ai = torch.cat([cur_ai[:, :offset, :], new_ai_hi], dim=1)
        cur_br = torch.cat([cur_br[:, :offset, :], new_br_hi], dim=1)
        cur_bi = torch.cat([cur_bi[:, :offset, :], new_bi_hi], dim=1)
        offset <<= 1

    return cur_br, cur_bi


class TaijiSSMBlock(nn.Module):
    """Open-loop parallel-scan complex SO(2) state-space block (runs natively on CUDA/MPS/CPU)."""

    def __init__(
        self,
        d_model: int,
        state_pairs: Optional[int] = None,
        use_conv: bool = True,
        no_rot: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        P = state_pairs if state_pairs is not None else d_model // 2
        self.n_pairs = P
        self.no_rot = no_rot

        self.ln = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, padding=3) if use_conv else None
        self.in_proj = nn.Linear(d_model, 6 * P)
        self.omega0 = nn.Parameter(torch.zeros(P))
        self.h0_r = nn.Parameter(torch.full((P,), 0.5))
        self.h0_i = nn.Parameter(torch.zeros(P))
        self.out_proj = nn.Linear(2 * P, d_model)
        self.drop = nn.Dropout(dropout)

        with torch.no_grad():
            self.in_proj.weight[0:P].mul_(0.25)
            self.in_proj.bias[0:P].zero_()
            self.in_proj.bias[P : 2 * P].fill_(-2.0)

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
                cat = torch.cat([state[2], h.transpose(1, 2)], dim=2)
                conv_state = cat[:, :, -3:].detach()
                h = F.silu(F.conv1d(cat, self.conv.weight, self.conv.bias, groups=C).transpose(1, 2))
            else:
                ht = h.transpose(1, 2)
                conv_state = (ht[:, :, -3:] if T >= 3 else torch.cat([ht.new_zeros(B, C, 3 - T), ht], dim=2)).detach()
                h = F.silu(self.conv(ht)[:, :, :T].transpose(1, 2))

        proj = self.in_proj(h)
        g_phi, g_z, g_s, g_c, g_out = torch.split(proj, [P, P, P, P, 2 * P], dim=-1)
        z = torch.sigmoid(g_z)
        decay = 1.0 - z
        if self.no_rot:
            ar, ai = decay, torch.zeros_like(decay)
        else:
            dphi = g_phi + self.omega0
            ar = decay * torch.cos(dphi)
            ai = decay * torch.sin(dphi)

        br = z * torch.tanh(g_s)
        bi = z * torch.tanh(g_c)

        h0r = self.h0_r.unsqueeze(0).expand(B, P) if state is None else state[0]
        h0i = self.h0_i.unsqueeze(0).expand(B, P) if state is None else state[1]

        if T == 1:
            hr = ar[:, 0] * h0r - ai[:, 0] * h0i + br[:, 0]
            hi = ar[:, 0] * h0i + ai[:, 0] * h0r + bi[:, 0]
            hr_seq, hi_seq = hr.unsqueeze(1), hi.unsqueeze(1)
        else:
            init_r = ar[:, 0] * h0r - ai[:, 0] * h0i
            init_i = ar[:, 0] * h0i + ai[:, 0] * h0r
            br = torch.cat([(br[:, 0] + init_r).unsqueeze(1), br[:, 1:]], dim=1)
            bi = torch.cat([(bi[:, 0] + init_i).unsqueeze(1), bi[:, 1:]], dim=1)
            hr_seq, hi_seq = complex_so2_parallel_scan(ar, ai, br, bi)

        sc = torch.cat([hr_seq, hi_seq], dim=-1).to(x.dtype)
        out = x + self.drop(self.out_proj(sc * F.silu(g_out)))
        return out, (hr_seq[:, -1].detach(), hi_seq[:, -1].detach(), conv_state)
