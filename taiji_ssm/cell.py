"""Dense closed-loop SO(2) TaijiCell and 1D YiCell-V1 baseline (reproducing V1 dead-zone)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class YiCellV1(nn.Module):
    """1D scalar polarity-inversion cell (negative result baseline).

    Included for exact reproducibility of the 1D zero-crossing dead-zone
    (1 - 2 f_t -> 0 at f_t = 0.5) and partial-discharge fixed-point trap.
    """

    def __init__(self, input_dim: int, hidden_dim: int, mode: str = "full"):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        self.gates = nn.Linear(input_dim + 2 * hidden_dim, 4 * hidden_dim)
        self.theta_raw = nn.Parameter(torch.full((hidden_dim,), 0.4))
        self.beta_raw = nn.Parameter(torch.full((hidden_dim,), 2.4))
        self.alpha_raw = nn.Parameter(torch.full((hidden_dim,), -1.8)) if mode != "no_sat" else None

    def forward(
        self, x: torch.Tensor, state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        H = self.hidden_dim
        s, u = (x.new_zeros(B, H), x.new_zeros(B, H)) if state is None else state
        theta = F.softplus(self.theta_raw) + 0.1
        beta = F.softplus(self.beta_raw) + 0.5
        alpha = F.softplus(self.alpha_raw) if self.alpha_raw is not None else x.new_zeros(H)

        outs = []
        for t in range(T):
            g = self.gates(torch.cat([x[:, t], s, u], dim=-1))
            g_gam, g_du, g_z, g_s = g.chunk(4, dim=-1)
            gam = torch.sigmoid(g_gam)
            du = F.softplus(g_du)
            z = torch.sigmoid(g_z)
            s_tilde = torch.tanh(g_s)
            u_raw = gam * u + du + alpha * (s * s)
            u_pre = (2.0 * theta) * torch.tanh(u_raw / (2.0 * theta))
            f = torch.sigmoid(beta * (u_pre - theta))
            u = (1.0 - f) * u_pre
            if self.mode == "no_flip":
                s = (1.0 - z) * ((1.0 - f) * s) + z * s_tilde
            else:
                s = (1.0 - z) * ((1.0 - 2.0 * f) * s) + z * s_tilde
            outs.append(s)
        return torch.stack(outs, dim=1), (s, u)


class TaijiCell(nn.Module):
    """Dense closed-loop 2D SO(2) Taiji Cell with Wu Ji Bi Fan saturation drift.

    State consists of P orthogonal quadrature pairs (s, c) in R^{2P}. At each step:
        r_t^2   = s_{t-1}^2 + c_{t-1}^2
        dphi_t  = W_phi [x_t; s_{t-1}; c_{t-1}] + alpha * r_t^2
        (s', c') = R(dphi_t) (s_{t-1}, c_{t-1})
        (s_t, c_t) = (1 - z_t) (s', c') + z_t (s_tilde_t, c_tilde_t)
    """

    def __init__(self, input_dim: int, n_pairs: int, mode: str = "taiji_continuous"):
        super().__init__()
        if mode not in ("taiji_continuous", "taiji_cont_nosat", "taiji_cont_norot"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.input_dim = input_dim
        self.n_pairs = n_pairs
        self.hidden_dim = 2 * n_pairs
        self.mode = mode

        n_gates = 3 * n_pairs if mode == "taiji_cont_norot" else 4 * n_pairs
        self.gates = nn.Linear(input_dim + 2 * n_pairs, n_gates)
        self.alpha_raw = nn.Parameter(torch.full((n_pairs,), -1.82)) if mode == "taiji_continuous" else None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)
        P = self.n_pairs
        with torch.no_grad():
            if self.mode == "taiji_cont_norot":
                self.gates.bias[0:P].fill_(-1.0)
            else:
                self.gates.weight[0:P].mul_(0.25)
                self.gates.bias[P : 2 * P].fill_(-1.0)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        P = self.n_pairs
        s, c = (x.new_zeros(B, P), x.new_zeros(B, P)) if state is None else state
        alpha = F.softplus(self.alpha_raw) if self.alpha_raw is not None else None

        W = self.gates.weight
        W_x, W_h = W[:, : self.input_dim], W[:, self.input_dim :]
        x_proj = F.linear(x, W_x, self.gates.bias)

        outs = []
        for t in range(T):
            sc = torch.cat([s, c], dim=-1)
            g = x_proj[:, t] + F.linear(sc, W_h)
            if self.mode == "taiji_cont_norot":
                g_z, g_s, g_c = g.chunk(3, dim=-1)
                z = torch.sigmoid(g_z)
                s_rot, c_rot = s, c
            else:
                g_phi, g_z, g_s, g_c = g.chunk(4, dim=-1)
                z = torch.sigmoid(g_z)
                phi = g_phi + alpha * (s * s + c * c) if alpha is not None else g_phi
                co, si = torch.cos(phi), torch.sin(phi)
                s_rot = co * s - si * c
                c_rot = si * s + co * c
            s = (1.0 - z) * s_rot + z * torch.tanh(g_s)
            c = (1.0 - z) * c_rot + z * torch.tanh(g_c)
            outs.append(torch.cat([s, c], dim=-1))
        return torch.stack(outs, dim=1), (s, c)
