"""Unit tests for taiji_ssm standalone library (CPU/MPS/CUDA)."""

import torch
import torch.nn.functional as F

from taiji_ssm import (
    HybridTaijiLM,
    TaijiCell,
    TaijiPLLBlock,
    TaijiSSMBlock,
    YiCellV1,
    YingAttentionBlock,
    complex_so2_parallel_scan,
    symplectic_j,
    taiji_pll,
    taiji_pll_reference,
)


def test_complex_so2_parallel_scan_exact():
    torch.manual_seed(0)
    B, T, P = 3, 67, 16  # Non-power-of-two length
    dphi = torch.randn(B, T, P) * 0.5
    z = torch.sigmoid(torch.randn(B, T, P) - 1.5)
    decay = 1.0 - z
    ar, ai = decay * torch.cos(dphi), decay * torch.sin(dphi)
    br, bi = z * torch.tanh(torch.randn(B, T, P)), z * torch.tanh(torch.randn(B, T, P))

    hr_par, hi_par = complex_so2_parallel_scan(ar, ai, br, bi)

    # Sequential reference
    hr, hi = torch.zeros(B, P), torch.zeros(B, P)
    hrs, his = [], []
    for t in range(T):
        nr = ar[:, t] * hr - ai[:, t] * hi + br[:, t]
        ni = ar[:, t] * hi + ai[:, t] * hr + bi[:, t]
        hr, hi = nr, ni
        hrs.append(hr)
        his.append(hi)
    hr_seq, hi_seq = torch.stack(hrs, dim=1), torch.stack(his, dim=1)

    assert (hr_par - hr_seq).abs().max().item() < 1e-5
    assert (hi_par - hi_seq).abs().max().item() < 1e-5


def test_taiji_ssm_streaming_equivalence():
    torch.manual_seed(1)
    blk = TaijiSSMBlock(d_model=32, use_conv=True).eval()
    x = torch.randn(2, 20, 32)
    with torch.no_grad():
        y_full, _ = blk(x)
        y_pre, st = blk(x[:, :12])
        ys = [y_pre]
        for t in range(12, 20):
            yt, st = blk(x[:, t : t + 1], state=st)
            ys.append(yt)
        y_stream = torch.cat(ys, dim=1)
    assert (y_full - y_stream).abs().max().item() < 1e-5


def test_taiji_pll_streaming_and_grad():
    torch.manual_seed(2)
    blk = TaijiPLLBlock(d_model=32, expand=1.5, use_conv=True)
    x = torch.randn(2, 16, 32, requires_grad=True)
    y, st = blk(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert blk.ws.grad is not None and blk.alpha_raw.grad is not None

    blk.eval()
    with torch.no_grad():
        y_full, _ = blk(x.detach())
        y_pre, st = blk(x.detach()[:, :10])
        ys = [y_pre]
        for t in range(10, 16):
            yt, st = blk(x.detach()[:, t : t + 1], state=st)
            ys.append(yt)
        y_stream = torch.cat(ys, dim=1)
    assert (y_full - y_stream).abs().max().item() < 1e-5


def test_symplectic_j_is_orthogonal_skew_involution():
    torch.manual_seed(3)
    v = torch.randn(2, 4, 8, 16)
    jv = symplectic_j(v)
    assert torch.allclose(symplectic_j(jv), -v, atol=1e-6)
    assert torch.allclose(v.norm(dim=-1), jv.norm(dim=-1), atol=1e-6)
    assert (v * jv).sum(dim=-1).abs().max().item() < 1e-5


def test_hybrid_lm_and_cells_forward_backward():
    torch.manual_seed(4)
    idx = torch.randint(0, 64, (2, 24))
    for backbone in ("taiji_pll", "taiji_ssm"):
        m = HybridTaijiLM(vocab_size=64, d_model=64, n_layers=4, n_heads=4, backbone=backbone, ying=True)
        logits = m(idx)
        assert logits.shape == (2, 24, 64)
        F.cross_entropy(logits.reshape(-1, 64), idx.reshape(-1)).backward()

    x = torch.randn(2, 16, 4)
    y_v1, _ = YiCellV1(4, 16)(x)
    y_v2, _ = TaijiCell(4, 12, mode="taiji_continuous")(x)
    assert y_v1.shape == (2, 16, 16)
    assert y_v2.shape == (2, 16, 24)
