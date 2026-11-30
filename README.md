# Taiji-SSM & Dual-Polarity Ying Attention

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24691268.svg)](https://doi.org/10.5281/zenodo.24691268)

**Unitary $SO(2)$ Phase-Locked Recurrence and Opposite-Polarity Attention for Extrapolative Sequence Modeling**

> **Paper:** See [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/main.tex`](paper/main.tex)) | **Zenodo Archive / DOI:** https://doi.org/10.5281/zenodo.24691268

This repository contains the standalone PyTorch + Triton implementation, unit tests, and full 8-wave experimental reproduction suite behind *Taiji-SSM and Dual-Polarity Ying Attention* — an empirical investigation originating from *I Ching* (*Yi Jing*) polarity-transition geometry (*Wu Ji Bi Fan* and *Ying* correspondence) and tested head-to-head against GRU, LSTM, RoPE Transformer, LRU (ICML 2023), Differential Transformer (ICLR 2025), Cog Attention (ICLR 2025), and official CUDA Mamba-2 (ICML 2024).

---

## Key Results at a Glance

### 1. 16M-Parameter 8-Layer Official 100 MB `enwik8` (NVIDIA Hopper `bf16`, 3 seeds)
Trained for 3,500 steps (`57.3M` training bytes sampled with replacement, `<0.64` epochs) at `T=512` and evaluated zero-shot on held-out test bytes at `T=512` (ID) and `T=2048` (4× OOD). Throughput is measured in warm steady state (10 warmup + 40 timed forward--backward--AdamW steps on NVIDIA H200, excluding cold Triton JIT compilation). Lower BPC is better.

| Model (~16M params, 8L) | Params | Warm Hopper `tok/s` | Test BPC `T=512` (ID) | Test BPC `T=2048` (4× OOD) |
|---|---:|---:|---:|---:|
| `Transformer-Std` (RoPE) | 16.04M | **762,687** | 1.4705 ± 0.0032 | 2.2266 ± 0.0480 |
| `Transformer-Diff` (ICLR 2025) | 16.04M | 476,460 | 1.4702 ± 0.0002 | 2.8980 ± 0.0669 |
| `Mamba2-8L` (official CUDA) | 16.14M | 452,085 | 1.5125 ± 0.0143 | 1.4828 ± 0.0175 |
| `TaijiPLL-8L` (Triton closed-loop) | 16.30M | **623,364** (**1.38×** M2-8L) | 1.6399 ± 0.0014 | 1.6403 ± 0.0008 |
| `Hybrid-Mamba2-Attn` (`[M2->Std]×4`) | 16.11M | 594,574 | **1.4167 ± 0.0025** | 1.3941 ± 0.0041 |
| `Hybrid-Mamba2-Ying` (`[M2->Ying]×4`) | 16.11M | 575,047 | 1.4171 ± 0.0032 | **1.3919 ± 0.0101** |
| `Hybrid-TaijiPLL-Std` (`[PLL->Std]×4`) | 16.05M | **713,475** (**1.20×** Hyb-M2) | 1.4189 ± 0.0011 | 1.4075 ± 0.0030 |
| **`Hybrid-TaijiPLL-Ying`** (`[PLL->Ying]×4`) | 16.05M | **647,678** (**1.09×** Hyb-M2) | **1.4182 ± 0.0027** | **1.4007 ± 0.0035** |

- **Speed-Quality Pareto Frontier:** `Hybrid-TaijiPLL-Ying` matches official `Hybrid-Mamba2-Attn` within `0.0015 BPC` ID / `0.0066 BPC` OOD while training **1.09×–1.13× faster** in warm steady state (`Hybrid-TaijiPLL-Std` is **1.20×** faster; standalone `TaijiPLL-8L` is **1.38×** faster than `Mamba2-8L`), and beats both pure Transformers by `-0.83` to `-1.50 BPC` at 4× length.
- **Exact Custom Triton Kernel:** `_taiji_pll_fwd_kernel` + analytical `_taiji_pll_bwd_kernel` verified against FP32 PyTorch autograd (`fwd_err = 2.38e-7`, `max_bwd_err = 5.72e-6`).
- **Dual-Polarity *Ying* Attention (+32 scalars total):** Beats `Hybrid-TaijiPLL-Std` on **3/3 paired seeds** at 4× OOD `T=2048` (`-0.0068 BPC` mean). On 2× OOD Proactive Interference (`PI-KV`) and Associative Recall (`MQAR`) with `Hybrid-TaijiSSM`, *Ying* beats Differential Transformer (`97.95%` vs `93.95%` PI-KV; `88.77–90.74%` vs `82.53%` MQAR) and Cog Attention (`17.87%` / `6.58%`).

### 2. Nonlinear Cyclic OOD Dynamics & Real Human Walking (~45K params, 3 seeds)
- **Hidden Threshold Reversal (`T=256` 4× OOD / tail):** Dense `Taiji-Continuous` achieves **`88.59% / 82.75%`** vs `LRU` (`72.82% / 52.77%`), `LSTM` (`72.73% / 56.71%`), diagonal Triton `TaijiPLL` (`70.23% / 50.39%`), `GRU` (`67.65% / 50.15%`), `TinyTransformer` (`62.71% / 48.61%`), and official `Mamba-2` (`59.91% / 49.61%`, 48.2K params).
- **UCI HAR Real Human Walking (32-step closed-loop IMU rollout, held-out subjects):** Dense `Taiji-Continuous` ranks #1 across all tested architectures (`mse1=0.0599`, `mse32=1.0949`, `cos=0.5758`), ahead of `LSTM` (`1.1083 / 0.5700`), `LRU` (`1.1988 / 0.5655`), `GRU` (`1.2268 / 0.4872`), diagonal `TaijiPLL` (`1.2657 / 0.5342`), `TinyTransformer` (`1.2833 / 0.5210`), and official `Mamba-2` (`1.3396 / 0.4713`, 48.7K params).

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest tests/test_equivalence.py
```

```python
import torch
from taiji_ssm import HybridTaijiLM

# Uses custom Triton kernel automatically on CUDA, exact PyTorch fallback on CPU/MPS
model = HybridTaijiLM(
    vocab_size=256,
    d_model=512,
    n_layers=8,
    n_heads=8,
    backbone="taiji_pll",  # or "taiji_ssm" for O(log T) parallel scan
    ying=True,             # FlashAttention-compatible dual-polarity Ying attention
)
x = torch.randint(0, 256, (4, 512))
logits = model(x)  # (4, 512, 256)
```

---

## Repository Structure

- `taiji_ssm/` — Standalone library (`TaijiCell`, `YiCellV1`, `TaijiSSMBlock`, Triton `TaijiPLLBlock`, `YingAttentionBlock`, `HybridTaijiLM`).
- `tests/` — Numerical equivalence, streaming rollout, symplectic orthogonality, and autograd tests.
- `experiments/` — Reproducible scripts for Waves 1–8 (local Mac MPS/CPU + Modal Hopper cloud runner `modal_h100_enwik8.py`).
- `paper/` — Complete arXiv LaTeX manuscript (`main.tex`, `references.bib`, figures, compiled `main.pdf`).

## Honest Limitations

1. **Standalone `TaijiPLL-8L` vs `Mamba2-8L`:** Without interleaved attention, `TaijiPLL-8L` (`1.640 BPC`) trails `Mamba2-8L` (`1.513 / 1.483 BPC`) because it maintains a 2-real-dim complex angle per channel rather than Mamba-2's 64-slot associative state per head. Interleaving 1:1 with attention eliminates the gap (`1.418` vs `1.417` ID) at `1.09×–1.20×` higher warm steady-state Hopper throughput.
2. **Diagonal vs. Cross-Channel Phase Coupling:** Keeping `TaijiPLL` strictly per-pair diagonal enables the fast SRAM-resident Triton kernel but gives up cross-channel phase coupling (`70.2%` vs dense `Taiji-Continuous` `88.6%` on Task B OOD). Block-coupled Triton kernels are a natural next step.
3. **Symplectic $J$ and RMSNorm Ablation:** On `PI-KV` and `MQAR`, `Ying-NoJ` matches/edges `Ying-J` (`97.95%` PI-KV; `90.74%` vs `88.77%` MQAR), establishing that opposite-polarity `softmax(-S)` paired with per-head normalization drives the retrieval/anti-interference gains; however, per-head RMSNorm with `lambda_init=0` slightly regresses short-horizon 1.5M LM BPC, whereas omitting per-head RMSNorm (`lambda_init=0.20`) yields consistent LM OOD gains at 16M scale.

## Citation

```bibtex
@software{park2026taijissm,
  author       = {Park, Ju-un (Julian)},
  title        = {Taiji-SSM and Dual-Polarity Ying Attention: Unitary SO(2) Phase-Locked Recurrence and Opposite-Polarity Attention for Extrapolative Sequence Modeling},
  month        = nov,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v0.1.0},
  doi          = {10.5281/zenodo.24691268},
  url          = {https://doi.org/10.5281/zenodo.24691268}
}
```

## License

MIT License (see `LICENSE`).
