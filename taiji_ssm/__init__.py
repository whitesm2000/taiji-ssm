"""Taiji-SSM: Unitary SO(2) Phase-Locked Recurrence and Dual-Polarity Ying Attention."""

from .cell import TaijiCell, YiCellV1
from .scan import TaijiSSMBlock, complex_so2_parallel_scan
from .triton_pll import TaijiPLLBlock, taiji_pll, taiji_pll_reference
from .ying_attention import RMSNorm, YingAttentionBlock, symplectic_j
from .hybrid import HybridTaijiLM

__all__ = [
    "YiCellV1",
    "TaijiCell",
    "complex_so2_parallel_scan",
    "TaijiSSMBlock",
    "taiji_pll",
    "taiji_pll_reference",
    "TaijiPLLBlock",
    "RMSNorm",
    "symplectic_j",
    "YingAttentionBlock",
    "HybridTaijiLM",
]

__version__ = "0.1.0"
