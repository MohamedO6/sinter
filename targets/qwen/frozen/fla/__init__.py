"""FLA's Triton kernels for the gated delta rule and the gated RMS norm, as transformers runs them on a GPU.

A copy of part of kernels-community/fla (FLA 0.6.0) at a pinned revision; see README.md.
"""

__version__ = "0.6.0"

from .modules.norm.fused_norm_gate import rms_norm_gated
from .ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

__all__ = ["chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule", "rms_norm_gated"]
