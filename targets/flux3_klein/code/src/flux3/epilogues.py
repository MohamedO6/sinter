"""CuTe-DSL (quack) GEMM epilogues of the FP8 projections of a block. The epilogue runs inside the GEMM kernel on the
fp32 accumulator of the unit-scale product: no bf16 product is written and read back by a second kernel."""

from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.head_rmsnorm import HeadRstd
from quack.epilogue.math import pack, unpack
from quack.epilogue.ops import ColVecLoad, RowVecLoad
from quack.epilogue.rotary import rotary_cos_sin_load
from quack.gemm_config import GemmConfig


def _scaled_square(acc, rs, sw):
    x = acc * rs * sw
    return {"qk": x * x}


# q or k of a block: the product times the row scale rs of the quantized activations and the column scale sw of the
# weight, the RMS norm over each head of 128 columns (eps 1e-6) with the norm weight w, then the rotation of each
# (even, odd) column pair by the (cos, sin) pair of its row in tab.
@gemm_epilogue(ops={"tab": rotary_cos_sin_load("tab"), "qk": HeadRstd("qk", eps=1e-6), "w": RowVecLoad("w"),
                    "rs": ColVecLoad("rs"), "sw": RowVecLoad("sw")},
               prepass=_scaled_square, prepass_outs=("qk",), mode="acc_pair")
def qk_norm_rope(acc, tab, qk, w, rs, sw):
    x1, x2 = unpack(acc * rs * sw * qk * w)
    c, s = unpack(tab)
    return {"D": pack(x1 * c - x2 * s, x1 * s + x2 * c)}


# The product times the row and column scales, as the row-wise scaled GEMM gives it.
@gemm_epilogue(ops={"rs": ColVecLoad("rs"), "sw": RowVecLoad("sw")})
def scaled(acc, rs, sw):
    return {"D": acc * (rs * sw)}


# Measured on the B200 with these epilogues: 256x256 tiles in clusters of two along M are the fastest from 1024 rows,
# 256x128 below. (128x256 with a 2x1 cluster gives wrong q and k: never use it.)
WIDE = GemmConfig(tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
NARROW = GemmConfig(tile_m=256, tile_n=128, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
