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


# The gated residual term of attn_out or mlp_out: the product times its row and column scales and the gate of its row,
# which the store adds to x in place (add_to_output). The rows come in up to three segments with one gate row each:
# m1, m2, m3 are the 0/1 columns of the segments and g1, g2, g3 their gates.
@gemm_epilogue(ops={"rs": ColVecLoad("rs"), "sw": RowVecLoad("sw"), "g1": RowVecLoad("g1")})
def gated1(acc, rs, sw, g1):
    return {"D": acc * (rs * sw) * g1}


@gemm_epilogue(ops={"rs": ColVecLoad("rs"), "sw": RowVecLoad("sw"), "m1": ColVecLoad("m1"), "m2": ColVecLoad("m2"),
                    "g1": RowVecLoad("g1"), "g2": RowVecLoad("g2")})
def gated2(acc, rs, sw, m1, m2, g1, g2):
    return {"D": acc * (rs * sw) * (m1 * g1 + m2 * g2)}


@gemm_epilogue(ops={"rs": ColVecLoad("rs"), "sw": RowVecLoad("sw"), "m1": ColVecLoad("m1"), "m2": ColVecLoad("m2"),
                    "m3": ColVecLoad("m3"), "g1": RowVecLoad("g1"), "g2": RowVecLoad("g2"), "g3": RowVecLoad("g3")})
def gated3(acc, rs, sw, m1, m2, m3, g1, g2, g3):
    return {"D": acc * (rs * sw) * (m1 * g1 + m2 * g2 + m3 * g3)}


GATED = {1: gated1, 2: gated2, 3: gated3}  # by the count of segments

# Measured on the B200 with these epilogues: 256x256 tiles in clusters of two along M are the fastest from 1024 rows,
# 256x128 below. (128x256 with a 2x1 cluster gives wrong q and k: never use it.)
WIDE = GemmConfig(tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
NARROW = GemmConfig(tile_m=256, tile_n=128, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
MID = GemmConfig(tile_m=256, tile_n=224, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
# Under 2048 rows, in loops of 1.5 s at the power cap of the GPU: a row count that is no multiple of 256 wastes less
# of its last tiles with 128 rows a tile. q/k: 128x128 on single CTAs (10.7 us against 14.2 at 384 rows, 24.9 against
# 27.5 at 1152), 256x128 at 1024 rows (22.3 against 24.9). mlp_in: 128x256 at 384 rows (20.3 us against 24.5), 256x128
# at 256 rows (14.1 against 15.1); from 1024 rows 256x256 stays the fastest.
SMALL = GemmConfig(tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=False, device_capacity=10)
HALF = GemmConfig(tile_m=128, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)


def qk_config(rows: int) -> GemmConfig:
    if rows >= 2048:
        return WIDE
    return SMALL if rows % 256 else NARROW


def hidden_config(rows: int) -> GemmConfig:
    if rows >= 1024:
        return WIDE
    return HALF if rows % 256 else NARROW


def gated_config(rows: int, columns: int, sms: int) -> GemmConfig:
    """WIDE, or MID where the 256-wide tiles need as many passes over the sms // 2 clusters as the 224-wide ones (6272
    and 4736 rows by 3072 columns on the 148 SMs of the B200): the gated pair is then 4-6% faster with MID."""
    passes = lambda width: -(-(-(-rows // 256) * -(-columns // width)) // max(sms // 2, 1))
    return MID if passes(224) * 224 < passes(256) * 256 else WIDE
