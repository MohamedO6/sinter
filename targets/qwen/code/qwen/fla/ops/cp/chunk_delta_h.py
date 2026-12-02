# Part of the copy of FLA in this folder; see README.md.
"""Stands in for FLA's context parallelism, which is not copied: the delta rule calls these only with a context."""


def _not_copied(*args, **kwargs):
    raise NotImplementedError("FLA's context parallelism is not part of this copy")


chunk_gated_delta_rule_bwd_dhu_pre_process = chunk_gated_delta_rule_fwd_h_pre_process = _not_copied
compress_h0 = expand_h0 = _not_copied
