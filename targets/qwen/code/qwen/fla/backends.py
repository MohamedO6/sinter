# Part of the copy of FLA in this folder; see README.md.
"""FLA's backend dispatch, reduced to its fallback.

FLA's `dispatch` picks the first registered backend that is installed (TileLang, FlashQLA, Gluon) and falls back
to the Triton function it decorates. None of those is installed in the image, so every call takes the Triton function.
"""


def dispatch(entry_point):
    if isinstance(entry_point, str):
        return lambda function: function
    return entry_point
