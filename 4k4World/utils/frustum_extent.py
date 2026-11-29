"""Centered frustum padding, in cells of the original voxel grid."""

import math


def expansion_factor(value):
    """True enables 1.5x coverage; a finite numeric factor must be >= 1."""
    factor = 1.5 if value is True else 1.0 if value is False else float(value)
    if not math.isfinite(factor) or factor < 1.0:
        raise ValueError("expand_FoV must be finite and >= 1")
    return factor


def frustum_padding(height, width, factor):
    factor = expansion_factor(factor)
    # Preserve the phase of both 2x sparse downsampling stages.
    top = 4 * math.ceil(height * (factor - 1) / 8)
    left = 4 * math.ceil(width * (factor - 1) / 8)
    return top, left
