"""Shared facet identity + per-facet gradient colouring for mirror/flux plots.

Earlier per-facet plots (`ba72_mirror_inversion_check_by_facet_highlight_
physical.py`) shaded each facet with a stock sequential colormap (Blues /
Greens / Reds / Oranges), which fades to near-white at the low end of the
local-height range -- exactly where it has to sit on top of a light-grey
"full flux image" background, so low points nearly vanish.

Here each facet keeps its own hue (same four colours used everywhere else in
these plots: top-left blue, top-right green, bottom-left red, bottom-right
orange) but the gradient runs between a dark and a light shade of THAT hue,
never approaching white -- so every point stays visibly coloured and
distinguishable from the grey background regardless of its local height.
"""

from __future__ import annotations

import colorsys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

FACET_LABELS = ["top-left", "top-right", "bottom-left", "bottom-right"]
FACET_BASE_COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]

# Lightness bounds for the per-facet gradient (HLS space): stays well clear of
# both black (0.0) and white (1.0) so points never blend into the page or into
# the grey "all facets" background.
_LIGHTNESS_DARK = 0.32
_LIGHTNESS_LIGHT = 0.72

BACKGROUND_COLOUR = "lightgrey"
BLOCKED_COLOUR = "black"


def facet_colormap(base_hex: str) -> LinearSegmentedColormap:
    """Dark-to-light colormap in one hue, bounded away from black and white."""
    r, g, b = to_rgb(base_hex)
    h, _l, s = colorsys.rgb_to_hls(r, g, b)
    dark = colorsys.hls_to_rgb(h, _LIGHTNESS_DARK, s)
    light = colorsys.hls_to_rgb(h, _LIGHTNESS_LIGHT, s)
    return LinearSegmentedColormap.from_list(f"facet_{base_hex.lstrip('#')}", [dark, light])


FACET_CMAPS = [facet_colormap(c) for c in FACET_BASE_COLOURS]


def facet_norm(local_height: np.ndarray) -> tuple[float, float]:
    """vmin/vmax for one facet's own local-height range (low = dark, high = light)."""
    lo, hi = float(local_height.min()), float(local_height.max())
    if lo == hi:
        lo, hi = lo - 1e-6, hi + 1e-6
    return lo, hi
