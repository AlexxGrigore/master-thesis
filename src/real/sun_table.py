"""Window sun width of every real photo of one heliostat, as the training looks it up.

``window_sun_table(hid)`` -> {``sample_key`` of the photo's sun direction: shared width of its
30-minute window} for all its benchmark photos (train, validation, test), from
``OUTPUT_ROOT/real/sun/`` (``real/sun_curves.py``: curves per photo, ``sun_shared.json`` per
window). Passed to training as ``cfg.PER_SAMPLE_SUN_MRAD`` by Runs A, B (``run_calibration.py``)
and C (``run_real.py``), so every real calibration traces each photo at its window's width.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

import config as paths

SUN_DIR = paths.OUTPUT_ROOT / "real" / "sun"


def window_sun_table(hid: str, world=None) -> dict[str, float]:
    """{sample key: window width (mrad)} of every photo; ``world`` = an already loaded
    ``PhotoWorld`` of ``hid`` (else a light one is loaded: 2 x 2 surface points, 1 ray)."""
    from blocking_study.blocking_utils import sample_key
    from blocking_study.world import _mapping

    if world is None:
        import torch

        from blocking_study.world import PhotoWorld
        world = PhotoWorld(hid, torch.device("cpu"), surface_points=2, rays=1)
    curves = json.loads((SUN_DIR / "curves" / f"{hid}.json").read_text())
    shared = json.loads((SUN_DIR / "sun_shared.json").read_text())
    table, i = {}, 0
    for split in ("train", "validation", "test"):
        for path in _mapping(split)[hid][1]:
            pid = pathlib.Path(path).name.split("-")[0]
            assert world.split_of[i] == split, (hid, i, split)
            table[sample_key(world.rays[i])] = shared[curves[pid]["window"]]["shared_mrad"]
            i += 1
    assert i == world.n_photos, (hid, i, world.n_photos)
    return table


SUN_BOUNDS = (1.0, 10.0)


def own_estimate(curve: dict, fallback: float) -> float:
    """The photo's own sun estimate; ``fallback`` when it has none (flat curve) or it sits at a
    search bound (the light leaves the plate, so the spread no longer measures the sun)."""
    est = curve["sun_estimate_mrad"]
    lo, hi = SUN_BOUNDS
    return float(est) if np.isfinite(est) and lo + 1e-3 < est < hi - 1e-3 else fallback


def photo_sun_table(hid: str, world=None) -> dict[str, float]:
    """{sample key: the photo's own sun estimate (mrad)} of every photo (2026-11-22 default:
    one effective sun width per photo). Photos without a usable estimate get the median of the
    heliostat's usable estimates."""
    from blocking_study.blocking_utils import sample_key
    from blocking_study.world import _mapping

    if world is None:
        import torch

        from blocking_study.world import PhotoWorld
        world = PhotoWorld(hid, torch.device("cpu"), surface_points=2, rays=1)
    curves = json.loads((SUN_DIR / "curves" / f"{hid}.json").read_text())
    fallback = heliostat_median(curves)
    table, i = {}, 0
    for split in ("train", "validation", "test"):
        for path in _mapping(split)[hid][1]:
            pid = pathlib.Path(path).name.split("-")[0]
            assert world.split_of[i] == split, (hid, i, split)
            table[sample_key(world.rays[i])] = own_estimate(curves[pid], fallback)
            i += 1
    assert i == world.n_photos, (hid, i, world.n_photos)
    return table


def heliostat_median(curves: dict) -> float:
    """Median of a heliostat's usable per-photo estimates (fallback for the others)."""
    lo, hi = SUN_BOUNDS
    est = [c["sun_estimate_mrad"] for c in curves.values()
           if np.isfinite(c["sun_estimate_mrad"]) and lo + 1e-3 < c["sun_estimate_mrad"] < hi - 1e-3]
    return float(np.median(est))
