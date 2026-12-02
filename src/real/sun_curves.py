"""Real data: the sun-width curve of every real photo, and one shared width per 30-minute window.

Same method as the simulated study (``blocking_study.score``):

1. per photo: unblocked renders with nominal kinematics at 1, 2, ..., 10 mrad (4 seeds each),
   aimed at the photo's measured centroid; spread = trace of the spot covariance; curve
   spread = a s^2 + b through the widths that keep >= 98 % of the light on the plate;
2. per window: loop s over 1-10 mrad in steps of 0.001 and keep the s with the smallest mean
   ((a s^2 + b) / measured spread - 1)^2 over all photos of the window (``shared_width``).

Windows come from ``data/sun_windows.py`` (every benchmark photo of the 372 heliostats).
Rendering only, no training. Output: ``OUTPUT_ROOT/real/sun/curves/<id>.json`` per heliostat
(photo id -> curve), then ``combine`` writes ``OUTPUT_ROOT/real/sun/sun_shared.json``.

Usage (from ``src/``)::

    python -m real.sun_curves curves AA23 AB24          # curves of these heliostats (all photos)
    python -m real.sun_curves window W00017             # timing test: curves of one window's photos
    python -m real.sun_curves combine                   # shared width per window + bound flags
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402

OUT = paths.OUTPUT_ROOT / "real" / "sun"
SPLITS = ("train", "validation", "test")


def _table() -> dict:
    return json.loads(paths.SUN_WINDOWS_FILE.read_text())


def _store(path: pathlib.Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def heliostat_curves(hid: str, only_ids: set[str] | None = None, surface_points: int = 100,
                     rays: int = 10) -> dict:
    """Curves of one heliostat's real photos (all, or only ``only_ids``); resumes from disk."""
    import resource

    import torch
    from artist.util import get_device
    from PIL import Image

    from blocking_study.score import physical_up, sun_curve
    from blocking_study.world import PhotoWorld, _mapping
    from data.sun_windows import lookup

    path = OUT / "curves" / f"{hid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {}
    photos = lookup(hid)  # (split, index) -> {id, window, ...}
    todo = {key: rec for key, rec in photos.items()
            if rec["id"] not in done and (only_ids is None or rec["id"] in only_ids)}
    if not todo:
        return done
    t0 = time.monotonic()
    world = PhotoWorld(hid, get_device(), surface_points=surface_points, rays=rays)
    t_world = time.monotonic() - t0
    index = {}
    for split in SPLITS:
        idx = [i for i, s in enumerate(world.split_of) if s == split]
        index.update({(split, k): i for k, i in enumerate(idx)})
    for (split, k), rec in sorted(todo.items()):
        i = index[(split, k)]
        flux_path = _mapping(split)[hid][1][k]
        assert pathlib.Path(flux_path).name.split("-")[0] == rec["id"], (hid, split, k, flux_path)
        img = physical_up(np.asarray(Image.open(flux_path).convert("L"), dtype=np.float64) / 255.0)
        t1 = time.monotonic()
        curve = sun_curve(world, i, img, world.spots[i].detach().cpu())
        curve.update(window=rec["window"], split=split, index=k, seconds=round(time.monotonic() - t1, 2))
        done[rec["id"]] = curve
        _store(path, done)
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    with open(OUT / "timing.jsonl", "a") as fh:
        fh.write(json.dumps({"heliostat": hid, "photos": len(todo), "world_s": round(t_world, 1),
                             "total_s": round(time.monotonic() - t0, 1), "peak_rss_gb": round(peak_gb, 2),
                             "peak_gpu_gb": round(gpu_gb, 2)}) + "\n")
    return done


def window_test(wid: str) -> None:
    """Timing test: curves of the photos of one window (one world per heliostat), then its width."""
    table = _table()
    members = [(pid, p["heliostat"]) for pid, p in table["photos"].items() if p["window"] == wid]
    t0 = time.monotonic()
    for hid in sorted({h for _, h in members}):
        ids = {pid for pid, h in members if h == hid}
        heliostat_curves(hid, only_ids=ids)
    print(f"{wid}: {len(members)} photos, {time.monotonic() - t0:.0f} s")
    combine(windows={wid})


def combine(windows: set[str] | None = None) -> dict:
    """Shared width per window from every curve on disk; flags windows at a search bound."""
    from blocking_study.score import SUN_RANGE_MRAD, shared_width

    by_window: dict[str, list[dict]] = {}
    for f in sorted((OUT / "curves").glob("*.json")):
        for c in json.loads(f.read_text()).values():
            if windows is None or c["window"] in windows:
                by_window.setdefault(c["window"], []).append(c)
    lo, hi = SUN_RANGE_MRAD
    res = {}
    for wid, cs in sorted(by_window.items()):
        s = shared_width(cs)
        if not np.isfinite(s):  # the model renders none of the window's photos (flat curves): width irrelevant
            s = lo
        res[wid] = {"shared_mrad": s, "photos": len(cs), "at_bound": bool(s <= lo + 1e-9 or s >= hi - 1e-9),
                    "own_estimates_median": float(np.median([c["sun_estimate_mrad"] for c in cs]))}
    name = "sun_shared.json" if windows is None else f"sun_shared_{'_'.join(sorted(windows))}.json"
    _store(OUT / name, res)
    flagged = [w for w, r in res.items() if r["at_bound"]]
    print(f"{len(res)} windows -> {OUT / name}; at a bound: {len(flagged)} {flagged[:10]}")
    for wid, r in list(res.items())[:5]:
        print(f"  {wid}: {r['shared_mrad']:.3f} mrad from {r['photos']} photos "
              f"(median own estimate {r['own_estimates_median']:.2f})")
    return res


def main() -> None:
    for noisy in ("artist", "artist.scene.sun", "artist.field.kinematics_rigid_body"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=("curves", "window", "combine"))
    parser.add_argument("ids", nargs="*", help="heliostat ids (curves) or one window id (window)")
    args = parser.parse_args()
    if args.action == "curves":
        for hid in args.ids:
            heliostat_curves(hid)
    elif args.action == "window":
        window_test(args.ids[0])
    else:
        combine()


if __name__ == "__main__":
    main()
