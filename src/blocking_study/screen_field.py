"""Which neighbours can block each heliostat, and how much can its photos be blocked?

A light version of the per-photo screen used for the paper's four heliostats. For every
calibration photo of a heliostat (all splits, real sun positions):

1. every neighbour in the beam's cone is tilted on its own from upright (0) to horizontal (1);
   its extra blocked light over a baseline is kept. With ``--rule flat`` (the default, as in
   the paper) all other neighbours lie flat in the baseline; with ``--rule receiver`` they
   point at the receiver;
2. a neighbour is a *real blocker* if its extra light reaches ``MIN_PCT[rule]`` (5 % for
   ``flat``, 1 % for ``receiver``) at some tilt on at least one photo;
3. all real blockers are then tilted together over a small grid to get each photo's maximum
   blocked share, and stowed together (tilt 1) to check that nothing else blocks.

A photo is *blockable* when its maximum reaches ``ELIGIBLE_MIN_PCT`` (5 %); only blockable
photos can be blocked in the simulated datasets, so the number of blockable train photos
limits the share of blocked photos a heliostat can reach. A heliostat is blockable when at
least one train photo is. ``eligible_counts`` recomputes the counts from a stored result for
any threshold, so changing it needs no re-rendering.

Rendering is coarse (25 x 25 points per facet, 3 rays by default), since only blocked
fractions are needed. Results go to ``OUTPUT_ROOT/blocking_screen/<id>.json``.

Usage (from ``src/``)::

    python -m blocking_study.screen_field BA72 AM38
    python -m blocking_study.screen_field --all --shard 0 --of 30     # slice of the 372
    python -m blocking_study.screen_field BA72 --sun-mrad 3.36 --out /tmp/screen_check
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

MIN_PCT = {"flat": 5.0, "receiver": 1.0}  # real-blocker threshold per baseline rule
DEFAULT_RULE = "flat"
ELIGIBLE_MIN_PCT = 5.0  # was 15.0 until 2026-11-11
SWEEP_TILTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
TOGETHER_TILTS = (0.0, 0.2, 0.4, 0.6)

log = logging.getLogger("screen_field")


def eligible_counts(result: dict, min_pct: float = ELIGIBLE_MIN_PCT) -> dict[str, int]:
    """Return the number of blockable photos per split of a stored screen result."""
    counts = {s: 0 for s in ("train", "validation", "test")}
    for photo in result["per_photo"]:
        counts[photo["split"]] += int(photo["max_pct"] >= min_pct)
    return counts


def screen(hid: str, device, surface_points: int, rays: int, sun_mrad: float,
           rule: str = DEFAULT_RULE) -> dict:
    """Return the screening result of one heliostat."""
    from blocking_study.world import PhotoWorld

    t0 = time.time()
    world = PhotoWorld(hid, device, surface_points=surface_points, rays=rays, sun_mrad=sun_mrad)
    names = world.hg.names
    per: dict[str, list[float]] = {}      # best extra share over the sweep, per photo
    upright: dict[str, list[float]] = {}  # extra share at tilt 0 only
    baseline, cone_sizes = [], []
    others = [r for r in range(len(names)) if r != world.hel_idx]
    for i in range(world.n_photos):
        base = world.blocked_fraction(i, {})
        baseline.append(base)
        rows = world.blockers(i)
        cone_sizes.append(len(rows))
        flat = {r: 1.0 for r in others} if rule == "flat" else {}
        ref = world.blocked_fraction(i, flat) if rule == "flat" else base
        for row in rows:
            extra = {t: max(0.0, world.blocked_fraction(i, {**flat, row: t}) - ref) for t in SWEEP_TILTS}
            per.setdefault(names[row], []).append(max(extra.values()))
            upright.setdefault(names[row], []).append(extra[0.0])
    real = sorted(n for n, v in per.items() if max(v) >= MIN_PCT[rule])
    real_rows = [names.index(n) for n in real]

    max_per_photo, stowed = [], []
    for i in range(world.n_photos):
        in_cone = [r for r in real_rows if r in world.blockers(i)]
        if not in_cone:
            max_per_photo.append(0.0)
            stowed.append(0.0)
            continue
        max_per_photo.append(max(world.blocked_fraction(i, {r: t for r in in_cone})
                                 for t in TOGETHER_TILTS))
        stowed.append(world.blocked_fraction(i, {r: 1.0 for r in in_cone}))
    mx = np.array(max_per_photo)
    split = np.array(world.split_of)
    eligible = {s: int(((mx >= ELIGIBLE_MIN_PCT) & (split == s)).sum()) for s in ("train", "validation", "test")}
    n_split = {s: int((split == s).sum()) for s in ("train", "validation", "test")}
    return {
        "heliostat": hid, "rule": rule, "sun_mrad": sun_mrad, "surface_points": surface_points, "rays": rays,
        "n_photos": world.n_photos, "n_per_split": n_split,
        "real_blockers": real,
        "candidates": {n: {"max_pct": float(max(v)), "mean_pct": float(np.mean(v)),
                           "max_pct_upright": float(max(upright[n])), "photos_blocking": int(sum(x >= MIN_PCT[rule] for x in v)),
                           "n": len(v)} for n, v in per.items()},
        "pointing_baseline_pct": {"mean": float(np.mean(baseline)), "max": float(np.max(baseline))},
        "blockers_stowed_pct": {"mean": float(np.mean(stowed)), "max": float(np.max(stowed))},
        "max_per_photo_pct": {"median": float(np.median(mx)), "max": float(mx.max()),
                              "eligible_min_pct": ELIGIBLE_MIN_PCT,
                              "eligible": int((mx >= ELIGIBLE_MIN_PCT).sum()),
                              "eligible_per_split": eligible},
        "per_photo": [{"split": s, "max_pct": float(m), "stowed_pct": float(st)}
                      for s, m, st in zip(world.split_of, max_per_photo, stowed)],
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("heliostat_ids", nargs="*")
    parser.add_argument("--all", action="store_true", help="every heliostat of the study set")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1, help="split the list into this many shards")
    parser.add_argument("--points", type=int, default=25, help="surface points per facet side")
    parser.add_argument("--rays", type=int, default=3)
    parser.add_argument("--rule", choices=("flat", "receiver"), default=DEFAULT_RULE,
                        help="baseline of the blocker test: others flat (paper) or aimed at the receiver")
    parser.add_argument("--sun-mrad", type=float, default=3.5)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from artist.util import get_device, set_logger_config

    from data.heliostats import study_heliostats

    set_logger_config()
    logging.getLogger().setLevel(logging.WARNING)
    log.setLevel(logging.INFO)
    ids = args.heliostat_ids or (study_heliostats() if args.all else [])
    ids = ids[args.shard::args.of]
    out = args.out or paths.output_dir("blocking_screen")
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    for hid in ids:
        target = out / f"{hid}.json"
        if target.exists() and not args.force:
            print(f"{hid} done, skipping", flush=True)
            continue
        result = screen(hid, device, args.points, args.rays, args.sun_mrad, args.rule)
        target.write_text(json.dumps(result, indent=1))
        m = result["max_per_photo_pct"]
        print(f"{hid}: blockers {result['real_blockers']}  max {m['max']:.1f}%  "
              f"eligible {m['eligible_per_split']}  ({result['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
