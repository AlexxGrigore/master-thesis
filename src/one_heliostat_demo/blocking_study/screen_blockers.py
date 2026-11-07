"""Which neighbours can really block a heliostat, and how much blocking can its photos reach?

For every photo of draw 0 (all splits, i.e. every sun position of the dataset; 100x100 x 10 rays, the
heliostat's calibrated sun size), each cone-test candidate (identify_blockers) is tilted in turn through
SWEEP_TILTS, from upright facing the beam path (0) to horizontal (1), while the other neighbours keep pointing
at the receiver; its extra blocked light over that baseline is recorded at every tilt. A candidate is a real
blocker if it removes at least MIN_PCT of the light at some tilt on at least one photo. Then all real
blockers are tilted together (as in the experiments' plan) to get each photo's maximum and the number of
photos that can reach the 15 % needed to be blockable, and stowed together (tilt 1) to check that nothing
else blocks. The per-candidate upright-only result is kept for comparison with the earlier screening.

Writes datasets/synthetic/screen_<hid>.json and adds the heliostat to datasets/synthetic/real_blockers.json.

Usage
-----
    python screen_blockers.py BF39 AX39 AM38
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

MIN_PCT = 1.0          # real blocker: removes >= 1 % of the light on at least one photo
ELIGIBLE_MIN_PCT = 15.0
TILTS = (0.0, 0.2, 0.4, 0.6)  # the plan's grid for each photo's maximum
SWEEP_TILTS = tuple(round(0.1 * k, 1) for k in range(11))  # 0 = upright facing the beam, 1 = horizontal
_here = pathlib.Path(__file__).resolve().parent


def screen(hid: str) -> None:
    import logging

    import numpy as np

    sys.path.insert(0, str(_here))
    import hr_draft_ba72 as hd  # sets 100x100 x 10 rays and the dataset family from the environment
    bm = hd.bm
    logging.disable(logging.WARNING)
    dev = hd.device()
    hd.base(0, dev)
    world = hd.make_world(0, dev)
    world.set_sun(bm.CALIBRATED_SUNSHAPE_STD_MRAD)
    photos = [i for s in hd.SPLITS for i in range(*world.boundaries[s])]
    per: dict[str, list[float]] = {}      # best extra share over the tilt sweep, per photo
    upright: dict[str, list[float]] = {}  # extra share upright only (the earlier rule)
    best_tilt: dict[str, list[float]] = {}
    pointing = []
    for i in photos:
        base = world.render_tilts(i, {})[1] * 100  # every neighbour pointing at the receiver
        pointing.append(base)
        for row in world.blockers(i):
            name = world.hg.names[row]
            extra = {t: max(0.0, world.render_tilts(i, {row: t})[1] * 100 - base) for t in SWEEP_TILTS}
            t_best = max(extra, key=extra.get)
            per.setdefault(name, []).append(extra[t_best])
            upright.setdefault(name, []).append(extra[0.0])
            best_tilt.setdefault(name, []).append(t_best)
    real = sorted(n for n, v in per.items() if max(v) >= MIN_PCT)
    real_upright = sorted(n for n, v in upright.items() if max(v) >= MIN_PCT)
    maxima, stowed = [], []
    for i in photos:
        rows = [r for r in world.blockers(i) if world.hg.names[r] in real]
        maxima.append(max((world.render_tilts(i, {r: t for r in rows})[1] * 100 for t in TILTS), default=0.0)
                      if rows else 0.0)
        stowed.append(world.render_tilts(i, {r: 1.0 for r in rows})[1] * 100 if rows else pointing[len(stowed)])
    maxima, stowed = np.array(maxima), np.array(stowed)
    out = {"heliostat": hid, "sun_mrad": bm.CALIBRATED_SUNSHAPE_STD_MRAD, "n_photos": len(photos),
           "splits": {s: int(world.boundaries[s][1] - world.boundaries[s][0]) for s in hd.SPLITS},
           "min_pct": MIN_PCT, "sweep_tilts": list(SWEEP_TILTS), "real_blockers": real,
           "real_blockers_upright_only": real_upright,
           "candidates": {n: {"max_pct": float(max(v)), "mean_pct": float(np.mean(v)),
                              "max_pct_upright": float(max(upright[n])),
                              "tilt_of_max": float(best_tilt[n][int(np.argmax(v))]),
                              "photos_blocking": int(sum(x >= MIN_PCT for x in v)), "n": len(v)}
                          for n, v in per.items()},
           "pointing_baseline_pct": {"mean": float(np.mean(pointing)), "max": float(np.max(pointing))},
           "blockers_stowed_pct": {"mean": float(stowed.mean()), "max": float(stowed.max())},
           "max_per_photo_pct": {"median": float(np.median(maxima)), "max": float(maxima.max()),
                                 "eligible_ge_15": int((maxima >= ELIGIBLE_MIN_PCT).sum())}}
    (bm.gen._ROOT / "datasets" / "synthetic" / f"screen_{hid}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        screen(sys.argv[2])
        return
    reg_path = _here.parents[2] / "datasets" / "synthetic" / "real_blockers.json"
    for hid in sys.argv[1:]:
        env = {**os.environ, "BLOCKMIX_HID": hid, "BLOCKMIX_TAG": f"{hid.lower()}_hr", "BLOCKMIX_SCREEN": "1"}
        res = subprocess.run([sys.executable, __file__, "--one", hid], env=env, capture_output=True, text=True)
        if res.returncode:
            print(res.stdout[-2000:], res.stderr[-4000:])
            raise SystemExit(f"{hid}: screening failed")
        out = json.loads(res.stdout.strip().splitlines()[-1])
        reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
        reg[hid] = {"real_blockers": out["real_blockers"], "source": f"screen_{hid}.json", "min_pct": out["min_pct"]}
        reg_path.write_text(json.dumps(reg, indent=1))
        cand = ", ".join(f"{n} max {v['max_pct']:.1f} %" for n, v in
                         sorted(out["candidates"].items(), key=lambda kv: -kv[1]["max_pct"]))
        print(f"{hid}: real blockers {out['real_blockers']} | candidates: {cand} | pointing baseline mean "
              f"{out['pointing_baseline_pct']['mean']:.1f} % | per-photo max median "
              f"{out['max_per_photo_pct']['median']:.1f} %, top {out['max_per_photo_pct']['max']:.1f} %, "
              f"{out['max_per_photo_pct']['eligible_ge_15']}/{out['n_photos']} photos >= 15 % | upright-only blockers "
              f"{out['real_blockers_upright_only']} | blockers stowed max {out['blockers_stowed_pct']['max']:.2f} %",
              flush=True)


if __name__ == "__main__":
    main()
