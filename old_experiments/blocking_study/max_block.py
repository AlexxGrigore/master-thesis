"""Maximum-blocking case: 90 % of the training photos blocked, each at its own maximum (any heliostat).

Per draw, every training photo is rendered with its real blockers tilted together over a grid (0 = upright facing
the beam path ... 0.6) at the photo's own sun size, and its maximum blocked share is kept. The 90 % of photos with
the largest maxima are blocked at that maximum (variant ``pmax90``), the other 10 % stay clean. Only the training
photos are blocked: the v3 training takes the selection and final-test photos from the clean variant.

The unchanged pipeline (sun size -> detector -> neighbour fit) then runs on the training photos, giving the
flagged set (``pmax90_detected`` = pmax90 without the flagged photos) and the fitted neighbour poses. Arms, added
to the heliostat's registry: hBM kept, hDM detected removal, hFM fitted neighbours (Stage 1 from hBM). Clean
training is the existing v3 arm hA.

Usage (environment as for hr_draft_ba72.py: BLOCKMIX_HID, BLOCKMIX_TAG, HR_N_DRAWS)
-----
    python max_block.py prep_all        # all draws, 3 in parallel (no training)
    python max_block.py prep            # one draw (HR_DRAW)
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import hr_draft_ba72 as hd  # noqa: E402  (sets 100x100 x 10 rays, the dataset family and the heliostat)

bm = hd.bm
log = hd.log
SHARE = 0.9
NAME = "pmax90"
TILTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
ARMS = {"hBM": {"variant": NAME, "label": "90 % at maximum blocking, as-is", "per_photo_sun": True},
        "hDM": {"variant": f"{NAME}_detected", "label": "90 % at maximum blocking, detected removal",
                "per_photo_sun": True},
        "hFM": {"variant": NAME, "label": "90 % at maximum blocking, fitted neighbours",
                "spec": "blocker_spec_fitted.json", "stage1_from": "hBM", "per_photo_sun": True}}


def prep() -> None:
    import numpy as np
    draw, dev = hd.DRAW, hd.device()
    root = bm.root(draw)
    if (root / NAME / "pipeline_summary.json").exists():
        log.info(f"s{draw}: {NAME} already prepared")
        return
    t0 = time.time()
    suns = hd.clean_variant(draw, dev)
    world = hd.make_world(draw, dev)
    a, b = world.boundaries["train"]
    out = root / NAME
    if not (out / "done").exists():
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(root / "clean" / "dataset", out / "dataset")
        best = {}
        for k in range(b - a):
            world.set_sun(suns["train"][k])
            rows = world.real_blockers(a + k)
            if not rows:
                best[k] = (0.0, None, None)
                continue
            cand = [(t, world.render_tilts(a + k, {r: t for r in rows})) for t in TILTS]
            t, (flux, bf, cen) = max(cand, key=lambda c: c[1][1])
            best[k] = (bf * 100, t, (flux, cen, {world.hg.names[r]: t for r in rows}))
        n_block = int(round(SHARE * (b - a)))
        chosen = sorted(best, key=lambda k: -best[k][0])[:n_block]
        truth = [hd.truth_record(k, suns["train"][k]) for k in range(b - a)]
        for k in chosen:
            pct, t, (flux, cen, tilts) = best[k]
            bm._save_sample(hd.split_dir(draw, NAME, "train") / f"{k:04d}", flux, cen)
            truth[k] = hd.truth_record(k, suns["train"][k], True, pct, tilts)
        (out / "truth_train.json").write_text(json.dumps(truth, indent=1))
        for s in ("test", "val"):  # not blocked (v3 takes them from clean anyway)
            shutil.copy(root / "clean" / f"truth_{s}.json", out / f"truth_{s}.json")
        lv = np.array([best[k][0] for k in chosen])
        (out / "levels.json").write_text(json.dumps({"n_train": b - a, "n_blocked": n_block,
                                                     "blocked_pct": sorted(lv.round(2).tolist())}))
        (out / "done").write_text("")
        log.info(f"s{draw}: {n_block}/{b - a} photos at maximum, blocked share median {np.median(lv):.1f} %, "
                 f"min {lv.min():.1f} %, max {lv.max():.1f} % ({(time.time() - t0) / 60:.1f} min)")
    truth = json.loads((out / "truth_train.json").read_text())
    blocked = {t["train_index"] for t in truth if t["blocked"]}
    r = hd.renderer()
    lim = hd.flag_limit(r, dev)
    hd.PIPE_SPLITS = ("train",)  # only the training photos are blocked and used
    summary = hd.pipeline(draw, lambda name, split, k: NAME if k in blocked else "clean", [NAME], lim, r, dev)
    hd.copy_without(draw, NAME, f"{NAME}_detected", {"train": set(summary[NAME]["flags"]["train"])})
    shutil.copy(out / "sun_table.json", root / f"{NAME}_detected" / "sun_table.json")
    (out / "pipeline_summary.json").write_text(json.dumps(summary, indent=1))
    log.info(f"s{draw}: {NAME} prepared ({(time.time() - t0) / 60:.1f} min)")


def register() -> None:
    import blockmix_train as bt
    reg = bt.OUT_ROOT / "arms.json"
    arms = json.loads(reg.read_text())
    for k, v in ARMS.items():
        if k in arms and arms[k] != v:
            raise RuntimeError(f"{reg}: {k} registered differently")
        arms[k] = v
    reg.write_text(json.dumps(arms, indent=1))


def prep_all() -> None:
    log_dir = pathlib.Path(os.environ.get("HR_LOG_DIR", "."))

    def one(d: int) -> int:
        with open(log_dir / f"{bm.HID.lower()}_max_s{d}.log", "a") as fh:
            return subprocess.call([sys.executable, str(_here / "max_block.py"), "prep"], stdout=fh,
                                   stderr=subprocess.STDOUT, cwd=str(_here), env={**os.environ, "HR_DRAW": str(d)})

    draws = list(range(hd.N_DRAWS))
    with ThreadPoolExecutor(hd.PARALLEL) as pool:
        codes = dict(zip(draws, pool.map(one, draws)))
    bad = [d for d, c in codes.items() if c]
    if bad:
        raise SystemExit(f"{bm.HID}: max-blocking preparation failed for draws {bad}")
    register()
    log.info(f"{bm.HID}: max-blocking prepared for {len(draws)} draws, arms registered")


def main() -> None:
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix", "gen_kr"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    {"prep": prep, "prep_all": prep_all, "register": register}[sys.argv[1]]()


if __name__ == "__main__":
    main()
