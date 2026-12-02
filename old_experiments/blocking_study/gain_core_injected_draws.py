"""Run A, all draws: real BA72 training photos with shadows from all 8 draws.

For every draw d = 0..7, each BA72 training photo that is blocked in that draw's
random-tilt set (p90) gets that draw's simulated shadow, moved onto the real spot
exactly as in ``injected_real_check.shadow`` (transmission = smoothed simulated
blocked / clean, scaled to the true blocked share). Only training photos are used;
test and validation photos are not touched. The same real photo without a shadow
is the pair; its core scores exist in ``core_one_draw/real_photos_train.json``.

The sun size is re-fitted on each shadowed image with the same three-point variance
fit as ``gain_core_one_draw.estimate_sun``. Four masks as before. Rendering only.

Usage (from this directory)::

    python gain_core_injected_draws.py make     # write the 352 shadowed images
    python gain_core_injected_draws.py          # 3 workers, then report
    python gain_core_injected_draws.py report
"""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, shift

import gain_score as gs
import gain_core_pilot as pilot
import gain_core_one_draw as one
import injected_real_check as ic

SYN = gs.ROOT / "datasets" / "synthetic"
OUT = gs.OUT / "core_injected_draws"
IMG = OUT / "images"
DRAWS = range(8)
N_SHARDS = 3
LEVELS = ["0.0", "0.1", "0.25", "0.5"]
NAMES = {"0.0": "Full image", "0.1": "Core >= 10% peak", "0.25": "Core >= 25% peak",
         "0.5": "Core >= 50% peak"}


def _png(path):
    return np.asarray(Image.open(path), dtype=float)


def make() -> None:
    """Write each draw's shadow onto the matching real training photo."""
    log = []
    for d in DRAWS:
        base = SYN / f"ba72_hr_s{d}"
        for t in json.loads((base / "p90" / "truth_train.json").read_text()):
            if not t["blocked"]:
                continue
            k = t["train_index"]
            cal_real = json.loads((ic.BASE / "real_photos/dataset/train/BA72" / f"{k:04d}"
                                   / "calibration_properties.json").read_text())
            cal_syn = json.loads((base / "p90/dataset/train/BA72" / f"{k:04d}"
                                  / "calibration_properties.json").read_text())
            assert cal_real["incident_ray_direction"] == cal_syn["incident_ray_direction"], (d, k)
            real = _png(ic.BASE / "real_photos/dataset/train/BA72" / f"{k:04d}" / "flux_image.png")
            clean = gaussian_filter(_png(base / "clean/dataset/train/BA72" / f"{k:04d}" / "flux_image.png"),
                                    ic.SMOOTH_PX)
            blocked = gaussian_filter(_png(base / "p90/dataset/train/BA72" / f"{k:04d}" / "flux_image.png"),
                                      ic.SMOOTH_PX)
            blocked = blocked * (1 - t["blocked_pct"] / 100) * clean.sum() / blocked.sum()
            eps = ic.FLOOR * clean.max()
            trans = np.clip((blocked + eps) / (clean + eps), 0, 1)
            trans = shift(trans, ic.centroid(real) - ic.centroid(clean), order=1, mode="nearest")
            f = real * trans
            got = 100 * (1 - f.sum() / real.sum())
            IMG.mkdir(parents=True, exist_ok=True)
            Image.fromarray((f / f.max() * 255).clip(0, 255).astype(np.uint8), mode="L").save(
                IMG / f"d{d}_k{k:04d}.png")
            log.append(dict(draw=d, k=k, true_pct=t["blocked_pct"], removed_from_real_pct=got))
    (OUT / "injected.json").write_text(json.dumps(log, indent=1))
    print("shadowed images", len(log))


def worker(shard: int) -> None:
    """Score one shard: refit the sun, render, apply the four masks."""
    gs._imports()
    logging.disable(logging.INFO)
    jobs = json.loads((OUT / "injected.json").read_text())[shard::N_SHARDS]
    dest = OUT / f"shard{shard}.json"
    results = json.loads(dest.read_text()) if dest.exists() else []
    done = {(x["draw"], x["k"]) for x in results}
    r = gs.hd.renderer()
    rows = [r.hg.names.index(n) for n in gs.bm.REAL_BLOCKERS]
    jac: dict = {}
    original = r.render
    for job in jobs:
        d, k = job["draw"], job["k"]
        if (d, k) in done:
            continue
        start = time.monotonic()
        cal = json.loads((ic.BASE / "real_photos/dataset/train/BA72" / f"{k:04d}"
                          / "calibration_properties.json").read_text())
        img = np.asarray(Image.open(IMG / f"d{d}_k{k:04d}.png"), dtype=np.float32) / 255
        size = one.estimate_sun(r, cal, img)
        calls = []

        def capture(*args, **kwargs):
            f, b = original(*args, **kwargs)
            calls.append((args[3], f.copy()))
            return f, b

        r.render = capture
        try:
            result = gs.photo_gain(r, cal, img, size, None, None, rows, jac)
        finally:
            r.render = original
        unb = [f for blocking, f in calls if not blocking]
        pred = one.average(unb[-gs.SEEDS:])
        lo = one.average(unb[-3 * gs.SEEDS:-2 * gs.SEEDS])
        hi = one.average(unb[-2 * gs.SEEDS:-gs.SEEDS])
        bcalls = [f for blocking, f in calls if blocking]
        cursor = 0
        candidates = []
        for pose in result["poses"]:
            cursor += 1
            if pose["gain"] is not None:
                candidates.append((pose["pose"], one.average(bcalls[cursor:cursor + gs.SEEDS])))
                cursor += gs.SEEDS
        w, h = gs.bm.target_plate_dimensions(r.scenario, int(cal["target_area_index"]))
        scores = pilot.masked_scores(np.flipud(img), pred, candidates, lo, hi, w, h)
        discrepancy = abs(scores["0.0"]["gain"] - result["gain"])
        assert discrepancy < 1e-8, (d, k, discrepancy)
        results.append(dict(draw=d, k=k, true_pct=job["true_pct"], scores=scores, sun_fit_mrad=size,
                            seconds=time.monotonic() - start))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(dest)
        print(d, k, "done", len(results), "/", len(jobs), "seconds", round(results[-1]["seconds"], 1), flush=True)
    assert len(results) == len(jobs)


def report() -> None:
    """Rise of the score from each added shadow, relative to real photo spread."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    one_dir = gs.OUT / "core_one_draw"
    orig = {x["k"]: x for x in json.loads((one_dir / "real_photos_train.json").read_text())}
    clean = json.loads((one_dir / "clean_train.json").read_text())
    rows = [x for s in range(N_SHARDS) for x in json.loads((OUT / f"shard{s}.json").read_text())]
    assert len(rows) == len(json.loads((OUT / "injected.json").read_text()))
    ks = np.array([x["k"] for x in rows])
    pct = np.array([x["true_pct"] for x in rows])
    photos = np.unique(ks)
    rng = np.random.default_rng(0)
    table = []
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    for ax, lv in zip(axes, LEVELS):
        g = lambda x: x["scores"][lv]["gain"]  # noqa: E731
        real = np.array([g(orig[k]) for k in sorted(orig)])
        q1, q3 = np.quantile(real, [0.25, 0.75])
        spread = q3 - q1
        a = np.array([g(orig[k]) for k in ks])
        b = np.array([g(x) for x in rows])
        rise = (b - a) / spread
        lim = float(np.quantile([g(x) for x in clean], 0.99))
        # bootstrap over real photos (shadows of the same photo are not independent)
        boot_med, boot_up = [], []
        for _ in range(2000):
            pick = rng.choice(photos, len(photos))
            idx = np.concatenate([np.flatnonzero(ks == p) for p in pick])
            rr = np.array([g(orig[p]) for p in pick])
            sp = np.subtract(*np.quantile(rr, [0.75, 0.25]))
            boot_med.append(np.median((b[idx] - a[idx]) / sp))
            boot_up.append(np.mean(b[idx] > a[idx]))
        lo_m, hi_m = np.quantile(boot_med, [0.05, 0.95])
        lo_u, hi_u = np.quantile(boot_up, [0.05, 0.95])
        rho = spearmanr(pct, b - a).statistic
        table.append((NAMES[lv], np.mean(b > a), lo_u, hi_u, np.median(rise), lo_m, hi_m,
                      np.mean(a > lim), np.mean(b > lim), rho))
        ax.scatter(pct, rise, s=9, alpha=.45, color="#2a6fb0", edgecolors="none")
        edges = np.arange(5, 55, 5)
        mids, meds = [], []
        for l, h in zip(edges[:-1], edges[1:]):
            m = (pct >= l) & (pct < h)
            if m.sum() >= 5:
                mids.append((l + h) / 2)
                meds.append(np.median(rise[m]))
        ax.plot(mids, meds, color="k", lw=2, label="median per 5 % bin")
        ax.axhline(0, color="0.5", lw=1)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xlabel("Rays blocked by the added shadow (%)")
        ax.set_title(f"{NAMES[lv]}\nscore up {np.mean(b > a):.0%}, median rise {np.median(rise):.2f} "
                     f"({lo_m:.2f}-{hi_m:.2f})", fontsize=10.5)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[0].set_ylabel("Score rise / real spread")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(f"Real BA72: {len(rows)} added shadows from 8 draws on {len(photos)} training photos\n"
                 "score with shadow minus the same photo without, divided by the spread of real BA72 scores",
                 fontsize=12, y=1.06)
    fig.savefig(OUT / "core_injected_draws.png", dpi=150, bbox_inches="tight")

    lines = ["# Run A, all draws: does an added shadow raise the score on real BA72 photos?", "",
             f"{len(rows)} shadows (random tilts, p90, draws 0-7, {pct.min():.0f}-{pct.max():.0f} % of rays) on "
             f"{len(photos)} real BA72 training photos; test and validation photos untouched. Pair = the same photo "
             "without a shadow. Sun size re-fitted on every shadowed image. Rise is divided by the interquartile "
             "range of the 49 real BA72 training scores. 90 % ranges: bootstrap over real photos. Limit: 99th "
             "percentile of the 49 simulated unblocked training photos (draw 0).", "",
             "| Pixels used | Score up | 90 % range | Median rise / spread | 90 % range | Over limit without | "
             "Over limit with | Spearman rise vs blocked % |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for t in table:
        lines.append(f"| {t[0]} | {t[1]:.0%} | {t[2]:.0%}-{t[3]:.0%} | {t[4]:.2f} | {t[5]:.2f}-{t[6]:.2f} | "
                     f"{t[7]:.0%} | {t[8]:.0%} | {t[9]:+.2f} |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def launch(shard: int) -> None:
    """Run one shard in its own process."""
    env = dict(os.environ, BLOCKMIX_HID="BA72", BLOCKMIX_TAG="ba72_hr",
               BLOCKMIX_SCREEN="", MPLCONFIGDIR="/private/tmp/thesis-mpl")
    with (OUT / f"shard{shard}.log").open("a") as log:
        subprocess.run([sys.executable, __file__, "shard", str(shard)], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[1] == "shard":
        worker(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "make":
        make()
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        with ThreadPoolExecutor(max_workers=N_SHARDS) as pool:
            list(pool.map(launch, range(N_SHARDS)))
