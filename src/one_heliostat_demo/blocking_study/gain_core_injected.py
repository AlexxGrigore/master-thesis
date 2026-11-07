"""Run A of the core-cut choice: real BA72 photos with a known added shadow.

Scores the 24 real BA72 training photos that received a shadow with the same
four core masks as ``gain_core_one_draw.py`` (full image, >=10/25/50 % of the
smoothed unblocked prediction peak). Each is paired with the same photo without
the shadow, whose core scores already exist in
``core_one_draw/real_photos_train.json`` (the unshadowed images are pixel
identical to the real photos). Rendering only, no training.

Usage (from this directory)::

    python gain_core_injected.py          # 3 workers, then report
    python gain_core_injected.py report   # report only
"""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import gain_score as gs
import gain_core_pilot as pilot
import gain_core_one_draw as one

OUT = gs.OUT / "core_injected"
VARIANT = "real_injected"
N_SHARDS = 3


def shadowed_ids() -> list[int]:
    """Return the training indices that received a shadow."""
    import injected_real_check as ic

    log = json.loads((ic.BASE / VARIANT / "injected.json").read_text())
    return [x["k"] for x in log if x["blocked"]]


def worker(shard: int) -> None:
    """Score one shard of the shadowed photos for all four masks."""
    gs._imports()
    logging.disable(logging.INFO)
    dest = OUT / f"shard{shard}.json"
    results = json.loads(dest.read_text()) if dest.exists() else []
    done = {x["k"] for x in results}
    ids = shadowed_ids()[shard::N_SHARDS]
    base = gs.bm.root(0) / VARIANT
    raw = np.load(gs.RAW / f"BA72_{VARIANT}_train.npz")
    r = gs.hd.renderer()
    rows = [r.hg.names.index(n) for n in gs.bm.REAL_BLOCKERS]
    jac: dict = {}
    original = r.render
    for k in ids:
        if k in done:
            continue
        start = time.monotonic()
        folder = base / "dataset" / "train" / "BA72" / f"{k:04d}"
        cal = json.loads((folder / "calibration_properties.json").read_text())
        img = np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float32) / 255
        size = float(raw["sun"][k])
        lo = raw["lo"][k].astype(float)
        hi = raw["hi"][k].astype(float)
        calls = []

        def capture(*args, **kwargs):
            f, b = original(*args, **kwargs)
            calls.append((args[3], f.copy()))
            return f, b

        r.render = capture
        try:
            result = gs.photo_gain(r, cal, img, size, lo, hi, rows, jac)
        finally:
            r.render = original
        unb = [f for blocking, f in calls if not blocking]
        pred = one.average(unb[-gs.SEEDS:])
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
        assert discrepancy < 1e-8, (k, discrepancy)
        results.append(dict(k=k, variant=VARIANT, split="train", scores=scores,
                            baseline_check=discrepancy, sun_fit_mrad=size,
                            seconds=time.monotonic() - start))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(dest)
        print(k, "done", len(results), "/", len(ids), "seconds",
              round(results[-1]["seconds"], 1), flush=True)
    assert len(results) == len(ids)


def launch(shard: int) -> None:
    """Run one shard in its own process."""
    env = dict(os.environ, BLOCKMIX_HID="BA72", BLOCKMIX_TAG="ba72_hr",
               BLOCKMIX_SCREEN="", MPLCONFIGDIR="/private/tmp/thesis-mpl")
    with (OUT / f"shard{shard}.log").open("a") as log:
        subprocess.run([sys.executable, __file__, "shard", str(shard)], env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


LEVELS = ["0.0", "0.1", "0.25", "0.5"]
NAMES = {"0.0": "Full image", "0.1": "Core >= 10% peak", "0.25": "Core >= 25% peak",
         "0.5": "Core >= 50% peak"}


def report() -> None:
    """Paired plot and table: same real photo without and with its shadow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    import injected_real_check as ic

    one_dir = gs.OUT / "core_one_draw"
    load = lambda name: {x["k"]: x for x in json.loads((one_dir / name).read_text())}  # noqa: E731
    orig = load("real_photos_train.json")
    clean = list(load("clean_train.json").values())
    blocked = list(load("p90_train.json").values()) + list(load("p90_test.json").values()) \
        + list(load("p90_val.json").values())
    worst = list(load("pmax90_train.json").values())
    shad = {x["k"]: x for s in range(N_SHARDS) for x in json.loads((OUT / f"shard{s}.json").read_text())}
    log = {x["k"]: x for x in json.loads((ic.BASE / VARIANT / "injected.json").read_text())}
    ks = sorted(shad)
    assert ks == shadowed_ids() and len(ks) == 24
    pct = np.array([log[k]["true_pct"] for k in ks])
    real_all = orig

    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2), sharey=True)
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(pct.min(), pct.max())
    for ax, lv in zip(axes, LEVELS):
        g = lambda x: x["scores"][lv]["gain"]  # noqa: E731
        a = np.array([g(orig[k]) for k in ks])
        b = np.array([g(shad[k]) for k in ks])
        lim = float(np.quantile([g(x) for x in clean], 0.99))
        real = np.array([g(x) for x in real_all.values()])
        q1, q3 = np.quantile(real, [0.25, 0.75])
        d = b - a
        syn = np.mean([g(x) > lim for x in blocked])
        syn_w = np.mean([g(x) > lim for x in worst])
        rho = spearmanr(pct, d).statistic
        rows.append((NAMES[lv], np.mean(d > 0), np.median(d), q3 - q1, np.median(d) / (q3 - q1),
                     np.mean(a > lim), np.mean(b > lim), rho, syn, syn_w))
        s = 1e3
        for i in range(len(ks)):
            ax.plot([0, 1], [a[i] * s, b[i] * s], color=cmap(norm(pct[i])), lw=1.2, alpha=.85)
        ax.scatter(np.zeros(len(ks)), a * s, c=pct, cmap=cmap, norm=norm, s=18, zorder=3)
        ax.scatter(np.ones(len(ks)), b * s, c=pct, cmap=cmap, norm=norm, s=18, zorder=3)
        ax.plot([-.15, .15], [np.median(a) * s] * 2, color="k", lw=2.5)
        ax.plot([.85, 1.15], [np.median(b) * s] * 2, color="k", lw=2.5)
        ax.axhline(lim * s, color="0.4", ls="--", lw=1)
        ax.set_yscale("symlog", linthresh=0.05)
        ax.set_xticks([0, 1], ["without shadow", "with shadow"])
        ax.set_xlim(-.4, 1.4)
        ax.set_title(f"{NAMES[lv]}\nscore up on {np.mean(d > 0):.0%} of photos", fontsize=11)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Difference score (x 1e-3)")
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=.8, pad=.01)
    cb.set_label("Rays blocked by the added shadow (%)")
    fig.suptitle("Real BA72: the same 24 photos without and with an added shadow\n"
                 "black: median; dashed: limit from simulated unblocked photos", fontsize=12, y=1.08)
    fig.savefig(OUT / "core_injected_pairs.png", dpi=150, bbox_inches="tight")

    lines = ["# Run A: does an added shadow still raise the score on real BA72 photos?", "",
             "24 real BA72 training photos with a known added shadow (8-35 % of rays), each paired with the same photo "
             "without it. Same four masks, sun fits and candidate rules as `core_one_draw`. The limit is the 99th "
             "percentile of the 49 simulated unblocked training photos (draw 0), as in `core_one_draw`. "
             "Spread = interquartile range of the 49 real BA72 training scores.", "",
             "| Pixels used | Score up | Median rise | Real spread | Rise / spread | Over limit without | "
             "Over limit with | Spearman rise vs blocked % | Simulated random blocked over limit | "
             "Simulated worst case over limit |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r_ in rows:
        lines.append(f"| {r_[0]} | {r_[1]:.0%} | {r_[2]:.6f} | {r_[3]:.6f} | {r_[4]:.2f} | {r_[5]:.0%} | "
                     f"{r_[6]:.0%} | {r_[7]:+.2f} | {r_[8]:.0%} | {r_[9]:.0%} |")
    lines += ["", "Simulated columns are draw 0 only (77 random-tilt, 44 worst-case blocked photos)."]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[1] == "shard":
        worker(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        with ThreadPoolExecutor(max_workers=N_SHARDS) as pool:
            list(pool.map(launch, range(N_SHARDS)))
        report()
