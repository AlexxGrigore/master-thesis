"""Detection rate for LIGHTLY blocked photos (1-10 %), 3-tilt world, no training.

The sunvar datasets only contain blocked photos with >= 8 % blocked. Here every train photo of each draw
(same sun position, per-photo sun size and theta* as sunvar) is rendered blocked at a random level in
[1, 10] %: a random direction of the three real-blocker tilts, scaled from stowed until the level is hit
(bisection). The unchanged detector (covariance shape change, sun-size direction removed, flag limit = 99th
percentile on the other draws' clean photos) scores them.

Output: datasets/synthetic/ba72_blockmix_s<d>/sunlight/ (+ truth.json, detector_scores.json) and the
figure new_outputs/BA72/blockmix/presentation/fig12_detection_by_level.png (with the sunvar photos).

Usage
-----
    python light_blocking_detection.py            # generate + score draws 0-7, then plot
    python light_blocking_detection.py --plot-only
"""

from __future__ import annotations

import json
import logging
import pathlib
import shutil
import sys
import time

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import blockmix_ba72 as bm  # noqa: E402

log = logging.getLogger("light_blocking")
DRAWS = range(8)
VARIANT = "sunlight"
LEVEL_RANGE = (1.0, 10.0)
SEED = 555
BISECT = 10
BINS = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 100))


def generate(draw: int, device) -> None:
    import sunblock_pipeline_ba72 as sp
    sp.DRAW = draw
    world = sp.SunVarWorld(draw, device)
    s0 = world.boundaries["train"][0]
    sun_truth = json.loads((bm.root(draw) / "sunvar" / "truth.json").read_text())
    out = bm.root(draw) / VARIANT / "dataset"
    if out.parent.exists():
        shutil.rmtree(out.parent)
    shutil.copytree(bm.root(draw) / "sunvar_clean" / "dataset", out)  # clean photos, same per-photo sun
    rng = np.random.default_rng(SEED + draw)
    truth, t0 = [], time.time()
    for t in sun_truth:
        k, i = t["train_index"], s0 + t["train_index"]
        rec = {"train_index": k, "sun_mrad": t["sun_mrad"], "blocked": False, "blocked_pct": 0.0, "tilts": {}}
        rows = world.real_blockers(i)
        if rows:
            world.set_sun(t["sun_mrad"])
            target = float(rng.uniform(*LEVEL_RANGE))
            for _ in range(10):  # a tilt direction that can reach the target level
                direction = rng.uniform(0.0, 1.0, len(rows))

                def tilts(a: float) -> dict[int, float]:
                    return {r: float(1.0 - a * (1.0 - u)) for r, u in zip(rows, direction)}

                full = world.render_tilts(i, tilts(1.0))[1] * 100
                if full >= target:
                    break
            if full >= target:
                lo, hi = 0.0, 1.0
                for _ in range(BISECT):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if world.render_tilts(i, tilts(mid))[1] * 100 < target else (lo, mid)
                flux, bf, cen = world.render_tilts(i, tilts(hi))
                bm._save_sample(out / "train" / bm.HID / f"{k:04d}", flux, cen)
                rec.update(blocked=True, blocked_pct=bf * 100,
                           tilts={world.hg.names[r]: v for r, v in tilts(hi).items()})
        truth.append(rec)
    (out.parent / "truth.json").write_text(json.dumps(truth, indent=1))
    n = sum(t["blocked"] for t in truth)
    log.info(f"s{draw}: {n} lightly blocked photos generated ({(time.time() - t0) / 60:.1f} min)")


def rates() -> tuple[list[tuple[float, bool]], float, int]:
    """(blocked %, flagged) for every blocked photo of sunvar + sunlight; false-alarm rate on sunvar clean."""
    clean = {d: json.loads((bm.root(d) / "defl_free" / "detector_scores.json").read_text()) for d in DRAWS}
    rows, fa, n_clean = [], 0, 0
    for d in DRAWS:
        lim = np.quantile([x["z"]["covariance_sun_proj"] for o in DRAWS if o != d for x in clean[o]],
                          1 - bm.CALIB_FPR)
        for variant in ("sunvar", VARIANT):
            truth = {t["train_index"]: t for t in json.loads((bm.root(d) / variant / "truth.json").read_text())}
            for x in json.loads((bm.root(d) / variant / "detector_scores.json").read_text()):
                t = truth[x["train_index"]]
                flagged = x["z"]["covariance_sun_proj"] > lim
                if t["blocked"]:
                    rows.append((t["blocked_pct"], flagged))
                elif variant == "sunvar":
                    fa += flagged
                    n_clean += 1
    return rows, fa / n_clean, n_clean


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, fa_rate, n_clean = rates()
    b = np.array(rows, dtype=float)
    labels, vals, ns = [], [], []
    for lo, hi in BINS:
        s = b[(b[:, 0] >= lo) & (b[:, 0] < hi)]
        labels.append(f"< {hi} %" if lo == 0 else (f"> {lo} %" if hi == 100 else f"{lo}-{hi} %"))
        vals.append(100 * s[:, 1].mean() if len(s) else np.nan)
        ns.append(len(s))
        log.info(f"{labels[-1]}: {int(s[:, 1].sum())}/{len(s)} caught")
    log.info(f"false alarms on clean photos: {100 * fa_rate:.1f} % of {n_clean}")
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    cmap = plt.get_cmap("Oranges")
    for k, (v, n) in enumerate(zip(vals, ns)):
        ax.bar(k, v, width=0.65, color=cmap(0.35 + 0.6 * k / (len(vals) - 1)))
        ax.text(k, v + 1.5, f"{v:.0f} %", ha="center", va="bottom", fontsize=13, fontweight="bold", color="0.2")
    ax.set_xticks(range(len(labels)), labels, fontsize=12)
    ax.set_xlabel("share of the photo's light that is blocked", fontsize=12)
    ax.set_ylabel("blocked photos detected [%]", fontsize=12)
    ax.set_title("Blocking detection, simulated BA72 photos", fontsize=13, pad=12)
    ax.set_ylim(0, 112)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = bm.gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "presentation" / "fig12_detection_by_level.png"
    fig.savefig(out, dpi=160, facecolor="white")
    log.info(f"wrote {out}")


def main() -> None:
    from artist.util import get_device, set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if "--plot-only" not in sys.argv:
        import gen_kr_dataset as gen
        import gen_study_dataset as gsd
        from blocking_detection_flux_ladder import LadderRenderer
        device = get_device()
        r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
        for d in DRAWS:
            if not (bm.root(d) / VARIANT / "truth.json").exists():
                generate(d, device)
            if not (bm.root(d) / VARIANT / "detector_scores.json").exists():
                bm.score(d, VARIANT, r)
                log.info(f"s{d}: scored")
    plot()


if __name__ == "__main__":
    main()
