"""Sun size -> blocking detection -> neighbour tilts, per photo, on BA72's REAL PAINT calibration images.

Same three steps as ``sunblock_pipeline_ba72.py`` (validated there on simulated photos with known truth):
  1. sun size      variance method (spread of re-aimed blocking-free renders at 2.4 / 3.4 / 4.4 mrad,
                   inverted for the photo's own spread)
  2. detection     spot-shape change vs the blocking-free prediction at that sun size, compared with
                   renders under random kinematic error; flag limit z = 7.6 (calibrated on SIMULATED clean
                   photos: real photos have no truth, and BA72 has almost no photos that cannot be blocked)
  3. blocking      sun size fixed; one tilt per real blocker (AZ70, AZ71, BA71); 4x4x4 grid + Nelder-Mead on
                   the noise-corrected chi-square, images lined up on their centres. Run on EVERY photo; the
                   pipeline answer is the fit on flagged photos and 0 % otherwise.

Differences from the simulated run: Stage-1 calibrated kinematics (not nominal), camera blur 1.25 px, and the
89 photos of benchmark_split-balanced_train-50_validation-20 (train + validation + test).

Checks without truth:
  - misplaced flux (share of light that must move, photo vs prediction) before / after the blocking fit, and
    the model's own floor (one extra render of the fitted model vs its 4-render mean: what a PERFECT model
    would leave, ray noise only)
  - fitted blocking vs the most blocking the three neighbours can cause at that sun position (geometry)
  - fitted blocking over the day (sun azimuth / elevation) and per neighbour

Outputs: new_outputs/BA72/sunblock_real/ (records.json, images.npz, summary.json, plots).

Usage
-----
    python sunblock_real_ba72.py [--max-photos N]
    python sunblock_real_ba72.py --plots-only
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_amount_fit import _register, chi2, model_image  # noqa: E402
from blocking_detection_features import ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from blocking_realdata_ba72 import load_real_samples, sun_angles  # noqa: E402
from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces,
)
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger("sunblock_real")

Z_LIMIT = 7.576
CURVE_SUNS = (2.4, 3.4, 4.4)
PRED_SEEDS = 4
N_NULL = 20
AIM_STEP_M = 0.3
AIM_ITERATIONS = 2
TILT_GRID = (1.0, 0.66, 0.33, 0.0)
FIT_SEEDS = 4
FIT_SEED0 = 1000
FLOOR_SEED = 5000
MAXFEV_TILTS = 40
SEED0 = 300_000
OUT = gen._ROOT / "new_outputs" / "BA72" / "sunblock_real"
TARGET_NAMES = {0: "multi-focus tower", 1: "lower receiver target", 2: "upper receiver target"}
NB_COLORS = {"AZ70": "#0072B2", "AZ71": "#009E73", "BA71": "#CC79A7"}


def q8(f: np.ndarray) -> np.ndarray:
    m = f.max()
    return np.round(f / m * 255) / 255 if m > 0 else f


def run(max_photos: int | None) -> None:
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=True)
    hg, dev = r.hg, r.device
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    samples = load_real_samples(r)[:max_photos]
    log.info(f"{len(samples)} real photos")
    rng = np.random.default_rng(bm.NULL_SEED)
    records, arrays, jac_by_target, t0 = [], {}, {}, time.time()
    seed = SEED0
    for n, smp in enumerate(samples):
        sun, tt = smp["sun"].to(dev).view(1, 4), smp["target"]
        aim = smp["centroid"].to(dev).view(1, 4).clone().float()
        w, h = target_plate_dimensions(r.scenario, tt)

        def desc(f: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(f, w, h)

        def renders(k: int, surfaces=None, prior_error: bool = False, fixed_seed: int | None = None):
            nonlocal seed
            out = []
            for i in range(k):
                sd = (fixed_seed + i) if fixed_seed is not None else seed + i
                if prior_error:
                    with bm._PriorPerturbation(r, rng):
                        f, bf = r.render(sun, [], None, surfaces is not None, seed=sd, aim_point=aim,
                                         target_index=tt, surfaces=surfaces)
                else:
                    f, bf = r.render(sun, [], None, surfaces is not None, seed=sd, aim_point=aim,
                                     target_index=tt, surfaces=surfaces)
                out.append((q8(f), bf))
            if fixed_seed is None:
                seed += k
            return out

        def mean_desc(k: int = PRED_SEEDS) -> ShapeDescriptor:
            return desc(np.mean([f for f, _ in renders(k)], axis=0))

        raw = smp["flux"].astype(np.float64)
        gt = desc(raw)

        # ---- step 1: sun size (variance), after moving the prediction onto the measured centroid ----
        def refine_aim(iterations: int) -> float:
            nonlocal aim
            if tt not in jac_by_target:
                base = mean_desc().mu
                cols = []
                for axis in (0, 2):
                    saved = aim.clone()
                    aim[0, axis] += AIM_STEP_M
                    cols.append((mean_desc().mu - base) / AIM_STEP_M)
                    aim = saved
                jac_by_target[tt] = np.linalg.inv(np.column_stack(cols))
            miss = 0.0
            for _ in range(iterations):
                delta = gt.mu - mean_desc().mu
                miss = float(np.linalg.norm(delta))
                step = jac_by_target[tt] @ delta
                aim[0, 0] += float(step[0])
                aim[0, 2] += float(step[1])
            return miss

        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
        refine_aim(AIM_ITERATIONS)
        curve, curve_cov = [], []
        for s in CURVE_SUNS:
            r.set_sunshape(s)
            imgs = [f for f, _ in renders(PRED_SEEDS)]
            curve.append(np.mean([stat_variance(desc(f)) for f in imgs]))
            curve_cov.append(desc(np.mean(imgs, axis=0)).cov)
        sun_dir = bm._vec(curve_cov[-1] - curve_cov[0])
        sun_dir /= np.linalg.norm(sun_dir)
        k_fit, a_fit = np.polyfit(np.square(CURVE_SUNS), curve, 1)
        s_hat = float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0)))
        r.set_sunshape(s_hat)
        aim_miss = refine_aim(1)

        # ---- step 2: detection ----
        pred = mean_desc()

        def feats(d: ShapeDescriptor) -> dict[str, float]:
            f = features(d, pred, r.hel_dist_m)
            v = bm._vec(d.cov - pred.cov)
            f["covariance_sun_proj"] = float(np.linalg.norm(v - (v @ sun_dir) * sun_dir) / np.linalg.norm(pred.cov))
            return f

        f_gt = feats(gt)
        null = [feats(desc(f)) for f, _ in renders(N_NULL, prior_error=True)]
        z = {key: float((f_gt[key] - np.mean([x[key] for x in null])) / max(np.std([x[key] for x in null]), 1e-12))
             for key in bm.DET_FEATURES}
        z_max = max(z.values())

        # ---- step 3: tilts with the sun size fixed ----
        rows = [b for b in identify_blockers(r.scenario, hg, r.hel_idx, sun[0], tt, aim, dev)
                if hg.names[b] in bm.REAL_BLOCKERS]
        los = aim[0, :3].detach().cpu() - hg.positions[r.hel_idx, :3].detach().cpu()
        with torch.no_grad():
            base_surf = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)

        def surf_for(tilts) -> torch.Tensor:
            surf = base_surf.clone()
            for row, t in zip(rows, tilts):
                surf[row] = manually_rotated_surfaces(
                    hg, row, blocker_rotation_facing_direction(los, float(np.clip(t, 0.0, 1.0)))).to(dev)
            return surf

        g = _register(gt, gt.mu)
        p0 = model_image(renders(FIT_SEEDS, fixed_seed=FIT_SEED0), gt.mu, desc)
        weight = 1.0 / np.maximum(p0[0], 0.05 * p0[0].max())
        chi_none = chi2(g, p0, weight)
        cache: dict[tuple, tuple[float, float, np.ndarray]] = {}

        def evaluate(tilts) -> float:
            key = tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in tilts)
            if key not in cache:
                rr = renders(FIT_SEEDS, surfaces=surf_for(key), fixed_seed=FIT_SEED0)
                mi = model_image(rr, gt.mu, desc)
                cache[key] = (chi2(g, mi, weight), float(np.mean([b for _, b in rr])) * 100, mi[0])
            return cache[key][0]

        fit_img, fit_pct, max_pct, tilts_out, single = p0[0], 0.0, 0.0, {}, {}
        best = None
        if rows:
            for combo in itertools.product(TILT_GRID, repeat=len(rows)):
                evaluate(combo)
            max_pct = max(v[1] for v in cache.values())
            start = min(cache, key=lambda c: cache[c][0])
            simplex = [list(start)] + [list(np.clip(np.array(start) + np.eye(len(rows))[j]
                                                    * (-0.15 if start[j] > 0.5 else 0.15), 0, 1))
                                       for j in range(len(rows))]
            minimize(evaluate, list(start), method="Nelder-Mead",
                     options={"initial_simplex": simplex, "maxfev": MAXFEV_TILTS, "xatol": 1e-2, "fatol": 1e-9})
            best = min(cache, key=lambda c: cache[c][0])
            if cache[best][0] < chi_none:
                fit_img, fit_pct = cache[best][2], cache[best][1]
                tilts_out = {hg.names[row]: t for row, t in zip(rows, best)}
                for j, row in enumerate(rows):
                    solo = [best[m] if m == j else 1.0 for m in range(len(rows))]
                    single[hg.names[row]] = float(np.mean([b for _, b in renders(2, surfaces=surf_for(solo))])) * 100
            else:
                best = None
        # the model's own floor: one more render of the fitted model vs its 4-render mean
        extra = renders(1, surfaces=surf_for(best) if best is not None else None, fixed_seed=FLOOR_SEED)
        floor_img = _register(desc(extra[0][0]), gt.mu)

        az, el = sun_angles(sun)
        rec = {"split": smp["split"], "index": smp["index"], "target": tt, "sun_azimuth_deg": az,
               "sun_elevation_deg": el, "sun_fit": s_hat, "aim_miss_m": aim_miss, "z": z, "z_max": z_max,
               "flagged": bool(z_max > Z_LIMIT), "blockers": [hg.names[b] for b in rows],
               "max_possible_pct": max_pct, "fit_pct": fit_pct, "fit_tilts": tilts_out, "fit_single_pct": single,
               "chi2_noblock": chi_none, "chi2_fit": min(chi_none, cache[best][0]) if best is not None else chi_none,
               "l1_noblock": 0.5 * float(np.abs(g - p0[0]).sum()),
               "l1_fit": 0.5 * float(np.abs(g - fit_img).sum()),
               "l1_model_floor": 0.5 * float(np.abs(floor_img - fit_img).sum())}
        rec["pipeline_pct"] = rec["fit_pct"] if rec["flagged"] else 0.0
        records.append(rec)
        key = f"{n}"
        arrays[f"{key}_photo"], arrays[f"{key}_noblock"], arrays[f"{key}_fit"] = g, p0[0], fit_img
        log.info(f"  #{n:02d} {smp['split'][:5]:5} t{tt} az {az:5.1f} el {el:4.1f} | sun {s_hat:.2f} | "
                 f"z {z_max:6.1f}{'*' if rec['flagged'] else ' '} | fit {fit_pct:5.1f}% (max {max_pct:4.1f}%) "
                 f"{ {k: round(v, 1) for k, v in single.items()} } | misplaced {rec['l1_noblock'] * 100:.1f}% -> "
                 f"{rec['l1_fit'] * 100:.1f}% (floor {rec['l1_model_floor'] * 100:.1f}%) ({time.time() - t0:.0f}s)")
        (OUT / "records.json").write_text(json.dumps(records, indent=1))
    np.savez_compressed(OUT / "images.npz", **{k: v.astype(np.float32) for k, v in arrays.items()})


# --------------------------------------------------------------------------------------------- #
# Summary and plots                                                                              #
# --------------------------------------------------------------------------------------------- #
def summary(records: list[dict]) -> dict:
    fl = [x for x in records if x["flagged"]]
    nf = [x for x in records if not x["flagged"]]
    med = lambda g, k: float(np.median([x[k] for x in g])) if g else None  # noqa: E731
    out = {
        "n_photos": len(records),
        "sun_mrad": {"median": med(records, "sun_fit"),
                     "p10": float(np.percentile([x["sun_fit"] for x in records], 10)),
                     "p90": float(np.percentile([x["sun_fit"] for x in records], 90)),
                     "per_target": {TARGET_NAMES.get(t, t): med([x for x in records if x["target"] == t], "sun_fit")
                                    for t in sorted({x["target"] for x in records})}},
        "flagged": len(fl),
        "z_max_median": med(records, "z_max"),
        "fit_pct_median": {"flagged": med(fl, "fit_pct"), "not_flagged": med(nf, "fit_pct")},
        "fit_above_max_possible": sum(x["fit_pct"] > x["max_possible_pct"] + 0.5 for x in records),
        "misplaced_flux_pct_median": {n: {k: (None if med(g, k) is None else 100 * med(g, k))
                                          for k in ("l1_noblock", "l1_fit", "l1_model_floor")}
                                      for n, g in (("flagged", fl), ("not_flagged", nf))},
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))
    log.info(json.dumps(out, indent=1))
    return out


def plot_overview(records: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    tcol = {0: "#009E73", 1: "#0072B2", 2: "#D55E00"}

    ax = axes[0, 0]  # sun size
    for t in sorted({x["target"] for x in records}):
        g = [x for x in records if x["target"] == t]
        ax.scatter([x["sun_elevation_deg"] for x in g], [x["sun_fit"] for x in g], s=30, color=tcol.get(t, "grey"),
                   edgecolor="black", lw=0.4, label=f"{TARGET_NAMES.get(t, t)} (n = {len(g)})")
    ax.axhline(CALIBRATED_SUNSHAPE_STD_MRAD, color="black", ls=":", lw=1, label="old per-heliostat value 3.36")
    ax.set_xlabel("sun elevation [deg]")
    ax.set_ylabel("estimated sun size [mrad]")
    ax.set_title("step 1: sun size per photo")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]  # detection vs geometry
    ax.scatter([x["max_possible_pct"] for x in records], [max(x["z_max"], 0.1) for x in records], s=30,
               c=["#D55E00" if x["flagged"] else "#8C8C8C" for x in records], edgecolor="black", lw=0.4)
    ax.axhline(Z_LIMIT, color="#0072B2", ls="--", label=f"flag limit z = {Z_LIMIT:.1f} (from simulation)")
    ax.set_yscale("log")
    ax.set_xlabel("most blocking the neighbours can cause here [%]")
    ax.set_ylabel("detector score z (log)")
    ax.set_title(f"step 2: {sum(x['flagged'] for x in records)} of {len(records)} photos flagged")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]  # fitted vs possible
    lim = max(x["max_possible_pct"] for x in records) + 3
    ax.plot([0, lim], [0, lim], color="black", lw=1, label="fit = most possible")
    ax.scatter([x["max_possible_pct"] for x in records], [x["fit_pct"] for x in records], s=30,
               c=["#D55E00" if x["flagged"] else "#8C8C8C" for x in records], edgecolor="black", lw=0.4)
    ax.scatter([], [], color="#D55E00", label="flagged")
    ax.scatter([], [], color="#8C8C8C", label="not flagged (pipeline: 0 %)")
    ax.set_xlabel("most blocking the neighbours can cause here [%]")
    ax.set_ylabel("fitted blocking [%]")
    ax.set_title("step 3: fitted blocking vs what the geometry allows")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]  # over the day, per neighbour
    fl = sorted([x for x in records if x["flagged"]], key=lambda x: x["sun_azimuth_deg"])
    bottom = np.zeros(len(fl))
    xs = [x["sun_azimuth_deg"] for x in fl]
    for nb, c in NB_COLORS.items():
        vals = np.array([x["fit_single_pct"].get(nb, 0.0) for x in fl])
        ax.bar(xs, vals, bottom=bottom, width=1.6, color=c, label=nb)
        bottom += vals
    ax.set_xlabel("sun azimuth [deg]")
    ax.set_ylabel("fitted blocking by each neighbour alone [%]")
    ax.set_title("step 3: who blocks, over the day (flagged photos)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("BA72, 89 real PAINT photos: sun size -> detection -> neighbour tilts", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "real_overview.png", dpi=150)
    plt.close(fig)


def plot_similarity(records: list[dict]) -> None:
    cols = [("no blocking", "l1_noblock", "#56B4E9"), ("fitted blocking", "l1_fit", "#E69F00"),
            ("perfect-model floor\n(ray noise only)", "l1_model_floor", "#009E73")]
    groups = [(n, g) for n, g in (("not flagged", [x for x in records if not x["flagged"]]),
                                  ("flagged", [x for x in records if x["flagged"]])) if g]
    fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (name, group) in zip(axes, groups):
        for i, (label, key, color) in enumerate(cols):
            vals = np.array([x[key] for x in group]) * 100
            jit = np.random.default_rng(i).uniform(-0.12, 0.12, len(vals))
            ax.scatter(i + jit, vals, s=24, color=color, edgecolor="black", lw=0.4, zorder=3)
            if len(vals):
                ax.hlines(np.median(vals), i - 0.3, i + 0.3, color="black", lw=2, zorder=4)
        for x in group:
            ax.plot(range(3), [x[c[1]] * 100 for c in cols], color="#dddddd", lw=0.5, zorder=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels([c[0] for c in cols])
        ax.set_title(f"{name} photos (n = {len(group)}); bar = median")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("misplaced flux between photo and prediction [%]")
    fig.suptitle("BA72 real photos: how alike are the predicted and the photographed flux?", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "real_flux_similarity.png", dpi=150)
    plt.close(fig)


def plot_gallery(records: list[dict]) -> None:
    arrays = np.load(OUT / "images.npz")
    order = sorted(range(len(records)), key=lambda i: -records[i]["pipeline_pct"])
    fl = [i for i in order if records[i]["flagged"]]
    picks = fl[:: max(1, len(fl) // 4)][:4] + [i for i in order if not records[i]["flagged"]][:2]
    labels = ("real photo", "prediction:\nno blocking", "prediction:\nfitted blocking", "photo - fitted")
    fig, axes = plt.subplots(4, len(picks), figsize=(2.9 * len(picks), 13.2), squeeze=False)
    for j, i in enumerate(picks):
        x = records[i]
        g, p0, pf = (arrays[f"{i}_{n}"] for n in ("photo", "noblock", "fit"))
        vmax = g.max()
        mu = np.array(np.unravel_index(np.argmax(gaussian_filter(g, 4)), g.shape))
        half = 60
        sl = (slice(max(mu[0] - half, 0), mu[0] + half), slice(max(mu[1] - half, 0), mu[1] + half))
        for row, (img, cmap, lo, hi) in enumerate(((g, "inferno", 0, vmax), (p0, "inferno", 0, vmax),
                                                   (pf, "inferno", 0, vmax),
                                                   (g - pf, "RdBu_r", -0.35 * vmax, 0.35 * vmax))):
            ax = axes[row, j]
            ax.imshow(img[sl], cmap=cmap, origin="lower", vmin=lo, vmax=hi)
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(labels[row], fontsize=10)
        tag = f"flagged, fit {x['fit_pct']:.0f} %" if x["flagged"] else f"not flagged (fit {x['fit_pct']:.0f} %)"
        axes[0, j].set_title(f"{x['split']} #{x['index']}: {tag}\naz {x['sun_azimuth_deg']:.0f}, "
                             f"el {x['sun_elevation_deg']:.0f} deg, sun {x['sun_fit']:.2f} mrad", fontsize=9)
        axes[1, j].set_xlabel(f"misplaced flux {x['l1_noblock'] * 100:.1f} %", fontsize=9)
        axes[2, j].set_xlabel(f"misplaced flux {x['l1_fit'] * 100:.1f} % (floor {x['l1_model_floor'] * 100:.1f} %)",
                              fontsize=9)
    fig.suptitle("BA72 real photos vs prediction (sun size from step 1, blocking from step 3; "
                 "images lined up on their centres)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "real_gallery.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-photos", type=int, default=None)
    ap.add_argument("--plots-only", action="store_true")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.plots_only:
        run(args.max_photos)
    records = json.loads((OUT / "records.json").read_text())
    summary(records)
    plot_overview(records)
    plot_similarity(records)
    plot_gallery(records)


if __name__ == "__main__":
    main()
