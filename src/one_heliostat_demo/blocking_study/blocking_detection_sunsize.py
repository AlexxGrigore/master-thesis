"""Blocking-detection pilot, step 4: estimate the sun size per sample, then detect.

Step 3 showed the detection features break when the sun size is wrong by
0.25 mrad, and that a pointing error of >= 3 mrad also changes the spot shape.
This step makes the comparison realistic end to end, per "real" (synthetic GT)
sample:

  1. GT: random true sun size (nominal +- 0.5 mrad), random pointing error
     (0-3 mrad, random direction), unblocked or blocked at a ladder level.
  2. Re-aim the prediction at the MEASURED GT centroid (2x2 aim Jacobian).
  3. Estimate the sun size from the GT image with each estimator, using
     re-aimed prediction renders at 3 sun sizes as the calibration curve:
       area      existing project method: area of the ContourExtractor soft
                 mask (tau/eta threshold) -- sunshape_ideal_aim_calibration
       variance  existing cross-check: trace of the flux covariance
       rim       NEW: width of the spot's edge falloff (outermost 75 % -> 25 %
                 crossing of each ray's own maximum, 24 rays from the
                 centroid, median over rays). Blocking removes flux from the
                 inside; the rim is set by the sun blur, so this should be
                 blocking-insensitive.
  4. Render the prediction at the estimated sun size and compute the shape
     features. Two references: oracle (true sun size) and nominal (no fit).

Outputs: estimator error vs blocking level, and detection rate vs blocking
level per sun-size choice (threshold = 99th percentile over the unblocked
samples of the same choice, i.e. 1 % false alarms INCLUDING sun-size and
pointing error).

Usage
-----
    python blocking_detection_sunsize.py
"""

from __future__ import annotations

import argparse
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
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

from blocking_detection_features import DETECT_RATE, FPR, ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, HELIOSTAT_ID, LadderRenderer  # noqa: E402
from heliostat_context import default_out_dir  # noqa: E402
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402

import config as cfg  # noqa: E402  (single_heliostat/config.py, on sys.path via the ladder module)
from artist_extensions.contour_loss import ContourExtractor  # noqa: E402

log = logging.getLogger(__name__)

NOMINAL = CALIBRATED_SUNSHAPE_STD_MRAD
SUN_SPREAD = 0.5          # true sun ~ U[nominal - spread, nominal + spread]
MAX_POINTING = 3.0        # true pointing error ~ U[0, max] mrad, random direction
CURVE_SUNS = (NOMINAL - 0.5, NOMINAL, NOMINAL + 0.5)
N_PRED_SEEDS = 4
N_UNBLOCKED = 120
N_PER_LEVEL = 20
LEVELS = ("2 %", "4 %", "8 %", "10 %", "15 %", "20 %", "30 %", "40 %", "realistic poses")
ESTIMATORS = ("area", "variance", "rim")
CHOICES = ("oracle", "nominal", *ESTIMATORS)
DETECT_FEATURES = ("registered_l1", "covariance", "covariance_sun_proj")
RIM_RAYS = 24
RIM_HI, RIM_LO = 0.75, 0.25
RIM_SMOOTH_SIGMA = 2.0
SEED0 = 50_000

EST_COLORS = {"area": "#0072B2", "variance": "#E69F00", "rim": "#009E73"}
CHOICE_STYLE = {
    "oracle": dict(color="black", ls="--", label="true sun size (oracle)"),
    "nominal": dict(color="#999999", ls=":", label="no fit (nominal sun)"),
    "area": dict(color=EST_COLORS["area"], ls="-", label="fit: area (existing)"),
    "variance": dict(color=EST_COLORS["variance"], ls="-", label="fit: variance"),
    "rim": dict(color=EST_COLORS["rim"], ls="-", label="fit: rim (new)"),
}
FEATURE_LABELS = {"registered_l1": "registered L1", "covariance": "covariance change",
                  "covariance_sun_proj": "covariance, sun-size removed"}

_extractor = ContourExtractor(
    tau=cfg.CONTOUR_TAU, eta=cfg.CONTOUR_ETA, smoothing_rounds=cfg.CONTOUR_SMOOTHING_ROUNDS,
    gaussian_sigma=cfg.CONTOUR_GAUSS_SIGMA, gaussian_kernel_size=cfg.CONTOUR_GAUSS_KSIZE,
)


def stat_area(flux: np.ndarray) -> float:
    """Existing project statistic: pixel area of the contour extractor's soft mask > 0.5."""
    soft = dict(_extractor.intermediate_steps(torch.from_numpy(np.ascontiguousarray(flux)).float()))["Soft mask"]
    return float((soft > 0.5).sum())


def stat_variance(d: ShapeDescriptor) -> float:
    return float(np.trace(d.cov))


def stat_rim(d: ShapeDescriptor) -> float:
    """Median over rays of the edge-falloff width [m], each ray normalised to its own maximum."""
    img = gaussian_filter(d.img, RIM_SMOOTH_SIGMA)
    h, w = img.shape
    c0 = np.array([(d.mu[0] / (d.x.max() - d.x.min()) + 0.5) * (w - 1),
                   (d.mu[1] / (d.y.max() - d.y.min()) + 0.5) * (h - 1)])  # (col, row) of the centroid
    radii = np.arange(0.0, 0.75 * max(h, w), 0.5)
    widths = []
    for theta in np.linspace(0.0, 2 * np.pi, RIM_RAYS, endpoint=False):
        direction = np.array([np.cos(theta), np.sin(theta)])
        cols, rows = c0[0] + radii * direction[0], c0[1] + radii * direction[1]
        prof = map_coordinates(img, [rows, cols], order=1, mode="constant", cval=0.0)
        peak = prof.max()
        if peak <= 0:
            continue
        above_hi = np.nonzero(prof >= RIM_HI * peak)[0]
        above_lo = np.nonzero(prof >= RIM_LO * peak)[0]
        if len(above_hi) == 0 or len(above_lo) == 0:
            continue
        width_px = radii[above_lo[-1]] - radii[above_hi[-1]]
        widths.append(width_px * float(np.hypot(*(direction * d.px_m))))
    return float(np.median(widths))


def estimate(curve_suns: np.ndarray, curve_stats: np.ndarray, value: float) -> float:
    """Invert a (roughly linear) stat-vs-sun curve; linear extrapolation outside the grid."""
    slope, intercept = np.polyfit(curve_suns, curve_stats, 1)
    return float((value - intercept) / slope) if abs(slope) > 1e-30 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=pathlib.Path, default=default_out_dir(HELIOSTAT_ID, "blocking_detection"))
    parser.add_argument("--poses", nargs="+", default=None)
    parser.add_argument("--n-unblocked", type=int, default=N_UNBLOCKED)
    parser.add_argument("--n-per-level", type=int, default=N_PER_LEVEL)
    args = parser.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ladder = json.loads((args.dir / "flux_ladder_summary.json").read_text())
    r = LadderRenderer()
    candidates_all = sunrise_noon_sunset_candidates()
    rng = np.random.default_rng(42)
    all_records = {}

    for pose in args.poses or list(ladder):
        info = ladder[pose]
        sun_record = next(c for c in candidates_all[pose] if c["sample_id"] == info["sample_id"])
        sun = r.sun_tensor(sun_record)
        _, _, blockers = r.select_sun(pose, [sun_record])
        tilts = {c["label"]: c["tilt"] for c in info["columns"]}
        seed = SEED0

        def render(n: int, **kw) -> list[np.ndarray]:
            nonlocal seed
            out = [r.render(sun, blockers, seed=seed + i, **kw)[0] for i in range(n)]
            seed += n
            return out

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, r.width_m, r.height_m)

        # Aim Jacobian: beam offset (de, du) [mrad] -> centroid shift [m], at the nominal sun.
        r.set_sunshape(NOMINAL)
        c_nom = desc(np.mean(render(8, tilt=None, blocking=False), axis=0)).mu
        jac = np.column_stack([
            desc(np.mean(render(8, tilt=None, blocking=False, aim_point=r.offset_aim_point(1.0, 0.0)),
                         axis=0)).mu - c_nom,
            desc(np.mean(render(8, tilt=None, blocking=False, aim_point=r.offset_aim_point(0.0, 1.0)),
                         axis=0)).mu - c_nom,
        ])
        jac_inv = np.linalg.inv(jac)

        jobs = [("0 %", False, None)] * args.n_unblocked
        for label in LEVELS:
            if label == "realistic poses":
                jobs += [(label, True, None)] * args.n_per_level
            elif label in tilts:
                jobs += [(label, True, tilts[label])] * args.n_per_level

        records = []
        t0 = time.time()
        for j, (label, blocking, tilt) in enumerate(jobs):
            true_sun = float(rng.uniform(NOMINAL - SUN_SPREAD, NOMINAL + SUN_SPREAD))
            mag, ang = float(rng.uniform(0.0, MAX_POINTING)), float(rng.uniform(0.0, 2 * np.pi))
            gt_aim = r.offset_aim_point(mag * np.cos(ang), mag * np.sin(ang))
            r.set_sunshape(true_sun)
            gt_flux, bf = r.render(sun, blockers, tilt, blocking, seed=seed, aim_point=gt_aim)
            seed += 1
            gt = desc(gt_flux)

            # Re-aim the prediction at the measured centroid.
            de, du = jac_inv @ (gt.mu - c_nom)
            pred_aim = r.offset_aim_point(float(de), float(du))

            def pred_renders(s: float) -> list[np.ndarray]:
                r.set_sunshape(s)
                return render(N_PRED_SEEDS, tilt=None, blocking=False, aim_point=pred_aim)

            curve_imgs = {s: pred_renders(s) for s in CURVE_SUNS}
            curve = {
                "area": np.array([np.mean([stat_area(f) for f in curve_imgs[s]]) for s in CURVE_SUNS]),
                "variance": np.array([np.mean([stat_variance(desc(f)) for f in curve_imgs[s]]) for s in CURVE_SUNS]),
                "rim": np.array([np.mean([stat_rim(desc(f)) for f in curve_imgs[s]]) for s in CURVE_SUNS]),
            }
            gt_stats = {"area": stat_area(gt_flux), "variance": stat_variance(gt), "rim": stat_rim(gt)}
            suns = {k: estimate(np.array(CURVE_SUNS), curve[k], gt_stats[k]) for k in ESTIMATORS}
            suns["oracle"], suns["nominal"] = true_sun, NOMINAL

            lo_mean = desc(np.mean(curve_imgs[CURVE_SUNS[0]], axis=0))
            hi_mean = desc(np.mean(curve_imgs[CURVE_SUNS[-1]], axis=0))
            sun_dir = np.array([hi_mean.cov[0, 0] - lo_mean.cov[0, 0], hi_mean.cov[1, 1] - lo_mean.cov[1, 1],
                                np.sqrt(2.0) * (hi_mean.cov[0, 1] - lo_mean.cov[0, 1])])
            sun_dir /= np.linalg.norm(sun_dir)

            rec = {"label": label, "blocked_pct": bf * 100.0, "true_sun": true_sun, "pointing_mrad": mag,
                   "sun_estimate": {k: suns[k] for k in ESTIMATORS}, "features": {}}
            for choice in CHOICES:
                s = float(np.clip(suns[choice], 1.0, 8.0)) if np.isfinite(suns[choice]) else NOMINAL
                pred = desc(np.mean(pred_renders(s), axis=0))
                f = features(gt, pred, r.hel_dist_m)
                v = gt.cov - pred.cov
                v = np.array([v[0, 0], v[1, 1], np.sqrt(2.0) * v[0, 1]])
                f["covariance_sun_proj"] = float(np.linalg.norm(v - (v @ sun_dir) * sun_dir)
                                                 / np.linalg.norm(pred.cov))
                f["reaim_residual_mrad"] = f.pop("centroid_shift_mrad")
                rec["features"][choice] = {k: f[k] for k in (*DETECT_FEATURES, "reaim_residual_mrad")}
            records.append(rec)
            if j % 40 == 0:
                log.info(f"[{pose}] {j}/{len(jobs)} ({time.time() - t0:.0f}s) {label} bf={bf * 100:.1f}% "
                         f"true={true_sun:.2f} est=" + " ".join(f"{k}:{suns[k]:.2f}" for k in ESTIMATORS)
                         + f" reaim_res={rec['features']['oracle']['reaim_residual_mrad']:.3f}mrad")
        r.set_sunshape(NOMINAL)
        all_records[pose] = {"sun_azimuth_deg": info["sun_azimuth_deg"],
                             "sun_elevation_deg": info["sun_elevation_deg"], "records": records}
        (args.dir / "sunsize_records.json").write_text(json.dumps(all_records))

    summary = summarise(all_records)
    config = {"nominal_sun_mrad": NOMINAL, "sun_spread_mrad": SUN_SPREAD, "max_pointing_mrad": MAX_POINTING,
              "curve_suns": CURVE_SUNS, "n_pred_seeds": N_PRED_SEEDS, "n_unblocked": args.n_unblocked,
              "n_per_level": args.n_per_level, "rim": {"rays": RIM_RAYS, "hi": RIM_HI, "lo": RIM_LO,
                                                       "smooth_px": RIM_SMOOTH_SIGMA}, "fpr": FPR}
    (args.dir / "sunsize_summary.json").write_text(json.dumps({"config": config, "poses": summary}, indent=2))
    _plot_estimators(all_records, args.dir / f"{HELIOSTAT_ID.lower()}_sunsize_estimators_vs_blocking.png")
    _plot_detection(summary, all_records, args.dir / f"{HELIOSTAT_ID.lower()}_detection_with_fitted_sun.png")
    log.info(f"wrote {args.dir}")


def _level_order(records: list[dict]) -> list[str]:
    seen = []
    for rec in records:
        if rec["label"] not in seen:
            seen.append(rec["label"])
    return seen


def summarise(all_records: dict) -> dict:
    out = {}
    for pose, data in all_records.items():
        recs = data["records"]
        levels = _level_order(recs)
        unblocked = [x for x in recs if x["label"] == "0 %"]
        est_err = {}
        for lab in levels:
            group = [x for x in recs if x["label"] == lab]
            est_err[lab] = {
                "blocked_pct": float(np.mean([x["blocked_pct"] for x in group])),
                **{k: {"median": float(np.median([x["sun_estimate"][k] - x["true_sun"] for x in group])),
                       "abs_p90": float(np.quantile([abs(x["sun_estimate"][k] - x["true_sun"]) for x in group], 0.9))}
                   for k in ESTIMATORS},
            }
        detection = {}
        for choice in CHOICES:
            detection[choice] = {}
            for feat in DETECT_FEATURES:
                thr = float(np.quantile([x["features"][choice][feat] for x in unblocked], 1.0 - FPR))
                rates = {lab: float(np.mean([x["features"][choice][feat] > thr for x in recs if x["label"] == lab]))
                         for lab in levels if lab != "0 %"}
                ladder_labs = [lab for lab in rates if lab != "realistic poses"]
                ok = [i for i in range(len(ladder_labs))
                      if all(rates[lab] >= DETECT_RATE for lab in ladder_labs[i:])]
                detection[choice][feat] = {"threshold": thr, "rates": rates,
                                           "detectable_from": ladder_labs[ok[0]] if ok else None}
        out[pose] = {"estimator_error": est_err, "detection": detection}
        log.info(f"[{pose}] sun-size error (median, p90 |err|) per level: "
                 + "; ".join(f"{lab}: " + ", ".join(f"{k} {v[k]['median']:+.2f}/{v[k]['abs_p90']:.2f}"
                                                     for k in ESTIMATORS) for lab, v in est_err.items()))
        for choice in CHOICES:
            log.info(f"[{pose}] {choice:>8}: " + "  ".join(
                f"{feat} from {detection[choice][feat]['detectable_from']} "
                f"(realistic {detection[choice][feat]['rates'].get('realistic poses', float('nan')):.2f})"
                for feat in DETECT_FEATURES))
    return out


def _plot_estimators(all_records: dict, out: pathlib.Path) -> None:
    poses = list(all_records)
    fig, axes = plt.subplots(1, len(poses), figsize=(5.2 * len(poses), 4.4), squeeze=False, sharey=True)
    for j, pose in enumerate(poses):
        recs = all_records[pose]["records"]
        levels = [lab for lab in _level_order(recs) if lab != "realistic poses"]
        ax = axes[0, j]
        for k in ESTIMATORS:
            xs, med, lo, hi = [], [], [], []
            for lab in levels:
                g = [x for x in recs if x["label"] == lab]
                err = np.array([x["sun_estimate"][k] - x["true_sun"] for x in g])
                xs.append(np.mean([x["blocked_pct"] for x in g]))
                med.append(np.median(err))
                lo.append(np.quantile(err, 0.1))
                hi.append(np.quantile(err, 0.9))
            ax.plot(xs, med, "-o", ms=3, color=EST_COLORS[k], label=CHOICE_STYLE[k]["label"])
            ax.fill_between(xs, lo, hi, color=EST_COLORS[k], alpha=0.15)
            g = [x for x in recs if x["label"] == "realistic poses"]
            if g:
                ax.plot(np.mean([x["blocked_pct"] for x in g]),
                        np.median([x["sun_estimate"][k] - x["true_sun"] for x in g]),
                        "*", ms=12, color=EST_COLORS[k], mec="black", mew=0.5)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{pose}: az {all_records[pose]['sun_azimuth_deg']:.0f}, "
                     f"el {all_records[pose]['sun_elevation_deg']:.0f} deg")
        ax.set_xlabel("blocked rays [%]")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("fitted - true sun size [mrad]\n(median, band = 10-90 %)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{HELIOSTAT_ID}: does blocking fool the sun-size fit? (star = realistic neighbour poses; "
                 f"true sun {NOMINAL} +- {SUN_SPREAD} mrad, pointing <= {MAX_POINTING:g} mrad)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


def _plot_detection(summary: dict, all_records: dict, out: pathlib.Path) -> None:
    poses = list(summary)
    fig, axes = plt.subplots(len(DETECT_FEATURES), len(poses), figsize=(5.2 * len(poses), 3.3 * len(DETECT_FEATURES)),
                             squeeze=False, sharex=True, sharey=True)
    for j, pose in enumerate(poses):
        recs = all_records[pose]["records"]
        bp = {lab: np.mean([x["blocked_pct"] for x in recs if x["label"] == lab]) for lab in _level_order(recs)}
        for i, feat in enumerate(DETECT_FEATURES):
            ax = axes[i, j]
            for choice in CHOICES:
                rates = summary[pose]["detection"][choice][feat]["rates"]
                labs = [lab for lab in rates if lab != "realistic poses"]
                ax.plot([bp[lab] for lab in labs], [rates[lab] for lab in labs], marker="o", ms=3, **CHOICE_STYLE[choice])
                if "realistic poses" in rates:
                    ax.plot(bp["realistic poses"], rates["realistic poses"], "*", ms=11,
                            color=CHOICE_STYLE[choice]["color"], mec="black", mew=0.5)
            ax.axhline(DETECT_RATE, color="black", lw=0.6, ls=":")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(pose)
            if j == 0:
                ax.set_ylabel(f"{FEATURE_LABELS[feat]}\n\ndetection rate", fontsize=9)
            if i == len(DETECT_FEATURES) - 1:
                ax.set_xlabel("blocked rays [%]")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{HELIOSTAT_ID}: detection with the sun size fitted per sample ({FPR:.0%} false alarms, "
                 f"random sun +-{SUN_SPREAD} and pointing <= {MAX_POINTING:g} mrad; star = realistic poses)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
