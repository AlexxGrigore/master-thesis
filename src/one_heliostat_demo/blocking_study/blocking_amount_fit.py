"""Blocking-detection pilot, step 5: ESTIMATE the blocked fraction of each sample.

Instead of a yes/no flag, fit how much blocking a flux image carries. Per
synthetic "real" sample (same protocol as ``blocking_detection_sunsize.py``:
random true sun nominal +- 0.5 mrad, random pointing <= 3 mrad):

  1. Re-aim the prediction at the measured centroid; fit the sun size with the
     variance estimator (blocking-proof, step 4).
  2. Render candidate predictions at a grid of blocking levels (0 % up to the
     pose's maximum), the pose's blockers tilted together. The realistic
     neighbour poses are NEVER in the candidate set, so they test whether the
     simple tilt family generalises.
  3. Compare the sample to every candidate (both unit-sum, centroid-registered,
     smoothed; noise-weighted chi-square with variance ~ predicted flux, minus
     each candidate's own Monte Carlo noise -- without that correction heavily
     blocked candidates, which have fewer rays and so noisier renders, lost
     to "no blocking" even when they were the truth).
  4. Estimated blocked % = minimum of the chi-square curve (parabolic refinement
     over its three lowest-neighbour points). Detection statistic =
     chi2(unblocked) - chi2(best), thresholded at the 99th percentile over the
     unblocked samples (1 % false alarms).

Usage
-----
    python blocking_amount_fit.py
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
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.ndimage import shift as nd_shift  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

from blocking_detection_features import DETECT_RATE, FPR, ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import HELIOSTAT_ID, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import (  # noqa: E402
    CURVE_SUNS, MAX_POINTING, NOMINAL, SUN_SPREAD, estimate, stat_variance,
)
from heliostat_context import default_out_dir  # noqa: E402
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)

N_PRED_SEEDS = 4
N_CANDIDATE_SEEDS = 3
N_UNBLOCKED = 100
N_PER_LEVEL = 15
LEVELS = ("1 %", "2 %", "4 %", "8 %", "10 %", "15 %", "20 %", "30 %", "40 %", "realistic poses")
CANDIDATE_PCT = (1, 2, 3, 5, 7, 10, 13, 17, 21, 26, 32, 38)  # plus 0 % and the pose's maximum
SMOOTH_SIGMA = 2.0
WEIGHT_FLOOR = 0.05
SEED0 = 90_000
COLOR = "#D55E00"


def _register(d: ShapeDescriptor, target_mu: np.ndarray) -> np.ndarray:
    """Unit-sum image translated so its centroid sits on target_mu (metres), then smoothed."""
    shift_px = (target_mu - d.mu) / d.px_m
    out = gaussian_filter(nd_shift(d.img, (shift_px[1], shift_px[0]), order=1, mode="constant"), SMOOTH_SIGMA)
    return out / out.sum()


def model_image(renders: list[tuple[np.ndarray, float]], target_mu: np.ndarray, desc) -> tuple[np.ndarray, np.ndarray]:
    """Registered, smoothed mean of a model's Monte Carlo renders plus the per-pixel variance of that mean.

    The variance is what makes candidates comparable: a heavily blocked
    candidate has fewer rays per render, so its mean image is noisier, and a
    plain chi-square counts that noise as misfit (it biased every fit towards
    "no blocking" at high blocking levels). ``chi2`` subtracts it.
    """
    stack = np.stack([_register(desc(f), target_mu) for f, _ in renders])
    return stack.mean(axis=0), stack.var(axis=0, ddof=1) / len(stack)


def chi2(sample: np.ndarray, model: tuple[np.ndarray, np.ndarray], weight: np.ndarray) -> float:
    """Noise-weighted chi-square, debiased for the model's own Monte Carlo noise."""
    mean, var = model
    return float((((sample - mean) ** 2 - var) * weight).sum())


def candidate_tilts(coarse_tilts: list[float], coarse_pct: list[float]) -> list[float]:
    """Tilts hitting CANDIDATE_PCT on the monotone part of the pose's tilt->blocked curve, plus its maximum."""
    t, b = np.array(coarse_tilts), np.array(coarse_pct)
    i_max = int(np.argmax(b))
    t, b = t[: i_max + 1], b[: i_max + 1]
    targets = [p for p in CANDIDATE_PCT if b[0] < p < b[-1]]
    return [float(np.interp(p, b, t)) for p in targets] + [float(t[-1])]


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
    rng = np.random.default_rng(11)
    all_records = {}

    for pose in args.poses or list(ladder):
        info = ladder[pose]
        sun_record = next(c for c in candidates_all[pose] if c["sample_id"] == info["sample_id"])
        sun = r.sun_tensor(sun_record)
        _, _, blockers = r.select_sun(pose, [sun_record])
        tilts = {c["label"]: c["tilt"] for c in info["columns"]}
        cand_tilts = candidate_tilts(info["coarse_tilts"], info["coarse_blocked_pct"])
        seed = SEED0

        def render(n: int, **kw) -> list[tuple[np.ndarray, float]]:
            nonlocal seed
            out = [r.render(sun, blockers, seed=seed + i, **kw) for i in range(n)]
            seed += n
            return out

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, r.width_m, r.height_m)

        def mean_img(renders: list[tuple[np.ndarray, float]]) -> np.ndarray:
            return np.mean([f for f, _ in renders], axis=0)

        r.set_sunshape(NOMINAL)
        c_nom = desc(mean_img(render(8, tilt=None, blocking=False))).mu
        jac_inv = np.linalg.inv(np.column_stack([
            desc(mean_img(render(8, tilt=None, blocking=False, aim_point=r.offset_aim_point(1.0, 0.0)))).mu - c_nom,
            desc(mean_img(render(8, tilt=None, blocking=False, aim_point=r.offset_aim_point(0.0, 1.0)))).mu - c_nom,
        ]))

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
            r.set_sunshape(true_sun)
            gt_flux, bf = r.render(sun, blockers, tilt, blocking, seed=seed,
                                   aim_point=r.offset_aim_point(mag * np.cos(ang), mag * np.sin(ang)))
            seed += 1
            gt = desc(gt_flux)

            de, du = jac_inv @ (gt.mu - c_nom)
            pred_aim = r.offset_aim_point(float(de), float(du))

            curve = []
            for s in CURVE_SUNS:
                r.set_sunshape(s)
                curve.append(stat_variance(desc(mean_img(render(N_PRED_SEEDS, tilt=None, blocking=False,
                                                                  aim_point=pred_aim)))))
            s_hat = float(np.clip(estimate(np.array(CURVE_SUNS), np.array(curve), stat_variance(gt)), 1.0, 8.0))
            r.set_sunshape(s_hat)

            unb_renders = render(N_PRED_SEEDS, tilt=None, blocking=False, aim_point=pred_aim)
            unblocked = desc(mean_img(unb_renders))
            g = _register(gt, unblocked.mu)
            p0 = model_image(unb_renders, unblocked.mu, desc)
            weight = 1.0 / np.maximum(p0[0], WEIGHT_FLOOR * p0[0].max())

            cand_pct, chis = [0.0], [chi2(g, p0, weight)]
            for ct in cand_tilts:
                renders = render(N_CANDIDATE_SEEDS, tilt=ct, blocking=True, aim_point=pred_aim)
                cand_pct.append(float(np.mean([b for _, b in renders]) * 100.0))
                chis.append(chi2(g, model_image(renders, unblocked.mu, desc), weight))
            cand_pct, chis = np.array(cand_pct), np.array(chis)
            order = np.argsort(cand_pct)
            cand_pct, chis = cand_pct[order], chis[order]

            k = int(np.argmin(chis))
            est = float(cand_pct[k])
            if 0 < k < len(chis) - 1:  # parabola through the minimum and its neighbours
                x, y = cand_pct[k - 1: k + 2], chis[k - 1: k + 2]
                a, b, _ = np.polyfit(x, y, 2)
                if a > 0:
                    est = float(np.clip(-b / (2 * a), x[0], x[-1]))

            records.append({"label": label, "blocked_pct": bf * 100.0, "estimated_pct": est,
                            "delta_chi2": float(chis[0] - chis.min()), "true_sun": true_sun, "sun_fit": s_hat,
                            "pointing_mrad": mag, "candidate_pct": cand_pct.tolist(), "chi2": chis.tolist()})
            if j % 25 == 0:
                log.info(f"[{pose}] {j}/{len(jobs)} ({time.time() - t0:.0f}s) {label} true={bf * 100:.1f}% "
                         f"est={est:.1f}% sun {true_sun:.2f}->{s_hat:.2f}")
        r.set_sunshape(NOMINAL)
        all_records[pose] = {"sun_azimuth_deg": info["sun_azimuth_deg"], "sun_elevation_deg": info["sun_elevation_deg"],
                             "records": records}
        (args.dir / "amount_fit_records.json").write_text(json.dumps(all_records))

    summary = summarise(all_records)
    (args.dir / "amount_fit_summary.json").write_text(json.dumps(summary, indent=2))
    _plot(summary, all_records, args.dir / f"{HELIOSTAT_ID.lower()}_blocking_amount_fit.png")
    log.info(f"wrote {args.dir}")


def summarise(all_records: dict) -> dict:
    out = {}
    for pose, data in all_records.items():
        recs = data["records"]
        labels = [x["label"] for x in recs]
        unb = [x for x in recs if x["label"] == "0 %"]
        thr_dchi2 = float(np.quantile([x["delta_chi2"] for x in unb], 1 - FPR))
        thr_est = float(np.quantile([x["estimated_pct"] for x in unb], 1 - FPR))
        per_level = {}
        for lab in dict.fromkeys(labels):
            g = [x for x in recs if x["label"] == lab]
            err = np.array([x["estimated_pct"] - x["blocked_pct"] for x in g])
            per_level[lab] = {
                "blocked_pct": float(np.mean([x["blocked_pct"] for x in g])),
                "estimated_median": float(np.median([x["estimated_pct"] for x in g])),
                "error_median": float(np.median(err)), "abs_error_p90": float(np.quantile(np.abs(err), 0.9)),
                "detection_rate": float(np.mean([x["delta_chi2"] > thr_dchi2 for x in g])),
            }
        ladder_labs = [lab for lab in per_level if lab not in ("0 %", "realistic poses")]
        ok = [i for i in range(len(ladder_labs))
              if all(per_level[lab]["detection_rate"] >= DETECT_RATE for lab in ladder_labs[i:])]
        out[pose] = {"threshold_delta_chi2": thr_dchi2, "unblocked_estimate_p99": thr_est,
                     "detectable_from": ladder_labs[ok[0]] if ok else None, "per_level": per_level}
        log.info(f"[{pose}] detectable from {out[pose]['detectable_from']}; unblocked samples are estimated "
                 f"below {thr_est:.1f} % in 99 % of cases")
        for lab, v in per_level.items():
            log.info(f"[{pose}] {lab:>16} true={v['blocked_pct']:5.1f}%  est median={v['estimated_median']:5.1f}%  "
                     f"err median={v['error_median']:+5.1f}  |err| p90={v['abs_error_p90']:4.1f}  "
                     f"detected={v['detection_rate']:.2f}")
    return out


def _plot(summary: dict, all_records: dict, out: pathlib.Path) -> None:
    poses = list(summary)
    fig, axes = plt.subplots(2, len(poses), figsize=(5.0 * len(poses), 9.0), squeeze=False,
                             gridspec_kw={"height_ratios": [3, 2]})
    for j, pose in enumerate(poses):
        recs = all_records[pose]["records"]
        true = np.array([x["blocked_pct"] for x in recs])
        est = np.array([x["estimated_pct"] for x in recs])
        real = np.array([x["label"] == "realistic poses" for x in recs])
        rng = np.random.default_rng(0)
        jitter = rng.uniform(-0.4, 0.4, size=len(true))

        ax = axes[0, j]
        lim = max(46.0, float(true.max()) + 3)
        ax.plot([0, lim], [0, lim], color="black", lw=0.8)
        ax.fill_between([0, lim], [-5, lim - 5], [5, lim + 5], color="0.85", zorder=0, label="+-5 % band")
        ax.scatter(true[~real] + jitter[~real], est[~real], s=10, alpha=0.55, color=COLOR, label="tilted blockers")
        ax.scatter(true[real], est[real], s=60, marker="*", color="#0072B2", edgecolor="black", lw=0.4,
                   label="realistic poses (never in the fit)")
        ax.set_xlim(-1.5, lim)
        ax.set_ylim(-1.5, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("true blocked rays [%]")
        ax.set_title(f"{pose}: az {all_records[pose]['sun_azimuth_deg']:.0f}, "
                     f"el {all_records[pose]['sun_elevation_deg']:.0f} deg")
        ax.grid(alpha=0.3)

        ax = axes[1, j]
        pl = summary[pose]["per_level"]
        labs = [lab for lab in pl if lab != "realistic poses"]
        xs = [pl[lab]["blocked_pct"] for lab in labs]
        ax.plot(xs, [pl[lab]["detection_rate"] for lab in labs], "-o", ms=3, color=COLOR)
        if "realistic poses" in pl:
            ax.plot(pl["realistic poses"]["blocked_pct"], pl["realistic poses"]["detection_rate"], "*", ms=12,
                    color="#0072B2", mec="black", mew=0.5)
        ax.axhline(DETECT_RATE, color="black", lw=0.6, ls=":")
        ax.axhline(FPR, color="black", lw=0.6, ls=":")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xscale("symlog", linthresh=2)
        ax.set_xticks([0, 1, 2, 4, 8, 15, 30, 40])
        ax.set_xticklabels(["0", "1", "2", "4", "8", "15", "30", "40"])
        ax.set_xlabel("true blocked rays [%]")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("estimated blocked rays [%]")
    axes[1, 0].set_ylabel(f"flagged as blocked\n({FPR:.0%} false alarms)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{HELIOSTAT_ID}: estimating the blocked fraction from the flux image "
                 f"(random sun +-{SUN_SPREAD}, pointing <= {MAX_POINTING:g} mrad)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
