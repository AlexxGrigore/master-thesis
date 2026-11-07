"""Blocking-detection pilot, step 5: matched filter for the EXPECTED blocking pattern.

The generic shape checks (step 4) ask "is the shape different in any way?" and
reach ~8-15 % blocked. Here we ask the specific question: "is flux missing in
exactly the pattern that this pose's blockers would remove?"

Per synthetic "real" sample (same protocol as ``blocking_detection_sunsize.py``:
random true sun nominal +- 0.5 mrad, random pointing <= 3 mrad):

  1. Re-aim the prediction at the measured centroid; fit the sun size with the
     variance estimator (blocking-proof, step 4).
  2. Template bank: render the prediction WITH blocking, blockers at tilts that
     lie BETWEEN the ladder levels (so no template equals a test level exactly),
     and take (blocked, centroid-registered) - (unblocked) as the pattern.
  3. Nuisance removal: make each template orthogonal (in the noise-weighted inner
     product) to what a small sun-size error or a small centroid shift would do,
     so leftovers of those cannot score.
  4. Score = noise-weighted projection of the sample's residual onto each
     template, normalised by the template norm; detection statistic = max over
     templates of the score in units of its unblocked spread. Amplitude of the
     best template x its blocked % = estimated blocked %.

Baseline on the same samples: step-4 checks with the variance-fitted sun
(covariance change OR registered L1, each at 0.5 % so the pair has ~1 %).

Usage
-----
    python blocking_detection_matched.py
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

from blocking_detection_features import DETECT_RATE, FPR, ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import HELIOSTAT_ID, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import (  # noqa: E402
    CURVE_SUNS, MAX_POINTING, NOMINAL, SUN_SPREAD, estimate, stat_variance,
)
from heliostat_context import default_out_dir  # noqa: E402
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)

N_PRED_SEEDS = 4
N_TEMPLATE_SEEDS = 4
N_UNBLOCKED = 200
N_PER_LEVEL = 20
LEVELS = ("1 %", "2 %", "4 %", "8 %", "10 %", "15 %", "20 %", "30 %", "40 %", "realistic poses")
TEMPLATE_BETWEEN = (("2 %", "4 %"), ("10 %", "15 %"), ("20 %", "30 %"))  # template tilt = midpoint of these
SMOOTH_SIGMA = 2.0
WEIGHT_FLOOR = 0.05  # noise variance ~ predicted flux, floored at this fraction of its peak
SEED0 = 80_000

COLORS = {"matched": "#D55E00", "baseline": "#0072B2", "covariance": "#E69F00", "registered_l1": "#56B4E9"}


def _register(img: np.ndarray, target_mu: np.ndarray, d: ShapeDescriptor) -> np.ndarray:
    """Translate a unit-sum image so its centroid sits on target_mu (metres); rows grow upward."""
    shift_px = (target_mu - d.mu) / d.px_m
    out = nd_shift(img, (shift_px[1], shift_px[0]), order=1, mode="constant")
    return out / out.sum()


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
    rng = np.random.default_rng(7)
    all_records = {}

    for pose in args.poses or list(ladder):
        info = ladder[pose]
        sun_record = next(c for c in candidates_all[pose] if c["sample_id"] == info["sample_id"])
        sun = r.sun_tensor(sun_record)
        _, _, blockers = r.select_sun(pose, [sun_record])
        tilts = {c["label"]: c["tilt"] for c in info["columns"]}
        bps = {c["label"]: c["bf"] for c in info["columns"]}
        templates_spec = [(0.5 * (tilts[a] + tilts[b]), 0.5 * (bps[a] + bps[b])) for a, b in TEMPLATE_BETWEEN]
        seed = SEED0

        def render(n: int, **kw) -> list[np.ndarray]:
            nonlocal seed
            out = [r.render(sun, blockers, seed=seed + i, **kw)[0] for i in range(n)]
            seed += n
            return out

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, r.width_m, r.height_m)

        r.set_sunshape(NOMINAL)
        c_nom = desc(np.mean(render(8, tilt=None, blocking=False), axis=0)).mu
        jac_inv = np.linalg.inv(np.column_stack([
            desc(np.mean(render(8, tilt=None, blocking=False, aim_point=r.offset_aim_point(1.0, 0.0)), axis=0)).mu
            - c_nom,
            desc(np.mean(render(8, tilt=None, blocking=False, aim_point=r.offset_aim_point(0.0, 1.0)), axis=0)).mu
            - c_nom,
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

            def pred_mean(s: float, **kw) -> np.ndarray:
                r.set_sunshape(s)
                return np.mean(render(N_PRED_SEEDS if not kw else N_TEMPLATE_SEEDS, aim_point=pred_aim,
                                      **({"tilt": None, "blocking": False} | kw)), axis=0)

            curve_imgs = {s: [pred_mean(s)] for s in CURVE_SUNS}  # mean image per sun size
            curve = np.array([stat_variance(desc(curve_imgs[s][0])) for s in CURVE_SUNS])
            s_hat = float(np.clip(estimate(np.array(CURVE_SUNS), curve, stat_variance(gt)), 1.0, 8.0))

            pred_img = pred_mean(s_hat)
            pred = desc(pred_img)
            p = gaussian_filter(pred.img, SMOOTH_SIGMA)
            p /= p.sum()
            weight = 1.0 / np.maximum(p, WEIGHT_FLOOR * p.max())

            def smoothed_registered(img: np.ndarray) -> np.ndarray:
                d = desc(img)
                out = gaussian_filter(_register(d.img, pred.mu, d), SMOOTH_SIGMA)
                return out / out.sum()

            residual = smoothed_registered(gt_flux) - p

            # Nuisance directions: sun-size change and sub-pixel centroid shifts.
            sun_dir = smoothed_registered(curve_imgs[CURVE_SUNS[-1]][0]) - smoothed_registered(curve_imgs[CURVE_SUNS[0]][0])
            grad_row, grad_col = np.gradient(p)
            nuisance = [sun_dir, grad_col, grad_row]
            basis = []
            for n in nuisance:  # weighted Gram-Schmidt
                v = n.copy()
                for b in basis:
                    v -= (v * b * weight).sum() * b
                norm = np.sqrt((v * v * weight).sum())
                if norm > 0:
                    basis.append(v / norm)

            scores, amplitudes = [], []
            for t_tilt, t_bp in templates_spec:
                t = smoothed_registered(pred_mean(s_hat, tilt=t_tilt, blocking=True)) - p
                for b in basis:
                    t -= (t * b * weight).sum() * b
                tnorm2 = (t * t * weight).sum()
                proj = (residual * t * weight).sum()
                scores.append(float(proj / np.sqrt(tnorm2)))
                amplitudes.append(float(proj / tnorm2 * t_bp))

            f = features(gt, pred, r.hel_dist_m)
            records.append({"label": label, "blocked_pct": bf * 100.0, "true_sun": true_sun, "sun_fit": s_hat,
                            "pointing_mrad": mag, "scores": scores, "amplitude_pct": amplitudes,
                            "covariance": f["covariance"], "registered_l1": f["registered_l1"]})
            if j % 50 == 0:
                log.info(f"[{pose}] {j}/{len(jobs)} ({time.time() - t0:.0f}s) {label} bf={bf * 100:.1f}% "
                         f"sun {true_sun:.2f}->{s_hat:.2f} scores={np.round(scores, 2).tolist()} "
                         f"amp%={np.round(amplitudes, 1).tolist()}")
        r.set_sunshape(NOMINAL)
        all_records[pose] = {"sun_azimuth_deg": info["sun_azimuth_deg"], "sun_elevation_deg": info["sun_elevation_deg"],
                             "template_blocked_pct": [bp for _, bp in templates_spec], "records": records}
        (args.dir / "matched_records.json").write_text(json.dumps(all_records))

    summary = summarise(all_records)
    (args.dir / "matched_summary.json").write_text(json.dumps(summary, indent=2))
    _plot(summary, all_records, args.dir / f"{HELIOSTAT_ID.lower()}_matched_filter_detection.png")
    log.info(f"wrote {args.dir}")


def _stats(records: list[dict]) -> dict[str, np.ndarray]:
    """Per-sample detection statistics; matched = max over templates of score / unblocked std."""
    unb = [x for x in records if x["label"] == "0 %"]
    sd = np.std([x["scores"] for x in unb], axis=0)
    mu = np.mean([x["scores"] for x in unb], axis=0)
    matched = np.array([np.max((np.array(x["scores"]) - mu) / sd) for x in records])
    best = np.array([int(np.argmax((np.array(x["scores"]) - mu) / sd)) for x in records])
    amp = np.array([x["amplitude_pct"][b] for x, b in zip(records, best)])
    return {"matched": matched, "amplitude": amp,
            "covariance": np.array([x["covariance"] for x in records]),
            "registered_l1": np.array([x["registered_l1"] for x in records])}


def summarise(all_records: dict) -> dict:
    out = {}
    for pose, data in all_records.items():
        recs = data["records"]
        st = _stats(recs)
        labels = np.array([x["label"] for x in recs])
        unb = labels == "0 %"
        thr = {"matched": np.quantile(st["matched"][unb], 1 - FPR)}
        for k in ("covariance", "registered_l1"):
            thr[k] = np.quantile(st[k][unb], 1 - FPR)
            thr[k + "_half"] = np.quantile(st[k][unb], 1 - FPR / 2)
        flags = {
            "matched": st["matched"] > thr["matched"],
            "covariance": st["covariance"] > thr["covariance"],
            "registered_l1": st["registered_l1"] > thr["registered_l1"],
            "baseline": (st["covariance"] > thr["covariance_half"]) | (st["registered_l1"] > thr["registered_l1_half"]),
        }
        levels = [lab for lab in dict.fromkeys(labels.tolist())]
        per_level = {}
        for lab in levels:
            m = labels == lab
            bp = np.array([x["blocked_pct"] for x in recs])[m]
            per_level[lab] = {
                "blocked_pct": float(bp.mean()),
                **{k: float(v[m].mean()) for k, v in flags.items()},
                "amplitude_median": float(np.median(st["amplitude"][m])),
                "amplitude_p10": float(np.quantile(st["amplitude"][m], 0.1)),
                "amplitude_p90": float(np.quantile(st["amplitude"][m], 0.9)),
            }
        ladder_labs = [lab for lab in levels if lab not in ("0 %", "realistic poses")]
        detectable = {}
        for k in flags:
            ok = [i for i in range(len(ladder_labs)) if all(per_level[lab][k] >= DETECT_RATE for lab in ladder_labs[i:])]
            detectable[k] = ladder_labs[ok[0]] if ok else None
        out[pose] = {"per_level": per_level, "detectable_from": detectable,
                     "template_blocked_pct": data["template_blocked_pct"]}
        log.info(f"[{pose}] detectable from: {detectable}")
        for lab, v in per_level.items():
            log.info(f"[{pose}] {lab:>16} bf={v['blocked_pct']:5.1f}  matched={v['matched']:.2f}  "
                     f"baseline={v['baseline']:.2f}  est%={v['amplitude_median']:.1f} "
                     f"[{v['amplitude_p10']:.1f},{v['amplitude_p90']:.1f}]")
    return out


def _plot(summary: dict, all_records: dict, out: pathlib.Path) -> None:
    poses = list(summary)
    fig, axes = plt.subplots(2, len(poses), figsize=(5.2 * len(poses), 8.2), squeeze=False)
    for j, pose in enumerate(poses):
        pl = summary[pose]["per_level"]
        labs = [lab for lab in pl if lab != "realistic poses"]
        xs = [pl[lab]["blocked_pct"] for lab in labs]
        ax = axes[0, j]
        styles = {"matched": dict(lw=2.2, label="pattern matching (new)"),
                  "baseline": dict(lw=1.6, label="best previous: width/tilt OR aligned difference"),
                  "covariance": dict(lw=1.0, ls="--", label="width/tilt alone"),
                  "registered_l1": dict(lw=1.0, ls="--", label="aligned difference alone")}
        for k, style in styles.items():
            ax.plot(xs, [pl[lab][k] for lab in labs], marker="o", ms=3, color=COLORS[k], **style)
            if "realistic poses" in pl:
                ax.plot(pl["realistic poses"]["blocked_pct"], pl["realistic poses"][k], "*", ms=12,
                        color=COLORS[k], mec="black", mew=0.5)
        ax.axhline(DETECT_RATE, color="black", lw=0.6, ls=":")
        ax.axhline(FPR, color="black", lw=0.6, ls=":")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xscale("symlog", linthresh=2)
        ax.set_xticks([1, 2, 4, 8, 15, 30, 40])
        ax.set_xticklabels(["1", "2", "4", "8", "15", "30", "40"])
        ax.set_title(f"{pose}: az {all_records[pose]['sun_azimuth_deg']:.0f}, "
                     f"el {all_records[pose]['sun_elevation_deg']:.0f} deg")
        ax.set_xlabel("blocked rays [%]")
        ax.grid(alpha=0.3)

        ax = axes[1, j]
        recs = all_records[pose]["records"]
        st = _stats(recs)
        bp = np.array([x["blocked_pct"] for x in recs])
        real = np.array([x["label"] == "realistic poses" for x in recs])
        ax.scatter(bp[~real], st["amplitude"][~real], s=8, alpha=0.5, color=COLORS["matched"], label="ladder")
        ax.scatter(bp[real], st["amplitude"][real], s=40, marker="*", color=COLORS["matched"], edgecolor="black",
                   lw=0.4, label="realistic poses")
        lim = max(45, bp.max() + 3)
        ax.plot([0, lim], [0, lim], color="black", lw=0.8)
        ax.set_xlim(-1, lim)
        ax.set_xlabel("true blocked rays [%]")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(f"detection rate ({FPR:.0%} false alarms)")
    axes[1, 0].set_ylabel("estimated blocked rays [%]\n(best template amplitude)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[1, 0].legend(fontsize=8)
    fig.suptitle(f"{HELIOSTAT_ID}: matching the expected blocking pattern vs generic shape checks "
                 f"(random sun +-{SUN_SPREAD}, pointing <= {MAX_POINTING:g} mrad, sun fitted by variance; "
                 "star = realistic poses)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
