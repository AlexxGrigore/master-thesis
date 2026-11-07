"""Blocking-detection pilot, step 3: false alarms under model mismatch (no blocking).

Step 2 showed that shape features flag blocked samples from ~8 % blocked, but
only against pure Monte Carlo noise, with the model exactly right. On real
data the model is never exactly right. This script renders UNBLOCKED "GT"
images under a deliberately wrong condition, compares them against the
nominal prediction, and counts false alarms:

  sunshape mismatch   GT sun std = nominal +- 0.25 / 0.5 mrad
  pointing mismatch   GT aimed 1 / 2 / 3 / 5 mrad off (up, down, left, right)
                      -- the beam error a kinematic error produces

Features are those of ``blocking_detection_features.py`` plus one new one:

  covariance_sun_proj  covariance change with the direction a sunshape error
                       moves the covariance projected out (that direction is
                       measured by rendering the prediction at nominal +
                       0.25 mrad), so a pure sun-size error scores ~0

Then thresholds are re-set to tolerate a realistic mismatch budget (99th
percentile over noise + sunshape +-X + pointing <= 3 mrad) and the blocked
ladder is re-scored: "at what blocking level can we still detect, if the
model is allowed to be this wrong?"

Usage
-----
    python blocking_detection_robustness.py
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

from blocking_detection_features import (  # noqa: E402
    COLORS, DETECT_RATE, FEATURES, FPR, LABELS, N_PRED, ShapeDescriptor, features,
)
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, HELIOSTAT_ID, LadderRenderer  # noqa: E402
from heliostat_context import default_out_dir  # noqa: E402
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)

SUN_DELTAS = (-0.5, -0.25, 0.25, 0.5)
POINTING_MRAD = (1.0, 2.0, 3.0, 5.0)
DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))  # up, down, right, left
N_NOISE = 200
N_PER_CONDITION = 40  # per sunshape delta; per pointing magnitude (split over the 4 directions)
N_BLOCKED = 40
BUDGET_POINTING_MRAD = 3.0
BUDGETS_SUN = (0.25, 0.5)
ALL = (*FEATURES, "covariance_sun_proj")
LABELS = {**LABELS, "covariance_sun_proj": "covariance, sun-size removed"}
COLORS = {**COLORS, "covariance_sun_proj": "#D55E00"}


def _vec(cov: np.ndarray) -> np.ndarray:
    return np.array([cov[0, 0], cov[1, 1], np.sqrt(2.0) * cov[0, 1]])  # Frobenius-preserving


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=pathlib.Path, default=default_out_dir(HELIOSTAT_ID, "blocking_detection"))
    args = parser.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ladder = json.loads((args.dir / "flux_ladder_summary.json").read_text())
    r = LadderRenderer()
    candidates_all = sunrise_noon_sunset_candidates()
    results = {}

    for pose, info in ladder.items():
        sun_record = next(c for c in candidates_all[pose] if c["sample_id"] == info["sample_id"])
        sun = r.sun_tensor(sun_record)
        _, _, blockers = r.select_sun(pose, [sun_record])
        assert [r.hg.names[b] for b in blockers] == info["blockers"], "blockers differ from the ladder run"

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, r.width_m, r.height_m)

        def mean_render(n: int, seed0: int) -> np.ndarray:
            return np.mean([r.render(sun, blockers, None, False, seed=seed0 + i)[0] for i in range(n)], axis=0)

        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
        pred = desc(mean_render(N_PRED, 1000))
        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD + 0.25)
        pred_wide = desc(mean_render(N_PRED, 2000))
        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
        sun_dir = _vec(pred_wide.cov - pred.cov)
        sun_dir /= np.linalg.norm(sun_dir)
        pred_cov_norm = np.linalg.norm(pred.cov)

        seed = 20_000

        def score(**render_kw) -> dict[str, float]:
            nonlocal seed
            flux, bf = r.render(sun, blockers, seed=seed, **render_kw)
            seed += 1
            gt = desc(flux)
            f = features(gt, pred, r.hel_dist_m)
            v = _vec(gt.cov - pred.cov)
            f["covariance_sun_proj"] = float(np.linalg.norm(v - (v @ sun_dir) * sun_dir) / pred_cov_norm)
            f["blocked_pct"] = bf * 100.0
            return f

        noise = [score(tilt=None, blocking=False) for _ in range(N_NOISE)]

        sunshape = {}
        for d in SUN_DELTAS:
            r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD + d)
            sunshape[d] = [score(tilt=None, blocking=False) for _ in range(N_PER_CONDITION)]
        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)

        pointing = {}
        for m in POINTING_MRAD:
            pointing[m] = [score(tilt=None, blocking=False, aim_point=r.offset_aim_point(m * de, m * du))
                           for de, du in DIRECTIONS for _ in range(N_PER_CONDITION // len(DIRECTIONS))]

        blocked = []
        for col in info["columns"]:
            if col["label"].startswith("0 %"):
                continue
            realistic = col["label"] == "realistic poses"
            samples = [score(tilt=None if realistic else col["tilt"], blocking=True) for _ in range(N_BLOCKED)]
            blocked.append({"label": col["label"], "realistic": realistic,
                            "blocked_pct": float(np.mean([s["blocked_pct"] for s in samples])), "samples": samples})

        def q(samples: list[dict], k: str) -> float:
            return float(np.quantile([s[k] for s in samples], 1.0 - FPR))

        def rate(samples: list[dict], k: str, thr: float) -> float:
            return float(np.mean([s[k] > thr for s in samples]))

        thr_noise = {k: q(noise, k) for k in ALL}
        false_alarms = {
            "sunshape": {str(d): {k: rate(sunshape[d], k, thr_noise[k]) for k in ALL} for d in SUN_DELTAS},
            "pointing": {str(m): {k: rate(pointing[m], k, thr_noise[k]) for k in ALL} for m in POINTING_MRAD},
        }

        budgets = {}
        for b_sun in (0.0, *BUDGETS_SUN):
            pool = noise + [s for d in SUN_DELTAS if abs(d) <= b_sun for s in sunshape[d]] \
                + [s for m in POINTING_MRAD if m <= BUDGET_POINTING_MRAD for s in pointing[m]]
            thr = {k: q(pool, k) for k in ALL}
            ladder_rates = {k: [rate(lv["samples"], k, thr[k]) for lv in blocked if not lv["realistic"]] for k in ALL}
            xs = [lv["blocked_pct"] for lv in blocked if not lv["realistic"]]
            detectable = {}
            for k in ALL:
                ok = [i for i, _ in enumerate(xs) if all(rt >= DETECT_RATE for rt in ladder_rates[k][i:])]
                detectable[k] = xs[ok[0]] if ok else None
            realistic_rate = {k: rate(lv["samples"], k, thr[k]) for lv in blocked if lv["realistic"] for k in ALL}
            per_condition = {
                **{f"sunshape {d:+g}": {k: rate(sunshape[d], k, thr[k]) for k in ALL} for d in SUN_DELTAS},
                **{f"pointing {m:g}": {k: rate(pointing[m], k, thr[k]) for k in ALL} for m in POINTING_MRAD},
            }
            budgets[str(b_sun)] = {"thresholds": thr, "false_alarms_per_condition": per_condition,
                                   "blocked_pct": xs, "detection_rate": ladder_rates,
                                   "detectable_from_pct": detectable, "realistic_detection_rate": realistic_rate}
            log.info(f"[{pose}] budget sun +-{b_sun} mrad, pointing <= {BUDGET_POINTING_MRAD} mrad -> "
                     f"detectable from: { {k: (round(v, 1) if v else None) for k, v in detectable.items()} }  "
                     f"realistic: { {k: round(v, 2) for k, v in realistic_rate.items()} }")

        for kind, table in false_alarms.items():
            for cond, fa in table.items():
                log.info(f"[{pose}] false alarms {kind}={cond}: " + ", ".join(f"{k}={v:.2f}" for k, v in fa.items()))

        results[pose] = {"sun_azimuth_deg": info["sun_azimuth_deg"], "sun_elevation_deg": info["sun_elevation_deg"],
                         "noise_thresholds": thr_noise, "false_alarms": false_alarms, "budgets": budgets}

    config = {"sun_deltas_mrad": SUN_DELTAS, "pointing_mrad": POINTING_MRAD, "n_noise": N_NOISE,
              "n_per_condition": N_PER_CONDITION, "n_blocked": N_BLOCKED, "fpr": FPR, "detect_rate": DETECT_RATE,
              "budget_pointing_mrad": BUDGET_POINTING_MRAD, "nominal_sunshape_mrad": CALIBRATED_SUNSHAPE_STD_MRAD}
    (args.dir / "robustness_summary.json").write_text(json.dumps({"config": config, "poses": results}, indent=2))
    _plot_false_alarms(results, args.dir / f"{HELIOSTAT_ID.lower()}_false_alarms_model_mismatch.png")
    _plot_budget_detection(results, args.dir / f"{HELIOSTAT_ID.lower()}_detection_with_mismatch_budget.png")
    log.info(f"wrote {args.dir}")


def _plot_false_alarms(results: dict, out: pathlib.Path) -> None:
    poses = list(results)
    fig, axes = plt.subplots(2, len(poses), figsize=(5.2 * len(poses), 8.0), squeeze=False, sharey=True)
    for j, pose in enumerate(poses):
        fa = results[pose]["false_alarms"]
        xs_sun = [0.0, *SUN_DELTAS]
        xs_pt = [0.0, *POINTING_MRAD]
        for k in ALL:
            ys_sun = [FPR] + [fa["sunshape"][str(d)][k] for d in SUN_DELTAS]
            order = np.argsort(xs_sun)
            axes[0, j].plot(np.array(xs_sun)[order], np.array(ys_sun)[order], "-o", ms=3, color=COLORS[k],
                            label=LABELS[k])
            axes[1, j].plot(xs_pt, [FPR] + [fa["pointing"][str(m)][k] for m in POINTING_MRAD], "-o", ms=3,
                            color=COLORS[k], label=LABELS[k])
        axes[0, j].set_title(f"{pose}: az {results[pose]['sun_azimuth_deg']:.0f}, "
                             f"el {results[pose]['sun_elevation_deg']:.0f} deg")
        axes[0, j].set_xlabel("sun size error [mrad]")
        axes[1, j].set_xlabel("pointing error [mrad]")
        for ax in axes[:, j]:
            ax.axhline(FPR, color="black", lw=0.8, ls=":")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("false alarms (no blocking)")
    axes[1, 0].set_ylabel("false alarms (no blocking)")
    axes[1, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{HELIOSTAT_ID}: how often an UNBLOCKED sample is wrongly flagged when the model is off "
                 f"(dotted = {FPR:.0%} target)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


def _plot_budget_detection(results: dict, out: pathlib.Path) -> None:
    poses = list(results)
    budget_keys = ["0.0", *[str(b) for b in BUDGETS_SUN]]
    fig, axes = plt.subplots(len(budget_keys), len(poses), figsize=(5.2 * len(poses), 3.4 * len(budget_keys)),
                             squeeze=False, sharex=True, sharey=True)
    for i, bk in enumerate(budget_keys):
        for j, pose in enumerate(poses):
            b = results[pose]["budgets"][bk]
            ax = axes[i, j]
            for k in ALL:
                ax.plot(b["blocked_pct"], b["detection_rate"][k], "-o", ms=3, color=COLORS[k], label=LABELS[k])
            ax.axhline(DETECT_RATE, color="black", lw=0.8, ls=":")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"{pose}")
            if j == 0:
                ax.set_ylabel(f"sun +-{float(bk):g} mrad,\npointing <= {BUDGET_POINTING_MRAD:g} mrad\n\ndetection rate",
                              fontsize=9)
            if i == len(budget_keys) - 1:
                ax.set_xlabel("blocked rays [%]")
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"{HELIOSTAT_ID}: detection when the alarm threshold must tolerate this much model error "
                 f"({FPR:.0%} false alarms)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
