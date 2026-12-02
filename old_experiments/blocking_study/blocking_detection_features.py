"""Blocking-detection pilot, step 2: shift-invariant shape features on the flux ladder.

The centroid offset between a GT flux image and the blocking-free prediction
cannot flag blocking on real data: it is indistinguishable from a pointing
error, which is exactly what calibration is trying to learn. This script
tests features that ignore where the spot sits and only look at its SHAPE:

  registered_l1     L1 residual after translating the GT so its centroid sits
                    on the prediction's (both unit-sum, lightly smoothed)
  covariance        relative change of the spot's second-moment matrix
                    ||S_gt - S_pred||_F / ||S_pred||_F (width + orientation)
  skewness          change of the standardised third moments along e and u
                    (lopsidedness: blocking cuts one side of the spot)
  extent_asymmetry  change of the contour's side-to-side asymmetry: distance
                    from the centroid to the 30 %-of-peak region's edge on
                    each side (5th/95th percentile), (a - b) / (a + b), along
                    e and u; the region is thresholded on a sigma=4 px smoothed
                    copy. Result on BA72: never detects -- the sunshape blur
                    sets the outer edge, blocking removes flux from the inside

The centroid shift is kept as a non-invariant reference only.

Protocol (BA72, kinematics at truth, same tilts as the flux ladder):
  - prediction = mean of N_PRED blocking-free renders (the prediction can be
    rendered with as many rays as we like, so it is treated as near noise-free)
  - noise distribution = N_NOISE unblocked GT renders with fresh seeds
  - per blocking level, N_SEEDS GT renders with fresh seeds
  - threshold per feature = 99th percentile of the noise distribution
    (1 % false-positive rate); detection rate = fraction of blocked renders
    above it; detectability = lowest level from which the rate stays >= 95 %

Usage
-----
    python blocking_detection_flux_ladder.py      # first: produces the tilts
    python blocking_detection_features.py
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
from matplotlib.patches import Ellipse  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.ndimage import shift as nd_shift  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

from blocking_detection_flux_ladder import HELIOSTAT_ID, LadderRenderer  # noqa: E402
from heliostat_context import default_out_dir  # noqa: E402
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402

log = logging.getLogger(__name__)

N_PRED = 16
N_NOISE = 200
N_SEEDS = 40
FPR = 0.01
DETECT_RATE = 0.95
REG_SMOOTH_SIGMA = 2.0
EXTENT_LEVEL = 0.3
EXTENT_SMOOTH_SIGMA = 4.0  # px; the region is thresholded on a smoothed copy so its edge is not MC speckle
FEATURES = ("registered_l1", "covariance", "skewness", "extent_asymmetry")
REFERENCE = "centroid_shift_mrad"
LABELS = {
    "registered_l1": "registered L1",
    "covariance": "covariance change",
    "skewness": "skewness change",
    "extent_asymmetry": "extent asymmetry",
    REFERENCE: "centroid shift (not usable)",
}
COLORS = {  # Okabe-Ito
    "registered_l1": "#0072B2",
    "covariance": "#E69F00",
    "skewness": "#009E73",
    "extent_asymmetry": "#CC79A7",
    REFERENCE: "#999999",
}


class ShapeDescriptor:
    """Moments and contour extents of one unit-sum flux image in plate metres."""

    def __init__(self, flux: np.ndarray, width_m: float, height_m: float) -> None:
        img = np.clip(flux, 0.0, None)
        self.img = img / max(img.sum(), 1e-30)
        h, w = img.shape
        self.px_m = np.array([width_m / (w - 1), height_m / (h - 1)])
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        self.x = (cols / (w - 1) - 0.5) * width_m
        self.y = (rows / (h - 1) - 0.5) * height_m  # flipped trace_rays bitmap: row 0 = physical bottom
        wgt = self.img
        self.mu = np.array([(wgt * self.x).sum(), (wgt * self.y).sum()])
        dx, dy = self.x - self.mu[0], self.y - self.mu[1]
        self.cov = np.array([[(wgt * dx * dx).sum(), (wgt * dx * dy).sum()],
                             [(wgt * dx * dy).sum(), (wgt * dy * dy).sum()]])
        sx, sy = np.sqrt(np.diag(self.cov))
        self.skew = np.array([(wgt * dx ** 3).sum() / sx ** 3, (wgt * dy ** 3).sum() / sy ** 3])

        smooth = gaussian_filter(self.img, EXTENT_SMOOTH_SIGMA)
        region = smooth >= EXTENT_LEVEL * smooth.max()
        rx, ry = self.x[region], self.y[region]
        self.extent = {  # centroid -> region edge distance on each side
            "e+": np.percentile(rx, 95) - self.mu[0], "e-": self.mu[0] - np.percentile(rx, 5),
            "u+": np.percentile(ry, 95) - self.mu[1], "u-": self.mu[1] - np.percentile(ry, 5),
        }
        ext = self.extent
        self.asym = np.array([(ext["e+"] - ext["e-"]) / (ext["e+"] + ext["e-"]),
                              (ext["u+"] - ext["u-"]) / (ext["u+"] + ext["u-"])])


def features(gt: ShapeDescriptor, pred: ShapeDescriptor, dist_m: float) -> dict[str, float]:
    """Shift-invariant GT-vs-prediction shape features (+ centroid shift as reference)."""
    shift_px = (pred.mu - gt.mu) / pred.px_m  # metres -> pixels, (e, u)
    registered = nd_shift(gt.img, (shift_px[1], shift_px[0]), order=1, mode="constant")  # rows grow upward
    a = gaussian_filter(registered, REG_SMOOTH_SIGMA)
    b = gaussian_filter(pred.img, REG_SMOOTH_SIGMA)
    return {
        "registered_l1": float(np.abs(a / a.sum() - b / b.sum()).sum()),
        "covariance": float(np.linalg.norm(gt.cov - pred.cov) / np.linalg.norm(pred.cov)),
        "skewness": float(np.linalg.norm(gt.skew - pred.skew)),
        "extent_asymmetry": float(np.linalg.norm(gt.asym - pred.asym)),
        REFERENCE: float(np.linalg.norm(gt.mu - pred.mu) / dist_m * 1000.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=pathlib.Path, default=default_out_dir(HELIOSTAT_ID, "blocking_detection"),
                        help="flux-ladder output dir (reads flux_ladder_summary.json, writes here)")
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--n-noise", type=int, default=N_NOISE)
    args = parser.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ladder = json.loads((args.dir / "flux_ladder_summary.json").read_text())
    r = LadderRenderer()
    candidates_all = sunrise_noon_sunset_candidates()
    results = {}
    examples = {}

    for pose, info in ladder.items():
        sun_record = next(c for c in candidates_all[pose] if c["sample_id"] == info["sample_id"])
        sun = r.sun_tensor(sun_record)
        _, _, blockers = r.select_sun(pose, [sun_record])
        assert [r.hg.names[b] for b in blockers] == info["blockers"], "blockers differ from the ladder run"

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, r.width_m, r.height_m)

        pred_flux = np.mean([r.render(sun, blockers, None, False, seed=1000 + i)[0] for i in range(N_PRED)], axis=0)
        pred = desc(pred_flux)
        seed = 10_000

        def draw(n: int, tilt: float | None, blocking: bool) -> tuple[list[dict], list[float], np.ndarray]:
            nonlocal seed
            feats, bfs, first = [], [], None
            for _ in range(n):
                flux, bf = r.render(sun, blockers, tilt, blocking, seed=seed)
                seed += 1
                first = flux if first is None else first
                feats.append(features(desc(flux), pred, r.hel_dist_m))
                bfs.append(bf * 100.0)
            return feats, bfs, first

        noise, _, noise_example = draw(args.n_noise, None, False)
        thresholds = {k: float(np.quantile([f[k] for f in noise], 1.0 - FPR)) for k in (*FEATURES, REFERENCE)}
        noise_stats = {k: (float(np.mean([f[k] for f in noise])), float(np.std([f[k] for f in noise])))
                       for k in (*FEATURES, REFERENCE)}
        log.info(f"[{pose}] thresholds (99th pct of noise): "
                 + ", ".join(f"{k}={v:.4g}" for k, v in thresholds.items()))

        levels = []
        pose_examples = {"0": noise_example}
        for col in info["columns"]:
            if col["label"].startswith("0 %"):
                continue
            realistic = col["label"] == "realistic poses"
            feats, bfs, example = draw(args.n_seeds, None if realistic else col["tilt"], True)
            rec = {"label": col["label"], "blocked_pct": float(np.mean(bfs)), "realistic": realistic}
            for k in (*FEATURES, REFERENCE):
                vals = np.array([f[k] for f in feats])
                mu0, sd0 = noise_stats[k]
                rec[k] = {"median": float(np.median(vals)), "q25": float(np.quantile(vals, 0.25)),
                          "q75": float(np.quantile(vals, 0.75)),
                          "z_median": float((np.median(vals) - mu0) / max(sd0, 1e-30)),
                          "detection_rate": float(np.mean(vals > thresholds[k]))}
            levels.append(rec)
            if col["label"] in ("10 %", "30 %"):
                pose_examples[col["label"].split()[0]] = example
            log.info(f"[{pose}] {col['label']:>16} bf={rec['blocked_pct']:5.1f}%  "
                     + "  ".join(f"{k}: z={rec[k]['z_median']:6.1f} det={rec[k]['detection_rate']:.2f}"
                                 for k in (*FEATURES, REFERENCE)))

        ladder_levels = [lv for lv in levels if not lv["realistic"]]
        detectable = {}
        for k in (*FEATURES, REFERENCE):
            rates = [lv[k]["detection_rate"] for lv in ladder_levels]
            ok = [i for i in range(len(rates)) if all(rt >= DETECT_RATE for rt in rates[i:])]
            detectable[k] = ladder_levels[ok[0]]["blocked_pct"] if ok else None
        log.info(f"[{pose}] detectable from (% blocked): {detectable}")

        results[pose] = {"sun_azimuth_deg": info["sun_azimuth_deg"], "sun_elevation_deg": info["sun_elevation_deg"],
                         "thresholds": thresholds, "noise_mean_std": noise_stats, "levels": levels,
                         "detectable_from_pct": detectable}
        examples[pose] = (pred, {k: desc(v) for k, v in pose_examples.items()})

    config = {"n_pred": N_PRED, "n_noise": args.n_noise, "n_seeds": args.n_seeds, "fpr": FPR,
              "detect_rate": DETECT_RATE, "reg_smooth_sigma_px": REG_SMOOTH_SIGMA, "extent_level": EXTENT_LEVEL,
              "extent_smooth_sigma_px": EXTENT_SMOOTH_SIGMA}
    (args.dir / "features_summary.json").write_text(json.dumps({"config": config, "poses": results}, indent=2))
    _plot_curves(results, args.dir / f"{HELIOSTAT_ID.lower()}_feature_detectability.png")
    _plot_examples(examples, results, args.dir / f"{HELIOSTAT_ID.lower()}_feature_examples.png")
    log.info(f"wrote {args.dir}")


def _plot_curves(results: dict, out: pathlib.Path) -> None:
    poses = list(results)
    fig, axes = plt.subplots(2, len(poses), figsize=(5.2 * len(poses), 8.4), squeeze=False, sharey="row")
    for j, pose in enumerate(poses):
        res = results[pose]
        ladder = [lv for lv in res["levels"] if not lv["realistic"]]
        realistic = next((lv for lv in res["levels"] if lv["realistic"]), None)
        x = np.array([lv["blocked_pct"] for lv in ladder])
        for k in (*FEATURES, REFERENCE):
            style = dict(color=COLORS[k], lw=1.8 if k != REFERENCE else 1.2, ls="-" if k != REFERENCE else "--")
            z = np.array([lv[k]["z_median"] for lv in ladder])
            axes[0, j].plot(x, np.clip(z, 0.1, None), marker="o", ms=3, label=LABELS[k], **style)
            axes[1, j].plot(x, [lv[k]["detection_rate"] for lv in ladder], marker="o", ms=3, label=LABELS[k], **style)
            if realistic is not None:
                axes[0, j].plot(realistic["blocked_pct"], max(realistic[k]["z_median"], 0.1), marker="*", ms=11,
                                color=COLORS[k], mec="black", mew=0.5, ls="none")
                axes[1, j].plot(realistic["blocked_pct"], realistic[k]["detection_rate"], marker="*", ms=11,
                                color=COLORS[k], mec="black", mew=0.5, ls="none")
        axes[0, j].set_yscale("log")
        z99 = 2.33
        axes[0, j].axhline(z99, color="black", lw=0.8, ls=":")
        axes[0, j].text(x.max(), z99 * 1.1, "1 % false-alarm level (Gaussian)", ha="right", fontsize=8)
        axes[0, j].set_title(f"{pose}: az {res['sun_azimuth_deg']:.0f}, el {res['sun_elevation_deg']:.0f} deg")
        axes[1, j].axhline(DETECT_RATE, color="black", lw=0.8, ls=":")
        axes[1, j].set_xlabel("blocked rays [%]")
        axes[1, j].set_ylim(-0.03, 1.03)
        for ax in axes[:, j]:
            ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("signal / MC noise (median z-score)")
    axes[1, 0].set_ylabel(f"detection rate at {FPR:.0%} false alarms")
    axes[1, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{HELIOSTAT_ID}: can a shape feature flag a blocked sample? (star = realistic neighbour poses)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


def _plot_examples(examples: dict, results: dict, out: pathlib.Path) -> None:
    """GT flux with the GT (white) and prediction (cyan) 2-sigma ellipses and region extents."""
    poses = list(examples)
    keys = ("0", "10", "30")
    fig, axes = plt.subplots(len(poses), len(keys), figsize=(4.0 * len(keys), 3.9 * len(poses)), squeeze=False)
    for i, pose in enumerate(poses):
        pred, descs = examples[pose]
        for j, key in enumerate(keys):
            ax = axes[i, j]
            if key not in descs:
                ax.axis("off")
                continue
            d = descs[key]
            ext = (d.x.min(), d.x.max(), d.y.min(), d.y.max())
            ax.imshow(d.img, cmap="inferno", extent=ext, origin="lower")
            for s, color in ((pred, "cyan"), (d, "white")):
                vals, vecs = np.linalg.eigh(s.cov)
                angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
                ax.add_patch(Ellipse(s.mu, 4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0]), angle=angle,
                                     fill=False, color=color, lw=1.2))
                ax.plot(*s.mu, "+", color=color, ms=8)
                for side, sgn, axis in (("e+", 1, 0), ("e-", -1, 0), ("u+", 1, 1), ("u-", -1, 1)):
                    p = s.mu.copy()
                    p[axis] += sgn * s.extent[side]
                    ax.plot(*p, "o", color=color, ms=3)
            half = 1.25 * np.array([pred.extent["e+"] + pred.extent["e-"], pred.extent["u+"] + pred.extent["u-"]])
            ax.set_xlim(pred.mu[0] - half[0], pred.mu[0] + half[0])
            ax.set_ylim(pred.mu[1] - half[1], pred.mu[1] + half[1])
            lv = next((lv for lv in results[pose]["levels"] if lv["label"] == f"{key} %"), None)
            sub = (f"skew {lv['skewness']['z_median']:.1f}z, asym {lv['extent_asymmetry']['z_median']:.1f}z"
                   if lv else "MC noise only")
            ax.set_title(f"{pose}, {key} % blocked\n{sub}", fontsize=9)
            ax.set_xlabel("e [m]", fontsize=8)
            ax.set_ylabel("u [m]", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle("cyan = blocking-free prediction, white = GT: centroid (+), 2-sigma ellipse, "
                 f"{EXTENT_LEVEL:.0%}-of-peak edges (dots)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
