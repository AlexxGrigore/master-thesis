"""Blocking detection + neighbour-pose fit on BA72's REAL PAINT calibration images.

Same method as the synthetic study (``blocking_pose_fit.py``), applied to the
89 real BA72 samples (benchmark_split-balanced_train-50_validation-20,
train + validation + test), on whichever target each sample used.

Per sample:
  1. Flip the real image to physical-up (same convention as the renderer;
     verified: correlation with the ideal-aim render 0.98 flipped vs ~0.3 raw).
  2. Aim the prediction exactly at the MEASURED centroid (ideal aim, as
     ``ba72_sunshape_ideal_aim_calibration.py``) -- no kinematic model needed.
  3. Fit the sun size by flux variance (var = a + k s^2 over renders at
     2.4 / 3.4 / 4.4 mrad, inverted).
  4. Shape checks vs the unblocked prediction: covariance change, registered L1.
  5. Neighbour-pose fit over this sample's own geometric blockers
     (``identify_blockers``): states stow / aimed at each of the 4 targets,
     multi-start coordinate descent, debiased noise-weighted chi-square.
     Estimated blocked % = the best candidate's blocked fraction (0 if no
     candidate beats "unblocked"). Also recorded: the MOST blocking any
     evaluated neighbour combination can produce for this sample
     ("max possible") -- samples where it is ~0 cannot be blocked and serve as
     real-data controls for the shape checks.

There is no ground truth here: the output is per-sample estimates plus the
consistency checks (estimate vs sun position, vs max possible, controls).

Usage
-----
    python blocking_realdata_ba72.py
    python blocking_realdata_ba72.py --max-samples 6     # smoke test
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

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

from blocking_amount_fit import _register, chi2, model_image  # noqa: E402
from blocking_detection_features import ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, HELIOSTAT_ID, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_for_sun, manually_rotated_surfaces  # noqa: E402
from heliostat_context import default_out_dir, target_plate_dimensions  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

import config as cfg  # noqa: E402
from train import _load_fixed_split_real  # noqa: E402

log = logging.getLogger(__name__)

BENCHMARK_NAME = "benchmark_split-balanced_train-50_validation-20"
CURVE_SUNS = (2.4, 3.4, 4.4)
N_PRED_SEEDS = 4
N_CANDIDATE_SEEDS = 3
SWEEPS = 2
WEIGHT_FLOOR = 0.05
CONTROL_MAX_POSSIBLE_PCT = 1.0
SEED0 = 200_000
TARGET_COLORS = {0: "#009E73", 1: "#0072B2", 2: "#D55E00", 3: "#999999"}


def load_real_samples(r: LadderRenderer) -> list[dict]:
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True
    cfg.BENCHMARK_NAME = BENCHMARK_NAME
    cfg.BENCHMARK_CSV = cfg.PAINT_DIR / "splits" / f"{BENCHMARK_NAME}.csv"
    cfg.CALIBRATION_DIR = cfg.PAINT_DIR / BENCHMARK_NAME / "calibration_properties"
    cfg.REAL_FLUX_DIR = cfg.PAINT_DIR / BENCHMARK_NAME / "flux_image"
    splits = _load_fixed_split_real(HELIOSTAT_ID, cfg, r.hg, r.scenario, r.device,
                                    hel_idx=r.hel_idx, n_hel=r.hg.number_of_heliostats)[:3]
    samples = []
    for split_name, data in zip(("train", "validation", "test"), splits):
        if data is None:
            continue
        flux, centroids, rays, _motor, _am, targets = data
        for k in range(flux.shape[0]):
            samples.append({"split": split_name, "index": k,
                            "flux": np.flipud(flux[k].float().cpu().numpy()).copy(),  # -> physical up
                            "centroid": centroids[k: k + 1], "sun": rays[k: k + 1],
                            "target": int(targets[k].view(-1)[0])})
    return samples


def sun_angles(sun: torch.Tensor) -> tuple[float, float]:
    """(azimuth deg from north, clockwise; elevation deg) of the sun from an incident ray direction (ENU)."""
    d = -sun.view(-1)[:3].cpu().numpy()
    return float(np.degrees(np.arctan2(d[0], d[1])) % 360), float(np.degrees(np.arcsin(d[2] / np.linalg.norm(d))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=pathlib.Path, default=default_out_dir(HELIOSTAT_ID, "blocking_detection_real"))
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    r = LadderRenderer()
    hg, device = r.hg, r.device
    targets = sorted(r.scenario.solar_tower.target_name_to_index.values())
    idx2name = {v: k for k, v in r.scenario.solar_tower.target_name_to_index.items()}
    states = ["stow", *[f"target_{t}" for t in targets]]
    samples = load_real_samples(r)[: args.max_samples]
    log.info(f"{len(samples)} real samples")

    seed = SEED0
    records, gallery = [], {}
    t0 = time.time()
    for j, smp in enumerate(samples):
        sun, aim, tt = smp["sun"], smp["centroid"], smp["target"]
        width_m, height_m = target_plate_dimensions(r.scenario, tt)

        def desc(flux: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(flux, width_m, height_m)

        def render(n: int, **kw) -> list[tuple[np.ndarray, float]]:
            nonlocal seed
            out = [r.render(sun, [], None, seed=seed + i, aim_point=aim, target_index=tt, **kw) for i in range(n)]
            seed += n
            return out

        gt = desc(smp["flux"])

        # Sun size: variance vs s^2 is linear (var = a + k s^2); invert.
        curve = []
        for s in CURVE_SUNS:
            r.set_sunshape(s)
            curve.append(np.mean([stat_variance(desc(f)) for f, _ in render(N_PRED_SEEDS, blocking=False)]))
        k_fit, a_fit = np.polyfit(np.square(CURVE_SUNS), curve, 1)
        s_hat = float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0)))
        r.set_sunshape(s_hat)

        unb_renders = render(N_PRED_SEEDS, blocking=False)
        unblocked = desc(np.mean([f for f, _ in unb_renders], axis=0))
        feat = features(gt, unblocked, r.hel_dist_m)

        # Blockers and per-state blocker surfaces for this sample's sun and target.
        blockers = identify_blockers(r.scenario, hg, r.hel_idx, sun[0], tt, aim.view(1, 4), device)
        g = _register(gt, unblocked.mu)
        p0 = model_image(unb_renders, unblocked.mu, desc)
        weight = 1.0 / np.maximum(p0[0], WEIGHT_FLOOR * p0[0].max())
        chi2_unblocked = chi2(g, p0, weight)
        best = {"state": {}, "chi2": chi2_unblocked, "bf": 0.0}
        max_possible = 0.0
        best_img = None
        if blockers:
            with torch.no_grad():
                by_target = {t: aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, device, target_index_override=t)
                             for t in targets}
            stow_rot = blocker_rotation_for_sun(sun[0], 1.0)
            row_surface = {(row, "stow"): manually_rotated_surfaces(hg, row, stow_rot).to(device) for row in blockers}
            for row in blockers:
                for t in targets:
                    row_surface[(row, f"target_{t}")] = by_target[t][row]
            base = by_target[tt].clone()
            cache: dict[tuple, tuple[float, float, np.ndarray]] = {}

            def evaluate(state: dict) -> tuple[float, float]:
                key = tuple(state[row] for row in blockers)
                if key not in cache:
                    surf = base.clone()
                    for row, st in state.items():
                        surf[row] = row_surface[(row, st)]
                    renders = render(N_CANDIDATE_SEEDS, blocking=True, surfaces=surf)
                    model = model_image(renders, unblocked.mu, desc)
                    cache[key] = (chi2(g, model, weight), float(np.mean([b for _, b in renders]) * 100), model[0])
                return cache[key][:2]

            for start in states:
                cur = {row: start for row in blockers}
                cur_chi2, cur_bf = evaluate(cur)
                for _ in range(SWEEPS):
                    for row in blockers:
                        for st in states:
                            trial = {**cur, row: st}
                            c, b = evaluate(trial)
                            if c < cur_chi2:
                                cur, cur_chi2, cur_bf = trial, c, b
                if cur_chi2 < best["chi2"]:
                    best = {"state": cur, "chi2": cur_chi2, "bf": cur_bf}
            max_possible = max(v[1] for v in cache.values())
            if best["state"]:
                best_img = cache[tuple(best["state"][row] for row in blockers)][2]

        az, el = sun_angles(sun)
        rec = {"split": smp["split"], "index": smp["index"], "target": idx2name[tt], "target_index": tt,
               "sun_azimuth_deg": az, "sun_elevation_deg": el, "sun_fit_mrad": s_hat,
               "blockers": [hg.names[b] for b in blockers], "max_possible_pct": max_possible,
               "estimated_pct": best["bf"], "chi2_unblocked": chi2_unblocked, "chi2_best": best["chi2"],
               "chi2_gain_rel": float((chi2_unblocked - best["chi2"]) / chi2_unblocked),
               "fitted_state": {hg.names[k]: v for k, v in best["state"].items()},
               "covariance": feat["covariance"], "registered_l1": feat["registered_l1"]}
        records.append(rec)
        gallery[j] = {"gt": g, "unblocked": p0[0], "best": best_img if best_img is not None else p0[0]}
        log.info(f"{j + 1}/{len(samples)} ({time.time() - t0:.0f}s) {smp['split']}#{smp['index']} "
                 f"{idx2name[tt]:26} az {az:5.1f} el {el:4.1f} sun {s_hat:.2f} blockers {len(blockers)} "
                 f"max {max_possible:5.1f}% est {best['bf']:5.1f}% gain {rec['chi2_gain_rel']:+.3f} "
                 f"cov {feat['covariance']:.3f} L1 {feat['registered_l1']:.3f}")
        (args.out_dir / "realdata_records.json").write_text(json.dumps(records, indent=1))

    r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
    summary = summarise(records)
    (args.out_dir / "realdata_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(args.out_dir / "realdata_gallery.npz",
                        **{f"{k}_{j}": v for j, d in gallery.items() for k, v in d.items()})
    _plot_overview(records, summary, args.out_dir / f"{HELIOSTAT_ID.lower()}_real_blocking_overview.png")
    _plot_gallery(records, gallery, args.out_dir / f"{HELIOSTAT_ID.lower()}_real_blocking_gallery.png")
    log.info(f"wrote {args.out_dir}")


def summarise(records: list[dict]) -> dict:
    controls = [x for x in records if x["max_possible_pct"] < CONTROL_MAX_POSSIBLE_PCT]
    out = {"n_samples": len(records), "n_controls": len(controls)}
    if len(controls) >= 5:
        for k in ("covariance", "registered_l1"):
            vals = np.array([x[k] for x in controls])
            out[f"control_{k}_p95"] = float(np.quantile(vals, 0.95))
            out[f"control_{k}_max"] = float(vals.max())
        out["flagged_vs_controls"] = [
            {"split": x["split"], "index": x["index"], "estimated_pct": x["estimated_pct"]}
            for x in records if x["max_possible_pct"] >= CONTROL_MAX_POSSIBLE_PCT
            and (x["covariance"] > out["control_covariance_max"] or x["registered_l1"] > out["control_registered_l1_max"])
        ]
    est = np.array([x["estimated_pct"] for x in records])
    out["estimated_pct_distribution"] = {
        "n_ge_2pct": int((est >= 2).sum()), "n_ge_5pct": int((est >= 5).sum()), "n_ge_10pct": int((est >= 10).sum()),
        "median": float(np.median(est)), "max": float(est.max()),
    }
    out["sun_fit_mrad"] = {"median": float(np.median([x["sun_fit_mrad"] for x in records])),
                           "p10": float(np.quantile([x["sun_fit_mrad"] for x in records], 0.1)),
                           "p90": float(np.quantile([x["sun_fit_mrad"] for x in records], 0.9))}
    log.info(json.dumps(out, indent=1))
    return out


def _plot_overview(records: list[dict], summary: dict, out: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    az = np.array([x["sun_azimuth_deg"] for x in records])
    el = np.array([x["sun_elevation_deg"] for x in records])
    est = np.array([x["estimated_pct"] for x in records])
    mx = np.array([x["max_possible_pct"] for x in records])
    tcol = [TARGET_COLORS[x["target_index"]] for x in records]

    ax = axes[0]
    sc = ax.scatter(az, el, c=est, cmap="magma_r", vmin=0, vmax=max(5.0, est.max()), s=60, edgecolor="black", lw=0.4)
    fig.colorbar(sc, ax=ax, label="estimated blocked rays [%]")
    ax.set_xlabel("sun azimuth [deg]")
    ax.set_ylabel("sun elevation [deg]")
    ax.set_title("estimated blocking per real sample, by sun position")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.scatter(mx, est, c=tcol, s=40, edgecolor="black", lw=0.4)
    lim = max(5.0, mx.max() + 2)
    ax.plot([0, lim], [0, lim], color="black", lw=0.8, ls="--")
    for t, c in TARGET_COLORS.items():
        names = {x["target"] for x in records if x["target_index"] == t}
        if names:
            ax.scatter([], [], color=c, edgecolor="black", lw=0.4, label=names.pop())
    ax.legend(fontsize=8)
    ax.set_xlabel("max blocking any neighbour combination can cause here [%]")
    ax.set_ylabel("estimated blocked rays [%]")
    ax.set_title("estimate vs what the geometry allows")
    ax.grid(alpha=0.3)

    ax = axes[2]
    ctrl = mx < CONTROL_MAX_POSSIBLE_PCT
    ax.scatter(np.array([x["covariance"] for x in records])[ctrl], np.array([x["registered_l1"] for x in records])[ctrl],
               s=30, facecolor="none", edgecolor="#999999", label=f"controls (max possible < {CONTROL_MAX_POSSIBLE_PCT:g} %)")
    ax.scatter(np.array([x["covariance"] for x in records])[~ctrl], np.array([x["registered_l1"] for x in records])[~ctrl],
               s=40, c=est[~ctrl], cmap="magma_r", vmin=0, vmax=max(5.0, est.max()), edgecolor="black", lw=0.4,
               label="could be blocked (colour = estimate)")
    ax.set_xlabel("covariance change")
    ax.set_ylabel("registered L1")
    ax.set_title("shape checks: real clean samples vs the rest")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle(f"{HELIOSTAT_ID} real calibration images ({summary['n_samples']} samples, "
                 f"{summary['n_controls']} geometric controls): estimated blocking", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log.info(f"wrote {out}")


def _plot_gallery(records: list[dict], gallery: dict, out: pathlib.Path, n_top: int = 6, n_ctrl: int = 2) -> None:
    order = sorted(range(len(records)), key=lambda i: -records[i]["estimated_pct"])
    top = order[:n_top]
    ctrl = [i for i in order[::-1] if records[i]["max_possible_pct"] < CONTROL_MAX_POSSIBLE_PCT][:n_ctrl]
    picks = top + ctrl
    fig, axes = plt.subplots(len(picks), 4, figsize=(13, 2.9 * len(picks)), squeeze=False)
    for row, i in enumerate(picks):
        rec, gimg = records[i], gallery[i]
        vmax = max(gimg["gt"].max(), gimg["unblocked"].max())
        res_lim = np.abs(gimg["gt"] - gimg["unblocked"]).max()
        panels = [(gimg["gt"], "real image", "inferno", 0, vmax),
                  (gimg["unblocked"], "prediction, no blocking", "inferno", 0, vmax),
                  (gimg["gt"] - gimg["unblocked"], "real - no blocking", "RdBu_r", -res_lim, res_lim),
                  (gimg["gt"] - gimg["best"], f"real - best fit ({rec['estimated_pct']:.1f} %)", "RdBu_r",
                   -res_lim, res_lim)]
        for col, (img, title, cmap, lo, hi) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                kind = "control" if i in ctrl else "top estimate"
                ax.set_ylabel(f"{kind}\n{rec['split']}#{rec['index']}\naz {rec['sun_azimuth_deg']:.0f} "
                              f"el {rec['sun_elevation_deg']:.0f}", fontsize=8)
            ax.set_title(title, fontsize=9)
    fig.suptitle(f"{HELIOSTAT_ID}: highest estimated blocking (top) vs geometric controls (bottom); "
                 "red = more flux in the real image", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=120)
    plt.close(fig)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
