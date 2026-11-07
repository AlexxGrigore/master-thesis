"""Is there ONE fixed (east, up) correction vector, per loss, that reliably
points at the true reflection axis across every sun position -- or does each
loss's relationship to the true axis wander with the sun?

Per-sample optimization (`aim_recovery_loss_comparison.py`) tests accuracy
and stability, but lets each sample fit its own answer -- it can't tell you
whether a loss's bias is a fixed, correctable offset (reliable) or something
that moves with sun position (not correctable, and not a trustworthy
training signal). This script tests exactly that: split the heliostat's sun
positions into train/val/test, jointly fit ONE SHARED (east, up) offset per
loss using only TRAIN samples (all three losses -- centroid included --
go through the identical gradient-optimization pipeline, so the comparison
is apples-to-apples), track train/val error during optimization to catch
overfitting, then report the fixed offset's accuracy on held-out TEST
samples: this is the number that answers "does training against this loss
actually track the true reflection axis, or something else that happens to
look good on average."

Usage
-----
    python aim_recovery_joint_fit.py AA24
    python aim_recovery_joint_fit.py AA24 --predicted-surface deflectometry
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
_ext = _src / "artist_extensions"
for _p in (str(_src), str(_sh), str(_here), str(_ext)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.util import set_logger_config  # noqa: E402

from contour_loss import ContourExtractor, WortbergContourLoss, build_contour_ground_truth  # noqa: E402
from projection_loss import MultiScaleProjectionLoss  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402
from aim_recovery_loss_comparison import (  # noqa: E402
    _load_scenario, _measured_flux, _predicted_flux, _centroid_enu,
    IDEAL_SCENARIOS_DIR, REAL_SCENARIOS_DIR, TARGET_NAME,
)

log = logging.getLogger(__name__)

METHODS = ["centroid", "projection", "contour"]
COLORS = {"centroid": "#c44e52", "projection": "#4c72b0", "contour": "#55a868"}


def _split(samples, seed=0, train_frac=0.6, val_frac=0.2):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    n_train = int(round(len(samples) * train_frac))
    n_val = int(round(len(samples) * val_frac))
    train = [samples[i] for i in idx[:n_train]]
    val = [samples[i] for i in idx[n_train:n_train + n_val]]
    test = [samples[i] for i in idx[n_train + n_val:]]
    return train, val, test


def _precompute(split_samples, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point,
                 device, extractor):
    """For every sample in this split: sun direction, measured flux, its centroid, and (for contour) its GT."""
    out = []
    for s in split_samples:
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        measured_flux, bitmap_res = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
        if float(measured_flux.sum()) <= 0.0:
            continue
        meas_c = _centroid_enu(measured_flux, bitmap_res, real_scenario, target_index, device).detach()
        gt = build_contour_ground_truth(
            measured_flux, extractor, bitmap_res, pred_scenario.solar_tower,
            torch.tensor([target_index], device=device), device,
        )
        out.append({
            "sample_id": s["sample_id"], "sun": sun, "measured_flux": measured_flux,
            "bitmap_res": bitmap_res, "meas_c": meas_c, "gt": gt,
        })
    return out


def _sample_loss(kind, delta, item, pred_scenario, pred_hg, pred_hel_idx, target_index, aim_point, device,
                  projection_loss=None, contour_loss=None):
    candidate_aim = aim_point.clone()
    candidate_aim[0] = candidate_aim[0] + delta[0]
    candidate_aim[2] = candidate_aim[2] + delta[1]
    pred_flux, _ = _predicted_flux(pred_scenario, pred_hg, pred_hel_idx, item["sun"], target_index, candidate_aim, device)
    if kind == "centroid":
        pred_c = _centroid_enu(pred_flux, item["bitmap_res"], pred_scenario, target_index, device)
        return ((pred_c - item["meas_c"]) ** 2).sum()
    if kind == "projection":
        return projection_loss(pred_flux, item["measured_flux"]).mean()
    if kind == "contour":
        gt = item["gt"]
        total, _ = contour_loss(
            prediction=pred_flux, gt_contours=gt.contours, gt_distance_maps=gt.distance_maps,
            gt_com_enu=gt.com_enu, target_area_indices=torch.tensor([target_index], device=device),
            bitmap_resolution=item["bitmap_res"], solar_tower=pred_scenario.solar_tower, device=device,
        )
        return total.mean()
    raise ValueError(kind)


def _err_mrad(delta, hel_dist_m):
    return float(np.linalg.norm(delta) / hel_dist_m * 1000.0)


def fit_one_loss(kind, train_items, val_items, test_items, pred_scenario, pred_hg, pred_hel_idx,
                  target_index, aim_point, hel_dist_m, device, steps, lr, eval_every,
                  projection_loss=None, contour_loss=None):
    delta = torch.zeros(2, device=device, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    curve = []
    best_val_loss = float("inf")
    best_delta = None
    best_step = None
    for step in range(steps):
        opt.zero_grad()
        losses = [
            _sample_loss(kind, delta, item, pred_scenario, pred_hg, pred_hel_idx, target_index, aim_point, device,
                         projection_loss, contour_loss)
            for item in train_items
        ]
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()

        if step % eval_every == 0 or step == steps - 1:
            d = delta.detach().cpu().numpy()
            err_now = _err_mrad(d, hel_dist_m)
            with torch.no_grad():
                val_loss = float(torch.stack([
                    _sample_loss(kind, delta.detach(), item, pred_scenario, pred_hg, pred_hel_idx, target_index,
                                 aim_point, device, projection_loss, contour_loss)
                    for item in val_items
                ]).mean())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_delta = d.copy()
                best_step = step
            curve.append({"step": step, "train_loss": float(loss.detach()), "val_loss": val_loss,
                          "shared_offset_err_mrad": err_now})
            print(f"    [{kind}] step {step:3d}  train_loss={float(loss.detach()):.6f}  val_loss={val_loss:.6f}  "
                  f"shared-offset distance from true axis={err_now:.4f} mrad"
                  f"{'  <- best val so far' if step == best_step else ''}")

    # Model selection: use the checkpoint with the LOWEST VAL loss, not just the last step --
    # the curve above shows this doesn't monotonically converge, so "final step" can be lucky
    # or unlucky. This is the actual early-stopping / best-checkpoint choice.
    final_d = best_delta if best_delta is not None else delta.detach().cpu().numpy()
    test_errs = [_err_mrad(final_d, hel_dist_m) for _ in test_items]  # same shared offset for every test sample
    return {
        "kind": kind, "delta_m": final_d.tolist(), "best_step": best_step, "best_val_loss": best_val_loss,
        "curve": curve,
        "test_err_mrad": float(np.mean(test_errs)) if test_errs else None,
        "n_train": len(train_items), "n_val": len(val_items), "n_test": len(test_items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--predicted-surface", choices=["ideal", "deflectometry"], default="ideal")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = torch.device("cpu")
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=args.surface_points)
    real_scenario, real_hg, hel_dist_m, real_hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=REAL_SCENARIOS_DIR / hid / "scenario.h5"
    )
    if args.predicted_surface == "ideal":
        pred_scenario, pred_hg, _, pred_hel_idx = _load_scenario(
            hid, cfg, device, scenario_path=IDEAL_SCENARIOS_DIR / hid / "scenario_ideal.h5"
        )
    else:
        pred_scenario, pred_hg, _, pred_hel_idx = _load_scenario(
            hid, cfg, device, scenario_path=REAL_SCENARIOS_DIR / hid / "scenario.h5"
        )
    real_scenario.set_number_of_rays(args.rays)
    pred_scenario.set_number_of_rays(args.rays)
    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(real_scenario, args.rays, sunshape_std_mrad, device)
    apply_sunshape(pred_scenario, args.rays, sunshape_std_mrad, device)

    target_index = real_scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = real_scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]

    all_samples = load_train_sun_positions()
    train_s, val_s, test_s = _split(all_samples, seed=args.seed)
    log.info(f"{hid}: split {len(train_s)} train / {len(val_s)} val / {len(test_s)} test")

    extractor = ContourExtractor()
    projection_loss = MultiScaleProjectionLoss(
        scales=(16, 32, 64), scale_weights=(0.5, 0.3, 0.2), projection_weight=1.0,
        projection_delta=0.02, pixel_delta=0.02,
    )
    contour_loss = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)

    print("Precomputing measured flux / centroids / GT contours for train/val/test...")
    train_items = _precompute(train_s, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point, device, extractor)
    val_items = _precompute(val_s, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point, device, extractor)
    test_items = _precompute(test_s, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point, device, extractor)
    print(f"  usable after reachability check: {len(train_items)} train / {len(val_items)} val / {len(test_items)} test")

    results = {}
    for kind in METHODS:
        print(f"\n=== fitting ONE shared (east, up) for '{kind}' on TRAIN, monitoring VAL ===")
        res = fit_one_loss(
            kind, train_items, val_items, test_items, pred_scenario, pred_hg, pred_hel_idx,
            target_index, aim_point, hel_dist_m, device, args.steps, args.lr, args.eval_every,
            projection_loss=projection_loss, contour_loss=contour_loss,
        )
        selected_train_loss = next(c["train_loss"] for c in res["curve"] if c["step"] == res["best_step"])
        print(f"  SELECTED checkpoint: step {res['best_step']}  train_loss={selected_train_loss:.6f}  "
              f"val_loss={res['best_val_loss']:.6f}  "
              f"shared-offset error={_err_mrad(np.array(res['delta_m']), hel_dist_m):.4f} mrad  "
              f"TEST error={res['test_err_mrad']:.4f} mrad")
        results[kind] = res

    variant_suffix = "" if args.predicted_surface == "ideal" else "_deflectometry"
    out_dir = args.output_dir or (
        _src.parents[0] / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / f"{hid}_joint_fit{variant_suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "joint_fit_results.json").write_text(json.dumps({
        "heliostat_id": hid, "hel_dist_m": hel_dist_m, "predicted_surface": args.predicted_surface,
        "seed": args.seed, "steps": args.steps,
        "results": results,
    }, indent=2))
    print(f"\nWrote {out_dir / 'joint_fit_results.json'}")

    # ---------------------------------------------------------------- plots
    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))

    ax = axes[0]
    for kind in METHODS:
        curve = results[kind]["curve"]
        steps_ = [c["step"] for c in curve]
        errs_ = [c["shared_offset_err_mrad"] for c in curve]
        ax.plot(steps_, errs_, "-o", ms=3.5, color=COLORS[kind], label=kind, alpha=0.6)
        best_step = results[kind]["best_step"]
        best_err = next(c["shared_offset_err_mrad"] for c in curve if c["step"] == best_step)
        ax.scatter([best_step], [best_err], marker="*", s=220, color=COLORS[kind], edgecolor="k",
                   linewidths=1.0, zorder=6)
    ax.set_xlabel("optimization step")
    ax.set_ylabel("shared-offset distance from true axis [mrad]")
    ax.set_title("Convergence of the ONE shared (east, up)\n(fit on TRAIN, star = lowest-VAL-loss checkpoint = the one actually used)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    x = np.arange(len(METHODS))
    test_errs = [results[k]["test_err_mrad"] for k in METHODS]
    bars = ax.bar(x, test_errs, color=[COLORS[k] for k in METHODS], alpha=0.85, edgecolor="k", width=0.55)
    for xi, v in zip(x, test_errs):
        ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=10,
                     fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(METHODS)
    ax.set_ylabel("TEST-set error [mrad]\n(fixed offset from TRAIN, applied to held-out samples)")
    ax.set_title(f"Held-out accuracy of the fixed offset\n({len(test_items)} test samples)")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle(f"{hid}: is there ONE fixed (east, up) that reliably points at the true reflection axis?\n"
                 f"(predicted surface: {args.predicted_surface})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plot_path = out_dir / "joint_fit_comparison.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
