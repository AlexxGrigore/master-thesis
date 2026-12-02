"""Does real blocking break the "one shared (east, up) vector" assumption?

`aim_recovery_joint_fit.py` tests whether each loss's bias against the true
reflection axis is a fixed, correctable offset -- but its GT flux is always
rendered without blocking, so the only bias source is mirror-shape mismatch,
which is constant across sun positions. Real blocking is different: its
severity depends on the sun position relative to the blocking neighbour, so
it can NOT be soaked up by one constant offset the way shape mismatch can.
This is exactly the harder, more realistic test.

For a heliostat with real, confirmed blockers (BA72: 5 neighbours, up to 42%
of rays blocked at realistic tilt -- see the field blocking-ceiling sweep),
this loads the SAME neighbourhood scenario used by that sweep (unlike
`aim_recovery_loss_comparison.py`'s default per-heliostat scenario, which
excludes the real neighbours), renders GT flux with REALISTIC blocking
(each neighbour posed at its own true tilt for that sun position, via
`aimed_neighbour_surfaces` -- not worst-case/stowed), and runs the identical
joint-fit (shared offset, TRAIN/VAL/TEST, best-val-loss checkpoint) used for
the no-blocking case, once WITHOUT and once WITH blocking, on the SAME
train/val/test split, for a direct paired comparison. The predicted branch
never models blocking (a blind-calibration model doesn't know its
neighbours' poses), matching every other script in this study.

Usage
-----
    python aim_recovery_joint_fit_blocking.py BA72
    python aim_recovery_joint_fit_blocking.py BA72 --predicted-surface deflectometry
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
from validate_blocking_flux import identify_blockers, load_train_sun_positions  # noqa: E402
from blocking_utils import aimed_neighbour_surfaces  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402
from aim_recovery_loss_comparison import (  # noqa: E402
    _load_scenario, _measured_flux, _centroid_enu, IDEAL_SCENARIOS_DIR, REAL_SCENARIOS_DIR, TARGET_NAME,
)
from aim_recovery_joint_fit import _split, _sample_loss, fit_one_loss, _err_mrad, METHODS, COLORS  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
NEIGHBOURHOODS_DIR = _ROOT / "scenarios" / "neighbourhoods"


def _precompute_cond(split_samples, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point,
                      device, extractor, blockers_fn=None):
    """Like aim_recovery_joint_fit._precompute, but optionally renders GT flux with
    realistic blocking; also logs each usable sample's blocked flux fraction."""
    out = []
    for s in split_samples:
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        blocking_surfaces = blockers_fn(sun) if blockers_fn is not None else None
        measured_flux, bitmap_res = _measured_flux(
            real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device,
            blocking_surfaces=blocking_surfaces,
        )
        if float(measured_flux.sum()) <= 0.0:
            continue
        blocked_frac = None
        if blockers_fn is not None:
            unblocked_flux, _ = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
            u = float(unblocked_flux.sum())
            if u > 0.0:
                blocked_frac = 1.0 - float(measured_flux.sum()) / u
        meas_c = _centroid_enu(measured_flux, bitmap_res, real_scenario, target_index, device).detach()
        gt = build_contour_ground_truth(
            measured_flux, extractor, bitmap_res, pred_scenario.solar_tower,
            torch.tensor([target_index], device=device), device,
        )
        out.append({
            "sample_id": s["sample_id"], "sun": sun, "measured_flux": measured_flux,
            "bitmap_res": bitmap_res, "meas_c": meas_c, "gt": gt, "blocked_frac": blocked_frac,
        })
    return out


def _run_condition(name, blockers_fn, train_s, val_s, test_s, real_scenario, real_hg, real_hel_idx,
                    pred_scenario, pred_hg, pred_hel_idx, target_index, aim_point, hel_dist_m, device,
                    extractor, projection_loss, contour_loss, steps, lr, eval_every):
    print(f"\n--- precomputing GT flux for condition '{name}' ---")
    train_items = _precompute_cond(train_s, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point, device, extractor, blockers_fn)
    val_items = _precompute_cond(val_s, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point, device, extractor, blockers_fn)
    test_items = _precompute_cond(test_s, real_scenario, real_hg, real_hel_idx, pred_scenario, target_index, aim_point, device, extractor, blockers_fn)
    print(f"  usable: {len(train_items)} train / {len(val_items)} val / {len(test_items)} test")

    test_bf = [it["blocked_frac"] for it in test_items if it["blocked_frac"] is not None]
    if test_bf:
        print(f"  test-set blocked fraction: mean={np.mean(test_bf)*100:.2f}%  max={np.max(test_bf)*100:.2f}%")

    cond_results = {}
    for kind in METHODS:
        print(f"\n=== [{name}] fitting ONE shared (east, up) for '{kind}' on TRAIN, monitoring VAL ===")
        res = fit_one_loss(
            kind, train_items, val_items, test_items, pred_scenario, pred_hg, pred_hel_idx,
            target_index, aim_point, hel_dist_m, device, steps, lr, eval_every,
            projection_loss=projection_loss, contour_loss=contour_loss,
        )
        print(f"  [{name}] SELECTED checkpoint: step {res['best_step']}  val_loss={res['best_val_loss']:.6f}  "
              f"TEST error={res['test_err_mrad']:.4f} mrad")
        cond_results[kind] = res

    return {
        "results": cond_results,
        "test_blocked_frac_mean": float(np.mean(test_bf)) if test_bf else None,
        "test_blocked_frac_max": float(np.max(test_bf)) if test_bf else None,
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

    real_path = NEIGHBOURHOODS_DIR / hid / "scenario.h5"
    if not real_path.exists():
        raise FileNotFoundError(
            f"No neighbourhood scenario for {hid} at {real_path}. "
            f"Build it first: python build_neighbourhood_scenario.py {hid}"
        )
    real_scenario, real_hg, hel_dist_m, real_hel_idx = _load_scenario(hid, cfg, device, scenario_path=real_path)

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

    noon = max(all_samples, key=lambda s: s["sun_elevation_deg"])
    noon_sun = torch.tensor(noon["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    blocker_rows = identify_blockers(real_scenario, real_hg, real_hel_idx, noon_sun, target_index, aim_point, device)
    if not blocker_rows:
        raise RuntimeError(f"{hid}: no real blockers identified in its neighbourhood scenario -- pick a different heliostat")
    blocker_names = [str(real_hg.names[r]) for r in blocker_rows]
    log.info(f"{hid}: {len(blocker_names)} real blockers: {blocker_names}")

    def _blockers_fn(sun):
        full = aimed_neighbour_surfaces(real_hg, real_scenario, sun, target_index, device)
        return full[blocker_rows]

    extractor = ContourExtractor()
    projection_loss = MultiScaleProjectionLoss(
        scales=(16, 32, 64), scale_weights=(0.5, 0.3, 0.2), projection_weight=1.0,
        projection_delta=0.02, pixel_delta=0.02,
    )
    contour_loss = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)

    all_results = {}
    for cond_name, blockers_fn in [("no_blocking", None), ("blocking", _blockers_fn)]:
        all_results[cond_name] = _run_condition(
            cond_name, blockers_fn, train_s, val_s, test_s, real_scenario, real_hg, real_hel_idx,
            pred_scenario, pred_hg, pred_hel_idx, target_index, aim_point, hel_dist_m, device,
            extractor, projection_loss, contour_loss, args.steps, args.lr, args.eval_every,
        )

    variant_suffix = "" if args.predicted_surface == "ideal" else "_deflectometry"
    out_dir = args.output_dir or (
        _src.parents[0] / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / f"{hid}_joint_fit_blocking{variant_suffix}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "joint_fit_blocking_results.json").write_text(json.dumps({
        "heliostat_id": hid, "hel_dist_m": hel_dist_m, "predicted_surface": args.predicted_surface,
        "seed": args.seed, "steps": args.steps, "blockers": blocker_names,
        "conditions": all_results,
    }, indent=2))
    print(f"\nWrote {out_dir / 'joint_fit_blocking_results.json'}")

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))

    ax = axes[0]
    x = np.arange(len(METHODS))
    width = 0.32
    for i, (cond_name, hatch) in enumerate([("no_blocking", None), ("blocking", "///")]):
        errs = [all_results[cond_name]["results"][k]["test_err_mrad"] for k in METHODS]
        bars = ax.bar(x + (i - 0.5) * width, errs, width=width, color=[COLORS[k] for k in METHODS],
                       alpha=0.85, edgecolor="k", hatch=hatch,
                       label="no blocking" if cond_name == "no_blocking" else "realistic blocking")
        for xi, v in zip(x + (i - 0.5) * width, errs):
            ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(METHODS)
    ax.set_ylabel("TEST-set error [mrad]\n(shared offset fit on TRAIN, held-out TEST)")
    ax.set_title("Held-out accuracy of the fixed offset:\nwithout vs. with realistic blocking in the GT")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=9)

    ax = axes[1]
    for kind in METHODS:
        curve = all_results["blocking"]["results"][kind]["curve"]
        steps_ = [c["step"] for c in curve]
        errs_ = [c["shared_offset_err_mrad"] for c in curve]
        ax.plot(steps_, errs_, "-o", ms=3.5, color=COLORS[kind], label=kind, alpha=0.6)
        best_step = all_results["blocking"]["results"][kind]["best_step"]
        best_err = next(c["shared_offset_err_mrad"] for c in curve if c["step"] == best_step)
        ax.scatter([best_step], [best_err], marker="*", s=220, color=COLORS[kind], edgecolor="k", linewidths=1.0, zorder=6)
    ax.set_xlabel("optimization step")
    ax.set_ylabel("shared-offset distance from true axis [mrad]")
    ax.set_title("Convergence under REALISTIC blocking\n(star = lowest-VAL-loss checkpoint = the one used)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    blk = all_results["blocking"]
    bf_note = (f"blocking test-set severity: mean={blk['test_blocked_frac_mean']*100:.1f}%, "
               f"max={blk['test_blocked_frac_max']*100:.1f}%" if blk["test_blocked_frac_mean"] is not None else "")
    fig.suptitle(f"{hid}: does REALISTIC blocking break the single-shared-offset assumption?\n"
                 f"(predicted surface: {args.predicted_surface}, blockers: {', '.join(blocker_names)})  {bf_note}",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    plot_path = out_dir / "joint_fit_blocking_comparison.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
