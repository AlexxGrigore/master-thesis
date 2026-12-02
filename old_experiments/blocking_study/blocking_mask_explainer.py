"""Worked example: how would an image-based blocking mask actually be built
and used, for one real BA72 sample with substantial blocking (~31%).

Shows, step by step:
  1. PREDICTED flux -- the model's current best guess (ideal template, never
     models blocking, aimed at the true point). This is all the model has to
     compare against at training time.
  2. MEASURED flux -- what's actually observed (real surface, WITH the
     realistic mixed-pose blocking from pose_diversity_blocking_sweep.py).
  3. The residual (predicted - measured, positive part only = "missing
     mass"), thresholded and reduced to its single largest connected patch
     -- the detected mask.
  4. What doing something about it looks like: NAIVE centroid (from the raw
     measured flux, biased by the missing chunk) vs. a REPAIRED centroid
     (masked pixels filled in with the predicted flux's own values before
     computing center of mass) vs. the TRUE aim point.

Usage
-----
    python blocking_mask_explainer.py BA72 --sample-id 0098
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import identify_blockers, load_train_sun_positions  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402
from aim_recovery_loss_comparison import (  # noqa: E402
    _load_scenario, _measured_flux, _predicted_flux, IDEAL_SCENARIOS_DIR, REAL_SCENARIOS_DIR, TARGET_NAME,
)
from pose_diversity_blocking_sweep import NEIGHBOURHOODS_DIR, _classify_front_row  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--sample-id", default="0098")
    parser.add_argument("--predicted-surface", choices=["ideal", "deflectometry"], default="ideal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=500)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.WARNING)

    device = torch.device("cpu")
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=args.surface_points)

    real_scenario, real_hg, hel_dist_m, real_hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=NEIGHBOURHOODS_DIR / hid / "scenario.h5"
    )
    pred_path = (IDEAL_SCENARIOS_DIR / hid / "scenario_ideal.h5" if args.predicted_surface == "ideal"
                 else REAL_SCENARIOS_DIR / hid / "scenario.h5")
    pred_scenario, pred_hg, _, pred_hel_idx = _load_scenario(hid, cfg, device, scenario_path=pred_path)
    real_scenario.set_number_of_rays(args.rays)
    pred_scenario.set_number_of_rays(args.rays)
    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(real_scenario, args.rays, sunshape_std_mrad, device)
    apply_sunshape(pred_scenario, args.rays, sunshape_std_mrad, device)

    target_index = real_scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = real_scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    other_targets = [i for name, i in real_scenario.solar_tower.target_name_to_index.items() if i != target_index]

    all_samples = load_train_sun_positions()
    sample = next(s for s in all_samples if s["sample_id"] == args.sample_id)
    sun = torch.tensor(sample["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

    # Reproduce the exact mixed-pose blocker assignment used by pose_diversity_blocking_sweep.py.
    noon = max(all_samples, key=lambda s: s["sun_elevation_deg"])
    noon_sun = torch.tensor(noon["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    blocker_rows = identify_blockers(real_scenario, real_hg, real_hel_idx, noon_sun, target_index, aim_point, device)
    blocker_names = [str(real_hg.names[r]) for r in blocker_rows]
    front_row, _, _ = _classify_front_row(hid, blocker_names)

    rng = np.random.default_rng(args.seed)
    pose_choice = {}
    for row, name in zip(blocker_rows, blocker_names):
        if front_row[name]:
            pose_choice[row] = "horizontal"
        else:
            options = [target_index] + other_targets
            pose_choice[row] = options[rng.integers(len(options))]

    from blocking_utils import blocker_rotation_for_sun, manually_rotated_surfaces
    by_target = {}
    for t in set(v for v in pose_choice.values() if v != "horizontal"):
        by_target[t] = aimed_neighbour_surfaces(real_hg, real_scenario, sun, target_index, device, target_index_override=t)
    horiz_rotation = blocker_rotation_for_sun(sun, 1.0)
    blocking_surfaces = torch.stack([
        manually_rotated_surfaces(real_hg, row, horiz_rotation).to(device) if pose_choice[row] == "horizontal"
        else by_target[pose_choice[row]][row]
        for row in blocker_rows
    ], dim=0)

    measured_flux, bitmap_res = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device, blocking_surfaces=blocking_surfaces)
    predicted_flux, _ = _predicted_flux(pred_scenario, pred_hg, pred_hel_idx, sun, target_index, aim_point, device)

    meas = measured_flux[0].detach().numpy()
    pred = predicted_flux[0].detach().numpy()
    pred = pred / pred.sum() * meas.sum() if meas.sum() > 0 else pred  # match total mass for a fair residual (blocking removes mass, shape-mismatch shouldn't dominate the scale)
    residual = np.clip(pred - meas, 0, None)

    thresh = 0.12 * pred.max()
    candidate = residual > thresh
    labeled, n = ndimage.label(candidate)
    if n > 0:
        sizes = ndimage.sum(candidate, labeled, range(1, n + 1))
        biggest = np.argmax(sizes) + 1
        mask = labeled == biggest
    else:
        mask = np.zeros_like(candidate)

    def _centroid_of(flux_img):
        bc = get_center_of_mass(bitmaps=torch.tensor(flux_img).unsqueeze(0), device=device)
        cent = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=bc, bitmap_resolution=bitmap_res, solar_tower=real_scenario.solar_tower,
            target_area_indices=torch.tensor([target_index], device=device), device=device,
        )[0, :3]
        return cent

    def _err_mrad(cent):
        return float(torch.norm(cent - aim_point[:3]) / hel_dist_m * 1000.0)

    naive_cent = _centroid_of(meas)
    repaired = meas.copy()
    repaired[mask] = pred[mask]
    repaired_cent = _centroid_of(repaired)

    naive_err = _err_mrad(naive_cent)
    repaired_err = _err_mrad(repaired_cent)

    print(f"blocked mass fraction removed: {1 - meas.sum() / predicted_flux[0].sum().item():.3f} (raw, unnormalized predicted)")
    print(f"naive centroid error:    {naive_err:.4f} mrad")
    print(f"repaired centroid error: {repaired_err:.4f} mrad")

    width, height = target_plate_dimensions(real_scenario, target_index)
    extent = [0, width, 0, height]

    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.4))

    def _show(ax, img, title, cmap="inferno"):
        ax.imshow(img, cmap=cmap, origin="upper", extent=extent)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("east [m]"); ax.set_ylabel("up [m]")

    surf_note = "ideal template" if args.predicted_surface == "ideal" else "SAME real surface as GT"
    _show(axes[0, 0], pred, f"1. PREDICTED flux\n(model's current guess, {surf_note}, no blocking)")
    _show(axes[0, 1], meas, "2. MEASURED flux\n(real surface + realistic blocking, ~31% blocked)")

    ax = axes[0, 2]
    ax.imshow(residual, cmap="inferno", origin="upper", extent=extent)
    ax.contour(mask.astype(float), levels=[0.5], colors="cyan", linewidths=2, origin="upper", extent=extent)
    ax.set_title("3. residual (predicted - measured)\ncyan = detected mask (largest missing-mass patch)")
    ax.set_xlabel("east [m]"); ax.set_ylabel("up [m]")

    ax = axes[1, 0]
    ax.imshow(meas, cmap="inferno", origin="upper", extent=extent)
    ax.contour(mask.astype(float), levels=[0.5], colors="cyan", linewidths=2, origin="upper", extent=extent)
    ax.set_title("measured flux with mask overlaid")
    ax.set_xlabel("east [m]"); ax.set_ylabel("up [m]")

    ax = axes[1, 1]
    ax.imshow(repaired, cmap="inferno", origin="upper", extent=extent)
    ax.set_title("4. REPAIRED flux\n(masked region filled with predicted's own values)")
    ax.set_xlabel("east [m]"); ax.set_ylabel("up [m]")

    ax = axes[1, 2]
    methods = ["naive\n(raw measured)", "repaired\n(mask + fill)"]
    errs = [naive_err, repaired_err]
    bars = ax.bar(methods, errs, color=["#c44e52", "#55a868"], edgecolor="k", alpha=0.85, width=0.5)
    for xi, v in zip(range(2), errs):
        ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("centroid error vs. true aim point [mrad]")
    ax.set_title("5. does the repair help?")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle(f"{hid}, sample {args.sample_id}: detecting and repairing a blocking-induced gap in the flux\n"
                 f"(predicted surface: {args.predicted_surface})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "pose_diversity_blocking" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.predicted_surface == "ideal" else "_deflectometry"
    out_path = out_dir / f"blocking_mask_explainer_{args.sample_id}{suffix}.png"
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
