"""FAIR three-way loss comparison: centroid, projection, and contour ALL
recovered via the SAME gradient-optimization loop (not centroid's usual
closed-form shortcut) -- see the "fair vs. practical" discussion this
generalizes. Run once with the predicted branch as an ideal/flat template,
once with the predicted branch as the SAME real deflectometry surface as GT
(perfect digital twin), to see whether the ranking changes.

Usage
-----
    python aim_recovery_fair_comparison.py AA24
    python aim_recovery_fair_comparison.py AA24 --n-samples 99 --steps 60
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
    _load_scenario, _measured_flux, _optimize_delta, IDEAL_SCENARIOS_DIR, REAL_SCENARIOS_DIR, TARGET_NAME,
)

log = logging.getLogger(__name__)

METHODS = [("centroid", "#c44e52", "o"), ("projection", "#4c72b0", "^"), ("contour", "#55a868", "s")]


def run_variant(hid, real_scenario, real_hg, real_hel_idx, pred_scenario, pred_hg, pred_hel_idx,
                 target_index, aim_point, hel_dist_m, device, samples, steps, lr):
    projection_loss = MultiScaleProjectionLoss(
        scales=(16, 32, 64), scale_weights=(0.5, 0.3, 0.2), projection_weight=1.0,
        projection_delta=0.02, pixel_delta=0.02,
    )
    extractor = ContourExtractor()
    contour_loss = WortbergContourLoss(extractor, weight_coarse=1e-4, weight_gravity=0.3)

    records = []
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        measured_flux, bitmap_res = _measured_flux(real_scenario, real_hg, real_hel_idx, sun, target_index, aim_point, device)
        if float(measured_flux.sum()) <= 0.0:
            print(f"  [{i + 1}/{len(samples)}] {s['sample_id']}  UNREACHABLE -- excluded")
            continue

        gt = build_contour_ground_truth(
            measured_flux, extractor, bitmap_res, pred_scenario.solar_tower,
            torch.tensor([target_index], device=device), device,
        )
        cen_delta, _ = _optimize_delta(
            None, "centroid", pred_scenario, pred_hg, pred_hel_idx, sun, target_index,
            aim_point, measured_flux, bitmap_res, device, steps, lr,
        )
        proj_delta, _ = _optimize_delta(
            projection_loss, "projection", pred_scenario, pred_hg, pred_hel_idx, sun, target_index,
            aim_point, measured_flux, bitmap_res, device, steps, lr,
        )
        cont_delta, _ = _optimize_delta(
            contour_loss, "contour", pred_scenario, pred_hg, pred_hel_idx, sun, target_index,
            aim_point, measured_flux, bitmap_res, device, steps, lr,
            gt_contours=gt.contours, gt_distance_maps=gt.distance_maps, gt_com_enu=gt.com_enu,
        )

        def _mrad(delta):
            return float(np.linalg.norm(delta) / hel_dist_m * 1000.0)

        def _mrad_xy(delta):
            return [float(delta[0] / hel_dist_m * 1000.0), float(delta[1] / hel_dist_m * 1000.0)]

        rec = {
            "sample_id": s["sample_id"], "sun_azimuth_deg": s["sun_azimuth_deg"],
            "sun_elevation_deg": s["sun_elevation_deg"],
            "centroid_err_mrad": _mrad(cen_delta), "centroid_east_up_mrad": _mrad_xy(cen_delta),
            "projection_err_mrad": _mrad(proj_delta), "projection_east_up_mrad": _mrad_xy(proj_delta),
            "contour_err_mrad": _mrad(cont_delta), "contour_east_up_mrad": _mrad_xy(cont_delta),
        }
        records.append(rec)
        print(f"  [{i + 1}/{len(samples)}] {s['sample_id']}  centroid={rec['centroid_err_mrad']:.4f}  "
              f"projection={rec['projection_err_mrad']:.4f}  contour={rec['contour_err_mrad']:.4f} mrad")
    return records


def _plot(hid, records, title, out_path):
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    positions = np.arange(len(METHODS))
    errs = {m: np.array([r[f"{m}_err_mrad"] for r in records]) for m, _, _ in METHODS}
    box_data = [errs[m] for m, _, _ in METHODS]
    bp = ax.boxplot(box_data, positions=positions, widths=0.32, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.4), whiskerprops=dict(color="0.3"),
                     capprops=dict(color="0.3"), zorder=3)
    for patch, (m, color, _marker) in zip(bp["boxes"], METHODS):
        patch.set_facecolor(color); patch.set_alpha(0.35); patch.set_edgecolor(color)
    for m, color, marker in METHODS:
        x = positions[[mm[0] for mm in METHODS].index(m)]
        ax.scatter(np.full(len(errs[m]), x), errs[m], color=color, marker=marker, s=32, alpha=0.75,
                   edgecolor="k", linewidths=0.4, zorder=4)
        ax.scatter([x], [errs[m].mean()], color=color, marker="D", s=150, edgecolor="k", linewidths=1.3,
                   zorder=6, label=f"{m} mean")
    ax.set_xticks(positions); ax.set_xticklabels(["centroid\n(gradient-optimized)", "projection", "contour"])
    ax.set_xlim(-0.6, len(METHODS) - 0.4)
    ax.set_ylabel("reflection-axis error [mrad]  (distance from TRUE reflection axis)")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25, axis="y")
    means = ", ".join(f"{m}={errs[m].mean():.4f}" for m, _, _ in METHODS)
    ax.annotate(f"means (mrad): {means}  ({len(records)} samples)", xy=(0.02, -0.12),
                xycoords="axes fraction", fontsize=8.5, color="#555555")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--n-samples", type=int, default=99)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=20)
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
    ideal_scenario, ideal_hg, _, ideal_hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=IDEAL_SCENARIOS_DIR / hid / "scenario_ideal.h5"
    )
    real_scenario2, real_hg2, _, real_hel_idx2 = _load_scenario(
        hid, cfg, device, scenario_path=REAL_SCENARIOS_DIR / hid / "scenario.h5"
    )
    for sc in (real_scenario, ideal_scenario, real_scenario2):
        sc.set_number_of_rays(args.rays)
    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    for sc in (real_scenario, ideal_scenario, real_scenario2):
        apply_sunshape(sc, args.rays, sunshape_std_mrad, device)

    target_index = real_scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = real_scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]

    all_samples = load_train_sun_positions()
    if args.n_samples >= len(all_samples):
        samples = all_samples
    else:
        idx = np.linspace(0, len(all_samples) - 1, args.n_samples).round().astype(int)
        samples = [all_samples[i] for i in sorted(set(idx.tolist()))]

    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {hid}: FAIR comparison, WITHOUT deflectometry (predicted = ideal template) ===")
    ideal_records = run_variant(
        hid, real_scenario, real_hg, real_hel_idx, ideal_scenario, ideal_hg, ideal_hel_idx,
        target_index, aim_point, hel_dist_m, device, samples, args.steps, args.lr,
    )
    _plot(hid, ideal_records,
          f"{hid}: FAIR comparison (predicted = ideal template)\nall three via the SAME gradient-optimization loop",
          out_dir / "aim_recovery_fair_comparison_ideal.png")

    print(f"\n=== {hid}: FAIR comparison, WITH deflectometry (predicted = SAME real surface as GT) ===")
    defl_records = run_variant(
        hid, real_scenario, real_hg, real_hel_idx, real_scenario2, real_hg2, real_hel_idx2,
        target_index, aim_point, hel_dist_m, device, samples, args.steps, args.lr,
    )
    _plot(hid, defl_records,
          f"{hid}: FAIR comparison (predicted = SAME real deflectometry surface as GT)\n"
          f"all three via the SAME gradient-optimization loop",
          out_dir / "aim_recovery_fair_comparison_deflectometry.png")

    (out_dir / "fair_comparison.json").write_text(json.dumps({
        "heliostat_id": hid, "hel_dist_m": hel_dist_m, "n_samples": len(samples),
        "ideal": ideal_records, "deflectometry": defl_records,
    }, indent=2))
    print(f"Wrote {out_dir / 'fair_comparison.json'}")


if __name__ == "__main__":
    main()
