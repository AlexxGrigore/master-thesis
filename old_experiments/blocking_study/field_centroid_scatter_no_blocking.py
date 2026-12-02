"""Field-wide version of `be25_centroid_scatter_no_blocking.py`.

For every locally available heliostat with a real deflectometry-fitted
surface (`scenarios/one_heliostat_scenarios/<ID>/scenario.h5`, 69 heliostats
as of this run -- NOT the ~372/376 figure from PAINT's global availability
flag, most of which is not downloaded locally, see this project's earlier
63-heliostat clarification), measure the same "centroid vs. true aim point"
gap, no blocking, each heliostat's own calibrated sunshape (auto-run via
`sunshape_ideal_aim_calibration_generic.py` if missing). Unlike the
single-heliostat script this only needs the MEAN offset per heliostat (not
the full 99-sample distribution), so it uses a reduced, evenly
azimuth-spaced subset of sun positions to keep the field-wide cost bounded.

Output: one point per heliostat (its mean east/up centroid offset from its
own true aim point) on the same style of plot as the single-heliostat
"centroid position relative to true aim point" figure.

Usage
-----
    python field_centroid_scatter_no_blocking.py
    python field_centroid_scatter_no_blocking.py --n-samples 15 --heliostat-ids AA23,AA24
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import subprocess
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
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from train import _load_scenario, _one_hot_active  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape, calibrated_sunshape_std_mrad,
)

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
SCENARIOS_DIR = _ROOT / "scenarios" / "one_heliostat_scenarios"
TARGET_NAME = "solar_tower_juelich_lower"
CALIB_SCRIPT = _here / "sunshape_ideal_aim_calibration_generic.py"


def _ensure_calibration(heliostat_id: str) -> float | None:
    """Return the calibrated sunshape std, running the calibration if it doesn't exist yet.

    Heliostats outside the original 63-heliostat "deflectometry" benchmark
    split (+AA39) have no `one_heliostat_scenarios/<ID>/scenario.h5`, so the
    calibration script's default scenario path would fail. For those, fall
    back to that heliostat's own neighbourhood scenario (real deflectometry
    surface either way) and the whole-field "balanced" benchmark split (real
    calibration flux for ~1315 heliostats, already downloaded locally) --
    already-cached calibrations for the original set are read straight from
    disk above and never recomputed, so this never changes their values.
    """
    std = calibrated_sunshape_std_mrad(heliostat_id)
    if std is not None:
        return std
    log.info(f"{heliostat_id}: no calibration on disk, running it now")
    args = [sys.executable, str(CALIB_SCRIPT), heliostat_id]
    if not (SCENARIOS_DIR / heliostat_id / "scenario.h5").exists():
        neighbourhood_scenario = _ROOT / "scenarios" / "neighbourhoods" / heliostat_id / "scenario.h5"
        args += [
            "--scenario-path", str(neighbourhood_scenario),
            "--benchmark-name", "benchmark_split-balanced_train-50_validation-10",
        ]
    result = subprocess.run(args, cwd=str(_here), capture_output=True, text=True)
    if result.returncode != 0:
        log.warning(f"{heliostat_id}: calibration failed, using ARTIST default. stderr tail:\n"
                    + "\n".join(result.stderr.splitlines()[-15:]))
        return None
    return calibrated_sunshape_std_mrad(heliostat_id)


def _trace_offset(scenario, hg, hel_idx, sun, target_index, aim_point, aim_enu, hel_dist_m, device):
    n_hel = hg.number_of_heliostats
    mask = _one_hot_active(hel_idx, 1, n_hel, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun.view(1, 4),
            active_heliostats_mask=mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=7,
        )
        flux, _, _, _ = ray_tracer.trace_rays(
            incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
            target_area_indices=torch.tensor([target_index], device=device), device=device,
        )
    if float(flux.sum().item()) <= 0.0:
        return None
    bc = get_center_of_mass(bitmaps=flux, device=device)
    cent = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=ray_tracer.bitmap_resolution,
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([target_index], device=device),
        device=device,
    )[0, :3].cpu().numpy()
    east_mrad = float((cent[0] - aim_enu[0]) / hel_dist_m * 1000.0)
    up_mrad = float((cent[2] - aim_enu[2]) / hel_dist_m * 1000.0)
    dist_mrad = float(np.linalg.norm(cent - aim_enu) / hel_dist_m * 1000.0)
    return east_mrad, up_mrad, dist_mrad


def process_heliostat(heliostat_id: str, sun_samples: list[dict], surface_points: int, rays: int,
                       device: torch.device) -> dict | None:
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=surface_points)
    scenario_path = SCENARIOS_DIR / heliostat_id / "scenario.h5"
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(heliostat_id, cfg, device, scenario_path=scenario_path)
    scenario.set_number_of_rays(rays)

    if TARGET_NAME not in scenario.solar_tower.target_name_to_index:
        log.warning(f"{heliostat_id}: target '{TARGET_NAME}' not present, skipping")
        return None
    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    aim_enu = aim_point[:3].detach().cpu().numpy()

    sunshape_std_mrad = _ensure_calibration(heliostat_id)
    used_default = sunshape_std_mrad is None
    if used_default:
        sunshape_std_mrad = ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(scenario, rays, sunshape_std_mrad, device)

    east_vals, up_vals, dist_vals = [], [], []
    for s in sun_samples:
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        out = _trace_offset(scenario, hg, hel_idx, sun, target_index, aim_point, aim_enu, hel_dist_m, device)
        if out is None:
            continue
        east_vals.append(out[0])
        up_vals.append(out[1])
        dist_vals.append(out[2])

    if len(east_vals) < 3:
        log.warning(f"{heliostat_id}: only {len(east_vals)}/{len(sun_samples)} samples reachable, skipping")
        return None

    return {
        "heliostat_id": heliostat_id,
        "hel_dist_m": hel_dist_m,
        "sunshape_std_mrad": sunshape_std_mrad,
        "sunshape_is_default": used_default,
        "n_valid": len(east_vals),
        "n_total": len(sun_samples),
        "mean_east_offset_mrad": float(np.mean(east_vals)),
        "mean_up_offset_mrad": float(np.mean(up_vals)),
        "mean_aim_error_mrad": float(np.mean(dist_vals)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-points", type=int, default=50)
    parser.add_argument("--rays", type=int, default=50)
    parser.add_argument("--n-samples", type=int, default=15,
                         help="Evenly azimuth-spaced sun positions per heliostat (of the 99 available).")
    parser.add_argument("--heliostat-ids", default=None,
                         help="Comma-separated subset; default is every heliostat under scenarios/one_heliostat_scenarios/.")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.heliostat_ids:
        heliostat_ids = [h.strip() for h in args.heliostat_ids.split(",")]
    else:
        heliostat_ids = sorted(p.name for p in SCENARIOS_DIR.iterdir() if p.is_dir())
    log.info(f"{len(heliostat_ids)} heliostats to process")

    all_samples = load_train_sun_positions()
    idx = np.linspace(0, len(all_samples) - 1, args.n_samples).round().astype(int)
    idx = sorted(set(idx.tolist()))
    sun_samples = [all_samples[i] for i in idx]
    log.info(f"using {len(sun_samples)} sun positions per heliostat")

    device = torch.device("cpu")
    results = []
    for i, hid in enumerate(heliostat_ids):
        try:
            r = process_heliostat(hid, sun_samples, args.surface_points, args.rays, device)
        except Exception as exc:  # noqa: BLE001
            log.warning(f"{hid}: failed ({exc!r}), skipping")
            r = None
        if r is not None:
            results.append(r)
            print(f"[{i + 1}/{len(heliostat_ids)}] {hid}  n={r['n_valid']}/{r['n_total']}  "
                  f"sunshape={r['sunshape_std_mrad']:.2f} mrad{' (default)' if r['sunshape_is_default'] else ''}  "
                  f"mean_dist={r['mean_aim_error_mrad']:.4f} mrad  "
                  f"east={r['mean_east_offset_mrad']:+.4f}  up={r['mean_up_offset_mrad']:+.4f}")
        else:
            print(f"[{i + 1}/{len(heliostat_ids)}] {hid}  SKIPPED")

    out_dir = args.output_dir or (_ROOT / "outputs" / "new_mapping_function" / "centroid_scatter" / "field_wide")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "field_centroid_scatter.json").write_text(json.dumps({
        "n_heliostats_processed": len(results),
        "n_heliostats_attempted": len(heliostat_ids),
        "n_samples_per_heliostat": len(sun_samples),
        "results": results,
    }, indent=2))

    # ---------------------------------------------------------------- plot
    east = np.array([r["mean_east_offset_mrad"] for r in results])
    up = np.array([r["mean_up_offset_mrad"] for r in results])
    dist = np.array([r["mean_aim_error_mrad"] for r in results])
    hel_dist = np.array([r["hel_dist_m"] for r in results])

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.6, 7.8))
    lim = float(np.max(np.abs(np.concatenate([east, up]))) * 1.2)
    sc = ax.scatter(east, up, c=dist, cmap="viridis", s=36, edgecolor="k", linewidths=0.4, zorder=3)
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    ax.axvline(0, color="0.6", lw=0.8, zorder=1)
    ax.scatter([0], [0], marker="+", s=240, color="black", linewidths=2.2, zorder=5, label="true aim point (0, 0)")
    ax.scatter([east.mean()], [up.mean()], marker="D", s=130, color="red", edgecolor="k", linewidths=1.0, zorder=4,
               label=f"field mean ({east.mean():+.4f}, {up.mean():+.4f}) mrad")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("east offset [mrad]  (west <- 0 -> east)")
    ax.set_ylabel("up offset [mrad]  (down <- 0 -> up)")
    ax.set_title(f"Mean centroid position relative to the true aim point ({len(results)} heliostats)")
    ax.legend(fontsize=9, loc="upper left")
    fig.colorbar(sc, ax=ax, label="mean distance from true aim [mrad]", fraction=0.046, pad=0.04)
    ax.grid(alpha=0.25)
    median_dist_m = float(np.median(hel_dist))
    cm_per_0p1_mrad = 0.1e-3 * median_dist_m * 100.0
    ax.annotate(
        f"per-heliostat mean distance: median {np.median(dist):.4f}, max {dist.max():.4f} mrad\n"
        f"0.1 mrad ≈ {cm_per_0p1_mrad:.2f} cm at the target (median heliostat-to-target distance {median_dist_m:.0f} m)",
        xy=(0.02, -0.11), xycoords="axes fraction", ha="left", va="top", fontsize=9, color="#555555",
    )
    fig.suptitle(
        "Field-wide: how much does the centroid scatter around the true reflection axis? (no blocking)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    plot_path = out_dir / "field_centroid_scatter.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\n{len(results)}/{len(heliostat_ids)} heliostats processed")
    print(f"Field mean centroid offset: east {east.mean():+.4f} mrad, up {up.mean():+.4f} mrad")
    print(f"Per-heliostat mean distance from true aim: median {np.median(dist):.4f}, "
          f"mean {dist.mean():.4f}, max {dist.max():.4f} mrad")
    print(f"Wrote {plot_path}")
    print(f"Wrote {out_dir / 'field_centroid_scatter.json'}")


if __name__ == "__main__":
    main()
