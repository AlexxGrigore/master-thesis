"""How much does blocking severity change under a more realistic MIX of
neighbour poses, instead of assuming every neighbour aims at the same
target as the studied heliostat (the assumption every earlier blocking
script in this study used)?

Real neighbours can plausibly be in one of several states at any given
moment: horizontal/stowed, aimed at the SAME target as the studied
heliostat, or aimed at a DIFFERENT target (the field has 3 target areas
total, so 2 "different" options). This script:

  1. Picks the heliostat with the most identified real blockers in the
     field (from the existing field-wide blocking-ceiling sweep) -- AM56,
     7 blockers.
  2. Classifies each blocker as FRONT ROW (no other candidate blocker sits
     within ~15 deg of its own direction from AM56 AND closer) or not,
     using real field positions. A non-front-row blocker is assumed to
     always be actively pointed somewhere (never stowed) -- only front-row
     blockers are allowed to draw "horizontal".
  3. Draws ONE random pose per blocker (seeded, fixed for the whole run):
     front-row -> uniform over {horizontal, same-target, other-target-A,
     other-target-B}; non-front-row -> uniform over the 3 pointing options.
  4. Compares blocking-induced centroid shift across 50 TRAIN sun samples
     under this mixed-pose condition against the baseline "everyone aims
     at my target" condition used everywhere else in this study.

Usage
-----
    python pose_diversity_blocking_sweep.py AM56
    python pose_diversity_blocking_sweep.py AM56 --seed 1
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
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_for_sun, manually_rotated_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402
from validate_blocking_flux import identify_blockers, load_train_sun_positions  # noqa: E402
from train import _load_scenario  # noqa: E402
from field_centroid_scatter_no_blocking import _ensure_calibration  # noqa: E402
from be25_centroid_scatter_no_blocking import ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape  # noqa: E402

log = logging.getLogger(__name__)

_ROOT = _here.parents[2]
NEIGHBOURHOODS_DIR = _ROOT / "scenarios" / "neighbourhoods"
TARGET_NAME = "solar_tower_juelich_lower"
FRONT_ROW_ANGLE_DEG = 15.0


def _blocker_positions_enu(hid: str, blocker_names: list[str]) -> dict:
    """ENU positions (relative to `hid`) of just the identified blockers."""
    props_dir = _ROOT / "datasets" / "paint" / "heliostats"

    def get_pos(h):
        f = props_dir / h / "Properties" / f"{h}-heliostat-properties.json"
        return json.loads(f.read_text())["heliostat_position"]

    lat0, lon0, _ = get_pos(hid)
    out = {}
    for h in blocker_names:
        lat, lon, _elev = get_pos(h)
        north = (lat - lat0) * 111320.0
        east = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
        out[h] = np.array([east, north])
    return out


def _classify_front_row(hid: str, blocker_names: list[str], angle_tol_deg: float = 20.0) -> dict:
    """A blocker is FRONT ROW iff no other, CLOSER identified blocker sits
    within angle_tol_deg of its own direction from the studied heliostat --
    i.e. nothing else stands roughly in the same line of sight, closer in.
    Validated against manual field-view corrections across AM56/BA72/BA73/
    BE59/BC60 (2026-09-18): a fixed angular threshold among the identified
    blockers reproduces every correction with no conflicts, unlike a
    perpendicular-distance-to-segment test (which couldn't consistently
    separate AM56's AL55, correctly front-row, from BA72's AZ70/BA73's AZ71,
    correctly not -- nearly identical perpendicular distances, very
    different angular separation from the closer blocker)."""
    pos = _blocker_positions_enu(hid, blocker_names)
    dist = {b: float(np.linalg.norm(pos[b])) for b in blocker_names}
    angle = {b: float(np.degrees(np.arctan2(pos[b][1], pos[b][0]))) for b in blocker_names}

    front_row = {}
    for bi in blocker_names:
        shadowed = False
        for bj in blocker_names:
            if bj == bi or dist[bj] >= dist[bi]:
                continue
            diff = abs(angle[bi] - angle[bj]) % 360.0
            diff = min(diff, 360.0 - diff)
            if diff < angle_tol_deg:
                shadowed = True
                break
        front_row[bi] = not shadowed
    return front_row, dist, angle


def _trace(scenario, hg, hel_idx, sun, target_index, aim_point, surfaces, device, seed=7):
    n_hel = hg.number_of_heliostats
    mask = one_hot_mask(hel_idx, 1, n_hel, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun.view(1, 4),
            active_heliostats_mask=mask, device=device,
        )
        ray_tracer = HeliostatRayTracer(
            scenario=scenario, heliostat_group=hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=seed,
        )
        if surfaces is not None:
            ray_tracer.blocking_active = True
            ray_tracer.blocking_heliostat_surfaces_active = surfaces.to(device)
            with exact_blocking():
                flux, _, _, bf = ray_tracer.trace_rays(
                    incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
                    target_area_indices=torch.tensor([target_index], device=device), device=device,
                )
        else:
            flux, _, _, bf = ray_tracer.trace_rays(
                incident_ray_directions=sun.view(1, 4), active_heliostats_mask=mask,
                target_area_indices=torch.tensor([target_index], device=device), device=device,
            )
    if float(flux.sum().item()) <= 0.0:
        return None, None, None
    bitmap_res = ray_tracer.bitmap_resolution
    bc = get_center_of_mass(bitmaps=flux, device=device)
    cent = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bc, bitmap_resolution=bitmap_res,
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([target_index], device=device),
        device=device,
    )[0]
    return float(1.0 - bf.item()), cent[:3].cpu().numpy(), bitmap_res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("heliostat_id")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--surface-points", type=int, default=25)
    parser.add_argument("--rays", type=int, default=8)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    hid = args.heliostat_id

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    device = torch.device("cpu")
    cfg = SimpleNamespace(SURFACE_POINTS_PER_FACET=args.surface_points)
    scenario_path = NEIGHBOURHOODS_DIR / hid / "scenario.h5"
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(hid, cfg, device, scenario_path=scenario_path)
    scenario.set_number_of_rays(args.rays)

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    aim_point = scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([target_index], device=device), device=device
    )[0]
    other_targets = [i for name, i in scenario.solar_tower.target_name_to_index.items() if i != target_index]
    log.info(f"target_index={target_index}, other_targets={other_targets}")

    sunshape_std_mrad = _ensure_calibration(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD
    apply_sunshape(scenario, args.rays, sunshape_std_mrad, device)

    all_samples = load_train_sun_positions()
    idx = np.linspace(0, len(all_samples) - 1, args.n_samples).round().astype(int)
    samples = [all_samples[i] for i in sorted(set(idx.tolist()))]
    log.info(f"{hid}: using {len(samples)}/{len(all_samples)} sun samples")

    noon = max(samples, key=lambda s: s["sun_elevation_deg"])
    noon_sun = torch.tensor(noon["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    blocker_rows = identify_blockers(scenario, hg, hel_idx, noon_sun, target_index, aim_point, device)
    blocker_names = [str(hg.names[r]) for r in blocker_rows]
    log.info(f"{hid}: {len(blocker_names)} real blockers: {blocker_names}")
    if not blocker_rows:
        raise RuntimeError(f"{hid}: no real blockers -- pick a different heliostat")

    front_row, dist, angle = _classify_front_row(hid, blocker_names)
    for b in blocker_names:
        log.info(f"  {b}: dist={dist[b]:.2f}m angle={angle[b]:.1f}deg front_row={front_row[b]}")

    rng = np.random.default_rng(args.seed)
    pose_names = {}
    pose_choice = {}  # row -> "horizontal" | target_index int
    for row, name in zip(blocker_rows, blocker_names):
        if front_row[name]:
            choice = "horizontal"  # front row: nothing between it and the studied heliostat -> always stowed
        else:
            options = [target_index] + other_targets  # not front row: always actively pointing somewhere
            choice = options[rng.integers(len(options))]
        pose_choice[row] = choice
        pose_names[name] = "horizontal" if choice == "horizontal" else f"target_{choice}"
    log.info(f"{hid}: assigned poses: {pose_names}")

    def _mixed_surfaces(sun):
        by_target = {}
        for t in set(v for v in pose_choice.values() if v != "horizontal"):
            by_target[t] = aimed_neighbour_surfaces(hg, scenario, sun, target_index, device, target_index_override=t)
        horiz_rotation = blocker_rotation_for_sun(sun, 1.0)
        rows_out = []
        for row in blocker_rows:
            choice = pose_choice[row]
            if choice == "horizontal":
                rows_out.append(manually_rotated_surfaces(hg, row, horiz_rotation).to(device))
            else:
                rows_out.append(by_target[choice][row])
        return torch.stack(rows_out, dim=0)

    def _baseline_surfaces(sun):
        full = aimed_neighbour_surfaces(hg, scenario, sun, target_index, device)
        return full[blocker_rows]

    records = []
    for i, s in enumerate(samples):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

        ref_blocked, ref_centroid, _ = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, None, device)
        base_surfaces = _baseline_surfaces(sun)
        base_blocked, base_centroid, _ = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, base_surfaces, device)
        mixed_surfaces = _mixed_surfaces(sun)
        mixed_blocked, mixed_centroid, _ = _trace(scenario, hg, hel_idx, sun, target_index, aim_point, mixed_surfaces, device)

        if ref_centroid is None or base_centroid is None or mixed_centroid is None:
            print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  UNREACHABLE -- excluded")
            continue

        base_shift = float(np.linalg.norm(base_centroid - ref_centroid) / hel_dist_m * 1000.0)
        mixed_shift = float(np.linalg.norm(mixed_centroid - ref_centroid) / hel_dist_m * 1000.0)
        records.append({
            "sample_id": s["sample_id"], "sun_azimuth_deg": s["sun_azimuth_deg"], "sun_elevation_deg": s["sun_elevation_deg"],
            "baseline_blocked_frac": base_blocked, "baseline_shift_mrad": base_shift,
            "mixed_blocked_frac": mixed_blocked, "mixed_shift_mrad": mixed_shift,
        })
        print(f"[{i + 1}/{len(samples)}] {s['sample_id']}  az={s['sun_azimuth_deg']:6.1f} el={s['sun_elevation_deg']:5.1f}  "
              f"baseline={base_blocked*100:5.2f}% ({base_shift:.4f} mrad)  mixed={mixed_blocked*100:5.2f}% ({mixed_shift:.4f} mrad)")

    out_dir = args.output_dir or (_src.parents[0] / "outputs" / "new_mapping_function" / "pose_diversity_blocking" / hid)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_shifts = np.array([r["baseline_shift_mrad"] for r in records])
    mixed_shifts = np.array([r["mixed_shift_mrad"] for r in records])
    base_frac = np.array([r["baseline_blocked_frac"] for r in records])
    mixed_frac = np.array([r["mixed_blocked_frac"] for r in records])

    (out_dir / "pose_diversity.json").write_text(json.dumps({
        "heliostat_id": hid, "hel_dist_m": hel_dist_m, "seed": args.seed, "n_samples": len(records),
        "blockers": blocker_names, "front_row": front_row, "distances_m": dist, "angles_deg": angle,
        "assigned_poses": pose_names, "records": records,
        "summary": {
            "baseline_mean_shift_mrad": float(base_shifts.mean()), "baseline_max_shift_mrad": float(base_shifts.max()),
            "baseline_mean_blocked_frac": float(base_frac.mean()),
            "mixed_mean_shift_mrad": float(mixed_shifts.mean()), "mixed_max_shift_mrad": float(mixed_shifts.max()),
            "mixed_mean_blocked_frac": float(mixed_frac.mean()),
        },
    }, indent=2))
    print(f"\nWrote {out_dir / 'pose_diversity.json'}")

    # ---------------------------------------------------------------- plot
    plt.rcParams.update({"font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))

    ax = axes[0]
    x = np.arange(2)
    means = [base_shifts.mean(), mixed_shifts.mean()]
    maxs = [base_shifts.max(), mixed_shifts.max()]
    ax.bar(x - 0.18, means, width=0.32, label="mean shift", color="#4c72b0", edgecolor="k")
    ax.bar(x + 0.18, maxs, width=0.32, label="max shift", color="#c44e52", edgecolor="k")
    for xi, v in zip(x - 0.18, means):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9)
    for xi, v in zip(x + 0.18, maxs):
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["baseline\n(everyone aims at me)", "mixed pose\n(front-row + random targets)"])
    ax.set_ylabel("blocking-induced centroid shift [mrad]")
    ax.set_title(f"{hid}: blocking severity, baseline vs. realistic pose mix\n({len(records)} sun samples)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    ax.scatter(base_shifts, mixed_shifts, c=[r["sun_azimuth_deg"] for r in records], cmap="twilight",
               s=40, edgecolor="k", linewidths=0.4)
    lim = max(base_shifts.max(), mixed_shifts.max()) * 1.1
    ax.plot([0, lim], [0, lim], "--", color="0.5", lw=1, label="y = x (no change)")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("baseline shift [mrad]")
    ax.set_ylabel("mixed-pose shift [mrad]")
    ax.set_title("per-sample: does the pose mix increase or decrease\nblocking-induced shift vs. the baseline?")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="box")

    pose_note = ", ".join(f"{b}={'front' if front_row[b] else 'back'}:{pose_names[b]}" for b in blocker_names)
    fig.suptitle(f"{hid}: {len(blocker_names)} real blockers -- {pose_note}", fontsize=10, fontweight="bold")
    fig.tight_layout()
    plot_path = out_dir / "pose_diversity_comparison.png"
    fig.savefig(plot_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
