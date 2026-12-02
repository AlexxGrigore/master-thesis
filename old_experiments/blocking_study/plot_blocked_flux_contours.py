"""Flux images at every blocking level, with the extracted contour overlaid.

Physical blocking sweep plus true no-blocking reference and cached one/two-
neighbour aimed cases. Extraction settings come from audit_contour_extraction:
flux threshold .58, Gaussian sigma 5, independent Sobel threshold .4.

For each panel: flux heatmap (inferno), the REFERENCE (unblocked) contour
overlaid as a dashed white line, and this level's own extracted contour
overlaid as a solid cyan line -- so the divergence between the two is
directly visible, growing with blocking severity.

Usage
-----
    python plot_blocked_flux_contours.py
"""
from __future__ import annotations

import logging
from itertools import combinations
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from artist_extensions.contour_loss import ContourExtractor  # noqa: E402

from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces, one_hot_mask,
)
from brute_blocking import capture_target_intersections, exact_blocking  # noqa: E402
from heliostat_context import (  # noqa: E402
    TARGET_NAME, default_out_dir, default_stage1_checkpoint, load_neighbourhood_scenario, target_plate_dimensions,
    load_stage1_kinematics, looks_reachable,
)
from sun_positions import sunrise_noon_sunset_candidates  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger(__name__)

HELIOSTAT_ID = "BA72"
POSE_LABELS = ("sunrise", "noon")
N_STEPS = 10
SURFACE_POINTS = 50
RAYS = 10
BLUR_SIGMA = 1.25


def main() -> None:
    set_logger_config()
    logging.getLogger().setLevel(logging.WARNING)

    device = get_device()
    scenario = load_neighbourhood_scenario(HELIOSTAT_ID, "real", device, surface_points_per_facet=SURFACE_POINTS)
    scenario.set_number_of_rays(RAYS)
    hg = scenario.heliostat_field.heliostat_groups[0]
    kinematic = hg.kinematics
    hel_idx = hg.names.index(HELIOSTAT_ID)
    n_hel = hg.number_of_heliostats
    load_stage1_kinematics(kinematic, default_stage1_checkpoint(HELIOSTAT_ID), device)

    target_index = scenario.solar_tower.target_name_to_index[TARGET_NAME]
    tgt = torch.tensor([target_index], device=device)
    aim_point = scenario.solar_tower.get_centers_of_target_areas(target_area_indices=tgt, device=device)
    mask = one_hot_mask(hel_idx, 1, n_hel, device)

    hel_pos = hg.positions[hel_idx, :3].detach().cpu().numpy()
    target_pos = aim_point.view(-1)[:3].detach().cpu().numpy()
    to_target_direction = torch.tensor(target_pos - hel_pos, dtype=torch.float)

    extractor = ContourExtractor(tau=0.58, eta=70.0, smoothing_rounds=2, gaussian_sigma=5.0, gaussian_kernel_size=21, edge_threshold=0.4)

    def _probe_reachable(sun: torch.Tensor) -> bool:
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim_point, incident_ray_directions=sun,
                active_heliostats_mask=mask, device=device,
            )
            ray_tracer = HeliostatRayTracer(
                scenario=scenario, heliostat_group=hg, blocking_active=False,
                world_size=1, rank=0, batch_size=1, random_seed=7,
            )
            with capture_target_intersections() as captured:
                ray_tracer.trace_rays(
                    incident_ray_directions=sun, active_heliostats_mask=mask,
                    target_area_indices=tgt, device=device,
                )
        e_px = captured["bitmap_e"][0].mean(dim=0).cpu().numpy()
        u_px = captured["bitmap_u"][0].mean(dim=0).cpu().numpy()
        return looks_reachable(e_px, u_px)

    def _render(sun: torch.Tensor, tilt: float | None, blocker_rows: list[int], seed: int = 7, blocking: bool = True, aimed_rows: tuple[int, ...] | None = None):
        surfaces = aimed_neighbour_surfaces(hg, scenario, sun[0], target_index, device)
        if aimed_rows is not None:
            horizontal = blocker_rotation_facing_direction(to_target_direction, 1.0)
            for row in range(n_hel):
                if row != hel_idx and row not in aimed_rows:
                    surfaces[row] = manually_rotated_surfaces(hg, row, horizontal).to(device)
        if tilt is not None:
            rotation = blocker_rotation_facing_direction(to_target_direction, tilt)
            for row in blocker_rows:
                surfaces[row] = manually_rotated_surfaces(hg, row, rotation).to(device)
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim_point.view(1, 4), incident_ray_directions=sun,
                active_heliostats_mask=mask, device=device,
            )
            ray_tracer = HeliostatRayTracer(
                scenario=scenario, heliostat_group=hg, blocking_active=False,
                world_size=1, rank=0, batch_size=1, random_seed=seed,
            )
            ray_tracer.blocking_active = blocking
            ray_tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux_out, _, _, bf = ray_tracer.trace_rays(
                    incident_ray_directions=sun, active_heliostats_mask=mask,
                    target_area_indices=tgt, device=device,
                )
        flux = torch.flip(flux_out[0].detach().cpu(), dims=[0])
        flux_blurred = torch.from_numpy(gaussian_filter(flux.numpy(), sigma=BLUR_SIGMA)).float()
        return flux_blurred, float(1.0 - bf.item())

    samples = sunrise_noon_sunset_candidates()
    out_dir = default_out_dir(HELIOSTAT_ID, "loss_blocking_sensitivity")
    out_dir.mkdir(parents=True, exist_ok=True)

    for pose_label in POSE_LABELS:
        candidates = samples[pose_label]
        sun_record = candidates[0]
        sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)
        for fallback in candidates[1:]:
            if _probe_reachable(sun):
                break
            sun_record = fallback
            sun = torch.tensor(sun_record["incident_ray_direction"] + [0.0], dtype=torch.float, device=device).view(1, 4)

        blocker_rows = identify_blockers(scenario, hg, hel_idx, sun[0], target_index, aim_point, device)
        blocker_names = [hg.names[r] for r in blocker_rows]
        print(f"[{pose_label}] blockers: {blocker_names}")

        tilts = list(np.linspace(1.0, 0.0, N_STEPS))
        levels = [("ref", 1.0)] + [(f"{t:.2f}", t) for t in tilts] + [("aimed", None)]

        panels = []
        ref_flux, _ = _render(sun, tilt=1.0, blocker_rows=blocker_rows, blocking=False)
        ref_contour = extractor(ref_flux.unsqueeze(0))[0]
        for name, tilt in levels:
            flux, bf = _render(sun, tilt=tilt, blocker_rows=blocker_rows, blocking=name != "ref")
            contour = extractor(flux.unsqueeze(0))[0]
            panels.append({"name": name, "bf": bf, "flux": flux.numpy(), "contour": contour.numpy()})
            print(f"  [{name}] bf={bf*100:.1f}%")

        cached_panels = list(panels)
        for count in (1, 2):
            for aimed_rows in combinations(blocker_rows, count):
                flux, bf = _render(sun, None, blocker_rows, aimed_rows=aimed_rows)
                name = "aimed_" + "+".join(hg.names[r] for r in aimed_rows)
                cached_panels.append({"name": name, "bf": bf, "flux": flux.numpy()})
                print(f"  [{name}] bf={bf*100:.1f}%", flush=True)
        for seed in (13, 19):
            flux, bf = _render(sun, 1.0, blocker_rows, seed=seed, blocking=False)
            cached_panels.append({"name": f"noise_{seed}", "bf": bf, "flux": flux.numpy()})
        np.savez_compressed(
            out_dir / f"{HELIOSTAT_ID.lower()}_{pose_label}_flux_cache.npz",
            flux=np.stack([p["flux"] for p in cached_panels]),
            names=np.array([p["name"] for p in cached_panels]),
            blocked_fraction=np.array([p["bf"] for p in cached_panels]),
            sun=sun.cpu().numpy(), blocker_names=np.array(blocker_names),
            target_dimensions=np.array(target_plate_dimensions(scenario, target_index)),
            heliostat_position=hel_pos, target_position=target_pos,
            surface_points=SURFACE_POINTS, rays=RAYS, seed=7, blur_sigma=BLUR_SIGMA,
        )

        n = len(panels)
        ncols = 4
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows))
        axes = np.array(axes).reshape(-1)
        ref_bin = ref_contour.numpy() > extractor.edge_threshold

        for i, p in enumerate(panels):
            ax = axes[i]
            ax.imshow(p["flux"], cmap="inferno", origin="upper")
            ax.contour(ref_bin.astype(float), levels=[0.5], colors="white", linewidths=1.3, linestyles="dashed")
            cur_bin = p["contour"] > extractor.edge_threshold
            rgba = np.zeros((*cur_bin.shape, 4))
            rgba[..., :3] = [0, 1, 1]
            rgba[..., 3] = cur_bin * 0.85
            ax.imshow(rgba, origin="upper")
            label = "REFERENCE (unblocked)" if p["name"] == "ref" else (
                "ALL NEIGHBOURS AIMED" if p["name"] == "aimed" else f"tilt={p['name']}")
            ax.set_title(f"{label}\n{p['bf']*100:.1f}% blocked", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

        for j in range(n, len(axes)):
            axes[j].axis("off")

        # legend proxy
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color="white", linestyle="dashed", lw=1.5, label="reference contour (unblocked)"),
            Line2D([0], [0], color="cyan", lw=1.5, label="this level's contour"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=10, bbox_to_anchor=(0.5, -0.01))

        az, el = sun_record["sun_azimuth_deg"], sun_record["sun_elevation_deg"]
        fig.suptitle(
            f"{HELIOSTAT_ID} {pose_label} (az={az:.0f} el={el:.0f}), real surface -- "
            f"blockers {', '.join(blocker_names)}\ncontour extraction: tau={extractor.tau}, "
            f"eta={extractor.eta}, sigma=5.0, edge threshold={extractor.edge_threshold}",
            fontsize=12,
        )
        fig.tight_layout(rect=[0, 0.03, 1, 0.93])
        out = out_dir / f"{HELIOSTAT_ID.lower()}_{pose_label}_flux_contour_overlay.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
