"""Shared per-heliostat neighbourhood-scenario loading, generalized from the
BA72-only `ba72_mirror_inversion_check_by_facet_highlight_physical.py` /
`ba72_mirror_inversion_check_physical_blocking.py` so the same plots can be
reproduced for any heliostat that has a `scenarios/neighbourhoods/<ID>/`
scenario and a trained Stage-1 checkpoint.

Path conventions (override any of them via CLI flags in the calling script if
a given heliostat's outputs don't follow the default layout):
    scenario   : scenarios/neighbourhoods/<ID>/scenario.h5 (real) or
                 scenarios/neighbourhoods/<ID>/scenario_ideal.h5 (ideal)
    checkpoint : outputs/new_mapping_function/<id>_occlusion/stage1_only/stage1_checkpoint.pt
    plot output: outputs/new_mapping_function/<id>_occlusion/plots/
"""

from __future__ import annotations

import pathlib
import sys

import h5py
import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.scenario.scenario import Scenario  # noqa: E402

_ROOT = _here.parents[2]
TARGET_NAME = "solar_tower_juelich_lower"
BITMAP_RESOLUTION = 256  # artist.util.indices.bitmap_resolution default


def neighbourhood_dir(heliostat_id: str) -> pathlib.Path:
    return _ROOT / "scenarios" / "neighbourhoods" / heliostat_id


def default_stage1_checkpoint(heliostat_id: str) -> pathlib.Path:
    return (
        _ROOT / "outputs" / "new_mapping_function" / f"{heliostat_id.lower()}_occlusion"
        / "stage1_only" / "stage1_checkpoint.pt"
    )


def default_out_dir(heliostat_id: str, kind: str = "plots") -> pathlib.Path:
    """Default plot output location: new_outputs/<ID>/<kind>/.

    `kind` sections the deliverables by plot type (e.g. "geometry",
    "flux_maps", "blocking_maps") so the sunrise/noon/sunset study for a
    heliostat lands as one self-contained, browsable folder instead of mixed
    in with unrelated experiment outputs.
    """
    return _ROOT / "new_outputs" / heliostat_id / kind


def load_stage1_kinematics(kinematic, checkpoint_path: pathlib.Path, device: torch.device) -> None:
    ckpt = torch.load(checkpoint_path, map_location=device)
    kinematic.translation_deviation_parameters.data.copy_(ckpt["translation"].to(device))
    kinematic.rotation_deviation_parameters.data.copy_(ckpt["rotation"].to(device))
    kinematic.actuators.optimizable_parameters.data.copy_(ckpt["act_angle"].to(device))
    kinematic.actuators.non_optimizable_parameters.data.copy_(ckpt["act_offset"].to(device))
    kinematic._base_position_deviation = ckpt["base_pos"].clone().to(device)


def load_neighbourhood_scenario(heliostat_id: str, surface: str, device: torch.device,
                                 scenario_path: pathlib.Path | None = None,
                                 surface_points_per_facet: int = 100):
    """`surface`: 'real' or 'ideal'. `scenario_path` overrides the default-layout lookup."""
    if scenario_path is None:
        scenario_path = neighbourhood_dir(heliostat_id) / (
            "scenario.h5" if surface == "real" else "scenario_ideal.h5"
        )
    with h5py.File(scenario_path) as fh:
        scenario = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor(
                [surface_points_per_facet, surface_points_per_facet]
            ),
        )
    return scenario


def target_name_lookup(scenario, target_index: int) -> str:
    names = []
    for group in scenario.solar_tower.target_areas:
        names.extend(group.names)
    return names[target_index]


def target_plate_dimensions(scenario, target_index: int) -> tuple[float, float]:
    planar_areas = next(t for t in scenario.solar_tower.target_areas if hasattr(t, "dimensions"))
    target_name = target_name_lookup(scenario, target_index)
    planar_index = planar_areas.names.index(target_name)
    return tuple(planar_areas.dimensions[planar_index].tolist())


def facet_ids_for_points(hg, hel_idx: int) -> np.ndarray:
    """[n_points] facet index (0..n_facets-1) each of the heliostat's local surface points belongs to."""
    n_points = hg.surface_points[hel_idx, :, :2].shape[0]
    n_facets = hg.number_of_facets_per_heliostat
    points_per_facet = n_points // n_facets
    facet_id = np.repeat(np.arange(n_facets), points_per_facet)
    assert facet_id.shape[0] == n_points
    return facet_id


def on_target_fraction(e_px: np.ndarray, u_px: np.ndarray, resolution: int = BITMAP_RESOLUTION) -> float:
    """Fraction of rays whose (unclipped) bitmap pixel coords fall inside the target plate."""
    in_bounds = (e_px >= 0) & (e_px <= resolution - 1) & (u_px >= 0) & (u_px <= resolution - 1)
    return float(in_bounds.mean())


def looks_reachable(e_px: np.ndarray, u_px: np.ndarray, resolution: int = BITMAP_RESOLUTION,
                     min_on_target: float = 0.5, min_spread_px: float = 2.0) -> bool:
    """True if this trace looks like a real flux spot, not a failed alignment.

    Used to detect an unreachable sun position: a real heliostat's actuators
    cannot always reach the orientation a low-elevation sun demands. When
    that happens, ARTIST warns "No valid motor position combination" and
    `line_plane_intersections` degenerates to every ray landing on the exact
    same boundary pixel (e.g. e=255, u=0 for all points) -- which technically
    passes an in-bounds check (`on_target_fraction` alone would say 1.0) but
    is a single-point artifact, not a real spot, and renders as an
    all-but-invisible dot rather than a genuine flux image. Requiring some
    minimum pixel spread on top of the in-bounds fraction catches this.
    """
    if on_target_fraction(e_px, u_px, resolution) < min_on_target:
        return False
    return float(np.std(e_px)) >= min_spread_px and float(np.std(u_px)) >= min_spread_px


def nearest_neighbour_names(hg, hel_idx: int, k: int = 2) -> list[str]:
    """k nearest OTHER heliostats in the scenario, by base-position distance.

    Default blocker set when `--blockers` isn't given explicitly: per
    `project_artist_lbvh_blocking_bug.md`, only the couple of closest
    in-beam neighbours (<12 m) ever contribute measurable blocking, so this
    is a reasonable default for "the same experiment on a different
    heliostat" rather than requiring the caller to know its neighbours by name.
    """
    positions = hg.positions[:, :3].detach().cpu().numpy()
    dists = np.linalg.norm(positions - positions[hel_idx], axis=1)
    order = [i for i in np.argsort(dists) if i != hel_idx][:k]
    return [str(hg.names[i]) for i in order]
