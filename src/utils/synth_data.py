"""
Synthetic data generation and loading — shared across all KR experiments.

Workflow (generation)
---------------------
1. Sample random per-heliostat perturbations (seeded, once per run).
2. Load PAINT calibration data for a split (geometry only; real flux discarded).
3. Apply perturbations to kinematics in-place.
4. Ray-trace synthetic focal spot centroids with high ray count.
5. Reset perturbations.

Workflow (loading)
------------------
- SyntheticDatasetParser reads from synthetic_data/{split}/{heliostat_id}/{idx:04d}/:
    calibration_properties.json  — incident ray direction, centroid ENU, motor pos, target index
    flux_image.png               — ray-traced flux bitmap (uint8, normalised to [0,255])
"""
import json
import logging
import pathlib

import numpy as np
import torch
from PIL import Image
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.util import indices as index_mapping
from artist.geometry import bitmap_coordinates_to_target_coordinates
from artist.flux import get_center_of_mass

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Perturbation sampling
# ---------------------------------------------------------------------------

def apply_perturbations(kinematic, perturbations: dict, device: torch.device) -> dict:
    """
    Add per-heliostat perturbation deltas to all kinematic parameters in-place.

    Covers all parameters optimized (or frozen) by WortbergKinematicReconstructor:
      - rotation_deviation_parameters       [N, 4]  ±5 mrad   (optimized)
      - actuator_initial_angle (a_i)        [N, 2]  ±5 mrad   (optimized)
      - actuator_initial_stroke_length (b_i)[N, 2]  ±5 mm     (frozen — not recovered)
      - actuator_offset (c_i)               [N, 2]  ±5 mm     (optimized)
      - translation_deviation_parameters    [N, 9]  ±50 mm    (optimized)
      - _base_position_deviation            [N, 3]  ±50 mm    (optimized, created if absent)

    Returns a snapshot of original values for reset_perturbations().
    """
    original = {}

    # rotation
    rot = perturbations["rotation"].to(device)
    original["rotation"] = kinematic.rotation_deviation_parameters.data.clone()
    kinematic.rotation_deviation_parameters.data += rot

    # a_i — actuator initial angle
    act = perturbations["actuator_angle"].to(device)
    original["actuator_angle"] = kinematic.actuators.optimizable_parameters.data[
        :, index_mapping.actuator_initial_angle, :
    ].clone()
    kinematic.actuators.optimizable_parameters.data[
        :, index_mapping.actuator_initial_angle, :
    ] += act

    # b_i — actuator initial stroke length (frozen, but still perturbed)
    stroke = perturbations["actuator_stroke"].to(device)
    original["actuator_stroke"] = kinematic.actuators.optimizable_parameters.data[
        :, index_mapping.actuator_initial_stroke_length, :
    ].clone()
    kinematic.actuators.optimizable_parameters.data[
        :, index_mapping.actuator_initial_stroke_length, :
    ] += stroke

    # c_i — actuator offset
    offset = perturbations["actuator_offset"].to(device)
    original["actuator_offset"] = kinematic.actuators.non_optimizable_parameters.data[
        :, index_mapping.actuator_offset, :
    ].clone()
    kinematic.actuators.non_optimizable_parameters.data[
        :, index_mapping.actuator_offset, :
    ] += offset

    # translation_deviation_parameters
    trans = perturbations["translation"].to(device)
    original["translation"] = kinematic.translation_deviation_parameters.data.clone()
    kinematic.translation_deviation_parameters.data += trans

    # base_position — stored as _base_position_deviation attribute (created if absent)
    base = perturbations["base_position"].to(device)
    if hasattr(kinematic, "_base_position_deviation"):
        original["base_position"] = kinematic._base_position_deviation.detach().clone()
        kinematic._base_position_deviation = (
            kinematic._base_position_deviation.detach() + base
        )
    else:
        original["base_position"] = None
        kinematic._base_position_deviation = base.clone().detach()

    return original


def reset_perturbations(kinematic, original: dict) -> None:
    """Restore kinematic parameters to their pre-perturbation values."""
    kinematic.rotation_deviation_parameters.data.copy_(original["rotation"])
    kinematic.actuators.optimizable_parameters.data[
        :, index_mapping.actuator_initial_angle, :
    ].copy_(original["actuator_angle"])
    kinematic.actuators.optimizable_parameters.data[
        :, index_mapping.actuator_initial_stroke_length, :
    ].copy_(original["actuator_stroke"])
    kinematic.actuators.non_optimizable_parameters.data[
        :, index_mapping.actuator_offset, :
    ].copy_(original["actuator_offset"])
    kinematic.translation_deviation_parameters.data.copy_(original["translation"])
    if original["base_position"] is not None:
        kinematic._base_position_deviation = original["base_position"].clone().detach()
    elif hasattr(kinematic, "_base_position_deviation"):
        del kinematic._base_position_deviation


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward_pass(
    scenario,
    heliostat_group,
    incident_rays: torch.Tensor,
    active_mask: torch.Tensor,
    target_mask: torch.Tensor,
    base_pos_delta: torch.Tensor,   # [N_heliostats, 3]
    device: torch.device,
    motor_positions: torch.Tensor | None = None,   # [N_active, 2]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Activate heliostats, inject base-position offset, align surfaces, trace rays,
    and return (centroids, flux) both in natural (incident_rays) order.

    Orientation source:
      * motor_positions is None  → aim at the receiver centre (used during data
        GENERATION, where the aim-at-centre motors m_c are what we want to record).
      * motor_positions given     → orient directly from those recorded motors m_c
        (the centre-free forward map raytrace(theta, sun, m_c); used for evaluation
        and training diagnostics). See CALIBRATION_FORMULATION.md.

    centroids : [N_instances, 4]
    flux      : [N_instances, H, W]  — physical intensity units
    """
    heliostat_group.activate_heliostats(active_heliostats_mask=active_mask, device=device)
    kinematic = heliostat_group.kinematics

    # Expand base_pos_delta from [N_heliostats, 3] to [N_active_instances, 3].
    # active_mask[i] = N_samples for active heliostats, 0 for inactive.
    repeated = base_pos_delta.to(device).repeat_interleave(active_mask, dim=0)
    pad = torch.zeros(repeated.shape[0], 1, device=device)
    kinematic.active_heliostat_positions = (
        kinematic.active_heliostat_positions + torch.cat([repeated, pad], dim=1)
    )

    if motor_positions is not None:
        heliostat_group.align_surfaces_with_motor_positions(
            motor_positions=motor_positions,
            active_heliostats_mask=active_mask,
            device=device,
        )
    else:
        heliostat_group.align_surfaces_with_incident_ray_directions(
            aim_points=scenario.solar_tower.get_centers_of_target_areas(
                target_mask, device=device
            ),
            incident_ray_directions=incident_rays,
            active_heliostats_mask=active_mask,
            device=device,
        )

    _sun = scenario.light_sources.light_source_list[0]
    if hasattr(_sun, "set_rows_for"):  # PerSampleSun: each photo at its own (window) width
        _sun.set_rows_for(incident_rays)
    ray_tracer = HeliostatRayTracer(
        scenario=scenario,
        heliostat_group=heliostat_group,
        blocking_active=False,
        world_size=1,
        rank=0,
        batch_size=max(8, int(active_mask.sum().item())),
        random_seed=0,
    )
    flux_sampler, _, _, _ = ray_tracer.trace_rays(
        incident_ray_directions=incident_rays,
        active_heliostats_mask=active_mask,
        target_area_indices=target_mask,
        device=device,
    )
    sample_indices = ray_tracer.get_sampler_indices()

    bitmap_coords = get_center_of_mass(bitmaps=flux_sampler, device=device)
    centroids_sampler = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=bitmap_coords,
        bitmap_resolution=ray_tracer.bitmap_resolution,
        solar_tower=scenario.solar_tower,
        target_area_indices=target_mask[sample_indices],
        device=device,
    )  # [N_sampled, 4] in sampler order

    # Undo sampler reordering — training loop re-applies sample_indices when computing loss.
    inverse_perm = torch.argsort(sample_indices)
    return centroids_sampler[inverse_perm], flux_sampler[inverse_perm]


# ---------------------------------------------------------------------------
# Dataset parser
# ---------------------------------------------------------------------------

class SyntheticDatasetParser:
    """
    Reads synthetic calibration data from a folder structure generated by
    generate_dataset.py:

        data_dir/
            {heliostat_id}/
                {idx:04d}/
                    calibration_properties.json
                    flux_image.png

    The sample count per heliostat is controlled by the heliostat_data_mapping
    passed to parse_data_for_reconstruction (same contract as PaintCalibrationDataParser).
    The mapping's file paths are ignored — only the heliostat IDs and per-heliostat
    sample counts matter.
    """

    def __init__(
        self,
        data_dir: pathlib.Path | str,
        backlash_amplitude_mrad: float = 0.0,
        gravity_sag_amplitude_mrad: float = 0.0,
    ) -> None:
        self._data_dir = pathlib.Path(data_dir)
        self._backlash_amplitude_rad   = backlash_amplitude_mrad   * 1e-3
        self._gravity_sag_amplitude_rad = gravity_sag_amplitude_mrad * 1e-3

    def parse_data_for_reconstruction(
        self,
        heliostat_data_mapping,
        heliostat_group,
        scenario,
        bitmap_resolution=None,
        device=None,
    ):
        # Derive n_samples per heliostat_id from the mapping.
        mapping_dict = {hid: len(cal) for hid, cal, _ in heliostat_data_mapping if cal}

        n_total = len(heliostat_group.names)
        active_mask = torch.zeros(n_total, dtype=torch.long)

        all_flux: list[torch.Tensor] = []
        all_centroids: list[list] = []
        all_incident_rays: list[list] = []
        all_motor_pos: list[list] = []
        all_target_indices: list[int] = []
        all_hel_distances: list[float] = []  # heliostat-to-tower distance per sample (for backlash)

        # Tower reference: mean of planar target area centers (computed once).
        if self._backlash_amplitude_rad > 0.0:
            from artist.util import indices as _idx
            _planar   = scenario.solar_tower.target_areas[_idx.planar_target_areas]
            _tower_ref = _planar.centers[:, :3].mean(dim=0)
        else:
            _tower_ref = None

        for i, hid in enumerate(heliostat_group.names):
            n = mapping_dict.get(hid, 0)
            if n == 0:
                continue
            active_mask[i] = n

            dist = 0.0
            if _tower_ref is not None:
                hel_pos = heliostat_group.positions[i, :3].float()
                dist = float(torch.norm(hel_pos - _tower_ref.float()).item())

            hel_dir = self._data_dir / hid
            # Count actual sample directories on disk for cyclic-padding support:
            # when the mapping count n > n_on_disk (padding), wrap the index.
            n_on_disk = sum(1 for d in hel_dir.iterdir() if d.is_dir() and d.name.isdigit())
            for k in range(n):
                meas_dir = hel_dir / f"{(k % n_on_disk):04d}"
                with open(meas_dir / "calibration_properties.json") as fh:
                    cal = json.load(fh)

                all_incident_rays.append(cal["incident_ray_direction"])
                all_centroids.append(cal["focal_spot_enu"])
                mp = cal["motor_position"]
                all_motor_pos.append(mp if isinstance(mp, list) else [
                    mp["axis_1_motor_position"], mp["axis_2_motor_position"]
                ])
                all_target_indices.append(int(cal["target_area_index"]))
                all_hel_distances.append(dist)

                img = Image.open(meas_dir / "flux_image.png").convert("L")
                flux_arr = np.array(img, dtype=np.float32) / 255.0
                all_flux.append(torch.from_numpy(flux_arr))

        if not all_flux:
            raise RuntimeError(
                f"No synthetic data found in {self._data_dir} for the given mapping. "
                f"Expected heliostat IDs: {list(mapping_dict.keys())}"
            )

        measured_flux   = torch.stack(all_flux).to(device)
        focal_spots     = torch.tensor(all_centroids,     dtype=torch.float32).to(device)
        incident_rays   = torch.tensor(all_incident_rays, dtype=torch.float32).to(device)
        motor_positions = torch.tensor(all_motor_pos,     dtype=torch.float32).to(device)
        target_mask     = torch.tensor(all_target_indices, dtype=torch.long).to(device)

        dist_tensor = torch.tensor(all_hel_distances, dtype=torch.float32, device=device)

        if self._backlash_amplitude_rad > 0.0:
            # sign: +1 if sun is east (morning), -1 if sun is west (afternoon)
            signs = torch.where(
                incident_rays[:, 0] < 0,
                torch.ones(len(incident_rays),  device=device),
                -torch.ones(len(incident_rays), device=device),
            )
            focal_spots[:, 0] = focal_spots[:, 0] + signs * dist_tensor * self._backlash_amplitude_rad

        if self._gravity_sag_amplitude_rad > 0.0:
            # elevation proxy: |U-component| of incident ray (0 at horizon, 1 at zenith)
            elevation = incident_rays[:, 2].abs()
            focal_spots[:, 0] = focal_spots[:, 0] + elevation * dist_tensor * self._gravity_sag_amplitude_rad

        return measured_flux, focal_spots, incident_rays, motor_positions, active_mask.to(device), target_mask
