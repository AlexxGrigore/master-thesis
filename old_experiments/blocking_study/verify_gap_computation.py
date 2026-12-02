"""Independent checks of the centroid-to-true-axis gap, on the synthetic study datasets.

The gap used everywhere (`centroid_axis_gap_scan.py`, `centroid_scatter_same_aim.py`) is the
angle at the mirror between the TRUE reflected central ray and the direction to the image
centroid. The ray comes from `kr_loss_analysis.rays_for`: the concentrator frame of theta* at the
recorded motors gives an origin (frame origin) and a normal (frame -y), and the sun direction is
mirrored about that normal. The centroid is ARTIST's centre of mass of the raw flux, mapped to the
target plane.

Checks
------
1. Origin: the frame origin vs the actual mirror centre (mean of the aligned surface points).
   Only the part perpendicular to the ray can move the axis.
2. Direction: the frame normal vs the mean normal of the aligned surface. Also recompute the gap
   with an axis built entirely from the aligned surface (its centre and mean normal).
3. Centroid convention: re-aim the true axis 50 cm east, then 50 cm up (inverse kinematics of
   theta*), re-render, and check the centroid moves by the same amount in the same direction.
   A mirrored mapping would move it the other way.

Usage
-----
    python verify_gap_computation.py AO36 AA23
"""
from __future__ import annotations

import json
import logging
import sys
import pathlib

import h5py
import numpy as np
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here), str(_src / "artist_extensions")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
from be25_centroid_scatter_no_blocking import calibrated_sunshape_std_mrad  # noqa: E402
from blocking_utils import one_hot_mask  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from kr_loss_analysis import hit_points, rays_for  # noqa: E402

VARIANT = "defl_free"
N_RAYS = 100


def mrad(a, b):
    return float(torch.atan2(torch.linalg.cross(a, b).norm(), (a * b).sum())) * 1000.0


@torch.no_grad()
def check(hid: str, device) -> None:
    root = dataset_root(hid)
    with h5py.File(gen.SCENARIO_ROOT / hid / "scenario.h5") as fh:
        sc = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([25, 25]))
    sc.set_number_of_rays(N_RAYS)
    gen.apply_sunshape(sc, N_RAYS, calibrated_sunshape_std_mrad(hid), device)
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(hid)
    n_hel = hg.number_of_heliostats
    base = gen.apply_perturbation(kin, gen.load_perturbations(root, hid), i, device)
    planar = sc.solar_tower.target_areas[0]
    S = [json.loads((d / "calibration_properties.json").read_text())
         for d in sorted((root / VARIANT / "dataset" / "train" / hid).glob("[0-9]*"))]

    def activate_one():
        mask = one_hot_mask(i, 1, n_hel, device)
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            [base[i:i + 1, :3], torch.zeros(1, 1, device=device)], dim=1)
        return mask

    def render(sun, motors, tgt):
        mask = activate_one()
        hg.align_surfaces_with_motor_positions(motor_positions=motors, active_heliostats_mask=mask,
                                               device=device)
        pts = hg.active_surface_points[0, :, :3].clone()
        nrm = hg.active_surface_normals[0, :, :3].clone()
        tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                    world_size=1, rank=0, batch_size=1,
                                    random_seed=gen.GENERATE_SEED)
        flux, *_ = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                     target_area_indices=tgt, device=device)
        cen = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
            bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
            target_area_indices=tgt, device=device)[0, :3]
        return cen, pts, nrm

    r_all, o_all = rays_for(kin, hg, i, S, base, device)
    rows = []
    for k, s in enumerate(S):
        tgt = torch.tensor([s["target_area_index"]], device=device)
        sun = torch.tensor([s["incident_ray_direction"]], dtype=torch.float32, device=device)
        motors = torch.tensor([s["motor_position"]], dtype=torch.float32, device=device)
        cen, pts, nrm = render(sun, motors, tgt)
        stored = torch.tensor(s["focal_spot_enu"][:3], device=device)
        r, o = r_all[k], o_all[k]
        d = F.normalize(sun[0, :3], dim=0)
        n_frame = F.normalize(r - d, dim=0)                  # r = d - 2(d.n)n  =>  n ~ r - d
        c_mirror = pts.mean(0)
        n_mirror = F.normalize(nrm.mean(0), dim=0)
        r_mirror = d - 2 * (d @ n_mirror) * n_mirror
        off = c_mirror - o
        off_perp = off - (off @ r) * r
        rows.append({
            "origin_offset_cm": float(off.norm()) * 100,
            "origin_offset_perp_cm": float(off_perp.norm()) * 100,
            "normal_diff_mrad": mrad(n_frame, n_mirror),
            "gap_frame": mrad(r, F.normalize(stored - o, dim=0)),
            "gap_mirror": mrad(r_mirror, F.normalize(stored - c_mirror, dim=0)),
            "rerender_cm": float((cen - stored).norm()) * 100,
        })
    a = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    print(f"\n=== {hid} ({len(rows)} train samples, {VARIANT}) ===")
    print(f"re-render vs stored centroid: max {a['rerender_cm'].max():.3f} cm")
    print(f"1. frame origin vs mirror centre: {np.median(a['origin_offset_cm']):.1f} cm "
          f"(perpendicular to the ray: median {np.median(a['origin_offset_perp_cm']):.2f}, "
          f"max {a['origin_offset_perp_cm'].max():.2f} cm)")
    print(f"2. frame normal vs mean mirror normal: median {np.median(a['normal_diff_mrad']):.3f}, "
          f"max {a['normal_diff_mrad'].max():.3f} mrad")
    print(f"   gap, frame axis : median {np.median(a['gap_frame']):.3f}  max {a['gap_frame'].max():.3f} mrad")
    print(f"   gap, mirror axis: median {np.median(a['gap_mirror']):.3f}  max {a['gap_mirror'].max():.3f} mrad")
    print(f"   |difference|    : max {np.abs(a['gap_frame'] - a['gap_mirror']).max():.3f} mrad")

    # 3. displacement test on one mid-set sample
    s = S[len(S) // 2]
    tgt = torch.tensor([s["target_area_index"]], device=device)
    sun = torch.tensor([s["incident_ray_direction"]], dtype=torch.float32, device=device)
    n_t = F.normalize(planar.normals[tgt.item(), :3], dim=0)
    up = torch.tensor([0.0, 0.0, 1.0], device=device)
    h_ax = F.normalize(torch.linalg.cross(n_t, up), dim=0)
    h_ax = h_ax if h_ax[0] >= 0 else -h_ax
    v_ax = F.normalize(torch.linalg.cross(h_ax, n_t), dim=0)
    v_ax = v_ax if v_ax[2] >= 0 else -v_ax
    aim0 = torch.tensor(s["aim_point_enu"], dtype=torch.float32, device=device).view(1, 4)

    def aimed(shift):
        aim = aim0.clone()
        aim[0, :3] += shift
        mask = activate_one()
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim, incident_ray_directions=sun, active_heliostats_mask=mask,
            device=device)
        motors = kin.active_motor_positions.detach().clone()
        cen, _, _ = render(sun, motors, tgt)
        rr, oo = rays_for(kin, hg, i, [{**s, "motor_position": motors[0].tolist()}], base, device)
        hit = hit_points(sc, [s], rr, oo, device)[0]
        return cen, hit

    c0, h0 = aimed(torch.zeros(3, device=device))
    print(f"3. re-aim test (sample on {s['target_area_index']}):")
    for name, vec in (("+50 cm east", 0.5 * h_ax), ("+50 cm up", 0.5 * v_ax)):
        c1, h1 = aimed(vec)
        dc, dh = c1 - c0, h1 - h0
        print(f"   {name:12s}: axis hit moved (h {float(dh @ h_ax) * 100:+.1f}, v "
              f"{float(dh @ v_ax) * 100:+.1f}) cm, centroid moved (h {float(dc @ h_ax) * 100:+.1f}, "
              f"v {float(dc @ v_ax) * 100:+.1f}) cm")


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.WARNING, force=True)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()
    for hid in sys.argv[1:] or ["AO36", "AA23"]:
        check(hid, device)


if __name__ == "__main__":
    main()
