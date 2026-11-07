"""Check that the trail plots draw the target the right way up (no flip).

With the true kinematics, the heliostat is aimed at points 0.6 m above, below, east and west of
the target centre. For each aim the flux is rendered and drawn EXACTLY as `plot_training_trails.py`
draws it (raw `trace_rays` bitmap, `imshow(origin="upper")`), and the true reflection axis hit is
placed with the same `enu_to_pixel` mapping. The check passes when:

    * aiming up puts the true axis marker AND the bright spot higher on screen (smaller row) than
      aiming down, and east/west move them left/right (the view from AA30, north of the tower,
      looking south: east is on the left);
    * the marker sits on the spot (its distance to the image's centre of mass is small).

Usage
-----
    python check_plot_orientation.py      # -> new_outputs/AA30/training_trails/orientation_check.png
"""
from __future__ import annotations

import json
import sys

sys.argv = [sys.argv[0], "AA30", "defl_free"]           # module constants of make_dataset_flux_gif

import h5py  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import make_dataset_flux_gif as mdf  # noqa: E402
import run_kr_loss_study as study  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device  # noqa: E402
from blocking_utils import one_hot_mask  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from kr_loss_analysis import hit_points, rays_for  # noqa: E402

HELIOSTAT = "AA30"
SHIFT_M = 0.6
OUT = gen._ROOT / "new_outputs" / HELIOSTAT / "training_trails" / "orientation_check.png"


@torch.no_grad()
def main() -> None:
    device = get_device()
    root = dataset_root(HELIOSTAT)
    with h5py.File(gen.SCENARIO_ROOT / HELIOSTAT / "scenario.h5") as fh:
        sc = Scenario.load_scenario_from_hdf5(scenario_file=fh, device=device,
                                              number_of_surface_points_per_facet=torch.tensor([25, 25]))
    sc.set_number_of_rays(100)
    gen.apply_sunshape(sc, 100, study.calibrated_sunshape_std_mrad(HELIOSTAT), device)
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(HELIOSTAT)
    n = hg.number_of_heliostats
    base = gen.apply_perturbation(kin, gen.load_perturbations(root, HELIOSTAT), i, device)
    d0 = sorted((root / "defl_free" / "dataset" / "train" / HELIOSTAT).glob("[0-9]*"))[13]
    s = json.loads((d0 / "calibration_properties.json").read_text())   # the trail plot's sample
    ti = s["target_area_index"]
    tgt = torch.tensor([ti], device=device)
    sun = torch.tensor(s["incident_ray_direction"], dtype=torch.float32, device=device).view(1, 4)
    centre = sc.solar_tower.get_centers_of_target_areas(tgt, device=device)[0]
    tower = mdf.csa_scenario_tower(device)

    res = {}
    for name, d in (("up", (0, 0, SHIFT_M)), ("down", (0, 0, -SHIFT_M)),
                    ("east", (SHIFT_M, 0, 0)), ("west", (-SHIFT_M, 0, 0))):
        aim = centre.clone()
        aim[:3] += torch.tensor(d, device=device)
        mask = one_hot_mask(i, 1, n, device)
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            [base[i:i + 1, :3], torch.zeros(1, 1, device=device)], dim=1)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim.view(1, 4), incident_ray_directions=sun, active_heliostats_mask=mask,
            device=device)
        motors = kin.active_motor_positions.detach().clone()[0]
        tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                    world_size=1, rank=0, batch_size=1, random_seed=7)
        flux, *_ = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                     target_area_indices=tgt, device=device)
        img = flux[0].cpu().numpy()
        # the true reflection axis at these motors, the trail plot's way
        smp = {**s, "motor_position": motors.tolist()}
        r, o = rays_for(kin, hg, i, [smp], base, device)
        hit = hit_points(sc, [smp], r, o, device)[0].cpu().numpy().astype(np.float64)
        hx, hy = mdf.enu_to_pixel(tower, ti, img.shape, hit, device)
        rows, cols = np.indices(img.shape)
        cy, cx = (rows * img).sum() / img.sum(), (cols * img).sum() / img.sum()
        res[name] = {"img": img / img.max(), "hx": hx, "hy": hy, "cx": cx, "cy": cy,
                     "aim_vs_hit_cm": float(np.linalg.norm(hit - aim[:3].cpu().numpy())) * 100}

    checks = {
        "aim up is drawn higher than aim down (axis marker)": res["up"]["hy"] < res["down"]["hy"],
        "aim up is drawn higher than aim down (flux spot)": res["up"]["cy"] < res["down"]["cy"],
        "aim east is drawn left of aim west (axis marker)": res["east"]["hx"] < res["west"]["hx"],
        "aim east is drawn left of aim west (flux spot)": res["east"]["cx"] < res["west"]["cx"],
        "axis marker lies on the spot (< 6 px, every aim)":
            all(np.hypot(v["hx"] - v["cx"], v["hy"] - v["cy"]) < 6 for v in res.values()),
        "true axis hits the aim point (< 1 cm, every aim)":
            all(v["aim_vs_hit_cm"] < 1 for v in res.values()),
    }

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.9))
    for ax, (name, v) in zip(axes, res.items()):
        ax.imshow(v["img"], cmap="inferno", origin="upper", vmin=0, vmax=1)
        ax.plot(v["hx"], v["hy"], "x", color="#2FD06A", ms=14, mew=3)
        ax.set_title(f"aim {SHIFT_M:g} m {name}", fontsize=13, fontweight="semibold")
        ax.set_xticks([])
        ax.set_yticks([])
    ok = all(checks.values())
    fig.suptitle(f"{HELIOSTAT} orientation check, drawn exactly as the trail plots:  "
                 f"{'PASS' if ok else 'FAIL'}", fontsize=14.5, fontweight="semibold",
                 color="#2E7D32" if ok else "#C62828")
    fig.text(0.5, 0.02, "   |   ".join(f"{'ok' if v else 'FAIL'}: {k}" for k, v in checks.items()),
             ha="center", fontsize=8.5, wrap=True)
    fig.text(0.5, -0.03, "green x = true reflection axis (enu_to_pixel);  view from the heliostat "
             "towards the tower (east on the left)", ha="center", fontsize=9.5, color="#7A8190")
    fig.savefig(OUT, bbox_inches="tight", dpi=130)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    for name, v in res.items():
        print(f"{name:5s}: axis marker (col {v['hx']:.1f}, row {v['hy']:.1f}), spot centre "
              f"(col {v['cx']:.1f}, row {v['cy']:.1f}), axis vs aim {v['aim_vs_hit_cm']:.2f} cm")
    print("wrote", OUT)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
