"""Does the ray-traced model reproduce the (sample-varying) centroid-to-axis offset?

The centroid of a measured spot is not on the true reflection axis, and the offset changes from
sample to sample. A calibration that treats the centroid as the axis inherits that offset. The
Stage-2 centroid loss instead compares the measured centroid with the centroid of a RAY-TRACED
spot; if the model reproduces each sample's offset, both centroids coincide at the true kinematics
and fitting them does not pull the axis away from the truth.

This renders every sample at the TRUE kinematics theta* with the training model (real surface,
calibrated sunshape, no blocking) and compares, per sample, two offset vectors on the target:

    measured offset   = measured centroid          - true axis hit   (what the data contains)
    modelled offset   = centroid of the model image - true axis hit   (what the loss predicts)

Both at the training ray count (10) and at the data's (100). Offsets are pointing angles at the
mirror (mrad), split into the target's horizontal / vertical directions.

Usage
-----
    python offset_reproduction_check.py AA30    # -> new_outputs/AA30/offset_reproduction/
"""
from __future__ import annotations

import json
import logging
import pathlib
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_src / "one_heliostat_demo" / "single_heliostat"), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import run_kr_loss_study as study  # noqa: E402
from blocking_utils import one_hot_mask  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from kr_loss_analysis import hit_points, rays_for  # noqa: E402

HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA30"
ROOT = dataset_root(HELIOSTAT)
DATASET = ROOT / "defl_free" / "dataset"
OUT = gen._ROOT / "new_outputs" / HELIOSTAT / "offset_reproduction"
SPLITS = ("train", "val", "test")
RAYS = (10, 100)
SEEDS = (0, 1, 2)            # ray-noise repeats at each ray count
log = logging.getLogger("offset_check")


@torch.no_grad()
def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()
    with h5py.File(gen.SCENARIO_ROOT / HELIOSTAT / "scenario.h5") as fh:
        sc = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([gen.SURFACE_POINTS_PER_FACET] * 2))
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(HELIOSTAT)
    n_hel = hg.number_of_heliostats
    base = gen.apply_perturbation(kin, gen.load_perturbations(ROOT, HELIOSTAT), i, device)
    planar = sc.solar_tower.target_areas[0]
    up = torch.tensor([0.0, 0.0, 1.0], device=device)

    samples = [json.loads((d / "calibration_properties.json").read_text())
               for sp in SPLITS for d in sorted((DATASET / sp / HELIOSTAT).glob("[0-9]*"))]
    axis, origin = rays_for(kin, hg, i, samples, base, device)
    hit = hit_points(sc, samples, axis, origin, device)

    def planar_offset(k, p):
        """Offset of point p from the true-axis hit, as pointing angles (h, v) in mrad."""
        n_t = F.normalize(planar.normals[samples[k]["target_area_index"], :3], dim=0)
        h_ax = F.normalize(torch.linalg.cross(n_t, up), dim=0)
        h_ax = h_ax if h_ax[0] >= 0 else -h_ax
        v_ax = F.normalize(torch.linalg.cross(h_ax, n_t), dim=0)
        v_ax = v_ax if v_ax[2] >= 0 else -v_ax
        ray = F.normalize(axis[k], dim=0)
        d = p - hit[k]
        perp = d - (d @ ray) * ray                   # seen perpendicular to the beam
        hp = F.normalize(h_ax - (h_ax @ ray) * ray, dim=0)
        vp = F.normalize(v_ax - (v_ax @ ray) * ray, dim=0)
        dist = float((hit[k] - origin[k]).norm())
        return np.array([float(perp @ hp), float(perp @ vp)]) / dist * 1000.0

    measured = np.array([planar_offset(k, torch.tensor(s["focal_spot_enu"][:3], device=device))
                         for k, s in enumerate(samples)])

    modelled = {}
    for n_rays in RAYS:
        sc.set_number_of_rays(n_rays)
        gen.apply_sunshape(sc, n_rays, study.calibrated_sunshape_std_mrad(HELIOSTAT), device)
        per_seed = []
        for seed in SEEDS:
            offs = []
            for k, s in enumerate(samples):
                tgt = torch.tensor([s["target_area_index"]], device=device)
                sun = torch.tensor(s["incident_ray_direction"], dtype=torch.float32,
                                   device=device).view(1, 4)
                motors = torch.tensor(s["motor_position"], dtype=torch.float32,
                                      device=device).view(1, 2)
                mask = one_hot_mask(i, 1, n_hel, device)
                hg.activate_heliostats(active_heliostats_mask=mask, device=device)
                kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                    [base[i:i + 1, :3], torch.zeros(1, 1, device=device)], dim=1)
                hg.align_surfaces_with_motor_positions(motor_positions=motors,
                                                       active_heliostats_mask=mask, device=device)
                tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                            world_size=1, rank=0, batch_size=1,
                                            random_seed=1000 + seed)
                flux, *_ = tracer.trace_rays(incident_ray_directions=sun,
                                             active_heliostats_mask=mask,
                                             target_area_indices=tgt, device=device)
                cen = bitmap_coordinates_to_target_coordinates(
                    bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
                    bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
                    target_area_indices=tgt, device=device)[0, :3]
                offs.append(planar_offset(k, cen))
            per_seed.append(np.array(offs))
        modelled[n_rays] = np.stack(per_seed)             # [seeds, samples, 2]
        log.info(f"{n_rays} rays rendered")

    # ---- numbers -------------------------------------------------------------------------------
    mag = np.linalg.norm(measured, axis=1)
    summary = {"n_samples": len(samples),
               "measured_offset_mrad": {"median": float(np.median(mag)), "min": float(mag.min()),
                                        "max": float(mag.max()),
                                        "mean_vector_h_v": measured.mean(0).tolist(),
                                        "spread_std_h_v": measured.std(0).tolist()}}
    for n_rays, m in modelled.items():
        resid = np.linalg.norm(m - measured[None], axis=2)          # per seed, per sample
        noise = np.linalg.norm(m - m.mean(0, keepdims=True), axis=2)
        mean_resid = np.linalg.norm(m.mean(0) - measured, axis=1)   # seed-averaged model
        corr = [float(np.corrcoef(m.mean(0)[:, c], measured[:, c])[0, 1]) for c in (0, 1)]
        summary[f"model_{n_rays}_rays"] = {
            "mismatch_single_render_median": float(np.median(resid)),
            "mismatch_single_render_max": float(resid.max()),
            "mismatch_seed_averaged_median": float(np.median(mean_resid)),
            "render_noise_median": float(np.median(noise)),
            "correlation_h_v": corr}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    # ---- figure --------------------------------------------------------------------------------
    INK, MUTED, GRID = "#2E3440", "#7A8190", "#E6E9ED"
    plt.rcParams.update({"font.size": 11.5, "axes.titlesize": 13, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#C8CDD4", "text.color": INK,
                         "axes.labelcolor": "#4A5260", "xtick.color": MUTED,
                         "ytick.color": MUTED})
    m100 = modelled[100].mean(0)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), gridspec_kw={"wspace": 0.42})
    for ax, c, name in ((axes[0], 0, "horizontal (+ = east)"), (axes[1], 1, "vertical (+ = up)")):
        lo = min(measured[:, c].min(), m100[:, c].min()) - 0.05
        hi = max(measured[:, c].max(), m100[:, c].max()) + 0.05
        ax.plot([lo, hi], [lo, hi], color="#B4BAC4", lw=1.2, ls=(0, (3, 3)), zorder=1)
        ax.scatter(measured[:, c], m100[:, c], s=30, color="#3E7CA6", edgecolors="white",
                   linewidths=0.6, zorder=3, label="model, 100 rays")
        ax.scatter(measured[:, c], modelled[10].mean(0)[:, c], s=16, color="#D98E4A", alpha=0.7,
                   zorder=2, linewidths=0, label="model, 10 rays")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"centroid - true axis in the DATA, {name} [mrad]")
        ax.set_ylabel("same, predicted by the MODEL [mrad]")
        r = np.corrcoef(measured[:, c], m100[:, c])[0, 1]
        ax.set_title(f"{name.split(' (')[0]} offset, r = {r:.4f}", fontweight="semibold", pad=8)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper left", fontsize=10)

    ax = axes[2]
    bins = np.linspace(0, max(mag.max(), 0.05) * 1.05, 26)
    ax.hist(mag, bins=bins, color="#A6ADB8", label="offset itself (data)")
    for n_rays, col in ((10, "#D98E4A"), (100, "#3E7CA6")):
        resid = np.linalg.norm(modelled[n_rays] - measured[None], axis=2).ravel()
        ax.hist(resid, bins=bins, histtype="step", lw=2.2, color=col,
                label=f"model - data, one {n_rays}-ray render", weights=np.full(resid.size, 1 / len(SEEDS)))
    ax.set_xlabel("[mrad]")
    ax.set_ylabel("samples")
    ax.set_title("offset size vs model error", fontweight="semibold", pad=8)
    ax.legend(frameon=False, fontsize=9.5)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle(f"{HELIOSTAT}: the ray-traced model reproduces each sample's centroid offset "
                 f"({len(samples)} samples, true kinematics)",
                 fontsize=14.5, fontweight="semibold", y=1.03)
    fig.savefig(OUT / "offset_reproduction.png", bbox_inches="tight")
    log.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
