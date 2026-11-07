"""Where does the model aim when training starts (right after the geometric initialization)?

For one synthetic dataset, captures the kinematics right after the closed-form geometric init
(`train.py` with SAVE_GEOMETRIC_INIT_CHECKPOINT, Stage 1 otherwise untouched), then renders
every training sample twice at its recorded motor positions:

    left   the IDEAL heliostat (nominal kinematics, no perturbation known)
    right  the kinematics right after the geometric initialization

Each panel shows its predicted image, centroid and reflection axis against theta*'s true axis and
the dataset's measured centroid, and states both errors: predicted vs true axis (what we score)
and predicted vs measured centroid (what the losses see). Sunrise to sunset, 20 s.
Both images get the training preprocessing (2 bilinear up/down rounds, sigma 4.5, normalize).

Usage
-----
    python make_start_of_training_gif.py AA23            # the real-centroid-aimed dataset
    python make_start_of_training_gif.py AA23 centre     # the centre-aimed dataset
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
from PIL import Image  # noqa: E402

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
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402

import config as cfg  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import run_kr_loss_study as study  # noqa: E402
import train as tr  # noqa: E402
from blocking_utils import one_hot_mask  # noqa: E402
from centroid_scatter_same_aim import TARGET_LABELS  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from kr_loss_analysis import angle_mrad, hit_points, load_ckpt, rays_for  # noqa: E402
from make_convergence_gif import gif_palette  # noqa: E402

HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA23"
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
_SFX = f"_{TAG}" if TAG else ""
ROOT = dataset_root(HELIOSTAT, TAG)
DATASET = ROOT / "defl_free" / "dataset"
INIT_DIR = (study.OUT_ROOT.parent / f"{HELIOSTAT.lower()}_noblocking_study{_SFX}"
            / "geometric_init")
OUT = gen._ROOT / "new_outputs" / HELIOSTAT / "dataset_flux" / \
    f"{HELIOSTAT.lower()}_start_of_training{_SFX}.gif"
N_RAYS, SURFACE_POINTS = 100, 25
TOTAL_S, SIGMA, ROUNDS = 20.0, 4.5, 2
GREEN, BLUE, ORANGE = "#5CE68A", "#7FB8E0", "#F0A04B"
log = logging.getLogger("start_gif")


def init_checkpoint(device) -> pathlib.Path:
    """Run train.py up to the geometric init (plus one Stage-1 epoch) and keep the seed."""
    p = INIT_DIR / "geometric_init_checkpoint.pt"
    if p.exists():
        return p
    study.base_cfg(blocking=False)
    cfg.SWAP_VAL_TEST = True
    cfg.GEOMETRIC_INIT_ORIENTATION_ONLY = True
    cfg.SAVE_GEOMETRIC_INIT_CHECKPOINT = True
    epochs = cfg.STAGE1_EPOCHS
    cfg.STAGE1_EPOCHS = 1                       # the seed is saved before any Stage-1 step
    try:
        tr.run(heliostat_id=HELIOSTAT, dataset_dir=DATASET, output_dir=INIT_DIR, cfg=cfg,
               device=device, skip_stage2=True, make_plots=False,
               scenario_path=gen.SCENARIO_ROOT / HELIOSTAT / "scenario.h5",
               sunshape_std_mrad=study.calibrated_sunshape_std_mrad(HELIOSTAT))
    finally:
        cfg.STAGE1_EPOCHS = epochs
        cfg.SAVE_GEOMETRIC_INIT_CHECKPOINT = False
    return p


def enu_to_pixel(tower, target_index: int, shape, p: np.ndarray, device) -> tuple[float, float]:
    """Invert bitmap_coordinates_to_target_coordinates (affine): ENU -> (col, row).

    Same as make_dataset_flux_gif.enu_to_pixel (which parses its CLI at import)."""
    pts = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], device=device)
    enu = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=pts, bitmap_resolution=torch.tensor([shape[0], shape[1]]),
        solar_tower=tower, target_area_indices=torch.tensor([target_index]).expand(3),
        device=device)[:, :3].cpu().numpy().astype(np.float64)
    a, b = enu[1] - enu[0], enu[2] - enu[0]
    (col, row), *_ = np.linalg.lstsq(np.stack([a, b], axis=1), p - enu[0], rcond=None)
    return float(col), float(row)


@torch.no_grad()
def collect(init_ckpt: pathlib.Path, device) -> list[dict]:
    with h5py.File(gen.SCENARIO_ROOT / HELIOSTAT / "scenario.h5") as fh:
        sc = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([SURFACE_POINTS, SURFACE_POINTS]))
    sc.set_number_of_rays(N_RAYS)
    gen.apply_sunshape(sc, N_RAYS, study.calibrated_sunshape_std_mrad(HELIOSTAT), device)
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(HELIOSTAT)
    n_hel = hg.number_of_heliostats
    names = {v: k for k, v in sc.solar_tower.target_name_to_index.items()}
    nominal = [t.detach().clone() for t in (kin.translation_deviation_parameters,
                                            kin.rotation_deviation_parameters,
                                            kin.actuators.optimizable_parameters,
                                            kin.actuators.non_optimizable_parameters)]

    def reset():
        for dst, src in zip((kin.translation_deviation_parameters,
                             kin.rotation_deviation_parameters,
                             kin.actuators.optimizable_parameters,
                             kin.actuators.non_optimizable_parameters), nominal):
            dst.data.copy_(src)

    dirs = sorted((DATASET / "train" / HELIOSTAT).glob("[0-9]*"))
    samples = [json.loads((d / "calibration_properties.json").read_text()) for d in dirs]

    reset()                                               # theta*: the true axes
    b_true = gen.apply_perturbation(kin, gen.load_perturbations(ROOT, HELIOSTAT), i, device)
    r_true, o_true = rays_for(kin, hg, i, samples, b_true, device)
    hit_true = hit_points(sc, samples, r_true, o_true, device)

    def render_state(base_dev) -> list[dict]:
        """Predicted image, centroid and reflection axis for every sample, current kinematics."""
        r, o = rays_for(kin, hg, i, samples, base_dev, device)
        hit = hit_points(sc, samples, r, o, device)
        axis_err = angle_mrad(r, r_true).cpu().numpy()
        res = []
        for k, s in enumerate(samples):
            tgt = torch.tensor([s["target_area_index"]], device=device)
            sun = torch.tensor(s["incident_ray_direction"], dtype=torch.float32,
                               device=device).view(1, 4)
            motors = torch.tensor(s["motor_position"], dtype=torch.float32,
                                  device=device).view(1, 2)
            mask = one_hot_mask(i, 1, n_hel, device)
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            pad = torch.zeros(1, 1, device=device)
            kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                [base_dev[i:i + 1, :3], pad], dim=1)
            hg.align_surfaces_with_motor_positions(motor_positions=motors,
                                                   active_heliostats_mask=mask, device=device)
            tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                        world_size=1, rank=0, batch_size=1,
                                        random_seed=gen.GENERATE_SEED)
            flux, *_ = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                         target_area_indices=tgt, device=device)
            cen = None if float(flux.sum()) <= 0 else bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
                bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
                target_area_indices=tgt, device=device)[0, :3]
            cen_meas = torch.tensor(s["focal_spot_enu"][:3], device=device)
            spot_err = (float(angle_mrad(F.normalize(cen - o[k], dim=0).view(1, 3),
                                         F.normalize(cen_meas - o[k], dim=0).view(1, 3))[0])
                        if cen is not None else float("nan"))
            res.append({"img": flux[0].cpu().numpy(),
                        "cen": None if cen is None else cen.cpu().numpy(),
                        "hit": hit[k].cpu().numpy(),
                        "axis_err_mrad": float(axis_err[k]),
                        "axis_err_cm": float((hit[k] - hit_true[k]).norm()) * 100,
                        "spot_err_mrad": spot_err})
        return res

    reset()                                               # ideal heliostat: nominal kinematics
    nominal_state = render_state(torch.zeros_like(b_true))
    reset()                                               # after the geometric initialization
    init_state = render_state(load_ckpt(kin, init_ckpt, device))

    out = []
    for k, (d, s) in enumerate(zip(dirs, samples)):
        sun_dir = -F.normalize(torch.tensor(s["incident_ray_direction"][:3]), dim=0).numpy()
        out.append({
            "sample": d.name, "target": names[s["target_area_index"]],
            "ti": s["target_area_index"],
            "cen_meas": np.asarray(s["focal_spot_enu"][:3]),
            "hit_true": hit_true[k].cpu().numpy(),
            "nominal": nominal_state[k], "init": init_state[k],
            "sun_az": float(np.degrees(np.arctan2(sun_dir[0], sun_dir[1])) % 360.0),
            "sun_el": float(np.degrees(np.arcsin(np.clip(sun_dir[2], -1, 1)))),
        })
    return out, sc.solar_tower


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()
    ck = init_checkpoint(device)
    frames, tower = collect(ck, device)
    frames.sort(key=lambda f: f["sun_az"])
    h, w = frames[0]["init"]["img"].shape

    def px(f, p):
        return enu_to_pixel(tower, f["ti"], (h, w), np.asarray(p, np.float64), device)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 7.0), gridspec_kw={"wspace": 0.05})
    fig.patch.set_facecolor("#111418")
    fig.subplots_adjust(top=0.80, bottom=0.2, left=0.02, right=0.98)
    panels = {}
    for ax, state, label in ((axes[0], "nominal", "ideal heliostat (nominal kinematics)"),
                             (axes[1], "init", "after the geometric initialization")):
        ax.axis("off")
        ax.set_title(label, color="#C8CDD4", fontsize=11, pad=6)
        im = ax.imshow(np.zeros((h, w)), cmap="inferno", origin="upper", vmin=0, vmax=1)

        m = {"true": ax.plot([], [], "x", color=GREEN, ms=14, mew=2.8, zorder=8)[0],
             "meas": ax.plot([], [], "o", color=BLUE, ms=8, mec="white", mew=1.1, zorder=9)[0],
             "pred": ax.plot([], [], "o", color=ORANGE, ms=8, mec="white", mew=1.1, zorder=10)[0],
             "axis": ax.plot([], [], "+", color=ORANGE, ms=16, mew=2.8, zorder=10)[0],
             "link": ax.plot([], [], "-", color=ORANGE, lw=1.4, alpha=0.85, zorder=7)[0]}
        err = ax.text(0.5, -0.03, "", transform=ax.transAxes, ha="center", va="top",
                      fontsize=11.5, color="white", fontweight="semibold", linespacing=1.5)
        panels[state] = {"im": im, "m": m, "err": err}

    title = fig.suptitle("", fontsize=13.5, color="white", fontweight="semibold", y=0.965)
    sub = fig.text(0.5, 0.875, "", ha="center", fontsize=10.5, color="#AEB5C0")
    fig.text(0.5, 0.045, "green x: true reflection axis     blue: measured centroid (dataset)"
             "     orange: predicted centroid (dot) and predicted axis (+)", ha="center",
             fontsize=9, color="#8C939E")
    fig.text(0.5, 0.015, "both panels are predictions at the recorded motor positions;  "
             "view from the heliostat towards the tower", ha="center", fontsize=8.5,
             color="#6E7684", style="italic")

    aim = "aimed at target centre" if TAG == "centre" else "aimed at real centroids"
    images = []
    for k, f in enumerate(frames):
        tx, ty = px(f, f["hit_true"])
        mx, my = px(f, f["cen_meas"])
        for state, pn in panels.items():
            st, m = f[state], pn["m"]
            shown = (preprocess_predicted_flux(torch.from_numpy(st["img"])[None], SIGMA,
                                               ROUNDS)[0].numpy()
                     if st["img"].sum() > 0 else np.zeros_like(st["img"]))
            pn["im"].set_data(shown)
            ax_, ay_ = px(f, st["hit"])
            m["true"].set_data([tx], [ty])
            m["meas"].set_data([mx], [my])
            m["axis"].set_data([ax_], [ay_])
            if st["cen"] is not None:
                pxx, pyy = px(f, st["cen"])
                m["pred"].set_data([pxx], [pyy])
                m["link"].set_data([mx, pxx], [my, pyy])
            else:
                m["pred"].set_data([], [])
                m["link"].set_data([], [])
            spot = ("spot off the target" if st["cen"] is None
                    else f"{st['spot_err_mrad']:.2f} mrad")
            pn["err"].set_text(f"axis vs ground truth:  {st['axis_err_mrad']:.2f} mrad "
                               f"({st['axis_err_cm']:.0f} cm)\n"
                               f"centroid vs measured:  {spot}")
        title.set_text(f"{HELIOSTAT}: where the model aims before training ({aim})"
                       f"   {k + 1}/{len(frames)}")
        sub.set_text(f"sun azimuth {f['sun_az']:.0f}°, elevation {f['sun_el']:.0f}°   |   "
                     f"{TARGET_LABELS[f['target']]}")
        fig.canvas.draw()
        images.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                                       fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
                      .convert("RGB"))
    plt.close(fig)

    base = gif_palette()
    images = [im.quantize(palette=base, dither=Image.NONE) for im in images]
    per = int(round(TOTAL_S * 1000 / len(images) / 10)) * 10
    ms = [per] * len(images)
    ms[-1] += int(TOTAL_S * 1000) - sum(ms)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT, save_all=True, append_images=images[1:], duration=ms, loop=0,
                   optimize=True)
    summary = {"heliostat": HELIOSTAT, "dataset_tag": TAG, "n": len(frames)}
    for state in panels:
        se = np.array([f[state]["spot_err_mrad"] for f in frames])
        ae = np.array([f[state]["axis_err_mrad"] for f in frames])
        summary[state] = {"axis_err_mrad_median": float(np.median(ae)),
                          "axis_err_mrad_max": float(ae.max()),
                          "centroid_err_mrad_median": float(np.nanmedian(se)),
                          "centroid_err_mrad_max": float(np.nanmax(se)),
                          "off_target": int(np.isnan(se).sum())}
    OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    log.info(f"wrote {OUT}: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
