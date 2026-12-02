"""Where the predicted centroid and the predicted reflection axis go during training, one sample.

Reads the per-epoch kinematics of `run_aa30_trail_training.py` (DUMP_EPOCH_PARAMS) and, for one
training sample, draws two trails epoch by epoch at the sample's recorded motor positions:

    thick line + dots   predicted flux centroid (a 100-ray render per epoch, raw centre of mass,
                        like the dataset's stored centroid)
    thin dashed line    predicted reflection axis (where the central reflected ray hits)

Colour = stage (Stage 1 forward aim from the geometric initialization; Stage 2 centroid loss).
Left: the whole target; right: the stage's path.
Each stage is drawn up to the checkpoint it hands on: Stage 1 to its selected epoch, Stage 2 to
the epoch with the best validation loss. Fixed markers: the true reflection axis (theta*) and the
measured centroid (the dataset).

Usage
-----
    python plot_training_trails.py            # the train sample with the largest offset
    python plot_training_trails.py 17         # train sample index 17 (sorted folder order)
        # -> new_outputs/AA30/training_trails/trail_sample_<name>_stage1.png, ..._stage2.png
"""
from __future__ import annotations

import json
import logging
import sys

SAMPLE_ARG = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = [sys.argv[0], "AA30", "defl_free"]           # module constants of make_dataset_flux_gif

import h5py  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import make_dataset_flux_gif as mdf  # noqa: E402
import run_kr_loss_study as study  # noqa: E402
from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402
from blocking_utils import one_hot_mask  # noqa: E402
from fine_error_learning.pipeline import preprocess_predicted_flux  # noqa: E402
from gen_study_dataset import dataset_root  # noqa: E402
from kr_loss_analysis import angle_mrad, hit_points, rays_for  # noqa: E402

HELIOSTAT = "AA30"
ROOT = dataset_root(HELIOSTAT)
DATASET = ROOT / "defl_free" / "dataset"
RUN = study.OUT_ROOT.parent / "aa30_trail"
OUT = gen._ROOT / "new_outputs" / HELIOSTAT / "training_trails"
N_RAYS, SURFACE_POINTS = 100, 25
KEYS = ("translation", "rotation", "act_angle", "act_offset")
S1_COL, S2_COL = "#F0A04B", "#2F80ED"          # trails: Stage 1 orange, Stage 2 blue
TRUE_COL, MEAS_COL = "#2FD06A", "#2FD06A"      # ground truth in green: true axis (+), GT centroid (o)
START_COL, END_COL = "#E53935", "#FF9F1C"       # predicted centroid at the stage's start / end
log = logging.getLogger("trails")


def selected_upto(snaps: list[dict], ckpt_path) -> int:
    """Index of the snapshot equal to the saved checkpoint (the epoch the stage hands on)."""
    ck = torch.load(ckpt_path, map_location="cpu")
    diffs = [max(float((s[k] - ck[k]).abs().max()) for k in KEYS + ("base_pos",)) for s in snaps]
    j = int(np.argmin(diffs))
    if diffs[j] > 1e-7:
        raise SystemExit(f"no epoch matches {ckpt_path.name} (closest {diffs[j]:.2e})")
    return j


@torch.no_grad()
def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()

    s1 = torch.load(RUN / "stage1" / "epoch_params.pt", map_location="cpu")
    s2 = torch.load(RUN / "stage2_centroid" / "epoch_params.pt", map_location="cpu")
    j1 = selected_upto(s1, RUN / "stage1" / "stage1_checkpoint.pt")
    j2 = selected_upto(s2, RUN / "stage2_centroid" / "stage2_checkpoint.pt")
    # Stage 2's first snapshot is its start = the Stage-1 checkpoint: skip the duplicate
    path = [("S1", p) for p in s1[: j1 + 1]] + [("S2", p) for p in s2[1: j2 + 1]]
    log.info(f"Stage 1 up to epoch {s1[j1]['epoch']}, Stage 2 up to epoch {s2[j2]['epoch']} "
             f"(best val); {len(path)} states")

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
    params = (kin.translation_deviation_parameters, kin.rotation_deviation_parameters,
              kin.actuators.optimizable_parameters, kin.actuators.non_optimizable_parameters)
    nominal = [t.detach().clone() for t in params]

    def reset():
        for dst, src in zip(params, nominal):
            dst.data.copy_(src)

    def load(p):
        reset()
        for dst, k in zip(params, KEYS):
            dst.data.copy_(p[k].to(device))
        return p["base_pos"].to(device).float()

    dirs = sorted((DATASET / "train" / HELIOSTAT).glob("[0-9]*"))
    samples = [json.loads((d / "calibration_properties.json").read_text()) for d in dirs]

    reset()
    b_true = gen.apply_perturbation(kin, gen.load_perturbations(ROOT, HELIOSTAT), i, device)
    r_true, o_true = rays_for(kin, hg, i, samples, b_true, device)
    hit_true = hit_points(sc, samples, r_true, o_true, device)
    meas = torch.tensor([s["focal_spot_enu"][:3] for s in samples], device=device)
    gaps = (meas - hit_true).norm(dim=-1)
    k = int(gaps.argmax()) if SAMPLE_ARG is None else int(SAMPLE_ARG)
    s = samples[k]
    log.info(f"sample {dirs[k].name} (train #{k}), centroid-axis offset {float(gaps[k]) * 100:.1f} cm")
    gt_off_cm = float(gaps[k]) * 100
    gt_off_mrad = float(angle_mrad(F.normalize(meas[k] - o_true[k], dim=0).view(1, 3),
                                   F.normalize(r_true[k], dim=0).view(1, 3))[0])

    tgt = torch.tensor([s["target_area_index"]], device=device)
    sun = torch.tensor(s["incident_ray_direction"], dtype=torch.float32, device=device).view(1, 4)
    motors = torch.tensor(s["motor_position"], dtype=torch.float32, device=device).view(1, 2)

    def state(p):
        base = load(p)
        r, o = rays_for(kin, hg, i, [s], base, device)
        hit = hit_points(sc, [s], r, o, device)[0]
        mask = one_hot_mask(i, 1, n_hel, device)
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            [base[i:i + 1, :3], torch.zeros(1, 1, device=device)], dim=1)
        hg.align_surfaces_with_motor_positions(motor_positions=motors,
                                               active_heliostats_mask=mask, device=device)
        tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                    world_size=1, rank=0, batch_size=1,
                                    random_seed=gen.GENERATE_SEED)
        flux, *_ = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                     target_area_indices=tgt, device=device)
        cen = bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
            bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
            target_area_indices=tgt, device=device)[0, :3]
        ax_err = float(angle_mrad(r, r_true[k:k + 1])[0])
        c_err = float(angle_mrad(F.normalize(cen - o[0], dim=0).view(1, 3),
                                 F.normalize(meas[k] - o[0], dim=0).view(1, 3))[0])
        return {"hit": hit.cpu().numpy().astype(np.float64),
                "cen": cen.cpu().numpy().astype(np.float64),
                "axis_mrad": ax_err, "axis_cm": float((hit - hit_true[k]).norm()) * 100,
                "cen_mrad": c_err, "cen_cm": float((cen - meas[k]).norm()) * 100,
                # predicted axis vs the GT centroid (what the Stage-1 forward-aim loss fits)
                "axgt_mrad": float(angle_mrad(F.normalize(meas[k] - o[0], dim=0).view(1, 3),
                                              F.normalize(r[0], dim=0).view(1, 3))[0]),
                "axgt_cm": float((meas[k] - hit).norm()) * 100}

    traj = [{**state(p), "stage": st_} for st_, p in path]
    log.info("rendered")

    # ---- pixel coordinates on the measured image ----------------------------------------------
    raw = np.asarray(Image.open(dirs[k] / "flux_image.png"), dtype=np.float32) / 255.0
    h, w = raw.shape
    tower = mdf.csa_scenario_tower(device)
    ti = s["target_area_index"]

    def px(p):
        return mdf.enu_to_pixel(tower, ti, (h, w), np.asarray(p, np.float64), device)

    for t in traj:
        t["hx"], t["hy"] = px(t["hit"])
        t["cx"], t["cy"] = px(t["cen"])
    tx, ty = px(hit_true[k].cpu().numpy())
    mx, my = px(meas[k].cpu().numpy())
    shown = preprocess_predicted_flux(torch.from_numpy(raw)[None], mdf.SIGMA, mdf.ROUNDS)[0].numpy()
    aim = np.asarray(s["aim_point_enu"][:3], np.float64)
    p0 = np.array(px(aim))
    px_5cm = float(np.linalg.norm(np.array(px(aim + [0.05, 0, 0])) - p0))
    py_5cm = float(np.linalg.norm(np.array(px(aim + [0, 0, 0.05])) - p0))

    # ---- figures: one per stage ----------------------------------------------------------------
    INK, MUTED = "#2E3440", "#7A8190"
    plt.rcParams.update({"font.size": 11.5, "figure.dpi": 150, "text.color": INK})
    i_s1_end = len([p for p in path if p[0] == "S1"]) - 1
    stages = {
        "S1": {"seg": traj[: i_s1_end + 1], "col": S1_COL, "name": "Stage 1 (forward aim)",
               "start": "geometric initialization", "end": f"epoch {s1[j1]['epoch']}"},
        "S2": {"seg": traj[i_s1_end:], "col": S2_COL, "name": "Stage 2 (centroid loss)",
               "start": "end of Stage 1", "end": f"epoch {s2[j2]['epoch']}, best val"},
    }
    sun_az = float(np.degrees(np.arctan2(-sun[0, 0].item(), -sun[0, 1].item())) % 360)
    tname = mdf.TARGET_LABELS[{v: kk for kk, v in tower.target_name_to_index.items()}[ti]]
    OUT.mkdir(parents=True, exist_ok=True)

    for key, S in stages.items():
        seg, col = S["seg"], S["col"]
        t0, t1 = seg[0], seg[-1]
        # right panel: the stage's whole path plus the ground-truth markers
        xs = [t["hx"] for t in seg] + [t["cx"] for t in seg] + [tx, mx]
        ys = [t["hy"] for t in seg] + [t["cy"] for t in seg] + [ty, my]
        half_path = max(np.ptp(xs), np.ptp(ys)) / 2 * 1.15 + 3
        cxm, cym = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 8.6), gridspec_kw={"wspace": 0.08})

        def draw(ax, cx0, cy0, half, zoomed, bar_cm):
            ax.imshow(shown, cmap="gray", origin="upper", vmin=0, vmax=1.6,
                      interpolation="bilinear")
            ax.plot([t["cx"] for t in seg], [t["cy"] for t in seg], "-", color=col, lw=2.0,
                    alpha=0.8, zorder=4)
            ax.plot([t["hx"] for t in seg], [t["hy"] for t in seg], "--", color=col, lw=1.0,
                    alpha=0.85, zorder=4)
            big = 1.15 if zoomed else 0.7            # smaller markers on the whole-target view
            ax.plot(t0["cx"], t0["cy"], "o", color=START_COL, ms=10 * big, mec="white", mew=1.4,
                    zorder=7)
            ax.plot(t0["hx"], t0["hy"], "P", color=START_COL, ms=12 * big, mec="white", mew=1.2,
                    zorder=7)
            ax.plot(t1["cx"], t1["cy"], "o", color=END_COL, ms=10 * big, mec="white", mew=1.4,
                    zorder=7)
            ax.plot(t1["hx"], t1["hy"], "P", color=END_COL, ms=12 * big, mec="white", mew=1.2,
                    zorder=7)
            ax.plot(tx, ty, "P", color=TRUE_COL, ms=12 * big, mec="white", mew=1.2, zorder=8)
            ax.plot(mx, my, "o", color=MEAS_COL, ms=10 * big, mec="white", mew=1.4, zorder=8)
            ax.set_xlim(cx0 - half, cx0 + half)
            ax.set_ylim(cy0 + half, cy0 - half)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#C8CDD4")
            bx, by = cx0 - half * 0.88, cy0 + half * 0.86          # L-shaped scale bar
            lx, ly = px_5cm * bar_cm / 5, py_5cm * bar_cm / 5
            ax.plot([bx, bx, bx + lx], [by - ly, by, by], "-", color="white", lw=3, zorder=9)
            ax.text(bx + lx + half * 0.03, by - ly / 2, f"{bar_cm:g} cm", color="white",
                    fontsize=11, fontweight="bold", va="center", zorder=9)

        draw(axes[0], (w - 1) / 2, (h - 1) / 2, w / 2, False, 50)       # the whole target
        axes[0].add_patch(plt.Rectangle((cxm - half_path, cym - half_path), 2 * half_path,
                                        2 * half_path, fill=False, ec="white", lw=1.4, zorder=6))
        axes[0].set_title("whole target", fontsize=12.5, pad=8)
        draw(axes[1], cxm, cym, half_path, True, 5)
        axes[1].set_title("the path (white box on the left)", fontsize=12.5, pad=8)

        handles = [
            Line2D([], [], marker="P", ls="none", color=TRUE_COL, mec="#555555", mew=1.0, ms=11,
                   label="true reflection axis"),
            Line2D([], [], marker="o", ls="none", color=MEAS_COL, mec="#555555", ms=10, mew=1.0,
                   label="centroid of the GT image"),
            Line2D([], [], color=col, lw=2.0, label="path of the predicted centroid"),
            Line2D([], [], color=col, lw=1.0, ls="--", label="path of the predicted axis"),
            Line2D([], [], marker="o", ls="none", color=START_COL, mec="#555555", ms=10, mew=1.0,
                   label=f"predicted centroid at the start ({S['start']})"),
            Line2D([], [], marker="P", ls="none", color=START_COL, mec="#555555", mew=1.0, ms=11,
                   label="predicted axis at the start"),
            Line2D([], [], marker="o", ls="none", color=END_COL, mec="#555555", ms=10, mew=1.0,
                   label=f"predicted centroid at the end ({S['end']})"),
            Line2D([], [], marker="P", ls="none", color=END_COL, mec="#555555", mew=1.0, ms=11,
                   label="predicted axis at the end"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.265), ncol=2,
                   frameon=False, fontsize=10.5)
        # footnote table: three distances at the stage's start and end
        def cell(t, key):
            return f"{t[key + '_mrad']:.2f} mrad  /  {t[key + '_cm']:.1f} cm"
        cols = ["", "predicted centroid\nvs GT centroid", "predicted axis\nvs true axis",
                "predicted axis\nvs GT centroid"]
        rows = [[f"start ({S['start']})", cell(t0, "cen"), cell(t0, "axis"), cell(t0, "axgt")],
                [f"end ({S['end']})", cell(t1, "cen"), cell(t1, "axis"), cell(t1, "axgt")]]
        tax = fig.add_axes([0.12, 0.005, 0.76, 0.11])
        tax.axis("off")
        tbl = tax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center",
                        colWidths=[0.28, 0.24, 0.24, 0.24])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10.5)
        tbl.scale(1, 1.7)
        for (r_, c_), cl in tbl.get_celld().items():
            cl.set_edgecolor("#D5D9DF")
            if r_ == 0:
                cl.set_facecolor("#EEF1F4")
                cl.set_text_props(fontweight="semibold")
                cl.set_height(cl.get_height() * 1.35)
            if c_ == 0 and r_ > 0:
                cl.set_text_props(fontweight="semibold", ha="left")
                cl.PAD = 0.04
        tax.text(0.5, -0.08, f"for reference, in the data: true axis vs GT centroid = "
                 f"{gt_off_mrad:.2f} mrad  /  {gt_off_cm:.1f} cm.    mrad = pointing angle at the "
                 "mirror;  cm = distance on the target",
                 ha="center", va="top", fontsize=9.5, color=MUTED, transform=tax.transAxes)
        fig.suptitle(f"{HELIOSTAT}, training sample {dirs[k].name}: {S['name']}",
                     fontsize=15, fontweight="semibold", y=0.985)
        fig.text(0.5, 0.935, f"sun azimuth {sun_az:.0f}°, {tname};  no blocking, real mirror;  "
                 "view from the heliostat towards the tower;  mrad = pointing angle at the "
                 "mirror, cm = on the target", ha="center", fontsize=10.5, color=MUTED)
        fig.subplots_adjust(top=0.9, bottom=0.32, left=0.02, right=0.98)
        out = OUT / f"trail_sample_{dirs[k].name}_stage{key[1]}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        log.info(f"wrote {out}")

    (OUT / f"trail_sample_{dirs[k].name}.json").write_text(json.dumps(
        {"sample": dirs[k].name, "train_index": k, "stage1_epoch": s1[j1]["epoch"],
         "stage2_best_epoch": s2[j2]["epoch"],
         "trajectory": [{kk: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for kk, v in t.items()} for t in traj]}, indent=1))


if __name__ == "__main__":
    main()
