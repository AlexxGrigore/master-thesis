"""One-page overview of the synthetic AO36 dataset (datasets/synthetic/ao36_study).

Three panels, all splits: the real sun positions, the aim points on the target (each sample's
true axis is aimed at the measured centroid of its real PAINT counterpart), and the centroid-to-
true-axis gap (against blocking for the blocking variant, against sun elevation without it).
One figure per variant; DATASET.md next to the data covers both.

Usage
-----
    python plot_ao36_dataset.py      # -> new_outputs/AO36/dataset_overview{,_noblocking}.png
"""
from __future__ import annotations

import json
import logging
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
from artist.util import get_device, set_logger_config  # noqa: E402

import centroid_scatter_same_aim as csa  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
from heliostat_context import load_neighbourhood_scenario  # noqa: E402

HELIOSTAT = "AO36"
DATASET = gen._ROOT / "datasets" / "synthetic" / "ao36_study"
OUTS = {"defl_block": gen._ROOT / "new_outputs" / HELIOSTAT / "dataset_overview.png",
        "defl_free": gen._ROOT / "new_outputs" / HELIOSTAT / "dataset_overview_noblocking.png"}
SPLITS = {"train": "#3E7CA6", "val": "#D98E4A", "test": "#6BA292"}
INK, MUTED, GRID = "#2E3440", "#7A8190", "#E6E9ED"


def collect(variant: str, device, planar) -> list[dict]:
    csa.VARIANT = variant
    rows = []
    for sp in SPLITS:
        recs = csa.measure(HELIOSTAT, device, sp)
        props = csa.load_train(HELIOSTAT, sp)
        for r, p in zip(recs, props):
            ti = p["target_area_index"]
            c = planar.centers[ti, :3].cpu().numpy()
            aim = np.array(p["aim_point_enu"][:3])
            n = planar.normals[ti, :3].cpu().numpy()
            n = n / np.linalg.norm(n)
            h_ax = np.cross(n, [0, 0, 1.0])
            h_ax = h_ax / np.linalg.norm(h_ax) * (1 if h_ax[0] >= 0 else -1)
            v_ax = np.cross(h_ax, n)
            v_ax = v_ax * (1 if v_ax[2] >= 0 else -1)
            rows.append({**r, "split": sp, "aim_h_cm": float((aim - c) @ h_ax) * 100,
                         "aim_v_cm": float((aim - c) @ v_ax) * 100})
    return rows


def figure(variant: str, rows: list[dict]) -> None:
    blocking = gen.VARIANTS[variant][1]
    plt.rcParams.update({
        "font.size": 11.5, "axes.titlesize": 13.5, "axes.labelsize": 11.5, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CDD4",
        "text.color": INK, "axes.labelcolor": "#4A5260", "xtick.color": MUTED,
        "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"wspace": 0.3})

    ax = axes[0]
    for sp, col in SPLITS.items():
        r = [x for x in rows if x["split"] == sp]
        ax.scatter([x["sun_az"] for x in r], [x["sun_el"] for x in r], s=34, color=col,
                   edgecolors="white", linewidths=0.6, label=f"{sp} ({len(r)})", zorder=3)
    ax.set_xlabel("sun azimuth [°]  (90 = east, 180 = south, 270 = west)")
    ax.set_ylabel("sun elevation [°]")
    ax.set_title("Real sun positions", fontweight="semibold", pad=10)
    ax.legend(frameon=False, fontsize=10)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax = axes[1]
    for tname, mk in csa.TARGET_MARKERS.items():
        for sp, col in SPLITS.items():
            r = [x for x in rows if x["split"] == sp and x["target"] == tname]
            if r:
                ax.scatter([x["aim_h_cm"] for x in r], [x["aim_v_cm"] for x in r], s=40,
                           marker=mk, color=col, edgecolors="white", linewidths=0.6, zorder=3)
    for tname, mk in csa.TARGET_MARKERS.items():
        n_t = sum(x["target"] == tname for x in rows)
        ax.scatter([], [], marker=mk, color="#8C939E", label=f"{csa.TARGET_LABELS[tname]} ({n_t})")
    ax.plot(0, 0, "+", color=INK, ms=14, mew=1.6, zorder=4)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    lim = max(max(abs(x["aim_h_cm"]), abs(x["aim_v_cm"])) for x in rows) * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal, + = east [cm]")
    ax.set_ylabel("vertical, + = up [cm]")
    ax.set_title("Aim points on the target (+ = target centre)", fontweight="semibold", pad=10)
    ax.legend(frameon=False, fontsize=9.5, loc="lower left")

    ax = axes[2]
    xkey, xscale = ("blocked", 100.0) if blocking else ("sun_el", 1.0)
    for sp, col in SPLITS.items():
        r = [x for x in rows if x["split"] == sp]
        ax.scatter([x[xkey] * xscale for x in r], [x["gap_mrad"] for x in r], s=34, color=col,
                   edgecolors="white", linewidths=0.6, zorder=3)
    if blocking:
        ax.set_xlabel("rays blocked by neighbours [%]")
        ax.set_title("Blocking and the centroid bias it causes", fontweight="semibold", pad=10)
        ax.set_xlim(left=-1)
    else:
        ax.set_xlabel("sun elevation [°]")
        ax.set_title("Centroid bias from the mirror surface alone", fontweight="semibold", pad=10)
    ax.set_ylabel("centroid distance from the true axis [mrad]")
    ax.set_ylim(0, max(1.4, max(x["gap_mrad"] for x in rows) * 1.1))   # same scale for both
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    what = "neighbour blocking" if blocking else "no blocking"
    fig.suptitle(f"Synthetic {HELIOSTAT} dataset: {len(rows)} samples, real mirror shape, "
                 f"{what}, random ground-truth kinematics", fontsize=15,
                 fontweight="semibold", y=1.02)
    OUTS[variant].parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTS[variant], bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()
    gen.DATASET_ROOT = DATASET
    tower = load_neighbourhood_scenario(HELIOSTAT, "real", device,
                                        surface_points_per_facet=2).solar_tower
    planar = tower.target_areas[0]
    by_variant = {}
    for variant in OUTS:
        by_variant[variant] = collect(variant, device, planar)
        figure(variant, by_variant[variant])
    theta = json.loads((DATASET / "perturbations.json").read_text())[HELIOSTAT]

    # --- DATASET.md --------------------------------------------------------------------------
    def stat(rows, sp, key, scale=1.0):
        v = np.array([x[key] for x in rows if x["split"] == sp]) * scale
        return f"{np.median(v):.2f} / {v.max():.2f}"

    aim_d = lambda rows, sp: np.array([np.hypot(x["aim_h_cm"], x["aim_v_cm"])  # noqa: E731
                                       for x in rows if x["split"] == sp])
    t = [
        f"# Synthetic {HELIOSTAT} dataset (2026-09-21)",
        "",
        "Generated by `src/one_heliostat_demo/blocking_study/gen_ao36_dataset.py`. Overview "
        f"figures: `new_outputs/{HELIOSTAT}/dataset_overview.png` (blocking) and "
        f"`dataset_overview_noblocking.png`. Training-image animations: "
        f"`new_outputs/{HELIOSTAT}/dataset_flux/ao36_train_flux_sunrise_to_sunset.gif` and "
        f"`..._noblocking.gif`.",
        "",
        "## How it was made",
        "",
        "- Sun positions and calibration targets: the real ones of AO36 in "
        "`benchmark_split-balanced_train-50_validation-20` (50 / 20 / 20).",
        "- Ground truth theta*: nominal kinematics plus a random perturbation (seed 20260921), "
        "same groups and bounds as the loss study (below).",
        "- Aim: for each sample, the motor positions that point theta*'s TRUE axis at the "
        "measured centroid of the real PAINT sample it is built from, so the spots spread over "
        "the target like AO36's real ones. The pipeline never uses the aim point (centre-free).",
        "- Image: ray-traced with the real deflectometry surface, AO36's calibrated sunshape "
        "(6.47 mrad), 100 rays, 25 surface points per facet. Centroid = centre of mass of the raw "
        "image (`focal_spot_enu`).",
        "- Two variants with the same theta* and motors: `defl_block` (neighbours block, aimed "
        "at the receiver) and `defl_free` (no neighbours).",
        "",
        "## Ground truth theta* (offset from nominal)",
        "",
        "| group | bound | values |",
        "|---|---|---|",
    ]
    units = {"rotation_rad": ("mrad", 1e3, "±5 mrad"), "translation_m": ("cm", 1e2, "±5 cm"),
             "actuator_angle_rad": ("mrad", 1e3, "±5 mrad"), "actuator_stroke_m": ("mm", 1e3, "0"),
             "actuator_offset_m": ("mm", 1e3, "±5 mm"), "base_position_m": ("cm", 1e2, "±10 cm")}
    names = {"rotation_rad": "joint tilts", "translation_m": "translations",
             "actuator_angle_rad": "actuator home angles a_i", "actuator_stroke_m": "actuator stroke b_i",
             "actuator_offset_m": "actuator offsets c_i", "base_position_m": "base position (e, n, u)"}
    for k, (u, sc, b) in units.items():
        t.append(f"| {names[k]} | {b} | " + ", ".join(f"{x * sc:.1f}" for x in theta[k]) + f" {u} |")
    t += [
        "",
        "Base position east and up (7.8, 7.9 cm) exceed the ±5 cm clamp training applies; widen "
        "it for this heliostat or that part of theta* is unreachable.",
        "",
        "## Contents",
        "",
        "Both variants share the sun positions, targets, aim points and motor positions; only "
        "the neighbours differ. Gap = centroid distance from theta*'s true axis on the target, "
        "over the slant range.",
        "",
        "| variant | split | n | aim point from target centre, median / max [cm] | blocked, "
        "median / max [%] | centroid-axis gap, median / max [mrad] |",
        "|---|---|---|---|---|---|",
    ]
    for variant, rows in by_variant.items():
        for sp in SPLITS:
            a = aim_d(rows, sp)
            t.append(f"| `{variant}` | {sp} | {len(a)} | {np.median(a):.0f} / {a.max():.0f} | "
                     f"{stat(rows, sp, 'blocked', 100)} | {stat(rows, sp, 'gap_mrad')} |")
    t += ["", "Layout: `<variant>/dataset/<split>/AO36/<nnnn>/{calibration_properties.json, "
          "flux_image.png}`; `calibration_properties.json` holds `target_area_index`, "
          "`incident_ray_direction`, `motor_position`, `focal_spot_enu` and `aim_point_enu`."]
    (DATASET / "DATASET.md").write_text("\n".join(t) + "\n")
    print(f"wrote {', '.join(str(o) for o in OUTS.values())} and {DATASET / 'DATASET.md'}")


if __name__ == "__main__":
    main()
