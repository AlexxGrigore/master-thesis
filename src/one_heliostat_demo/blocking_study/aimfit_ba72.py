"""Per-photo fit of aim point + sun size (+ blocker tilt) by KL divergence, and where the beam axis really hits.

For every calibration photo, find the ideal-heliostat aim point (right/up offset on the target
plate from the measured spot centre) and the sun size whose rendered flux image best matches the
photo (KL divergence of the unit-sum images). The fitted aim point is where the model thinks the
heliostat's reflection axis hits the target; the measured centroid is pulled off that axis by the
mirror surface, by the plate edge and by blocking.

Two model variants per photo:
  no_block    aim (right, up on the plate) + sun size
  with_block  the same + the tilt of BA72's three real blockers (AZ70, AZ71, BA71, tilted together
              towards the beam path, as the blockmix dataset does); the KL gain over no_block is the
              blocking-detection signal

Search: Nelder-Mead on the 3 / 4 numbers with FIXED random rays (a deterministic objective;
ARTIST's sun distortions have no gradient path to the sun size).

Test data (simulated, truth known): the draw-0 blockmix mix50 TRAIN photos (25 clean, 24 blocked);
the dataset stores the true reflection-axis aim point (``aim_point_enu``). Reported per photo:
distance of the measured centroid and of each fitted aim point to the true axis hit [mrad, via
the slant range], fitted sun size (truth 3.36 mrad), fitted blocking, KL gain.

Outputs (new_outputs/BA72/aimfit/): aimfit_records.json, aimfit_gallery.png,
aimfit_axis_error.png, aimfit_arrow_map.png.

Usage
-----
    python aimfit_ba72.py [--max-photos N]
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import set_logger_config  # noqa: E402

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces,
)
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger("aimfit")

DRAW = 0
SEED = 777               # fixed rays: the objective is deterministic
SMOOTH_PX = 1.5
KL_FLOOR = 1e-9
SUN_BOUNDS = (1.5, 6.0)
STEP = {"e": 0.15, "u": 0.15, "sun": 0.3, "tilt": 0.25}
MAX_EVALS = {"no_block": 120, "with_block": 220}
OUT = gen._ROOT / "new_outputs" / "BA72" / "aimfit"
TRUE_SUN = CALIBRATED_SUNSHAPE_STD_MRAD
COLORS = {"centroid": "#FFFFFF", "no_block": "#56B4E9", "with_block": "#E69F00", "true": "#009E73"}


def unit(img: np.ndarray) -> np.ndarray:
    s = gaussian_filter(np.clip(img, 0.0, None), SMOOTH_PX)
    return s / max(s.sum(), 1e-30)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    m = p > 0
    return float((p[m] * np.log(p[m] / (q[m] + KL_FLOOR))).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-photos", type=int, default=None)
    ap.add_argument("--plots-only", action="store_true", help="redraw the plots from aimfit_records.json")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.plots_only:
        records = json.loads((OUT / "aimfit_records.json").read_text())
        plot_gallery(records, bm.root(DRAW) / "mix50" / "dataset" / "train" / "BA72")
        plot_axis_error(records)
        plot_arrow_map(records)
        return

    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    hg, dev = r.hg, r.device
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    split = bm.root(DRAW) / "mix50" / "dataset" / "train" / "BA72"
    truth = {x["train_index"]: x for x in
             json.loads((bm.root(DRAW) / "mix50" / "blocking_report.json").read_text())["samples"]}
    photos = sorted(split.iterdir())[: args.max_photos]
    records, t0 = [], time.time()
    plate_axes: dict[int, np.ndarray] = {}

    for d in photos:
        k = int(d.name)
        cal = json.loads((d / "calibration_properties.json").read_text())
        gt = unit(np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float64) / 255.0))
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
        centroid = np.array(cal["focal_spot_enu"][:3])
        true_aim = np.array(cal["aim_point_enu"][:3])
        slant = float(np.linalg.norm(true_aim - hel_pos.numpy()))

        # Plate axes in world coordinates: horizontal in the plate (points WEST for these north-facing
        # plates; it is the image's +column direction, verified by render) and vertical (up = +row).
        if tt not in plate_axes:
            planar = r.scenario.solar_tower.target_areas[0]
            nrm = planar.normals[tt, :3].detach().cpu().numpy()
            nrm = nrm / np.linalg.norm(nrm)
            up = np.array([0.0, 0.0, 1.0])
            e_ax = np.cross(up, nrm)
            e_ax /= np.linalg.norm(e_ax)
            u_ax = np.cross(nrm, e_ax)
            plate_axes[tt] = np.stack([e_ax, u_ax])
        axes2 = plate_axes[tt]

        def aim_world(e: float, u: float) -> np.ndarray:
            return centroid + e * axes2[0] + u * axes2[1]

        blockers = [b for b in identify_blockers(r.scenario, hg, r.hel_idx, sun[0], tt,
                                                 torch.tensor(list(centroid) + [1.0], dtype=torch.float,
                                                              device=dev).view(1, 4), dev)
                    if hg.names[b] in bm.REAL_BLOCKERS]
        with torch.no_grad():
            base_surf = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)

        def render(e: float, u: float, sun_mrad: float, tilt: float | None) -> tuple[np.ndarray, float]:
            aim = aim_world(e, u)
            r.set_sunshape(float(np.clip(sun_mrad, *SUN_BOUNDS)))
            aim_t = torch.tensor(list(aim) + [1.0], dtype=torch.float, device=dev).view(1, 4)
            surf = None
            if tilt is not None and blockers:
                surf = base_surf.clone()
                rot = blocker_rotation_facing_direction(torch.tensor(aim, dtype=torch.float) - hel_pos,
                                                        float(np.clip(tilt, 0.0, 1.0)))
                for row in blockers:
                    surf[row] = manually_rotated_surfaces(hg, row, rot).to(dev)
            f, bf = r.render(sun, [], None, surf is not None, seed=SEED, blur_sigma=0, aim_point=aim_t,
                             target_index=tt, surfaces=surf)
            m = f.max()
            f = np.round(f / m * 255) / 255 if m > 0 else f  # 8-bit, like the photos
            return unit(f), bf * 100.0

        rec = {"train_index": k, "truly_blocked": k in truth, "true_blocked_pct": truth[k]["blocked_pct"] if k in truth else 0.0,
               "target": tt, "slant_m": slant,
               "px_m": [float(v) / 255.0 for v in target_plate_dimensions(r.scenario, tt)],
               "sun_azimuth_deg": float(np.degrees(np.arctan2(-sun[0, 0].item(), -sun[0, 1].item())) % 360),
               "sun_elevation_deg": float(np.degrees(np.arcsin(-sun[0, 2].item()))),
               "centroid_err_mrad": float(np.linalg.norm(centroid - true_aim) / slant * 1000),
               "true_offset_plate_m": (axes2 @ (true_aim - centroid)).tolist()}

        for variant in ("no_block", "with_block"):
            if variant == "with_block" and not blockers:
                rec[variant] = None
                continue

            def objective(x: np.ndarray) -> float:
                pred, _ = render(x[0], x[1], x[2], x[3] if variant == "with_block" else None)
                return kl(gt, pred)

            x0 = [0.0, 0.0, TRUE_SUN] + ([0.6] if variant == "with_block" else [])
            simplex = [x0] + [list(np.array(x0) + np.eye(len(x0))[i] * [STEP["e"], STEP["u"], STEP["sun"],
                                                                          STEP["tilt"]][: len(x0)]) for i in range(len(x0))]
            res = minimize(objective, x0, method="Nelder-Mead",
                           options={"initial_simplex": simplex, "maxfev": MAX_EVALS[variant], "xatol": 2e-3,
                                    "fatol": 1e-6})
            x = res.x
            aim = aim_world(x[0], x[1])
            _, bf = render(x[0], x[1], x[2], x[3] if variant == "with_block" else None)
            rec[variant] = {"kl": float(res.fun), "evals": int(res.nfev), "offset_plate_m": [float(x[0]), float(x[1])],
                            "sun_mrad": float(np.clip(x[2], *SUN_BOUNDS)),
                            "tilt": float(np.clip(x[3], 0, 1)) if variant == "with_block" else None,
                            "blocked_pct": bf if variant == "with_block" else 0.0,
                            "aim_err_mrad": float(np.linalg.norm(aim - true_aim) / slant * 1000)}
        if rec["with_block"] is not None:
            rec["kl_gain"] = (rec["no_block"]["kl"] - rec["with_block"]["kl"]) / rec["no_block"]["kl"]
        records.append(rec)
        wb = rec["with_block"]
        log.info(f"#{k:02d} {'B' if rec['truly_blocked'] else '-'} true {rec['true_blocked_pct']:4.1f}% | "
                 f"axis err: centroid {rec['centroid_err_mrad']:.3f} no_block {rec['no_block']['aim_err_mrad']:.3f} "
                 + (f"with_block {wb['aim_err_mrad']:.3f} (fit {wb['blocked_pct']:.1f}%, gain {rec['kl_gain']:+.2f})"
                    if wb else "")
                 + f" | sun {rec['no_block']['sun_mrad']:.2f} ({time.time() - t0:.0f}s)")
        (OUT / "aimfit_records.json").write_text(json.dumps(records, indent=1))

    r.set_sunshape(TRUE_SUN)
    summarise(records)
    plot_gallery(records, split)
    plot_axis_error(records)
    plot_arrow_map(records)
    log.info(f"wrote {OUT}")


def summarise(records: list[dict]) -> None:
    for name, group in (("clean", [x for x in records if not x["truly_blocked"]]),
                        ("blocked", [x for x in records if x["truly_blocked"]])):
        if not group:
            continue
        med = lambda key: float(np.median([x[key]["aim_err_mrad"] for x in group if x.get(key)]))  # noqa: E731
        log.info(f"{name:7} n={len(group)}: axis error median [mrad] centroid "
                 f"{np.median([x['centroid_err_mrad'] for x in group]):.3f} | fit no_block {med('no_block'):.3f} | "
                 f"fit with_block {med('with_block'):.3f} | sun no_block median "
                 f"{np.median([x['no_block']['sun_mrad'] for x in group]):.2f} (truth {TRUE_SUN}) | KL gain median "
                 f"{np.median([x['kl_gain'] for x in group if 'kl_gain' in x]):+.3f}")


def _to_px(offset_m: np.ndarray, mu_px: np.ndarray, px_m: np.ndarray) -> np.ndarray:
    # plate offset (right, up) [m] -> image (col, row) for an origin="lower" display
    return mu_px + np.array([offset_m[0], offset_m[1]]) / px_m


def plot_gallery(records: list[dict], split: pathlib.Path, n_each: int = 4) -> None:
    clean = [x for x in records if not x["truly_blocked"]]
    blocked = sorted([x for x in records if x["truly_blocked"]], key=lambda x: -x["true_blocked_pct"])
    picks = clean[:: max(1, len(clean) // n_each)][:n_each] + blocked[:: max(1, len(blocked) // n_each)][:n_each]
    fig, axes = plt.subplots(2, n_each, figsize=(4.2 * n_each, 10.0), squeeze=False)
    for ax, rec in zip(axes.ravel(), picks):
        img = np.flipud(np.asarray(Image.open(split / f"{rec['train_index']:04d}" / "flux_image.png"), dtype=float))
        h, w = img.shape
        px_m = np.array(rec["px_m"])
        rows, cols = np.indices(img.shape)
        mu = np.array([(cols * img).sum() / img.sum(), (rows * img).sum() / img.sum()])
        # The flip makes row index grow upward; e grows with column.
        ax.imshow(img, cmap="inferno", origin="lower")
        pts = {"centroid": mu, "true": _to_px(np.array(rec["true_offset_plate_m"]), mu, px_m),
               "no_block": _to_px(np.array(rec["no_block"]["offset_plate_m"]), mu, px_m)}
        if rec.get("with_block"):
            pts["with_block"] = _to_px(np.array(rec["with_block"]["offset_plate_m"]), mu, px_m)
        span = 35  # zoom on the spot centre: the offsets are only a few pixels
        ax.set_xlim(mu[0] - span, mu[0] + span)
        ax.set_ylim(mu[1] - span, mu[1] + span)
        ax.plot(*pts["true"], "o", ms=14, mfc="none", mec=COLORS["true"], mew=3)
        ax.plot(*pts["centroid"], "x", ms=12, color=COLORS["centroid"], mew=3)
        ax.plot(*pts["no_block"], "+", ms=16, color=COLORS["no_block"], mew=3)
        if "with_block" in pts:
            ax.plot(*pts["with_block"], "+", ms=16, color=COLORS["with_block"], mew=3)
        ax.set_xticks([]), ax.set_yticks([])
        tag = f"blocked {rec['true_blocked_pct']:.0f} %" if rec["truly_blocked"] else "clean"
        ax.set_title(f"photo #{rec['train_index']} ({tag})\nto true axis: centroid {rec['centroid_err_mrad']:.2f}, "
                     f"fit {rec['no_block']['aim_err_mrad']:.2f}"
                     + (f" / {rec['with_block']['aim_err_mrad']:.2f}" if rec.get("with_block") else "") + " mrad",
                     fontsize=10)
    handles = [plt.Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=COLORS["true"], mew=3,
                          label="true beam axis"),
               plt.Line2D([], [], ls="none", marker="x", ms=10, color="#444444", mew=3, label="measured spot centre"),
               plt.Line2D([], [], ls="none", marker="+", ms=13, color=COLORS["no_block"], mew=3,
                          label="fitted aim (aim + sun size)"),
               plt.Line2D([], [], ls="none", marker="+", ms=13, color=COLORS["with_block"], mew=3,
                          label="fitted aim (+ blocker tilt)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=12, frameon=False)
    fig.suptitle("BA72 (simulated, truth known): where the beam axis really hits vs the measured spot centre\n"
                 "top: clean photos, bottom: blocked photos", fontsize=14)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.08, hspace=0.28, wspace=0.08)
    fig.savefig(OUT / "aimfit_gallery.png", dpi=150)
    plt.close(fig)


def plot_axis_error(records: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (name, group) in zip(axes, (("clean photos", [x for x in records if not x["truly_blocked"]]),
                                        ("blocked photos", [x for x in records if x["truly_blocked"]]))):
        cols = [("measured centre", [x["centroid_err_mrad"] for x in group], "#999999"),
                ("fit: aim + sun", [x["no_block"]["aim_err_mrad"] for x in group], COLORS["no_block"]),
                ("fit: + blocker tilt", [x["with_block"]["aim_err_mrad"] for x in group if x.get("with_block")],
                 COLORS["with_block"])]
        for i, (label, vals, color) in enumerate(cols):
            jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(vals))
            ax.scatter(i + jitter, vals, s=28, color=color, edgecolor="black", lw=0.4, zorder=3)
            ax.hlines(np.median(vals), i - 0.3, i + 0.3, color="black", lw=2, zorder=4)
        for x in group:  # connect each photo across the three estimates
            ys = [x["centroid_err_mrad"], x["no_block"]["aim_err_mrad"]] + (
                [x["with_block"]["aim_err_mrad"]] if x.get("with_block") else [])
            ax.plot(range(len(ys)), ys, color="#cccccc", lw=0.6, zorder=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels([c[0] for c in cols])
        ax.set_title(f"{name} (n = {len(group)}); bar = median")
        ax.set_ylabel("distance to the true beam axis [mrad]")
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("How close does each estimate get to where the beam axis really hits the target?", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "aimfit_axis_error.png", dpi=150)
    plt.close(fig)


def plot_arrow_map(records: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    scale = 18.0  # degrees of the plot per mrad of offset
    ends = []
    for x in records:
        az, el, s = x["sun_azimuth_deg"], x["sun_elevation_deg"], x["slant_m"]
        true = np.array(x["true_offset_plate_m"]) / s * 1000
        fit = np.array((x["with_block"] or x["no_block"])["offset_plate_m"]) / s * 1000
        ax.annotate("", xy=(az + true[0] * scale, el + true[1] * scale), xytext=(az, el),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS["true"], lw=2.2, alpha=0.85))
        ax.annotate("", xy=(az + fit[0] * scale, el + fit[1] * scale), xytext=(az, el),
                    arrowprops=dict(arrowstyle="-|>", color="#1F2933", lw=1.2, ls="--"))
        ax.plot(az, el, "o", ms=6, color="#D55E00" if x["truly_blocked"] else "#999999", zorder=3)
        ends += [(az, el), (az + true[0] * scale, el + true[1] * scale), (az + fit[0] * scale, el + fit[1] * scale)]
    ends = np.array(ends)  # annotate() does not extend the axes, so set the limits from the arrow tips
    ax.set_xlim(ends[:, 0].min() - 5, ends[:, 0].max() + 5)
    ax.set_ylim(min(ends[:, 1].min(), 8) - 3, ends[:, 1].max() + 3)
    ax.plot([], [], color=COLORS["true"], lw=2.2, label="measured centre -> true beam axis")
    ax.plot([], [], color="#1F2933", lw=1.2, ls="--", label="measured centre -> fitted aim")
    ax.plot([], [], "o", color="#D55E00", label="blocked photo")
    ax.plot([], [], "o", color="#999999", label="clean photo")
    ax.plot([140, 140 + scale * 0.5], [8, 8], color="black", lw=2)
    ax.text(140 + scale * 0.25, 9, "0.5 mrad", ha="center", fontsize=10)
    ax.set_xlabel("sun azimuth [deg]")
    ax.set_ylabel("sun elevation [deg]")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_title("BA72 (simulated): offset from the measured spot centre to the beam axis, per photo, over the day\n"
                 "(arrow = direction on the target plate as seen in the image: right, up)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "aimfit_arrow_map.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
