"""Presentation figure: the flux centroid is NOT the true reflection axis.

Story
-----
The heliostat is commanded to a motor pair that, under the true kinematics,
sends its central reflected ray exactly at the target centre. The ray-traced
image of that same pose has its centre of mass somewhere else: the real
deflectometry surface aberrates the spot and the neighbours bite a chunk out
of it. Calibrating on the centroid therefore chases a moving observable, not
the axis we actually want to place.

The figure shows one pose: the preprocessed flux image, the true reflection
axis hit point, and the image centroid, with the gap annotated in metres and
in mrad of pointing error (gap / slant range).

Everything (world setup, blocking, sunshape, preprocessing) is reused from
`loss_axis_bias.py` so the numbers match the loss study.

Usage
-----
    python centroid_vs_true_axis_plot.py BA72 --check       # convention sanity check
    python centroid_vs_true_axis_plot.py BA72 --scan        # rank poses by the gap
    python centroid_vs_true_axis_plot.py BA72 --plot        # figure for the best pose
    python centroid_vs_true_axis_plot.py BA72 --plot --sample 12345
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here), str(_src / "artist_extensions")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.geometry.coordinates import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

import loss_axis_bias as lab  # noqa: E402
from heliostat_context import default_out_dir, looks_reachable, neighbourhood_dir  # noqa: E402
from validate_blocking_flux import load_train_sun_positions  # noqa: E402

log = logging.getLogger(__name__)

# Render quality for the figure (the scan uses the study's cheap settings).
PLOT_SURFACE_POINTS = 50
PLOT_RAYS = 30


def register_checkpoint(hid: str) -> None:
    """Let any heliostat with a Stage-1 checkpoint on disk be used, not just the study's ten."""
    if hid in lab.CHECKPOINTS:
        return
    root = _here.parents[2]
    for cand in (root / "outputs/new_mapping_function/all63_stage1" / hid / "stage1_checkpoint.pt",
                 root / "outputs/new_mapping_function" / f"{hid.lower()}_occlusion/stage1_only/stage1_checkpoint.pt",
                 root / "outputs/full_field_1277/stage1_only_ideal_surfaces" / hid / "stage1_checkpoint.pt"):
        if cand.exists():
            lab.CHECKPOINTS[hid] = cand
            log.info(f"{hid}: theta* from {cand.relative_to(root)}")
            return
    raise FileNotFoundError(f"no Stage-1 checkpoint found for {hid}")


def out_dir(hid: str) -> pathlib.Path:
    return default_out_dir(hid, "centroid_vs_true_axis")


def scan_path(hid: str) -> pathlib.Path:
    return out_dir(hid) / "gap_scan.json"


def truth_world(hid: str, device, surface_points: int, n_rays: int,
                blocking: bool = True) -> lab.World:
    """The study's truth world: real surface, calibrated sunshape, blocking optional."""
    from be25_centroid_scatter_no_blocking import calibrated_sunshape_std_mrad
    lab.SURFACE_POINTS = surface_points
    w = lab.World(hid, "real", blocking, calibrated_sunshape_std_mrad(hid), n_rays,
                  lab.DATA_SEED, device)
    w.load_theta()
    return w


def bitmap_extent(w: lab.World, shape) -> list[float]:
    """imshow extent in target-plane ENU metres, from the corner pixels themselves.

    Both bitmap axes are sign-flipped against world ENU inside
    `bitmap_coordinates_to_target_coordinates` (row 0 = physical top, column 0 =
    largest world e). Mapping the corners through the same function instead of
    re-deriving the flip by hand is what keeps the markers and the image in one
    frame -- this is the exact convention that has bitten this project before.
    """
    h, w_px = shape
    corners = torch.tensor([[0.0, 0.0], [w_px - 1.0, 0.0], [0.0, h - 1.0]], device=w.device)
    enu = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=corners, bitmap_resolution=w.bitmap_resolution,
        solar_tower=w.scenario.solar_tower,
        target_area_indices=w.tgt.expand(3), device=w.device)[:, :3].cpu().numpy()
    return [float(enu[0, 0]), float(enu[1, 0]), float(enu[0, 2]), float(enu[2, 2])]


def plate_origin(w: lab.World) -> np.ndarray:
    """ENU offset of the target plate's bottom-left corner.

    World `up` puts the plate ~36 m in the air, which is true but unreadable on an
    axis. Subtracting this puts (0, 0) at the corner of the plate, the convention
    the other target-plane plots in this project use.
    """
    planar = w.scenario.solar_tower.target_areas[0]
    width, height = planar.dimensions[w.target_index].tolist()
    c = w.target_center.cpu().numpy()
    return np.array([c[0] - width / 2.0, 0.0, c[2] - height / 2.0])


def pose_measurements(w: lab.World, key: int, sun: torch.Tensor):
    """Render one pose and return (flux, centroid ENU, axis hit ENU, slant range, blocked)."""
    motors = w.motors_for(sun)
    with torch.no_grad():
        flux, bf, cap = w.render(key, sun, motors, capture=True)
        e_px = cap["bitmap_e"][0].mean(dim=0).cpu().numpy()
        u_px = cap["bitmap_u"][0].mean(dim=0).cpu().numpy()
        if not looks_reachable(e_px, u_px) or float(flux.sum()) <= 0:
            return None
        flux_p = lab.preprocess(flux)
        centroid = w.centroid_enu(flux_p)[:3]
        _, hit = w.reflection_axis(sun.view(1, 4), motors)
        origin = w.kin.active_heliostat_positions[0, :3]
        dist = float((hit[0] - origin).norm())
    return flux_p.cpu(), centroid.cpu().numpy(), hit[0].cpu().numpy(), dist, bf


# --------------------------------------------------------------------------- #
def check(hid: str, device) -> None:
    """Ideal surface, no blocking, pinpoint sun: centroid must land on the axis."""
    lab.SURFACE_POINTS = PLOT_SURFACE_POINTS
    nb = neighbourhood_dir(hid)
    path = next((q for q in (nb / "scenario_ideal_matched.h5", nb / "scenario_ideal.h5") if q.exists()), None)
    if path is None:  # not every heliostat has an ideal scenario; the real one still pins the axes
        log.info(f"{hid}: no ideal scenario, checking against the real surface (expect a few cm)")
    w = lab.World.__new__(lab.World)
    lab.World.__init__(w, hid, "ideal" if path else "real", False, 0.05, PLOT_RAYS,
                       lab.MODEL_SEED, device)
    w.load_theta()
    samples = load_train_sun_positions()
    s = samples[len(samples) // 2]
    sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    motors = w.motors_for(sun, offset_enu=(0.6, 0.0, 0.9))
    with torch.no_grad():
        flux, _ = w.render(0, sun, motors)
        c = w.centroid_enu(lab.preprocess(flux))[:3]
        _, hit = w.reflection_axis(sun.view(1, 4), motors)
    gap = float((c - hit[0]).norm())
    log.info(f"axis hit  : {hit[0].cpu().numpy().round(3)}")
    log.info(f"centroid  : {c.cpu().numpy().round(3)}")
    log.info(f"|gap|     : {gap:.3f} m  -> {'OK' if gap < 0.1 else 'CONVENTION PROBLEM'}")


def scan(hid: str, device, limit: int, blocking: bool = True) -> None:
    w = truth_world(hid, device, lab.SURFACE_POINTS, lab.DATA_RAYS, blocking)
    recs = []
    for i, s in enumerate(load_train_sun_positions()[:limit]):
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        m = pose_measurements(w, i, sun)
        if m is None:
            continue
        _, c, hit, dist, bf = m
        gap_m = float(np.linalg.norm(c - hit))
        recs.append({"key": i, "sample_id": s["sample_id"], "gap_m": gap_m,
                     "gap_mrad": gap_m / dist * 1000.0, "blocked": bf,
                     "sun_az": s["sun_azimuth_deg"], "sun_el": s["sun_elevation_deg"],
                     "d_e": float(c[0] - hit[0]), "d_u": float(c[2] - hit[2])})
        log.info(f"[{len(recs):3d}] sample {s['sample_id']} az={s['sun_azimuth_deg']:6.1f} "
                 f"el={s['sun_elevation_deg']:5.1f} blocked={bf*100:5.1f}%  "
                 f"gap={gap_m:.3f} m ({recs[-1]['gap_mrad']:.2f} mrad)")
    recs.sort(key=lambda r: -r["gap_m"])
    out_dir(hid).mkdir(parents=True, exist_ok=True)
    if blocking:
        scan_path(hid).write_text(json.dumps(recs, indent=1))
    else:
        (out_dir(hid) / "gap_scan_no_blocking.json").write_text(json.dumps(recs, indent=1))
    g = np.array([r["gap_mrad"] for r in recs])
    log.info(f"gap over {len(g)} poses: mean {g.mean():.3f}, median {np.median(g):.3f}, "
             f"max {g.max():.3f} mrad")
    log.info(f"wrote {scan_path(hid)}")
    log.info("top 5 by gap:")
    for r in recs[:5]:
        log.info(f"  sample {r['sample_id']} gap={r['gap_m']:.3f} m ({r['gap_mrad']:.2f} mrad) "
                 f"blocked={r['blocked']*100:.1f}% az={r['sun_az']:.0f} el={r['sun_el']:.0f}")


def flux_support_box(flux: np.ndarray, ext: list[float], level: float = 0.05):
    """Bounding box (in ENU metres) of the pixels above `level` * peak."""
    m = flux >= level * flux.max()
    rows, cols = np.where(m)
    h, w = flux.shape
    e = ext[0] + (np.array([cols.min(), cols.max()]) / (w - 1)) * (ext[1] - ext[0])
    u = ext[2] + (np.array([rows.min(), rows.max()]) / (h - 1)) * (ext[3] - ext[2])
    return float(e.min()), float(e.max()), float(u.min()), float(u.max())


LABEL_COLOR = "black"


def _markers(ax, c, hit, gap_m, gap_mrad, label_gap: bool) -> None:
    ax.plot([hit[0], c[0]], [hit[2], c[2]], "-", c=LABEL_COLOR, lw=1.8, zorder=5)
    ax.scatter([hit[0]], [hit[2]], marker="+", s=400, c="#00e5ff", linewidths=3.0, zorder=6,
               label="true reflection axis")
    ax.scatter([c[0]], [c[2]], marker="x", s=300, c="#39ff14", linewidths=3.0, zorder=6,
               label="flux centroid")
    if label_gap:
        ax.annotate(f"{gap_m*100:.0f} cm  =  {gap_mrad:.2f} mrad",
                    xy=((hit[0] + c[0]) / 2, (hit[2] + c[2]) / 2), xytext=(0, 18),
                    textcoords="offset points", color=LABEL_COLOR, fontsize=14,
                    fontweight="bold", ha="center", zorder=7)


def plot(hid: str, device, sample_id: str | None, zoom: float,
         blocking: bool = True) -> None:
    path = scan_path(hid)
    nb = out_dir(hid) / "gap_scan_no_blocking.json"
    if not blocking and nb.exists():
        path = nb  # the unoccluded ranking is a different ranking
    recs = json.loads(path.read_text())
    rec = recs[0] if sample_id is None else next(r for r in recs if r["sample_id"] == sample_id)
    s = load_train_sun_positions()[rec["key"]]
    assert s["sample_id"] == rec["sample_id"]

    w = truth_world(hid, device, PLOT_SURFACE_POINTS, PLOT_RAYS, blocking)
    sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    flux, c, hit, dist, bf = pose_measurements(w, rec["key"], sun)
    flux = flux.numpy()
    gap_m = float(np.linalg.norm(c - hit))
    gap_mrad = gap_m / dist * 1000.0
    log.info(f"sample {s['sample_id']}: gap={gap_m:.3f} m ({gap_mrad:.2f} mrad), blocked={bf*100:.1f}%, "
             f"d_e={c[0]-hit[0]:+.3f} m, d_u={c[2]-hit[2]:+.3f} m, slant={dist:.0f} m")

    org = plate_origin(w)
    c, hit = c - org, hit - org
    ext = bitmap_extent(w, flux.shape)
    ext = [ext[0] - org[0], ext[1] - org[0], ext[2] - org[2], ext[3] - org[2]]
    img = flux / flux.max()
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13.5, 6.2))

    e_grid = np.linspace(ext[0], ext[1], flux.shape[1])
    u_grid = np.linspace(ext[2], ext[3], flux.shape[0])
    for ax in (ax_full, ax_zoom):
        ax.imshow(img, cmap="inferno", origin="lower", extent=ext, aspect="equal",
                  interpolation="bilinear")
        # iso-flux lines: the eye can then see the spot is not symmetric about the axis
        ax.contour(e_grid, u_grid, img, levels=[0.3, 0.6, 0.9], colors="white",
                   linewidths=0.7, alpha=0.55, zorder=3)
        ax.set_xlabel("east on target plate [m]")
    ax_full.set_ylabel("up on target plate [m]")

    e0, e1, u0, u1 = flux_support_box(flux, ext)
    pad = 0.15 * max(e1 - e0, u1 - u0)
    ax_full.set_xlim(e0 - pad, e1 + pad)
    ax_full.set_ylim(u0 - pad, u1 + pad)
    _markers(ax_full, c, hit, gap_m, gap_mrad, label_gap=False)
    ax_full.set_title("whole flux spot")

    span = max(zoom, gap_m * 4.0)
    mid_e, mid_u = (hit[0] + c[0]) / 2, (hit[2] + c[2]) / 2
    ax_zoom.set_xlim(mid_e - span, mid_e + span)
    ax_zoom.set_ylim(mid_u - span, mid_u + span)
    _markers(ax_zoom, c, hit, gap_m, gap_mrad, label_gap=True)
    ax_zoom.set_title("zoom")

    # outline the zoom window on the full view
    ax_full.add_patch(plt.Rectangle((mid_e - span, mid_u - span), 2 * span, 2 * span,
                                    fill=False, ec="white", lw=1.0, ls="--", zorder=4))

    leg = ax_full.legend(loc="upper right", framealpha=0.85)
    for t in leg.get_texts():
        t.set_fontsize(12)
    scene = (f"{bf*100:.0f} % of rays blocked by neighbours" if blocking
             else "no neighbours, nothing blocked")
    fig.suptitle(f"{hid}: flux centroid against the true reflection axis   "
                 f"(gap {gap_m*100:.0f} cm = {gap_mrad:.2f} mrad)\n"
                 f"sun az {s['sun_azimuth_deg']:.0f} deg, el {s['sun_elevation_deg']:.0f} deg, "
                 f"{scene}, real deflectometry surface",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_dir(hid).mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        tag = "" if blocking else "_no_blocking"
        path = out_dir(hid) / f"centroid_vs_true_axis_{s['sample_id']}{tag}.{suffix}"
        fig.savefig(path, dpi=200)
        log.info(f"wrote {path}")


def compare(hid: str, device, sample_id: str | None, zoom: float) -> None:
    """Same pose with and without the neighbours: the gap only opens up when they block."""
    recs = json.loads(scan_path(hid).read_text())
    rec = recs[0] if sample_id is None else next(r for r in recs if r["sample_id"] == sample_id)
    s = load_train_sun_positions()[rec["key"]]
    sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

    panels = []
    for blocking in (False, True):
        w = truth_world(hid, device, PLOT_SURFACE_POINTS, PLOT_RAYS, blocking)
        flux, c, hit, dist, bf = pose_measurements(w, rec["key"], sun)
        flux = flux.numpy()
        gap_m = float(np.linalg.norm(c - hit))
        org = plate_origin(w)
        ext = bitmap_extent(w, flux.shape)
        panels.append({"flux": flux, "c": c - org, "hit": hit - org, "bf": bf, "gap_m": gap_m,
                       "gap_mrad": gap_m / dist * 1000.0,
                       "ext": [ext[0] - org[0], ext[1] - org[0], ext[2] - org[2], ext[3] - org[2]]})
        log.info(f"blocking={blocking}: blocked={bf*100:.1f}%  gap={gap_m*100:.1f} cm "
                 f"({panels[-1]['gap_mrad']:.2f} mrad)")

    # one window for both panels, centred on the axis, so the shift is directly comparable
    hit = panels[0]["hit"]
    span = max(zoom, max(p["gap_m"] for p in panels) * 4.0)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    titles = ("no blocking", "with neighbour blocking")
    for ax, p_, title in zip(axes, panels, titles):
        img = p_["flux"] / p_["flux"].max()
        e_grid = np.linspace(p_["ext"][0], p_["ext"][1], img.shape[1])
        u_grid = np.linspace(p_["ext"][2], p_["ext"][3], img.shape[0])
        ax.imshow(img, cmap="inferno", origin="lower", extent=p_["ext"], aspect="equal",
                  interpolation="bilinear")
        ax.contour(e_grid, u_grid, img, levels=[0.3, 0.6, 0.9], colors="white",
                   linewidths=0.7, alpha=0.55, zorder=3)
        _markers(ax, p_["c"], p_["hit"], p_["gap_m"], p_["gap_mrad"], label_gap=True)
        ax.set_xlim(hit[0] - span, hit[0] + span)
        ax.set_ylim(hit[2] - span, hit[2] + span)
        ax.set_xlabel("east on target plate [m]")
        ax.set_title(f"{title}  ({p_['bf']*100:.0f} % of rays blocked)")
    axes[0].set_ylabel("up on target plate [m]")
    leg = axes[0].legend(loc="upper right", framealpha=0.85)
    for t in leg.get_texts():
        t.set_fontsize(12)
    fig.suptitle(f"{hid}: the neighbours, not the mirror, move the centroid off the axis\n"
                 f"sun az {s['sun_azimuth_deg']:.0f} deg, el {s['sun_elevation_deg']:.0f} deg, "
                 f"real deflectometry surface, same pose in both panels", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_dir(hid).mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = out_dir(hid) / f"centroid_vs_true_axis_compare_{s['sample_id']}.{suffix}"
        fig.savefig(path, dpi=200)
        log.info(f"wrote {path}")


def decompose(hid: str, device, sample_id: str | None) -> None:
    """Split the gap into its two causes: the real surface, and neighbour blocking."""
    recs = json.loads(scan_path(hid).read_text())
    rec = recs[0] if sample_id is None else next(r for r in recs if r["sample_id"] == sample_id)
    s = load_train_sun_positions()[rec["key"]]
    sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
    from be25_centroid_scatter_no_blocking import apply_sunshape, calibrated_sunshape_std_mrad
    cal = calibrated_sunshape_std_mrad(hid)
    lab.SURFACE_POINTS = PLOT_SURFACE_POINTS
    log.info(f"sample {s['sample_id']} (az {s['sun_azimuth_deg']:.0f}, el {s['sun_elevation_deg']:.0f})")
    nb = neighbourhood_dir(hid)
    surfaces = ["real"]
    if (nb / "scenario_ideal_matched.h5").exists() or (nb / "scenario_ideal.h5").exists():
        surfaces.append("ideal")  # not every heliostat has an ideal scenario on disk
    for surface in surfaces:
        for blocking in (True, False):
            w = lab.World.__new__(lab.World)
            lab.World.__init__(w, hid, surface, blocking, cal, PLOT_RAYS, lab.DATA_SEED, device)
            w.load_theta()
            m = pose_measurements(w, rec["key"], sun)
            _, c, hit, dist, bf = m
            gap = float(np.linalg.norm(c - hit))
            log.info(f"  surface={surface:5s} blocking={str(blocking):5s} blocked={bf*100:5.1f}%  "
                     f"gap={gap*100:5.1f} cm ({gap/dist*1000:.2f} mrad)  "
                     f"d_e={c[0]-hit[0]:+.3f} d_u={c[2]-hit[2]:+.3f}")


def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, force=True, format="%(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("heliostat")
    p.add_argument("--check", action="store_true")
    p.add_argument("--scan", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--decompose", action="store_true")
    p.add_argument("--compare", action="store_true",
                   help="side by side: same pose with and without neighbour blocking")
    p.add_argument("--no-blocking", action="store_true",
                   help="render --plot without the neighbours")
    p.add_argument("--sample", default=None)
    p.add_argument("--limit", type=int, default=40, help="sun samples to scan")
    p.add_argument("--preproc", default="denoise", choices=["blur", "denoise"],
                   help="denoise = the interpolate/blur/normalise pipeline used in the loss study")
    p.add_argument("--preproc-sigma", type=float, default=lab.PREPROC_SIGMA)
    p.add_argument("--label-color", default="black",
                   help="colour of the gap label and connector")
    p.add_argument("--zoom", type=float, default=0.9, help="half-width of the view [m]")
    args = p.parse_args()
    device = get_device()
    register_checkpoint(args.heliostat)
    lab.PREPROC = args.preproc
    globals()["LABEL_COLOR"] = args.label_color
    lab.PREPROC_SIGMA = args.preproc_sigma
    if args.check:
        check(args.heliostat, device)
    if args.scan:
        scan(args.heliostat, device, args.limit, not args.no_blocking)
    if args.decompose:
        decompose(args.heliostat, device, args.sample)
    if args.compare:
        compare(args.heliostat, device, args.sample, args.zoom)
    if args.plot:
        plot(args.heliostat, device, args.sample, args.zoom, not args.no_blocking)


if __name__ == "__main__":
    main()
