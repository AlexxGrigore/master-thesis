"""Explainer figure: how ARTIST's sun and ray tracer make a flux image, with BA72's real data.

What trace_rays does (ARTIST/artist/raytracing/heliostat_ray_tracer.py):
  1. ONE incoming direction per heliostat (the sun direction; the sun is at infinity, no rays are traced
     from the sun to the mirror)
  2. at every mirror surface point (4 facets x 25 x 25 = 2500), reflect that direction about the point's
     surface normal: the "preferred reflection direction"
  3. per surface point, send N rays (here 100) = the preferred direction rotated by small random angles
     (up, east) drawn from the sun distribution (Sun.get_distortions: Gaussian, std = sun size)
  4. intersect every ray with the target plane, weight it (Lambert cosine at the target, reflectivity,
     1 - blocked), and splat it bilinearly into the 256 x 256 bitmap

This script repeats steps 2-4 by hand with ARTIST's own tensors and functions and checks that the
histogram of the hits reproduces ARTIST's rendered flux.

Output: new_outputs/BA72/explain/artist_rays_*.png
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
import torch  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.raytracing import geometry  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402

OUT = gen._ROOT / "new_outputs" / "BA72" / "explain"
PHOTO = 0
SUN_MRAD = 3.68
SEED = 7
FACET_COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")


def main() -> None:
    set_logger_config()
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    cal = json.loads((sp.data_dir() / "dataset" / "train" / "BA72" / f"{PHOTO:04d}" /
                      "calibration_properties.json").read_text())
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    dev, hg = r.device, r.hg
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
    r.set_sunshape(SUN_MRAD)

    # ARTIST's own render, for the check
    flux_artist, _ = r.render(sun, [], None, False, seed=SEED, blur_sigma=0, aim_point=aim, target_index=tt)

    # the same steps by hand, with ARTIST's tensors
    with torch.no_grad():
        r._align(sun, aim)
        pts = hg.active_surface_points[0]                    # [2500, 4] world, mirror aligned
        nrm = hg.active_surface_normals[0]
        pref = geometry.reflect(incident_ray_directions=sun.unsqueeze(1), reflection_surface_normals=nrm[None])[0]
        light = r.scenario.light_sources.light_source_list[0]
        du, de = light.get_distortions(number_of_points=pts.shape[0], number_of_active_heliostats=1, random_seed=SEED)
        rt = HeliostatRayTracer(scenario=r.scenario, heliostat_group=hg, blocking_active=False, world_size=1,
                                rank=0, batch_size=1, random_seed=SEED)
        rays = rt.scatter_rays(distortion_u=du, distortion_e=de, original_ray_direction=pref[None]).ray_directions[0]
    pts, nrm, pref, rays = (t.cpu().numpy()[..., :3] for t in (pts, nrm, pref, rays))  # rays [100, 2500, 3]
    du, de = du[0].cpu().numpy() * 1000, de[0].cpu().numpy() * 1000

    planar = r.scenario.solar_tower.target_areas[0]
    c = r.scenario.solar_tower.get_centers_of_target_areas(
        target_area_indices=torch.tensor([tt], device=dev), device=dev).view(-1)[:3].cpu().numpy()
    n = planar.normals[tt, :3].cpu().numpy()
    n /= np.linalg.norm(n)
    e_ax = np.cross([0.0, 0.0, 1.0], n)
    e_ax /= np.linalg.norm(e_ax)
    u_ax = np.cross(n, e_ax)
    w, h = target_plate_dimensions(r.scenario, tt)

    def hit(p, d):  # rays from points p along d onto the target plane -> plate (right, up) [m]
        t = ((c - p) @ n) / (d @ n)
        q = p + t[..., None] * d
        return np.stack([(q - c) @ e_ax, (q - c) @ u_ax], axis=-1)

    hits_pref = hit(pts, pref)                                       # [2500, 2]
    hits_all = hit(pts[None], rays)                                  # [100, 2500, 2]
    facet = np.repeat(np.arange(4), pts.shape[0] // 4)
    j = int(np.argmin(np.linalg.norm(pts - pts.mean(0) - (pts[facet == 1].mean(0) - pts.mean(0)) * 0.5, axis=1)))
    hel_pos = hg.positions[r.hel_idx, :3].cpu().numpy()
    dist = float(np.linalg.norm(c - hel_pos))

    # own histogram vs ARTIST (both physical-up, plate coordinates)
    H, _, _ = np.histogram2d(hits_all[..., 1].ravel(), hits_all[..., 0].ravel(), bins=flux_artist.shape,
                             range=[[-h / 2, h / 2], [-w / 2, w / 2]])
    corr = float(np.corrcoef(H.ravel(), flux_artist.ravel())[0, 1])
    corr_flip = float(np.corrcoef(H[:, ::-1].ravel(), flux_artist.ravel())[0, 1])

    # ------------------------------------------------------------------ figure 1: the mechanism
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.28)

    ax = fig.add_subplot(gs[0, :2])  # schematic (not to scale)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("(a) what ARTIST computes (sketch, not to scale)", fontsize=11, loc="left")
    ax.add_patch(Circle((1.2, 6.0), 0.5, color="#F0C400"))
    ax.text(1.2, 5.1, "sun", ha="center", fontsize=10)
    mirror = np.array([[3.2, 2.4], [5.8, 3.4]])
    ax.plot(mirror[:, 0], mirror[:, 1], color="#444444", lw=5, solid_capstyle="butt")
    ax.text(4.5, 2.2, "mirror: 2500 surface points,\neach with its own normal", ha="center", va="top", fontsize=9)
    for s in np.linspace(0.15, 0.85, 4):
        p = mirror[0] + s * (mirror[1] - mirror[0])
        ax.add_patch(FancyArrowPatch(p + np.array([-2.3, 3.0]) * 0.55, p, arrowstyle="-|>", mutation_scale=10,
                                     color="#F0C400", lw=1.4, ls="--"))
        ax.plot(*p, "o", color="black", ms=4)
    ax.text(2.1, 4.6, "ONE sun direction for the whole heliostat\n(not traced: no rays from the sun)",
            fontsize=9, color="#9A7B00")
    p = mirror[0] + 0.6 * (mirror[1] - mirror[0])
    tgt_x = 15.0
    ax.plot([tgt_x, tgt_x], [3.0, 6.6], color="#444444", lw=6)
    ax.text(tgt_x, 6.8, "target", ha="center", fontsize=10)
    ax.add_patch(FancyArrowPatch(p, (tgt_x, 4.8), arrowstyle="-|>", mutation_scale=14, color="black", lw=2))
    ax.text(9.2, 4.55, "preferred reflection (mirror law)", fontsize=9, rotation=6)
    for a in np.random.default_rng(1).normal(0, 0.35, 12):
        ax.plot([p[0], tgt_x], [p[1], 4.8 + a], color="#D55E00", lw=0.7, alpha=0.8)
    ax.add_patch(Polygon([[tgt_x - 0.08, 4.1], [tgt_x - 0.08, 5.5], [tgt_x - 0.9, 4.8]], closed=True, alpha=0.0))
    ax.text(9.0, 1.6, "100 rays per surface point = the preferred direction\nturned by small random angles "
            "drawn from the sun\ndistribution (Gaussian, std = sun size)", fontsize=9, color="#D55E00")
    ax.text(0.2, 0.6, "Physically the sun's finite size spreads the light ARRIVING at each mirror point; a mirror turns "
            "that incoming cone into an\noutgoing cone of the same width. ARTIST puts the spread directly on the "
            "outgoing side: same result, fewer rays.", fontsize=9.5, color="#333333")

    ax = fig.add_subplot(gs[0, 2])  # mirror front view
    loc = (pts - pts.mean(0))
    m_ax1 = np.cross([0.0, 0.0, 1.0], nrm.mean(0))
    m_ax1 /= np.linalg.norm(m_ax1)
    m_ax2 = np.cross(nrm.mean(0) / np.linalg.norm(nrm.mean(0)), m_ax1)
    for f in range(4):
        sel = facet == f
        ax.scatter(loc[sel] @ m_ax1, loc[sel] @ m_ax2, s=2, color=FACET_COLORS[f], label=f"facet {f}")
    ax.plot(loc[j] @ m_ax1, loc[j] @ m_ax2, "*", color="black", ms=16, label="the point followed in (c), (d)")
    ax.set_aspect("equal")
    ax.set_title("(b) where rays start: BA72's 2500 mirror points\n(4 facets x 25 x 25, seen from the front)",
                 fontsize=10)
    ax.set_xlabel("[m]")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)

    ax = fig.add_subplot(gs[1, 0])  # the angle offsets of one point
    ax.scatter(de[:, j], du[:, j], s=12, color="#D55E00")
    ax.add_patch(Circle((0, 0), SUN_MRAD, fill=False, ls="--", color="black"))
    ax.set_aspect("equal")
    ax.set_xlim(-12, 12)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("east offset [mrad]")
    ax.set_ylabel("up offset [mrad]")
    ax.set_title(f"(c) the 100 random angle offsets for ONE mirror point\n(dashed: 1 std = sun size {SUN_MRAD} mrad)",
                 fontsize=10)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])  # target: one point's rays, and all preferred hits
    for f in range(4):
        sel = facet == f
        ax.scatter(hits_pref[sel, 0], hits_pref[sel, 1], s=1.5, color=FACET_COLORS[f], alpha=0.6)
    ax.scatter(hits_all[:, j, 0], hits_all[:, j, 1], s=10, color="#D55E00", label="100 rays of the starred point")
    ax.plot(*hits_pref[j], "*", color="black", ms=16, label="its preferred reflection")
    ax.scatter([], [], s=10, color="#888888", label="preferred reflection of all 2500 points\n(coloured by facet)")
    ax.set_xlim(-w / 2, w / 2)
    ax.set_ylim(-h / 2, h / 2)
    ax.set_aspect("equal")
    ax.set_xlabel("target, right [m]")
    ax.set_ylabel("target, up [m]")
    ax.set_title(f"(d) on the target, {dist:.0f} m away: each point's rays\nform a blob about "
                 f"{dist * SUN_MRAD / 1000:.1f} m wide (distance x sun size)", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")

    ax = fig.add_subplot(gs[1, 2])  # all rays = the flux
    ax.imshow(H, origin="lower", extent=(-w / 2, w / 2, -h / 2, h / 2), cmap="inferno")
    from scipy.ndimage import gaussian_filter
    fa = gaussian_filter(flux_artist, 4)
    ax.contour(np.linspace(-w / 2, w / 2, flux_artist.shape[1]), np.linspace(-h / 2, h / 2, flux_artist.shape[0]),
               fa / fa.max(), levels=[0.25, 0.5, 0.75], colors="#56B4E9", linewidths=1)
    ax.set_xlabel("target, right [m]")
    ax.set_ylabel("target, up [m]")
    ax.set_title(f"(e) all 250 000 hits counted per pixel = the flux image\n(blue: ARTIST's own render, "
                 f"correlation {corr:.3f})", fontsize=10)
    fig.suptitle("How ARTIST's sun works: rays start ON the mirror and go to the target (BA72, real surface, "
                 f"sun {SUN_MRAD} mrad)", fontsize=13)
    fig.savefig(OUT / "artist_rays_mechanism.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2: point sun * sun blob = spot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    Hp, _, _ = np.histogram2d(hits_pref[:, 1], hits_pref[:, 0], bins=64, range=[[-h / 2, h / 2], [-w / 2, w / 2]])
    blob = hits_all[:, :, :] - hits_pref[None]
    Hb, _, _ = np.histogram2d(blob[..., 1].ravel(), blob[..., 0].ravel(), bins=64, range=[[-h / 2, h / 2], [-w / 2, w / 2]])
    Hs, _, _ = np.histogram2d(hits_all[..., 1].ravel(), hits_all[..., 0].ravel(), bins=64,
                              range=[[-h / 2, h / 2], [-w / 2, w / 2]])
    var = lambda xy: float(np.var(xy[..., 0]) + np.var(xy[..., 1]))  # noqa: E731
    for ax, img, t in ((axes[0], Hp, f"(1) mirror image = spot for a POINT sun\n(one preferred ray per point) "
                                     f"spread {var(hits_pref):.2f} m$^2$"),
                       (axes[1], Hb, f"(2) sun blob = where one point's rays go,\nrelative to its preferred ray; "
                                     f"spread {var(blob):.2f} m$^2$"),
                       (axes[2], Hs, f"(3) spot = (1) blurred by (2)\nspread {var(hits_all):.2f} m$^2$ "
                                     f"(sum of the two: {var(hits_pref) + var(blob):.2f})")):
        ax.imshow(img, origin="lower", extent=(-w / 2, w / 2, -h / 2, h / 2), cmap="inferno")
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("target, right [m]")
    axes[0].set_ylabel("target, up [m]")
    fig.suptitle("Why spreads add (step 1): spot = mirror image blurred by the sun, so spread = a + k $\\sigma^2$",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "artist_rays_convolution.png", dpi=140)
    plt.close(fig)
    print(json.dumps({"distance_m": dist, "corr_with_artist": corr, "corr_if_flipped_lr": corr_flip,
                      "spread_mirror_m2": var(hits_pref), "spread_blob_m2": var(blob), "spread_spot_m2": var(hits_all),
                      "offset_std_mrad": [float(du.std()), float(de.std())]}, indent=1))


if __name__ == "__main__":
    main()
