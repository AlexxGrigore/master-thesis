"""Picture of how blockers are found for one photo: the geometric cone test, then the measured screen.

Real geometry of one BA72 calibration photo (default photo 40, a train photo):

  cone_geometry.png  (a) top view and (b) side view of the reflected beam (lines from mirror
                     points to the target plate) with every neighbour's reach (mirror radius +
                     0.75 m margin); (c) each neighbour's closest distance to the beam vs its reach,
                     which is the whole cone test.
  cone_measure.png   (d) extra light each cone candidate removes as it is tilted from upright (0)
                     to flat (1); (e) flux on the plate with blocking off, neighbours aimed at the
                     receiver, and the real blockers at their worst tilt.

Usage (from ``src``)::  python -m blocking_study.cone_figure [BA72] [photo]
Outputs ``new_outputs/cone_figure/``.
"""

from __future__ import annotations

import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from blocking_study.screen_field import MIN_PCT, SWEEP_TILTS  # noqa: E402
from blocking_study.world import BLOCKER_MARGIN_M, PhotoWorld, _point_to_segments_distance  # noqa: E402
from config import REPO_ROOT as REPO  # noqa: E402

OUT = REPO / "new_outputs" / "cone_figure"
SUN = {"BA72": 3.359}
COL = {"far": "#999999", "cand": "#E69F00", "real": "#D55E00", "me": "#0072B2", "beam": "#56B4E9"}


def beam(world: PhotoWorld, i: int):
    """Mirror points and plate sample points used by the cone test (same as ``_cone_test``)."""
    hg = world.hg
    from blocking_study.world import one_hot_mask
    mask = one_hot_mask(world.hel_idx, 1, hg.number_of_heliostats, world.device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=world.device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=world.spots[i:i + 1].view(1, 4), incident_ray_directions=world.rays[i].view(1, 4),
            active_heliostats_mask=mask, device=world.device)
        pts = hg.active_surface_points[0, :, :3].detach().cpu()
    pts = pts[:: max(1, pts.shape[0] // 100)]
    planar = world.scenario.solar_tower.target_areas[0]
    k = int(world.targets[i].item())
    c, n, d = planar.centers[k, :3].cpu(), planar.normals[k, :3].cpu(), planar.dimensions[k].cpu()
    e = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), n)
    e = e / e.norm()
    u = torch.linalg.cross(n, e)
    u = u / u.norm()
    smp = torch.stack([c] + [c + a * float(d[0]) / 2 * e + b * float(d[1]) / 2 * u
                             for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0)])
    return pts, smp


def main() -> None:
    logging.disable(logging.INFO)
    hid = sys.argv[1] if len(sys.argv) > 1 else "BA72"
    i = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    OUT.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    world = PhotoWorld(hid, cpu, surface_points=25, rays=3, sun_mrad=SUN.get(hid, 3.5))
    hg, names = world.hg, world.hg.names
    me = world.hel_idx
    pts, smp = beam(world, i)
    pos = hg.positions.detach().cpu()[:, :3]
    radii = torch.linalg.norm(hg.surface_points.detach().cpu()[:, :, :2], dim=-1).max(dim=1).values
    others = [j for j in range(len(names)) if j != me]
    dist = {j: float(_point_to_segments_distance(pos[j], pts, smp)) for j in others}
    reach = {j: float(radii[j]) + BLOCKER_MARGIN_M for j in others}
    cand = [j for j in others if dist[j] < reach[j]]

    # step 2: tilt sweep of every candidate on its own
    base = world.blocked_fraction(i, {})
    sweep = {j: [max(0.0, world.blocked_fraction(i, {j: t}) - base) for t in SWEEP_TILTS] for j in cand}
    real = [j for j in cand if max(sweep[j]) >= MIN_PCT]
    status = {j: ("real" if j in real else "cand" if j in cand else "far") for j in others}
    label = {"far": "outside the cone", "cand": "in the cone, never blocks", "real": "in the cone, blocks"}

    # horizontal beam frame: s along the beam, l sideways (top view), z up
    c_plate = smp[0]
    h = (c_plate - pos[me])[:2]
    slant_h = float(h.norm())
    h = h / h.norm()
    side = torch.tensor([-h[1], h[0]])

    def sl(p):
        q = p[..., :2] - pos[me, :2]
        return (q @ h).numpy(), (q @ side).numpy()

    view = 32.0
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.0), gridspec_kw=dict(width_ratios=[1.1, 1.3, 1.0]))
    # beam lines, cut at `view` m along the beam
    rng = np.random.default_rng(0)
    for a in rng.choice(len(pts), 25, replace=False):
        for b in range(len(smp)):
            p0, p1 = pts[a], smp[b]
            s0, _ = sl(p0)
            s1, _ = sl(p1)
            f = min(1.0, (view + 4 - s0) / (s1 - s0))
            q = p0 + f * (p1 - p0)
            S, L = sl(torch.stack([p0, q]))
            ax[0].plot(S, L, color=COL["beam"], lw=0.4, alpha=0.25, zorder=1)
            ax[1].plot(S, [float(p0[2]), float(q[2])], color=COL["beam"], lw=0.4, alpha=0.25, zorder=1)
    S, L = sl(pts)
    ax[0].scatter(S, L, s=3, color=COL["me"], zorder=3)
    ax[1].scatter(S, pts[:, 2].numpy(), s=3, color=COL["me"], zorder=3)
    # neighbours: reach circles (top view) and their mirror at the worst tilt (side view)
    surf_recv = world.neighbour_surfaces(i, {}, world.spots[i:i + 1].view(1, 4)).cpu()
    worst_t = {j: SWEEP_TILTS[int(np.argmax(sweep[j]))] for j in real}
    surf_worst = world.neighbour_surfaces(i, worst_t, world.spots[i:i + 1].view(1, 4)).cpu()
    for j in others:
        c = COL[status[j]]
        s, l_ = sl(pos[j])
        ax[0].add_patch(Circle((float(s), float(l_)), reach[j], fill=False, ls="--", lw=1.2, color=c, zorder=2))
        ax[0].scatter([s], [l_], s=18, color=c, zorder=4)
        if -6 < s < view + 6 and abs(l_) < 14:
            ax[0].text(float(s) + 0.75 * reach[j], float(l_) + 0.75 * reach[j], names[j], fontsize=8, color=c,
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.8), zorder=5)
        if status[j] != "far":
            P = (surf_worst if j in real else surf_recv)[j, :, :3]
            S2, _ = sl(P)
            ax[1].scatter(S2, P[:, 2].numpy(), s=1.5, color=c, alpha=0.5, zorder=2)
            ax[1].text(float(s), float(P[:, 2].max()) + 0.4, names[j], ha="center", fontsize=8, color=c)
    ax[0].annotate(f"to target, {slant_h:.0f} m", xy=(view + 5, 0.0), xytext=(view - 9, -10.5), fontsize=8,
                   color=COL["beam"], arrowprops=dict(arrowstyle="->", color=COL["beam"]))
    ax[0].text(0, -2.6, hid, ha="center", fontsize=9, color=COL["me"], weight="bold")
    ax[0].set(xlim=(-8, view + 6), ylim=(-14, 14), aspect="equal",
              xlabel="Along the beam, horizontal [m]", ylabel="Sideways [m]",
              title="(a) Top view: beam and each neighbour's reach")
    ax[1].set(xlim=(-8, view + 6), xlabel="Along the beam, horizontal [m]", ylabel="Height [m]",
              title="(b) Side view: candidate mirrors (blockers at worst tilt)")
    ax[1].set_ylim(bottom=0)
    for st in ("real", "cand", "far"):
        ax[0].plot([], [], ls="--", color=COL[st], label=label[st])
    ax[0].plot([], [], color=COL["beam"], label="reflected beam")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")

    order = sorted(others, key=lambda j: dist[j] - reach[j])
    y = np.arange(len(order))
    ax[2].barh(y, [dist[j] for j in order], color=[COL[status[j]] for j in order], height=0.6)
    ax[2].scatter([reach[j] for j in order], y, marker="|", s=250, color="#000000", zorder=3)
    ax[2].set_yticks(y, [names[j] for j in order], fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set(xlabel="Closest distance of pivot to the beam [m]",
              title="(c) The test: distance < reach (black tick)?")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"{hid}, calibration photo {i} ({world.split_of[i]}). Reach = largest mirror radius "
             f"+ {BLOCKER_MARGIN_M} m, the farthest a mirror can stick out at any angle. Beam = lines from 100 mirror "
             "points to 10 points on the target plate (25 mirror points drawn).", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "cone_geometry.png", dpi=170)
    plt.close(fig)

    # (d) tilt sweep, (e) flux images
    hi = PhotoWorld(hid, cpu, surface_points=50, rays=20, sun_mrad=SUN.get(hid, 3.5))
    cases = [("Blocking off", None), ("Neighbours aimed at the receiver", {}),
             ("Blockers at worst tilt", worst_t)]
    imgs = []
    for name, tl in cases:
        f, pct, _, _ = hi.render(i, tilts=tl)
        imgs.append((name, np.asarray(torch.flip(torch.as_tensor(f), dims=[0])), pct))
    fig = plt.figure(figsize=(15.5, 4.3))
    g = fig.add_gridspec(1, 4, width_ratios=[1.3, 1, 1, 1])
    a0 = fig.add_subplot(g[0])
    for j in cand:
        a0.plot(SWEEP_TILTS, sweep[j], "o-", color=COL[status[j]], lw=2, ms=5)
        if j in real:
            a0.text(SWEEP_TILTS[1] + 0.03, sweep[j][1] + 0.25, names[j], fontsize=9, color=COL[status[j]])
    zero = [names[j] for j in cand if j not in real]
    if zero:
        a0.text(0.55, 6.0, f"{', '.join(zero)}: 0 at every tilt", fontsize=9, color=COL["cand"])
    a0.axhline(MIN_PCT, color="#555555", ls="--", lw=1)
    a0.text(0.0, MIN_PCT, f" {MIN_PCT:.0f} % = counts as a real blocker", fontsize=8, color="#555555", va="bottom")
    a0.set(xlabel="Tilt of that neighbour (0 upright, 1 flat)", ylabel="Extra light blocked [%]",
           title="(d) Each candidate tilted on its own", xlim=(-0.05, 1.05))
    a0.set_ylim(bottom=0)
    a0.spines[["top", "right"]].set_visible(False)
    vmax = max(im.max() for _, im, _ in imgs)
    for k, (name, im, pct) in enumerate(imgs[1:]):
        a = fig.add_subplot(g[k + 1])
        a.imshow(im, origin="lower", cmap="inferno", vmin=0, vmax=vmax)
        a.set_title(f"({'ef'[k]}) Flux: {name.lower()}\n{pct:.0f} % of the light blocked", fontsize=10)
        a.set_xticks([]), a.set_yticks([])
    a = fig.add_subplot(g[3])
    a.imshow(imgs[0][1] - imgs[2][1], origin="lower", cmap="Greys", vmin=0, vmax=vmax)
    a.set_title("(g) Light the blockers removed\n(blocking off minus (f))", fontsize=10)
    a.set_xticks([]), a.set_yticks([])
    fig.text(0.01, 0.01, f"{hid}, photo {i}. Left: extra share over 'all neighbours aimed at the receiver' "
             f"({base:.0f} % blocked already). Right: flux on the target plate (photo view), same colour scale everywhere.",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "cone_measure.png", dpi=170)
    plt.close(fig)
    print({names[j]: (round(dist[j], 2), round(reach[j], 2), status[j]) for j in others})
    print({names[j]: [round(v, 1) for v in sweep[j]] for j in cand}, base, [p for _, _, p in imgs])


if __name__ == "__main__":
    main()
