"""Geometry + tilt sweep of BA72 photo 40 for the paper figure fig_blocker_screen (run from src: python -m blocking_study.cone_figure_data)."""
import pathlib
import json, logging, numpy as np, torch
from scipy.spatial import ConvexHull
logging.disable(logging.INFO)
from blocking_study.world import PhotoWorld, BLOCKER_MARGIN_M, _point_to_segments_distance
from blocking_study.screen_field import SWEEP_TILTS, MIN_PCT
from blocking_study.cone_figure import beam
w = PhotoWorld("BA72", torch.device("cpu"), surface_points=25, rays=3, sun_mrad=3.359)
i = 40; hg = w.hg; names = hg.names; me = w.hel_idx
pts, smp = beam(w, i)
pos = hg.positions.detach().cpu()[:, :3]
radii = torch.linalg.norm(hg.surface_points.detach().cpu()[:, :, :2], dim=-1).max(dim=1).values
h = (smp[0] - pos[me])[:2]; slant = float(h.norm()); h = h / h.norm(); side = torch.tensor([-h[1], h[0]])
def tr(P):
    q = P[..., :2] - pos[me, :2]
    return np.stack([(q @ h).numpy(), (q @ side).numpy(), P[..., 2].numpy()], -1)
def hull(xy):
    xy = np.asarray(xy); H = ConvexHull(xy); return np.round(xy[H.vertices], 2).tolist()
VIEW = 36.0
ends = []
for a in range(len(pts)):
    for b in range(len(smp)):
        p0, p1 = pts[a], smp[b]; s0 = tr(p0)[0]; s1 = tr(p1)[0]
        f = min(1.0, (VIEW - s0) / (s1 - s0)); ends += [tr(p0), tr(p0 + f * (p1 - p0))]
ends = np.array(ends)
aim = w.spots[i:i + 1].view(1, 4)
base = w.blocked_fraction(i, {})
recv = w.neighbour_surfaces(i, {}, aim).cpu()
out = dict(slant=round(slant), base=round(base, 1), margin=BLOCKER_MARGIN_M,
           beam_side=hull(ends[:, [0, 2]]), beam_top=hull(ends[:, [0, 1]]),
           me_side=hull(tr(pts)[:, [0, 2]]), me_top=hull(tr(pts)[:, [0, 1]]), tilts=list(SWEEP_TILTS), nb=[])
for j in range(len(names)):
    if j == me: continue
    d = float(_point_to_segments_distance(pos[j], pts, smp)); r = float(radii[j]) + BLOCKER_MARGIN_M
    # closest beam point for the distance line
    best = None
    for a in range(len(pts)):
        A = pts[a].expand(len(smp), 3); AB = smp - A
        t = (((pos[j] - A) * AB).sum(-1) / (AB * AB).sum(-1)).clamp(0, 1)
        Q = A + t[:, None] * AB; k = int(torch.norm(Q - pos[j], dim=-1).argmin())
        if best is None or torch.norm(Q[k] - pos[j]) < best[0]: best = (torch.norm(Q[k] - pos[j]), Q[k])
    P = tr(pos[j]); nb = dict(name=names[j], s=round(float(P[0]), 2), l=round(float(P[1]), 2), z=round(float(P[2]), 2),
              dist=round(d, 2), reach=round(r, 2), cand=d < r, near=np.round(tr(best[1]), 2).tolist(),
              side=hull(tr(recv[j, :, :3])[:, [0, 2]]), top=hull(tr(recv[j, :, :3])[:, [0, 1]]))
    if d < r:
        nb["sweep"] = [round(max(0.0, w.blocked_fraction(i, {j: t}) - base), 2) for t in SWEEP_TILTS]
        nb["side_t"], nb["top_t"] = [], []
        for t in SWEEP_TILTS:
            S = w.neighbour_surfaces(i, {j: t}, aim).cpu()[j, :, :3]
            nb["side_t"].append(hull(tr(S)[:, [0, 2]])); nb["top_t"].append(hull(tr(S)[:, [0, 1]]))
        nb["real"] = max(nb["sweep"]) >= MIN_PCT
    out["nb"].append(nb)
json.dump(out, open(str(pathlib.Path(__file__).resolve().parents[2] / "paper" / "figures" / "data" / "blocker_screen_ba72.json"), "w"), separators=(",", ":"))
print(len(json.dumps(out)), [(n["name"], n["cand"], n.get("sweep")) for n in out["nb"]])
