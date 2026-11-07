"""Real data: does the calibration residual follow the centroid shift that blocking predicts?

Blocking removes light from one side of the spot, so it moves the photographed centroid in a direction the
geometry predicts. Unlike the spot-shape detector, this needs no accurate spot model: only the centroid.

Per real photo of the 38 heliostats of the real-data comparison (realdata_v3, all benchmark photos):
  r  residual = direction to the measured centroid minus the calibrated (realdata_v3 Stage 2) reflection
     axis, seen from the mirror [mrad] (horizontal, vertical)
  s  predicted blocking shift = centroid with the neighbours minus without (same rays), aimed at the measured
     centroid, as a direction seen from the mirror [mrad], for two neighbour poses: "pointing" (all neighbours aimed at the receiver, normal operation) and
     "upright" (the cone-test blockers upright facing the beam path, the worst case) 
If blocking is present in the photos, r contains beta * s with beta > 0 (beta = 1: the full predicted shift,
for that pose). The calibration absorbs any part of s that a kinematic error can mimic, so beta is a lower
bound. Test: pooled slope over all photos (residuals centred per heliostat), against a permutation null that
shuffles s within each heliostat; the component of r perpendicular to s is the control (expected 0).

Output: new_outputs/realdata_centroid_shift/ (<HID>.json per heliostat, RESULTS.md, plots).

Usage
-----
    python realdata_centroid_shift.py [HID ...]     # default: the 38 heliostats
    python realdata_centroid_shift.py --analyse
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
ROOT = _here.parents[2]
for p in (str(_here), str(_here.parent / "single_heliostat"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

log = logging.getLogger("cshift")

HELIOSTATS = ("AA23 AA24 AA25 AB26 AB43 AC24 AC27 AC35 AC36 AC47 AC48 AD39 AD40 AE23 AE24 AE29 AE30 AE32 AF37 "
              "AF44 AG25 AG27 AJ37 AK32 AO32 AO34 AP29 AP43 AY39 AY42 AY43 AY44 AZ27 BA28 BA42 BD39 BE35 BF39").split()
RUNS = ROOT / "outputs" / "new_mapping_function" / "realdata_v3"
OUT = ROOT / "new_outputs" / "realdata_centroid_shift"
RAYS = 20
SEED = 7
POSES = ("pointing", "upright")


def angular(p: np.ndarray, origin: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Direction of world point p seen from the mirror, in mrad along (horizontal, vertical) of the line of sight."""
    d = p - origin
    return basis @ (d / np.linalg.norm(d)) * 1000


def los_basis(los: np.ndarray) -> np.ndarray:
    h = np.cross(los, [0.0, 0.0, 1.0])
    h /= np.linalg.norm(h)
    return np.stack([h, np.cross(h, los)])


def world_centroid(flux_up: np.ndarray, tt: int, scenario, device) -> np.ndarray:
    """World centroid of a render returned by LadderRenderer.render (row 0 = physical bottom)."""
    from artist.flux import get_center_of_mass
    from artist.geometry import bitmap_coordinates_to_target_coordinates
    raw = torch.tensor(np.flipud(flux_up).copy(), dtype=torch.float32, device=device)[None]
    c = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=get_center_of_mass(bitmaps=raw, device=device),
        bitmap_resolution=torch.tensor([raw.shape[-1], raw.shape[-2]], device=device),
        solar_tower=scenario.solar_tower, target_area_indices=torch.tensor([tt], device=device), device=device)
    return c[0, :3].cpu().numpy().astype(float)


# Stage-2 (v3) trained parameters: (tensor name, index) for 4 tilts, initial angle and stroke of both actuators, and
# actuator offset and pivot radius (non-optimizable rows 5 and 6) of both actuators.
TRAINED = ([("rotation", (0, i)) for i in range(4)] + [("act_angle", (0, j, a)) for j in (0, 1) for a in (0, 1)]
           + [("act_offset", (0, j, a)) for j in (5, 6) for a in (0, 1)])
EPS = 1e-5


def _calibrated(hid: str, device):
    import config as cfg
    import train as tr
    cfg.DATA_MODE = "real"
    cfg.SURFACE_POINTS_PER_FACET = 25
    scenario, hg, _dist, _ = tr._load_scenario(hid, cfg, device)
    ck = torch.load(RUNS / hid / "stage2_checkpoint.pt", map_location=device)
    return cfg, tr, scenario, hg, ck


def _set(kin, ck: dict) -> None:
    kin.translation_deviation_parameters.data.copy_(ck["translation"])
    kin.rotation_deviation_parameters.data.copy_(ck["rotation"])
    kin.actuators.optimizable_parameters.data.copy_(ck["act_angle"])
    kin.actuators.non_optimizable_parameters.data.copy_(ck["act_offset"])


def _beams(tr, hg, ck, active, motors, rays, device):
    """Mirror position and reflected beam direction under the parameters set in hg.kinematics."""
    kin = hg.kinematics
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=active, device=device)
        kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
            [ck["base_pos"].to(device).repeat_interleave(active, 0), torch.zeros(int(active.sum()), 1)], 1)
        origin = kin.active_heliostat_positions[:, :3]
        normal = tr._concentrator_normal_from_motors(kin, motors, device)
        d_in = torch.nn.functional.normalize(rays[:, :3], dim=-1)
        refl = torch.nn.functional.normalize(d_in - 2 * (d_in * normal).sum(-1, keepdim=True) * normal, dim=-1)
    return origin.cpu().numpy().astype(float), refl.cpu().numpy().astype(float)


def _splits(hid: str, device):
    cfg, tr, scenario, hg, ck = _calibrated(hid, device)
    for split in ("train", "validation", "test"):
        d = tr._load_split_real(hid, cfg, split, hg, scenario, device)
        if d is not None:
            yield split, d, tr, scenario, hg, ck


def residuals(hid: str, device) -> list[dict]:
    """Measured centroid minus the calibrated reflection axis, as directions seen from the mirror, every photo."""
    from artist.util import indices
    out = []
    for split, (_flux, cen, rays, motors, active, tmask), tr, scenario, hg, ck in _splits(hid, device):
        _set(hg.kinematics, ck)
        origin, refl = _beams(tr, hg, ck, active, motors, rays, device)
        ti = tmask.view(-1)
        for k in range(cen.shape[0]):
            o, c = origin[k], cen[k, :3].cpu().numpy().astype(float)
            basis = los_basis((c - o) / np.linalg.norm(c - o))
            res = angular(c, o, basis) - basis @ refl[k] * 1000
            out.append({"split": split, "k": k, "target": int(ti[k]), "range_m": float(np.linalg.norm(c - o)),
                        "origin": o.tolist(), "basis": basis.tolist(), "centroid": c.tolist(),
                        "sun": rays[k].tolist(), "r_mrad": res.tolist()})
    return out


def jacobians(hid: str, device) -> np.ndarray:
    """d(beam direction, mrad, in each photo's basis) / d(trained parameter): [photos, 2, parameters]."""
    out = []
    for _split, (_flux, cen, rays, motors, active, _t), tr, _sc, hg, ck in _splits(hid, device):
        kin = hg.kinematics
        tensors = {"rotation": kin.rotation_deviation_parameters, "act_angle": kin.actuators.optimizable_parameters,
                   "act_offset": kin.actuators.non_optimizable_parameters}
        _set(kin, ck)
        origin, base = _beams(tr, hg, ck, active, motors, rays, device)
        cols = []
        for name, idx in TRAINED:
            _set(kin, ck)
            tensors[name].data[idx] += EPS
            cols.append((_beams(tr, hg, ck, active, motors, rays, device)[1] - base) / EPS)
        _set(kin, ck)
        for k in range(cen.shape[0]):
            c = cen[k, :3].cpu().numpy().astype(float)
            basis = los_basis((c - origin[k]) / np.linalg.norm(c - origin[k]))
            out.append(np.stack([basis @ col[k] * 1000 for col in cols], 1))
    return np.array(out)


def shifts(hid: str, recs: list[dict], device) -> None:
    """Predicted centroid shift from blocking for each photo, in place (s_<pose>_mrad, blocked_<pose>_pct)."""
    import gen_kr_dataset as gen
    from blocking_detection_flux_ladder import LadderRenderer
    from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces
    from validate_blocking_flux import identify_blockers
    r = LadderRenderer(heliostat_id=hid, sunshape_mrad=float(gen.calibrated_sunshape_std_mrad(hid)), rays=RAYS,
                       surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    hg, sc = r.hg, r.scenario
    receiver = sc.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    t0 = time.time()
    for n, x in enumerate(recs):
        sun = torch.tensor(x["sun"], dtype=torch.float32, device=device).view(1, 4)
        tt = x["target"]
        aim = torch.tensor(x["centroid"] + [1.0], dtype=torch.float32, device=device).view(1, 4)
        kw = dict(seed=SEED, blur_sigma=0.0, aim_point=aim, target_index=tt)
        free, _ = r.render(sun, [], None, False, **kw)
        c0 = world_centroid(free, tt, sc, device)
        x["aim_miss_cm"] = float(np.linalg.norm(c0 - np.array(x["centroid"])) * 100)
        # surface offset: the simulated clean centroid minus the point the beam axis was aimed at (the measured
        # centroid); the calibration fits the ray-traced centroid, so r - offset is the residual it leaves
        x["surface_offset_mrad"] = (angular(c0, np.array(x["origin"]), np.array(x["basis"]))
                                    - angular(np.array(x["centroid"]), np.array(x["origin"]), np.array(x["basis"]))).tolist()
        with torch.no_grad():
            base = aimed_neighbour_surfaces(hg, sc, sun[0], tt, device, target_index_override=receiver)
        rows = identify_blockers(sc, hg, r.hel_idx, sun[0], tt, aim, device)
        up = base.clone()
        rot = blocker_rotation_facing_direction(aim[0, :3].detach().cpu() - hel_pos, 0.0)
        for row in rows:
            up[row] = manually_rotated_surfaces(hg, row, rot).to(device)
        x["blockers"] = [hg.names[i] for i in rows]
        for pose, surf in (("pointing", base), ("upright", up)):
            f, bf = r.render(sun, [], None, True, surfaces=surf, **kw)
            o, basis = np.array(x["origin"]), np.array(x["basis"])
            x[f"s_{pose}_mrad"] = (angular(world_centroid(f, tt, sc, device), o, basis) - angular(c0, o, basis)).tolist()
            x[f"blocked_{pose}_pct"] = bf * 100
        if n % 20 == 0:
            log.info(f"  {hid} {n + 1}/{len(recs)} blocked pointing {x['blocked_pointing_pct']:.1f} % upright "
                     f"{x['blocked_upright_pct']:.1f} % | aim miss {x['aim_miss_cm']:.1f} cm ({time.time() - t0:.0f}s)")


def run(hid: str) -> None:
    from artist.util import get_device
    path = OUT / f"{hid}.json"
    if path.exists():
        log.info(f"{hid}: done already")
        return
    dev = get_device()
    recs = residuals(hid, dev)
    log.info(f"{hid}: {len(recs)} photos, residual median {np.median([np.hypot(*x['r_mrad']) for x in recs]):.2f} mrad")
    shifts(hid, recs, dev)
    path.write_text(json.dumps(recs, indent=1))


def slope(r: np.ndarray, s: np.ndarray) -> float:
    return float((r * s).sum() / max((s * s).sum(), 1e-12))


def unabsorbed(s: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Part of the per-photo shifts s [N, 2] that no change of the trained parameters can reproduce."""
    A = J.reshape(-1, J.shape[-1])
    A = A / np.linalg.norm(A, axis=0)
    u, sv, _ = np.linalg.svd(A, full_matrices=False)
    u = u[:, sv > sv[0] * 1e-6]
    v = s.reshape(-1)
    return (v - u @ (u.T @ v)).reshape(s.shape)


def analyse_unabsorbed(data: dict, rng) -> list[str]:
    """Slope of the residual on the predicted shift after removing what the calibration can absorb."""
    import matplotlib.pyplot as plt
    from artist.util import get_device
    J = {}
    for h in data:
        f = OUT / f"{h}_J.npy"
        if not f.exists():
            np.save(f, jacobians(h, get_device()))
        J[h] = np.load(f)
        assert len(J[h]) == len(data[h]), h
    L = ["## After removing what the calibration can absorb", "",
         "The calibration fits 12 kinematic parameters; any part of a blocking shift that a change of these "
         "parameters reproduces is absorbed into them and cannot show in the residual. Here s and the residual (both "
         "centred per heliostat) are replaced by their unabsorbable part (s minus its projection onto the span of the 12 parameters' effect on all photos of "
         "the heliostat). beta = 1 means that part is fully in the residuals. Permutation: s shuffled within each "
         "heliostat, then projected.", "",
         "| neighbour pose | shift absorbed by the calibration | beta | 95 % range of beta under no effect | "
         "permutation p | beta_perp (control) |", "|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, len(POSES), figsize=(12, 4.8))
    for ax, pose in zip(axes, POSES):
        R, S0, P = [], [], []
        for h, v in data.items():
            r = np.array([x["r_mrad"] for x in v]) - np.array([x["surface_offset_mrad"] for x in v])
            s = np.array([x[f"s_{pose}_mrad"] for x in v])
            R.append(unabsorbed(r - r.mean(0), J[h]))
            S0.append(s - s.mean(0))
            P.append(unabsorbed(S0[-1], J[h]))
        absorbed = 1 - (np.vstack(P) ** 2).sum() / (np.vstack(S0) ** 2).sum()
        b = slope(np.vstack(R), np.vstack(P))
        b_perp = slope(np.vstack(R), np.vstack([np.column_stack([-q[:, 1], q[:, 0]]) for q in P]))
        null = np.array([slope(np.vstack(R), np.vstack([unabsorbed(s[rng.permutation(len(s))], J[h])
                                                         for s, h in zip(S0, data)])) for _ in range(1000)])
        lo, hi = np.quantile(null, [0.025, 0.975])
        p = float((np.abs(null) >= abs(b)).mean())
        L.append(f"| {pose} | {100 * absorbed:.0f} % | {b:+.3f} | {lo:+.2f} .. {hi:+.2f} | {p:.3f} | {b_perp:+.3f} |")
        q, r = np.vstack(P), np.vstack(R)
        mag = np.hypot(*q.T)
        proj = (r * q).sum(1) / np.maximum(mag, 1e-9)
        ax.scatter(mag, proj, s=5, alpha=0.3, color="#2a78d6", lw=0)
        edges = np.quantile(mag, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(mag, edges[1:-1]), 0, 9)
        ax.plot([mag[idx == i].mean() for i in range(10)], [proj[idx == i].mean() for i in range(10)], "o-",
                color="#0b0b0b", label="mean per tenth of the photos")
        xs = np.linspace(0, mag.max(), 2)
        ax.plot(xs, xs, ls=(0, (4, 3)), color="#eb6834", label="blocking present (beta = 1)")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_ylim(-2, 2)
        ax.set_xlabel("predicted shift the calibration cannot absorb [mrad]")
        ax.set_ylabel("residual along that shift [mrad]")
        ax.set_title(f"neighbours {pose}: beta {b:+.2f} (no effect: {lo:+.2f} .. {hi:+.2f})", loc="left", fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "unabsorbed_shift_vs_residual.png", dpi=150)
    plt.close(fig)
    return L + [""]


def analyse() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {h: json.loads((OUT / f"{h}.json").read_text()) for h in HELIOSTATS if (OUT / f"{h}.json").exists()}
    rng = np.random.default_rng(0)
    L = ["# Real data: does the calibration residual follow the centroid shift blocking predicts?", "",
         f"{len(data)} heliostats, {sum(len(v) for v in data.values())} real photos (all benchmark splits). "
         "Residual r = direction to the measured centroid minus the calibrated (realdata_v3) model centroid (reflection axis plus the simulated surface offset), seen from the mirror; "
         "predicted shift s = simulated centroid with minus without the neighbours. Slope beta of r on s "
         "(residuals centred per heliostat): 1 = the full predicted shift is in the photos, 0 = none. "
         "Permutation p: s shuffled within each heliostat (5000 times). Control: the part of r perpendicular "
         "to s (beta_perp, expected 0 either way).", ""]
    for pose in POSES:
        R, S, H = [], [], []
        for h, v in data.items():
            r = np.array([x["r_mrad"] for x in v]) - np.array([x["surface_offset_mrad"] for x in v])
            R.append(r - r.mean(0))
            S.append(np.array([x[f"s_{pose}_mrad"] for x in v]))
            H.append(h)
        b = slope(np.vstack(R), np.vstack(S))
        perp = [np.column_stack([-s[:, 1], s[:, 0]]) for s in S]
        b_perp = slope(np.vstack(R), np.vstack(perp))
        null = np.array([slope(np.vstack(R), np.vstack([s[rng.permutation(len(s))] for s in S]))
                         for _ in range(5000)])
        p = float((np.abs(null) >= abs(b)).mean())
        per = [(h, slope(r, s), float(np.abs(s).max()), float(np.hypot(*s.T).mean()),
                float(np.mean([x[f"blocked_{pose}_pct"] for x in data[h]])), np.corrcoef(
                    (r * s).sum(1) / np.maximum(np.hypot(*s.T), 1e-9), np.hypot(*s.T))[0, 1])
               for h, r, s in zip(H, R, S)]
        strong = [x for x in per if x[3] >= 0.05]
        L += [f"## Neighbours {pose}", "",
              f"Pooled beta {b:+.3f} (permutation p {p:.4f}); control beta_perp {b_perp:+.3f}. "
              f"Heliostats with a mean predicted shift >= 0.05 mrad: {len(strong)}; their per-heliostat beta "
              f"positive in {sum(x[1] > 0 for x in strong)}/{len(strong)}.", "",
              "| heliostat | tower [m] | blocked, mean [%] | predicted shift, mean [mrad] | beta |",
              "|---|---|---|---|---|"]
        for h, bh, _mx, mean_s, bl, _c in sorted(per, key=lambda x: -x[3]):
            L.append(f"| {h} | {np.mean([x['range_m'] for x in data[h]]):.0f} | {bl:.1f} | {mean_s:.3f} | {bh:+.2f} |")
        L.append("")
        fig, ax = plt.subplots(figsize=(6.5, 5))
        s_all, r_all = np.vstack(S), np.vstack(R)
        mag = np.hypot(*s_all.T)
        proj = (r_all * s_all).sum(1) / np.maximum(mag, 1e-9)
        ax.scatter(mag, proj, s=6, alpha=0.35, color="#2a78d6", lw=0)
        bins = np.quantile(mag, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(mag, bins[1:-1]), 0, 9)
        ax.plot([mag[idx == i].mean() for i in range(10)], [proj[idx == i].mean() for i in range(10)], "o-",
                color="#0b0b0b", label="mean per decile")
        xs = np.linspace(0, mag.max(), 2)
        ax.plot(xs, xs, ls=(0, (4, 3)), color="#eb6834", label="full predicted shift (beta = 1)")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xlabel("predicted shift from blocking [mrad]")
        ax.set_ylabel("residual along the predicted shift [mrad]")
        ax.set_title(f"neighbours {pose}: beta {b:+.2f}, p {p:.3f}", loc="left")
        ax.set_ylim(-3, 3)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUT / f"shift_vs_residual_{pose}.png", dpi=150)
        plt.close(fig)
    L[3:3] = analyse_unabsorbed(data, rng)
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("heliostats", nargs="*", default=HELIOSTATS)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--max-photos", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "train", "one_heliostat_demo"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.analyse:
        analyse()
        return
    if args.max_photos:  # smoke test: no file written
        from artist.util import get_device
        dev = get_device()
        h = args.heliostats[0]
        recs = residuals(h, dev)[: args.max_photos]
        shifts(h, recs, dev)
        for x in recs:
            print(x["split"], x["target"], np.round(x["r_mrad"], 2), np.round(x["s_pointing_mrad"], 3),
                  np.round(x["s_upright_mrad"], 3), round(x["blocked_pointing_pct"], 1),
                  round(x["blocked_upright_pct"], 1), x["blockers"], round(x["aim_miss_cm"], 1))
        return
    for h in args.heliostats:
        run(h)
    analyse()


if __name__ == "__main__":
    main()
