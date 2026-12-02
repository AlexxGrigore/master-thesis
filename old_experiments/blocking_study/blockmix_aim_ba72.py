"""Robustness world (BA72): neighbours posed OUTSIDE the fit's model, then the unchanged pipeline + retraining.

The 3-tilt fit only knows one pose family per real blocker (AZ70, AZ71, BA71): a tilt between upright
facing BA72's beam path (0) and stowed (1). Here, in the synthetic truth, 1-2 of the real blockers of
every blocked photo are instead AIMED at a random point on another calibration target of the tower
(multi-focus / lower / upper plate, not the one BA72 aims at): a real heliostat pose, mirror normal
halfway between the sun and that point, set by the neighbour's own ARTIST kinematics. The remaining real blockers get a random tilt as before.

Everything else matches the 3-tilt world (blockmix3_ba72.py): the same 24 of 49 train photos blocked,
the SAME per-photo sun sizes (so the clean photos and the clean twin are identical to sunvar/sunvar_clean
and arm A3p is shared), redrawn until >= 8 % blocked, val/test clean.

Per draw, under datasets/synthetic/ba72_blockmix_s<draw>/:
  sunaim/           blocked photos as-is (+ truth.json, detector_scores.json, pipeline/records.json) -> B4
  sunaim_detected/  minus the photos the detector flags                                             -> D4
  sunaim/blocker_spec4_true.json    the exact true poses (rotations) per blocked photo              -> E4
  sunaim/blocker_spec4_fitted.json  3 tilts fitted per flagged photo (tilt family, wrong model)     -> F4
Training: every arm with the per-photo sun (step-1 estimate), see blockmix_train.py.

Usage
-----
    python blockmix_aim_ba72.py precheck        # how much do aimed-elsewhere poses block? (render only)
    python blockmix_aim_ba72.py prepare 0 1 ...
"""

from __future__ import annotations

import json
import logging
import pathlib
import shutil
import sys
import time

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

log = logging.getLogger("blockmix_aim")

VARIANT = "sunaim"
CAL_TARGETS = (0, 1, 2)       # multi_focus_tower, solar_tower_juelich_lower, solar_tower_juelich_upper
AIM_SEED = 4242
MIN_BLOCKED_PCT = 8.0
MAX_REDRAWS = 15
PRECHECK = pathlib.Path(__file__).resolve().parents[3] / "new_outputs" / "BA72" / "blockmix" / "aim_precheck.json"


def make_world(draw: int, device):
    import blockmix_ba72 as bm
    import sunblock_pipeline_ba72 as sp
    from blocking_utils import aimed_neighbour_surfaces, manually_rotated_surfaces
    from heliostat_context import target_plate_dimensions

    class AimWorld(sp.SunVarWorld):
        """SunVarWorld that renders with an exact rotation per real blocker row."""

        def random_point(self, rng: np.random.Generator, own_target: int) -> tuple[int, torch.Tensor]:
            tt = int(rng.choice([t for t in CAL_TARGETS if t != own_target]))
            c = self.scenario.solar_tower.get_centers_of_target_areas(
                target_area_indices=torch.tensor([tt], device=self.device), device=self.device)[0].cpu().clone()
            w, h = target_plate_dimensions(self.scenario, tt)
            c[0] += float(rng.uniform(-w / 2, w / 2))  # plates face north: width along east, height along up
            c[2] += float(rng.uniform(-h / 2, h / 2))
            return tt, c

        def render_rot(self, i: int, rotations: dict[int, torch.Tensor] | None,
                       aims: dict[int, torch.Tensor] | None = None,
                       seed: int | None = None) -> tuple[np.ndarray, float, torch.Tensor]:
            """rotations: exact pose per tilted row; aims: aim point per row aimed by its own kinematics."""
            import gen_kr_dataset as gen
            hg, device, sc = self.hg, self.device, self.scenario
            sun, tgt = self.rays[i:i + 1], self.targets[i:i + 1]
            aim = self.spots[i:i + 1].clone()
            surfaces = None
            if rotations is not None or aims:
                surfaces = aimed_neighbour_surfaces(hg, sc, self.rays[i], int(tgt.item()), device,
                                                    target_index_override=self.receiver, row_aim_points=aims)
                for row, rot in (rotations or {}).items():
                    surfaces[row] = manually_rotated_surfaces(hg, row, rot).to(device)
            mask = bm.one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
            with torch.no_grad():
                hg.activate_heliostats(active_heliostats_mask=mask, device=device)
                kin = hg.kinematics
                kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                    [self.base_pos[self.hel_idx:self.hel_idx + 1, :3], torch.zeros(1, 1, device=device)], dim=1)
                hg.align_surfaces_with_incident_ray_directions(
                    aim_points=aim, incident_ray_directions=sun, active_heliostats_mask=mask, device=device)
                tracer = bm.HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=surfaces is not None,
                                               world_size=1, rank=0, batch_size=1,
                                               random_seed=gen.GENERATE_SEED if seed is None else seed)
                if surfaces is not None:
                    tracer.blocking_heliostat_surfaces_active = surfaces
                with bm.exact_blocking():
                    flux, _, _, bf = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                                       target_area_indices=tgt, device=device)
                centroid = bm.bitmap_coordinates_to_target_coordinates(
                    bitmap_coordinates=bm.get_center_of_mass(bitmaps=flux, device=device),
                    bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
                    target_area_indices=tgt, device=device)[0]
            blocked = float(1.0 - bf.item()) if surfaces is not None else 0.0
            return flux[0].cpu().float().numpy(), blocked, centroid.detach().cpu()

    return AimWorld(draw, device)


def precheck() -> None:
    """Per blocked photo and real blocker: blocked % when ONLY it is aimed at random other-target points
    (5 draws, others stowed), vs upright facing BA72's beam path (tilt 0)."""
    from artist.util import get_device

    import blockmix_ba72 as bm
    from blocking_utils import blocker_rotation_facing_direction
    device = get_device()
    world = make_world(0, device)
    plan = json.loads((bm.gen._ROOT / "datasets" / "synthetic" / "ba72_blockmix_plan.json").read_text())
    s0 = world.boundaries["train"][0]
    rng = np.random.default_rng(1)
    rows_out = []
    for k in sorted({x["train_index"] for x in plan["blocked"]}):
        i = s0 + k
        rows = world.real_blockers(i)
        los = world.spots[i, :3].detach().cpu() - world.hel_pos
        stow = {r: blocker_rotation_facing_direction(los, 1.0) for r in rows}
        for r in rows:
            upright = world.render_rot(i, {**stow, r: blocker_rotation_facing_direction(los, 0.0)})[1] * 100
            aimed = []
            for _ in range(5):
                _, p = world.random_point(rng, int(world.targets[i].item()))
                aimed.append(world.render_rot(i, {q: v for q, v in stow.items() if q != r}, {r: p})[1] * 100)
            rows_out.append({"train_index": k, "blocker": world.hg.names[r], "upright_pct": upright,
                             "aimed_pct": aimed})
            log.info(f"  #{k:02d} {world.hg.names[r]}: upright {upright:5.1f} %, aimed elsewhere "
                     f"{np.median(aimed):5.1f} % (max {max(aimed):4.1f})")
    up = np.array([x["upright_pct"] for x in rows_out])
    am = np.array([np.median(x["aimed_pct"]) for x in rows_out])
    summary = {"upright_median": float(np.median(up)), "aimed_median": float(np.median(am)),
               "aimed_max": float(max(max(x["aimed_pct"]) for x in rows_out)),
               "by_blocker": {n: {"upright_median": float(np.median([x["upright_pct"] for x in rows_out if x["blocker"] == n])),
                                  "aimed_median": float(np.median([np.median(x["aimed_pct"]) for x in rows_out
                                                                   if x["blocker"] == n]))}
                              for n in sorted({x["blocker"] for x in rows_out})}}
    PRECHECK.write_text(json.dumps({"summary": summary, "rows": rows_out}, indent=1))
    log.info(f"PRECHECK {summary}")


def n_aimed_rule() -> tuple[int, ...]:
    """1-2 aimed-elsewhere blockers per photo; only 1 if such poses barely block (pre-check median < 2 %)."""
    s = json.loads(PRECHECK.read_text())["summary"]
    return (1,) if s["aimed_median"] < 2.0 else (1, 2)


def generate(draw: int, device) -> None:
    import blockmix_ba72 as bm
    import sunblock_pipeline_ba72 as sp
    from blocking_utils import blocker_rotation_facing_direction

    world = make_world(draw, device)
    choices = n_aimed_rule()
    plan = json.loads((bm.gen._ROOT / "datasets" / "synthetic" / "ba72_blockmix_plan.json").read_text())
    blocked_idx = {x["train_index"] for x in plan["blocked"]}
    sunvar_truth = {t["train_index"]: t for t in json.loads((bm.root(draw) / "sunvar" / "truth.json").read_text())}
    s, e = world.boundaries["train"]
    out = bm.root(draw) / VARIANT / "dataset"
    if out.parent.exists():
        shutil.rmtree(out.parent)
    shutil.copytree(bm.root(draw) / "sunvar" / "dataset", out)  # clean photos identical (same sun per photo)
    rng = np.random.default_rng(AIM_SEED + 1000 * draw)
    truth, spec_true, aims_true, t0 = [], {}, {}, time.time()
    from blocking_utils import sample_key
    for k in range(e - s):
        i = s + k
        sun_mrad = sunvar_truth[k]["sun_mrad"]
        rec = {"train_index": k, "sun_mrad": sun_mrad, "blocked": False, "blocked_pct": 0.0, "tilts": {},
               "aimed": {}, "single_pct": {}}
        rows = world.real_blockers(i)
        if k in blocked_idx and rows:
            world.set_sun(sun_mrad)
            los = world.spots[i, :3].detach().cpu() - world.hel_pos
            best = None
            for _ in range(MAX_REDRAWS):
                n_aim = min(int(rng.choice(choices)), len(rows))
                aimed_rows = set(rng.choice(rows, size=n_aim, replace=False).tolist())
                rots, aims, tilts, aimed = {}, {}, {}, {}
                for r in rows:
                    if r in aimed_rows:
                        tt, p = world.random_point(rng, int(world.targets[i].item()))
                        aims[r] = p
                        aimed[world.hg.names[r]] = {"target": tt, "point": p[:3].tolist()}
                    else:
                        t = float(rng.uniform(0.0, 1.0))
                        rots[r] = blocker_rotation_facing_direction(los, t)
                        tilts[world.hg.names[r]] = t
                flux, bf, cen = world.render_rot(i, rots, aims)
                if best is None or bf > best[4]:
                    best = (rots, aims, tilts, aimed, bf, flux, cen)
                if bf * 100 >= MIN_BLOCKED_PCT:
                    break
            rots, aims, tilts, aimed, bf, flux, cen = best
            rec.update(blocked=True, blocked_pct=bf * 100, tilts=tilts, aimed=aimed)
            stow = blocker_rotation_facing_direction(los, 1.0)
            for r in rows:  # each neighbour's own share at its true pose, the others stowed
                solo_rot = {q: (rots[q] if q == r else stow) for q in rows if q not in aims or q != r}
                solo_aim = {r: aims[r]} if r in aims else None
                rec["single_pct"][world.hg.names[r]] = world.render_rot(i, solo_rot, solo_aim)[1] * 100
            spec_true[sample_key(world.rays[i])] = rots
            aims_true[sample_key(world.rays[i])] = aims
            bm._save_sample(out / "train" / bm.HID / f"{k:04d}", flux, cen)
            log.info(f"  gen s{draw} #{k:02d} sun {sun_mrad:.2f} {bf * 100:5.1f} % blocked; aimed "
                     f"{list(aimed)} tilted {list(tilts)} ({time.time() - t0:.0f}s)")
        truth.append(rec)
    (bm.root(draw) / VARIANT / "truth.json").write_text(json.dumps(truth, indent=1))
    rows_out = [{"train_index": t["train_index"], "tilts": t["tilts"], "aimed": t["aimed"],
                 "blocked_pct": t["blocked_pct"]} for t in truth if t["blocked"]]
    (bm.root(draw) / VARIANT / "blocker_spec4_true.json").write_text(
        json.dumps(bm._spec_json(spec_true, {"samples": rows_out,
                                             "per_sample_aims": {k: {str(r): p.tolist() for r, p in v.items()}
                                                                 for k, v in aims_true.items()}}), indent=1))


def prepare(draw: int) -> None:
    from artist.util import get_device

    import blockmix_ba72 as bm
    import blockmix3_ba72 as b3
    import gen_kr_dataset as gen
    import gen_study_dataset as gsd
    from blocking_detection_flux_ladder import LadderRenderer
    from blocking_utils import blocker_rotation_facing_direction, sample_key

    device = get_device()
    sp = b3.configure(draw)           # per-draw flag limit
    sp.VARIANT = VARIANT
    sp.OUT = bm.root(draw) / VARIANT / "pipeline"
    base = bm.root(draw)
    t0 = time.time()
    if not (base / VARIANT / "truth.json").exists():
        generate(draw, device)
        log.info(f"s{draw}: sunaim dataset generated ({(time.time() - t0) / 60:.1f} min)")
    sp.OUT.mkdir(parents=True, exist_ok=True)
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    if not (base / VARIANT / "detector_scores.json").exists():
        sp.estimate(r)
        log.info(f"s{draw}: sun size + detector done ({(time.time() - t0) / 60:.1f} min)")
    scores = json.loads((base / VARIANT / "detector_scores.json").read_text())
    truth = json.loads((base / VARIANT / "truth.json").read_text())
    flagged = {x["train_index"] for x in scores if x["z_max"] > sp.Z_LIMIT}
    blocked = {t["train_index"] for t in truth if t["blocked"]}
    log.info(f"s{draw}: limit {sp.Z_LIMIT:.2f}; caught {len(flagged & blocked)}/{len(blocked)}, "
             f"false alarms {len(flagged - blocked)}/{len(truth) - len(blocked)}")
    if not (sp.OUT / "records.json").exists():
        sp.fit(r, only=flagged)
        log.info(f"s{draw}: 3-tilt fit on {len(flagged)} flagged photos done ({(time.time() - t0) / 60:.1f} min)")
    records = {x["train_index"]: x for x in json.loads((sp.OUT / "records.json").read_text())}
    kept = b3._copy_without(base / VARIANT / "dataset", base / f"{VARIANT}_detected" / "dataset", flagged)
    (base / f"{VARIANT}_detected" / "removed.json").write_text(json.dumps(sorted(flagged)))
    log.info(f"s{draw}: {VARIANT}_detected keeps {kept} train photos")

    hg = r.hg
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    name_row = {n: j for j, n in enumerate(hg.names)}
    spec, rows_out = {}, []
    for k in sorted(flagged):
        rec = records[k]
        if not rec["fit_tilts"]:
            continue
        cal = json.loads((base / VARIANT / "dataset" / "train" / bm.HID / f"{k:04d}" /
                          "calibration_properties.json").read_text())
        los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - hel_pos
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float)
        spec[sample_key(sun)] = {name_row[n]: blocker_rotation_facing_direction(los, t)
                                 for n, t in rec["fit_tilts"].items()}
        rows_out.append({"train_index": k, "fit_tilts": rec["fit_tilts"], "fit_pct": rec["fit_pct"],
                         "true_pct": rec["true_pct"]})
    (base / VARIANT / "blocker_spec4_fitted.json").write_text(
        json.dumps(bm._spec_json(spec, {"samples": rows_out}), indent=1))
    err = [abs(x["fit_pct"] - x["true_pct"]) for x in rows_out if x["true_pct"] > 0]
    log.info(f"s{draw}: fitted spec {len(spec)} photos, blocked % error median "
             f"{np.median(err) if err else float('nan'):.1f} pts; prepared in {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    from artist.util import set_logger_config
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if sys.argv[1] == "precheck":
        precheck()
    elif sys.argv[1] == "prepare":
        for d in map(int, sys.argv[2:]):
            try:
                prepare(d)
            except Exception:
                log.exception(f"s{d}: preparation failed")


if __name__ == "__main__":
    main()
