"""Blocked-sample removal experiment, step 1: datasets, pre-check and detector (BA72).

Question: does blocking in the TRAINING images hurt the fitted kinematics, and does removing the
blocked samples (known = oracle, or detected) recover the accuracy?

Per ground-truth draw (theta* seed) this builds, under datasets/synthetic/ba72_blockmix_s<seed>/:

  defl_free/       clean dataset (real mirror, no blocking)          -> arm A
  mix<P>/          same, but P % of the TRAIN samples re-rendered
                   with blocking; val/test stay clean                 -> arm B
  mix<P>_oracle/   mix<P> minus the truly blocked train samples       -> arm C
  mix<P>_detected/ mix<P> minus the train samples the detector flags  -> arm D

P = --share (default 50; also run with 20). Arm A is shared by every share.

Blocked samples:
  * eligible = train samples whose blockers (identify_blockers), tilted together towards the
    heliostat's line of sight, can block >= ELIGIBLE_MIN_PCT of the rays (coarse tilt scan);
  * chosen = P % of the train split, spread over the day: eligible samples sorted by
    sun azimuth, evenly spaced picks;
  * level = uniform in [LEVEL_MIN_PCT, the sample's own maximum], reached by bisection on tilt.
  The choice and the levels are made once (first draw) and reused for every draw.
  Motors are unchanged (blocking does not move the heliostat); the image and the stored focal
  spot are replaced by the blocked render.

Pre-check (no training): per blocked sample the blocking-induced centroid shift in mrad, its mean
magnitude and the magnitude of the mean vector (the net push on the fit).

Detector (no ground truth used): per train sample of mix<P>, aim the prediction so that its
centroid lands on the stored focal spot (refined iteratively, so spots that run off the plate are
predicted with the same truncation), fit the sun size by flux variance, and compare shape
(covariance change with the sun-size direction projected out; registered L1) with the
blocking-free prediction. The "normal" spread is measured on N_NULL simulated clean versions of
the same sample (same ray count and 8-bit quantisation as the dataset), each with a random
kinematic error from the prior bounds (the detector uses nominal kinematics and does not know
theta*). Score = the larger of the two features' distance above the null mean, in null standard
deviations. The flag limit is not hand-set: it is the 99th percentile of the same score on the
clean train sets of the OTHER draws (independent theta*).

Usage
-----
    python blockmix_ba72.py generate [--draws 0 1 2]
    python blockmix_ba72.py detect   [--draws 0 1 2]
    python blockmix_ba72.py all      [--draws 0 1 2]
    python blockmix_ba72.py all --share 20
    python blockmix_ba72.py spec [--share 50]      # blocker geometry for arms E (true) / F (fitted)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pathlib
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import get_device, set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_detection_features import ShapeDescriptor, features  # noqa: E402
from blocking_detection_flux_ladder import CALIBRATED_SUNSHAPE_STD_MRAD, LadderRenderer  # noqa: E402
from blocking_detection_sunsize import stat_variance  # noqa: E402
from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces, one_hot_mask,
)
from brute_blocking import exact_blocking  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from validate_blocking_flux import identify_blockers  # noqa: E402

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402

log = logging.getLogger("blockmix")

# The studied heliostat; BLOCKMIX_HID selects another one (BA72 stays the default everywhere).
HID = os.environ.get("BLOCKMIX_HID", "BA72")
SHARE_PCT = 50  # set from --share


def mix(suffix: str = "") -> str:
    return f"mix{SHARE_PCT}{suffix}"
ELIGIBLE_MIN_PCT = 15.0
LEVEL_MIN_PCT = 10.0
LEVEL_SEED = 72
N_COARSE = 11
BISECT_ITERS = 8
TOL_PP = 0.3
# Detector
DET_CURVE_SUNS = (2.4, 3.4, 4.4)
DET_PRED_SEEDS = 4
N_NULL = 20
NULL_SEED = 5
EDGE_PX = 3              # edge flux is recorded for reporting only
AIM_STEP_M = 0.3
AIM_ITERATIONS = 2
# Tilt fit for arm F
FIT_SEEDS = 3
FIT_GRID = 11
FIT_REFINE = 4
# The only neighbours that can block BA72 at any train sun position (each stood up alone, facing
# BA72's beam path: AZ70 up to 30 %, AZ71 14 %, BA71 2 %; the others identify_blockers' cone
# picks -- AY68, AY69, AZ69 -- block 0 %). The modelling arms place only these.
REAL_BLOCKERS = ("AZ70", "AZ71", "BA71")
# Other heliostats: the blockers found by screen_blockers.py (each candidate upright alone, worst pose),
# stored in datasets/synthetic/real_blockers.json. BLOCKMIX_SCREEN=1 is only for that screening itself.
REAL_BLOCKERS_FILE = gen._ROOT / "datasets" / "synthetic" / "real_blockers.json"
if HID != "BA72":
    if os.environ.get("BLOCKMIX_SCREEN"):
        REAL_BLOCKERS = ()
    else:
        _reg = json.loads(REAL_BLOCKERS_FILE.read_text()) if REAL_BLOCKERS_FILE.exists() else {}
        if HID not in _reg:
            raise SystemExit(f"{HID}: no real blockers in {REAL_BLOCKERS_FILE}; run screen_blockers.py first")
        REAL_BLOCKERS = tuple(_reg[HID]["real_blockers"])
    # this heliostat's real-data-calibrated sun size replaces BA72's 3.36 (plan maxima, detector renderer)
    CALIBRATED_SUNSHAPE_STD_MRAD = float(gen.calibrated_sunshape_std_mrad(HID))
CALIB_FPR = 0.01          # flag limit = 99th percentile of z_max on OTHER draws' clean train sets
# 2026-09-30: covariance shape change only (registered L1 dropped: it added 2 of 192 detections in the
# 3-tilt world). Records still store the L1 z for reference.
DET_FEATURES = ("covariance_sun_proj",)


def _vec(cov: np.ndarray) -> np.ndarray:
    return np.array([cov[0, 0], cov[1, 1], np.sqrt(2.0) * cov[0, 1]])


class _PriorPerturbation:
    """Temporarily add a random kinematic error from the generator's prior bounds (theta* range).

    The detector does not know theta*; its "normal" range must include the spot-shape change that
    any plausible kinematic error causes (e.g. a roll of the mirror about its own normal, which
    aiming at the measured centroid does not remove), not only ray noise. Base position is left
    out (+-10 cm at 238 m barely changes the mirror pose).
    """

    def __init__(self, r: LadderRenderer, rng: np.random.Generator) -> None:
        self.kin, self.rng, self.idx = r.hg.kinematics, rng, r.hel_idx

    def __enter__(self):
        k = self.kin
        self.saved = [t.data.clone() for t in (k.rotation_deviation_parameters, k.translation_deviation_parameters,
                                               k.actuators.optimizable_parameters,
                                               k.actuators.non_optimizable_parameters)]
        pert = {key: self.rng.uniform(-gen.PERTURB_BOUNDS[key], gen.PERTURB_BOUNDS[key], gen._PERT_SHAPES[key]).tolist()
                for key in gen._PERT_SHAPES}
        pert["base_position"] = [0.0, 0.0, 0.0]
        gen.apply_perturbation(k, pert, self.idx, self.saved[0].device)
        return self

    def __exit__(self, *exc):
        k = self.kin
        for t, v in zip((k.rotation_deviation_parameters, k.translation_deviation_parameters,
                         k.actuators.optimizable_parameters, k.actuators.non_optimizable_parameters), self.saved):
            t.data.copy_(v)


# Dataset family; BLOCKMIX_TAG selects another one (e.g. the 100x100 draft "ba72_hr") without touching these.
ROOT_TAG = os.environ.get("BLOCKMIX_TAG", "ba72_blockmix")


def root(draw: int) -> pathlib.Path:
    return gen._ROOT / "datasets" / "synthetic" / f"{ROOT_TAG}_s{draw}"


def theta_seed(draw: int) -> int:
    return gsd.default_seed(HID) + draw


# --------------------------------------------------------------------------------------------- #
# Generation                                                                                     #
# --------------------------------------------------------------------------------------------- #
def _clean_dataset(draw: int, device) -> None:
    """Arm A: the standard study generator (real mirror, no blocking) with this draw's theta*."""
    gen.DATASET_ROOT = root(draw)
    gen.BENCHMARK = gsd.BENCHMARK
    gen.DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    pert_path = gen.DATASET_ROOT / "perturbations.json"
    data = json.loads(pert_path.read_text()) if pert_path.exists() else {}
    if HID not in data:
        data[HID] = gsd.draw_theta_star(theta_seed(draw))
        pert_path.write_text(json.dumps(data, indent=2))
    gen.generate(HID, "defl_free", device, gsd.N_RAYS, aim_mode=gsd.AIM_MODE)
    (gen.DATASET_ROOT / "README.json").write_text(json.dumps({
        "heliostat": HID, "benchmark": gen.BENCHMARK, "theta_star_seed": theta_seed(draw), "draw": draw,
        "perturbation_bounds": gen.PERTURB_BOUNDS, "n_rays": gsd.N_RAYS, "aim_mode": gsd.AIM_MODE,
        "generator": "src/one_heliostat_demo/blocking_study/blockmix_ba72.py",
    }, indent=2))


class TrueWorld:
    """The generator's truth world (theta* applied), able to render one pool sample with tilted blockers."""

    def __init__(self, draw: int, device) -> None:
        import h5py
        from artist.scenario.scenario import Scenario
        self.device = device
        with h5py.File(gen.SCENARIO_ROOT / HID / "scenario.h5") as fh:
            self.scenario = Scenario.load_scenario_from_hdf5(
                scenario_file=fh, device=device,
                number_of_surface_points_per_facet=torch.tensor(
                    [gen.SURFACE_POINTS_PER_FACET, gen.SURFACE_POINTS_PER_FACET]))
        self.scenario.set_number_of_rays(gsd.N_RAYS)
        gen.apply_sunshape(self.scenario, gsd.N_RAYS, gen.calibrated_sunshape_std_mrad(HID), device)
        self.hg = hg = self.scenario.heliostat_field.heliostat_groups[0]
        self.hel_idx = hg.names.index(HID)
        gen.BENCHMARK = gsd.BENCHMARK
        self.rays, self.targets, self.boundaries, self.spots = gen.load_pool(HID, hg, self.scenario, device)
        gen.DATASET_ROOT = root(draw)
        self.base_pos = gen.apply_perturbation(hg.kinematics, gen.load_perturbations(root(draw), HID),
                                               self.hel_idx, device)
        self.receiver = self.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
        self.hel_pos = hg.positions[self.hel_idx, :3].detach().cpu()
        self._blockers: dict[int, list[int]] = {}

    def render(self, i: int, tilt: float | None) -> tuple[np.ndarray, float, torch.Tensor]:
        """(flux as the generator stores it, blocked fraction, focal spot ENU) of pool sample i.

        tilt=None renders without blocking (identical to the clean dataset: same seed, same aim).
        """
        hg, device, sc = self.hg, self.device, self.scenario
        sun, tgt = self.rays[i:i + 1], self.targets[i:i + 1]
        tgt_index = int(tgt.item())
        aim = self.spots[i:i + 1].clone()
        surfaces = None
        if tilt is not None:
            surfaces = aimed_neighbour_surfaces(hg, sc, self.rays[i], tgt_index, device,
                                                target_index_override=self.receiver)
            los = aim[0, :3].detach().cpu() - self.hel_pos
            rotation = blocker_rotation_facing_direction(los, tilt)
            for row in self.blockers(i):
                surfaces[row] = manually_rotated_surfaces(hg, row, rotation).to(device)
        mask = one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            pad = torch.zeros(1, 1, device=device)
            kin = hg.kinematics
            kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                [self.base_pos[self.hel_idx:self.hel_idx + 1, :3], pad], dim=1)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim, incident_ray_directions=sun, active_heliostats_mask=mask, device=device)
            tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                        world_size=1, rank=0, batch_size=1, random_seed=gen.GENERATE_SEED)
            if surfaces is not None:
                tracer.blocking_active = True
                tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux, _, _, bf = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                                   target_area_indices=tgt, device=device)
            centroid = bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
                bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
                target_area_indices=tgt, device=device)[0]
        blocked = float(1.0 - bf.item()) if surfaces is not None else 0.0
        return flux[0].cpu().float().numpy(), blocked, centroid.detach().cpu()

    def blockers(self, i: int) -> list[int]:
        if i not in self._blockers:
            self._blockers[i] = identify_blockers(self.scenario, self.hg, self.hel_idx, self.rays[i],
                                                  int(self.targets[i].item()), self.spots[i:i + 1], self.device)
        return self._blockers[i]


def _reach_level(world: TrueWorld, i: int, target_pct: float, coarse: dict[float, float]):
    """Bisect the blocker tilt to hit target_pct; returns (tilt, flux, blocked, centroid)."""
    tilts = sorted(coarse, reverse=True)  # 1 (stowed) -> 0 (max), blocked rising
    pct = np.array([coarse[t] for t in tilts])
    i_max = int(np.argmax(pct))
    j = int(np.searchsorted(pct[: i_max + 1], target_pct))
    lo, hi = tilts[max(j - 1, 0)], tilts[min(j, i_max)]
    best = None
    for _ in range(BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        flux, b, c = world.render(i, mid)
        if best is None or abs(b * 100 - target_pct) < abs(best[2] * 100 - target_pct):
            best = (mid, flux, b, c)
        if abs(b * 100 - target_pct) <= TOL_PP:
            break
        if b * 100 < target_pct:
            lo = mid
        else:
            hi = mid
    return best


def _save_sample(d: pathlib.Path, flux: np.ndarray, centroid: torch.Tensor) -> None:
    m = flux.max()
    img = (flux / m * 255).clip(0, 255).astype(np.uint8) if m > 1e-12 else np.zeros_like(flux, np.uint8)
    Image.fromarray(img, mode="L").save(d / "flux_image.png")
    cal = json.loads((d / "calibration_properties.json").read_text())
    cal["focal_spot_enu"] = centroid.tolist()
    (d / "calibration_properties.json").write_text(json.dumps(cal, indent=2))


def generate(draw: int, device) -> None:
    log.info(f"=== draw {draw}: theta* seed {theta_seed(draw)} ===")
    _clean_dataset(draw, device)
    free = root(draw) / "defl_free" / "dataset"
    gen_report = json.loads((free / f"generation_{HID}.json").read_text())
    world = TrueWorld(draw, device)
    s, e = world.boundaries["train"]
    if gen_report["per_split_saved"]["train"] != e - s:
        raise RuntimeError("some train samples were dropped by the active-pixel filter; index mapping breaks")

    plan_path = gen._ROOT / "datasets" / "synthetic" / (
        "ba72_blockmix_plan.json" if SHARE_PCT == 50 else f"ba72_blockmix_plan_{SHARE_PCT}.json")
    t0 = time.time()
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        log.info(f"reusing blocking plan {plan_path.name}: {len(plan['blocked'])} blocked train samples")
    else:
        scans = {}
        for i in range(s, e):
            if not world.blockers(i):
                continue
            scans[i] = {float(t): world.render(i, float(t))[1] * 100 for t in np.linspace(1.0, 0.0, N_COARSE)}
            log.info(f"  scan train#{i - s:02d} blockers {[world.hg.names[b] for b in world.blockers(i)]} "
                     f"max {max(scans[i].values()):.1f}% ({time.time() - t0:.0f}s)")
        eligible = [i for i, sc in scans.items() if max(sc.values()) >= ELIGIBLE_MIN_PCT]
        az = {i: float(np.degrees(np.arctan2(-world.rays[i, 0].item(), -world.rays[i, 1].item())) % 360)
              for i in eligible}
        eligible.sort(key=lambda i: az[i])
        n_block = int(round(SHARE_PCT / 100 * (e - s)))
        if n_block > len(eligible):
            raise RuntimeError(f"only {len(eligible)} eligible samples for {n_block} blocked")
        picks = [eligible[k] for k in np.unique(np.linspace(0, len(eligible) - 1, n_block).round().astype(int))]
        rng = np.random.default_rng(LEVEL_SEED)
        plan = {"heliostat": HID, "eligible_min_pct": ELIGIBLE_MIN_PCT, "level_min_pct": LEVEL_MIN_PCT,
                "blocked_share": SHARE_PCT / 100, "n_train": e - s, "n_eligible": len(eligible),
                "blocked": [{"train_index": i - s, "pool_index": i, "sun_azimuth_deg": az[i],
                             "max_pct": max(scans[i].values()),
                             "target_pct": float(rng.uniform(LEVEL_MIN_PCT, max(scans[i].values()))),
                             "coarse": {str(t): v for t, v in scans[i].items()}} for i in picks]}
        plan_path.write_text(json.dumps(plan, indent=2))
        log.info(f"plan: {len(picks)} of {e - s} train samples blocked ({len(eligible)} eligible)")

    mix_dir = root(draw) / mix() / "dataset"
    if mix_dir.exists():
        shutil.rmtree(mix_dir)
    shutil.copytree(free, mix_dir)
    report = []
    for item in plan["blocked"]:
        i = item["pool_index"]
        coarse = {float(t): v for t, v in item["coarse"].items()}
        tilt, flux, bf, cen = _reach_level(world, i, item["target_pct"], coarse)
        _, _, cen_clean = world.render(i, None)
        _save_sample(mix_dir / "train" / HID / f"{item['train_index']:04d}", flux, cen)
        dist = float(np.linalg.norm(cen_clean[:3].numpy() - world.hel_pos.numpy()))
        shift = (cen[:3] - cen_clean[:3]).numpy()
        report.append({**{k: item[k] for k in ("train_index", "sun_azimuth_deg", "max_pct", "target_pct")},
                       "blocked_pct": bf * 100, "tilt": tilt, "shift_enu_m": shift.tolist(),
                       "shift_mrad": float(np.linalg.norm(shift) / dist * 1000),
                       "shift_vec_mrad": (shift / dist * 1000).tolist()})
        log.info(f"  blocked train#{item['train_index']:02d}: target {item['target_pct']:.1f}% "
                 f"got {bf * 100:.1f}% shift {report[-1]['shift_mrad']:.2f} mrad ({time.time() - t0:.0f}s)")
    vecs = np.array([r["shift_vec_mrad"] for r in report])
    pre = {"n_blocked": len(report), "n_train": e - s,
           "blocked_pct": {"min": float(min(r["blocked_pct"] for r in report)),
                           "median": float(np.median([r["blocked_pct"] for r in report])),
                           "max": float(max(r["blocked_pct"] for r in report))},
           "shift_mrad_mean": float(np.mean([r["shift_mrad"] for r in report])),
           "shift_mrad_max": float(np.max([r["shift_mrad"] for r in report])),
           "net_push_mrad_blocked": float(np.linalg.norm(vecs.mean(axis=0))),
           "net_push_mrad_whole_train": float(np.linalg.norm(vecs.sum(axis=0)) / (e - s))}
    (root(draw) / mix() / "blocking_report.json").write_text(json.dumps({"precheck": pre, "samples": report},
                                                                           indent=2))
    log.info(f"PRE-CHECK draw {draw}: {json.dumps(pre)}")
    _removal_variant(draw, mix("_oracle"), {r["train_index"] for r in report})


def _removal_variant(draw: int, name: str, remove: set[int]) -> None:
    """Copy mix<P> without the given train samples (renumbered); val/test unchanged."""
    src = root(draw) / mix() / "dataset"
    dst = root(draw) / name / "dataset"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("train"))
    train_src, train_dst = src / "train" / HID, dst / "train" / HID
    train_dst.mkdir(parents=True)
    k = 0
    for d in sorted(train_src.iterdir()):
        if int(d.name) in remove:
            continue
        shutil.copytree(d, train_dst / f"{k:04d}")
        k += 1
    (root(draw) / name / "removed.json").write_text(json.dumps(sorted(remove)))
    log.info(f"{name}: {k} train samples kept, {len(remove)} removed")


# --------------------------------------------------------------------------------------------- #
# Detector                                                                                       #
# --------------------------------------------------------------------------------------------- #
def score(draw: int, variant: str, r: LadderRenderer, out_name: str = "detector_scores.json",
          split_name: str = "train") -> list[dict]:
    """Detector scores (z vs the simulated clean range) for every train sample of one dataset variant.

    Uses only the image and its calibration record; the blocking truth is attached for reporting.
    """
    split = root(draw) / variant / "dataset" / split_name / HID
    report = root(draw) / mix() / "blocking_report.json"
    truth = ({s["train_index"] for s in json.loads(report.read_text())["samples"]}
             if variant == mix() else set())
    records, seed, t0 = [], 300_000, time.time()
    jac_by_target: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(NULL_SEED)
    for d in sorted(split.iterdir()):
        k = int(d.name)
        cal = json.loads((d / "calibration_properties.json").read_text())
        img = np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0
        gt_flux = np.flipud(img).copy()  # dataset images are stored like real ones: flip to physical up
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=r.device).view(1, 4)
        aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=r.device).view(1, 4)
        w, h = target_plate_dimensions(r.scenario, tt)

        def desc(f: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(f, w, h)

        def renders(n: int, prior_error: bool = False) -> list[np.ndarray]:
            nonlocal seed
            out = []
            for i in range(n):
                if prior_error:
                    with _PriorPerturbation(r, rng):
                        f, _ = r.render(sun, [], None, False, seed=seed + i, blur_sigma=0, aim_point=aim,
                                        target_index=tt)
                else:
                    f, _ = r.render(sun, [], None, False, seed=seed + i, blur_sigma=0, aim_point=aim,
                                    target_index=tt)
                m = f.max()
                out.append(np.round(f / m * 255) / 255 if m > 0 else f)  # 8-bit, like the dataset PNGs
            seed += n
            return out

        gt = desc(gt_flux)
        edge = float(max(gt_flux[:EDGE_PX].max(), gt_flux[-EDGE_PX:].max(), gt_flux[:, :EDGE_PX].max(),
                         gt_flux[:, -EDGE_PX:].max()) / max(gt_flux.max(), 1e-12))

        def refine_aim(iterations: int) -> float:
            """Move the aim so the prediction's (possibly plate-truncated) centroid lands on the measured one.

            Aiming exactly at the measured centroid is right for a spot that fits on the plate; a spot
            that runs off the edge has its centroid pulled inwards, and the re-aimed prediction would
            then be truncated differently. Returns the remaining centroid mismatch [m].
            """
            nonlocal aim
            if tt not in jac_by_target:  # plate (e, u) centroid shift per world (x, z) aim shift
                base = desc(np.mean(renders(DET_PRED_SEEDS), axis=0)).mu
                cols = []
                for axis in (0, 2):
                    saved = aim.clone()
                    aim[0, axis] += AIM_STEP_M
                    cols.append((desc(np.mean(renders(DET_PRED_SEEDS), axis=0)).mu - base) / AIM_STEP_M)
                    aim = saved
                jac_by_target[tt] = np.linalg.inv(np.column_stack(cols))
            miss = 0.0
            for _ in range(iterations):
                delta = gt.mu - desc(np.mean(renders(DET_PRED_SEEDS), axis=0)).mu
                miss = float(np.linalg.norm(delta))
                step = jac_by_target[tt] @ delta
                aim[0, 0] += float(step[0])
                aim[0, 2] += float(step[1])
            return miss

        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
        refine_aim(AIM_ITERATIONS)
        curve, curve_cov = [], []
        for s in DET_CURVE_SUNS:
            r.set_sunshape(s)
            imgs = renders(DET_PRED_SEEDS)
            curve.append(np.mean([stat_variance(desc(f)) for f in imgs]))
            curve_cov.append(desc(np.mean(imgs, axis=0)).cov)
        # Direction in which a sun-size error moves the spot covariance; projected out of the
        # width/tilt check so a slightly wrong fitted sun size cannot look like blocking.
        sun_dir = _vec(curve_cov[-1] - curve_cov[0])
        sun_dir /= np.linalg.norm(sun_dir)
        k_fit, a_fit = np.polyfit(np.square(DET_CURVE_SUNS), curve, 1)
        s_hat = float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0)))
        r.set_sunshape(s_hat)
        aim_miss = refine_aim(1)
        pred = desc(np.mean(renders(DET_PRED_SEEDS), axis=0))
        def feats(d: ShapeDescriptor) -> dict[str, float]:
            f = features(d, pred, r.hel_dist_m)
            v = _vec(d.cov - pred.cov)
            f["covariance_sun_proj"] = float(np.linalg.norm(v - (v @ sun_dir) * sun_dir) / np.linalg.norm(pred.cov))
            f["covariance_full"] = float(np.linalg.norm(v) / np.linalg.norm(pred.cov))  # no sun-direction removal
            f["covariance_along_sun"] = float((v @ sun_dir) / np.linalg.norm(pred.cov))  # signed sun-size mismatch
            return f

        f_gt = feats(gt)
        null = [feats(desc(f)) for f in renders(N_NULL, prior_error=True)]
        z = {key: float((f_gt[key] - np.mean([n[key] for n in null])) / max(np.std([n[key] for n in null]), 1e-12))
             for key in (*DET_FEATURES, "registered_l1", "covariance_full", "covariance_along_sun")}
        records.append({"train_index": k, "truly_blocked": k in truth, "sun_fit_mrad": s_hat, "z": z,
                        "z_max": max(z[key] for key in DET_FEATURES), "edge_fraction": edge, "aim_miss_m": aim_miss,
                        **{key: f_gt[key] for key in (*DET_FEATURES, "registered_l1", "covariance", "covariance_full",
                                                      "covariance_along_sun")}})
        log.info(f"  score {variant} s{draw} train#{k:02d} truth={'B' if k in truth else '-'} edge {edge:.2f} "
                 f"z cov-sun {z['covariance_sun_proj']:6.1f} L1 {z['registered_l1']:6.1f} sun {s_hat:.2f} "
                 f"({time.time() - t0:.0f}s)")
    (root(draw) / variant / out_name).write_text(json.dumps(records, indent=1))
    return records


def detect(draws: list[int], r: LadderRenderer) -> None:
    """Score clean + mixed train splits, calibrate the flag limit per draw on the OTHER draws' clean sets."""
    clean = {}
    for d in draws:  # the clean scores do not depend on the share: reuse them when present
        cached = root(d) / "defl_free" / "detector_scores.json"
        clean[d] = json.loads(cached.read_text()) if cached.exists() else score(d, "defl_free", r)
    for d in draws:
        others = [x for o in draws if o != d for x in clean[o]]
        if not others:
            raise RuntimeError("cross-draw calibration needs at least two draws")
        limit = float(np.quantile([x["z_max"] for x in others], 1.0 - CALIB_FPR))
        records = score(d, mix(), r)
        for x in records:
            x["flagged"] = bool(x["z_max"] > limit)
        n_b = sum(x["truly_blocked"] for x in records)
        tp = sum(x["flagged"] and x["truly_blocked"] for x in records)
        fp = sum(x["flagged"] and not x["truly_blocked"] for x in records)
        summary = {"n_train": len(records), "n_truly_blocked": n_b, "caught": tp, "missed": n_b - tp,
                   "false_alarms": fp, "clean_kept": len(records) - n_b - fp,
                   "z_limit": limit, "calibrated_on": {"draws": [o for o in draws if o != d], "n_clean": len(others),
                                                       "fpr": CALIB_FPR},
                   "n_null": N_NULL}
        (root(d) / mix() / "detector.json").write_text(json.dumps({"summary": summary, "samples": records},
                                                                    indent=2))
        log.info(f"DETECTOR draw {d}: {summary}")
        _removal_variant(d, mix("_detected"), {x["train_index"] for x in records if x["flagged"]})


# --------------------------------------------------------------------------------------------- #
# Blocker geometry for the modelling arms (E = true, F = fitted)                                  #
# --------------------------------------------------------------------------------------------- #
def _spec_json(spec: dict[str, dict[int, torch.Tensor]], extra: dict) -> dict:
    return {"per_sample": {k: {str(row): rot.tolist() for row, rot in v.items()} for k, v in spec.items()}, **extra}


def true_spec(draw: int, device) -> None:
    """Arm E: the exact blockers and tilt each blocked train sample was generated with."""
    from blocking_utils import sample_key
    world = TrueWorld(draw, device)
    s, _ = world.boundaries["train"]
    report = json.loads((root(draw) / mix() / "blocking_report.json").read_text())["samples"]
    spec, rows_out = {}, []
    for item in report:
        i = s + item["train_index"]
        los = world.spots[i, :3].detach().cpu() - world.hel_pos
        rotation = blocker_rotation_facing_direction(los, item["tilt"])
        rows = [b for b in world.blockers(i) if world.hg.names[b] in REAL_BLOCKERS]
        spec[sample_key(world.rays[i])] = {row: rotation for row in rows}
        rows_out.append({"train_index": item["train_index"], "tilt": item["tilt"], "blocked_pct": item["blocked_pct"],
                         "blockers": [world.hg.names[b] for b in rows]})
    (root(draw) / mix() / "blocker_spec_true.json").write_text(json.dumps(_spec_json(spec, {"samples": rows_out}),
                                                                          indent=1))
    log.info(f"true blocker spec draw {draw}: {len(spec)} samples")


def fit_spec(draw: int, r: LadderRenderer) -> None:
    """Arm F: for every sample the detector flagged, fit the blocker tilt that reproduces its image.

    Same preparation as the detector (nominal kinematics, aim refined so the prediction centroid
    matches, sun size by variance). Blockers come from the geometry (identify_blockers, known);
    only the tilt is fitted, from the image, by minimising the noise-debiased chi-square over
    "no blocking" + a tilt grid, refined around the minimum. "No blocking" winning = no entry.
    """
    from blocking_amount_fit import _register, chi2, model_image
    from blocking_utils import sample_key
    det = json.loads((root(draw) / mix() / "detector.json").read_text())["samples"]
    truth = {x["train_index"]: x for x in
             json.loads((root(draw) / mix() / "blocking_report.json").read_text())["samples"]}
    split = root(draw) / mix() / "dataset" / "train" / HID
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = r.hg.positions[r.hel_idx, :3].detach().cpu()
    spec, rows_out, seed, t0 = {}, [], 400_000, time.time()
    jac_by_target: dict[int, np.ndarray] = {}
    for x in det:
        if not x["flagged"]:
            continue
        k = x["train_index"]
        d = split / f"{k:04d}"
        cal = json.loads((d / "calibration_properties.json").read_text())
        gt_flux = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float32) / 255.0).copy()
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=r.device).view(1, 4)
        aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=r.device).view(1, 4)
        w, h = target_plate_dimensions(r.scenario, tt)

        def desc(f: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(f, w, h)

        def renders(n: int, surfaces=None) -> list[tuple[np.ndarray, float]]:
            nonlocal seed
            out = []
            for i in range(n):
                f, bf = r.render(sun, [], None, surfaces is not None, seed=seed + i, blur_sigma=0, aim_point=aim,
                                 target_index=tt, surfaces=surfaces)
                m = f.max()
                out.append((np.round(f / m * 255) / 255 if m > 0 else f, bf))
            seed += n
            return out

        def mean_desc(n: int) -> ShapeDescriptor:
            return desc(np.mean([f for f, _ in renders(n)], axis=0))

        gt = desc(gt_flux)
        r.set_sunshape(CALIBRATED_SUNSHAPE_STD_MRAD)
        if tt not in jac_by_target:
            base = mean_desc(DET_PRED_SEEDS).mu
            cols = []
            for axis in (0, 2):
                saved = aim.clone()
                aim[0, axis] += AIM_STEP_M
                cols.append((mean_desc(DET_PRED_SEEDS).mu - base) / AIM_STEP_M)
                aim = saved
            jac_by_target[tt] = np.linalg.inv(np.column_stack(cols))
        for _ in range(AIM_ITERATIONS):
            step = jac_by_target[tt] @ (gt.mu - mean_desc(DET_PRED_SEEDS).mu)
            aim[0, 0] += float(step[0])
            aim[0, 2] += float(step[1])
        curve = []
        for sv in DET_CURVE_SUNS:
            r.set_sunshape(sv)
            curve.append(np.mean([stat_variance(desc(f)) for f, _ in renders(DET_PRED_SEEDS)]))
        k_fit, a_fit = np.polyfit(np.square(DET_CURVE_SUNS), curve, 1)
        r.set_sunshape(float(np.sqrt(max((stat_variance(gt) - a_fit) / k_fit, 1.0))))

        unb = renders(DET_PRED_SEEDS)
        unb_d = desc(np.mean([f for f, _ in unb], axis=0))
        g = _register(gt, unb_d.mu)
        p0 = model_image(unb, unb_d.mu, desc)
        weight = 1.0 / np.maximum(p0[0], 0.05 * p0[0].max())
        blockers = [b for b in identify_blockers(r.scenario, r.hg, r.hel_idx, sun[0], tt, aim, r.device)
                    if r.hg.names[b] in REAL_BLOCKERS]
        los = aim[0, :3].detach().cpu() - hel_pos
        with torch.no_grad():
            base_surf = aimed_neighbour_surfaces(r.hg, r.scenario, sun[0], tt, r.device,
                                                 target_index_override=receiver)

        cache: dict[float, tuple[float, float]] = {}

        def evaluate(tilt: float) -> float:
            if tilt not in cache:
                surf = base_surf.clone()
                rotation = blocker_rotation_facing_direction(los, tilt)
                for row in blockers:
                    surf[row] = manually_rotated_surfaces(r.hg, row, rotation).to(r.device)
                rr = renders(FIT_SEEDS, surfaces=surf)
                cache[tilt] = (chi2(g, model_image(rr, unb_d.mu, desc), weight), float(np.mean([b for _, b in rr])))
            return cache[tilt][0]

        chi2_none = chi2(g, p0, weight)
        grid = list(np.linspace(1.0, 0.0, FIT_GRID))
        vals = [evaluate(float(t)) for t in grid]
        j = int(np.argmin(vals))
        lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
        for _ in range(FIT_REFINE):  # ternary search between the neighbours of the grid minimum
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if evaluate(m1) < evaluate(m2):
                hi = m2
            else:
                lo = m1
        best = min(cache, key=lambda t: cache[t][0])
        blocked_fit = cache[best][1] * 100 if cache[best][0] < chi2_none else 0.0
        if blocked_fit > 0:
            rotation = blocker_rotation_facing_direction(los, best)
            spec[sample_key(sun)] = {row: rotation for row in blockers}
        rows_out.append({"train_index": k, "truly_blocked": x["truly_blocked"],
                         "true_pct": truth[k]["blocked_pct"] if k in truth else 0.0,
                         "fitted_pct": blocked_fit, "fitted_tilt": best if blocked_fit > 0 else None,
                         "blockers": [r.hg.names[b] for b in blockers]})
        log.info(f"  fit s{draw} train#{k:02d} true {rows_out[-1]['true_pct']:5.1f}% -> fitted {blocked_fit:5.1f}% "
                 f"(tilt {best:.3f}) ({time.time() - t0:.0f}s)")
    err = [abs(x["fitted_pct"] - x["true_pct"]) for x in rows_out if x["truly_blocked"]]
    summary = {"n_fitted": len(spec), "abs_err_pct_median": float(np.median(err)) if err else None,
               "abs_err_pct_max": float(np.max(err)) if err else None}
    (root(draw) / mix() / "blocker_spec_fitted.json").write_text(
        json.dumps(_spec_json(spec, {"summary": summary, "samples": rows_out}), indent=1))
    log.info(f"FITTED spec draw {draw}: {summary}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("generate", "detect", "all", "spec"))
    ap.add_argument("--draws", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--share", type=int, default=50, help="percent of the train split to block")
    args = ap.parse_args()
    global SHARE_PCT
    SHARE_PCT = args.share
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    device = get_device()
    if args.action in ("generate", "all"):
        for draw in args.draws:
            generate(draw, device)
    if args.action in ("detect", "all"):
        r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
        detect(args.draws, r)
    if args.action == "spec":  # blocker geometry for the modelling arms E (true) and F (fitted)
        for draw in args.draws:
            true_spec(draw, device)
        r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
        for draw in args.draws:
            fit_spec(draw, r)


if __name__ == "__main__":
    main()
