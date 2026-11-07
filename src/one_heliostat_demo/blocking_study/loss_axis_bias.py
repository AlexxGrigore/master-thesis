"""Loss bias on the TRUE reflection axis under controlled model mismatch.

Question
--------
Start the kinematic optimizer at the true parameters theta*. How far does each
loss pull the TRUE reflection axis away from where it really points, when the
optimizer's forward model is (M0) identical to the data-generating world, or
wrong in exactly one way (M1-M3)?

Because several parameter sets give the same pointing (the problem is not
identifiable in parameter space), everything is measured in POINTING space on
held-out poses: for each held-out (sun, motor) pair, the forward kinematics of
theta_hat and theta* each give a mirror normal and so a reflected central ray.
Drift = angle between those two rays (primary) and distance between where they
hit the target (secondary). Parameter moves that don't change pointing cost 0.

Worlds
------
TRUTH  : deflectometry surface, exact blocking (all scenario neighbours aimed
         at the target), calibrated sunshape, theta* = trained Stage-1 params.
MODEL  : M0 identical (different Monte-Carlo seed)
         M1 ideal surface
         M2 no blocking
         M3 default sunshape (2.09 mrad instead of calibrated)

Losses : centroid (rendered, the baseline), contour (Wortberg upper contour,
         squared-Dice), pixel (sum-normalized L2), projection (pure: CDF
         projections only, no pixel term), forward_aim (no rendering, so model
         mismatch does not affect it; its M0 value already shows the
         state-of-the-art bias from centroid != aim).

Starts : "truth"     - init at theta*; final drift = the loss's own bias.
         "perturbed" - init ~2-3 mrad off; checks the loss can actually move
                       back (a loss with no gradient would otherwise look
                       perfectly unbiased from the truth start).

Bitmap convention: all images stay in trace_rays()'s RAW orientation (row 0 =
physical top). That is what the contour extractor's "upper rim" Sobel and
ARTIST's bitmap_coordinates_to_target_coordinates both assume; `--probe`
verifies it numerically against the true axis hit point.

Usage
-----
    python loss_axis_bias.py BA72 --probe                 # conventions + timing
    python loss_axis_bias.py BA72 --make-data             # truth dataset (cached)
    python loss_axis_bias.py BA72 --condition M0 --loss centroid --start truth
    python loss_axis_bias.py BA72 --aggregate
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here), str(_src / "artist_extensions")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry.coordinates import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import get_device, indices, set_logger_config  # noqa: E402

from artist_extensions.contour_loss import (  # noqa: E402
    ContourExtractor, WortbergContourLoss, build_contour_ground_truth,
)
from artist_extensions.loss_functions_ext import ForwardAimLoss  # noqa: E402
from artist_extensions.projection_loss import MultiScaleProjectionLoss  # noqa: E402
from be25_centroid_scatter_no_blocking import (  # noqa: E402
    ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, apply_sunshape, calibrated_sunshape_std_mrad,
)
from blocking_utils import aimed_neighbour_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import capture_target_intersections, exact_blocking  # noqa: E402
from heliostat_context import (  # noqa: E402
    TARGET_NAME, default_out_dir, default_stage1_checkpoint, load_neighbourhood_scenario,
    looks_reachable,
)
from validate_blocking_flux import load_train_sun_positions  # noqa: E402
from heliostat_context import neighbourhood_dir  # noqa: E402

log = logging.getLogger(__name__)

CONDITIONS = ("M0", "M1", "M2", "M3")
LOSSES = ("centroid", "contour", "pixel", "projection", "kl", "forward_aim")
STARTS = ("truth", "perturbed")

SURFACE_POINTS = 25
MODEL_RAYS = 10
DATA_RAYS = 10
DATA_SEED = 1234
MODEL_SEED = 7
BLUR_SIGMA = 1.25
# Shared image preprocessing, applied identically to the data and the model image before every
# loss. "blur" is the original light Gaussian; "denoise" is the contour-loss pipeline (q rounds of
# bilinear up/down-sampling + Gaussian), which removes far more of the ray noise at the same ray
# count: on BA72 the upper-edge jitter between two renders of the same scene drops from 1.18 mrad
# (blur) to 0.30 mrad (denoise, sigma 6), while the pointing sensitivity is unchanged and the
# centroid is unaffected. Real PAINT flux images are ~100x smoother than our raw renders
# (new_outputs/real_image_noise/), so the light blur penalised shape-reading losses artificially.
PREPROC = "blur"
PREPROC_ROUNDS = 2
# sigma 4.5 chosen by matching the roughness curve of a simulated image to real PAINT images
# (new_outputs/real_image_noise/PREPROC_MATCH.md): best on 3 of 4 heliostats, tied on the fourth.
PREPROC_SIGMA = 4.5
N_TRAIN = 8
N_TEST = 30
SEED = 0  # set from --seed: shifts the data ray seed, model ray seed and train/test split

_ROOT = _here.parents[2]
# theta* per heliostat: Stage-1 checkpoints trained on the neighbourhood scenario (rows match
# scenario.h5 order), or a single-heliostat checkpoint (1 row, copied into the studied row).
CHECKPOINTS = {
    "BA72": _ROOT / "outputs/new_mapping_function/ba72_occlusion/stage1_only/stage1_checkpoint.pt",
    "BE25": _ROOT / "outputs/new_mapping_function/be25_real_data/stage1_only/stage1_checkpoint.pt",
    "AY37": _ROOT / "outputs/new_mapping_function/ay37_real_data/stage1_only/stage1_checkpoint.pt",
    "AA23": _ROOT / "outputs/new_mapping_function/all63_stage1/AA23/stage1_checkpoint.pt",
    "AE32": _ROOT / "outputs/new_mapping_function/all63_stage1/AE32/stage1_checkpoint.pt",
    "AF46": _ROOT / "outputs/full_field_1277/stage1_only_ideal_surfaces/AF46/stage1_checkpoint.pt",
    "AI38": _ROOT / "outputs/full_field_1277/stage1_only_ideal_surfaces/AI38/stage1_checkpoint.pt",
    "AO29": _ROOT / "outputs/full_field_1277/stage1_only_ideal_surfaces/AO29/stage1_checkpoint.pt",
    "BC60": _ROOT / "outputs/full_field_1277/stage1_only_ideal_surfaces/BC60/stage1_checkpoint.pt",
    "BE37": _ROOT / "outputs/full_field_1277/stage1_only_ideal_surfaces/BE37/stage1_checkpoint.pt",
}
STEPS = 300
WARMUP_STEPS = 30  # Adam's first steps move every parameter by ~lr; ramp up so the truth start is not kicked away
LR_FINAL_FRACTION = 0.01
PERTURB_RAD = 2.0e-3
KL_FLOOR = 0.01                # spot-support floor for the KL loss, as a fraction of the peak  # added to both first-joint tilts -> a few mrad beam error

# Adam step sizes per parameter group (units: rad or m). Adam moves each
# parameter by ~lr per step, so these are the physical step sizes.
LR = {
    "rotation": 1e-4,
    "translation": 5e-4,
    "actuator": 1e-4,
    "non_opt": 1e-4,
    "base": 5e-4,
}


# --------------------------------------------------------------------------- #
# World setup                                                                  #
# --------------------------------------------------------------------------- #
class World:
    """One scenario + ray-tracing settings (truth world or a model world)."""

    def __init__(self, hid: str, surface: str, blocking: bool, sunshape_mrad: float,
                 n_rays: int, seed: int, device: torch.device):
        self.hid, self.blocking, self.seed, self.device = hid, blocking, seed, device
        path = None
        matched = neighbourhood_dir(hid) / "scenario_ideal_matched.h5"
        if surface == "ideal" and matched.exists():
            path = matched  # same heliostats as scenario.h5 (the stock ideal file can differ)
        self.scenario = load_neighbourhood_scenario(hid, surface, device, scenario_path=path,
                                                    surface_points_per_facet=SURFACE_POINTS)
        self.scenario.set_number_of_rays(n_rays)
        apply_sunshape(self.scenario, n_rays, sunshape_mrad, device)
        self.hg = self.scenario.heliostat_field.heliostat_groups[0]
        self.kin = self.hg.kinematics
        self.hel_idx = self.hg.names.index(hid)
        self.n_hel = self.hg.number_of_heliostats
        self.target_index = self.scenario.solar_tower.target_name_to_index[TARGET_NAME]
        self.tgt = torch.tensor([self.target_index], device=device)
        self.aim_point = self.scenario.solar_tower.get_centers_of_target_areas(
            target_area_indices=self.tgt, device=device)
        planar = self.scenario.solar_tower.target_areas[0]
        self.target_center = planar.centers[self.target_index, :3].detach().clone()
        self.target_normal = F.normalize(planar.normals[self.target_index, :3].detach().clone(), dim=0)
        self.mask = one_hot_mask(self.hel_idx, 1, self.n_hel, device)
        self.base_dev = torch.zeros(self.n_hel, 3, device=device)
        self._surfaces: dict[int, torch.Tensor] = {}

    def load_theta(self, ckpt_path: pathlib.Path | None = None) -> None:
        """Copy theta* in by heliostat NAME (the model world's row order can differ)."""
        ckpt = torch.load(ckpt_path or CHECKPOINTS[self.hid], map_location=self.device)
        if ckpt.get("heliostat_id") not in (None, self.hid):
            raise ValueError(f"checkpoint is for {ckpt['heliostat_id']}, not {self.hid}")
        n_rows = ckpt["rotation"].shape[0]
        if n_rows == 1:
            src_names = [self.hid]
        else:
            src_names = real_scenario_names(self.hid)
            if len(src_names) != n_rows:
                raise ValueError(f"{self.hid}: checkpoint has {n_rows} rows, scenario.h5 has {len(src_names)}")
        k = self.kin
        for src_row, name in enumerate(src_names):
            if name not in self.hg.names:
                continue
            dst = self.hg.names.index(name)
            k.translation_deviation_parameters.data[dst] = ckpt["translation"][src_row]
            k.rotation_deviation_parameters.data[dst] = ckpt["rotation"][src_row]
            k.actuators.optimizable_parameters.data[dst] = ckpt["act_angle"][src_row]
            k.actuators.non_optimizable_parameters.data[dst] = ckpt["act_offset"][src_row]
            self.base_dev[dst] = ckpt["base_pos"][src_row].to(self.device).float()

    def theta_state(self) -> dict:
        k = self.kin
        return {
            "translation": k.translation_deviation_parameters.detach().clone(),
            "rotation": k.rotation_deviation_parameters.detach().clone(),
            "act_angle": k.actuators.optimizable_parameters.detach().clone(),
            "act_offset": k.actuators.non_optimizable_parameters.detach().clone(),
            "base_pos": self.base_dev.detach().clone(),
        }

    def activate(self) -> None:
        self.hg.activate_heliostats(active_heliostats_mask=self.mask, device=self.device)
        pad = torch.zeros(1, 1, device=self.device)
        self.kin.active_heliostat_positions = self.kin.active_heliostat_positions + torch.cat(
            [self.base_dev[self.hel_idx:self.hel_idx + 1, :3], pad], dim=1)

    def motors_for(self, sun: torch.Tensor, offset_enu: tuple = (0.0, 0.0, 0.0)) -> torch.Tensor:
        """Motor positions that aim the CURRENT theta at the target centre (+ offset)."""
        aim = self.aim_point.view(1, 4).clone()
        aim[0, :3] += torch.tensor(offset_enu, device=self.device)
        with torch.no_grad():
            self.activate()
            self.hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim, incident_ray_directions=sun.view(1, 4),
                active_heliostats_mask=self.mask, device=self.device)
            return self.kin.active_motor_positions.detach().clone()

    def neighbour_surfaces(self, pose_key: int, sun: torch.Tensor) -> torch.Tensor:
        if pose_key not in self._surfaces:
            self._surfaces[pose_key] = aimed_neighbour_surfaces(
                self.hg, self.scenario, sun.view(4), self.target_index, self.device)
        return self._surfaces[pose_key]

    def render(self, pose_key: int, sun: torch.Tensor, motors: torch.Tensor,
               capture: bool = False):
        """Raw flux [H, W] (row 0 = physical top) for the CURRENT theta. Grad flows if enabled."""
        surfaces = self.neighbour_surfaces(pose_key, sun) if self.blocking else None
        self.activate()
        self.hg.align_surfaces_with_motor_positions(
            motor_positions=motors.view(1, 2), active_heliostats_mask=self.mask, device=self.device)
        tracer = HeliostatRayTracer(
            scenario=self.scenario, heliostat_group=self.hg, blocking_active=False,
            world_size=1, rank=0, batch_size=1, random_seed=self.seed)
        if self.blocking:
            tracer.blocking_active = True
            tracer.blocking_heliostat_surfaces_active = surfaces
        self.bitmap_resolution = tracer.bitmap_resolution
        with exact_blocking():
            if capture:
                with capture_target_intersections() as cap:
                    flux, _, _, bf = tracer.trace_rays(
                        incident_ray_directions=sun.view(1, 4), active_heliostats_mask=self.mask,
                        target_area_indices=self.tgt, device=self.device)
                return flux[0], float(1.0 - bf.item()), cap
            flux, _, _, bf = tracer.trace_rays(
                incident_ray_directions=sun.view(1, 4), active_heliostats_mask=self.mask,
                target_area_indices=self.tgt, device=self.device)
        return flux[0], float(1.0 - bf.item())

    # ---- geometry of the true reflection axis --------------------------- #
    def reflection_axis(self, sun: torch.Tensor, motors: torch.Tensor):
        """Reflected central-ray direction [N,3] and its target hit point [N,3]."""
        self.activate()
        n = motors.shape[0]
        if n > 1:
            mask = one_hot_mask(self.hel_idx, n, self.n_hel, self.device)
            self.hg.activate_heliostats(active_heliostats_mask=mask, device=self.device)
            pad = torch.zeros(n, 1, device=self.device)
            self.kin.active_heliostat_positions = self.kin.active_heliostat_positions + torch.cat(
                [self.base_dev[self.hel_idx].expand(n, 3), pad], dim=1)
        orient = self.kin._compute_orientations_from_motor_positions(motors, self.device)
        normal = F.normalize((orient @ torch.tensor([0.0, -1.0, 0.0, 0.0], device=self.device))[:, :3], dim=-1)
        origin = (orient @ torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device))[:, :3]
        d = F.normalize(sun[:, :3], dim=-1)
        r = d - 2.0 * (d * normal).sum(-1, keepdim=True) * normal
        t = ((self.target_center - origin) @ self.target_normal) / (r @ self.target_normal)
        return r, origin + t.unsqueeze(-1) * r

    def centroid_enu(self, flux: torch.Tensor) -> torch.Tensor:
        bc = get_center_of_mass(bitmaps=flux.unsqueeze(0), device=self.device)
        return bitmap_coordinates_to_target_coordinates(
            bitmap_coordinates=bc, bitmap_resolution=self.bitmap_resolution,
            solar_tower=self.scenario.solar_tower, target_area_indices=self.tgt, device=self.device,
        )[0]


_REAL_NAMES: dict[str, list[str]] = {}


def real_scenario_names(hid: str) -> list[str]:
    if hid not in _REAL_NAMES:
        sc = load_neighbourhood_scenario(hid, "real", torch.device("cpu"), surface_points_per_facet=2)
        _REAL_NAMES[hid] = list(sc.heliostat_field.heliostat_groups[0].names)
    return _REAL_NAMES[hid]


def gaussian_blur(flux: torch.Tensor, sigma: float = BLUR_SIGMA) -> torch.Tensor:
    k = int(math.ceil(3 * sigma)) * 2 + 1
    ax = torch.arange(k, dtype=flux.dtype, device=flux.device) - (k - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    x = flux.view(1, 1, *flux.shape)
    x = F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2))
    x = F.conv2d(x, g.view(1, 1, k, 1), padding=(k // 2, 0))
    return x.view(*flux.shape)


def preprocess(flux: torch.Tensor) -> torch.Tensor:
    """Shared preprocessing (differentiable), applied to data and prediction alike."""
    if PREPROC == "blur":
        return gaussian_blur(flux, BLUR_SIGMA)
    x = flux.view(1, 1, *flux.shape)
    x = _minmax(x)
    h, w = x.shape[-2:]
    for _ in range(PREPROC_ROUNDS):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    x = gaussian_blur(x[0, 0], PREPROC_SIGMA).view(1, 1, h, w)
    return _minmax(x)[0, 0]


def _minmax(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mn = x.amin(dim=(-2, -1), keepdim=True)
    mx = x.amax(dim=(-2, -1), keepdim=True)
    return (x - mn) / (mx - mn + eps)


def preproc_tag() -> str:
    return "" if PREPROC == "blur" else f"_pp{PREPROC_SIGMA:g}"


def angle_mrad(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cross = torch.linalg.cross(a, b).norm(dim=-1)
    dot = (a * b).sum(-1)
    return torch.atan2(cross, dot) * 1000.0


def make_world(hid: str, condition: str, role: str, device) -> World:
    cal = calibrated_sunshape_std_mrad(hid)
    if cal is None:
        raise RuntimeError(f"{hid}: no calibrated sunshape on disk")
    if role == "truth":
        return World(hid, "real", True, cal, DATA_RAYS, DATA_SEED + 101 * SEED, device)
    surface = "ideal" if condition == "M1" else "real"
    blocking = condition != "M2"
    sunshape = ARTIST_DEFAULT_SUNSHAPE_STD_MRAD if condition == "M3" else cal
    return World(hid, surface, blocking, sunshape, MODEL_RAYS, MODEL_SEED + 101 * SEED, device)


def out_dir_for(hid: str) -> pathlib.Path:
    return default_out_dir(hid, "loss_axis_bias")


def data_path(hid: str) -> pathlib.Path:
    return out_dir_for(hid) / f"truth_data_seed{SEED}{preproc_tag()}.pt"


def runs_dir(hid: str) -> pathlib.Path:
    return out_dir_for(hid) / "runs" / f"seed{SEED}{preproc_tag()}"


# --------------------------------------------------------------------------- #
# Truth dataset                                                                #
# --------------------------------------------------------------------------- #
def make_data(hid: str, device) -> None:
    truth = make_world(hid, "M0", "truth", device)
    truth.load_theta()
    samples = load_train_sun_positions()
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(samples))

    poses = []
    for i in order:
        s = samples[int(i)]
        sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)
        motors = truth.motors_for(sun)
        with torch.no_grad():
            flux, bf, cap = truth.render(int(i), sun, motors, capture=True)
        e_px = cap["bitmap_e"][0].mean(dim=0).cpu().numpy()
        u_px = cap["bitmap_u"][0].mean(dim=0).cpu().numpy()
        if not looks_reachable(e_px, u_px) or float(flux.sum()) <= 0:
            log.info(f"sample {s['sample_id']}: unreachable, skipped")
            continue
        flux_b = preprocess(flux)
        poses.append({
            "key": int(i), "sample_id": s["sample_id"],
            "sun_az": s["sun_azimuth_deg"], "sun_el": s["sun_elevation_deg"],
            "sun": sun.cpu(), "motors": motors[0].cpu(), "flux": flux_b.cpu(),
            "centroid_enu": truth.centroid_enu(flux_b).detach().cpu(), "blocked": bf,
        })
        log.info(f"sample {s['sample_id']} az={s['sun_azimuth_deg']:.0f} el={s['sun_elevation_deg']:.0f} "
                 f"blocked={bf*100:.1f}%  ({len(poses)})")
        if len(poses) == N_TRAIN + N_TEST:
            break
    train, test = poses[:N_TRAIN], poses[N_TRAIN:]
    out = out_dir_for(hid)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train, "test": test, "theta_star": truth.theta_state(), "seed": SEED,
                "sunshape_mrad": calibrated_sunshape_std_mrad(hid)}, data_path(hid))
    log.info(f"wrote {data_path(hid)}: {len(train)} train, {len(test)} test")


# --------------------------------------------------------------------------- #
# Losses                                                                       #
# --------------------------------------------------------------------------- #
class LossBank:
    def __init__(self, world: World, train: list[dict], device):
        self.w, self.device = world, device
        self.extractor = ContourExtractor(tau=0.58, eta=70.0, smoothing_rounds=2,
                                          gaussian_sigma=3.0, gaussian_kernel_size=13).to(device)
        self.contour = WortbergContourLoss(self.extractor, weight_coarse=1e-4, weight_gravity=0.3,
                                           dice_mode="squared")
        self.projection = MultiScaleProjectionLoss(projection_weight=1.0).to(device)
        self.forward_aim = ForwardAimLoss()
        # bitmap resolution is set on the first render
        with torch.no_grad():
            p = train[0]
            world.render(p["key"], p["sun"].to(device), p["motors"].to(device))
        self.bitmap_resolution = world.bitmap_resolution
        self.gt_contour = [
            build_contour_ground_truth(p["flux"].unsqueeze(0).to(device), self.extractor,
                                       self.bitmap_resolution, world.scenario.solar_tower, world.tgt, device)
            for p in train
        ]

    def image_loss(self, kind: str, i: int, pred: torch.Tensor, p: dict) -> torch.Tensor:
        gt = p["flux"].to(self.device)
        if kind == "centroid":
            return ((self.w.centroid_enu(pred)[:3] - p["centroid_enu"][:3].to(self.device)) ** 2).sum()
        if kind == "kl":
            # KL(data || pred) on sum-normalized images, restricted to the spot support of the
            # data (1% of peak). Locally this is the pixel loss weighted by 1/q, i.e. the dim
            # parts of the spot count more; the floor keeps the 1/q weight from amplifying ray
            # noise in near-empty pixels, where it would otherwise dominate.
            keep = gt >= KL_FLOOR * gt.max()
            p_ = gt[keep]
            p_ = p_ / p_.sum().clamp_min(1e-12)
            q_ = pred[keep].clamp_min(0)
            q_ = q_ / q_.sum().clamp_min(1e-12)
            return (p_ * ((p_ + 1e-12).log() - (q_ + 1e-12).log())).sum()
        if kind == "pixel":
            ps = pred / pred.sum().clamp_min(1e-12)
            gs = gt / gt.sum().clamp_min(1e-12)
            return ((ps - gs) ** 2).sum()
        if kind == "projection":
            return self.projection(pred.unsqueeze(0), gt.unsqueeze(0))[0]
        if kind == "contour":
            g = self.gt_contour[i]
            total, _ = self.contour(pred.unsqueeze(0), g.contours, g.distance_maps, g.com_enu,
                                    self.w.tgt, self.bitmap_resolution, self.w.scenario.solar_tower, self.device)
            return total[0]
        raise ValueError(kind)

    def forward_aim_loss(self, train: list[dict]) -> torch.Tensor:
        w = self.w
        n = len(train)
        mask = one_hot_mask(w.hel_idx, n, w.n_hel, self.device)
        w.hg.activate_heliostats(active_heliostats_mask=mask, device=self.device)
        pad = torch.zeros(n, 1, device=self.device)
        w.kin.active_heliostat_positions = w.kin.active_heliostat_positions + torch.cat(
            [w.base_dev[w.hel_idx].expand(n, 3), pad], dim=1)
        motors = torch.stack([p["motors"] for p in train]).to(self.device)
        suns = torch.stack([p["sun"] for p in train]).to(self.device)
        cents = torch.stack([p["centroid_enu"] for p in train]).to(self.device)
        origins = w.kin.active_heliostat_positions[:, :3].detach()
        return self.forward_aim(motors, suns, cents, origins, w.kin, self.device).mean()


# --------------------------------------------------------------------------- #
# Optimization run                                                             #
# --------------------------------------------------------------------------- #
def setup_params(w: World):
    k = w.kin
    for t in (k.translation_deviation_parameters, k.rotation_deviation_parameters,
              k.actuators.optimizable_parameters, k.actuators.non_optimizable_parameters):
        t.requires_grad_(True)
    nonopt_mask = torch.zeros_like(k.actuators.non_optimizable_parameters)
    nonopt_mask[:, indices.actuator_offset, :] = 1.0
    nonopt_mask[:, indices.actuator_pivot_radius, :] = 1.0
    k.actuators.non_optimizable_parameters.register_hook(lambda g: g * nonopt_mask)
    w.base_dev = w.base_dev.detach().clone().requires_grad_(True)
    groups = [
        {"params": [k.rotation_deviation_parameters], "lr": LR["rotation"]},
        {"params": [k.translation_deviation_parameters], "lr": LR["translation"]},
        {"params": [k.actuators.optimizable_parameters], "lr": LR["actuator"]},
        {"params": [k.actuators.non_optimizable_parameters], "lr": LR["non_opt"]},
        {"params": [w.base_dev], "lr": LR["base"]},
    ]
    return torch.optim.Adam(groups)


def lr_factor(step: int, steps: int) -> float:
    """Linear warmup from 1% over WARMUP_STEPS, then cosine down to LR_FINAL_FRACTION."""
    if step < WARMUP_STEPS:
        return 0.01 + 0.99 * step / WARMUP_STEPS
    frac = 0.5 * (1 + math.cos(math.pi * (step - WARMUP_STEPS) / max(1, steps - WARMUP_STEPS)))
    return LR_FINAL_FRACTION + (1 - LR_FINAL_FRACTION) * frac


class AxisEvaluator:
    """Held-out pointing drift of the model world's theta against theta*."""

    def __init__(self, w: World, test: list[dict], device):
        self.w, self.device = w, device
        self.suns = torch.stack([p["sun"] for p in test]).to(device)
        self.motors = torch.stack([p["motors"] for p in test]).to(device)
        with torch.no_grad():
            r, hit = w.reflection_axis(self.suns, self.motors)
        self.r_star, self.hit_star = r.detach(), hit.detach()
        origins = w.kin.active_heliostat_positions[:, :3].detach()
        self.dist = (self.hit_star - origins).norm(dim=-1)

    @torch.no_grad()
    def __call__(self) -> dict:
        r, hit = self.w.reflection_axis(self.suns, self.motors)
        dir_err = angle_mrad(r, self.r_star)
        hit_err = (hit - self.hit_star).norm(dim=-1) / self.dist * 1000.0
        return {
            "axis_dir_mrad_median": float(dir_err.median()), "axis_dir_mrad_mean": float(dir_err.mean()),
            "axis_hit_mrad_median": float(hit_err.median()), "axis_hit_mrad_mean": float(hit_err.mean()),
            "axis_dir_mrad_all": dir_err.cpu().tolist(), "axis_hit_mrad_all": hit_err.cpu().tolist(),
        }


@torch.no_grad()
def heldout_centroid_error(w: World, test: list[dict], dists: torch.Tensor, device) -> dict:
    """Secondary metric: model-world centroid at current theta vs truth-world measured centroid."""
    errs = []
    for j, p in enumerate(test):
        flux, _ = w.render(p["key"], p["sun"].to(device), p["motors"].to(device))
        c = w.centroid_enu(preprocess(flux))
        errs.append(float((c[:3] - p["centroid_enu"][:3].to(device)).norm() / dists[j] * 1000.0))
    return {"centroid_mrad_median": float(np.median(errs)), "centroid_mrad_mean": float(np.mean(errs)),
            "centroid_mrad_all": errs}


def run(hid: str, condition: str, loss_kind: str, start: str, steps: int, device) -> None:
    out = out_dir_for(hid)
    data = torch.load(data_path(hid), map_location=device)
    train, test = data["train"], data["test"]
    w = make_world(hid, condition, "model", device)
    w.load_theta()
    ev = AxisEvaluator(w, test, device)

    if start == "perturbed":
        k = w.kin
        k.rotation_deviation_parameters.data[w.hel_idx, indices.first_joint_tilt_n] += PERTURB_RAD
        k.rotation_deviation_parameters.data[w.hel_idx, indices.first_joint_tilt_u] += PERTURB_RAD

    bank = LossBank(w, train, device) if loss_kind != "forward_aim" else None
    if bank is None:
        bank = LossBank.__new__(LossBank)
        bank.w, bank.device, bank.forward_aim = w, device, ForwardAimLoss()
    opt = setup_params(w)
    base_lrs = [g["lr"] for g in opt.param_groups]
    for g, lr0 in zip(opt.param_groups, base_lrs):
        g["lr"] = lr0 * lr_factor(0, steps)

    init = {**ev(), **heldout_centroid_error(w, test, ev.dist, device)}
    log.info(f"[{condition}/{loss_kind}/{start}] init: axis_dir={init['axis_dir_mrad_median']:.3f} "
             f"axis_hit={init['axis_hit_mrad_median']:.3f} centroid={init['centroid_mrad_median']:.3f} mrad")
    history = []
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad()
        if loss_kind == "forward_aim":
            loss = bank.forward_aim_loss(train)
            loss.backward()
            loss_val = float(loss)
        else:
            loss_val = 0.0
            for i, p in enumerate(train):
                flux, _ = w.render(p["key"], p["sun"].to(device), p["motors"].to(device))
                li = bank.image_loss(loss_kind, i, preprocess(flux), p) / len(train)
                li.backward()
                loss_val += float(li)
        opt.step()
        for g, lr0 in zip(opt.param_groups, base_lrs):
            g["lr"] = lr0 * lr_factor(step + 1, steps)
        m = ev()
        history.append({"step": step, "loss": loss_val, "axis_dir_mrad": m["axis_dir_mrad_median"],
                        "axis_hit_mrad": m["axis_hit_mrad_median"]})
        if step % 25 == 0 or step == steps - 1:
            log.info(f"[{condition}/{loss_kind}/{start}] step {step:3d} loss={loss_val:.4e} "
                     f"axis_dir={m['axis_dir_mrad_median']:.3f} axis_hit={m['axis_hit_mrad_median']:.3f} "
                     f"({time.time() - t0:.0f}s)")

    final = {**ev(), **heldout_centroid_error(w, test, ev.dist, device)}
    rec = {
        "seed": SEED, "heliostat": hid, "condition": condition, "loss": loss_kind, "start": start,
        "steps": steps, "n_train": len(train), "n_test": len(test),
        "surface_points": SURFACE_POINTS, "model_rays": MODEL_RAYS, "lr": LR,
        "train_blocked": [p["blocked"] for p in train],
        "init": init, "final": final, "history": history, "runtime_s": time.time() - t0,
    }
    runs = runs_dir(hid)
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{condition}_{loss_kind}_{start}.json"
    path.write_text(json.dumps(rec, indent=1))
    log.info(f"wrote {path}: final axis_dir={final['axis_dir_mrad_median']:.3f} "
             f"axis_hit={final['axis_hit_mrad_median']:.3f} centroid={final['centroid_mrad_median']:.3f}")


# --------------------------------------------------------------------------- #
# Probe: conventions + timing                                                  #
# --------------------------------------------------------------------------- #
def probe(hid: str, device) -> None:
    samples = load_train_sun_positions()
    s = samples[len(samples) // 2]
    sun = torch.tensor(s["incident_ray_direction"] + [0.0], dtype=torch.float, device=device)

    # 1) ideal surface, no blocking, tiny sunshape: rendered centroid must sit on the axis hit point
    w = World(hid, "ideal", False, 0.05, MODEL_RAYS, MODEL_SEED, device)
    w.load_theta()
    motors = w.motors_for(sun, offset_enu=(0.6, 0.0, 0.9))
    with torch.no_grad():
        flux, _ = w.render(0, sun, motors)
        c_raw = w.centroid_enu(flux)
        c_flip = w.centroid_enu(torch.flip(flux, dims=[0]))
        _, hit = w.reflection_axis(sun.view(1, 4), motors)
    log.info(f"axis hit      : {hit[0].cpu().numpy().round(3)}")
    log.info(f"centroid raw  : {c_raw[:3].cpu().numpy().round(3)}  |d|={float((c_raw[:3]-hit[0]).norm()):.3f} m")
    log.info(f"centroid flip : {c_flip[:3].cpu().numpy().round(3)}  |d|={float((c_flip[:3]-hit[0]).norm()):.3f} m")

    # 2) contour row vs flux row in the raw image: upper rim must have the smaller row index
    ext = ContourExtractor(tau=0.58, eta=70.0, smoothing_rounds=2, gaussian_sigma=3.0, gaussian_kernel_size=13)
    wr = World(hid, "real", False, 3.0, MODEL_RAYS, MODEL_SEED, device)
    wr.load_theta()
    with torch.no_grad():
        f = gaussian_blur(wr.render(0, sun, motors)[0])
        c = ext(f.unsqueeze(0))[0]
    rows = torch.arange(f.shape[0], dtype=torch.float)
    flux_row = float((f.sum(1) * rows).sum() / f.sum())
    cont_row = float((c.sum(1) * rows).sum() / c.sum())
    log.info(f"raw image: flux COM row={flux_row:.1f}, contour COM row={cont_row:.1f} "
             f"-> contour is {'UPPER' if cont_row < flux_row else 'LOWER'} rim (row 0 = top)")

    # 3) timing: one blocked render + backward
    t = make_world(hid, "M0", "model", device)
    t.load_theta()
    setup_params(t)
    t0 = time.time()
    flux, bf = t.render(0, sun, motors)
    t1 = time.time()
    get_center_of_mass(bitmaps=gaussian_blur(flux).unsqueeze(0), device=device).sum().backward()
    t2 = time.time()
    log.info(f"blocked render {t1-t0:.2f}s + backward {t2-t1:.2f}s  (blocked={bf*100:.1f}%)")
    g = t.kin.rotation_deviation_parameters.grad
    log.info(f"rotation grad row: {None if g is None else g[t.hel_idx].tolist()}")


# --------------------------------------------------------------------------- #
# Aggregate                                                                    #
# --------------------------------------------------------------------------- #
def aggregate(hid: str) -> None:
    out = out_dir_for(hid)
    recs = [json.loads(p.read_text()) for p in sorted(runs_dir(hid).glob("*.json"))]
    lines = ["| condition | loss | start | axis dir init | axis dir final | axis hit final | centroid init | centroid final |",
             "|---|---|---|---|---|---|---|---|"]
    order = {c: i for i, c in enumerate(CONDITIONS)}
    lorder = {l: i for i, l in enumerate(LOSSES)}
    recs.sort(key=lambda r: (order[r["condition"]], r["start"], lorder[r["loss"]]))
    for r in recs:
        i, f = r["init"], r["final"]
        lines.append(f"| {r['condition']} | {r['loss']} | {r['start']} | {i['axis_dir_mrad_median']:.3f} | "
                     f"{f['axis_dir_mrad_median']:.3f} | {f['axis_hit_mrad_median']:.3f} | "
                     f"{i['centroid_mrad_median']:.3f} | {f['centroid_mrad_median']:.3f} |")
    table = "\n".join(lines)
    (out / f"summary_table_seed{SEED}{preproc_tag()}.md").write_text(table + "\n")
    print(table)
    _plot(recs, out)


def _plot(recs: list[dict], out: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"centroid": "#c44e52", "contour": "#55a868", "pixel": "#c9a227",
              "projection": "#4c72b0", "kl": "#9467bd", "forward_aim": "#7f7f7f"}
    truth = [r for r in recs if r["start"] == "truth"]
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in truth)]
    if conds:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        width = 0.16
        for j, loss in enumerate(LOSSES):
            xs, ys, lo, hi = [], [], [], []
            for ci, c in enumerate(conds):
                rr = [r for r in truth if r["condition"] == c and r["loss"] == loss]
                if not rr:
                    continue
                vals = np.array(rr[0]["final"]["axis_dir_mrad_all"])
                med = np.median(vals)
                xs.append(ci + (j - (len(LOSSES) - 1) / 2) * width)
                ys.append(med)
                lo.append(med - np.percentile(vals, 25))
                hi.append(np.percentile(vals, 75) - med)
            if xs:
                ax.bar(xs, ys, width, yerr=[lo, hi], color=colors[loss], label=loss, capsize=2)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels({"M0": "M0 exact model", "M1": "M1 ideal surface", "M2": "M2 no blocking",
                            "M3": "M3 wrong sunshape"}[c] for c in conds)
        ax.set_ylabel("true axis drift [mrad]")
        ax.set_title("Start at truth - held-out drift of the true reflection axis (median, IQR)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"axis_drift_by_condition_seed{SEED}{preproc_tag()}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, start in zip(axes, STARTS):
        for r in recs:
            if r["start"] != start:
                continue
            ls = {"M0": "-", "M1": "--", "M2": ":", "M3": "-."}[r["condition"]]
            ax.plot([h["axis_dir_mrad"] for h in r["history"]], ls, color=colors[r["loss"]],
                    label=f"{r['condition']} {r['loss']}")
        ax.set_title(f"start = {start}")
        ax.set_xlabel("step")
        ax.set_ylabel("true axis drift [mrad]")
        ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / f"axis_drift_trajectories_seed{SEED}{preproc_tag()}.png", dpi=150)
    plt.close(fig)


FIELD_HELIOSTATS = ("AA23", "AE32", "AF46", "AI38", "AO29", "AY37", "BA72", "BC60", "BE25", "BE37")
SEEDS = (0,)
COND_LABELS = {"M0": "M0 exact model", "M1": "M1 ideal surface", "M2": "M2 no blocking",
               "M3": "M3 wrong sunshape"}
LOSS_COLORS = {"centroid": "#c44e52", "contour": "#55a868", "pixel": "#c9a227",
               "projection": "#4c72b0", "kl": "#9467bd", "forward_aim": "#7f7f7f"}


def field_aggregate() -> None:
    """All heliostats x seeds: medians, paired comparison against the centroid loss, plot."""
    from scipy.stats import wilcoxon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = _ROOT / "new_outputs" / "loss_axis_bias_field" / f"field10{preproc_tag()}"
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for hid in FIELD_HELIOSTATS:
        for sd in SEEDS:
            _saved, globals()["SEED"] = SEED, sd
            _dir = runs_dir(hid)
            globals()["SEED"] = _saved
            for p in sorted(_dir.glob("*.json")):
                r = json.loads(p.read_text())
                r["seed"] = sd
                recs.append(r)
    key = {(r["heliostat"], r["seed"], r["condition"], r["loss"], r["start"]): r for r in recs}
    units = [(h, sd) for h in FIELD_HELIOSTATS for sd in SEEDS]

    def val(h, sd, c, l, st, metric="axis_dir_mrad_median"):
        r = key.get((h, sd, c, l, st))
        return None if r is None else r["final"][metric]

    lines = [f"# Loss bias on the true reflection axis - {len(FIELD_HELIOSTATS)} heliostats x {len(SEEDS)} seeds",
             "", f"{len(recs)} runs. Each run's value is the median over 30 held-out poses; the table gives",
             "the median (and 25-75% range) of that value over heliostat x seed.", ""]
    for metric, title in (("axis_dir_mrad_median", "True axis direction drift [mrad], start at truth"),
                          ("axis_hit_mrad_median", "True axis hit-point drift [mrad], start at truth"),
                          ("centroid_mrad_median", "Centroid error vs measured, held-out [mrad], start at truth")):
        lines += [f"## {title}", "", "| model | " + " | ".join(LOSSES) + " |",
                  "|---|" + "---|" * len(LOSSES)]
        for c in CONDITIONS:
            cells = []
            for l in LOSSES:
                v = [x for x in (val(h, sd, c, l, "truth", metric) for h, sd in units) if x is not None]
                cells.append(f"{np.median(v):.2f} ({np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f})"
                             if v else "-")
            lines.append(f"| {COND_LABELS[c]} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## Paired against the centroid loss (axis direction, start at truth)", "",
              "wins = heliostat-seed pairs where the loss drifts less than centroid; "
              "delta = median of (loss - centroid); p = Wilcoxon signed-rank.", "",
              "| model | loss | wins | median delta [mrad] | p |", "|---|---|---|---|---|"]
    for c in CONDITIONS:
        for l in LOSSES:
            if l == "centroid":
                continue
            pairs = [(val(h, sd, c, l, "truth"), val(h, sd, c, "centroid", "truth")) for h, sd in units]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            d = np.array([a - b for a, b in pairs])
            try:
                pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                pv = float("nan")
            lines.append(f"| {c} | {l} | {int((d < 0).sum())}/{len(d)} | {np.median(d):+.2f} | {pv:.3f} |")
    lines.append("")

    lines += ["## Per heliostat (axis direction, start at truth, median over seeds)", "",
              "| heliostat | model | " + " | ".join(LOSSES) + " |", "|---|---|" + "---|" * len(LOSSES)]
    for h in FIELD_HELIOSTATS:
        for c in CONDITIONS:
            cells = []
            for l in LOSSES:
                v = [x for x in (val(h, sd, c, l, "truth") for sd in SEEDS) if x is not None]
                cells.append(f"{np.median(v):.2f}" if v else "-")
            lines.append(f"| {h} | {c} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += ["## Sanity: recovery from the perturbed start with the exact model (M0)", "",
              "fraction of the initial held-out axis error that remains at the end (lower is better)", "",
              "| loss | median | worst |", "|---|---|---|"]
    for l in LOSSES:
        fr = [key[(h, sd, "M0", l, "perturbed")]["final"]["axis_dir_mrad_median"]
              / key[(h, sd, "M0", l, "perturbed")]["init"]["axis_dir_mrad_median"]
              for h, sd in units if (h, sd, "M0", l, "perturbed") in key]
        if fr:
            lines.append(f"| {l} | {np.median(fr):.2f} | {np.max(fr):.2f} |")
    lines.append("")
    lines += ["## Start at truth vs perturbed start: do they end at the same place?", "",
              "median |truth-start drift - perturbed-start drift| [mrad]", "",
              "| model | " + " | ".join(LOSSES) + " |", "|---|" + "---|" * len(LOSSES)]
    for c in CONDITIONS:
        cells = []
        for l in LOSSES:
            d = [abs(val(h, sd, c, l, "truth") - val(h, sd, c, l, "perturbed")) for h, sd in units
                 if val(h, sd, c, l, "truth") is not None and val(h, sd, c, l, "perturbed") is not None]
            cells.append(f"{np.median(d):.2f}" if d else "-")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    (out / "summary_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    markers = {h: marker_cycle[i % len(marker_cycle)] for i, h in enumerate(FIELD_HELIOSTATS)}
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.16
    rng = np.random.default_rng(0)
    for j, l in enumerate(LOSSES):
        for ci, c in enumerate(CONDITIONS):
            x0 = ci + (j - (len(LOSSES) - 1) / 2) * width
            vals = [(h, val(h, sd, c, l, "truth")) for h, sd in units]
            vals = [(h, v) for h, v in vals if v is not None]
            if not vals:
                continue
            ax.bar(x0, np.median([v for _, v in vals]), width, color=LOSS_COLORS[l], alpha=0.85,
                   label=l if ci == 0 else None)
            for h, v in vals:
                ax.scatter(x0 + rng.uniform(-0.04, 0.04), v, s=12, marker=markers[h],
                           facecolor="white", edgecolor="black", linewidth=0.6, zorder=3)
    for h, m in markers.items():
        ax.scatter([], [], marker=m, facecolor="white", edgecolor="black", label=h)
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([COND_LABELS[c] for c in CONDITIONS])
    ax.set_ylabel("true axis drift [mrad]")
    ax.set_title("Start at truth - held-out true axis drift (bar = median, marker = heliostat x seed)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "axis_drift_field.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("heliostat", nargs="?", default="BA72")
    ap.add_argument("--field-aggregate", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--make-data", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--condition", choices=CONDITIONS)
    ap.add_argument("--loss", choices=LOSSES)
    ap.add_argument("--start", choices=STARTS, default="truth")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preproc", choices=("blur", "denoise"), default="blur")
    ap.add_argument("--preproc-sigma", type=float, default=None)
    args = ap.parse_args()

    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = get_device()
    global SEED, PREPROC, PREPROC_SIGMA
    SEED = args.seed
    PREPROC = args.preproc
    if args.preproc_sigma is not None:
        PREPROC_SIGMA = args.preproc_sigma

    if args.field_aggregate:
        field_aggregate()
    elif args.probe:
        probe(args.heliostat, device)
    elif args.make_data:
        make_data(args.heliostat, device)
    elif args.aggregate:
        aggregate(args.heliostat)
    else:
        if not (args.condition and args.loss):
            ap.error("--condition and --loss required")
        run(args.heliostat, args.condition, args.loss, args.start, args.steps, device)


if __name__ == "__main__":
    main()
