"""Separate sun-size and blocking estimation per photo, tested on simulated BA72 photos (truth known).

Pipeline, per photo (each step only uses the image, its sun direction and its motor-derived record):
  1. sun size      variance method: re-aim the blocking-free prediction at the measured centroid,
                   render it at 3 sun sizes, invert spread(sun) for the photo's own spread
                   (blockmix_ba72.score; blocking removes flux from inside the spot, the spread is set by
                   the blurred edge, so the estimate should not care about blocking)
  2. detection     spot-shape change vs a blocking-free prediction at that sun size, compared with
                   simulated clean renders under random kinematic error (z score; the flag limit 7.58 is
                   the one calibrated on the clean sets of draws 1 and 2 in the blockmix experiment)
  3. blocking      with the sun size FIXED to step 1: fit aim (right, up on the plate) + one tilt per
                   real blocker (AZ70, AZ71, BA71; 1 = stowed, 0 = upright facing BA72's beam path) by
                   minimising KL(photo || prediction); coarse tilt grid, then Nelder-Mead

Simulated test dataset (``datasets/synthetic/ba72_blockmix_s0/sunvar``): the 49 draw-0 train sun
positions and theta*, sun size uniform in [3, 4] mrad per photo, the 24 blockmix mix50 photos blocked
with an independent random tilt per real blocker (redrawn until >= 8 % blocked), the rest clean.

Outputs: new_outputs/BA72/sunblock_pipeline/ (records json + 4 plots).

Usage
-----
    python sunblock_pipeline_ba72.py all          # generate + estimate + fit + plots
    python sunblock_pipeline_ba72.py plots        # redraw from the saved records
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import pathlib
import shutil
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

from artist.util import get_device, set_logger_config  # noqa: E402

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_amount_fit import _register, chi2, model_image  # noqa: E402
from blocking_detection_features import ShapeDescriptor  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from heliostat_context import target_plate_dimensions  # noqa: E402
from blocking_utils import (  # noqa: E402
    aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces,
)
from validate_blocking_flux import identify_blockers  # noqa: E402

log = logging.getLogger("sunblock")

DRAW = 0
VARIANT = "sunvar"
SUN_RANGE = (3.0, 4.0)
SUN_SEED = 2024
TILT_SEED = 7
MIN_BLOCKED_PCT = 8.0
MAX_REDRAWS = 15
Z_LIMIT = 7.576  # blockmix draw-0 limit: 99th percentile of z_max on the clean train sets of draws 1 and 2
TILT_GRID = (1.0, 0.66, 0.33, 0.0)
FIT_SEEDS = 4            # renders averaged per candidate (their noise is subtracted in the chi-square)
FIT_SEED0 = 1000
FLOOR_SEED0 = 90_000
MAXFEV_TILTS = 40
OUT = gen._ROOT / "new_outputs" / "BA72" / "sunblock_pipeline"
COL = {"clean": "#8C8C8C", "blocked": "#D55E00", "flag": "#0072B2"}


def data_dir() -> pathlib.Path:
    return bm.root(DRAW) / VARIANT


# --------------------------------------------------------------------------------------------- #
# 0. Simulated dataset                                                                           #
# --------------------------------------------------------------------------------------------- #
class SunVarWorld(bm.TrueWorld):
    """The blockmix truth world with a settable sun size and one tilt per real blocker."""

    def real_blockers(self, i: int) -> list[int]:
        return [b for b in self.blockers(i) if self.hg.names[b] in bm.REAL_BLOCKERS]

    def set_sun(self, std_mrad: float) -> None:
        gen.apply_sunshape(self.scenario, gsd.N_RAYS, std_mrad, self.device)
        self.scenario.set_number_of_rays(gsd.N_RAYS)

    def render_tilts(self, i: int, tilts: dict[int, float] | None,
                     seed: int = gen.GENERATE_SEED) -> tuple[np.ndarray, float, torch.Tensor]:
        """Like TrueWorld.render, but each real blocker row gets its own tilt (None: no blocking)."""
        hg, device, sc = self.hg, self.device, self.scenario
        sun, tgt = self.rays[i:i + 1], self.targets[i:i + 1]
        aim = self.spots[i:i + 1].clone()
        surfaces = None
        if tilts is not None:
            surfaces = aimed_neighbour_surfaces(hg, sc, self.rays[i], int(tgt.item()), device,
                                                target_index_override=self.receiver)
            los = aim[0, :3].detach().cpu() - self.hel_pos
            for row, t in tilts.items():
                surfaces[row] = manually_rotated_surfaces(hg, row, blocker_rotation_facing_direction(los, t)).to(device)
        mask = bm.one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            kin = hg.kinematics
            kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                [self.base_pos[self.hel_idx:self.hel_idx + 1, :3], torch.zeros(1, 1, device=device)], dim=1)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim, incident_ray_directions=sun, active_heliostats_mask=mask, device=device)
            tracer = bm.HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=surfaces is not None,
                                           world_size=1, rank=0, batch_size=1, random_seed=seed)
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


def generate(device) -> None:
    free = bm.root(DRAW) / "defl_free" / "dataset"
    plan = json.loads((gen._ROOT / "datasets" / "synthetic" / "ba72_blockmix_plan.json").read_text())
    blocked_idx = {x["train_index"] for x in plan["blocked"]}
    world = SunVarWorld(DRAW, device)
    s, e = world.boundaries["train"]
    out = data_dir() / "dataset"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(free, out)
    rng_sun, rng_tilt = np.random.default_rng(SUN_SEED), np.random.default_rng(TILT_SEED)
    truth, t0 = [], time.time()
    for k in range(e - s):
        i = s + k
        sun = float(rng_sun.uniform(*SUN_RANGE))
        world.set_sun(sun)
        rows = world.real_blockers(i)
        rec = {"train_index": k, "sun_mrad": sun, "blocked": False, "blocked_pct": 0.0, "tilts": {}, "single_pct": {}}
        if k in blocked_idx and rows:
            best = None
            for _ in range(MAX_REDRAWS):
                tilts = {row: float(rng_tilt.uniform(0.0, 1.0)) for row in rows}
                flux, bf, cen = world.render_tilts(i, tilts)
                if best is None or bf > best[2]:
                    best = (tilts, flux, bf, cen)
                if bf * 100 >= MIN_BLOCKED_PCT:
                    break
            tilts, flux, bf, cen = best
            rec.update(blocked=True, blocked_pct=bf * 100, tilts={world.hg.names[r]: t for r, t in tilts.items()})
            for row in rows:  # each neighbour's own share: only it tilted, the others stowed
                solo = {r: (tilts[r] if r == row else 1.0) for r in rows}
                rec["single_pct"][world.hg.names[row]] = world.render_tilts(i, solo)[1] * 100
        else:
            flux, _, cen = world.render_tilts(i, None)
        bm._save_sample(out / "train" / bm.HID / f"{k:04d}", flux, cen)
        truth.append(rec)
        log.info(f"  gen #{k:02d} sun {sun:.2f} {'B' if rec['blocked'] else '-'} {rec['blocked_pct']:5.1f}% "
                 f"{ {n: round(v, 1) for n, v in rec['single_pct'].items()} } ({time.time() - t0:.0f}s)")
    (data_dir() / "truth.json").write_text(json.dumps(truth, indent=1))


# --------------------------------------------------------------------------------------------- #
# 1 + 2. Sun size and detection (the blockmix detector, unchanged)                               #
# --------------------------------------------------------------------------------------------- #
def estimate(r: LadderRenderer) -> None:
    bm.score(DRAW, VARIANT, r)  # writes data_dir()/detector_scores.json


# --------------------------------------------------------------------------------------------- #
# 3. Blocking pattern with the sun size fixed                                                    #
# --------------------------------------------------------------------------------------------- #
def fit(r: LadderRenderer, max_photos: int | None = None, only: set[int] | None = None, split_name: str = "train",
        truth_name: str = "truth.json", scores_name: str = "detector_scores.json",
        out_name: str = "records.json") -> None:
    """Step 3 on every photo (or only the train indices in ``only``): tilt grid + Nelder-Mead on the
    debiased chi-square, sun size fixed."""
    hg, dev = r.hg, r.device
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    split = data_dir() / "dataset" / split_name / bm.HID
    truth = {x["train_index"]: x for x in json.loads((data_dir() / truth_name).read_text())}
    scores = {x["train_index"]: x for x in json.loads((data_dir() / scores_name).read_text())}
    records, arrays, t0 = [], {}, time.time()
    for d in sorted(split.iterdir())[:max_photos]:
        k = int(d.name)
        if only is not None and k not in only:
            continue
        cal = json.loads((d / "calibration_properties.json").read_text())
        raw = np.flipud(np.asarray(Image.open(d / "flux_image.png"), dtype=np.float64) / 255.0).copy()
        tt = int(cal["target_area_index"])
        sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
        aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
        w, h = target_plate_dimensions(r.scenario, tt)

        def desc(f: np.ndarray) -> ShapeDescriptor:
            return ShapeDescriptor(f, w, h)

        s_hat = scores[k]["sun_fit_mrad"]
        r.set_sunshape(s_hat)
        rows = [b for b in identify_blockers(r.scenario, hg, r.hel_idx, sun[0], tt, aim, dev)
                if hg.names[b] in bm.REAL_BLOCKERS]
        los = aim[0, :3].detach().cpu() - hel_pos
        with torch.no_grad():
            base_surf = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)

        def renders(tilts: list[float] | None, n: int = FIT_SEEDS) -> list[tuple[np.ndarray, float]]:
            surf = None
            if tilts is not None and rows:
                surf = base_surf.clone()
                for row, t in zip(rows, tilts):
                    surf[row] = manually_rotated_surfaces(
                        hg, row, blocker_rotation_facing_direction(los, float(np.clip(t, 0.0, 1.0)))).to(dev)
            out = []
            for s in range(n):  # the same seeds for every candidate: a deterministic objective
                f, bf = r.render(sun, [], None, surf is not None, seed=FIT_SEED0 + s, blur_sigma=0, aim_point=aim,
                                 target_index=tt, surfaces=surf)
                m = f.max()
                out.append((np.round(f / m * 255) / 255 if m > 0 else f, bf))
            return out

        gd = desc(raw)
        g = _register(gd, gd.mu)  # everything is registered onto the photo's own centroid
        p0 = model_image(renders(None), gd.mu, desc)
        weight = 1.0 / np.maximum(p0[0], 0.05 * p0[0].max())
        chi_none = chi2(g, p0, weight)
        cache: dict[tuple, tuple[float, float, np.ndarray]] = {}

        def evaluate(tilts) -> float:
            key = tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in tilts)
            if key not in cache:
                rr = renders(list(key))
                mi = model_image(rr, gd.mu, desc)
                cache[key] = (chi2(g, mi, weight), float(np.mean([b for _, b in rr])) * 100, mi[0])
            return cache[key][0]

        rec = {"train_index": k, "target": tt, "sun_true": truth[k]["sun_mrad"], "sun_fit": s_hat,
               "z_max": scores[k]["z_max"], "flagged": bool(scores[k]["z_max"] > Z_LIMIT),
               "truly_blocked": truth[k]["blocked"], "true_pct": truth[k]["blocked_pct"],
               "true_single_pct": truth[k]["single_pct"], "true_tilts": truth[k]["tilts"],
               "blockers": [hg.names[b] for b in rows], "chi2_noblock": chi_none,
               "l1_noblock": 0.5 * float(np.abs(g - p0[0]).sum())}
        fit_img = p0[0]
        if rows:
            for combo in itertools.product(TILT_GRID, repeat=len(rows)):
                evaluate(combo)
            start = min(cache, key=lambda c: cache[c][0])
            simplex = [list(start)] + [list(np.clip(np.array(start) + np.eye(len(rows))[j] * (-0.15 if start[j] > 0.5
                                                                                             else 0.15), 0, 1))
                                       for j in range(len(rows))]
            minimize(evaluate, list(start), method="Nelder-Mead",
                     options={"initial_simplex": simplex, "maxfev": MAXFEV_TILTS, "xatol": 1e-2, "fatol": 1e-9})
            best = min(cache, key=lambda c: cache[c][0])
            chi_best, pct, img = cache[best]
            use = chi_best < chi_none
            fit_img = img if use else p0[0]
            single = {}
            for j, row in enumerate(rows):  # each neighbour's own share at the fitted pose
                solo = [best[n] if n == j else 1.0 for n in range(len(rows))]
                single[hg.names[row]] = float(np.mean([b for _, b in renders(solo, 2)])) * 100 if use else 0.0
            rec.update(chi2_fit=min(chi_best, chi_none), fit_pct=pct if use else 0.0, fit_single_pct=single,
                       fit_tilts={hg.names[row]: t for row, t in zip(rows, best)} if use else {},
                       n_evals=len(cache))
        else:
            rec.update(chi2_fit=chi_none, fit_pct=0.0, fit_single_pct={}, fit_tilts={}, n_evals=0)
        rec["l1_fit"] = 0.5 * float(np.abs(g - fit_img).sum())
        records.append(rec)
        arrays[f"{k}_photo"], arrays[f"{k}_noblock"], arrays[f"{k}_fit"] = g, p0[0], fit_img
        arrays[f"{k}_weight"] = weight
        log.info(f"  fit #{k:02d} {'B' if rec['truly_blocked'] else '-'} sun {rec['sun_true']:.2f}->{s_hat:.2f} "
                 f"z {rec['z_max']:5.1f}{'*' if rec['flagged'] else ' '} blocked {rec['true_pct']:5.1f}% -> "
                 f"{rec['fit_pct']:5.1f}% | chi2 {chi_none:.4f} -> {rec['chi2_fit']:.4f} | misplaced flux "
                 f"{rec['l1_noblock'] * 100:.1f}% -> {rec['l1_fit'] * 100:.1f}% ({time.time() - t0:.0f}s)")
        (OUT / out_name).write_text(json.dumps(records, indent=1))
    np.savez_compressed(OUT / out_name.replace(".json", "_images.npz").replace("records_images", "images"),
                        **{key: v.astype(np.float32) for key, v in arrays.items()})


def floor(device) -> None:
    """Best achievable match: the photo vs fresh truth-world renders (true sun, true tilts, true theta*).

    Any remaining chi2 / misplaced flux is ray noise + 8-bit quantisation; the gap between this and the
    fit is what the model gets wrong (nominal kinematics, wrong sun size, wrong blocking).
    """
    records = json.loads((OUT / "records.json").read_text())
    arrays = dict(np.load(OUT / "images.npz"))
    world = SunVarWorld(DRAW, device)
    s, _ = world.boundaries["train"]
    w_by_t: dict[int, tuple[float, float]] = {}
    for rec in records:
        k, i = rec["train_index"], s + rec["train_index"]
        tt = rec["target"]
        if tt not in w_by_t:
            w_by_t[tt] = target_plate_dimensions(world.scenario, tt)
        world.set_sun(rec["sun_true"])
        rows = world.real_blockers(i)
        tilts = ({row: rec["true_tilts"][world.hg.names[row]] for row in rows} if rec["truly_blocked"] else None)
        g, weight = arrays[f"{k}_photo"].astype(np.float64), arrays[f"{k}_weight"].astype(np.float64)
        rr = []
        for sd in range(FIT_SEEDS):
            f, bf, _ = world.render_tilts(i, tilts, seed=FLOOR_SEED0 + sd)
            f = np.flipud(f)
            m = f.max()
            rr.append((np.round(f / m * 255) / 255 if m > 0 else f, bf))
        desc = lambda f: ShapeDescriptor(f, *w_by_t[tt])  # noqa: E731
        gd_mu = ShapeDescriptor(arrays[f"{k}_photo"].astype(np.float64), *w_by_t[tt]).mu
        mi = model_image(rr, gd_mu, desc)
        rec["chi2_floor"] = chi2(g, mi, weight)
        rec["l1_floor"] = 0.5 * float(np.abs(g - mi[0]).sum())
        log.info(f"  floor #{k:02d} chi2 {rec['chi2_floor']:.4f} (fit {rec['chi2_fit']:.4f}, no-block "
                 f"{rec['chi2_noblock']:.4f}) misplaced {rec['l1_floor'] * 100:.1f}%")
    (OUT / "records.json").write_text(json.dumps(records, indent=1))


# --------------------------------------------------------------------------------------------- #
# Plots                                                                                          #
# --------------------------------------------------------------------------------------------- #
def plot_gallery(records: list[dict]) -> None:
    """Photo / blocking-free prediction / fitted prediction / photo minus fit, for a few photos."""
    arrays = np.load(OUT / "images.npz")
    blocked = sorted([x for x in records if x["truly_blocked"]], key=lambda x: -x["true_pct"])
    clean = [x for x in records if not x["truly_blocked"]]
    picks = blocked[:: max(1, len(blocked) // 4)][:4] + clean[:: max(1, len(clean) // 2)][:2]
    labels = ("photo", "prediction:\nno blocking", "prediction:\nfitted blocking", "photo - fitted")
    fig, axes = plt.subplots(4, len(picks), figsize=(2.9 * len(picks), 13.2), squeeze=False)
    for j, x in enumerate(picks):
        k = x["train_index"]
        g, p0, pf = (arrays[f"{k}_{n}"] for n in ("photo", "noblock", "fit"))
        vmax = g.max()
        mu = np.array(np.unravel_index(np.argmax(gaussian_filter(g, 4)), g.shape))
        half = 60
        sl = (slice(max(mu[0] - half, 0), mu[0] + half), slice(max(mu[1] - half, 0), mu[1] + half))
        for i, (img, cmap, lo, hi) in enumerate(((g, "inferno", 0, vmax), (p0, "inferno", 0, vmax),
                                                 (pf, "inferno", 0, vmax), (g - pf, "RdBu_r", -0.35 * vmax, 0.35 * vmax))):
            ax = axes[i, j]
            ax.imshow(img[sl], cmap=cmap, origin="lower", vmin=lo, vmax=hi)
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(labels[i], fontsize=10)
        tag = (f"blocked {x['true_pct']:.0f} % (fit {x['fit_pct']:.0f} %)" if x["truly_blocked"]
               else f"clean (fit {x['fit_pct']:.0f} %)")
        axes[0, j].set_title(f"photo #{k}: {tag}\nsun {x['sun_true']:.2f} (est. {x['sun_fit']:.2f}) mrad", fontsize=9)
        axes[1, j].set_xlabel(f"misplaced flux {x['l1_noblock'] * 100:.1f} %", fontsize=9)
        axes[2, j].set_xlabel(f"misplaced flux {x['l1_fit'] * 100:.1f} %"
                              + (f" (floor {x['l1_floor'] * 100:.1f} %)" if "l1_floor" in x else ""), fontsize=9)
    fig.suptitle("BA72 simulated: photo vs prediction (sun size from step 1, blocking from step 3; "
                 "images lined up on their centres)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "step3_gallery.png", dpi=150)
    plt.close(fig)


def plot_similarity(records: list[dict]) -> None:
    """How alike the prediction and the photo are, before and after the blocking fit, vs the noise floor."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    has_floor = all("l1_floor" in x for x in records)
    cols = [("no blocking", "l1_noblock", "#56B4E9"), ("fitted blocking", "l1_fit", "#E69F00")]
    if has_floor:
        cols.append(("truth re-rendered\n(noise floor)", "l1_floor", "#009E73"))
    for ax, (name, group) in zip(axes, (("clean photos", [x for x in records if not x["truly_blocked"]]),
                                        ("blocked photos", [x for x in records if x["truly_blocked"]]))):
        for i, (label, key, color) in enumerate(cols):
            vals = np.array([x[key] for x in group]) * 100
            jit = np.random.default_rng(i).uniform(-0.12, 0.12, len(vals))
            ax.scatter(i + jit, vals, s=28, color=color, edgecolor="black", lw=0.4, zorder=3)
            ax.hlines(np.median(vals), i - 0.3, i + 0.3, color="black", lw=2, zorder=4)
        for x in group:
            ax.plot(range(len(cols)), [x[c[1]] * 100 for c in cols], color="#cccccc", lw=0.6, zorder=1)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c[0] for c in cols])
        ax.set_title(f"{name} (n = {len(group)}); bar = median")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("misplaced flux between photo and prediction [%]")
    fig.suptitle("How alike are the predicted and the photographed flux?", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "flux_similarity.png", dpi=150)
    plt.close(fig)


def plots(records: list[dict]) -> None:
    rb = [x for x in records if x["truly_blocked"]]
    rc = [x for x in records if not x["truly_blocked"]]

    # 1. sun size
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    for grp, name in ((rc, "clean"), (rb, "blocked")):
        ax.scatter([x["sun_true"] for x in grp], [x["sun_fit"] for x in grp], s=36, color=COL[name],
                   edgecolor="black", lw=0.4, label=f"{name} (n = {len(grp)})")
    ax.plot(SUN_RANGE, SUN_RANGE, color="black", lw=1)
    ax.set_xlabel("true sun size [mrad]")
    ax.set_ylabel("estimated sun size [mrad]")
    ax.set_title("step 1: sun size per photo")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter([x["true_pct"] for x in records], [x["sun_fit"] - x["sun_true"] for x in records], s=36,
               c=[COL["blocked" if x["truly_blocked"] else "clean"] for x in records], edgecolor="black", lw=0.4)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("true blocked [%]")
    ax.set_ylabel("sun size error [mrad]")
    ax.set_title("does blocking bias the sun size?")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "step1_sun_size.png", dpi=150)
    plt.close(fig)

    # 2. detection
    fig, ax = plt.subplots(figsize=(7, 5))
    for grp, name in ((rc, "clean"), (rb, "blocked")):
        ax.scatter([x["true_pct"] for x in grp], [max(x["z_max"], 0.1) for x in grp], s=36, color=COL[name],
                   edgecolor="black", lw=0.4, label=name)
    ax.axhline(Z_LIMIT, color=COL["flag"], ls="--", label=f"flag limit (z = {Z_LIMIT:.1f})")
    ax.set_yscale("log")
    ax.set_xlabel("true blocked [%]")
    ax.set_ylabel("detector score z (log)")
    tp = sum(x["flagged"] for x in rb)
    fp = sum(x["flagged"] for x in rc)
    ax.set_title(f"step 2: detection - caught {tp}/{len(rb)}, false alarms {fp}/{len(rc)}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "step2_detection.png", dpi=150)
    plt.close(fig)

    # 3. blocking level and per-neighbour share
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    for x in records:
        ax.scatter(x["true_pct"], x["fit_pct"], s=40, color=COL["blocked" if x["truly_blocked"] else "clean"],
                   edgecolor=COL["flag"] if x["flagged"] else "black", lw=1.6 if x["flagged"] else 0.4)
    lim = max(max(x["true_pct"] for x in records), max(x["fit_pct"] for x in records)) + 2
    ax.plot([0, lim], [0, lim], color="black", lw=1)
    ax.set_xlabel("true blocked [%]")
    ax.set_ylabel("fitted blocked [%]")
    ax.set_title("step 3: total blocking (blue rim = flagged in step 2)")
    ax.grid(alpha=0.3)
    ax = axes[1]
    colors = {"AZ70": "#0072B2", "AZ71": "#009E73", "BA71": "#CC79A7"}
    for x in rb:
        for name, v in x["true_single_pct"].items():
            ax.scatter(v, x["fit_single_pct"].get(name, 0.0), s=36, color=colors.get(name, "grey"),
                       edgecolor="black", lw=0.4)
    for name, c in colors.items():
        ax.scatter([], [], color=c, label=name)
    lim = max([v for x in rb for v in x["true_single_pct"].values()] + [1]) + 2
    ax.plot([0, lim], [0, lim], color="black", lw=1)
    ax.set_xlabel("true blocked by this neighbour alone [%]")
    ax.set_ylabel("fitted blocked by this neighbour alone [%]")
    ax.set_title("step 3: which neighbour blocks (blocked photos)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "step3_blocking.png", dpi=150)
    plt.close(fig)


def summary(records: list[dict]) -> dict:
    rb = [x for x in records if x["truly_blocked"]]
    rc = [x for x in records if not x["truly_blocked"]]
    err = lambda g: [x["sun_fit"] - x["sun_true"] for x in g]  # noqa: E731
    med = lambda g, key: float(np.median([x[key] for x in g])) if all(key in x for x in g) else None  # noqa: E731
    out = {
        "sun_err_mrad": {n: {"median": float(np.median(err(g))), "median_abs": float(np.median(np.abs(err(g)))),
                             "max_abs": float(np.max(np.abs(err(g))))} for n, g in (("clean", rc), ("blocked", rb))},
        "detection": {"caught": sum(x["flagged"] for x in rb), "n_blocked": len(rb),
                      "false_alarms": sum(x["flagged"] for x in rc), "n_clean": len(rc)},
        "blocked_pct_abs_err_median": {n: float(np.median([abs(x["fit_pct"] - x["true_pct"]) for x in g]))
                                       for n, g in (("clean", rc), ("blocked", rb))},
        "misplaced_flux_pct_median": {n: {k: (None if med(g, k) is None else 100 * med(g, k))
                                          for k in ("l1_noblock", "l1_fit", "l1_floor")}
                                      for n, g in (("clean", rc), ("blocked", rb))},
        "chi2_median": {n: {k: med(g, k) for k in ("chi2_noblock", "chi2_fit", "chi2_floor")}
                        for n, g in (("clean", rc), ("blocked", rb))},
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=2))
    log.info(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("generate", "estimate", "fit", "floor", "plots", "all"))
    ap.add_argument("--max-photos", type=int, default=None)
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action in ("generate", "all"):
        generate(get_device())
    if args.action in ("estimate", "fit", "all"):
        r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
        if args.action in ("estimate", "all"):
            estimate(r)
        if args.action in ("fit", "all"):
            fit(r, args.max_photos)
    if args.action in ("floor", "all"):
        floor(get_device())
    if not (OUT / "records.json").exists():
        return
    records = json.loads((OUT / "records.json").read_text())
    summary(records)
    plots(records)
    plot_gallery(records)
    plot_similarity(records)


if __name__ == "__main__":
    main()
