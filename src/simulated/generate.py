"""Simulated calibration datasets of one heliostat: clean, shares of blocked train photos, worst case.

The truth world is the heliostat's neighbourhood scenario (measured mirror surface) with
random kinematic errors theta* (seeded by the heliostat id). The sun width of a photo is the
simulated width of its 30-minute window (``data/sun_windows.py``: 3-4 mrad per window, drifting
0.1 mrad per 10 minutes), so photos taken close in time share nearly one sun. Every photo keeps its real sun direction, target and aim point (the measured
centroid of the real photo it stands for), so the simulated spots spread over the target like
the real ones. The heliostat aims with theta*; its motor positions are stored, so calibration
has to recover theta* from motors and spots, as on real data.

Datasets (``SIMULATED_DATA_DIR/<id>/datasets/<name>/{train,val,test}/<id>/<k>/``, the format
``calibration/train.py`` reads; ``val`` = the benchmark's validation photos):

``clean``   no blocking anywhere
``p10`` .. ``p90``  that share of the 49-50 train photos blocked, for each share the heliostat
            can reach. Blocked photos come from the blockable train photos (screen: some pose
            of the real blockers removes >= 5 %) in a fixed random order, nested over shares
            (the photos blocked at 30 % are also blocked at 50 %). A blocked photo gets an
            independent random tilt per real blocker, redrawn until it loses >= 5 %; the same
            photo has the same tilts in every share.
``worst``   every blockable train photo at its maximum blocking (all its blockers at the same
            tilt, the tilt from {0, 0.2, 0.4, 0.6} that blocks most).

Validation and test photos are clean in every dataset. The truth (blocked share and tilts of
every train photo) is in ``truth/<name>.json``.
"""

from __future__ import annotations

import json
import logging
import pathlib
import shutil
import zlib

import numpy as np
import torch
from PIL import Image

import config as paths
from blocking_study.world import PhotoWorld

log = logging.getLogger("simulated.generate")

SHARES = (10, 30, 50, 70, 90)
BLOCKABLE_MIN_PCT = 5.0       # a photo is blockable / a blocked photo loses at least this
MAX_REDRAWS = 15
WORST_TILTS = (0.0, 0.2, 0.4, 0.6)
RENDER_SEED = 7
FOLDER = {"train": "train", "validation": "val", "test": "test"}
# theta* bounds (uniform +-bound), as in the earlier simulated studies
PERTURB_BOUNDS = {"rotation_rad": (5.0e-3, 4), "translation_m": (0.05, 9), "actuator_angle_rad": (5.0e-3, 2),
                  "actuator_stroke_m": (0.0, 2), "actuator_offset_m": (5.0e-3, 2), "base_position_m": (0.1, 3)}


def heliostat_seed(hid: str) -> int:
    """Stable seed from the id (Python's hash() changes between processes)."""
    return zlib.crc32(hid.encode()) % 1_000_000


def sample_theta_star(hid: str) -> dict[str, list[float]]:
    """The heliostat's kinematic error theta*, seeded by its id.

    ``THETA_SCALE`` in the environment (default 1) multiplies the whole draw, e.g. -1 mirrors
    it and -2 mirrors and doubles it (error-direction experiments); the draw itself is unchanged.
    """
    import os

    scale = float(os.environ.get("THETA_SCALE", "1"))
    rng = np.random.default_rng(heliostat_seed(hid))
    return {k: (scale * rng.uniform(-b, b, n)).tolist() for k, (b, n) in PERTURB_BOUNDS.items()}


def screen_record(hid: str) -> dict:
    path = paths.SCREEN_DIR / f"{hid}.json"
    if not path.exists():
        raise FileNotFoundError(f"no blocking screen for {hid}: {path}")
    return json.loads(path.read_text())


def blockable_train(screen: dict) -> list[int]:
    """Indices (within the train split) of the train photos some blocker pose can block >= 5 %."""
    train = [p for p in screen["per_photo"] if p["split"] == "train"]
    return [k for k, p in enumerate(train) if p["max_pct"] >= BLOCKABLE_MIN_PCT]


def reachable_shares(n_train: int, n_blockable: int) -> list[int]:
    return [p for p in SHARES if 0 < round(p / 100 * n_train) <= n_blockable]


class TruthWorld(PhotoWorld):
    """``PhotoWorld`` with theta* applied to the studied heliostat."""

    def __init__(self, hid: str, device, surface_points: int, rays: int) -> None:
        super().__init__(hid, device, surface_points=surface_points, rays=rays, sun_mrad=3.5)
        from artist.util import indices
        self.theta = sample_theta_star(hid)
        k, j = self.hg.kinematics, self.hel_idx
        t = lambda key: torch.tensor(self.theta[key], dtype=torch.float32, device=device)  # noqa: E731
        k.rotation_deviation_parameters.data[j] += t("rotation_rad")
        k.translation_deviation_parameters.data[j] += t("translation_m")
        k.actuators.optimizable_parameters.data[j, indices.actuator_initial_angle, :] += t("actuator_angle_rad")
        k.actuators.optimizable_parameters.data[j, indices.actuator_initial_stroke_length, :] += t("actuator_stroke_m")
        k.actuators.non_optimizable_parameters.data[j, indices.actuator_offset, :] += t("actuator_offset_m")
        self.base_offset = t("base_position_m")

    def photo(self, i: int, sun_mrad: float, tilts: dict[int, float] | None):
        self.set_sun(sun_mrad)
        return self.render(i, tilts=tilts, seed=RENDER_SEED, base_offset=self.base_offset)


def _write_photo(folder: pathlib.Path, world: PhotoWorld, i: int, flux, centroid, motors) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    cal = {"target_area_index": int(world.targets[i].item()),
           "incident_ray_direction": world.rays[i].cpu().tolist(),
           "focal_spot_enu": centroid.tolist(),
           "motor_position": motors.tolist(),
           "aim_point_enu": world.spots[i].cpu().tolist()}
    (folder / "calibration_properties.json").write_text(json.dumps(cal, indent=1))
    m = flux.max()
    img = (flux / m * 255).clip(0, 255).astype(np.uint8) if m > 1e-12 else np.zeros_like(flux, np.uint8)
    Image.fromarray(img, mode="L").save(folder / "flux_image.png")


def generate(hid: str, device, root: pathlib.Path, surface_points: int = 100, rays: int = 10,
             only: set[str] | None = None) -> dict:
    """Render every photo source once, then assemble the datasets under ``root``. Returns the plan.

    ``only`` restricts the datasets built (e.g. {"clean", "p50", "worst"} for a timing test).
    """
    plan_path = root / "plan.json"
    if plan_path.exists():
        return json.loads(plan_path.read_text())
    if root.exists():  # an interrupted generation: start over (renders are cheap next to training)
        shutil.rmtree(root)
    pool = root / "pool"
    screen = screen_record(hid)
    world = TruthWorld(hid, device, surface_points, rays)
    names = world.hg.names
    real_rows = [names.index(n) for n in screen["real_blockers"]]
    split_of = world.split_of
    split_index = {}  # world index -> (split, k)
    for s in FOLDER:
        idx = [i for i, sp in enumerate(split_of) if sp == s]
        split_index.update({i: (s, k) for k, i in enumerate(idx)})
    train_idx = [i for i, sp in enumerate(split_of) if sp == "train"]
    # true sun width per photo: its 30-minute window's width, drifting within the window
    from data.sun_windows import lookup
    table = lookup(hid)
    suns, windows = [], []
    for i in range(world.n_photos):
        s, k = split_index[i]
        rec = table[(s, k)]
        suns.append(rec["sim_sun_mrad"])
        windows.append(rec["window"])

    blockable = blockable_train(screen)
    order = [blockable[j] for j in np.random.default_rng(heliostat_seed(hid) + 2).permutation(len(blockable))]
    shares = reachable_shares(len(train_idx), len(order))
    n_of = {p: int(round(p / 100 * len(train_idx))) for p in shares}
    wanted = {"clean", *(f"p{p}" for p in shares), *(("worst",) if order else ())}
    if only:
        wanted &= only
    n_rand = max((n_of[p] for p in shares if f"p{p}" in wanted), default=0)

    # clean photos, every split
    for i in range(world.n_photos):
        flux, _, cen, mot = world.photo(i, suns[i], None)
        s, k = split_index[i]
        _write_photo(pool / "clean" / FOLDER[s] / f"{k:04d}", world, i, flux, cen, mot)

    def in_cone(i):
        return [r for r in real_rows if r in world.blockers(i)]

    # random-tilt blocked versions of the first n_rand photos of the order
    truth_rand = {}
    for k in order[:n_rand]:
        i = train_idx[k]
        rows = in_cone(i) or real_rows
        prng = np.random.default_rng(heliostat_seed(hid) * 100 + i)
        best = None
        for _ in range(MAX_REDRAWS):
            tilts = {r: float(prng.uniform(0.0, 1.0)) for r in rows}
            out = world.photo(i, suns[i], tilts)
            if best is None or out[1] > best[1][1]:
                best = (tilts, out)
            if out[1] >= BLOCKABLE_MIN_PCT:
                break
        tilts, (flux, pct, cen, mot) = best
        _write_photo(pool / "rand" / f"{k:04d}", world, i, flux, cen, mot)
        truth_rand[k] = {"blocked_pct": pct, "tilts": {names[r]: t for r, t in tilts.items()}}

    # worst case: every blockable train photo at its maximum
    truth_worst = {}
    if "worst" in wanted:
        for k in order:
            i = train_idx[k]
            rows = in_cone(i) or real_rows
            outs = [(t, world.photo(i, suns[i], {r: t for r in rows})) for t in WORST_TILTS]
            t, (flux, pct, cen, mot) = max(outs, key=lambda o: o[1][1])
            _write_photo(pool / "worst" / f"{k:04d}", world, i, flux, cen, mot)
            truth_worst[k] = {"blocked_pct": pct, "tilts": {names[r]: t for r in rows}}

    # assemble the datasets
    def assemble(name: str, blocked: dict[int, str]) -> None:
        ds = root / "datasets" / name
        for s, folder in FOLDER.items():
            n = sum(1 for sp in split_of if sp == s)
            for k in range(n):
                src = pool / blocked[k] / f"{k:04d}" if (s == "train" and k in blocked) else pool / "clean" / folder / f"{k:04d}"
                shutil.copytree(src, ds / folder / hid / f"{k:04d}")
        (ds / "perturbations.json").write_text(json.dumps({hid: world.theta}, indent=1))
        truth = []
        for k in range(len(train_idx)):
            src = blocked.get(k)
            t = (truth_rand if src == "rand" else truth_worst).get(k) if src else None
            truth.append({"k": k, "sun_mrad": suns[train_idx[k]], "blocked": src is not None,
                          "source": src or "clean", "blocked_pct": t["blocked_pct"] if t else 0.0,
                          "tilts": t["tilts"] if t else {}})
        (root / "truth").mkdir(exist_ok=True)
        (root / "truth" / f"{name}.json").write_text(json.dumps(truth, indent=1))

    datasets = {}
    if "clean" in wanted:
        assemble("clean", {})
        datasets["clean"] = 0
    for p in shares:
        if f"p{p}" in wanted:
            assemble(f"p{p}", {k: "rand" for k in order[:n_of[p]]})
            datasets[f"p{p}"] = n_of[p]
    if "worst" in wanted:
        assemble("worst", {k: "worst" for k in order})
        datasets["worst"] = len(order)

    plan = {"heliostat": hid, "real_blockers": screen["real_blockers"], "n_train": len(train_idx),
            "n_blockable_train": len(order), "order": order, "reachable_shares": shares,
            "datasets": datasets, "suns_mrad": suns, "windows": windows, "theta_star": world.theta,
            "surface_points": surface_points, "rays": rays,
            "rand_pct": {str(k): v["blocked_pct"] for k, v in truth_rand.items()},
            "worst_pct": {str(k): v["blocked_pct"] for k, v in truth_worst.items()},
            "under_min": sum(v["blocked_pct"] < BLOCKABLE_MIN_PCT for v in truth_rand.values())}
    plan_path.write_text(json.dumps(plan, indent=1))
    log.info(f"{hid}: datasets {datasets}, blockable train photos {len(order)}, "
             f"random-tilt photos under {BLOCKABLE_MIN_PCT} %: {plan['under_min']}")
    return plan


def generate_clean_flat(hid: str, device, root: pathlib.Path, plan: dict) -> dict:
    """Dataset ``clean_flat``: the ``clean`` photos re-rendered with blocking on and every
    neighbour of the group horizontal (tilt 1), in every split.

    Everything else is the clean truth world of ``plan`` (theta*, sun directions, window sun
    widths, aim points, render seed, surface points and rays). The neighbours are laid flat by
    ``aimed_neighbour_surfaces(fixed_tilt_rows=all, fixed_tilt=1)``, the same call the ``flat``
    calibration arm makes, so that arm is the exact model of this world.

    Writes ``datasets/clean_flat``, ``truth/clean_flat.json`` (train photos, as the other
    datasets; ``blocked_pct`` = light lost to the flat neighbours) and ``flat_pct.json`` (every
    split). Returns the summary; skipped when ``datasets/clean_flat/done`` exists.
    """
    from blocking_study.blocking_utils import aimed_neighbour_surfaces

    ds = root / "datasets" / "clean_flat"
    summary_path = root / "flat_pct.json"
    if (ds / "done").exists():
        return json.loads(summary_path.read_text())
    if ds.exists():
        shutil.rmtree(ds)
    world = TruthWorld(hid, device, plan["surface_points"], plan["rays"])
    for key, val in plan["theta_star"].items():  # same draw; last-bit round-off differs between OSes
        if not np.allclose(world.theta[key], val, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"{hid}: theta* {key} differs from the plan's")
    rows = [r for r in range(world.hg.number_of_heliostats) if r != world.hel_idx]
    split_of = world.split_of
    split_index = {}
    for s in FOLDER:
        idx = [i for i, sp in enumerate(split_of) if sp == s]
        split_index.update({i: (s, k) for k, i in enumerate(idx)})
    pct = {s: [] for s in FOLDER}
    for i in range(world.n_photos):
        s, k = split_index[i]
        world.set_sun(plan["suns_mrad"][i])
        surfaces = aimed_neighbour_surfaces(world.hg, world.scenario, world.rays[i], int(world.targets[i].item()),
                                            device, fixed_tilt_rows=rows, fixed_tilt=1.0)
        flux, p, cen, mot = world.render(i, seed=RENDER_SEED, base_offset=world.base_offset, surfaces=surfaces)
        _write_photo(ds / FOLDER[s] / hid / f"{k:04d}", world, i, flux, cen, mot)
        pct[s].append(p)
    (ds / "perturbations.json").write_text(json.dumps({hid: world.theta}, indent=1))
    truth = [{"k": k, "sun_mrad": plan["suns_mrad"][i], "blocked": False, "source": "clean",
              "blocked_pct": pct["train"][k], "tilts": {}}
             for k, i in enumerate(i for i, sp in enumerate(split_of) if sp == "train")]
    (root / "truth").mkdir(exist_ok=True)
    (root / "truth" / "clean_flat.json").write_text(json.dumps(truth, indent=1))
    summary = {"heliostat": hid, "neighbours": [world.hg.names[r] for r in rows], "flat_pct": pct,
               "mean_pct": {s: float(np.mean(v)) if v else 0.0 for s, v in pct.items()},
               "max_pct": {s: float(np.max(v)) if v else 0.0 for s, v in pct.items()}}
    summary_path.write_text(json.dumps(summary, indent=1))
    (ds / "done").write_text("")
    log.info(f"{hid}: clean_flat light lost per photo, mean {summary['mean_pct']}, max {summary['max_pct']}")
    return summary
