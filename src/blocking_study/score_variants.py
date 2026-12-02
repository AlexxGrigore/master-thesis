"""Which detection score separates real photos from simulated blocked ones, and still catches
real shadows? Overnight comparison on the 4 paper heliostats (scoring only, no training).

Photo kinds per heliostat:

  sim_clean    simulated, blocking off (pass-2 pool, every split)
  sim_blocked  simulated, blocked (pass-2 pool ``rand`` and ``worst``, train)
  real         real train photos
  real_shadow  the same real train photos with a simulated shadow multiplied in (``inject``)
  real_worst   the same photos with the WORST shadow: the blocker tilts that block the most light
               (grid search, ``inject --worst``)
  sim_shadow   the SAME shadow map as real_shadow (same tilts, renders, transmission), multiplied onto
               the photo's simulated unblocked twin (pool clean/train, same world photo; ``inject --twin``)
  sim_worst    the same for real_worst (``inject --twin --worst``)

``fit`` runs the pass-2 tilt search unchanged (core-covariance distance, tilt grid then
Nelder-Mead, same seeds and sun widths as pass 2 / Run C) and records, for the photo, the
unblocked prediction, the two sun-direction renders and EVERY candidate it rendered, a set of
features. Any distance built from those features can then be scored offline, with its own best
candidate among the rendered ones (``report``):

  cov    pass-2 distance: core covariance difference, sun-size direction removed
  xy     only the covariance's tilt term (Sxy)
  m3     third central moments in the core (lopsidedness), sun-size direction removed
  odd    energy of the odd (point-mirrored) part of the core residual photo - model
  covm3  cov + m3
  full   plain pixel distance of the unit-sum images (whole plate)

and each distance is turned into a score four ways: raw gain d_u - d_b, share 1 - d_b/d_u,
penalised d_u - 2 d_b and d_u - 5 d_b.

Limitation: alternative distances pick their best candidate among the tilts the cov search
rendered (the full grid plus the Nelder-Mead path), not a search of their own.

Usage (from ``src``)::

    python -m blocking_study.score_variants inject BA72
    python -m blocking_study.score_variants fit BA72 real --part 0/3
    python -m blocking_study.score_variants report
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import random
import sys
import time

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))

HIDS = ("BA72", "BF39", "AX39", "AM38")
KINDS = ("sim_clean", "sim_blocked", "real", "real_shadow", "real_worst")
SHADOW_KINDS = ("real_shadow", "real_worst", "real_worst_pert")
TWIN_KINDS = {"sim_shadow": "real_shadow", "sim_worst": "real_worst",  # same shadow on the simulated twin
              "sim_worst_pert": "real_worst_pert"}
PERT_SUN = 1.3        # inject --pert: shadow rendered at 1.3 x the sun width the fit uses
PERT_BASE_M = 0.1     # ... and with a base-position error drawn N(0, 0.1 m) per axis (as simulated data)
WORST_SEEDS = 2                                 # renders per tilt combination when searching the worst shadow
WORST_GRID = {1: (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), 2: (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
              3: (0.0, 0.25, 0.5, 0.75, 1.0)}
import config as _cfg  # noqa: E402

_NAME = os.environ.get("SV_NAME", "score_variants")
if _cfg.ON_DAIC:  # pass-2 layout lives directly under the umbrella outputs / datasets
    DATA, OUT = _cfg.DATA_ROOT / _NAME, _cfg.OUTPUT_ROOT / _NAME
    PASS2, REAL_SUN = _cfg.OUTPUT_ROOT, _cfg.OUTPUT_ROOT / "real" / "sun"
    SIM_DATA = _cfg.DATA_ROOT / "simulated"
else:
    DATA, OUT = REPO / "datasets" / _NAME, REPO / "new_outputs" / _NAME
    PASS2 = REPO / "outputs" / "daic_2026-11-16"
    REAL_SUN = REPO / "outputs" / "real" / "sun"
    SIM_DATA = REPO / "datasets" / "simulated"

INJECT_SEEDS = 16
INJECT_SMOOTH_PX = float(os.environ.get("SV_SMOOTH", "3.0"))  # 2026-11-22 detection run: 1 px
INJECT_FLOOR = 0.01  # as injected_real_check / fit_core_compare
PHOTO_SUN = os.environ.get("SV_PHOTO_SUN") == "1"  # shadows at the photo's own sun estimate
INJECT_MIN_PCT, INJECT_TRIES = 5.0, 10       # redraw tilts until the shadow takes >= 5 % of the light
MIN_POSSIBLE = 5.0                           # inject only where a neighbour can block >= 5 %
MASK10 = 0.10


# ----------------------------------------------------------------------------------- helpers
def _store(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU on DAIC, as the pass-2 fits


def _world(hid: str):
    from blocking_study.world import PhotoWorld
    plan = json.loads((SIM_DATA / hid / "plan.json").read_text())
    world = PhotoWorld(hid, _device(), surface_points=plan["surface_points"], rays=plan["rays"])
    rows = [world.hg.names.index(n) for n in plan["real_blockers"]]
    split_index = {}
    for s, folder in (("train", "train"), ("validation", "val"), ("test", "test")):
        idx = [i for i, sp in enumerate(world.split_of) if sp == s]
        split_index.update({(folder, k): i for k, i in enumerate(idx)})
    return world, rows, split_index


def _screen(hid: str) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {"train": [], "validation": [], "test": []}
    for p in json.loads((PASS2 / "blocking_screen" / f"{hid}.json").read_text())["per_photo"]:
        out[p["split"]].append(p["max_pct"])
    return out


def _real_train(hid: str) -> list[tuple[int, str, pathlib.Path]]:
    from run_real import _train_photos
    return _train_photos(hid)


def photo_list(hid: str, kind: str) -> list[dict]:
    """Every photo of one kind: name, world (split, k), image path, sun width, sun-direction widths."""
    out = []
    if kind in TWIN_KINDS:
        f = DATA / hid / kind / "injected.json"
        inj = {x["k"]: x for x in json.loads(f.read_text())} if f.exists() else {}
        for p in photo_list(hid, "sim_clean"):
            if p["split"] == "train" and p["k"] in inj:
                out.append(dict(p, name=f"twin_{p['k']:04d}", folder=str(DATA / hid / kind / f"{p['k']:04d}"),
                                true_pct=inj[p["k"]]["true_pct"]))
        return out
    if kind.startswith("sim"):
        shared = json.loads((PASS2 / "simulated" / "sun_shared.json").read_text())
        # heliostats outside the field combine (e.g. the real control heliostats, 2026-11-25) have
        # photos in windows the field file lacks: those windows get the same estimator applied to
        # this heliostat's own photos (run_simulated --combine-self rule); field windows unchanged
        own = None
        pool = SIM_DATA / hid / "pool"
        srcs = ("clean",) if kind == "sim_clean" else ("rand", "worst")
        truth = {}
        for f in (SIM_DATA / hid / "truth").glob("*.json"):
            for t in json.loads(f.read_text()):
                truth[(t["source"], t["k"])] = t
        for src in srcs:
            curves = json.loads((PASS2 / "simulated" / hid / "curves" / f"{src}.json").read_text())
            splits = tuple(os.environ.get("SV_CLEAN_SPLITS", "train,val,test").split(",")) \
                if src == "clean" else ("train",)
            for split in splits:
                for d in sorted((pool / src / split).iterdir()) if src == "clean" else \
                        sorted((pool / src).iterdir()):
                    k = int(d.name)
                    c = curves[f"{split}/{k:04d}"]
                    if c["window"] not in shared[src]:
                        if own is None:
                            from simulated.sun_combine import combine
                            own = combine([PASS2 / "simulated" / hid])
                        shared[src][c["window"]] = own[src][c["window"]]
                    t = truth.get((src, k), {}) if split == "train" else {}
                    out.append(dict(name=f"{src}_{split}_{k:04d}", split=split, k=k,
                                    folder=str(d / hid) if (d / hid).is_dir() else str(d),
                                    sun=shared[src][c["window"]], sun_dir=(c["used"][0], c["used"][-1]),
                                    true_pct=t.get("blocked_pct", 0.0) if src != "clean" else 0.0))
    else:
        shared = json.loads((REAL_SUN / "sun_shared.json").read_text())
        curves = json.loads((REAL_SUN / "curves" / f"{hid}.json").read_text())
        inj = {}
        if kind in SHADOW_KINDS:
            f = DATA / hid / kind / "injected.json"
            inj = {x["k"]: x for x in json.loads(f.read_text())} if f.exists() else {}
        for k, pid, path in _real_train(hid):
            if kind in SHADOW_KINDS and k not in inj:
                continue
            c = curves[pid]
            folder = (DATA / hid / kind / f"{k:04d}") if kind in SHADOW_KINDS else None
            out.append(dict(name=f"{pid}", split="train", k=k,
                            image=str(folder / "flux_image.png") if folder else str(path),
                            sun=shared[c["window"]]["shared_mrad"], sun_dir=(c["used"][0], c["used"][-1]),
                            sun_photo=c.get("sun_estimate_mrad"),
                            true_pct=inj[k]["true_pct"] if k in inj else float("nan")))
    return out


def _load(p: dict, world, i: int):
    """Photo (physical up, float) and the focal spot to aim at."""
    from PIL import Image

    from blocking_study.score import physical_up
    if "folder" in p:
        folder = pathlib.Path(p["folder"])
        if not (folder / "flux_image.png").exists():
            folder = next(folder.rglob("flux_image.png")).parent
        cal = json.loads((folder / "calibration_properties.json").read_text())
        import torch
        img = np.asarray(Image.open(folder / "flux_image.png").convert("L"), dtype=np.float64) / 255.0
        return physical_up(img), torch.tensor(cal["focal_spot_enu"])
    img = np.asarray(Image.open(p["image"]).convert("L"), dtype=np.float64) / 255.0
    return physical_up(img), world.spots[i].detach().cpu()


# ----------------------------------------------------------------------------------- inject
def inject(hid: str) -> None:
    """Real train photo x transmission of a simulated shadow (random tilts of the real blockers,
    rendered at the photo's window sun width, sun direction and measured aim, nominal kinematics)."""
    import torch
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import shift as nd_shift

    from blocking_study.score import Shape, physical_up

    dst_root = DATA / hid / "real_shadow"
    log_path = dst_root / "injected.json"
    done = {x["k"]: x for x in json.loads(log_path.read_text())} if log_path.exists() else {}
    world, real_rows, split_index = _world(hid)
    screen = _screen(hid)["train"]
    rng = random.Random(f"inject-{hid}")
    photos = photo_list(hid, "real")
    for p in photos:
        k = p["k"]
        tilt_draws = [[rng.random() for _ in real_rows] for _ in range(INJECT_TRIES)]  # drawn always: same RNG path
        if k in done or screen[k] < MIN_POSSIBLE:
            continue
        i = split_index[("train", k)]
        rows = [r for r in real_rows if r in world.blockers(i)]
        if not rows:
            continue
        real_up, spot = _load(p, world, i)
        aim = spot.view(1, 4).float()
        world.set_sun(p["sun"])
        cl = [physical_up(world.render(i, aim=aim, seed=500000 + s)[0]) for s in range(INJECT_SEEDS)]
        clean = gaussian_filter(np.mean(cl, 0), INJECT_SMOOTH_PX)
        best = None
        for draw in tilt_draws:
            tilts = {r: draw[real_rows.index(r)] for r in rows}
            surf = world.neighbour_surfaces(i, tilts, aim)
            bl, frac = [], []
            for s in range(INJECT_SEEDS):
                f, b, _, _ = world.render(i, aim=aim, seed=500000 + s, surfaces=surf)
                bl.append(physical_up(f))
                frac.append(b)
            pct = float(np.mean(frac))
            if best is None or pct > best[0]:
                best = (pct, tilts, np.mean(bl, 0))
            if pct >= INJECT_MIN_PCT:
                break
        pct, tilts, blk = best
        blk = gaussian_filter(blk, INJECT_SMOOTH_PX)
        blk = blk * (1 - pct / 100) * clean.sum() / max(blk.sum(), 1e-30)
        eps = INJECT_FLOOR * clean.max()
        w, h = world.plate_size(i)
        c_real, c_clean = Shape(real_up, w, h), Shape(clean, w, h)
        px = (c_real.mu - c_clean.mu) / c_clean.px_m
        trans = nd_shift(np.clip((blk + eps) / (clean + eps), 0, 1), (px[1], px[0]), order=1, mode="nearest")
        shadowed = real_up * trans
        out = dst_root / f"{k:04d}"
        out.mkdir(parents=True, exist_ok=True)
        png = np.flipud(shadowed)  # back to the PNG orientation (row 0 = physical top)
        Image.fromarray((png / max(png.max(), 1e-30) * 255).round().clip(0, 255).astype(np.uint8),
                        mode="L").save(out / "flux_image.png")
        done[k] = dict(k=k, photo_id=p["name"], tilts={world.hg.names[r]: t for r, t in tilts.items()},
                       true_pct=pct, removed_pct=100 * (1 - shadowed.sum() / max(real_up.sum(), 1e-30)),
                       possible_pct=screen[k], sun=p["sun"])
        _store(log_path, sorted(done.values(), key=lambda x: x["k"]))
        print(f"{hid} inject k={k}: {pct:.1f} % blocked, removed {done[k]['removed_pct']:.1f} %", flush=True)
    print(f"{hid}: {len(done)} shadowed photos", flush=True)


def inject_worst(hid: str) -> None:
    """Same photos as ``inject``, but with the shadow that blocks the most light: every tilt
    combination of the photo's real blockers on ``WORST_GRID`` is rendered (``WORST_SEEDS`` seeds,
    blocked share only), the largest share wins, then it is rendered and applied as in ``inject``."""
    import itertools as it

    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import shift as nd_shift

    from blocking_study.score import Shape, physical_up

    f_src = DATA / hid / "real_shadow" / "injected.json"
    src = {x["k"]: x for x in json.loads(f_src.read_text())} if f_src.exists() else None
    dst_root = DATA / hid / "real_worst"
    log_path = dst_root / "injected.json"
    done = {x["k"]: x for x in json.loads(log_path.read_text())} if log_path.exists() else {}
    world, real_rows, split_index = _world(hid)
    screen = _screen(hid)["train"]
    for p in photo_list(hid, "real"):
        k = p["k"]
        if k in done or (src is not None and k not in src) or (src is None and screen[k] < MIN_POSSIBLE):
            continue
        i = split_index[("train", k)]
        rows = [r for r in real_rows if r in world.blockers(i)]
        if not rows:
            continue
        real_up, spot = _load(p, world, i)
        aim = spot.view(1, 4).float()
        shadow_sun = p["sun_photo"] if PHOTO_SUN and p.get("sun_photo") else p["sun"]
        world.set_sun(shadow_sun)
        best = (-1.0, None)
        for combo in it.product(WORST_GRID[min(len(rows), 3)], repeat=len(rows)):
            surf = world.neighbour_surfaces(i, dict(zip(rows, combo)), aim)
            pct = float(np.mean([world.render(i, aim=aim, seed=500000 + s, surfaces=surf)[1]
                                 for s in range(WORST_SEEDS)]))
            if pct > best[0]:
                best = (pct, dict(zip(rows, combo)))
        tilts = best[1]
        cl = [physical_up(world.render(i, aim=aim, seed=500000 + s)[0]) for s in range(INJECT_SEEDS)]
        clean = gaussian_filter(np.mean(cl, 0), INJECT_SMOOTH_PX)
        surf = world.neighbour_surfaces(i, tilts, aim)
        bl, frac = [], []
        for s in range(INJECT_SEEDS):
            f, b, _, _ = world.render(i, aim=aim, seed=500000 + s, surfaces=surf)
            bl.append(physical_up(f))
            frac.append(b)
        pct = float(np.mean(frac))
        blk = gaussian_filter(np.mean(bl, 0), INJECT_SMOOTH_PX)
        blk = blk * (1 - pct / 100) * clean.sum() / max(blk.sum(), 1e-30)
        eps = INJECT_FLOOR * clean.max()
        w, h = world.plate_size(i)
        c_real, c_clean = Shape(real_up, w, h), Shape(clean, w, h)
        px = (c_real.mu - c_clean.mu) / c_clean.px_m
        trans = nd_shift(np.clip((blk + eps) / (clean + eps), 0, 1), (px[1], px[0]), order=1, mode="nearest")
        shadowed = real_up * trans
        out = dst_root / f"{k:04d}"
        out.mkdir(parents=True, exist_ok=True)
        png = np.flipud(shadowed)
        Image.fromarray((png / max(png.max(), 1e-30) * 255).round().clip(0, 255).astype(np.uint8),
                        mode="L").save(out / "flux_image.png")
        done[k] = dict(k=k, photo_id=p["name"], tilts={world.hg.names[r]: t for r, t in tilts.items()},
                       true_pct=pct, removed_pct=100 * (1 - shadowed.sum() / max(real_up.sum(), 1e-30)),
                       possible_pct=screen[k], random_pct=src[k]["true_pct"] if src else None, sun=p["sun"],
                       shadow_sun=shadow_sun, smooth_px=INJECT_SMOOTH_PX)
        _store(log_path, sorted(done.values(), key=lambda x: x["k"]))
        print(f"{hid} worst k={k}: {pct:.1f} % blocked, shadow sun {shadow_sun:.2f} mrad", flush=True)
    print(f"{hid}: {len(done)} worst-shadow photos", flush=True)


def inject_twin(hid: str, worst: bool) -> None:
    """The shadow of ``real_shadow`` (or ``real_worst``) rebuilt exactly (same tilts, real photo's
    aim and sun width, same seeds and smoothing) and multiplied onto the simulated unblocked twin of
    the same world photo, shifted onto the twin's centroid, renormalised to max 255 as for real."""
    import shutil

    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import shift as nd_shift

    from blocking_study.score import Shape, physical_up

    kind = "sim_worst" if worst else "sim_shadow"
    src = json.loads((DATA / hid / TWIN_KINDS[kind] / "injected.json").read_text())
    dst_root = DATA / hid / kind
    log_path = dst_root / "injected.json"
    done = {x["k"]: x for x in json.loads(log_path.read_text())} if log_path.exists() else {}
    world, _, split_index = _world(hid)
    real = {p["k"]: p for p in photo_list(hid, "real")}
    twin_dir = SIM_DATA / hid / "pool" / "clean" / "train"
    for e in src:
        k = e["k"]
        if k in done or not (twin_dir / f"{k:04d}").is_dir():
            continue
        i = split_index[("train", k)]
        p = real[k]
        _, spot = _load(p, world, i)
        aim = spot.view(1, 4).float()
        world.set_sun(e["sun"])
        tilts = {world.hg.names.index(n): t for n, t in e["tilts"].items()}
        cl = [physical_up(world.render(i, aim=aim, seed=500000 + s)[0]) for s in range(INJECT_SEEDS)]
        clean = gaussian_filter(np.mean(cl, 0), INJECT_SMOOTH_PX)
        surf = world.neighbour_surfaces(i, tilts, aim)
        bl, frac = [], []
        for s in range(INJECT_SEEDS):
            f, b, _, _ = world.render(i, aim=aim, seed=500000 + s, surfaces=surf)
            bl.append(physical_up(f))
            frac.append(b)
        pct = float(np.mean(frac))
        blk = gaussian_filter(np.mean(bl, 0), INJECT_SMOOTH_PX)
        blk = blk * (1 - pct / 100) * clean.sum() / max(blk.sum(), 1e-30)
        eps = INJECT_FLOOR * clean.max()
        trans0 = np.clip((blk + eps) / (clean + eps), 0, 1)
        twin = dict(folder=str(twin_dir / f"{k:04d}"))
        twin_up, _ = _load(twin, world, i)
        w, h = world.plate_size(i)
        c_twin, c_clean = Shape(twin_up, w, h), Shape(clean, w, h)
        px = (c_twin.mu - c_clean.mu) / c_clean.px_m
        trans = nd_shift(trans0, (px[1], px[0]), order=1, mode="nearest")
        shadowed = twin_up * trans
        out = dst_root / f"{k:04d}"
        out.mkdir(parents=True, exist_ok=True)
        png = np.flipud(shadowed)
        Image.fromarray((png / max(png.max(), 1e-30) * 255).round().clip(0, 255).astype(np.uint8),
                        mode="L").save(out / "flux_image.png")
        tw = pathlib.Path(twin["folder"])
        cal = tw / "calibration_properties.json"
        if not cal.exists():
            cal = next(tw.rglob("calibration_properties.json"))
        shutil.copy(cal, out / "calibration_properties.json")
        done[k] = dict(k=k, photo_id=e["photo_id"], tilts=e["tilts"], true_pct=pct, real_true_pct=e["true_pct"],
                       removed_pct=100 * (1 - shadowed.sum() / max(twin_up.sum(), 1e-30)),
                       possible_pct=e["possible_pct"], sun=e["sun"])
        _store(log_path, sorted(done.values(), key=lambda x: x["k"]))
        print(f"{hid} {kind} k={k}: {pct:.1f} % blocked (real copy {e['true_pct']:.1f} %), "
              f"removed {done[k]['removed_pct']:.1f} %", flush=True)
    print(f"{hid}: {len(done)} {kind} photos", flush=True)


def inject_pert(hid: str) -> None:
    """Fairer worst-shadow test: the worst tilts of ``real_worst``, but the shadow is rendered with
    a model the fit does not search over (sun width x ``PERT_SUN``, base-position error
    N(0, ``PERT_BASE_M``) per axis, seeded per photo). The SAME transmission map is applied to the
    real photo (``real_worst_pert``) and to its simulated unblocked twin (``sim_worst_pert``)."""
    import shutil

    import torch
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import shift as nd_shift

    from blocking_study.score import Shape, physical_up

    src = json.loads((DATA / hid / "real_worst" / "injected.json").read_text())
    roots = {g: DATA / hid / g for g in ("real_worst_pert", "sim_worst_pert")}
    logs = {g: r / "injected.json" for g, r in roots.items()}
    done = {g: ({x["k"]: x for x in json.loads(f.read_text())} if f.exists() else {}) for g, f in logs.items()}
    world, _, split_index = _world(hid)
    real = {p["k"]: p for p in photo_list(hid, "real")}
    twin_dir = SIM_DATA / hid / "pool" / "clean" / "train"
    for e in src:
        k = e["k"]
        if all(k in done[g] for g in done) or k not in real:
            continue
        i = split_index[("train", k)]
        p = real[k]
        real_up, spot = _load(p, world, i)
        aim = spot.view(1, 4).float()
        off = torch.tensor(np.random.default_rng(int.from_bytes(f"{hid}{k}".encode(), "little") % 2**32)
                           .normal(0, PERT_BASE_M, 3), dtype=torch.float32)
        world.set_sun(e["sun"] * PERT_SUN)
        tilts = {world.hg.names.index(n): t for n, t in e["tilts"].items()}
        cl = [physical_up(world.render(i, aim=aim, seed=600000 + s, base_offset=off)[0]) for s in range(INJECT_SEEDS)]
        clean = gaussian_filter(np.mean(cl, 0), INJECT_SMOOTH_PX)
        surf = world.neighbour_surfaces(i, tilts, aim)
        bl, frac = [], []
        for s in range(INJECT_SEEDS):
            f, b, _, _ = world.render(i, aim=aim, seed=600000 + s, base_offset=off, surfaces=surf)
            bl.append(physical_up(f))
            frac.append(b)
        pct = float(np.mean(frac))
        blk = gaussian_filter(np.mean(bl, 0), INJECT_SMOOTH_PX)
        blk = blk * (1 - pct / 100) * clean.sum() / max(blk.sum(), 1e-30)
        eps = INJECT_FLOOR * clean.max()
        trans0 = np.clip((blk + eps) / (clean + eps), 0, 1)
        w, h = world.plate_size(i)
        c_clean = Shape(clean, w, h)
        targets = {"real_worst_pert": (real_up, None)}
        if (twin_dir / f"{k:04d}").is_dir():
            twin_up, _ = _load(dict(folder=str(twin_dir / f"{k:04d}")), world, i)
            targets["sim_worst_pert"] = (twin_up, twin_dir / f"{k:04d}")
        for g, (img, tw) in targets.items():
            px = (Shape(img, w, h).mu - c_clean.mu) / c_clean.px_m
            shadowed = img * nd_shift(trans0, (px[1], px[0]), order=1, mode="nearest")
            out = roots[g] / f"{k:04d}"
            out.mkdir(parents=True, exist_ok=True)
            png = np.flipud(shadowed)
            Image.fromarray((png / max(png.max(), 1e-30) * 255).round().clip(0, 255).astype(np.uint8),
                            mode="L").save(out / "flux_image.png")
            if tw is not None:
                cal = tw / "calibration_properties.json"
                if not cal.exists():
                    cal = next(tw.rglob("calibration_properties.json"))
                shutil.copy(cal, out / "calibration_properties.json")
            done[g][k] = dict(k=k, photo_id=e["photo_id"], tilts=e["tilts"], true_pct=pct,
                              unperturbed_pct=e["true_pct"], base_offset_m=off.tolist(),
                              sun=e["sun"], shadow_sun=e["sun"] * PERT_SUN,
                              removed_pct=100 * (1 - shadowed.sum() / max(img.sum(), 1e-30)),
                              possible_pct=e["possible_pct"])
            _store(logs[g], sorted(done[g].values(), key=lambda x: x["k"]))
        print(f"{hid} pert k={k}: {pct:.1f} % blocked (unperturbed {e['true_pct']:.1f} %), "
              f"offset {np.round(off.numpy(), 3).tolist()} m", flush=True)
    print(f"{hid}: {len(done['real_worst_pert'])} real / {len(done['sim_worst_pert'])} twin perturbed shadows",
          flush=True)


# ----------------------------------------------------------------------------------- features
class Features:
    """Moment and residual features of model images against one photo, inside fixed masks."""

    def __init__(self, photo_img: np.ndarray, pred: np.ndarray, x: np.ndarray, y: np.ndarray, px_m) -> None:
        from scipy.ndimage import gaussian_filter

        from blocking_study.score import CORE_LEVEL, MASK_SMOOTH_PX
        sm = gaussian_filter(pred, MASK_SMOOTH_PX)
        self.core = sm >= CORE_LEVEL * sm.max()
        self.m10 = sm >= MASK10 * sm.max()
        self.x, self.y, self.px_m = x, y, np.asarray(px_m)
        self.photo = photo_img
        self.a_photo = self._unit(photo_img, self.core)
        self.u_photo = self._unit(photo_img, None)
        mu = np.array([(self.a_photo * x).sum(), (self.a_photo * y).sum()])
        h, w = photo_img.shape
        col = (mu[0] / (x.max() - x.min()) + 0.5) * (w - 1)
        row = (mu[1] / (y.max() - y.min()) + 0.5) * (h - 1)
        self.flip_shift = (2 * row - (h - 1), 2 * col - (w - 1))

    @staticmethod
    def _unit(img, mask):
        a = np.clip(img.astype(float), 0, None)
        if mask is not None:
            a = a * mask
        return a / max(a.sum(), 1e-30)

    def _moments(self, a):
        x, y = self.x, self.y
        mx, my = (a * x).sum(), (a * y).sum()
        dx, dy = x - mx, y - my
        return [float((a * dx * dx).sum()), float((a * dy * dy).sum()), float((a * dx * dy).sum()),
                float((a * dx ** 3).sum()), float((a * dx * dx * dy).sum()), float((a * dx * dy * dy).sum()),
                float((a * dy ** 3).sum())]

    def _rot180(self, r):
        from scipy.ndimage import shift as nd_shift
        return nd_shift(r[::-1, ::-1], self.flip_shift, order=1, mode="constant")

    def __call__(self, img: np.ndarray) -> dict:
        a = self._unit(img, self.core)
        r = self.a_photo - a
        odd = 0.5 * (r - self._rot180(r))
        u = self._unit(img, None)
        return {"c25": self._moments(a), "c10": self._moments(self._unit(img, self.m10)),
                "e_res": float((r * r).sum()), "e_odd": float((odd * odd).sum()),
                "e_full": float(((self.u_photo - u) ** 2).sum()), "a2": float((a * a).sum())}


def fit_features(world, i: int, photo_up: np.ndarray, focal_spot, blocker_rows: list[int], sun: float,
                 sun_dir: tuple[float, float]) -> dict:
    """``score.fit_photo`` with the same search, plus features of every rendered model image."""
    from scipy.optimize import minimize

    from blocking_study import score as sc
    from blocking_study.blocking_utils import blocker_rotation_facing_direction, manually_rotated_surfaces
    s = sc.FitSettings()
    t0 = time.monotonic()
    w, h = world.plate_size(i)
    aim = focal_spot.view(1, 4).float()
    photo = sc.Shape(sc.blur_image(photo_up), w, h)
    render_set = sc._renderer(world, i, aim)

    def shifted_mean(rr):
        return sc._shifted_mean(rr, photo, w, h)

    means = []
    for width in sun_dir:
        world.set_sun(width)
        means.append(shifted_mean(render_set(None, s.sun_seeds, sc.SUN_SEED0)))
    world.set_sun(sun)
    pred = shifted_mean(render_set(None, s.fit_seeds, sc.FIT_SEED0))
    feat = Features(photo.img, pred, photo.x, photo.y, photo.px_m)

    def vec(m):  # covariance vector as score._vec
        return np.array([m[0], m[1], np.sqrt(2.0) * m[2]])

    f_photo, f_pred = feat(photo.img), feat(pred)
    f_sun = [feat(m) for m in means]
    sun_dir_v = vec(f_sun[1]["c25"]) - vec(f_sun[0]["c25"])
    sun_dir_v /= max(np.linalg.norm(sun_dir_v), 1e-30)
    scale = np.linalg.norm(vec(f_pred["c25"]))

    def d_cov(f):
        v = vec(f_photo["c25"]) - vec(f["c25"])
        v = v - (v @ sun_dir_v) * sun_dir_v
        return float(v @ v / scale ** 2)

    rec = dict(sun=sun, sun_dir=list(sun_dir), core_pixels=int(feat.core.sum()),
               blockers=[world.hg.names[r] for r in blocker_rows], photo=f_photo, pred=f_pred, sun_lo=f_sun[0],
               sun_hi=f_sun[1], d_cov_unblocked=d_cov(f_pred), candidates=[])
    if blocker_rows:
        base = world.neighbour_surfaces(i, {}, aim)
        los = aim.view(-1)[:3].cpu() - world.hel_pos
        cache: dict[tuple, float] = {}

        def rnd(tilts):
            return tuple(round(float(np.clip(t, 0.0, 1.0)), 4) for t in tilts)

        def evaluate(tilts):
            key = rnd(tilts)
            if key not in cache:
                surf = base.clone()
                for row, t in zip(blocker_rows, key):
                    surf[row] = manually_rotated_surfaces(
                        world.hg, row, blocker_rotation_facing_direction(los, t)).to(world.device)
                rr = render_set(None, s.fit_seeds, sc.FIT_SEED0, surfaces=surf)
                f = feat(shifted_mean(rr))
                cache[key] = d_cov(f)
                rec["candidates"].append(dict(tilts=list(key), blocked_pct=float(np.mean([b for _, b, _ in rr])),
                                              f=f))
            return cache[key]

        for key in itertools.product(s.tilt_grid, repeat=len(blocker_rows)):
            evaluate(key)
        start = min(cache, key=lambda k: cache[k])
        n = len(blocker_rows)
        simplex = [list(start)] + [list(np.clip(np.array(start) + np.eye(n)[j] * (-0.15 if start[j] > 0.5 else 0.15),
                                                0, 1)) for j in range(n)]
        minimize(evaluate, list(start), method="Nelder-Mead",
                 options={"initial_simplex": simplex, "maxfev": s.maxfev, "xatol": 1e-2, "fatol": 1e-12})
        best = min(cache, key=lambda k: cache[k])
        rec.update(d_cov_best=cache[best], tilts=list(best))
    else:
        rec.update(d_cov_best=rec["d_cov_unblocked"], tilts=[])
    rec["seconds"] = time.monotonic() - t0
    return rec


def fit(hid: str, kind: str, part: str) -> None:
    import logging

    import torch
    logging.disable(logging.INFO)
    torch.set_num_threads(int(os.environ.get("SV_THREADS", "3")))
    photos = photo_list(hid, kind)
    if part:
        i0, n = (int(v) for v in part.split("/"))
        photos = photos[i0::n]
    out_dir = OUT / hid / kind
    todo = [p for p in photos if not (out_dir / f"{p['name']}.json").exists()]
    print(f"{hid} {kind} {part}: {len(todo)} of {len(photos)} to fit", flush=True)
    if not todo:
        return
    world, real_rows, split_index = _world(hid)
    screen = _screen(hid)
    split_name = {"train": "train", "val": "validation", "test": "test"}
    for p in todo:
        i = split_index[(p["split"], p["k"])]
        photo, spot = _load(p, world, i)
        rows = [r for r in real_rows if r in world.blockers(i)]
        rec = fit_features(world, i, photo, spot, rows, p["sun"], tuple(p["sun_dir"]))
        rec.update(name=p["name"], kind=kind, hid=hid, split=p["split"], k=p["k"], true_pct=p["true_pct"],
                   possible_pct=screen[split_name[p["split"]]][p["k"]])
        _store(out_dir / f"{p['name']}.json", rec)
        print(f"{hid} {kind} {p['name']}: {len(rows)} blockers, {len(rec['candidates'])} candidates, "
              f"cov score {rec['d_cov_unblocked'] - rec['d_cov_best']:.3e}, {rec['seconds']:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inject", "fit", "report"))
    ap.add_argument("hid", nargs="?")
    ap.add_argument("kind", nargs="?")
    ap.add_argument("--part", default="")
    ap.add_argument("--max", type=int, default=0, help="timing tests: only this many photos")
    ap.add_argument("--worst", action="store_true", help="inject: the worst shadow instead of a random one")
    ap.add_argument("--twin", action="store_true", help="inject: the real photos' shadows onto their simulated twins")
    ap.add_argument("--pert", action="store_true", help="inject: worst shadow rendered with a perturbed model")
    a = ap.parse_args()
    if a.cmd == "inject":
        if a.pert:
            inject_pert(a.hid)
        elif a.twin:
            inject_twin(a.hid, a.worst)
        else:
            inject_worst(a.hid) if a.worst else inject(a.hid)
    elif a.cmd == "fit":
        if a.max:
            global photo_list
            _orig = photo_list
            photo_list = lambda h, k: _orig(h, k)[: a.max]  # noqa: E731
        fit(a.hid, a.kind, a.part)
    else:
        from blocking_study.score_variants_report import report
        report()


if __name__ == "__main__":
    main()
