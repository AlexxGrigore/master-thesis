"""Simulated blocking study of ONE heliostat: datasets, scores and tilt fits, calibration arms.

The unit of the simulated large-scale runs (one process per heliostat, several per GPU via
``slurm/run_pack.py``). Every step leaves its own result file and is skipped on a rerun, so
a job killed at its time limit continues where it stopped.

Two passes, with one field-wide step between them (the sun width is shared by every photo of
a 30-minute window, across heliostats):

Pass 1 (``--pass 1``), per heliostat
  ``generate``   datasets clean, p10..p90 (the shares this heliostat can reach), worst
                 (``simulated/generate.py``); true sun = the photo's window width
  ``curves``     sun-width curve of every distinct photo (``blocking_study/score.sun_curve``)
Combine, once for the field: ``python -m simulated.sun_combine`` -> ``sun_shared.json``
Pass 2 (``--pass 2``), per heliostat
  ``fit``        score and fitted tilts of every distinct photo with its window's shared width
  ``generate_flat`` (separate step) dataset ``clean_flat``: the clean photos with blocking on
                 and every neighbour horizontal; ``calibrate`` runs ``off`` and ``flat`` on it
  ``calibrate``  the clean reference, then the five arms on every blocked dataset:

    off           blocking off, photos as they are
    flat          blocking on, every neighbour horizontal (as real Run B)
    remove        blocking off, flagged photos removed
    detect_model  blocking on, fitted tilts on the flagged photos, the others unblocked
    model_all     blocking on, fitted tilts on every train photo
    model_true    (opt-in, ``--arms model_true``) blocking on, the TRUE tilts of the blocked photos

   A photo is flagged when its score is above the 99th percentile of the heliostat's
   clean scores (all 89 clean photos). Arms ``flat``, ``detect_model`` and ``model_all``
   start from the Stage 1 of ``off``; ``remove`` trains its own. When nothing is flagged,
   ``remove`` and ``detect_model`` are identical to ``off`` and are recorded as such.

Calibration settings are those of real Runs A and B (``run_calibration.build_config``).
Headline metric: true direction error (fitted vs true reflected beam) on the held-out photos.

Outputs
-------
``SIMULATED_DATA_DIR/<tag>/<id>/``    datasets, truth, plan.json
``SIMULATED_OUTPUT_DIR/<tag>/<id>/``  curves/, fits/, <dataset>/<arm>/run_meta.json, results.jsonl,
                                      timing.jsonl, pass1_done.json, done.json
``SIMULATED_OUTPUT_DIR/<tag>/sun_shared.json``  window widths (combine step)

Usage (from ``src/``)::

    python run_simulated.py BA72 --pass 1          # every heliostat, then sun_combine, then
    python run_simulated.py BA72 --pass 2
    python run_simulated.py BA72 --smoke-test --combine-self
    python run_simulated.py BA72 --tag timing --datasets clean,p50,worst --stage2-epochs 15 --patience 0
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
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import config as paths  # noqa: E402

ARMS = ("off", "flat", "remove", "detect_model", "model_all")
SOURCES = ("clean", "rand", "worst")
FLAG_QUANTILE = 0.99
log = logging.getLogger("run_simulated")


class Heliostat:
    """Paths, step bookkeeping and timing of one heliostat's simulated study."""

    def __init__(self, hid: str, args: argparse.Namespace) -> None:
        self.hid, self.args = hid, args
        tag = args.tag or ("smoke" if args.smoke_test else "")
        self.data = (paths.SIMULATED_DATA_DIR / tag / hid) if tag else paths.SIMULATED_DATA_DIR / hid
        self.out = (paths.SIMULATED_OUTPUT_DIR / tag / hid) if tag else paths.SIMULATED_OUTPUT_DIR / hid
        self.out.mkdir(parents=True, exist_ok=True)
        # calibration runs of a rerun family (``--run-tag``) go to out/<run_tag>/; data, curves,
        # fits and sun widths stay shared with the original runs
        run_tag = getattr(args, "run_tag", "")
        self.runs = self.out / run_tag if run_tag else self.out
        self.scenario = pathlib.Path(paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=hid))
        self._device = None

    @property
    def device(self):
        if self._device is None:
            from artist.util import get_device
            self._device = get_device()
        return self._device

    def timed(self, step: str, **info) -> "_Timer":
        return _Timer(self.out / "timing.jsonl", step, info)

    def dataset(self, name: str) -> pathlib.Path:
        return self.data / "datasets" / name

    def truth(self, name: str) -> list[dict]:
        return json.loads((self.data / "truth" / f"{name}.json").read_text())


class _Timer:
    def __init__(self, path: pathlib.Path, step: str, info: dict) -> None:
        self.path, self.step, self.info = path, step, info

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        import resource
        rec = {"step": self.step, **self.info, "minutes": round((time.time() - self.t0) / 60, 3),
               "ok": exc[0] is None, "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                         / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2), 2)}
        try:
            import torch
            if torch.cuda.is_available():
                rec["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
        except Exception:  # noqa: BLE001
            pass
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        log.info(f"[{self.step}] {rec['minutes']} min {self.info}")
        return False


# --------------------------------------------------------------------------------------------- step 1
def step_generate(h: Heliostat) -> dict:
    from simulated.generate import generate

    only = set(h.args.datasets.split(",")) if h.args.datasets else None
    pts, rays = (10, 5) if h.args.smoke_test else (h.args.surface_points, h.args.rays)
    with h.timed("generate"):
        return generate(h.hid, h.device, h.data, surface_points=pts, rays=rays, only=only)


# --------------------------------------------------------------------------------------------- step 2
def _photo_list(h: Heliostat, plan: dict) -> list[tuple[str, str, int, pathlib.Path]]:
    """Distinct photos to fit: (source, split, k, folder). Clean: every split; rand/worst: train."""
    pool = h.data / "pool"
    out = []
    for split in ("train", "val", "test"):
        for d in sorted((pool / "clean" / split).iterdir()):
            out.append(("clean", split, int(d.name), d))
    only = set(h.args.datasets.split(",")) if h.args.datasets else None
    need = {"rand": only is None or any(d.startswith("p") for d in only), "worst": only is None or "worst" in only}
    for src in ("rand", "worst"):
        if (pool / src).exists() and need[src]:
            out += [(src, "train", int(d.name), d) for d in sorted((pool / src).iterdir())]
    if h.args.max_fits:  # timing tests: a few photos of each source
        keep, seen = [], {}
        for p in out:
            key = (p[0], p[1] == "train")
            if seen.get(key, 0) < h.args.max_fits:
                keep.append(p)
                seen[key] = seen.get(key, 0) + 1
        out = keep
    return out


def _photo_setup(h: Heliostat, plan: dict):
    """Nominal PhotoWorld, real-blocker rows and (folder split, k) -> world index."""
    from blocking_study.world import PhotoWorld

    pts, rays = (10, 5) if h.args.smoke_test else (h.args.surface_points, h.args.rays)
    with h.timed("world_setup"):
        world = PhotoWorld(h.hid, h.device, surface_points=pts, rays=rays)
    real_rows = [world.hg.names.index(n) for n in plan["real_blockers"]]
    split_index = {}
    for s, folder in (("train", "train"), ("validation", "val"), ("test", "test")):
        idx = [i for i, sp in enumerate(world.split_of) if sp == s]
        split_index.update({(folder, k): i for k, i in enumerate(idx)})
    return world, real_rows, split_index


def _load_photo(folder: pathlib.Path):
    import torch
    from PIL import Image

    from blocking_study.score import physical_up
    cal = json.loads((folder / "calibration_properties.json").read_text())
    img = np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float64) / 255.0
    return physical_up(img), torch.tensor(cal["focal_spot_enu"])


def _store(path: pathlib.Path, data: dict) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")  # per process: parallel units never share a temp file
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def step_curves(h: Heliostat, plan: dict) -> dict:
    """Pass 1: the sun-width curve of every distinct photo; ``curves/<source>.json``."""
    from blocking_study.score import FitSettings, sun_curve

    cdir = h.out / "curves"
    cdir.mkdir(exist_ok=True)
    curves = {s: (json.loads((cdir / f"{s}.json").read_text()) if (cdir / f"{s}.json").exists() else {})
              for s in SOURCES}
    todo = [p for p in _photo_list(h, plan) if f"{p[1]}/{p[2]:04d}" not in curves[p[0]]]
    if todo:
        world, _, split_index = _photo_setup(h, plan)
        seeds = FitSettings.smoke().sun_seeds if h.args.smoke_test else FitSettings().sun_seeds
        for src, split, k, folder in todo:
            i = split_index[(split, k)]
            photo, spot = _load_photo(folder)
            with h.timed("curve", source=src, split=split, k=k):
                rec = sun_curve(world, i, photo, spot, seeds)
            rec["window"] = plan["windows"][i]
            rec["true_sun_mrad"] = plan["suns_mrad"][i]
            curves[src][f"{split}/{k:04d}"] = rec
            _store(cdir / f"{src}.json", curves[src])
    return curves


def shared_widths(h: Heliostat) -> dict:
    """Window widths from the combine step (``simulated/sun_combine.py``); ``--combine-self``
    computes them from this heliostat's photos alone (local tests)."""
    path = h.out.parent / "sun_shared.json"
    if h.args.combine_self:
        from simulated.sun_combine import combine
        path = h.out / "sun_shared_self.json"
        _store(path, combine([h.out]))
    if not path.exists():
        raise SystemExit(f"{path} missing: run pass 1 for every heliostat, then simulated/sun_combine.py")
    return json.loads(path.read_text())


def fits_dir(h: Heliostat) -> pathlib.Path:
    """``fits/`` for the window sun (the original runs), ``fits_pp/`` for the per-photo sun."""
    return h.out / ("fits" if h.args.sun == "window" else "fits_pp")


def photo_suns(h: Heliostat, curves: dict) -> dict:
    """Sun width of every distinct photo, ``{source: {split/k: mrad}}``.

    ``per_photo`` (default since 2026-11-22): the photo's own estimate from its sun curve. A photo
    without a usable estimate (flat curve, or at a search bound because its light leaves the
    plate) gets the median of the heliostat's usable estimates. ``window``: the shared width of its 30-minute window."""
    if h.args.sun == "window":
        shared = shared_widths(h)
        return {s: {k: shared[s][c["window"]] for k, c in cs.items()} for s, cs in curves.items()}
    from real.sun_table import heliostat_median, own_estimate  # same rule as the real runs

    fallback = heliostat_median({f"{s}/{k}": c for s, cs in curves.items() for k, c in cs.items()})
    return {s: {k: own_estimate(c, fallback) for k, c in cs.items()} for s, cs in curves.items()}


def load_fits(fit_dir: pathlib.Path) -> dict:
    """Every fit on disk: ``fits/<source>/<split>_<k>.json`` (one file per photo, so parallel
    parts of one heliostat never write the same file), plus an older combined ``<source>.json``."""
    fits = {}
    for s in SOURCES:
        f = fit_dir / f"{s}.json"
        fits[s] = json.loads(f.read_text()) if f.exists() else {}
        if (fit_dir / s).is_dir():
            for p in (fit_dir / s).glob("*.json"):
                split, k = p.stem.rsplit("_", 1)
                fits[s][f"{split}/{k}"] = json.loads(p.read_text())
    return fits


def _part(photos: list, part: str) -> list:
    """Part ``i/n`` of the photo list (every n-th photo from i, so each part mixes the sources)."""
    if not part:
        return photos
    i, n = (int(v) for v in part.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"--fit-part {part}: need 0 <= i < n")
    return photos[i::n]


def step_fit(h: Heliostat, plan: dict) -> dict:
    """Pass 2: score and tilts of every distinct photo with its window's shared sun width;
    one file per photo, ``fits/<source>/<split>_<k>.json``. ``--fit-part i/n`` fits only part i
    of n (parallel jobs per heliostat) and then writes ``fits/part_<i>of<n>.done``."""
    from blocking_study.score import FitSettings, fit_photo

    fit_dir = fits_dir(h)
    fit_dir.mkdir(exist_ok=True)
    fits = load_fits(fit_dir)
    part = getattr(h.args, "fit_part", "")
    todo = [p for p in _part(_photo_list(h, plan), part) if f"{p[1]}/{p[2]:04d}" not in fits[p[0]]]
    if not todo:
        _mark_part(fit_dir, part)
        return fits
    curves = {s: json.loads((h.out / "curves" / f"{s}.json").read_text()) for s in SOURCES
              if (h.out / "curves" / f"{s}.json").exists()}
    sun_of = photo_suns(h, curves)
    settings = FitSettings.smoke() if h.args.smoke_test else FitSettings()
    world, real_rows, split_index = _photo_setup(h, plan)
    for src, split, k, folder in todo:
        key = f"{split}/{k:04d}"
        i = split_index[(split, k)]
        curve = curves[src][key]
        sun = sun_of[src][key]
        photo, spot = _load_photo(folder)
        rows = [r for r in real_rows if r in world.blockers(i)]
        with h.timed("fit", source=src, split=split, k=k, blockers=len(rows)) as t:
            rec = fit_photo(world, i, photo, spot, rows, settings, sun_mrad=sun,
                            sun_dir_widths=(curve["used"][0], curve["used"][-1]))
            t.info["renders"] = rec["n_renders"]
        rec.update(window=curve["window"], true_sun_mrad=curve["true_sun_mrad"],
                   sun_photo_estimate_mrad=curve["sun_estimate_mrad"], sun_used_mrad=sun, sun_mode=h.args.sun)
        fits[src][key] = rec
        (fit_dir / src).mkdir(exist_ok=True)
        _store(fit_dir / src / f"{split}_{k:04d}.json", rec)
    _mark_part(fit_dir, part)
    return fits


def _mark_part(fit_dir: pathlib.Path, part: str) -> None:
    if part:
        i, n = part.split("/")
        (fit_dir / f"part_{i}of{n}.done").write_text(time.ctime())


def flag_limit(fits: dict) -> float:
    scores = [r["score"] for r in fits["clean"].values() if np.isfinite(r["score"])]  # empty photos score NaN
    return float(np.quantile(scores, FLAG_QUANTILE)) if scores else float("inf")


# --------------------------------------------------------------------------------------------- step 3
def _cfg(h: Heliostat) -> types.SimpleNamespace:
    import run_calibration
    ns = types.SimpleNamespace(stage1_epochs=h.args.stage1_epochs, stage2_epochs=h.args.stage2_epochs,
                               surface_points=h.args.surface_points, rays=h.args.rays, patience=h.args.patience,
                               min_delta=h.args.min_delta, smoke_test=h.args.smoke_test,
                               seed=getattr(h.args, "seed", 0))  # Stage-2 ray-sampling seed (0 = original runs)
    cfg = run_calibration.build_config(ns)
    cfg.DATA_MODE = "synthetic"
    cfg.USE_FIXED_SPLIT = True  # the dataset's own 50/20/20, as the benchmark
    return cfg


def _spec(h: Heliostat, name: str, fits: dict, keep: set[int] | None, truth: bool = False) -> dict:
    """Per-photo blocker rotations for the train photos in ``keep`` (None = all), from the fits.

    ``truth=True`` takes the true tilts of the blocked photos from the dataset's truth instead
    (arm ``model_true``: modelling without tilt-estimation error)."""
    import torch

    from blocking_study.blocking_utils import blocker_rotation_facing_direction, sample_key

    hel = _hel_position(h)
    names = _group_names(h)
    table = {}
    for t in h.truth(name):
        k = t["k"]
        if keep is not None and k not in keep:
            continue
        rec = ({"tilts": t["tilts"]} if t["blocked"] else None) if truth else fits[t["source"]].get(f"train/{k:04d}")
        if not rec or not rec["tilts"]:
            continue
        cal = json.loads((h.dataset(name) / "train" / h.hid / f"{k:04d}" / "calibration_properties.json").read_text())
        los = torch.tensor(cal["focal_spot_enu"][:3]) - hel
        table[sample_key(torch.tensor(cal["incident_ray_direction"]))] = {
            names.index(n): blocker_rotation_facing_direction(los, tilt) for n, tilt in rec["tilts"].items()}
    return table


def _scenario_meta(h: Heliostat) -> tuple[list[str], "object"]:
    import h5py
    import torch
    from artist.scenario.scenario import Scenario
    with h5py.File(h.scenario, "r") as fh:
        sc = Scenario.load_scenario_from_hdf5(scenario_file=fh, device=torch.device("cpu"),
                                              number_of_surface_points_per_facet=torch.tensor([2, 2]))
    hg = sc.heliostat_field.heliostat_groups[0]
    return list(hg.names), hg.positions[hg.names.index(h.hid), :3].detach().cpu()


def _group_names(h: Heliostat) -> list[str]:
    if not hasattr(h, "_names"):
        h._names, h._hel = _scenario_meta(h)
    return h._names


def _hel_position(h: Heliostat):
    _group_names(h)
    return h._hel


def _sun_table(h: Heliostat, name: str, plan: dict) -> dict[str, float]:
    """Sun width of every photo of dataset ``name`` for training: its window's shared width,
    from the photo's source (train photos: clean / rand / worst as in the truth; validation and
    test: clean), as in the fits. Keyed by ``sample_key`` of the sun direction, so it also holds
    for the ``remove`` arm's renumbered copy."""
    import torch

    from blocking_study.blocking_utils import sample_key

    curves = {s: json.loads((h.out / "curves" / f"{s}.json").read_text()) for s in SOURCES
              if (h.out / "curves" / f"{s}.json").exists()}
    sun_of = photo_suns(h, curves)
    src_of = {t["k"]: t["source"] for t in h.truth(name)}
    pool = h.data / "pool" / "clean"
    n_val = sum(1 for _ in (pool / "val").iterdir())
    offset = {"train": 0, "val": plan["n_train"], "test": plan["n_train"] + n_val}
    table = {}
    for split in ("train", "val", "test"):
        for d in sorted((h.dataset(name) / split / h.hid).iterdir()):
            k = int(d.name)
            cal = json.loads((d / "calibration_properties.json").read_text())
            src = src_of.get(k, "clean") if split == "train" else "clean"
            table[sample_key(torch.tensor(cal["incident_ray_direction"]))] = sun_of[src][f"{split}/{k:04d}"]
    return table


def _flagged(h: Heliostat, name: str, fits: dict, limit: float) -> set[int]:
    return {t["k"] for t in h.truth(name)
            if (rec := fits[t["source"]].get(f"train/{t['k']:04d}")) and rec["score"] > limit}


def _removed_dataset(h: Heliostat, name: str, drop: set[int]) -> pathlib.Path:
    """Copy of dataset ``name`` without the dropped train photos (train renumbered)."""
    src, dst = h.dataset(name), h.data / "datasets" / f"{name}__removed"
    if (dst / "done").exists():
        return dst
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("train"))
    j = 0
    for d in sorted((src / "train" / h.hid).iterdir()):
        if int(d.name) not in drop:
            shutil.copytree(d, dst / "train" / h.hid / f"{j:04d}")
            j += 1
    (dst / "removed.json").write_text(json.dumps(sorted(drop)))
    (dst / "done").write_text("")
    return dst


def run_arm(h: Heliostat, name: str, arm: str, fits: dict, limit: float) -> dict | None:
    """Train one arm on one dataset (skipped when its run_meta.json exists)."""
    import run_calibration
    from blocking_study import blocking_utils

    out = h.runs / name / arm
    if (out / "run_meta.json").exists():
        m = json.loads((out / "run_meta.json").read_text())
        if "no_result" not in m:  # old placeholder for an all-removed run: redo it
            return m
    cfg = _cfg(h)
    cfg.PER_SAMPLE_SUN_MRAD = _sun_table(h, name, json.loads((h.data / "plan.json").read_text()))
    off = h.runs / name / "off"
    flagged = _flagged(h, name, fits, limit)
    truth = h.truth(name)
    meta = {"dataset": name, "arm": arm, "flag_limit": limit, "n_flagged": len(flagged),
            "n_truly_blocked": sum(t["blocked"] for t in truth),
            "n_caught": len(flagged & {t["k"] for t in truth if t["blocked"]})}
    kwargs: dict = {"dataset_dir": h.dataset(name)}

    def record(m: dict) -> dict:
        t = m["test_after_stage2"]
        with open(h.runs / "results.jsonl", "a") as fh:
            fh.write(json.dumps({"dataset": name, "arm": arm, "true_direction_mrad_median":
                                 t.get("true_direction_mrad_median"), "minutes": m["minutes"],
                                 "stopped_epochs": m["stopped_epochs"], "same_as": m.get("same_as"), **meta}) + "\n")
        return m

    def same_as_off(reason: str) -> dict:
        m = json.loads((off / "run_meta.json").read_text())
        m.update(meta, same_as="off", reason=reason)
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_meta.json").write_text(json.dumps(m, indent=2))
        return record(m)

    if arm != "off" and not (off / "stage1_checkpoint.pt").exists():
        raise RuntimeError(f"{name}/{arm}: run 'off' first")
    if arm == "flat":
        blockers = json.loads((h.scenario.parent / "blockers.json").read_text())["blockers"]
        kwargs.update(blocking=True, blocking_fixed_tilt=(blockers, 1.0), stage1_checkpoint=off / "stage1_checkpoint.pt")
    elif arm == "remove":
        if not flagged:
            return same_as_off("nothing flagged")
        n_train = sum(1 for _ in (h.dataset(name) / "train" / h.hid).iterdir())
        if len(flagged) >= n_train:  # every train photo flagged: removal leaves nothing to train on
            # Removal leaves no photo, so nothing can be fitted (not even the geometric
            # initialisation): the result is the uncalibrated starting model on the test photos.
            cfg.EVAL_ONLY = True
            with h.timed("calibrate", dataset=name, arm=arm):
                m = run_calibration.calibrate(h.hid, out, cfg, h.scenario, meta=meta, **kwargs)
            m.update(test_after_stage2=m["test_before_training"], minutes=m.get("minutes", 0.0),
                     uncalibrated="all train photos flagged and removed: uncalibrated starting model")
            (out / "run_meta.json").write_text(json.dumps(m, indent=2))
            return record(m)
        kwargs["dataset_dir"] = _removed_dataset(h, name, flagged)
    elif arm in ("detect_model", "model_all", "model_true"):
        keep = flagged if arm == "detect_model" else None
        table = _spec(h, name, fits, keep, truth=arm == "model_true")
        if not table:
            return same_as_off("no photo modelled")
        blocking_utils.PER_SAMPLE_BLOCKERS = table
        cfg.BLOCKER_TARGET_NAME = "receiver"  # the other neighbours point where they do in the truth world
        meta["n_modelled"] = len(table)
        kwargs.update(blocking=True, stage1_checkpoint=off / "stage1_checkpoint.pt")
    try:
        with h.timed("calibrate", dataset=name, arm=arm):
            m = run_calibration.calibrate(h.hid, out, cfg, h.scenario, meta=meta, **kwargs)
    finally:
        blocking_utils.PER_SAMPLE_BLOCKERS = None
    return record(m)


def step_generate_flat(h: Heliostat, plan: dict) -> dict:
    """Dataset ``clean_flat``: the clean photos with blocking on and every neighbour flat."""
    from simulated.generate import generate_clean_flat

    with h.timed("generate_flat"):
        return generate_clean_flat(h.hid, h.device, h.data, plan)


FLAT_ARMS = ("off", "flat")  # clean_flat: blocking ignored vs the exact model of its world


def step_calibrate(h: Heliostat, plan: dict, fits: dict) -> None:
    limit = flag_limit(fits)
    only = set(h.args.datasets.split(",")) if h.args.datasets else None
    have = set(plan["datasets"]) | ({"clean_flat"} if (h.dataset("clean_flat") / "done").exists() else set())
    names = [n for n in ("clean", "p10", "p30", "p50", "p70", "p90", "worst", "clean_flat")
             if n in have and (only is None or n in only)]
    arms = h.args.arms.split(",") if h.args.arms else list(ARMS)
    for name in names:
        clean_arms = arms if h.args.clean_arms else ["off"]
        todo = clean_arms if name == "clean" else [a for a in arms if a in FLAT_ARMS] if name == "clean_flat" else arms
        for arm in todo:
            run_arm(h, name, arm, fits, limit)
        if not h.args.arms:  # every arm of this dataset done: the unit of one pass-2 array task
            (h.runs / name / "unit_done.json").write_text(
                json.dumps({"heliostat": h.hid, "dataset": name, "time": time.ctime()}))


# --------------------------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("heliostat_id")
    parser.add_argument("--pass", dest="pass_", choices=("1", "2", "all"), default="all",
                        help="1 = datasets + sun curves; 2 = fits + calibration (needs sun_shared.json)")
    parser.add_argument("--steps", default="", help="explicit steps instead of --pass, e.g. generate,curves")
    parser.add_argument("--sun", choices=("per_photo", "window"), default="per_photo",
                        help="sun width of each photo: its own estimate (default) or its window's shared width")
    parser.add_argument("--combine-self", action="store_true",
                        help="window widths from this heliostat alone (local tests, no field combine)")
    parser.add_argument("--tag", default="", help="separate data/output family (tests)")
    parser.add_argument("--datasets", default="", help="build only these datasets, e.g. clean,p50,worst")
    parser.add_argument("--arms", default="", help="only these arms, e.g. off,model_all")
    parser.add_argument("--max-fits", type=int, default=0, help="fit at most this many photos per source (tests)")
    parser.add_argument("--fit-part", default="", help="fit only part i/n of the photos, e.g. 0/3 (array jobs)")
    parser.add_argument("--stage1-epochs", type=int, default=1000)
    parser.add_argument("--stage2-epochs", type=int, default=1000)
    parser.add_argument("--surface-points", type=int, default=100)
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min-delta", type=float, default=0.1)
    parser.add_argument("--smoke-test", action="store_true", help="tiny renders, fits and epochs")
    parser.add_argument("--run-tag", default="",
                        help="rerun family: calibration outputs in <out>/<run_tag>/, data/fits/curves shared")
    parser.add_argument("--seed", type=int, default=0,
                        help="Stage-2 ray-sampling seed for repeat runs (default 0 = the original runs); "
                             "combine with --run-tag so repeats get their own output folder")
    parser.add_argument("--clean-arms", action="store_true",
                        help="run every arm on clean too (default: only off), the no-blocking control of the arms")
    args = parser.parse_args()

    from artist.util import set_logger_config
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist.scene.sun", "artist.field.kinematics_rigid_body"):  # one line per render otherwise
        logging.getLogger(noisy).setLevel(logging.ERROR)
    h = Heliostat(args.heliostat_id, args)
    logging.getLogger().addHandler(logging.FileHandler(h.out / "run_simulated.log"))
    log.info("\n" + paths.describe() + f"\nheliostat {h.hid}\ndata {h.data}\nout {h.out}")
    steps = (args.steps.split(",") if args.steps else
             {"1": ["generate", "curves"], "2": ["fit", "calibrate"],
              "all": ["generate", "curves", "fit", "calibrate"]}[args.pass_])
    arms = args.arms.split(",") if args.arms else list(ARMS)
    with h.timed("total", steps=steps):
        plan = step_generate(h)
        if "generate_flat" in steps:
            step_generate_flat(h, plan)
        if "curves" in steps:
            step_curves(h, plan)
        only = set(args.datasets.split(",")) if args.datasets else None
        fit_arms = set(arms) & {"remove", "detect_model", "model_all"}
        no_fit = {"clean_flat"} | (set() if args.clean_arms else {"clean"})  # clean_flat: off and flat only
        fit_data = only is None or bool(only - no_fit)
        need_fits = "fit" in steps or ("calibrate" in steps and fit_arms and fit_data)
        fits = step_fit(h, plan) if need_fits else {s: {} for s in SOURCES}
        if "calibrate" in steps:
            step_calibrate(h, plan, fits)
    full = not (args.datasets or args.arms or args.max_fits or args.combine_self or args.fit_part)
    if full and "curves" in steps:
        (h.out / "pass1_done.json").write_text(json.dumps({"heliostat": h.hid, "time": time.ctime()}))
    if full and "calibrate" in steps:
        (h.out / "done.json").write_text(json.dumps({"heliostat": h.hid, "time": time.ctime()}))


if __name__ == "__main__":
    main()
