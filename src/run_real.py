"""Real Run C: Stage 2 with the blocking of every train photo modelled by its fitted neighbour tilts.

Per heliostat, two steps (each resumable, each leaves its own files):

``fit``        score and tilts of every TRAIN photo (``blocking_study.score.fit_photo``), with the
               sun width shared by the photo's 30-minute window (``real/sun_curves.py combine`` ->
               ``OUTPUT_ROOT/real/sun/sun_shared.json``) and the real blockers of the field screen
               (``SCREEN_DIR/<id>.json``, as in the simulated study) that can reach the photo's beam. One file per photo, ``fits/<photo id>.json``;
               ``--fit-part i/n`` fits every n-th photo from i (parallel jobs per heliostat).
``calibrate``  Stage 2 from Run A's Stage 1 checkpoint, blocking on, each train photo's real
               blockers turned to its fitted tilts and every other neighbour aimed at the receiver
               (as in the fits). Every photo is traced at its window's shared sun width
               (``sun_table.json``, written by the fit step), as in the fits. Validation and test photos are unblocked, as in Runs A and B.
               Settings are those of Runs A and B (``run_calibration.build_config``), so Run C
               differs from Run B only in the neighbour poses.

Real data: no detection, every train photo is modelled (agreed plan). Headline metric: direction
error on the test photos.

Outputs: ``output_dir("blocking_calibration", "score_tilts", <id>)`` = ``.../score_tilts/<id>/``
with ``fits/``, ``run_meta.json`` (+ ``modelled``: photos with tilts, and how many the training
actually looked up) and the usual training files.

Usage (from ``src/``)::

    python run_real.py BA72                       # fit, then calibrate
    python run_real.py BA72 --steps fit --fit-part 0/2
    python run_real.py BA72 --steps calibrate
    python run_real.py BA72 --smoke-test          # tiny fits and epochs, smoke Run A checkpoint
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import config as paths  # noqa: E402
import run_calibration  # noqa: E402

MODE = "score_tilts"
SUN_DIR = paths.OUTPUT_ROOT / "real" / "sun"
log = logging.getLogger("run_real")


def run_dir(hid: str, smoke: bool, seed: int = 0, tag: str = "", sun: str = "window") -> pathlib.Path:
    """Output directory; ``seed`` > 0 is a repeat Stage 2 draw (``<experiment>_seed<N>``), ``tag`` a
    rerun family (``<experiment>[_seed<N>]_<tag>``). ``sun='per_photo'`` writes to
    ``<mode>_photo_sun/`` (fits, sun table and runs of their own); ``window`` keeps ``<mode>/``."""
    return paths.output_dir(run_calibration.EXPERIMENT + ("_smoke" if smoke else "") + (f"_seed{seed}" if seed else "")
                            + (f"_{tag}" if tag else ""), MODE + ("_photo_sun" if sun == "per_photo" else ""), hid)


def run_a_checkpoint(hid: str, smoke: bool) -> pathlib.Path:
    return paths.output_dir(run_calibration.EXPERIMENT + ("_smoke" if smoke else ""), "no_blocking",
                            hid) / "stage1_checkpoint.pt"


def _scenario(hid: str) -> pathlib.Path:
    return pathlib.Path(paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=hid))


def _real_blockers(hid: str) -> list[str]:
    """The neighbours that actually block this heliostat's photos (field screen), as in the
    simulated study; not the wider geometric candidate list of ``blockers.json``."""
    return json.loads((paths.SCREEN_DIR / f"{hid}.json").read_text())["real_blockers"]


def _store(path: pathlib.Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _train_photos(hid: str) -> list[tuple[int, str, pathlib.Path]]:
    """(train index k, photo id, flux path) of every train photo, in benchmark order."""
    from blocking_study.world import _mapping
    flux = _mapping("train")[hid][1]
    return [(k, pathlib.Path(p).name.split("-")[0], pathlib.Path(p)) for k, p in enumerate(flux)]


def step_fit(hid: str, args: argparse.Namespace) -> dict:
    """Fit every train photo (or part ``--fit-part i/n``); returns {photo id: record} on disk."""
    from artist.util import get_device
    from PIL import Image

    from blocking_study.blocking_utils import sample_key
    from blocking_study.score import FitSettings, fit_photo, physical_up
    from blocking_study.world import PhotoWorld

    fit_dir = run_dir(hid, args.smoke_test, sun=args.sun) / "fits"
    fit_dir.mkdir(parents=True, exist_ok=True)
    photos = _train_photos(hid)
    if args.fit_part:
        i0, n = (int(v) for v in args.fit_part.split("/"))
        photos = photos[i0::n]
    todo = [p for p in photos if not (fit_dir / f"{p[1]}.json").exists()]
    sun_file = run_dir(hid, args.smoke_test, sun=args.sun) / "sun_table.json"
    if todo or not sun_file.exists():
        curves = json.loads((SUN_DIR / "curves" / f"{hid}.json").read_text())
        shared = json.loads((SUN_DIR / "sun_shared.json").read_text()) if args.sun == "window" else None
        from real.sun_table import heliostat_median, own_estimate
        fallback = heliostat_median(curves)
        settings = FitSettings.smoke() if args.smoke_test else FitSettings()
        pts, rays = (10, 5) if args.smoke_test else (args.surface_points, args.rays)
        t0 = time.monotonic()
        world = PhotoWorld(hid, get_device(), surface_points=pts, rays=rays)
        log.info(f"world loaded in {time.monotonic() - t0:.0f} s")
        train_rows = [i for i, s in enumerate(world.split_of) if s == "train"]
        names = list(world.hg.names)
        real_rows = [names.index(b) for b in _real_blockers(hid) if b in names]
        if not sun_file.exists():  # sun width of EVERY photo (train, validation, test), for training
            from real.sun_table import photo_sun_table, window_sun_table
            _store(sun_file, (window_sun_table if args.sun == "window" else photo_sun_table)(hid, world=world))
        for k, pid, path in todo:
            i = train_rows[k]
            curve = curves[pid]
            assert curve["split"] == "train" and curve["index"] == k, (hid, pid, curve["split"], curve["index"], k)
            sun = (shared[curve["window"]]["shared_mrad"] if args.sun == "window"
                   else own_estimate(curve, fallback))
            img = physical_up(np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0)
            rows = [r for r in real_rows if r in world.blockers(i)]
            t1 = time.monotonic()
            rec = fit_photo(world, i, img, world.spots[i].detach().cpu(), rows, settings, sun_mrad=sun,
                            sun_dir_widths=(curve["used"][0], curve["used"][-1]))
            spot = world.spots[i, :3].detach().cpu()
            rec.update(photo_id=pid, k=k, window=curve["window"], sun_photo_estimate_mrad=curve["sun_estimate_mrad"],
                       sun_used_mrad=sun, sun_mode=args.sun,
                       sample_key=sample_key(world.rays[i]), rows={names[r]: r for r in rows},
                       line_of_sight=(spot - world.hel_pos).tolist())
            _store(fit_dir / f"{pid}.json", rec)
            log.info(f"fit {pid} (train {k}): {len(rows)} blockers, score {rec['score']:.4f}, "
                     f"blocked {rec['blocked_pct']:.1f} %, {time.monotonic() - t1:.1f} s")
    if args.fit_part:
        i0, n = args.fit_part.split("/")
        (fit_dir / f"part_{i0}of{n}.done").write_text(time.ctime())
    return {p.stem: json.loads(p.read_text()) for p in fit_dir.glob("*.json")}


class _Tracked(dict):
    """The per-photo blocker table, counting which photos the training actually looked up."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.hits: set[str] = set()
        self.misses: set[str] = set()

    def get(self, key, default=None):  # noqa: D102
        (self.hits if key in self else self.misses).add(key)
        return super().get(key, default)


def step_calibrate(hid: str, args: argparse.Namespace) -> dict:
    """Stage 2 with every train photo's fitted tilts, from Run A's Stage 1 checkpoint."""
    import torch

    from blocking_study import blocking_utils
    from blocking_study.blocking_utils import blocker_rotation_facing_direction

    seed = getattr(args, "seed", 0)
    tag = getattr(args, "run_tag", "")
    sun = getattr(args, "sun", "window")
    out = run_dir(hid, args.smoke_test, seed, tag, sun)
    src = run_dir(hid, args.smoke_test, sun=sun)  # the original run: fitted tilts and sun table are shared by repeats
    if (out / "run_meta.json").exists():
        return json.loads((out / "run_meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    fits = {p.stem: json.loads(p.read_text()) for p in (src / "fits").glob("*.json")}
    missing = [pid for _, pid, _ in _train_photos(hid) if pid not in fits]
    if missing:
        raise SystemExit(f"{hid}: {len(missing)} train photos not fitted yet (run --steps fit): {missing[:5]}")
    ckpt = run_a_checkpoint(hid, args.smoke_test)
    if not ckpt.exists():
        raise SystemExit(f"Run A Stage 1 checkpoint missing: {ckpt}")
    table = _Tracked()
    for rec in fits.values():
        if rec["tilts"]:
            los = torch.tensor(rec["line_of_sight"])
            table[rec["sample_key"]] = {rec["rows"][n]: blocker_rotation_facing_direction(los, t)
                                        for n, t in rec["tilts"].items()}
    ns = argparse.Namespace(stage1_epochs=args.stage1_epochs, stage2_epochs=args.stage2_epochs,
                            surface_points=args.surface_points, rays=args.rays, patience=args.patience,
                            min_delta=args.min_delta, smoke_test=args.smoke_test, seed=seed)
    cfg = run_calibration.build_config(ns)
    cfg.BLOCKER_TARGET_NAME = "receiver"  # the neighbours without a fitted tilt point where they did in the fits
    sun_file = src / "sun_table.json"
    if not sun_file.exists():
        raise SystemExit(f"{hid}: {sun_file} missing (written by --steps fit)")
    cfg.PER_SAMPLE_SUN_MRAD = json.loads(sun_file.read_text())  # every photo at its sun width, as in the fits
    meta = {"mode": MODE, "smoke_test": args.smoke_test, "seed": seed, "run_tag": tag, "stage1_checkpoint": str(ckpt),
            "sun": f"{sun} (PER_SAMPLE_SUN_MRAD)",
            "modelled": {"train_photos": len(fits), "with_tilts": len(table),
                         "mean_fitted_blocked_pct": float(np.mean([r["blocked_pct"] for r in fits.values()]))}}
    blocking_utils.PER_SAMPLE_BLOCKERS = table
    try:
        if table:
            m = run_calibration.calibrate(hid, out, cfg, _scenario(hid), meta=meta, make_plots=not args.no_plots,
                                          blocking=True, stage1_checkpoint=ckpt)
        else:  # nothing to model: blocking on would change nothing; train as Run A's Stage 2 would
            meta["note"] = "no photo with fitted tilts: blocking off"
            m = run_calibration.calibrate(hid, out, cfg, _scenario(hid), meta=meta, make_plots=not args.no_plots,
                                          stage1_checkpoint=ckpt)
    finally:
        blocking_utils.PER_SAMPLE_BLOCKERS = None
    m["modelled"].update(looked_up=len(table.hits), unmodelled_lookups=len(table.misses))
    (out / "run_meta.json").write_text(json.dumps(m, indent=2))
    if table and not table.hits:
        raise SystemExit(f"{hid}: the training never looked up a fitted photo (sample keys do not match)")
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("heliostat_id")
    parser.add_argument("--steps", default="fit,calibrate")
    parser.add_argument("--sun", choices=("per_photo", "window"), default="per_photo",
                        help="each photo at its own estimated sun width (default) or its window's shared width")
    parser.add_argument("--fit-part", default="", help="fit only part i/n of the train photos, e.g. 0/2")
    parser.add_argument("--stage1-epochs", type=int, default=1000)
    parser.add_argument("--stage2-epochs", type=int, default=1000)
    parser.add_argument("--surface-points", type=int, default=100)
    parser.add_argument("--rays", type=int, default=10)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--min-delta", type=float, default=0.1)
    parser.add_argument("--smoke-test", action="store_true", help="tiny fits/epochs, smoke Run A checkpoint")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--run-tag", default="", help="rerun family (calibrate only), outputs <experiment>_<tag>")
    parser.add_argument("--seed", type=int, default=0,
                        help="repeat run: another Stage 2 ray-sampling draw, reusing the original fits (calibrate only)")
    args = parser.parse_args()

    from artist.util import set_logger_config
    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)
    for noisy in ("artist.scene.sun", "artist.field.kinematics_rigid_body"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    hid = args.heliostat_id
    out = run_dir(hid, args.smoke_test, args.seed, args.run_tag, args.sun)
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(out / "run_real.log"))
    log.info("\n" + paths.describe() + f"\nheliostat {hid}\nout {out}")
    steps = args.steps.split(",")
    if "fit" in steps:
        step_fit(hid, args)
    if "calibrate" in steps:
        step_calibrate(hid, args)


if __name__ == "__main__":
    main()
