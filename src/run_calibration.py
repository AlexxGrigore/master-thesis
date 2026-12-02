"""Calibrate one heliostat on real PAINT data (the unit of the large-scale runs).

Two modes share the same Stage 1 (geometric init + forward-aim fit):

``no_blocking``      Run A. Stage 2 with the centroid loss, blocking switched off.
                     Also writes the Stage 1 checkpoint that Run B starts from.
``flat_neighbours``  Run B. Stage 2 with the centroid loss and the blocking filter on,
                     with every neighbour held flat (tilt 1.0, i.e. blocking nothing),
                     starting from Run A's Stage 1 checkpoint. Comparing it with Run A
                     tests whether "blocking off" is the same as "blocking on with
                     flat neighbours".

Both modes use the neighbourhood scenario (the studied heliostat, with its measured
surface, plus its candidate blockers), so the two runs differ only in the blocking
setting and the Stage 1 checkpoint has the same layout in both. With blocking off the
neighbours are inert.

Sun width (``--sun``): ``window`` (default) traces every photo at the shared width of its
30-minute window (``real/sun_table.py``, from ``real/sun_curves.py``), as the blocking fits and
Run C do; outputs then go to ``<mode>_window_sun/``. ``default`` keeps the scenario's single
2.09 mrad sun of the original Runs A and B (outputs in ``<mode>/``). Stage 1 (forward-aim loss)
traces no rays, so Run A's Stage 1 checkpoint serves both.

All paths come from ``config.py`` so the script runs unchanged locally and on DAIC.

Usage (from ``src/``)::

    python run_calibration.py BA72 --mode no_blocking
    python run_calibration.py BA72 --mode flat_neighbours
    python run_calibration.py BA72 --mode no_blocking --smoke-test
    python run_calibration.py BA72 --mode no_blocking --sun default   # the original 2.09 mrad runs
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import config as paths  # noqa: E402
from calibration import defaults  # noqa: E402

MODES = ("no_blocking", "flat_neighbours")
SUNS = ("per_photo", "window", "default")
EXPERIMENT = "blocking_calibration"

log = logging.getLogger("run_calibration")


def run_dir(mode: str, heliostat_id: str, sun: str = "default", experiment: str = EXPERIMENT) -> pathlib.Path:
    """Return the output directory of one heliostat in one mode (``<mode>_window_sun`` for the
    window sun widths, ``<mode>`` for the original single-width runs)."""
    return paths.output_dir(experiment, mode + {"window": "_window_sun", "per_photo": "_photo_sun"}.get(sun, ""),
                            heliostat_id)


def build_config(args: argparse.Namespace) -> types.SimpleNamespace:
    """Return the training config: package defaults plus this experiment's settings."""
    cfg = types.SimpleNamespace(**{k: v for k, v in vars(defaults).items() if k.isupper()})
    cfg.DATA_MODE = "real"
    cfg.USE_FIXED_SPLIT = True  # honour the benchmark's own 50/20/20 split
    cfg.GEOMETRIC_INIT = True
    cfg.STAGE2_LOSS = "focal_spot"  # ray-traced centroid
    cfg.STAGE1_EPOCHS = args.stage1_epochs  # upper limits; early stopping usually ends sooner
    cfg.STAGE2_EPOCHS = args.stage2_epochs
    # Stage 2 as in the paper (Table III): batches of 1, cosine decay of the learning
    # rate to 0.1x over 500 epochs, best validation epoch from epoch 50 on. Batch size 1
    # is also what blocking mode forces, so both modes train identically.
    cfg.MINI_BATCH_SIZE = 1
    cfg.STAGE2_PARAM_SET = "no_position"  # all except translations and base position (Table III)
    cfg.STAGE2_SCHEDULE = "cosine"
    cfg.STAGE2_COSINE_EPOCHS = 500
    cfg.STAGE2_COSINE_MIN_FACTOR = 0.1
    cfg.STAGE2_BEST_MIN_EPOCH = 50
    # Repeat runs: another Stage 2 ray-sampling draw (0 = the original runs)
    cfg.STAGE2_RAY_SEED_OFFSET = getattr(args, "seed", 0)
    # Early stopping (both stages): stop when the validation mrad has not improved by
    # at least EARLY_STOP_MIN_DELTA_MRAD within EARLY_STOP_PATIENCE epochs.
    # Ray tracing: 100 x 100 surface points per facet and 10 rays per point, for training
    # and for evaluation alike.
    cfg.SURFACE_POINTS_PER_FACET = args.surface_points
    cfg.TRAIN_RAYS = args.rays
    cfg.DISPLAY_RAYS = args.rays
    cfg.EARLY_STOP_PATIENCE = args.patience
    cfg.EARLY_STOP_MIN_DELTA_MRAD = args.min_delta
    if args.smoke_test:
        # tiny epochs unless set explicitly; fewer rays and surface points
        if args.stage1_epochs == 1000:
            cfg.STAGE1_EPOCHS = 2
        if args.stage2_epochs == 1000:
            cfg.STAGE2_EPOCHS = 3
        cfg.TRAIN_RAYS = 5
        cfg.DISPLAY_RAYS = 5
        cfg.SURFACE_POINTS_PER_FACET = 10
    return cfg


def calibrate(hid: str, out: pathlib.Path, cfg: types.SimpleNamespace, scenario_path: pathlib.Path,
              dataset_dir: pathlib.Path | None = None, meta: dict | None = None, make_plots: bool = False,
              **train_kwargs) -> dict:
    """Run the two-stage calibration of one heliostat and write ``out/run_meta.json``.

    Shared by every experiment (real Runs A, B, C and the simulated arms), so all of them
    train and report the same way. ``train_kwargs`` go to ``calibration.train.run``
    (``blocking``, ``blocking_fixed_tilt``, ``stage1_checkpoint``, ...). Returns the meta dict.
    """
    from artist.scenario.scenario import Scenario
    from artist.util import constants as _const
    from artist.util import get_device, setup_distributed_environment

    from calibration import train

    out.mkdir(parents=True, exist_ok=True)
    # An earlier attempt that was killed (walltime) leaves a partial epoch log; keep it
    # under its own name so the new attempt starts a clean log.
    old_log = out / "epoch_log.csv"
    if old_log.exists():
        old_log.rename(out / f"epoch_log_killed_{int(old_log.stat().st_mtime)}.csv")
    handler = logging.FileHandler(out / "run.log")
    logging.getLogger().addHandler(handler)
    try:
        log.info("\n" + paths.describe())
        if not scenario_path.exists():
            sys.exit(f"Scenario missing: {scenario_path}")
        n_groups = Scenario.get_number_of_heliostat_groups_from_hdf5(scenario_path)
        device = get_device()
        started = time.time()
        with setup_distributed_environment(number_of_heliostat_groups=n_groups, device=device) as ddp:
            results = train.run(
                heliostat_id=hid,
                dataset_dir=dataset_dir or defaults.SYNTHETIC_DATASET_DIR,  # unused in real mode
                output_dir=out,
                cfg=cfg,
                device=ddp[_const.device],
                scenario_path=scenario_path,
                skip_stage2=False,
                make_plots=make_plots,
                **train_kwargs,
            )
        full = {
            "heliostat_id": hid,
            "scenario": str(scenario_path),
            "dataset_dir": str(dataset_dir) if dataset_dir else None,
            "stage1_epochs": cfg.STAGE1_EPOCHS,
            "stage2_epochs": cfg.STAGE2_EPOCHS,
            "surface_points_per_facet": cfg.SURFACE_POINTS_PER_FACET,
            "rays_per_point": cfg.TRAIN_RAYS,
            "stage2_param_set": cfg.STAGE2_PARAM_SET,
            "early_stop": {"patience": cfg.EARLY_STOP_PATIENCE, "min_delta_mrad": cfg.EARLY_STOP_MIN_DELTA_MRAD},
            "stopped_epochs": [results.get("stage1_stopped_epoch"), results.get("stage2_stopped_epoch")],
            "environment": paths.ENV,
            "minutes": round((time.time() - started) / 60, 2),
            "timing": results.get("timing"),
            "convergence": results.get("convergence"),
            "test_after_stage2": (results.get("after_stage2") or {}),
            "test_after_stage1": (results.get("after_stage1") or {}),
            "test_before_training": (results.get("pre_training") or {}),
            **(meta or {}),
        }
        (out / "run_meta.json").write_text(json.dumps(full, indent=2))
        log.info(f"done in {full['minutes']} min -> {out}")
        return full
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("heliostat_id")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--stage1-epochs", type=int, default=1000, help="maximum epochs")
    parser.add_argument("--stage2-epochs", type=int, default=1000, help="maximum epochs")
    parser.add_argument("--surface-points", type=int, default=100, help="surface points per facet side")
    parser.add_argument("--rays", type=int, default=10, help="rays per surface point")
    parser.add_argument("--patience", type=int, default=50, help="early-stop patience in epochs (0 = off)")
    parser.add_argument("--min-delta", type=float, default=0.1, help="early-stop minimum gain in val mrad")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    parser.add_argument("--stage1-checkpoint", type=pathlib.Path, default=None,
                        help="flat_neighbours only; default: Run A's checkpoint of this heliostat")
    parser.add_argument("--sun", choices=SUNS, default="per_photo",
                        help="per_photo: each photo at its own estimated width (default since 2026-11-22); "
                             "window: its window's shared width; default: 2.09 mrad")
    parser.add_argument("--smoke-test", action="store_true", help="tiny epochs/rays, wiring check only")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--seed", type=int, default=0,
                        help="repeat run: another Stage 2 ray-sampling draw, from the original Run A Stage 1 "
                             "checkpoint, written to <experiment>_seed<N> (0 = the original runs)")
    parser.add_argument("--run-tag", default="",
                        help="rerun family: Stage 2 from the original Run A Stage 1 checkpoint, written to "
                             "<experiment>[_seed<N>]_<tag>")
    args = parser.parse_args()

    from artist.util import set_logger_config

    set_logger_config()
    logging.getLogger().setLevel(logging.INFO)

    hid = args.heliostat_id
    exp = EXPERIMENT + ("_smoke" if args.smoke_test else "")
    suffix = (f"_seed{args.seed}" if args.seed else "") + (f"_{args.run_tag}" if args.run_tag else "")
    out = args.output_dir or run_dir(args.mode, hid, args.sun, exp + suffix)

    cfg = build_config(args)
    if args.sun == "window":
        from real.sun_table import window_sun_table
        cfg.PER_SAMPLE_SUN_MRAD = window_sun_table(hid)
        log.info(f"window sun widths for {len(cfg.PER_SAMPLE_SUN_MRAD)} photos")
    elif args.sun == "per_photo":
        from real.sun_table import photo_sun_table
        cfg.PER_SAMPLE_SUN_MRAD = photo_sun_table(hid)
        log.info(f"per-photo sun widths for {len(cfg.PER_SAMPLE_SUN_MRAD)} photos")
    kwargs: dict = {}
    if args.seed or args.run_tag or (args.sun == "per_photo" and args.mode == "no_blocking"
                                     and (run_dir("no_blocking", hid, "default", exp) / "stage1_checkpoint.pt").exists()):
        # repeats, reruns and per-photo-sun runs share the original Run A Stage 1 (sun-independent)
        checkpoint = args.stage1_checkpoint or run_dir("no_blocking", hid, "default", exp) / "stage1_checkpoint.pt"
        if not checkpoint.exists():
            sys.exit(f"Stage 1 checkpoint missing: {checkpoint}")
        kwargs["stage1_checkpoint"] = checkpoint
    scenario_path = pathlib.Path(paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=hid))
    if args.mode == "flat_neighbours":
        blockers_file = scenario_path.parent / "blockers.json"
        blockers = json.loads(blockers_file.read_text())["blockers"] if blockers_file.exists() else []
        # Run A's Stage 1 (sun-independent): the original run's checkpoint unless one is given
        checkpoint = args.stage1_checkpoint or run_dir("no_blocking", hid, "default", exp) / "stage1_checkpoint.pt"
        if not checkpoint.exists():
            sys.exit(f"Stage 1 checkpoint missing: {checkpoint}\nRun --mode no_blocking first.")
        kwargs.update(
            blocking=True,
            blocking_fixed_tilt=(blockers, 1.0),
            stage1_checkpoint=checkpoint,
        )
        log.info(f"flat neighbours: {len(blockers)} blockers {blockers}, tilt 1.0")

    calibrate(hid, out, cfg, scenario_path, make_plots=not args.no_plots,
              meta={"mode": args.mode, "sun": args.sun, "smoke_test": args.smoke_test, "seed": args.seed, "run_tag": args.run_tag}, **kwargs)


if __name__ == "__main__":
    main()
