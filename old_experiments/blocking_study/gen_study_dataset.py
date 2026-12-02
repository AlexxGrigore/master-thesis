"""Synthetic single-heliostat dataset on the 50-20-20 split, with a fresh random ground truth.

Same generator as the loss study (`gen_kr_dataset.py`), redirected to its own folder
(`datasets/synthetic/<id>_study/`), the `benchmark_split-balanced_train-50_validation-20` sun
positions and targets, and a new theta*.

Ground truth: the loss study's perturbation groups and magnitudes (uniform +-bound around the
nominal kinematics): joint tilts +-5 mrad, translations +-5 cm, actuator home angles +-5 mrad,
actuator offsets +-5 mm, base position +-10 cm, stroke not perturbed. It is drawn from a plain
seeded generator and written to `perturbations.json` BEFORE generation, and never redrawn once
stored. (The loss study's own sampler seeds from Python's `hash()`, which is randomised per
process, so its draws were only reproducible because they were saved.)

Aim points: each sample's true axis is aimed at the measured centroid of the real PAINT sample
it is built from (`aim_mode="real"`), so the spots spread over the target as the heliostat's
real ones do, instead of all sitting dead centre as a perfect controller would put them. The
pipeline never uses the aim point (centre-free), only motors and measured centroids.

Variants: `defl_free` (real deflectometry mirror, no neighbours) and `defl_block` (neighbours
block, aimed at the receiver), both from the same theta* and motors.

Usage
-----
    python gen_study_dataset.py AA23 --variants defl_free
    python gen_study_dataset.py AO36 --seed 20260921          # how the AO36 dataset was made
    python gen_study_dataset.py AA23 --variants defl_free --force   # regenerate, same theta*
    python gen_study_dataset.py AA23 --variants defl_free --aim centre --tag centre --theta-from ""
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import zlib

import numpy as np

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import get_device, set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402

BASE_SEED = 20260921
BENCHMARK = "benchmark_split-balanced_train-50_validation-20"
N_RAYS = 100
AIM_MODE = "real"
TRAIN_BASE_BOUND_M = 0.05       # the base-position clamp training applies (config.py)


def dataset_root(hid: str, tag: str = "") -> pathlib.Path:
    return gen._ROOT / "datasets" / "synthetic" / f"{hid.lower()}_study{('_' + tag) if tag else ''}"


def default_seed(hid: str) -> int:
    """Deterministic per heliostat (crc32 is stable across processes, unlike hash())."""
    return BASE_SEED + zlib.crc32(hid.encode()) % 100_000


def draw_theta_star(seed: int) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    return {gen._PERT_JSON_KEYS[k]: rng.uniform(-gen.PERTURB_BOUNDS[k], gen.PERTURB_BOUNDS[k],
                                                gen._PERT_SHAPES[k]).tolist()
            for k in gen._PERT_SHAPES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("heliostat")
    ap.add_argument("--variants", nargs="+", default=["defl_free", "defl_block"],
                    choices=["defl_free", "defl_block"])
    ap.add_argument("--seed", type=int, help="theta* seed (default: derived from the name)")
    ap.add_argument("--force", action="store_true", help="regenerate; theta* is kept")
    ap.add_argument("--aim", choices=("real", "centre"), default=AIM_MODE,
                    help="real = the real samples' centroids (default); centre = target centre, "
                         "the loss study's original way")
    ap.add_argument("--tag", default="", help="dataset folder suffix, e.g. 'centre'")
    ap.add_argument("--theta-from", help="copy theta* from this dataset tag's perturbations.json "
                                         "('' = the untagged dataset), so only the aim differs")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    log = logging.getLogger("gen_study")

    hid = args.heliostat
    seed = args.seed if args.seed is not None else default_seed(hid)
    gen.DATASET_ROOT = dataset_root(hid, args.tag)
    gen.BENCHMARK = BENCHMARK
    gen.DATASET_ROOT.mkdir(parents=True, exist_ok=True)

    pert_path = gen.DATASET_ROOT / "perturbations.json"
    data = json.loads(pert_path.read_text()) if pert_path.exists() else {}
    if args.theta_from is not None and hid not in data:
        src = dataset_root(hid, args.theta_from)
        data[hid] = json.loads((src / "perturbations.json").read_text())[hid]
        pert_path.write_text(json.dumps(data, indent=2))
        seed = json.loads((src / "README.json").read_text()).get("theta_star_seed", seed)
        log.info(f"theta* copied from {src.name}")
    readme_path = gen.DATASET_ROOT / "README.json"
    readme = json.loads(readme_path.read_text()) if readme_path.exists() else {}
    if hid not in data:
        data[hid] = draw_theta_star(seed)
        pert_path.write_text(json.dumps(data, indent=2))
    else:
        seed = readme.get("theta_star_seed", seed)   # keep what the stored draw came from
    theta = data[hid]
    for k, v in theta.items():
        log.info(f"theta* {k:20s} {np.round(v, 4).tolist()}")
    outside = [x for x in theta["base_position_m"] if abs(x) > TRAIN_BASE_BOUND_M]
    if outside:
        log.warning(f"base position component(s) {np.round(outside, 4).tolist()} m exceed the "
                    f"+-{TRAIN_BASE_BOUND_M} m training clamp: that part of theta* is unreachable")

    device = get_device()
    for v in args.variants:
        gen.generate(hid, v, device, N_RAYS, force=args.force, aim_mode=args.aim)
    variants = sorted(set(readme.get("variants", {})) | set(args.variants))
    readme_path.write_text(json.dumps({
        "heliostat": hid, "benchmark": gen.BENCHMARK, "theta_star_seed": seed,
        "perturbation_bounds": gen.PERTURB_BOUNDS, "variants": {v: gen.VARIANTS[v] for v in variants},
        "n_rays": N_RAYS, "blocker_target": gen.BLOCKER_TARGET, "aim_mode": args.aim,
        "generator": "src/one_heliostat_demo/blocking_study/gen_study_dataset.py",
    }, indent=2))


if __name__ == "__main__":
    main()
