"""Write the task file of the repeat runs (real Runs A, B and C, other Stage 2 draws).

Each unit is one (mode, seed, heliostat) run from the original Run A Stage 1 checkpoint:
A = ``run_calibration.py --mode no_blocking --sun default``, B = ``--mode flat_neighbours --sun default``
(both as the original runs), C = ``run_real.py --steps calibrate`` (reuses the original fitted tilts).
Units are ordered by mode so every array task holds units of about the same length.
Output of seed N: ``outputs/blocking_calibration_seed<N>/<mode>/<id>``.

Usage (from ``src/``)::

    python slurm/seed_tasks.py --ids AK54 BC60 --seeds 5 --for-daic --out slurm/tasks/real_seeds.tsv
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, default=5, help="repeat draws 1..N (0 is the original run)")
    parser.add_argument("--modes", default="A,B,C")
    parser.add_argument("--for-daic", action="store_true", help="done files under the DAIC umbrella")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    root = (paths.DAIC_UMBRELLA / "outputs") if args.for_daic else paths.OUTPUT_ROOT
    cmd = {"A": ("no_blocking", "python run_calibration.py {h} --mode no_blocking --sun default --seed {s} --no-plots"),
           "B": ("flat_neighbours", "python run_calibration.py {h} --mode flat_neighbours --sun default --seed {s} --no-plots"),
           "C": ("score_tilts", "python run_real.py {h} --steps calibrate --seed {s} --no-plots")}
    lines = [f"# real repeat runs {args.modes}, seeds 1-{args.seeds}, {len(args.ids)} heliostats"]
    for m in args.modes.split(","):
        folder, template = cmd[m]
        for s in range(1, args.seeds + 1):
            for h in args.ids:
                done = root / f"blocking_calibration_seed{s}" / folder / h / "run_meta.json"
                lines.append(f"{h}_{m}_s{s}\t{done}\t{template.format(h=h, s=s)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} units -> {args.out}")


if __name__ == "__main__":
    main()
