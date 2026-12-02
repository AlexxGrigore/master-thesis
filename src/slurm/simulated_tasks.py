"""Write the task file of one stage of the simulated study, for ``run_pack.py``.

One line per unit: ``<name> <TAB> <done file> <TAB> python run_simulated.py ...``. A job array
(``slurm/pack_array.sh``) runs CHUNK_SIZE consecutive lines per array task, PARALLEL at a time
on one GPU; a unit whose done file exists is skipped, so resubmitting fills only the gaps.

Stages
------
``curves``  one unit per heliostat: sun-width curves of every distinct photo (pass 1)
``fits``    one unit per heliostat part: score + tilts of every ``--parts-of`` photos
            (``--fit-part i/n``); done file ``fits/part_<i>of<n>.done``
``calib``   one unit per heliostat x dataset: the clean reference (arm off), or the five arms
            of one blocked dataset; done file ``<dataset>/unit_done.json``. Needs that
            heliostat's fits (the flag limit uses all its clean scores) and ``sun_shared.json``.

Units are ordered longest first (blocked datasets before clean, heliostats with more photos
first), so the long ones do not end up alone in the last tasks.

Usage (from ``src/``; ``--for-daic`` writes the DAIC umbrella paths, wherever it runs)::

    python slurm/simulated_tasks.py --stage fits --photos-per-part 40 --for-daic --out slurm/tasks/sim_fits.tsv
    python slurm/simulated_tasks.py --stage calib --for-daic --out slurm/tasks/sim_calib.tsv
    python slurm/simulated_tasks.py --stage calib --ids BA72 --tag smoke --extra "--smoke-test" --out ...
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402

DATASET_ORDER = ("worst", "p90", "p70", "p50", "p30", "p10", "clean")


def _ids(data_root: pathlib.Path) -> list[str]:
    return sorted(d.name for d in data_root.iterdir() if (d / "plan.json").exists())


def _n_photos(hdir: pathlib.Path) -> int:
    pool = hdir / "pool"
    n = sum(1 for split in ("train", "val", "test") for _ in (pool / "clean" / split).iterdir())
    return n + sum(1 for src in ("rand", "worst") if (pool / src).exists() for _ in (pool / src).iterdir())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--stage", choices=("curves", "fits", "calib"), required=True)
    parser.add_argument("--ids", nargs="*", default=None, help="default: every generated heliostat")
    parser.add_argument("--tag", default="")
    parser.add_argument("--photos-per-part", type=int, default=40, help="fits: photos per unit")
    parser.add_argument("--extra", default="", help="more arguments for run_simulated.py")
    parser.add_argument("--for-daic", action="store_true", help="done files under the DAIC umbrella")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    data_root = paths.SIMULATED_DATA_DIR / args.tag if args.tag else paths.SIMULATED_DATA_DIR
    out_root = (paths.DAIC_UMBRELLA / "outputs" / "simulated") if args.for_daic else paths.SIMULATED_OUTPUT_DIR
    if args.tag:
        out_root = out_root / args.tag
    ids = args.ids or _ids(data_root)
    sizes = {hid: _n_photos(data_root / hid) for hid in ids}
    tag = f" --tag {args.tag}" if args.tag else ""
    extra = f" {args.extra}" if args.extra else ""
    units = []  # (sort key, line)
    for hid in ids:
        run = f"python run_simulated.py {hid}{tag}"
        if args.stage == "curves":
            units.append(((-sizes[hid],), f"{hid}_curves\t{out_root / hid / 'pass1_done.json'}\t"
                                          f"{run} --steps curves{extra}"))
        elif args.stage == "fits":
            n = max(1, math.ceil(sizes[hid] / args.photos_per_part))
            for i in range(n):
                units.append(((-sizes[hid], i), f"{hid}_fit{i}of{n}\t{out_root / hid / 'fits' / f'part_{i}of{n}.done'}\t"
                                                f"{run} --steps fit --fit-part {i}/{n}{extra}"))
        else:
            plan = json.loads((data_root / hid / "plan.json").read_text())
            for name in plan["datasets"]:
                units.append(((DATASET_ORDER.index(name), -sizes[hid]),
                              f"{hid}_{name}\t{out_root / hid / name / 'unit_done.json'}\t"
                              f"{run} --steps calibrate --datasets {name}{extra}"))
    units.sort(key=lambda u: u[0])
    lines = [f"# simulated {args.stage}, {len(ids)} heliostats, {len(units)} units"] + [u[1] for u in units]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(units)} units from {len(ids)} heliostats -> {args.out}")


if __name__ == "__main__":
    main()
