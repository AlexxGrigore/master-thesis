"""Write the task file of real Run C (``run_real.py``), for ``run_pack.py`` / ``pack_array.sh``.

Stages
------
``all``    one unit per heliostat: fit every train photo, then calibrate (done: ``run_meta.json``)
``fits``   one unit per heliostat part (``--fit-part i/n``, ``--parts`` per heliostat)
``calib``  one unit per heliostat: calibrate only (needs all its fits)

Heliostats: ``slurm/heliostats.txt`` (the 372 of Runs A and B) unless ``--ids``.

Usage (from ``src/``)::

    python slurm/real_tasks.py --stage all --for-daic --out slurm/tasks/real_c.tsv
    python slurm/real_tasks.py --stage fits --parts 2 --for-daic --out slurm/tasks/real_c_fits.tsv
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--stage", choices=("all", "fits", "calib"), required=True)
    parser.add_argument("--ids", nargs="*", default=None)
    parser.add_argument("--parts", type=int, default=2, help="fits: parts per heliostat")
    parser.add_argument("--extra", default="", help="more arguments for run_real.py")
    parser.add_argument("--for-daic", action="store_true", help="done files under the DAIC umbrella")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    ids = args.ids or [line.strip() for line in (pathlib.Path(__file__).parent / "heliostats.txt").read_text()
                       .splitlines() if line.strip()]
    root = (paths.DAIC_UMBRELLA / "outputs") if args.for_daic else paths.OUTPUT_ROOT
    exp = "blocking_calibration" + ("_smoke" if args.smoke_test else "")
    extra = (" --smoke-test" if args.smoke_test else "") + (f" {args.extra}" if args.extra else "")
    lines = [f"# real Run C, stage {args.stage}, {len(ids)} heliostats"]
    for hid in ids:
        out = root / exp / "score_tilts" / hid
        run = f"python run_real.py {hid} --no-plots"
        if args.stage == "all":
            lines.append(f"{hid}_c\t{out / 'run_meta.json'}\t{run}{extra}")
        elif args.stage == "calib":
            lines.append(f"{hid}_calib\t{out / 'run_meta.json'}\t{run} --steps calibrate{extra}")
        else:
            for i in range(args.parts):
                lines.append(f"{hid}_fit{i}of{args.parts}\t{out / 'fits' / f'part_{i}of{args.parts}.done'}\t"
                             f"{run} --steps fit --fit-part {i}/{args.parts}{extra}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} units -> {args.out}")


if __name__ == "__main__":
    main()
