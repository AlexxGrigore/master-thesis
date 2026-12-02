"""Task file (run_pack.py) for the detection test on the 30 heliostats (2026-11-23).

Rows of the figure: simulated unblocked, simulated blocked, real, real + worst shadow
(photo's own sun width, 1 px blur). Penalised score d_u - 2 d_b on covm3, computed offline from
the stored features. Units per heliostat (each about 40-45 photos):

    <hid>_worst      inject the worst shadow into the real photos, then fit them
    <hid>_real       fit the plain real photos
    <hid>_blk<i>     fit simulated blocked photos, part i of 2
    <hid>_cln<i>     fit simulated unblocked photos, part i of 2 (also sets the flag limit)

Done file: ``<output>/<hid>/<unit>.done``. Longest units first.

Usage (from src/): python slurm/det30_tasks.py [--ids BA72] --out slurm/tasks/det30.tsv
"""

from __future__ import annotations

import argparse
import pathlib

UMB = "/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/outputs/score_variants_det30"
ENV = "THESIS_ENV=daic SV_NAME=score_variants_det30 SV_SMOOTH=1 SV_PHOTO_SUN=1 SV_THREADS=1"
SV = f"{ENV} python blocking_study/score_variants.py"
# the 30 heliostats of the simulated calibration results (33 most blocked minus AM38, AX39, BF39)
HIDS = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 BA73 "
        "BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split()


def units(hid: str) -> list[tuple[str, str]]:
    return [
        ("worst", f"{SV} inject {hid} --worst && {SV} fit {hid} real_worst"),
        ("real", f"{SV} fit {hid} real"),
        *[(f"blk{i}", f"{SV} fit {hid} sim_blocked --part {i}/2") for i in range(2)],
        *[(f"cln{i}", f"{SV} fit {hid} sim_clean --part {i}/2") for i in range(2)],
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=list(HIDS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = ["# detection test, 30 heliostats: worst-shadow inject+fit, real, sim blocked x2, sim clean x2"]
    order = ("worst", "real", "blk0", "blk1", "cln0", "cln1")  # longest first across heliostats
    for name in order:
        for hid in a.ids:
            cmd = dict(units(hid))[name]
            done = f"{UMB}/{hid}/{name}.done"
            lines.append(f"det30_{hid}_{name}\t{done}\t{cmd} && mkdir -p {UMB}/{hid} && touch {done}")
    pathlib.Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} units -> {a.out}")


if __name__ == "__main__":
    main()
