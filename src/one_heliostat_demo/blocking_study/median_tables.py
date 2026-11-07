"""Median accuracy over the heliostats, per scenario and loss, simulated and real.

The mean companion is `MEAN_TABLES.md`. Median and mean disagree for the contour loss, whose
errors are heavy-tailed (one bad heliostat per condition), so both are worth having side by side.

Usage
-----
    python median_tables.py            # -> new_outputs/kr_realdata_loss_study/MEDIAN_TABLES.md
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
SYN = ROOT / "new_outputs" / "kr_loss_study" / "true_axis_results.json"
REAL = ROOT / "new_outputs" / "kr_realdata_loss_study" / "raw_results.json"
OUT = ROOT / "new_outputs" / "kr_realdata_loss_study" / "MEDIAN_TABLES.md"

LOSSES = ("focal_spot", "contour", "pixel", "projection")
HEAD = "| scenario | n | no image loss | centroid | contour | pixel | projection |\n|---|---|---|---|---|---|---|"

SYN_CASES = {
    "M0": "correct model (data has blocking, model has it)",
    "M1": "ideal mirrors assumed",
    "M2": "measured mirrors, blocking ignored",
    "M3": "no blocking anywhere",
    "M4": "ideal mirrors, no blocking anywhere",
}
REAL_CASES = {
    "R0": "ideal mirrors assumed",
    "R1": "measured mirrors, neighbours ignored",
    "R2": "measured mirrors and blocking",
}


def row(label: str, s1: list[float], per_loss: dict[str, list[float]]) -> str:
    med = {l: float(np.median(v)) for l, v in per_loss.items()}
    best = min(med, key=med.get)
    cells = [f"**{med[l]:.2f}**" if l == best else f"{med[l]:.2f}" for l in LOSSES]
    return f"| {label} | {len(s1)} | {np.median(s1):.2f} | " + " | ".join(cells) + " |"


def table(title: str, note: str, cases: dict, data: dict) -> str:
    lines = [f"### {title}", "", note, "", HEAD]
    for code, label in cases.items():
        d = data.get(code)
        if not d:
            continue
        hels = sorted(set.intersection(*(set(d[l]) for l in LOSSES)))
        s1 = [d["_stage1"][h] for h in hels]
        lines.append(row(label, s1, {l: [d[l][h] for h in hels] for l in LOSSES}))
    return "\n".join(lines) + "\n"


def synthetic(key: str, s1key: str) -> dict:
    out: dict = {}
    for r in json.loads(SYN.read_text()):
        c = out.setdefault(r["condition"], {"_stage1": {}})
        c.setdefault(r["loss"], {})[r["heliostat"]] = r[key]
        c["_stage1"][r["heliostat"]] = r[s1key]
    return out


def real(key: str) -> dict:
    out: dict = {}
    for r in json.loads(REAL.read_text()):
        if not r.get("after_stage2"):
            continue
        c = out.setdefault(r["condition"], {"_stage1": {}})
        c.setdefault(r["loss"], {})[r["heliostat"]] = r["after_stage2"][key]
        c["_stage1"][r["heliostat"]] = r["after_stage1"][key]
    return out


def main() -> None:
    parts = [
        "# Median accuracy over the heliostats, per scenario and loss (2026-09-21)",
        "",
        "Medians. The mean companion is `MEAN_TABLES.md`; the two disagree for the contour loss, "
        "whose per-heliostat errors are heavy-tailed, so the median flatters it. Generated from "
        "`../kr_loss_study/true_axis_results.json` and this study's run summaries by "
        "`src/one_heliostat_demo/blocking_study/median_tables.py`.",
        "",
        "**Simulated and real errors are different quantities**: simulated is measured against the "
        "known true axis, real against the measured spot.",
        "",
        table("Simulated: median error against the TRUE reflection axis [mrad]",
              "Median over the 10 heliostats of each run's median over its test samples.",
              SYN_CASES, synthetic("axis_dir_mrad", "s1_axis_dir_mrad")),
        table("Simulated: median ray-traced spot error against the measured centroid [mrad]",
              "The metric the pipeline itself reports, shown for comparability with the real table.",
              SYN_CASES, synthetic("centroid_mrad", "s1_centroid_mrad")),
        table("Real: median pointing error against the measured spot [mrad]",
              "Direction error: beam reflected at the recorded motors vs the direction to the "
              "observed centroid. R2 has no AE32, whose measured blocker set is empty.",
              REAL_CASES, real("direction_mrad_median")),
        table("Real: median ray-traced spot error against the measured centroid [mrad]",
              "The rendered spot compared with the measured one.",
              REAL_CASES, real("centroid_mrad_median")),
    ]
    OUT.write_text("\n".join(parts))
    print("wrote", OUT)
    print("\n".join(parts[6:]))


if __name__ == "__main__":
    main()
