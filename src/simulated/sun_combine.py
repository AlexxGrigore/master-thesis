"""Field-wide step between the two passes: one shared sun width per 30-minute window.

Reads every heliostat's pass-1 sun curves (``<out>/<id>/curves/<source>.json``) and, for each
window, finds the width that best fits all its photos together
(``blocking_study.score.shared_width``, the sun-study rule).

The width is computed per photo SOURCE, because the datasets differ in which photos are
blocked:

``clean``  every photo of the window as rendered unblocked (used by the clean dataset and
           by every unblocked photo)
``rand``   blocked photos in their random-tilt version, the others clean (used by p10..p90)
``worst``  blocked photos at maximum blocking, the others clean (used by the worst case)

Writes ``<out>/sun_shared.json`` = {source: {window: width}} and a short accuracy report
(shared width vs the window's mean true width, next to the per-photo estimates).

Usage (from ``src/``)::  python -m simulated.sun_combine [--tag TAG]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402

SOURCES = ("clean", "rand", "worst")


def combine(heliostat_dirs: list[pathlib.Path]) -> dict:
    """{source: {window: shared width}} from the curves under the given heliostat folders."""
    from blocking_study.score import shared_width

    by_window: dict[str, dict[str, dict]] = defaultdict(dict)  # window -> photo key -> {source: curve}
    for d in heliostat_dirs:
        for src in SOURCES:
            f = d / "curves" / f"{src}.json"
            if not f.exists():
                continue
            for key, c in json.loads(f.read_text()).items():
                by_window[c["window"]].setdefault(f"{d.name}/{key}", {})[src] = c
    out = {src: {} for src in SOURCES}
    for wid, photos in by_window.items():
        for src in SOURCES:
            curves = [p.get(src) or p["clean"] for p in photos.values() if (p.get(src) or p.get("clean"))]
            out[src][wid] = shared_width(curves)
    for src in SOURCES:  # a window whose photos are all empty (spot off the target): field median
        ok = [v for v in out[src].values() if np.isfinite(v)]
        for wid, v in out[src].items():
            if not np.isfinite(v):
                out[src][wid] = round(float(np.median(ok)), 3)
    return out


def report(shared: dict, heliostat_dirs: list[pathlib.Path]) -> str:
    err_shared, err_photo = defaultdict(list), defaultdict(list)
    truth: dict[str, list[float]] = defaultdict(list)
    rows = []
    for d in heliostat_dirs:
        for src in SOURCES:
            f = d / "curves" / f"{src}.json"
            if f.exists():
                rows += [(src, c) for c in json.loads(f.read_text()).values()]
    for _, c in rows:
        truth[c["window"]].append(c["true_sun_mrad"])
    for src, c in rows:
        if not c["photo_var"] > 0:  # empty photo: no width information (skipped by shared_width too)
            continue
        err_shared[src].append(abs(shared[src][c["window"]] - c["true_sun_mrad"]))
        err_photo[src].append(abs(c["sun_estimate_mrad"] - c["true_sun_mrad"]))
    lines = ["| photos | n | shared width error, median / 90th pct (mrad) | per-photo error, median / 90th pct |",
             "|---|---:|---:|---:|"]
    for src in SOURCES:
        if err_shared[src]:
            a, b = np.array(err_shared[src]), np.array(err_photo[src])
            lines.append(f"| {src} | {len(a)} | {np.median(a):.3f} / {np.quantile(a, .9):.3f} | "
                         f"{np.median(b):.3f} / {np.quantile(b, .9):.3f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    root = paths.SIMULATED_OUTPUT_DIR / args.tag if args.tag else paths.SIMULATED_OUTPUT_DIR
    dirs = sorted(p.parent for p in root.glob("*/pass1_done.json"))
    if not dirs:
        sys.exit(f"no finished pass 1 under {root}")
    shared = combine(dirs)
    (root / "sun_shared.json").write_text(json.dumps(shared))
    text = f"# Shared sun widths: {len(dirs)} heliostats, {len(shared['clean'])} windows\n\n" + report(shared, dirs)
    (root / "sun_shared.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
