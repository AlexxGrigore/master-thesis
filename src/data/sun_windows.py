"""Sun windows: photos taken within 30 minutes of each other share one sun-width estimate.

Every benchmark photo of the study heliostats (all splits) is put in a window. Windows do not
overlap: a window starts at the earliest photo not yet assigned and takes every photo up to 30
minutes after it, whatever the number of photos or heliostats (the rule of the
sun-estimation study, without its minimum sizes). A window of one photo just gets that photo's
own width.

The same table drives the simulated sun. Each window gets a start width drawn uniformly from
3-4 mrad and a random direction; a photo's true simulated width drifts linearly from the
start width by 0.1 mrad per 10 minutes in that direction. The start is drawn so the full
30-minute drift (0.3 mrad) stays inside 3-4 mrad: 3.0-3.7 when drifting up, 3.3-4.0 when down. So photos of a
window share nearly, not exactly, one sun (at most 0.3 mrad apart).

Output ``config.SUN_WINDOWS_FILE`` (JSON)::

    photos:  {photo id: {heliostat, split, index, window, minutes, sim_sun_mrad}}
             index = position within the heliostat's split (the order the loaders use)
    windows: {window id: {start_utc, n_photos, n_heliostats, start_mrad, direction}}

Timestamps come from the PAINT metadata CSV (``python -m data.download metadata``). Build the
table once and keep the file next to the datasets.

Usage (from ``src/``)::  python -m data.sun_windows
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402

MAX_SPAN_S = 30 * 60
SIM_RANGE_MRAD = (3.0, 4.0)
DRIFT_MRAD_PER_MIN = 0.01  # 0.1 mrad per 10 minutes
SEED = 20261111
METADATA_CSV = paths.PAINT_DIR / "metadata" / "calibration_metadata_all_heliostats.csv"
SPLITS = ("train", "validation", "test")


def photo_ids() -> list[dict]:
    """Every study photo with its heliostat, split and index in the loaders' order."""
    from blocking_study.world import _mapping
    from data.heliostats import study_heliostats

    rows = []
    for hid in study_heliostats():
        for split in SPLITS:
            cal_paths = _mapping(split)[hid][0]
            for k, p in enumerate(cal_paths):
                rows.append({"id": pathlib.Path(p).name.split("-")[0], "heliostat": hid, "split": split, "index": k})
    return rows


def build() -> dict:
    rows = photo_ids()
    want = {r["id"] for r in rows}
    times = {}
    with open(METADATA_CSV, newline="") as fh:
        for meta in csv.DictReader(fh):
            if meta["Id"] in want:
                times[meta["Id"]] = datetime.fromisoformat(meta["DateTime"]).timestamp()
    missing = want - set(times)
    if missing:
        raise RuntimeError(f"{len(missing)} photos without a timestamp, e.g. {sorted(missing)[:5]}")
    rows.sort(key=lambda r: (times[r["id"]], r["id"]))
    rng = np.random.default_rng(SEED)
    photos, windows, start = {}, {}, None
    for r in rows:
        t = times[r["id"]]
        if start is None or t - start > MAX_SPAN_S:
            start = t
            wid = f"W{len(windows):05d}"
            # start so the whole 30-minute drift stays inside the range (no clipping)
            direction = int(rng.choice((-1, 1)))
            lo, hi = SIM_RANGE_MRAD
            span = DRIFT_MRAD_PER_MIN * MAX_SPAN_S / 60
            start_mrad = float(rng.uniform(lo, hi - span) if direction > 0 else rng.uniform(lo + span, hi))
            windows[wid] = {"start_utc": datetime.utcfromtimestamp(t).isoformat(), "n_photos": 0, "heliostats": set(),
                            "start_mrad": start_mrad, "direction": direction}
        w = windows[wid]
        minutes = (t - start) / 60.0
        sun = w["start_mrad"] + w["direction"] * DRIFT_MRAD_PER_MIN * minutes
        photos[r["id"]] = {**{k: r[k] for k in ("heliostat", "split", "index")}, "window": wid,
                           "minutes": round(minutes, 3), "sim_sun_mrad": float(sun)}
        w["n_photos"] += 1
        w["heliostats"].add(r["heliostat"])
    for w in windows.values():
        w["n_heliostats"] = len(w.pop("heliostats"))
    return {"rules": {"max_span_min": MAX_SPAN_S / 60, "sim_range_mrad": SIM_RANGE_MRAD,
                      "drift_mrad_per_min": DRIFT_MRAD_PER_MIN, "seed": SEED,
                      "anchored": "window starts at the earliest unassigned photo"},
            "photos": photos, "windows": windows}


def lookup(hid: str) -> dict[tuple[str, int], dict]:
    """(split, index) -> photo record of one heliostat, from the stored table."""
    table = json.loads(paths.SUN_WINDOWS_FILE.read_text())
    return {(p["split"], p["index"]): {"id": pid, **p} for pid, p in table["photos"].items() if p["heliostat"] == hid}


def main() -> None:
    table = build()
    paths.SUN_WINDOWS_FILE.parent.mkdir(parents=True, exist_ok=True)
    paths.SUN_WINDOWS_FILE.write_text(json.dumps(table))
    w = table["windows"].values()
    n = np.array([x["n_photos"] for x in w])
    nh = np.array([x["n_heliostats"] for x in w])
    print(f"{len(table['photos'])} photos in {len(n)} windows -> {paths.SUN_WINDOWS_FILE}")
    print(f"photos per window: median {np.median(n):.0f}, single-photo windows {int((n == 1).sum())} "
          f"({(n == 1).sum() / len(n):.0%} of windows, {(n == 1).sum() / n.sum():.1%} of photos)")
    print(f"heliostats per window: median {np.median(nh):.0f}; photos in windows with >= 7 heliostats: "
          f"{n[nh >= 7].sum() / n.sum():.0%}")


if __name__ == "__main__":
    main()
