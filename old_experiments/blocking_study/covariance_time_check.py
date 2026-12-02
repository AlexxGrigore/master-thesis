"""Is the real off-diagonal scatter a slow drift or per-photo? Pairs of a heliostat's unblocked photos by time apart.

If photos close in time agree far better than random pairs, the scatter drifts slowly and a reference from nearby
photos can remove it; if not, no reference or spot model built from other photos can.
Output: new_outputs/realdata_controls/core_edge/covariance/RESULTS_time.md
"""

from __future__ import annotations

import csv
import datetime as dt
import json

import numpy as np

import covariance_pattern as cp
import injected_real_check as ic

BINS = ((0, 1, "under 1 h"), (1, 24, "1-24 h"), (24, 24 * 7, "1-7 days"), (24 * 7, 24 * 60, "1 week - 2 months"), (24 * 60, 1e9, "over 2 months"))
BENCH = ic.ROOT / "datasets" / "paint" / "benchmark_split-balanced_train-50_validation-20"
SUN_BINS = ((3, "sun < 3 deg apart"), (10, "3-10 deg"), (30, "10-30 deg"), (181, "over 30 deg"))
PARTS = {"long axis": 0, "short axis": 1, "off-diagonal": 2}


def times(hid: str, ids: dict, when: dict) -> dict:
    """(elevation, azimuth) rounded -> photo time, from the benchmark's calibration records."""
    out = {}
    for s in ("train", "validation", "test"):
        for i in ids.get(hid, []):
            f = BENCH / "calibration_properties" / s / f"{i}-calibration-properties.json"
            if f.exists():
                c = json.loads(f.read_text())
                out[(round(c["sun_elevation"], 3), round(180 - c["sun_azimuth"], 2))] = when[i]  # file azimuth: 180 - ours
    return out


def main() -> None:
    ids: dict[str, list[str]] = {}
    for r in csv.DictReader(open(ic.ROOT / "datasets" / "paint" / "splits" / "benchmark_split-balanced_train-50_validation-20.csv")):
        ids.setdefault(r["HeliostatId"], []).append(r["Id"])
    want = {i for v in ids.values() for i in v}
    when = {r["Id"]: dt.datetime.fromisoformat(r["DateTime"].replace("Z", "+00:00"))
            for r in csv.DictReader(open(ic.ROOT / "datasets" / "paint" / "metadata" / "calibration_metadata_all_heliostats.csv")) if r["Id"] in want}
    pairs = {n: {b[2]: [] for b in BINS} for n in PARTS}
    counts, matched = {b[2]: 0 for b in BINS}, 0
    cross: dict[tuple[str, str], list[float]] = {}
    who: dict[str, dict[str, int]] = {}
    signed: dict[str, list[float]] = {}
    for h in ic.CONTROLS:
        rec = json.loads((ic.ROOT / "new_outputs" / "realdata_controls" / f"{h}.json").read_text())
        tm = times(h, ids, when)
        T, D, S = [], [], []
        for f in ("train", "test", "val"):
            group = ic.load_group(h, "real_photos", f, None)
            rows = [x for x in rec if ic.FOLDER[x["split"]] == f]
            for p, x in zip(group, rows):
                if h in ic.FAR and x["max_possible_pct"] >= 4:
                    continue
                t = tm.get((round(x["sun_elevation_deg"], 3), round(x["sun_azimuth_deg"], 2)))
                if t is not None:
                    T.append(t.timestamp() / 3600)
                    D.append(cp.frame(p)["d"])
                    a, e = np.radians(x["sun_azimuth_deg"]), np.radians(x["sun_elevation_deg"])
                    S.append([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
        matched += len(T)
        T, D, S = np.array(T), np.array(D), np.array(S)
        for i in range(len(T)):
            for j in range(i + 1, len(T)):
                gap = abs(T[i] - T[j])
                ang = np.degrees(np.arccos(np.clip(S[i] @ S[j], -1, 1)))
                when_key = "same hour" if gap < 1 else "same day" if gap < 24 else "other day"
                sun_key = next(n for lim, n in SUN_BINS if ang < lim)
                cross.setdefault((when_key, sun_key), []).append(abs(D[i, 2] - D[j, 2]))
                signed.setdefault(when_key, []).append(D[i, 2] - D[j, 2])
                who.setdefault(when_key, {}).setdefault(h, 0)
                who[when_key][h] += 1
                for lo, hi, name in BINS:
                    if lo <= gap < hi:
                        counts[name] += 1
                        for n, c in PARTS.items():
                            pairs[n][name].append(abs(D[i, c] - D[j, c]))
    L = ["# Do real photos close in time scatter alike?", "", f"{matched} real unblocked photos matched to their time. "
         "Median absolute difference between two photos of the same heliostat. Blocking signal on BA72: 0.036 off-diagonal.", "",
         "| time apart | pairs | long axis | short axis | off-diagonal |", "|---|---|---|---|---|"]
    for _, _, name in BINS:
        vals = [f"{np.median(pairs[n][name]):.3f}" if pairs[n][name] else "-" for n in PARTS]
        L.append(f"| {name} | {counts[name]} | " + " | ".join(vals) + " |")
    L += ["", "## Time or sun position? Off-diagonal, median absolute difference (pairs)", "",
          "| when | " + " | ".join(n for _, n in SUN_BINS) + " |", "|---|" + "---|" * len(SUN_BINS)]
    for w in ("same hour", "same day", "other day"):
        L.append(f"| {w} | " + " | ".join(f"{np.median(cross[(w, n)]):.3f} ({len(cross[(w, n)])})" if (w, n) in cross else "-"
                                          for _, n in SUN_BINS) + " |")
    L += ["", f"Same-hour pairs per heliostat: {who['same hour']}"]
    np.savez(cp.OUT / "pair_differences.npz", **{k.replace(" ", "_"): np.array(v) for k, v in signed.items()})
    (cp.OUT / "RESULTS_time.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
