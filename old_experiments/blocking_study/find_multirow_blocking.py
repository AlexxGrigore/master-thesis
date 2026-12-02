"""Which heliostats still have blocking after their nearest blocking row is stowed.

The real-data study wants a mild and a severe blocking case. On most heliostats the two collapse,
because a single row of neighbours removes every blocked ray: stow it and there is nothing left,
which is the no-blocking model already in the plan. A heliostat only carries the distinction if it
has measured blockers in a SECOND row further out.

Reads the per-neighbour attribution (`realdata_blocking_prestudy.py --attribute`) and groups each
heliostat's measured blockers by FIELD ROW, which the name encodes (the letter prefix: AX, AY, BA).
Grouping by distance to the tower instead splits a row in two, because the rows are arcs and two
neighbours in the same row sit at different forward distances; that produced two false candidates.
A neighbour in the studied heliostat's own row is beside it, not in front, and is reported apart.

Usage
-----
    python find_multirow_blocking.py
"""
from __future__ import annotations

import json
import pathlib

import collections
import re

import h5py
import numpy as np

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]
NEIGHBOURHOODS = _ROOT / "scenarios" / "neighbourhoods"
ATTR = _ROOT / "new_outputs" / "realdata_blocking_prestudy" / "attribution"
OUT = ATTR.parent / "multirow_candidates.json"
BLOCKER_PCT = 1.0        # a neighbour counts as a blocker above this MEAN share of rays. A lower
                         # bar lets a lateral neighbour that removes ~0 % pose as the front row,
                         # so that stowing "the front row" would change nothing.
ROW_PCT = 2.0            # a field row counts as blocking above this share of rays


def geometry(hid: str):
    with h5py.File(NEIGHBOURHOODS / hid / "scenario.h5", "r") as f:
        pos = {k: np.array(f["heliostats"][k]["position"])[:3] for k in f["heliostats"]}
        tgt = np.array(f["target_areas_planar"]["solar_tower_juelich_lower"]["position_center"])[:3]
    return pos, tgt


def field_row(name: str) -> str:
    """The heliostat's field row, which its name encodes as the letter prefix."""
    return re.match(r"[A-Za-z]+", name).group(0)


def rows_for(hid: str) -> dict:
    attr = json.loads((ATTR / f"{hid}.json").read_text())
    real = {b: v for b, v in attr["per_blocker"].items() if v["mean_pct"] >= BLOCKER_PCT}
    pos, tgt = geometry(hid)
    p = pos[hid]
    u = (tgt - p)[:2]
    u = u / np.linalg.norm(u)
    by_row: dict[str, list] = collections.defaultdict(list)
    beside = []
    for b, v in real.items():
        if b not in pos:
            continue
        fwd = float((pos[b][:2] - p[:2]) @ u)
        entry = {"name": b, "forward_m": round(fwd, 1), **v}
        (beside if field_row(b) == field_row(hid) else by_row[field_row(b)]).append(entry)
    rows = sorted(({"row": r, "pct": sum(e["mean_pct"] for e in es),
                    "forward_m": round(float(np.mean([e["forward_m"] for e in es])), 1),
                    "members": sorted(es, key=lambda e: -e["mean_pct"])}
                   for r, es in by_row.items()), key=lambda r: r["forward_m"])
    strong = [r for r in rows if r["pct"] >= ROW_PCT]
    return {
        "heliostat": hid, "tower_m": float(np.linalg.norm((tgt - p)[:2])),
        "rows_in_front": rows, "blocking_rows": len(strong),
        "front_pct": strong[0]["pct"] if strong else 0.0,
        "behind_pct": sum(r["pct"] for r in strong[1:]),
        "beside_pct": sum(e["mean_pct"] for e in beside),
        "total_pct": sum(r["pct"] for r in rows) + sum(e["mean_pct"] for e in beside),
    }


def main() -> None:
    res = [rows_for(p.stem) for p in sorted(ATTR.glob("*.json"))]
    qualify = sorted((r for r in res if r["blocking_rows"] >= 2), key=lambda r: -r["behind_pct"])
    counts = collections.Counter(r["blocking_rows"] for r in res)
    print(f"{len(res)} heliostats measured. Field rows in front taking >= {ROW_PCT} % of the rays:")
    for k in sorted(counts):
        print(f"  {k} row(s): {counts[k]} heliostats")
    beside = np.array([r["beside_pct"] for r in res])
    print(f"same-row neighbours (beside, not in front): nonzero on {int((beside > 0).sum())}"
          f"/{len(res)}, at most {beside.max():.1f} %")
    if qualify:
        print(f"\n{'hel':6s} {'tower':>6s} {'front':>6s} {'behind':>7s}  rows")
        for r in qualify:
            detail = " || ".join(f"{row['row']}@{row['forward_m']:.0f}m {row['pct']:.0f}%"
                                 for row in r["rows_in_front"])
            print(f"{r['heliostat']:6s} {r['tower_m']:6.0f} {r['front_pct']:6.1f} "
                  f"{r['behind_pct']:7.1f}  {detail}")
    else:
        print("\nNo heliostat has a second blocking row: stowing the single row in front removes "
              "all of the blocking, everywhere in the field.")
    OUT.write_text(json.dumps({"qualify": qualify, "all": res}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
