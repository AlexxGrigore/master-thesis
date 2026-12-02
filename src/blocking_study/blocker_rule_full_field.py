"""Blocker screen redone with the full Juelich field as possible neighbours.

The first screen (``blocker_rule_compare.py``) only knew the 1315 heliostats whose PAINT
properties were in the local download; 578 field heliostats with calibration data (rows AU
and AV entirely, plus gaps elsewhere) were missing, so they could never act as blockers.
Their properties are now in ``datasets/paint/heliostats``. This script reruns the same
rules on the rebuilt neighbourhood scenarios (``scenarios/neighbourhoods_full/<id>``, members
= old candidates + new box-rule candidates) for the heliostats that gained candidates, and
also stores each photo's maximum blocked share with the flat-rule blockers tilted together,
once with the other neighbours at the receiver (the old field-map convention) and once with
them flat (the paper's rule).

Usage (from ``src/``)::

    python -m blocking_study.blocker_rule_full_field run AO32 AW38
    python -m blocking_study.blocker_rule_full_field report
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))

import config as paths  # noqa: E402
from blocking_study import blocker_rule_compare as B  # noqa: E402

FULL = REPO / "new_outputs" / "blocker_rule_compare_full"
paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE = str(REPO / "scenarios" / "neighbourhoods_full" / "{heliostat_id}"
                                            / "scenario.h5")
B.OUT = FULL / "runs"


def _maxima(hid: str) -> None:
    import logging

    import torch

    from blocking_study.world import PhotoWorld
    logging.disable(logging.WARNING)
    p = B.OUT / f"{hid}.json"
    d = json.loads(p.read_text())
    if "max_alt_receiver" in d:
        return
    w = PhotoWorld(hid, torch.device("cpu"), surface_points=int(os.environ.get("BR_POINTS", "25")),
                   rays=int(os.environ.get("BR_RAYS", "3")), sun_mrad=3.5)
    names = w.hg.names
    rows = [names.index(n) for n in d["sets"]["alt_extra"]]
    others = [r for r in range(len(names)) if r != w.hel_idx]
    rec, flat = [], []
    for i in range(w.n_photos):
        cone = [r for r in rows if r in w.blockers(i)]
        if not cone:
            rec.append(0.0), flat.append(0.0)
            continue
        rec.append(max(w.blocked_fraction(i, {r: t for r in cone}) for t in B.TOGETHER_TILTS))
        base = {r: 1.0 for r in others}
        flat.append(max(w.blocked_fraction(i, {**base, **{r: t for r in cone}}) for t in B.TOGETHER_TILTS))
    d["max_alt_receiver"], d["max_alt_flat"] = rec, flat
    p.write_text(json.dumps(d, indent=1))


def _old_max(d: dict) -> float:
    m = d.get("max_per_photo_alt_extra")
    if not d["sets"]["alt_extra"]:
        return 0.0
    return max(m) if m is not None else max(d["stored_max_per_photo"], default=0.0)


def report() -> None:
    """Merge old (unchanged candidates) and new runs; write the paper draft note."""
    old = {f.stem: json.loads(f.read_text()) for f in (REPO / "new_outputs" / "blocker_rule_compare").glob("*.json")}
    new = {f.stem: json.loads(f.read_text()) for f in B.OUT.glob("*.json")}
    cand = json.loads((FULL / "candidates.json").read_text())
    rows = {}
    for h, d in old.items():
        n = new.get(h)
        rows[h] = dict(old_set=d["sets"]["alt_extra"], old_max=_old_max(d),
                       set=(n or d)["sets"]["alt_extra"],
                       max_rec=max(n["max_alt_receiver"], default=0.0) if n else _old_max(d),
                       max_flat=max(n["max_alt_flat"], default=0.0) if n else None,
                       rerun=n is not None, added_cand=cand[h]["added"])
    hs = sorted(rows)
    nb_old = sum(bool(rows[h]["old_set"]) for h in hs)
    nb_new = sum(bool(rows[h]["set"]) for h in hs)
    g5_old = sum(rows[h]["old_max"] >= B.ALT_PCT for h in hs)
    g5_new = sum(rows[h]["max_rec"] >= B.ALT_PCT for h in hs)
    gained = [h for h in hs if set(rows[h]["set"]) - set(rows[h]["old_set"])]
    newly = [h for h in hs if rows[h]["set"] and not rows[h]["old_set"]]
    free = [h for h in hs if not rows[h]["set"]]
    L = ["# Blocker screen with the full field as neighbours", "",
         "Problem: the first screen only knew the 1315 heliostats whose PAINT properties were downloaded; 578 field "
         "heliostats (rows AU and AV entirely, plus gaps in other rows) could never block. Their properties are "
         f"now downloaded (1893 heliostats in the field). {sum(r['rerun'] for r in rows.values())} of the "
         f"{len(hs)} heliostats gained candidate neighbours and were rerun with the same rules (25 x 25 points, "
         "3 rays); the others cannot change.", "",
         "Rule (paper): every other neighbour flat; a neighbour is a blocker if tilting it adds >= 5 % blocked "
         "light on some photo.", "",
         "## Field", "",
         "| | before (1315 known) | full field (1893) |", "|---|---|---|",
         f"| heliostats with >= 1 blocker | {nb_old} | {nb_new} |",
         f"| largest blockable share >= 5 % | {g5_old} | {g5_new} |",
         f"| heliostats with no blocker | {len(hs) - nb_old} | {len(free)} |", "",
         f"{len(gained)} heliostats gain a blocker; {len(newly)} of them had none before: "
         + ", ".join(f"{h} (+{', '.join(sorted(set(rows[h]['set']) - set(rows[h]['old_set'])))})" for h in newly) + ".",
         "", "Largest blockable share = blockers tilted together, other neighbours at the receiver (the field map's "
         "convention); for rerun heliostats the value with the other neighbours flat is also given.", "",
         "## Controls (the 10 used so far)", "", "| Heliostat | blockers before | blockers full field | largest share "
         "(receiver / flat) | still a control |", "|---|---|---|---|---|"]
    for h in B.CTRL:
        r = rows[h]
        mf = "-" if r["max_flat"] is None else f"{r['max_flat']:.1f}"
        L.append(f"| {h} | {', '.join(r['old_set']) or '-'} | {', '.join(r['set']) or '-'} | "
                 f"{r['max_rec']:.1f} / {mf} % | {'yes' if not r['set'] else 'no'} |")
    keep = [h for h in B.CTRL if not rows[h]["set"]]
    L += ["", f"Controls that remain: {len(keep)} ({', '.join(keep) or 'none'}).", "",
          "## The 30 studied heliostats (+ BF39)", "",
          "| Heliostat | blockers before | blockers full field | largest share before -> full (receiver) | flat |",
          "|---|---|---|---|---|"]
    for h in B.H30:
        r = rows[h]
        mf = "-" if r["max_flat"] is None else f"{r['max_flat']:.1f}"
        L.append(f"| {h} | {', '.join(r['old_set'])} | {', '.join(r['set'])} | {r['old_max']:.1f} -> "
                 f"{r['max_rec']:.1f} | {mf} |")
    L += ["", "## All heliostats with no blocker in the full field (pool for controls)", "",
          ", ".join(free) + "."]
    out = REPO / "paper" / "drafts" / "blocker_screen_full_field.md"
    out.write_text("\n".join(L) + "\n")
    json.dump(rows, open(FULL / "summary.json", "w"), indent=1)
    print("\n".join(L))


def main() -> None:
    cmd, hids = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        for h in hids:
            B.run(h)
            _maxima(h)
            print(f"{h}: maxima done", flush=True)
    elif cmd == "report":
        report()


if __name__ == "__main__":
    main()
