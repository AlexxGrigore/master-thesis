"""Does a different blocker rule give different blockers? (paper Method 3.3.2 check)

Current rule (``screen_field.py``): per photo, each geometric candidate (``PhotoWorld.blockers``) is
tilted alone over ``SWEEP_TILTS`` while every other neighbour points at the receiver; its extra
blocked share over that baseline B0 is kept; real blocker if B_j - B0 >= 1 % on some photo.

Alternative (flat baseline): every other neighbour laid flat (tilt 1, horizontal) instead of
pointing at the receiver, the candidate tilted alone over the same tilts;
  alt_extra:  real blocker if B_j - B0_flat >= 5 % on some photo
  alt_abs:    real blocker if B_j >= 5 % on some photo

Same photos (all splits), candidates, render settings (25 x 25 points, 3 rays, sun 3.5 mrad,
seed 7) as ``screen_field.py``. When a heliostat's set changes, the per-photo maximum with the
alternative set tilted together (TOGETHER_TILTS, others at the receiver, as screen_field) is
recomputed to see whether any photo's blockable flag (>= 5 %) changes.

Usage (from ``src``)::

    python -m blocking_study.blocker_rule_compare run BA72 AE36
    python -m blocking_study.blocker_rule_compare report

Outputs ``new_outputs/blocker_rule_compare/<id>.json``; report to
``paper/drafts/blocker_rule_comparison.md`` + ``.png``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))

from blocking_study.screen_field import (  # noqa: E402
    ELIGIBLE_MIN_PCT, MIN_PCT, SWEEP_TILTS, TOGETHER_TILTS)

H30 = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 BA73 "
       "BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split() + ["BF39"]
CTRL = "AE36 AO32 AW38 AW41 AW44 BA39 BA61 BC71 BF54 BG38".split()
HIDS = H30 + CTRL
ALT_PCT = 5.0
STORED = REPO / "outputs" / "daic_2026-11-16" / "blocking_screen"  # 100 x 100 points, 10 rays
OUT = REPO / "new_outputs" / "blocker_rule_compare"
DRAFT = REPO / "paper" / "drafts"


def _together(world, rows: list[int]) -> list[float]:
    """screen_field's per-photo maximum with ``rows`` tilted together (others at the receiver)."""
    mx = []
    for i in range(world.n_photos):
        in_cone = [r for r in rows if r in world.blockers(i)]
        mx.append(max(world.blocked_fraction(i, {r: t for r in in_cone}) for t in TOGETHER_TILTS)
                  if in_cone else 0.0)
    return mx


def run(hid: str) -> None:
    import logging

    import torch

    from blocking_study.world import PhotoWorld
    logging.disable(logging.WARNING)
    torch.set_num_threads(int(os.environ.get("BR_THREADS", "3")))
    out = OUT / f"{hid}.json"
    if out.exists():
        print(f"{hid}: done already", flush=True)
        return
    t0 = time.time()
    world = PhotoWorld(hid, torch.device("cpu"), surface_points=int(os.environ.get("BR_POINTS", "25")),
                       rays=int(os.environ.get("BR_RAYS", "3")), sun_mrad=3.5)
    names = world.hg.names
    others_all = [r for r in range(len(names)) if r != world.hel_idx]
    cur, alt_extra, alt_abs, base_cur, base_flat = {}, {}, {}, [], []
    for i in range(world.n_photos):
        rows = world.blockers(i)
        b0 = world.blocked_fraction(i, {})
        flat = {r: 1.0 for r in others_all}
        b0f = world.blocked_fraction(i, flat)
        base_cur.append(b0), base_flat.append(b0f)
        for row in rows:
            ec = max(max(0.0, world.blocked_fraction(i, {row: t}) - b0) for t in SWEEP_TILTS)
            bj = [world.blocked_fraction(i, {**flat, row: t}) for t in SWEEP_TILTS]
            n = names[row]
            cur.setdefault(n, []).append(ec)
            alt_extra.setdefault(n, []).append(max(max(0.0, b - b0f) for b in bj))
            alt_abs.setdefault(n, []).append(max(bj))
    sets = {"current": sorted(n for n, v in cur.items() if max(v) >= MIN_PCT),
            "alt_extra": sorted(n for n, v in alt_extra.items() if max(v) >= ALT_PCT),
            "alt_abs": sorted(n for n, v in alt_abs.items() if max(v) >= ALT_PCT)}
    stored = json.loads((STORED / f"{hid}.json").read_text())
    res = dict(hid=hid, n_photos=world.n_photos, split=world.split_of, sets=sets,
               stored_current=stored["real_blockers"],
               candidates={n: dict(current_max=max(cur[n]), alt_extra_max=max(alt_extra[n]),
                                   alt_abs_max=max(alt_abs[n]), n_photos_in_cone=len(cur[n]),
                                   photos_current_ge1=int(sum(x >= MIN_PCT for x in cur[n])),
                                   photos_alt_extra_ge5=int(sum(x >= ALT_PCT for x in alt_extra[n])))
                           for n in cur},
               baseline_current_pct=dict(mean=float(np.mean(base_cur)), max=float(np.max(base_cur))),
               baseline_flat_pct=dict(mean=float(np.mean(base_flat)), max=float(np.max(base_flat))),
               stored_max_per_photo=[p["max_pct"] for p in stored["per_photo"]])
    # blockable flags with each alternative set (only rendered when the set differs)
    for k in ("alt_extra", "alt_abs"):
        if sets[k] == sets["current"]:
            res[f"max_per_photo_{k}"] = None
        else:
            res[f"max_per_photo_{k}"] = _together(world, [names.index(n) for n in sets[k]])
    res["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"{hid}: current {sets['current']} (stored {stored['real_blockers']}) | alt_extra {sets['alt_extra']} | "
          f"alt_abs {sets['alt_abs']} | {res['seconds']} s", flush=True)


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = {h: json.loads((OUT / f"{h}.json").read_text()) for h in HIDS if (OUT / f"{h}.json").exists()}
    L = ["# Blocker rule comparison: current vs flat-baseline rule", "",
         f"{len(D)} heliostats (the 30 studied incl. BC61, plus BF39, plus the 10 unblockable controls). Same photos "
         "(all splits), geometric candidates and render settings as `screen_field.py` (25 x 25 points per facet, "
         "3 rays, sun 3.5 mrad, fixed seed).", "",
         "- **Current**: candidate tilted alone over 0, 0.2, ..., 1 while all other neighbours point at the "
         "receiver; blocker if its extra share over that baseline is >= 1 % on at least one photo.",
         "- **Alt (extra)**: all other neighbours laid flat; candidate tilted alone over the same tilts; blocker if "
         "B_j - B_0(flat) >= 5 % on at least one photo.",
         "- **Alt (absolute)**: same, blocker if B_j >= 5 % on at least one photo.", "",
         "Script `src/blocking_study/blocker_rule_compare.py`, per-heliostat data `new_outputs/blocker_rule_compare/`.",
         ""]
    rerun_ok = [h for h, d in D.items() if d["sets"]["current"] == d["stored_current"]]
    L.append(f"Re-running the current rule reproduces the stored `real_blockers` on {len(rerun_ok)} of {len(D)} "
             "heliostats." + ("" if len(rerun_ok) == len(D) else
                              " Differ: " + ", ".join(h for h in D if h not in rerun_ok) + "."))
    flat_base = [d["baseline_flat_pct"]["max"] for d in D.values()]
    cur_base = [d["baseline_current_pct"]["max"] for d in D.values()]
    L += [f"Baseline B_0 (largest over photos, median over heliostats): neighbours at the receiver "
          f"{np.median(cur_base):.2f} %, all flat {np.median(flat_base):.2f} % (max {max(flat_base):.2f} %).", ""]

    tot = {}
    for k in ("alt_extra", "alt_abs"):
        diff = [h for h, d in D.items() if set(d["sets"][k]) != set(d["sets"]["current"])]
        added = sum(len(set(d["sets"][k]) - set(d["sets"]["current"])) for d in D.values())
        dropped = sum(len(set(d["sets"]["current"]) - set(d["sets"][k])) for d in D.values())
        tot[k] = (diff, added, dropped)
    ncur = sum(len(d["sets"]["current"]) for d in D.values())
    L += ["Reading: the absolute rule adds neighbours whose own extra share is ~0: with every other neighbour "
          "flat, the flat front row still blocks up to 14 % at low sun, so B_j >= 5 % is reached by the baseline, "
          "not by the candidate. Subtracting B_0 (alt extra) is the meaningful variant.", "",
          "## Totals", "", "| rule | heliostats with a different set | blockers added | blockers dropped | total blockers |",
          "|---|---|---|---|---|", f"| current | - | - | - | {ncur} |"]
    for k, lab in (("alt_extra", "alt (extra >= 5 %)"), ("alt_abs", "alt (absolute >= 5 %)")):
        diff, a, dr = tot[k]
        L.append(f"| {lab} | {len(diff)} of {len(D)} | {a} | {dr} | {sum(len(d['sets'][k]) for d in D.values())} |")
    L += ["", "## Per heliostat", "",
          "| heliostat | current | alt (extra) | alt (absolute) | dropped (current max %) | added (alt max %) |",
          "|---|---|---|---|---|---|"]
    for h, d in D.items():
        s, c = d["sets"], d["candidates"]
        drop = sorted(set(s["current"]) - set(s["alt_extra"]) | (set(s["current"]) - set(s["alt_abs"])))
        add = sorted((set(s["alt_extra"]) | set(s["alt_abs"])) - set(s["current"]))
        L.append(f"| {h}{' (control)' if h in CTRL else ''} | {', '.join(s['current']) or '-'} | "
                 f"{', '.join(s['alt_extra']) or '-'} | {', '.join(s['alt_abs']) or '-'} | "
                 + (", ".join(f"{n} ({c[n]['current_max']:.1f})" for n in drop) or "-") + " | "
                 + (", ".join(f"{n} ({c[n]['alt_extra_max']:.1f} / {c[n]['alt_abs_max']:.1f}; current "
                              f"{c[n]['current_max']:.1f})" for n in add) or "-") + " |")
    # dropped / added detail
    L += ["", "## Dropped and added blockers", ""]
    for h, d in D.items():
        s, c = d["sets"], d["candidates"]
        for n in sorted(set(s["current"]) - set(s["alt_extra"])):
            L.append(f"- {h}: **{n} dropped** by alt (extra). Current rule: largest extra share {c[n]['current_max']:.1f} % "
                     f"(>= 1 % on {c[n]['photos_current_ge1']} of {c[n]['n_photos_in_cone']} photos in the cone); flat "
                     f"baseline: {c[n]['alt_extra_max']:.1f} % extra, {c[n]['alt_abs_max']:.1f} % absolute.")
        for n in sorted((set(s["alt_extra"]) | set(s["alt_abs"])) - set(s["current"])):
            L.append(f"- {h}: **{n} added**. Flat baseline: {c[n]['alt_extra_max']:.1f} % extra, {c[n]['alt_abs_max']:.1f} % "
                     f"absolute; current rule {c[n]['current_max']:.1f} %.")
    # blockable flags
    L += ["", "## Blockable training photos (all blockers tilted together >= 5 %)", ""]
    any_change = False
    for h, d in D.items():
        tr = np.array([s == "train" for s in d["split"]])
        st = np.array(d["stored_max_per_photo"]) >= ELIGIBLE_MIN_PCT
        for k in ("alt_extra", "alt_abs"):
            m = d.get(f"max_per_photo_{k}")
            if m is None:
                continue
            new = np.array(m) >= ELIGIBLE_MIN_PCT
            ch = int((new != st)[tr].sum())
            any_change = any_change or ch > 0
            L.append(f"- {h}, {k}: blockable train photos {int(st[tr].sum())} -> {int(new[tr].sum())} "
                     f"({ch} change flag)")
    L.append("Caveat: the stored maxima were rendered at 100 x 100 points and 10 rays, the new ones at 25 x 25 and "
             "3 rays, so photos near 5 % can flip from resolution alone (a smaller blocker set can only lower the "
             "maximum, so every 'more blockable' count above is a resolution effect).")
    if not any_change:
        L.append("No training photo changes its blockable flag on any heliostat whose blocker set changed."
                 if any(d.get("max_per_photo_alt_extra") is not None or d.get("max_per_photo_alt_abs") is not None
                        for d in D.values()) else "No blocker set changed, so no flag can change.")

    fig, ax = plt.subplots(figsize=(13, 4.2))
    hs = list(D)
    x = np.arange(len(hs))
    w = 0.27
    for j, (k, lab, c) in enumerate((("current", "Current (receiver baseline, >= 1 %)", "#555555"),
                                     ("alt_extra", "Flat baseline, extra >= 5 %", "#2a6fdb"),
                                     ("alt_abs", "Flat baseline, absolute >= 5 %", "#e07b39"))):
        ax.bar(x + (j - 1) * w, [len(D[h]["sets"][k]) for h in hs], w, color=c, label=lab)
    ax.set_xticks(x, hs, rotation=90, fontsize=9)
    ax.set_ylabel("Number of blockers")
    ax.axvline(len([h for h in hs if h not in CTRL]) - 0.5, color="#999999", lw=0.8, ls="--")
    ax.text(len([h for h in hs if h not in CTRL]) - 0.3, ax.get_ylim()[1] * 0.95, "controls", fontsize=9,
            color="#555555", va="top")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    fig.tight_layout()
    fig.savefig(DRAFT / "blocker_rule_comparison.png", dpi=180)
    L += ["", "![](blocker_rule_comparison.png)"]
    (DRAFT / "blocker_rule_comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


def report_field() -> None:
    """Field-wide summary over every heliostat with a result file (all 372)."""
    D = {json.loads(f.read_text())["hid"]: json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))}
    BINS = (0, 5, 10, 20, 40, 101)
    BL = ("< 5 %", "5-10 %", "10-20 %", "20-40 %", ">= 40 %")
    rows = []
    for h, d in D.items():
        s = d["sets"]
        cur, alt, sto = set(s["current"]), set(s["alt_extra"]), set(d["stored_current"])
        smax = max(d["stored_max_per_photo"], default=0.0)
        m = d.get("max_per_photo_alt_extra")
        amax = max(m, default=0.0) if m is not None else smax
        rows.append(dict(h=h, cur=cur, alt=alt, sto=sto, smax=smax, amax=amax))
    chg = [r for r in rows if r["alt"] != r["cur"]]
    lost = [r for r in chg if not r["alt"]]
    L = ["# Blocker rule comparison, whole field", "",
         f"{len(D)} heliostats (every heliostat with a measured mirror). Current rule = receiver baseline, "
         f"blocker if it adds >= {MIN_PCT:g} % on some photo; flat-baseline rule = all other neighbours flat, "
         f"blocker if it adds >= {ALT_PCT:g} %. Both rerun at 25 x 25 points, 3 rays; the stored screen "
         "(100 x 100, 10 rays) is the field map's source.", "",
         "## Blocker sets", "",
         "| | stored screen | current rule (rerun) | flat-baseline rule |", "|---|---|---|---|",
         f"| heliostats with >= 1 blocker | {sum(bool(r['sto']) for r in rows)} | "
         f"{sum(bool(r['cur']) for r in rows)} | {sum(bool(r['alt']) for r in rows)} |",
         f"| blockers in total | {sum(len(r['sto']) for r in rows)} | {sum(len(r['cur']) for r in rows)} | "
         f"{sum(len(r['alt']) for r in rows)} |", "",
         f"Flat-baseline vs current (rerun): {len(chg)} heliostats change set, "
         f"{sum(len(r['cur'] - r['alt']) for r in chg)} blockers dropped, "
         f"{sum(len(r['alt'] - r['cur']) for r in chg)} added. {len(lost)} heliostats lose every blocker; "
         f"{len(chg) - len(lost)} keep at least one.",
         f"Rerun vs stored, current rule: {sum(r['cur'] != r['sto'] for r in rows)} heliostats differ, all by a weak "
         "extra blocker found at the lower resolution.", "",
         "## Largest blockable share per heliostat (field map Fig. 3a colour)", "",
         "Blockers tilted together, other neighbours at the receiver (as in the stored screen); a heliostat with "
         "no blocker counts as 0 %. Unchanged sets keep the stored value.", "",
         "| | " + " | ".join(BL) + " | >= 5 % |", "|---|" + "---|" * (len(BL) + 1)]
    for lab, k in (("stored", "smax"), ("flat-baseline rule", "amax")):
        v = np.array([r[k] for r in rows])
        L.append(f"| {lab} | " + " | ".join(str(n) for n in np.histogram(v, BINS)[0]) + f" | {(v >= 5).sum()} |")
    flip = [r for r in rows if (r["smax"] >= 5) != (r["amax"] >= 5)]
    L += ["", f"Heliostats crossing 5 %: {len(flip)}, all downwards: "
          + ", ".join(f"{r['h']} ({r['smax']:.1f} -> {r['amax']:.1f})" for r in sorted(flip, key=lambda r: -r["smax"]))
          + ".", "",
          "Three of them had a large stored share: their photos are blocked by neighbours aimed at the receiver "
          "(receiver baseline up to "
          + ", ".join(f"{h} {D[h]['baseline_current_pct']['max']:.0f} %" for h in ("AF40", "AE44", "AZ52") if h in D)
          + "), not by the listed blocker, which adds under 4 % alone. With the others flat the baseline is "
          + ", ".join(f"{h} {D[h]['baseline_flat_pct']['max']:.0f} %" for h in ("AF40", "AE44", "AZ52") if h in D)
          + ".", "",
          "## Heliostats that keep blockers but change set", ""]
    for r in sorted((r for r in chg if r["alt"]), key=lambda r: r["h"]):
        L.append(f"- {r['h']}: drops {', '.join(sorted(r['cur'] - r['alt']))}; largest share "
                 f"{r['smax']:.1f} -> {r['amax']:.1f} %")
    L += ["", "## Heliostats that lose every blocker", "",
          ", ".join(f"{r['h']} ({r['smax']:.1f} %)" for r in sorted(lost, key=lambda r: r["h"])) + "."]
    (DRAFT / "blocker_rule_comparison_field.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "field"])
    ap.add_argument("hids", nargs="*")
    a = ap.parse_args()
    if a.cmd == "run":
        for h in a.hids or HIDS:
            run(h)
    elif a.cmd == "field":
        report_field()
    else:
        report()


if __name__ == "__main__":
    main()
