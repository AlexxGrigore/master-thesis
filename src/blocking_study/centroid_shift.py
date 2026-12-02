"""How far does blocking move the flux centroid? Blocked vs unblocked render of the same photo.

For every simulated train photo of the 30 most-blocked heliostats plus the paper heliostats
BF39, AX39, AM38 (BA72 is in the 30) where a neighbour can block >= 5 % (pass-2 field screen):

  unblocked  render with blocking off
  blocked    the same render (same sun width, sun direction, aim, ray seeds) with the photo's
             real blockers turned to: 3 random tilt draws U(0, 1) each, and the worst tilts of the
             simulated pool (``truth/worst.json``)

Both use nominal kinematics, aim at the measured focal spot, and the photo's simulated sun width
(``truth/clean.json``). Each image is ``SEEDS`` renders with seeds shared between the pair, so the
only difference is the shadow. Shift = blocked centroid - unblocked centroid (ENU, on the target),
in mrad = metres / slant range (heliostat to aim point) x 1000; split into vertical (up) and
horizontal (in the target plane).

Usage (from ``src``)::

    python -m blocking_study.centroid_shift run BA72
    python -m blocking_study.centroid_shift report

Outputs ``new_outputs/centroid_shift/``: ``<hid>.json`` per heliostat, ``shift_by_blocking.png``,
``shift_per_heliostat.png``, ``RESULTS.md``, ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time

import numpy as np

SRC = pathlib.Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path.insert(0, str(SRC))

SUBSET_BLOCKED = ("BG56 BG60 AP37 BC60 BE59 BA73 AY72 BA72 AP61 AY57 AY55 BD34 AY68 BG65 BE29 BB72 "
                  "BB71 AP35 BC61 AP33 AP60 AY60 BC62 AY56 BC32 BA70 BA71 BA62 BA63 AZ47").split()
PAPER = ("BA72", "BF39", "AX39", "AM38")
HIDS = SUBSET_BLOCKED + [h for h in PAPER if h not in SUBSET_BLOCKED]
SIM_DATA = REPO / "datasets" / "simulated"
SCREEN = REPO / "outputs" / "daic_2026-11-16" / "blocking_screen"
OUT = REPO / "new_outputs" / "centroid_shift"
SEEDS = 4
SEED0 = 900000
N_RANDOM = 3
MIN_POSSIBLE = 5.0
MAX_MISS_M = 0.5  # unblocked centroid farther than this from the aim point = beam (partly) off the plate
REF_MRAD = 0.8  # Stage-2 pointing accuracy on simulated data (AA30 centroid 0.83 mrad)
BINS = (0, 5, 10, 20, 30, 40, 101)
BIN_NAMES = ("0-5", "5-10", "10-20", "20-30", "30-40", "> 40")


def run(hid: str) -> None:
    import logging

    import torch

    from blocking_study.world import PhotoWorld
    logging.disable(logging.INFO)
    torch.set_num_threads(int(os.environ.get("CS_THREADS", "3")))
    out_path = OUT / f"{hid}.json"
    if out_path.exists():
        print(f"{hid}: done already", flush=True)
        return
    plan = json.loads((SIM_DATA / hid / "plan.json").read_text())
    sun = {t["k"]: t["sun_mrad"] for t in json.loads((SIM_DATA / hid / "truth" / "clean.json").read_text())}
    worst = {t["k"]: t["tilts"] for t in json.loads((SIM_DATA / hid / "truth" / "worst.json").read_text())}
    screen = [p["max_pct"] for p in json.loads((SCREEN / f"{hid}.json").read_text())["per_photo"]
              if p["split"] == "train"]
    world = PhotoWorld(hid, torch.device("cpu"), surface_points=plan["surface_points"], rays=plan["rays"])
    real_rows = [world.hg.names.index(n) for n in plan["real_blockers"]]
    train = [i for i, s in enumerate(world.split_of) if s == "train"]
    rng = random.Random(f"centroid-shift-{hid}")
    rows, skipped, t0 = [], [], time.monotonic()
    for k, i in enumerate(train):
        draws = [[rng.random() for _ in real_rows] for _ in range(N_RANDOM)]  # always drawn: same RNG path
        if k >= len(screen) or screen[k] < MIN_POSSIBLE or k not in sun:
            continue
        rows_i = [r for r in real_rows if r in world.blockers(i)]
        if not rows_i:
            continue
        world.set_sun(sun[k])
        aim = world.spots[i:i + 1].view(1, 4)
        slant = float(np.linalg.norm(aim.view(-1)[:3].cpu().numpy() - world.hel_pos.numpy()))
        r0 = [world.render(i, aim=aim, seed=SEED0 + s) for s in range(SEEDS)]
        flux0 = float(np.mean([r[0].sum() for r in r0]))
        c0 = np.mean([r[2][:3].numpy() for r in r0], 0)
        miss0 = float(np.linalg.norm(c0 - aim.view(-1)[:3].cpu().numpy()))
        if flux0 <= 0 or miss0 > MAX_MISS_M:  # beam not on the plate (no valid motor positions): skip
            skipped.append(dict(k=k, flux=flux0, miss_m=miss0))
            continue
        cases = [("random", {r: d[real_rows.index(r)] for r in rows_i}) for d in draws]
        wt = {world.hg.names.index(n): float(t) for n, t in worst.get(k, {}).items()}
        wt = {r: t for r, t in wt.items() if r in rows_i}
        if wt:
            cases.append(("worst", wt))
        for kind, tilts in cases:
            surf = world.neighbour_surfaces(i, tilts, aim)
            cs, pct, fl = [], [], []
            for s in range(SEEDS):
                f, b, c, _ = world.render(i, aim=aim, seed=SEED0 + s, surfaces=surf)
                cs.append(c[:3].numpy())
                pct.append(b)
                fl.append(float(f.sum()))
            if np.mean(fl) <= 0:
                skipped.append(dict(k=k, kind=kind, flux=0.0))
                continue
            d = np.mean(cs, 0) - c0
            rows.append(dict(k=k, kind=kind, tilts={world.hg.names[r]: t for r, t in tilts.items()},
                             blocked_pct=float(np.mean(pct)), possible_pct=screen[k], slant_m=slant,
                             flux_unblocked=flux0, flux_blocked=float(np.mean(fl)), miss_unblocked_m=miss0,
                             shift_m=d.tolist(), shift_mrad=float(np.linalg.norm(d) / slant * 1e3),
                             up_mrad=float(d[2] / slant * 1e3),
                             horiz_mrad=float(np.hypot(d[0], d[1]) / slant * 1e3)))
        if not rows or rows[-1]["k"] != k:
            continue
        print(f"{hid} k={k}: {len(rows_i)} blockers, last {rows[-1]['blocked_pct']:.1f} % -> "
              f"{rows[-1]['shift_mrad']:.3f} mrad", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(hid=hid, n_blockers=len(real_rows), seconds=time.monotonic() - t0, rows=rows,
                                    skipped=skipped)))
    tmp.replace(out_path)
    print(f"{hid}: {len(rows)} pairs, {len(skipped)} skipped (beam off the plate) in {time.monotonic() - t0:.0f} s", flush=True)


def report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {h: json.loads((OUT / f"{h}.json").read_text()) for h in HIDS if (OUT / f"{h}.json").exists()}
    rows = [dict(r, hid=h) for h, d in data.items() for r in d["rows"]]
    pct = np.array([r["blocked_pct"] for r in rows])
    b = np.digitize(pct, BINS[1:-1])
    shift = np.array([r["shift_mrad"] for r in rows])
    up = np.array([r["up_mrad"] for r in rows])
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, v, ylab in ((axes[0], shift, "Centroid shift [mrad]"),
                        (axes[1], up, "Vertical shift [mrad] (+ = up)")):
        groups = [v[b == j] for j in range(len(BIN_NAMES))]
        keep = [j for j, g in enumerate(groups) if len(g)]
        ax.boxplot([groups[j] for j in keep], positions=keep, widths=0.55, whis=(5, 95), showfliers=False,
                   medianprops=dict(color="#000000", lw=2), boxprops=dict(color="#555555"),
                   whiskerprops=dict(color="#555555"), capprops=dict(color="#555555"))
        for j in keep:
            ax.scatter(j + rng.uniform(-0.22, 0.22, len(groups[j])), groups[j], s=4, color="#0072B2",
                       alpha=0.25, lw=0, zorder=0)
        ax.set_xticks(range(len(BIN_NAMES)), [f"{n} %\n(n={len(groups[j])})" for j, n in enumerate(BIN_NAMES)],
                      fontsize=8)
        ax.set_xlabel("Light blocked")
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(REF_MRAD, color="#D55E00", ls="--", lw=1.2)
    axes[0].text(len(BIN_NAMES) - 0.5, REF_MRAD, f" calibration\n accuracy {REF_MRAD} mrad", color="#D55E00",
                 fontsize=8, va="center", ha="left", clip_on=False)
    axes[1].axhline(0, color="#999999", lw=0.8)
    fig.text(0.01, 0.01, f"{len(data)} heliostats (30 most blocked + BF39, AX39, AM38), simulated train photos, "
             "blocked vs unblocked render with the same rays. Box = middle 50 %, whiskers 5-95 %.",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 0.96, 1))
    fig.savefig(OUT / "shift_by_blocking.png", dpi=180)
    plt.close(fig)

    # per heliostat: median shift per bin
    n = len(data)
    cols = 6
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(15, 2.2 * np.ceil(n / cols)), sharex=True,
                             sharey=True)
    for ax, (h, d) in zip(axes.flat, data.items()):
        p = np.array([r["blocked_pct"] for r in d["rows"]])
        s = np.array([r["shift_mrad"] for r in d["rows"]])
        ax.scatter(p, s, s=5, color="#0072B2", alpha=0.6, lw=0)
        ax.axhline(REF_MRAD, color="#D55E00", ls="--", lw=0.8)
        ax.set_title(h + (" (paper)" if h in PAPER else ""), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.supxlabel("Light blocked [%]", fontsize=9)
    fig.supylabel("Centroid shift [mrad]", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "shift_per_heliostat.png", dpi=150)
    plt.close(fig)

    summ = {"n_heliostats": len(data), "n_pairs": len(rows), "bins": {}}
    lines = ["# How far blocking moves the flux centroid", "",
             f"{len(data)} heliostats (30 most blocked + BF39, AX39, AM38), {len(rows)} blocked/unblocked render "
             "pairs of simulated train photos (same sun, aim and rays; 3 random tilt draws + the worst tilts "
             "per photo). Shift in mrad = centroid distance on the target / slant range.", "",
             "| light blocked | n | median shift | 95th pct | max | share > 0.8 mrad | median vertical | "
             "share upward |", "|---|---|---|---|---|---|---|---|"]
    for j, name in enumerate(BIN_NAMES):
        s, u = shift[b == j], up[b == j]
        if not len(s):
            continue
        e = dict(n=int(len(s)), median=float(np.median(s)), p95=float(np.quantile(s, 0.95)), max=float(s.max()),
                 over_ref=float(np.mean(s > REF_MRAD) * 100), median_up=float(np.median(u)),
                 share_up=float(np.mean(u > 0) * 100))
        summ["bins"][name] = e
        lines.append(f"| {name} % | {e['n']} | {e['median']:.3f} | {e['p95']:.3f} | {e['max']:.3f} | "
                     f"{e['over_ref']:.0f} % | {e['median_up']:+.3f} | {e['share_up']:.0f} % |")
    lines += ["", "![by blocking](shift_by_blocking.png)", "", "![per heliostat](shift_per_heliostat.png)", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("hid", nargs="?")
    a = ap.parse_args()
    run(a.hid) if a.cmd == "run" else report()


if __name__ == "__main__":
    main()
