"""Distribution of the blocking-detection score: simulated unblocked, simulated blocked, real.

Reads the per-photo fits that pass 2 (simulated) and Run C (real, ``score_tilts``) already
saved; nothing is re-run.

Score = d2(unblocked model) - min d2(blocked model, fitted neighbour tilts). Each photo's score is
divided by its heliostat's flag limit (99th percentile of that heliostat's simulated unblocked
scores), so 1 is the limit the calibration used and the heliostats can be pooled.

Only photos where blocking is geometrically possible are kept (the blocking screen's largest
share over neighbour tilts, ``max_pct``, at least ``MIN_POSSIBLE``). Where the geometry allows no
blocking the fit cannot place a shadow, so the score is 0 by construction and says nothing.
Simulated and real photo ``k`` share the same geometry, so the same screen value applies to both.

Run: ``python -m simulated.detection_scores ../outputs/daic_2026-11-16``
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MIN_POSSIBLE = 5.0  # % of the spot a neighbour could block at its worst tilt
SPLIT = {"train": "train", "val": "validation", "test": "test"}
COLOURS = {"sim_clean": "#0072B2", "sim_blocked": "#E69F00", "real": "#000000"}
LABELS = {"sim_clean": "Simulated, unblocked", "sim_blocked": "Simulated, blocked",
          "real": "Real photos"}


def load(root: pathlib.Path) -> list[dict]:
    """One row per scored photo with its group, heliostat, score and possible blocking."""
    rows = []
    for hd in sorted((root / "simulated").iterdir()):
        if not (hd / "fits").is_dir():
            continue
        screen = _screen(root, hd.name)
        truth = {}
        for f in (root / "simulated_truth" / hd.name / "truth").glob("*.json"):
            for t in json.loads(f.read_text()):
                truth[(t["source"], t["k"])] = t
        for src in ("clean", "rand", "worst"):
            for f in sorted((hd / "fits" / src).glob("*.json")):
                split, k = f.stem.split("_")
                k = int(k)
                r = json.loads(f.read_text())
                t = truth.get((src, k), {})
                rows.append(dict(group="sim_clean" if src == "clean" else "sim_blocked",
                                 h=hd.name, score=r["score"], du=r["dist_unblocked"], db=r["dist_best"],
                                 possible=screen[SPLIT[split]][k],
                                 blocked_pct=t.get("blocked_pct", 0.0)))
    for hd in sorted((root / "blocking_calibration" / "score_tilts").iterdir()):
        screen = _screen(root, hd.name)
        for f in sorted((hd / "fits").glob("*.json")):
            r = json.loads(f.read_text())
            rows.append(dict(group="real", h=hd.name, score=r["score"], du=r["dist_unblocked"], db=r["dist_best"],
                             possible=screen["train"][r["k"]], blocked_pct=np.nan))
    return rows


def _screen(root: pathlib.Path, hid: str) -> dict[str, list[float]]:
    per = json.loads((root / "blocking_screen" / f"{hid}.json").read_text())["per_photo"]
    out = collections.defaultdict(list)
    for p in per:
        out[p["split"]].append(p["max_pct"])
    return out


def limits(rows: list[dict]) -> dict[str, float]:
    """Per-heliostat flag limit: 99th percentile of its simulated unblocked scores (all photos)."""
    by = collections.defaultdict(list)
    for r in rows:
        if r["group"] == "sim_clean" and np.isfinite(r["score"]):
            by[r["h"]].append(r["score"])
    return {h: float(np.quantile(v, 0.99)) for h, v in by.items()}


def relative(rows: list[dict], lim: dict[str, float]) -> dict[str, np.ndarray]:
    out = {}
    for g in COLOURS:
        out[g] = np.array([r["score"] / lim[r["h"]] for r in rows
                           if r["group"] == g and r["h"] in lim and np.isfinite(r["score"])
                           and r["possible"] >= MIN_POSSIBLE])
    return out


def plot(rel: dict[str, np.ndarray], path: pathlib.Path) -> None:
    floor, hi = 1e-2, 1e4  # scores below ``floor`` (incl. negative) go into the left panel
    edges = np.logspace(np.log10(floor), np.log10(hi), 49)
    fig, (axl, ax) = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True,
                                  gridspec_kw=dict(width_ratios=[1, 7], wspace=0.05))
    for i, (g, v) in enumerate(rel.items()):
        w = np.full(len(v), 100.0 / len(v))
        ax.hist(np.clip(v, floor, hi), bins=edges, weights=w * (v >= floor), histtype="step",
                lw=2, color=COLOURS[g],
                label=f"{LABELS[g]}: {(v > 1).mean() * 100:.0f} % flagged")
        axl.bar(i, (v < floor).mean() * 100, width=0.7, color=COLOURS[g])
    axl.set_xticks([1])
    axl.set_xticklabels([f"< {floor:g}\n(incl. < 0)"])
    axl.set_xlim(-0.6, 2.6)
    axl.set_ylabel("Share of photos [%]")
    ax.axvline(1.0, color="#666666", ls="--", lw=1)
    ax.annotate("flag limit", (1.0, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                textcoords="offset points", color="#666666", va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(floor, hi)
    ax.set_xlabel("Detection score / heliostat's flag limit")
    for a in (axl, ax):
        a.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


POSSIBLE_BINS = [(0, 1), (1, 5), (5, 15), (15, 30), (30, 101)]


def plot_by_possible(rows: list[dict], lim: dict[str, float], path: pathlib.Path) -> dict:
    """Flagged share against the most blocking the geometry allows (all photos, no cut)."""
    res = {}
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.27
    for i, g in enumerate(COLOURS):
        ys, ns = [], []
        for a, b in POSSIBLE_BINS:
            v = np.array([r["score"] / lim[r["h"]] > 1 for r in rows
                          if r["group"] == g and r["h"] in lim and np.isfinite(r["score"])
                          and a <= r["possible"] < b])
            ys.append(v.mean() * 100 if len(v) else np.nan)
            ns.append(int(len(v)))
        res[g] = dict(flagged_pct=ys, n=ns)
        x = np.arange(len(POSSIBLE_BINS)) + (i - 1) * width
        ax.bar(x, np.nan_to_num(ys), width=width * 0.92, color=COLOURS[g], label=LABELS[g])
        for xi, y, n in zip(x, ys, ns):
            if n == 0:
                ax.text(xi, 1, "none", ha="center", va="bottom", fontsize=7, rotation=90,
                        color="#666666")
    ax.axhline(1.0, color="#666666", ls="--", lw=1)
    ax.set_xticks(np.arange(len(POSSIBLE_BINS)))
    ax.set_xticklabels(["< 1", "1-5", "5-15", "15-30", "> 30"])
    ax.set_xlabel("Most of the spot a neighbour could block [%]")
    ax.set_ylabel("Photos flagged [%]")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    res["bins"] = POSSIBLE_BINS
    return res


SUBSET_BLOCKED = ("BG56 BG60 AP37 BC60 BE59 BA73 AY72 BA72 AP61 AY57 AY55 BD34 AY68 BG65 BE29 BB72 "
                  "BB71 AP35 BC61 AP33 AP60 AY60 BC62 AY56 BC32 BA70 BA71 BA62 BA63 AZ47").split()
SUBSET_CONTROLS = "AA31 AA32 AA44 AB27 AB29 AB33 AC28 AC31 AC35 AE36".split()


def explained(rows: list[dict], lim: dict[str, float]) -> dict[str, np.ndarray]:
    """Share of the unblocked mismatch the best shadow removes: 1 - d_best / d_unblocked."""
    return {g: np.array([1.0 - r["db"] / r["du"] for r in rows
                         if r["group"] == g and r["h"] in lim and np.isfinite(r["score"])
                         and r["du"] > 0 and r["possible"] >= MIN_POSSIBLE]) for g in COLOURS}


def plot_explained(ex: dict[str, np.ndarray], path: pathlib.Path) -> None:
    lo = -1.0  # below: one bar in the left panel (unblocked photos whose mismatch is pure noise)
    edges = np.linspace(lo, 1.0, 41)
    fig, (axl, ax) = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True,
                                  gridspec_kw=dict(width_ratios=[1, 7], wspace=0.05))
    for i, (g, v) in enumerate(ex.items()):
        w = np.full(len(v), 100.0 / len(v))
        ax.hist(np.clip(v, lo, 1.0), bins=edges, weights=w * (v >= lo), histtype="step", lw=2,
                color=COLOURS[g], label=f"{LABELS[g]}: median {np.median(v):.2f}")
        ax.axvline(np.median(v), color=COLOURS[g], lw=1, ls=":")
        axl.bar(i, (v < lo).mean() * 100, width=0.7, color=COLOURS[g])
    axl.set_xticks([1])
    axl.set_xticklabels([f"< {lo:g}"])
    axl.set_xlim(-0.6, 2.6)
    axl.set_ylabel("Share of photos [%]")
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("Share of the mismatch the fitted shadow explains\n1 - d(best blocked) / d(unblocked)")
    for a in (axl, ax):
        a.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(root: pathlib.Path, subset: bool = False) -> None:
    rows = load(root)
    if subset:  # the 30 most-blocked heliostats of the v3 plan
        rows = [r for r in rows if r["h"] in SUBSET_BLOCKED]
    lim = limits(rows)
    rel = relative(rows, lim)
    out = root / "report" / ("detection_subset30" if subset else "detection_all")
    out.mkdir(parents=True, exist_ok=True)
    plot(rel, out / "detection_scores.png")
    ex = explained(rows, lim)
    plot_explained(ex, out / "explained_share.png")
    summary = {"flagged_by_possible": plot_by_possible(rows, lim, out / "flagged_by_possible.png")}
    for g, v in rel.items():
        summary[g] = dict(n=int(len(v)), n_heliostats=len({r["h"] for r in rows if r["group"] == g
                                                            and r["h"] in lim}),
                          q05=float(np.quantile(v, 0.05)), median=float(np.median(v)),
                          q95=float(np.quantile(v, 0.95)), flagged_pct=float((v > 1).mean() * 100))
    sb = [r for r in rows if r["group"] == "sim_blocked" and r["possible"] >= MIN_POSSIBLE
          and np.isfinite(r["score"])]
    bins = [(0, 5), (5, 10), (10, 20), (20, 100)]
    summary["sim_blocked_by_pct"] = {
        f"{a}-{b}": float(np.mean([r["score"] / lim[r["h"]] > 1 for r in sb
                                   if a <= r["blocked_pct"] < b]) * 100) for a, b in bins}
    (out / "detection_scores.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), subset="--subset" in sys.argv)
