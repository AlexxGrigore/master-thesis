"""Compare real-data runs A/B/C on the 30 studied heliostats vs 15 front controls.

A = blocking off, B = flat neighbours, C = fitted neighbour tilts. All runs:
window sun, Stage 1 shared, 500 Stage-2 epochs, no early stop, 100x100 surface
points, 10 rays. Headline = direction error (real data), centroid secondary.

Writes ``new_outputs/controls_v3ctrl/`` (figure + markdown table).
"""

import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
SETS = {
    "studied": ROOT / "outputs/daic_v3_real/blocking_calibration_v3",
    "control": ROOT / "outputs/daic01_v3ctrl/blocking_calibration_v3ctrl",
}
RUNS = {
    "A": "no_blocking_window_sun",
    "B": "flat_neighbours_window_sun",
    "C": "score_tilts",
}
STUDY = (
    "AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 "
    "BA71 BA72 BA73 BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65"
).split()
CTRL = (
    "AE23 AG24 AA31 AF32 AB38 AC39 AB45 AB46 AF46 AC47"
).split()
OUT = ROOT / "new_outputs/controls_v3ctrl"
LIM = 0.4
COL = {"studied": "#5e3c99", "control": "#f4a81d"}


def load(base: Path, ids: list[str]) -> list[dict]:
    """Read direction / centroid test error after Stage 2 for runs A, B, C.

    Parameters
    ----------
    base : Path
        Folder holding one sub-folder per run.
    ids : list[str]
        Heliostat ids.

    Returns
    -------
    list[dict]
        One row per heliostat.
    """
    rows = []
    for h in ids:
        r = {"h": h}
        for k, d in RUNS.items():
            m = json.loads((base / d / h / "run_meta.json").read_text())
            t = m["test_after_stage2"]
            r[k] = t["direction_mrad_median"]
            r[k + "_cen"] = t["centroid_mrad_median"]
            if k == "C":
                r["blk"] = m["modelled"]["mean_fitted_blocked_pct"]
        rows.append(r)
    return rows


def stats(rows: list[dict], k: str, metric: str = "") -> dict:
    """Paired change of run ``k`` vs run A.

    Parameters
    ----------
    rows : list[dict]
        Per-heliostat rows.
    k : str
        Run key, "B" or "C".
    metric : str
        "" for direction, "_cen" for centroid.

    Returns
    -------
    dict
        Median change, median absolute change, count worse, Wilcoxon p.
    """
    d = np.array([r[k + metric] - r["A" + metric] for r in rows])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {
        "med": float(np.median(d)),
        "abs": float(np.median(np.abs(d))),
        "worse": int((d > 0).sum()),
        "n": len(d),
        "p": float(p),
    }


def main() -> None:
    """Build the figure and the markdown report."""
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"studied": load(SETS["studied"], STUDY),
            "control": load(SETS["control"], CTRL)}

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, k, title in zip(axes, "BC", ["B - A  (flat neighbours)",
                                         "C - A  (fitted tilts)"]):
        for i, (name, rows) in enumerate(data.items()):
            d = np.array([r[k] - r["A"] for r in rows])
            x = i + rng.uniform(-0.12, 0.12, len(d))
            ax.scatter(x, np.clip(d, -LIM, LIM), s=28, color=COL[name],
                       edgecolor="black", linewidth=0.5, zorder=3)
            off = [r for r in zip(x, d, rows) if abs(r[1]) > LIM]
            for j, (xi, di, r) in enumerate(off):
                if abs(di) > LIM:
                    ax.annotate(f"{r['h']} {di:+.1f}", (xi, np.sign(di) * LIM),
                                xytext=(6, np.sign(di) * (4 - 11 * j)),
                                textcoords="offset points", fontsize=8)
            ax.hlines(np.median(d), i - 0.25, i + 0.25, color="black", lw=2,
                      zorder=4)
        ax.axhline(0, color="#999999", lw=0.8, zorder=1)
        ax.set_ylim(-LIM * 1.15, LIM * 1.15)
        ax.set_xticks([0, 1], [f"studied (n={len(STUDY)})",
                               f"control (n={len(CTRL)})"])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", color="#e5e5e5", zorder=0)
    axes[0].set_ylabel("change in direction error [mrad]\n(> 0 = worse than A)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"studied_vs_control_change.{ext}", dpi=200)

    lines = ["# Real calibration: studied vs front controls (A / B / C)", "",
             "A = blocking off, B = flat neighbours, C = fitted tilts. Test "
             "error after Stage 2, median over test photos per heliostat, then median over heliostats.", "",
             "## Paired change vs A (median over heliostats)", "",
             "| set | run | dir median change | dir median abs change | worse | "
             "Wilcoxon p | centroid median change |",
             "|---|---|---|---|---|---|---|"]
    for name, rows in data.items():
        for k in "BC":
            s, c = stats(rows, k), stats(rows, k, "_cen")
            lines.append(f"| {name} | {k} | {s['med']:+.3f} | {s['abs']:.3f} | "
                         f"{s['worse']}/{s['n']} | {s['p']:.2f} | "
                         f"{c['med']:+.3f} |")
    lines += ["", "## Level (median direction error, mrad)", "",
              "| set | A | B | C | fitted blocked % (C, median) |",
              "|---|---|---|---|---|"]
    for name, rows in data.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{st.median(r[k] for r in rows):.2f}" for k in "ABC")
            + f" | {st.median(r['blk'] for r in rows):.2f} |")
    lines += ["", "## Controls per heliostat (direction / centroid, mrad)", "",
              "| heliostat | A | B | C | C - A | fitted blocked % |",
              "|---|---|---|---|---|---|"]
    for r in data["control"]:
        lines.append(f"| {r['h']} | {r['A']:.2f} / {r['A_cen']:.2f} | "
                     f"{r['B']:.2f} / {r['B_cen']:.2f} | {r['C']:.2f} / "
                     f"{r['C_cen']:.2f} | {r['C'] - r['A']:+.2f} | "
                     f"{r['blk']:.2f} |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
