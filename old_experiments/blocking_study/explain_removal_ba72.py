"""Explainer figure for step 3 (removal): why blocked photos bias the kinematics, when it matters, what removal buys.

  new_outputs/BA72/blockmix/presentation/fig4_removal.png
    a) blocking-induced centroid shift of each blocked train photo (draw 0), and their mean = the net push
    b) dose-response: excess pointing error vs share of blocked train photos (8 draws, 95 % CI)
    c) clean / blocked as-is / detected removal in the three worlds (mean over 8 draws, dots = draws)
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))
import blockmix_ba72 as bm  # noqa: E402
import blockmix_train as bt  # noqa: E402

OUT = bt.RESULTS / "presentation" / "fig4_removal.png"
COL = {"clean": "#009E73", "as-is": "#D55E00", "removal": "#CC79A7"}
WORLDS = (("1 tilt, fixed sun", ("A", "B", "D")),
          ("3 tilts, sun per photo", ("A3p", "B3p", "D3p")),
          ("neighbours aimed elsewhere", ("A3p", "B4", "D4")))


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})

    ax = axes[0]
    rep = json.loads((bm.root(0) / "mix50" / "blocking_report.json").read_text())
    v = np.array([s["shift_vec_mrad"] for s in rep["samples"]])[:, [0, 2]]  # (east, up) in mrad
    pct = np.array([s["blocked_pct"] for s in rep["samples"]])
    for (e, u), p in zip(v, pct):
        ax.annotate("", (e, u), (0, 0), arrowprops=dict(arrowstyle="->", color=plt.cm.Oranges(0.35 + p / 80), lw=1.2))
    m = v.mean(axis=0)
    ax.annotate("", m, (0, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=2.5))
    ax.annotate(f"mean = net push\n{np.linalg.norm(m):.2f} mrad", m, xytext=(-1.25, -0.33), fontsize=11,
                fontweight="bold", arrowprops=dict(arrowstyle="-", color="k", lw=0.8))
    lim = np.abs(v).max() * 1.15
    ax.set_xlim(-lim, lim / 3)
    ax.set_ylim(-0.42, 0.62)
    ax.axhline(0, color="0.8", lw=0.8)
    ax.axvline(0, color="0.8", lw=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("centroid shift east [mrad]")
    ax.set_ylabel("centroid shift up [mrad]")
    ax.set_title(f"a) blocking moves each photo's centroid\n24 blocked photos (draw 0), darker = more blocked; "
                 f"mean {rep['precheck']['shift_mrad_mean']:.2f} mrad", fontsize=10)

    ax = axes[1]
    txt = (bt.RESULTS / "dose_response.md").read_text()
    rows = re.findall(r"^\| (\d+) % \| \d+ \| [\d.]+ % \| 8 \| [\d.]+ \| ([+-][\d.]+) \(.*?\) \| \[([+-][\d.]+), "
                      r"([+-][\d.]+)\]", txt, re.M)
    share = np.array([int(r[0]) for r in rows])
    ex, lo, hi = (np.array([float(r[k]) for r in rows]) for k in (1, 2, 3))
    ax.fill_between(share, lo, hi, color=COL["as-is"], alpha=0.2, lw=0)
    ax.plot(share, ex, "o-", color=COL["as-is"], lw=2)
    ax.axhline(0, color="k", lw=1)
    ax.axvspan(25, 45, color="0.9", zorder=0)
    ax.text(35, ex.max() * 0.95, "effect appears\nbetween 30 and 40 %", ha="center", fontsize=10)
    ax.set_xlabel("share of training photos that are blocked [%]")
    ax.set_ylabel("extra pointing error vs clean training [mrad]")
    ax.set_title("b) how many blocked photos does it take?\n1-tilt world, blocked photos kept as-is, 8 draws, "
                 "band = 95 % CI", fontsize=10)
    ax.grid(alpha=0.25)

    ax = axes[2]
    res = {}
    for path in bt.OUT_ROOT.glob("s*/*/results.json"):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    for w, (title, arms) in enumerate(WORLDS):
        for j, (arm, key) in enumerate(zip(arms, ("clean", "as-is", "removal"))):
            vals = [res[arm][d] for d in range(8) if d in res.get(arm, {})]
            x = 4 * w + j
            ax.bar(x, np.mean(vals), color=COL[key], alpha=0.6, width=0.8, label=key if w == 0 else None)
            ax.scatter(np.full(len(vals), x), vals, color=COL[key], edgecolor="k", lw=0.4, s=22, zorder=3)
    ax.set_xticks([4 * w + 1 for w in range(3)], [t for t, _ in WORLDS], fontsize=9)
    ax.set_ylabel("pointing error on clean test photos [mrad]")
    ax.set_title("c) removing the flagged photos, 50 % blocked\nbar = mean over 8 draws, dot = one draw", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)


if __name__ == "__main__":
    main()
