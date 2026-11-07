"""Bar plot of the 8-draw BA72 100x100 study: mean pointing error per arm, 95 % CI, one dot per draw.

Output: new_outputs/BA72/ba72_hr/summary_bars.png
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("BLOCKMIX_TAG", "ba72_hr")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import blockmix_train as bt  # noqa: E402

COL = {"kept": "#D55E00", "removed": "#CC79A7", "modelled": "#0072B2", "true": "#56B4E9"}
GROUPS = [("10 %", {"kept": "hB10", "removed": "hD10", "modelled": "hF10"}),
          ("30 %", {"kept": "hB30", "removed": "hD30", "modelled": "hF30"}),
          ("50 %", {"kept": "hB50", "removed": "hD50", "modelled": "hF50", "true": "hE50"}),
          ("70 %", {"kept": "hB70", "modelled": "hF70"}),
          ("90 %", {"kept": "hB90", "modelled": "hF90"}),
          ("50 %, aimed\nelsewhere", {"kept": "hB4", "removed": "hD4", "modelled": "hF4", "true": "hE4"})]
LABEL = {"kept": "blocked photos kept", "removed": "flagged photos removed",
         "modelled": "fitted neighbours modelled", "true": "true neighbours modelled"}


def main() -> None:
    res = {}
    for path in bt.OUT_ROOT.glob("s*/*/results.json"):
        r = json.loads(path.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    clean = np.array(list(res["hA"].values()))
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.axhspan(*(clean.mean() + np.array([-1, 1]) * st.t.ppf(0.975, len(clean) - 1) * clean.std(ddof=1)
                 / np.sqrt(len(clean))), color="#009E73", alpha=0.12, lw=0)
    ax.axhline(clean.mean(), color="#009E73", lw=2, label=f"clean training ({clean.mean():.2f})")
    seen, ticks = set(), []
    for g, (name, arms) in enumerate(GROUPS):
        x0 = g * 5.0
        xs = x0 + np.arange(len(arms)) - (len(arms) - 1) / 2
        ticks.append(x0)
        for x, (kind, arm) in zip(xs, arms.items()):
            v = np.array(list(res[arm].values()))
            h = st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.bar(x, v.mean(), 0.85, color=COL[kind], alpha=0.85, yerr=h, capsize=3,
                   label=LABEL[kind] if kind not in seen else None)
            ax.scatter(x + np.linspace(-0.2, 0.2, len(v)), v, s=9, color="k", alpha=0.5, zorder=3)
            seen.add(kind)
    ax.axvline(ticks[-1] - 2.5, color="0.6", lw=1, ls="--")
    ax.set_xticks(ticks, [n for n, _ in GROUPS], fontsize=11)
    ax.set_xlabel("share of photos blocked", fontsize=11)
    ax.set_ylabel("pointing error [mrad]", fontsize=11)
    ax.set_ylim(0, None)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="upper left")
    fig.tight_layout()
    out = bt.RESULTS / "summary_bars.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
