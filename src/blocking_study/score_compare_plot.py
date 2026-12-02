"""Two histograms side by side: d_u - d_b vs d_u - 2 d_b (cov + lopsidedness distance), 4 paper heliostats.

x = (score - median of the heliostat's simulated unblocked) / (its flag limit - that median):
0 = typical unblocked simulated photo, 1 = flag limit, so the 4 heliostats can be pooled.
Run from ``src``: ``python -m blocking_study.score_compare_plot``
"""
import collections

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from blocking_study.score_variants import HIDS, OUT  # noqa: E402
from blocking_study.score_variants_report import COLOURS, FORMS, LABELS, load  # noqa: E402

ORDER = ("sim_clean", "sim_blocked", "real", "real_shadow", "real_worst")


def values(rows, form, dist="covm3"):
    fn = FORMS[form]
    vals = collections.defaultdict(list)
    for hid in HIDS:
        hr = [r for r in rows if r["hid"] == hid]
        clean = np.array([fn(*r["d"][dist]) for r in hr if r["kind"] == "sim_clean"])
        lim, mid = np.quantile(clean, 0.99), np.median(clean)
        for r in hr:
            vals[r["kind"]].append((fn(*r["d"][dist]) - mid) / (lim - mid))
    return {k: np.array(v) for k, v in vals.items()}


rows = load()
panels = [("gain", "Score = d_u - d_b"), ("pen2", "Score = d_u - 2 d_b")]
lo, hi = -2000.0, 2000.0
edges = np.concatenate([-np.logspace(np.log10(-lo), 0, 9), [-0.5, 0, 0.5], np.logspace(0, np.log10(hi), 9)])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, (form, title) in zip(axes, panels):
    v = values(rows, form)
    for kind in ORDER:
        x = np.clip(v[kind], lo, hi)
        ax.hist(x, bins=edges, weights=np.full(len(x), 100 / len(x)), histtype="step", lw=2.2,
                color=COLOURS[kind], label=f"{LABELS[kind]}: {np.mean(v[kind] > 1) * 100:.0f} % flagged")
    ax.axvline(1, color="#555555", ls="--", lw=1)
    ax.annotate("flag limit", (1, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                textcoords="offset points", va="top", fontsize=9, color="#555555")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(lo, hi)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Score: 0 = typical simulated unblocked photo, 1 = flag limit")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
axes[0].set_ylabel("Share of photos [%]")
fig.suptitle("4 paper heliostats (BA72, BF39, AX39, AM38); values beyond +-2000 put in the outer bins", fontsize=9, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "figures" / "compare_gain_vs_penalised.png", dpi=170)
for form, _ in panels:
    v = values(rows, form)
    print(form, {k: (len(v[k]), round(float(np.median(v[k])), 2), round(float(np.mean(v[k] > 1) * 100), 1)) for k in ORDER})
