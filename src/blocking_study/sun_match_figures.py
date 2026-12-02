"""Paper figures from ``sun_match`` results (no rendering).

1. ``sun_estimate.png``  simulated: per-photo sun estimate against the true sun, and its error by
   blocked share.
2. ``light_match.png``   share of misplaced light between photo and render, simulated and real.

Misplaced light = 1 - sum(min(p, q)) for both images scaled to unit total light, i.e. half the
L1 distance: the share of the photo's light that would have to move to turn it into the render.
The renders use the photo's own sun estimate and are moved onto the photo's centroid, so this is
the shape mismatch only. On simulated photos the render at the TRUE sun gives the floor that ray
noise and the nominal kinematics leave even with a perfect model.

Usage (from ``src/``)::

    python -m blocking_study.sun_match_figures
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from blocking_study.sun_match import ALL_43, CONTROLS, OUT, SIM_43  # noqa: E402

BINS = [("unblocked", None, None), ("0-10", 0, 10), ("10-20", 10, 20), ("20-40", 20, 40), (">40", 40, 101)]
BLUE, GREY, ORANGE = "#4c72b0", "#9a9a9a", "#dd8452"


def _load():
    sim = [dict(r, hid=h, _k=rid.rsplit("/", 1)[1]) for h in SIM_43 if (OUT / "sim" / f"{h}.json").exists()
           for rid, r in json.loads((OUT / "sim" / f"{h}.json").read_text()).items() if not r.get("no_estimate")]
    real = {h: [r for r in json.loads((OUT / "real" / f"{h}.json").read_text()).values() if not r.get("no_estimate")]
            for h in ALL_43 if (OUT / "real" / f"{h}.json").exists()}
    return sim, real


def _in(r, lo, hi) -> bool:
    if lo is None:
        return r["source"] == "clean"
    return r["source"] != "clean" and lo < r["blocked_pct"] <= hi


def _box(ax, data, pos, color, labels=None):
    b = ax.boxplot(data, positions=pos, widths=0.55, showfliers=False, patch_artist=True,
                   medianprops=dict(color="k", lw=1.2), whiskerprops=dict(color="0.3"), capprops=dict(color="0.3"))
    for p in b["boxes"]:
        p.set(facecolor=color, edgecolor="0.3", alpha=0.85)
    return b


def fig_sun(sim) -> list[str]:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
    clean = [r for r in sim if r["source"] == "clean"]
    blocked = [r for r in sim if r["source"] != "clean"]
    a.scatter([r["true"] for r in clean], [r["est"] for r in clean], s=3, c=GREY, alpha=0.5, lw=0,
              label="unblocked")
    sc = a.scatter([r["true"] for r in blocked], [r["est"] for r in blocked], s=3, lw=0, alpha=0.7,
                   c=[r["blocked_pct"] for r in blocked], cmap="viridis", vmin=0, vmax=50)
    lo, hi = 2.9, 4.1
    a.plot([lo, hi], [lo, hi], color="k", lw=0.8)
    a.set_xlim(lo, hi), a.set_ylim(lo, hi)
    a.set_xlabel("true sun width [mrad]")
    a.set_ylabel("estimated sun width [mrad]")
    a.set_aspect("equal")
    cb = fig.colorbar(sc, ax=a, fraction=0.046, pad=0.03)
    cb.set_label("blocked light [%]", fontsize=8)
    a.legend(loc="upper left", fontsize=7, markerscale=3, frameon=False)

    data, n = [], []
    for _, lo_, hi_ in BINS:
        g = [abs(r["est"] - r["true"]) for r in sim if _in(r, lo_, hi_)]
        data.append(g), n.append(len(g))
    _box(b, data, range(len(BINS)), BLUE)
    b.axhline(0.3, color="0.4", ls=":", lw=1)
    b.text(len(BINS) - 0.5, 0.305, "0.3 mrad", fontsize=7, color="0.4", ha="right", va="bottom")
    b.set_xticks(range(len(BINS)), [f"{lab}\nn={k}" for (lab, *_), k in zip(BINS, n)], fontsize=7)
    b.set_xlabel("blocked light [%]")
    b.set_ylabel("|estimated - true| [mrad]")
    b.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(OUT / "sun_estimate.png", dpi=200)
    plt.close(fig)
    lines = ["| Photos | n | median | 95th pct | > 0.3 mrad |", "|---|---|---|---|---|"]
    for (lab, *_), g in zip(BINS, data):
        g = np.asarray(g)
        lines.append(f"| {lab} | {len(g)} | {np.median(g):.3f} | {np.percentile(g, 95):.3f} | "
                     f"{100 * np.mean(g > 0.3):.1f} % |")
    return lines


def fig_light(sim, real) -> list[str]:
    mis = lambda rs, at="at_own": [100 * (1 - r[at]["overlap"]) for r in rs  # noqa: E731
                                   if np.isfinite(r[at]["overlap"])]
    groups = [("simulated\ntrue sun", mis([r for r in sim if r["source"] == "clean"], "at_true"), GREY)]
    for lab, lo, hi in BINS:
        groups.append((f"simulated\n{lab}" if lo is None else f"sim.\n{lab} %",
                       mis([r for r in sim if _in(r, lo, hi)]), BLUE))
    groups.append(("real\n33 studied", mis([r for h, rs in real.items() if h in SIM_43 for r in rs]), ORANGE))
    groups.append(("real\n10 controls", mis([r for h, rs in real.items() if h in CONTROLS for r in rs]), ORANGE))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
    for k, (_, d, c) in enumerate(groups):
        _box(ax, [d], [k], c)
    floor = np.median(groups[0][1])
    ax.axhline(floor, color="0.4", ls=":", lw=1)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=7)
    ax.set_ylabel("misplaced light [%]")
    ax.set_ylim(0, None)
    ax.text(0.5, floor + 0.15, "floor (perfect model)", fontsize=7, color="0.4", ha="center", va="bottom")
    ax.set_title("photo against render at its own sun estimate", fontsize=8)

    # paired: the same simulated photo with and without blocking -> light that blocking alone misplaces
    clean = {(r["hid"], r["split"], r.get("_k")): r for r in sim if r["source"] == "clean"}
    pairs = []
    for r in sim:
        if r["source"] == "clean":
            continue
        c = clean.get((r["hid"], "train", r.get("_k")))
        if c is not None and np.isfinite(c["at_own"]["overlap"]) and np.isfinite(r["at_own"]["overlap"]):
            pairs.append((r["blocked_pct"], 100 * (c["at_own"]["overlap"] - r["at_own"]["overlap"])))
    pairs = np.asarray(pairs)
    edges = [0, 10, 20, 30, 40, 60]
    mids, med, p10, p90 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pairs[:, 0] > lo) & (pairs[:, 0] <= hi)
        if m.sum() >= 10:
            mids.append((lo + hi) / 2), med.append(np.median(pairs[m, 1]))
            p10.append(np.percentile(pairs[m, 1], 10)), p90.append(np.percentile(pairs[m, 1], 90))
    bx.scatter(pairs[:, 0], pairs[:, 1], s=2, c=BLUE, alpha=0.25, lw=0)
    bx.plot(mids, med, color=BLUE, lw=1.6, marker="o", ms=3, label="blocking (simulated, paired)")
    bx.fill_between(mids, p10, p90, color=BLUE, alpha=0.15, lw=0)
    for lab, d, ls in (("real, 33 studied", groups[-2][1], "--"), ("real, 10 controls", groups[-1][1], "-.")):
        bx.axhline(np.median(d) - floor, color=ORANGE, ls=ls, lw=1.2, label=f"{lab} (median above floor)")
    bx.set_xlabel("blocked light [%]")
    bx.set_ylabel("extra misplaced light [%-points]")
    bx.set_title("what blocking adds vs what real photos add", fontsize=8)
    bx.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "light_match.png", dpi=200)
    plt.close(fig)
    lines = ["| Group | n | median | 75th pct | 95th pct |", "|---|---|---|---|---|"]
    for lab, d, _ in groups:
        d = np.asarray(d)
        lines.append(f"| {lab.replace(chr(10), ' ')} | {len(d)} | {np.median(d):.1f} % | "
                     f"{np.percentile(d, 75):.1f} % | {np.percentile(d, 95):.1f} % |")
    lines += ["", "Paired (same simulated training photo, blocked vs unblocked): extra misplaced light, median "
              "(10th-90th pct) by blocked share:", ""]
    lines += [f"- {mids[j] - 5:.0f}-{mids[j] + 5:.0f} %: {med[j]:.2f} ({p10[j]:.2f} to {p90[j]:.2f}) points"
              if j < len(mids) - 1 else f"- 40-60 %: {med[j]:.2f} ({p10[j]:.2f} to {p90[j]:.2f}) points"
              for j in range(len(mids))]
    lines += [f"- real above floor (median): 33 studied {np.median(groups[-2][1]) - floor:.2f}, "
              f"10 controls {np.median(groups[-1][1]) - floor:.2f} points"]
    return lines


def fig_sun_section(sim) -> list[str]:
    """Results figure for the sun step: (a) simulated error vs truth by blocked share,
    (b) misplaced light at ARTIST's fixed 2.09 mrad, at the best constant and at the per-photo estimate."""
    fixed = {k: {h: json.loads((OUT / "fixed" / k / f"{h}.json").read_text())
                 for h in (SIM_43 if k == "sim" else ALL_43) if (OUT / "fixed" / k / f"{h}.json").exists()}
             for k in ("sim", "real")}
    own = {"sim": {h: json.loads((OUT / "sim" / f"{h}.json").read_text()) for h in fixed["sim"]},
           "real": {h: json.loads((OUT / "real" / f"{h}.json").read_text()) for h in fixed["real"]}}

    def vals(kind, hids, key):
        out = []
        for h in hids:
            for rid, f in fixed[kind].get(h, {}).items():
                r = own[kind][h][rid]
                v = {"artist_2.09": f["artist_2.09"]["overlap"], "median": f["median"]["overlap"],
                     "own": r["at_own"]["overlap"], "true": r.get("at_true", {}).get("overlap", np.nan)}[key]
                if np.isfinite(v):
                    out.append(100 * (1 - v))
        return out

    groups = [("simulated\nunblocked", "sim", list(fixed["sim"]), ("artist_2.09", "median", "own", "true")),
              ("real\n33 studied", "real", [h for h in fixed["real"] if h in SIM_43], ("artist_2.09", "median", "own")),
              ("real\n10 controls", "real", [h for h in fixed["real"] if h in CONTROLS], ("artist_2.09", "median", "own"))]
    colors = {"artist_2.09": "#c44e52", "median": "#dd8452", "own": BLUE, "true": GREY}
    labels = {"artist_2.09": "fixed 2.09 mrad (ARTIST default)", "median": "fixed, median of the estimates",
              "own": "per-photo estimate", "true": "true sun (simulated only)"}
    med_w = {}
    for kind in ("sim", "real"):
        any_h = next(iter(fixed[kind].values()), {})
        med_w[kind] = next(iter(any_h.values()))["median"]["width"] if any_h else float("nan")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw=dict(width_ratios=[1, 1.35]))
    data, n = [], []
    for _, lo_, hi_ in BINS:
        g = [abs(r["est"] - r["true"]) for r in sim if _in(r, lo_, hi_)]
        data.append(g), n.append(len(g))
    _box(a, data, range(len(BINS)), BLUE)
    a.axhline(0.3, color="0.4", ls=":", lw=1)
    a.set_xticks(range(len(BINS)), [f"{lab}\nn={k}" for (lab, *_), k in zip(BINS, n)], fontsize=7)
    a.set_xlabel("blocked light [%]")
    a.set_ylabel("|estimated - true sun| [mrad]")
    a.set_ylim(0, None)
    a.set_title("(a) simulated: error of the per-photo estimate", fontsize=8)

    lines = ["| Data | Sun used | n | misplaced light, median | 75th pct |", "|---|---|---|---|---|"]
    x, ticks, ticklab, seen = 0.0, [], [], set()
    for lab, kind, hids, keys in groups:
        start = x
        for key in keys:
            d = vals(kind, hids, key)
            bb = _box(b, [d], [x], colors[key])
            if key not in seen:
                bb["boxes"][0].set_label(labels[key] + (f" ({med_w['sim']:.2f} / {med_w['real']:.2f} mrad)"
                                                        if key == "median" else ""))
                seen.add(key)
            lines.append(f"| {lab.replace(chr(10), ' ')} | {key} | {len(d)} | {np.median(d):.1f} % | "
                         f"{np.percentile(d, 75):.1f} % |")
            x += 0.7
        ticks.append((start + x - 0.7) / 2), ticklab.append(lab)
        x += 0.6
    b.set_xticks(ticks, ticklab, fontsize=7)
    b.set_ylabel("misplaced light [%]")
    b.set_ylim(0, None)
    b.legend(fontsize=6.5, frameon=False, loc="upper left")
    b.set_title("(b) render at a fixed sun vs at the per-photo estimate (simulated: unblocked; real: all photos)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sun_results.png", dpi=200)
    plt.close(fig)
    return lines


def main() -> None:
    sim, real = _load()
    a = fig_sun(sim)
    b = fig_light(sim, real)
    text = ["# Figures: per-photo sun estimate and light match", "",
            "## Sun estimate, simulated (`sun_estimate.png`), |estimated - true| [mrad]", "", *a, "",
            "## Misplaced light (`light_match.png`)", "",
            "Misplaced light = 1 - sum(min(p, q)), both images scaled to unit light (half the L1 distance): the "
            "share of light that would have to move to turn the photo into the render. Render at the photo's "
            "own sun estimate, moved onto its centroid. Floor: simulated unblocked photo against the render at "
            "the true sun.", "", *b]
    if (OUT / "fixed").exists():
        text += ["", "## Sun results figure (`sun_results.png`): misplaced light (simulated unblocked, real all photos)", "",
                 *fig_sun_section(sim)]
    (OUT / "FIGURES.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] in ("paper", "sun", "sun_error")):
    main()


def fig_sun_match_paper() -> None:
    """Paper figure (2026-11-23): 1 - Dice between photo and predicted spot at a fixed sun,
    at the best constant and at the per-photo estimate; the paper's simulated 30 and real 30
    heliostats. Simulated: unblocked photos; real: all benchmark photos (caption)."""
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 8, "ytick.labelsize": 7})
    from blocking_study.sun_match import REAL_30, SIM_30

    sets = {"sim": SIM_30, "real": REAL_30}
    fixed = {k: {h: json.loads((OUT / "fixed" / k / f"{h}.json").read_text()) for h in sets[k]} for k in sets}
    own = {k: {h: json.loads((OUT / k / f"{h}.json").read_text()) for h in sets[k]} for k in sets}

    def vals(kind, key):
        out = []
        for h in sets[kind]:
            for rid, f in fixed[kind][h].items():
                r = own[kind][h][rid]
                v = (f[key]["overlap"] if key in ("artist_2.09", "median_studied")
                     else r[{"own": "at_own", "true": "at_true"}[key]]["overlap"])
                if np.isfinite(v):
                    out.append(100 * (1 - v))
        return out

    width = {k: next(iter(next(iter(fixed[k].values())).values()))["median_studied"]["width"] for k in fixed}
    series = [("artist_2.09", "Fixed, 2.09 mrad (ARTIST default)", "#c44e52"),
              ("median_studied", "Fixed, median of the fits", "#dd8452"),
              ("own", "Fitted per photo", "#4c72b0"),
              ("true", "True (simulated only)", "#9a9a9a")]
    groups = [("Simulated", "sim"), ("Real", "real")]
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    lines = ["| Data | Sun | width [mrad] | n | 1-Dice median | 25th | 75th |", "|---|---|---|---|---|---|---|"]
    x, centers, handles = 0.0, [], {}
    for glab, kind in groups:
        start = x
        for key, lab, col in series:
            if key == "true" and kind == "real":
                continue
            d = vals(kind, key)
            b = ax.boxplot([d], positions=[x], widths=0.62, showfliers=False, patch_artist=True,
                           medianprops=dict(color="k", lw=1.1), whiskerprops=dict(color="0.35", lw=0.8),
                           capprops=dict(color="0.35", lw=0.8))
            b["boxes"][0].set(facecolor=col, edgecolor="0.35", lw=0.8)
            handles[key] = (b["boxes"][0], lab)
            w = {"artist_2.09": "2.09", "median_studied": f"{width[kind]:.2f}"}.get(key, "-")
            lines.append(f"| {glab} | {key} | {w} | {len(d)} | {np.median(d):.1f} % | "
                         f"{np.percentile(d, 25):.1f} % | {np.percentile(d, 75):.1f} % |")
            x += 0.75
        centers.append((start + x - 0.75) / 2)
        x += 0.7
    ax.set_xticks(centers, [g for g, _ in groups])
    ax.set_ylabel(r"1 $-$ Dice [%]")
    ax.set_ylim(0, 31)
    ax.set_title("Difference between photo and simulated spot, by scattering width", fontsize=8.5, pad=30)
    ax.yaxis.grid(True, color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend([handles[k][0] for k, *_ in series], [handles[k][1] for k, *_ in series], frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0, handletextpad=0.5,
              columnspacing=1.2, labelspacing=0.3, borderaxespad=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"sun_match_paper.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    text = ["# Paper figure `sun_match_paper.pdf/png`", "",
            f"Simulated: the paper's simulated 30 ({', '.join(SIM_30)}), unblocked photos (all splits). Real: the "
            f"paper's real 30 ({', '.join(REAL_30)}), all "
            "benchmark photos (blocking unknown). Both images blurred by 1 px and scaled to unit light; prediction = "
            "mean of 4 renders, moved onto the photo's centroid. 1 - Dice with the pixel-wise minimum as "
            "intersection = share of light that would have to move. Boxes: quartiles; whiskers: 1.5 IQR; no outliers. "
            f"Median of the estimates: {width['sim']:.2f} mrad (simulated), {width['real']:.2f} mrad (real).", "",
            *lines]
    (OUT / "SUN_MATCH_PAPER.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "paper":
    fig_sun_match_paper()


def fig_sun_estimate_paper() -> None:
    """Paper figure (2026-11-23): per-photo sun estimate against the true sun size set in the
    simulation (standard deviation of the Gaussian ray spread), simulated 30 heliostats."""
    from blocking_study.sun_match import SIM_30

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7})
    rows = [r for h in SIM_30 for r in json.loads((OUT / "sim" / f"{h}.json").read_text()).values()
            if not r.get("no_estimate") and 1.001 < r["est"] < 9.99]  # no estimate or at a search bound: left out
    groups = [("Unblocked", [r for r in rows if r["source"] == "clean"], "#4c72b0"),
              ("Blocked", [r for r in rows if r["source"] != "clean"], "#dd8452")]
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    lo, hi = 2.9, 4.1
    ax.fill_between([lo, hi], [lo - 0.3, hi - 0.3], [lo + 0.3, hi + 0.3], color="0.92", lw=0, zorder=0,
                    label=r"$\pm$0.3 mrad")
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.8, zorder=3, label="Estimate = true")
    for lab, g, col in groups:
        ax.scatter([r["true"] for r in g], [r["est"] for r in g], s=2.5, lw=0, alpha=0.45, color=col,
                   zorder=2, label=f"{lab} photos")
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"True $\sigma_\mathrm{sun}$ [mrad]")
    ax.set_ylabel(r"Estimated $\sigma_\mathrm{sun}$ [mrad]")
    ax.set_title("Estimated against true sun size, simulated photos", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    leg = ax.legend(frameon=False, loc="upper left", markerscale=4, handlelength=1.2)
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"sun_estimate_paper.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines = ["| Photos | n | median abs. error [mrad] | 95th pct | mean error (bias) | > 0.3 mrad |", "|---|---|---|---|---|---|"]
    for lab, g, _ in groups + [("All", rows, None)]:
        e = np.array([r["est"] - r["true"] for r in g])
        lines.append(f"| {lab} | {len(e)} | {np.median(abs(e)):.3f} | {np.percentile(abs(e), 95):.3f} | "
                     f"{e.mean():+.3f} | {100 * np.mean(abs(e) > 0.3):.1f} % |")
    text = ["# Paper figure `sun_estimate_paper.pdf/png`", "",
            f"Simulated 30 heliostats ({', '.join(SIM_30)}). True sun size = standard deviation of the Gaussian "
            "spread of ray directions set in the simulation (drawn per 30-minute window, 3-4 mrad, drifting "
            "0.1 mrad per 10 min). Unblocked: every photo (all splits); blocked: the randomly and worst-case "
            "blocked training photos. Photos without an estimate (light leaves the plate) left out.", "", *lines]
    (OUT / "SUN_ESTIMATE_PAPER.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sun":
    fig_sun_estimate_paper()


def fig_sun_error_paper() -> None:
    """Paper figure (2026-11-23): signed error of the per-photo sun estimate (estimated - true)
    by share of blocked light, simulated 30 heliostats."""
    from blocking_study.sun_match import SIM_30

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
    rows = [r for h in SIM_30 for r in json.loads((OUT / "sim" / f"{h}.json").read_text()).values()
            if not r.get("no_estimate") and 1.001 < r["est"] < 9.99]  # no estimate or at a search bound: left out
    bins = [("Unbl.", None, None), ("0-10", 0, 10), ("10-20", 10, 20), ("20-40", 20, 40), (">40", 40, 101)]
    data = [[r["est"] - r["true"] for r in rows if _in(r, lo, hi)] for _, lo, hi in bins]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.axhline(0, color="k", lw=0.8, zorder=1)
    cols = ["#9a9a9a"] + ["#4c72b0"] * 4
    for k, (d, c) in enumerate(zip(data, cols)):
        b = ax.boxplot([d], positions=[k], widths=0.55, showfliers=False, patch_artist=True,
                       medianprops=dict(color="k", lw=1.1), whiskerprops=dict(color="0.35", lw=0.8),
                       capprops=dict(color="0.35", lw=0.8))
        b["boxes"][0].set(facecolor=c, edgecolor="0.35", lw=0.8, zorder=2)
    ax.set_xticks(range(len(bins)), [f"{lab}\n(n={len(d)})" for (lab, *_), d in zip(bins, data)])
    ax.set_xlabel("Share of blocked light [%]")
    ax.set_ylabel(r"Estimated $-$ true $\sigma_\mathrm{sun}$ [mrad]")
    ax.set_ylim(-0.45, 0.45)
    ax.set_yticks([-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax.set_title("Error of the estimated sun size, simulated photos", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"sun_error_paper.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    lines = ["| Blocked light | n | median error | 25th | 75th | median abs. error | 95th pct abs. | > 0.3 mrad |",
             "|---|---|---|---|---|---|---|---|"]
    for (lab, *_), d in zip(bins, data):
        d = np.asarray(d)
        lines.append(f"| {lab} | {len(d)} | {np.median(d):+.3f} | {np.percentile(d, 25):+.3f} | "
                     f"{np.percentile(d, 75):+.3f} | {np.median(abs(d)):.3f} | {np.percentile(abs(d), 95):.3f} | "
                     f"{100 * np.mean(abs(d) > 0.3):.1f} % |")
    text = ["# Paper figure `sun_error_paper.pdf/png`", "",
            f"Simulated 30 heliostats ({', '.join(SIM_30)}). Error = per-photo estimate minus the true sun size "
            "sigma_sun: the standard deviation of the Gaussian angular spread of the ray directions around the sun "
            "direction, which stands for the sun disk and its halo together (set in the simulation). Unbl.: every photo, unblocked "
            "(all splits); blocked bins: randomly and worst-case blocked training photos by their share of blocked "
            "light. Boxes: quartiles; whiskers 1.5 IQR; no outliers drawn. Photos without an "
            "estimate or with the estimate at a search bound (1 or 10 mrad; light leaves the plate) left out.", "", *lines]
    (OUT / "SUN_ERROR_PAPER.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sun_error":
    fig_sun_error_paper()
