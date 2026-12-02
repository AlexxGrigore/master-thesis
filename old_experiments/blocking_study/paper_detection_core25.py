"""Paper detection numbers with the difference score (25 % core), next to the paper's z_max detector.

Reads the scores of ``gain_core_field.py`` (draws 0-3; no new rendering). Per heliostat and draw:

  50 % blocked  blocked photos of p50 (scored as the random-tilt variant, nested: p90 for BA72) and the
                unblocked photos of p50 (scored as clean), train and test
  worst case    pmax90 train: blocked photos and its unblocked photos (clean)
  real          all real photos (one set per heliostat)

Reference limit (the paper's rule, can be changed later): for draw d, the 99th percentile of the unblocked
TRAIN scores of the other draws. z_max numbers: the pipeline's own flags (pipeline_summary.json), same draws.

Usage: python paper_detection_core25.py   -> core_field/paper_detection/{RESULTS.md, score_distributions.png}
"""
import json
import pathlib

import numpy as np

import gain_core_field as g

HIDS = ("BA72", "BF39", "AX39", "AM38")
DRAWS = (0, 1, 2, 3)
LEVELS = ("0.0", "0.25")
OUT = g.OUT_ROOT / "paper_detection"


def rv(hid):
    return "p90" if hid == "BA72" else "p50"


def load(hid):
    rows = {}
    for x in g.all_rows(hid):
        rows[(x["kind"], x["draw"], x["split"], x["k"])] = {lv: x["scores"][lv]["gain"] for lv in g.LEVELS}
    return rows


def truth(hid, d, variant, split):
    return json.loads((g.SYN / f"{g.tag(hid)}_s{d}" / variant / f"truth_{split}.json").read_text())


def sets(hid, rows):
    """{(case, split, d): (blocked scores per level, unblocked scores per level)}."""
    out = {}
    for d in DRAWS:
        for case, variant, splits in (("50 %", "p50", ("train", "test")), ("worst", "pmax90", ("train",))):
            for s in splits:
                blk, unb = {lv: [] for lv in g.LEVELS}, {lv: [] for lv in g.LEVELS}
                for t in truth(hid, d, variant, s):
                    kind = (variant if variant == "pmax90" else rv(hid)) if t["blocked"] else "clean"
                    sc = rows[(kind, d, s, t["train_index"])]
                    for lv in g.LEVELS:
                        (blk if t["blocked"] else unb)[lv].append(sc[lv])
                out[(case, s, d)] = (blk, unb)
    return out


def limits(rows):
    lim = {}
    for d in DRAWS:
        for lv in g.LEVELS:
            vals = [v[lv] for (kind, dd, s, _), v in rows.items() if kind == "clean" and s == "train" and dd != d
                    and dd in DRAWS]
            lim[(d, lv)] = float(np.quantile(vals, 0.99))
    return lim


def zmax(hid):
    out = {}
    for d in DRAWS:
        base = g.SYN / f"{g.tag(hid)}_s{d}"
        for case, f, key in (("50 %", base / "pipeline_summary.json", "p50"),
                             ("worst", base / "pmax90" / "pipeline_summary.json", None)):
            s = json.loads(f.read_text())
            v = s[key or list(s)[0]]
            for sp in ("train", "test"):
                if sp in v and not (case == "worst" and sp == "test"):
                    out[(case, sp, d)] = (v[sp]["caught"], v[sp]["blocked"], v[sp]["false_alarms"])
    return out


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Paper detection: difference score (25 % core) vs the paper's z_max", "",
          "Draws 0-3 per heliostat. Caught = blocked photos over the limit; false alarms = unblocked photos over the "
          "limit, summed over draws. Reference limit per draw: 99th percentile of the unblocked train scores of the "
          "other three draws (the paper's rule; can be changed, the scores are saved). z_max = the paper's detector "
          "on the same photos. Real = share of the heliostat's real photos over the limit (mean over the 4 limits).",
          "", "| Heliostat | Set | z_max (paper) | Full image | 25 % core |", "|---|---|---|---|---|"]
    fig, axes = plt.subplots(len(HIDS), 1, figsize=(8, 2.3 * len(HIDS)), sharex=False)
    for ax, hid in zip(axes, HIDS):
        rows = load(hid)
        ss, lim, zm = sets(hid, rows), limits(rows), zmax(hid)
        real = [v for (kind, *_), v in rows.items() if kind == "real_photos"]
        for case, s in (("50 %", "train"), ("50 %", "test"), ("worst", "train")):
            cells = []
            c = [zm[(case, s, d)] for d in DRAWS]
            cells.append(f"{sum(x[0] for x in c)}/{sum(x[1] for x in c)}, FA {sum(x[2] for x in c)}")
            for lv in LEVELS:
                caught = sum(int(np.sum(np.array(ss[(case, s, d)][0][lv]) > lim[(d, lv)])) for d in DRAWS)
                nb = sum(len(ss[(case, s, d)][0][lv]) for d in DRAWS)
                fa = sum(int(np.sum(np.array(ss[(case, s, d)][1][lv]) > lim[(d, lv)])) for d in DRAWS)
                nu = sum(len(ss[(case, s, d)][1][lv]) for d in DRAWS)
                cells.append(f"{caught}/{nb}, FA {fa}/{nu}")
            md.append(f"| {hid} | {case} {s} | " + " | ".join(cells) + " |")
        rr = [f"{np.mean([np.mean([v[lv] > lim[(d, lv)] for v in real]) for d in DRAWS]) * 100:.0f} %" for lv in LEVELS]
        zr = [x["z_max"] for sp in g.SPLITS for x in json.loads(
            (g.SYN / f"{g.tag(hid)}_s0" / "real_photos" / f"scores_{sp}.json").read_text())]
        zl = [json.loads((g.SYN / (f"{g.tag(hid)}_limit.json" if d == 0 else f"{g.tag(hid)}_limit_s{d}.json"))
                         .read_text())["limit"] for d in DRAWS]
        zr_pct = np.mean([np.mean(np.array(zr) > lz) for lz in zl]) * 100
        md.append(f"| {hid} | real photos (n={len(real)}) | {zr_pct:.0f} % | {rr[0]} | {rr[1]} |")

        # score distributions, 25 % core
        lv = "0.25"
        groups = {
            "unblocked (sim)": [v[lv] for (kind, d, *_), v in rows.items() if kind == "clean" and d in DRAWS],
            "50 % set, blocked": [x for (case, s, d), (b, _) in ss.items() if case == "50 %" for x in b[lv]],
            "worst case": [x for (case, s, d), (b, _) in ss.items() if case == "worst" for x in b[lv]],
            "real": [v[lv] for v in real]}
        colors = {"unblocked (sim)": "#0072B2", "50 % set, blocked": "#D55E00", "worst case": "#8B0000",
                  "real": "#7B4FC0"}
        allv = np.concatenate([np.array(v) for v in groups.values()])
        lt = 1e-5
        tr = lambda x: np.sign(x) * np.log10(1 + np.abs(x) / lt)  # noqa: E731
        bins = np.linspace(tr(allv).min(), tr(allv).max(), 60)
        for name, v in groups.items():
            ax.hist(tr(np.array(v)), bins=bins, histtype="step", lw=1.8, density=True, color=colors[name],
                    label=f"{name} (n={len(v)})")
        for d in DRAWS:
            ax.axvline(tr(lim[(d, lv)]), color="grey", ls=":", lw=1)
        ax.set_title(f"{hid}: difference score, 25 % core (dotted: limit per draw)", fontsize=10)
        ticks = np.array([-1e-3, -1e-4, -1e-5, 0, 1e-5, 1e-4, 1e-3, 1e-2])
        ax.set_xticks(tr(ticks), [f"{t:g}" for t in ticks])
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    axes[-1].set_xlabel("difference score (symmetric log)")
    fig.tight_layout()
    fig.savefig(OUT / "score_distributions.png", dpi=150)
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
