"""Statistics of the BA72 v3 runs (ba72_hr_v3): new_outputs/BA72/ba72_hr_v3/RESULTS.md + share_curve.png.

Value per arm and draw = median pointing error over the 20 final-test cases [mrad].
Tests (agreed plan): paired t-test over draws, removal vs kept and modelling vs kept, per share and one
combined test on the gain averaged over the shares; the aimed-elsewhere case on its own. Clean training is
shown as the reference only (no test). Detection, sun-size and fit accuracy are descriptive and unchanged
from the 8-draw run (same photos and pipeline), so they are copied from new_outputs/BA72/ba72_hr/RESULTS.md.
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
from scipy import stats as st  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
HID = sys.argv[1] if len(sys.argv) > 1 else "BA72"   # python hr_v3_stats_ba72.py [BF39 | AX39 | AM38]
RUNS = ROOT / "outputs" / "new_mapping_function" / f"{HID.lower()}_hr_v3"
OUT = ROOT / "new_outputs" / HID / f"{HID.lower()}_hr_v3"
OLD = ROOT / "new_outputs" / "BA72" / "ba72_hr" / "RESULTS.md"
DATA = ROOT / "datasets" / "synthetic"
SHARES = (10, 30, 50, 70, 90) if HID == "BA72" else (50,)
DRAWS = range(8 if HID == "BA72" else 5)
COL = {"clean": "#009E73", "kept": "#D55E00", "removal": "#CC79A7", "modelling": "#0072B2"}


def load() -> dict[str, dict[int, float]]:
    res: dict[str, dict[int, float]] = {}
    for p in RUNS.glob("s*/*/results.json"):
        r = json.loads(p.read_text())
        res.setdefault(r["arm"], {})[r["draw"]] = float(np.median(r["methods"]["stage2"]["axis_hit_mrad"]))
    return res


def paired(res, a: str, b: str) -> dict | None:
    ds = sorted(set(res.get(a, {})) & set(res.get(b, {})))
    if len(ds) < 3:
        return None
    d = np.array([res[a][k] - res[b][k] for k in ds])
    return {"n": len(ds), "mean": d.mean(), "p": st.ttest_1samp(d, 0).pvalue, "better": int((d < 0).sum())}


def combined(res, fix: str) -> dict | None:
    """One test: per draw, the gain of `fix` over kept averaged over the shares (draws with every share)."""
    ds = [k for k in DRAWS if all(k in res.get(f"{fix}{p}", {}) and k in res.get(f"hB{p}", {}) for p in SHARES)]
    if len(ds) < 3:
        return None
    d = np.array([np.mean([res[f"{fix}{p}"][k] - res[f"hB{p}"][k] for p in SHARES]) for k in ds])
    return {"n": len(ds), "mean": d.mean(), "p": st.ttest_1samp(d, 0).pvalue, "better": int((d < 0).sum())}


def fmt(t: dict | None) -> str:
    if t is None:
        return "- | - | - | -"
    return f"{t['mean']:+.3f} | {t['p']:.4f} | {t['better']}/{t['n']} | {t['n']}"


def mean(res, arm: str) -> str:
    v = list(res.get(arm, {}).values())
    return f"{np.mean(v):.3f}" + (f" ({len(v)})" if len(v) < len(DRAWS) else "") if v else "-"


def pipeline_sections() -> list[str]:
    """Detection, detection curve, sun-size and fit accuracy of an extra heliostat, pooled over its draws."""
    h = HID.lower()
    c = b = fa = n = 0
    curve, fits, sun = {}, [], {"clean": [], "blocked": []}
    for d in DRAWS:
        R = DATA / f"{h}_hr_s{d}"
        s = json.loads((R / "pipeline_summary.json").read_text())["p50"]
        for sp in ("train", "test"):
            c, b = c + s[sp]["caught"], b + s[sp]["blocked"]
            fa, n = fa + s[sp]["false_alarms"], n + s[sp]["n"] - s[sp]["blocked"]
        for x in json.loads((R / "curve_summary.json").read_text())["rows"]:
            k, m = curve.get(x["level"], (0, 0))
            curve[x["level"]] = (k + x["flagged"], m + x["n"])
        fits += [abs(x["fit_pct"] - x["true_pct"]) for x in
                 json.loads((R / "p50" / "blocker_spec_fitted.json").read_text())["samples"] if x["truly_blocked"]]
        for label, var, pick in (("clean", "clean", lambda t: True), ("blocked", "p50", lambda t: t["blocked"])):
            for sp in ("train", "test"):
                tr = json.loads((R / var / f"truth_{sp}.json").read_text())
                scp = R / var / f"scores_{sp}.json"
                if not scp.exists():
                    continue
                sc = {x["train_index"]: x for x in json.loads(scp.read_text())}
                sun[label] += [sc[t["train_index"]]["sun_fit_mrad"] - t["sun_mrad"] for t in tr
                               if pick(t) and t["train_index"] in sc]
    L = ["", "## Detection on the 50 % dataset (train + selection, pooled over draws)", "",
         f"Blocked photos caught: {c}/{b} ({100 * c / max(b, 1):.1f} %); false alarms: {fa}/{n} "
         f"({100 * fa / max(n, 1):.1f} %).", "",
         "## Detection rate vs blocked light (train photos, pooled)", "", "| blocked light | flagged | rate |",
         "|---|---|---|"]
    L += [f"| {lv:.0f} % | {k}/{m} | {100 * k / m:.0f} % |" for lv, (k, m) in sorted(curve.items()) if m]
    L += ["", "## Sun-size and fit accuracy (pooled)", "",
          f"Sun-size error, median: clean {np.median(sun['clean']):+.3f} mrad (n {len(sun['clean'])}), "
          f"blocked {np.median(sun['blocked']):+.3f} mrad (n {len(sun['blocked'])}).", "",
          f"Fitted blocked share, median |error|: {np.median(fits):.1f} points (n {len(fits)})."]
    return L


def main() -> None:
    res = load()
    OUT.mkdir(parents=True, exist_ok=True)
    n_model = min(len(res.get(f"hF{p}", {})) for p in SHARES)
    L = [f"# {HID} blocking study, final training settings (v3), {len(DRAWS)} draws", "",
         "Photos and pipeline 100x100 x 10 rays; training 25x25 x 10, batch size 1 in every arm, translations and "
         "base position frozen in Stage 2, 500 epochs with a cosine learning rate, best epoch (from epoch 50) on the "
         "clean selection split; the final test is clean. Only the training photos are blocked. Value per draw = "
         "median pointing error over the 20 final-test cases [mrad].", ""]
    if n_model < 8:
        L += [f"**Partial: the modelling arms have {n_model}-{max(len(res.get(f'hF{p}', {})) for p in SHARES)} of 8 "
              "draws so far (count in brackets); their tests use the draws available.**", ""]
    L += ["## Pointing error, mean over draws [mrad]", "",
          f"Clean training (reference): **{mean(res, 'hA')}**", "",
          "| share blocked | kept | removal | modelling |", "|---|---|---|---|"]
    for p in SHARES:
        L.append(f"| {p} % | {mean(res, f'hB{p}')} | {mean(res, f'hD{p}')} | {mean(res, f'hF{p}')} |")
    if "hB4" in res:
        L.append(f"| 50 %, neighbours aimed elsewhere | {mean(res, 'hB4')} | {mean(res, 'hD4')} | {mean(res, 'hF4')} |")
    L += ["", "## Paired t-tests against keeping the blocked photos", "",
          "Difference = fix minus kept (negative = the fix lowers the error).", "",
          "| comparison | mean difference [mrad] | paired t p | fix better in | draws |", "|---|---|---|---|---|"]
    if len(SHARES) > 1:
        L.append(f"| **removal, all shares combined** | {fmt(combined(res, 'hD'))} |")
        L.append(f"| **modelling, all shares combined** | {fmt(combined(res, 'hF'))} |")
    if "hB4" in res:
        L.append(f"| **removal, neighbours aimed elsewhere** | {fmt(paired(res, 'hD4', 'hB4'))} |")
        L.append(f"| **modelling, neighbours aimed elsewhere** | {fmt(paired(res, 'hF4', 'hB4'))} |")
    for p in SHARES:
        L.append(f"| removal, {p} % | {fmt(paired(res, f'hD{p}', f'hB{p}'))} |")
    for p in SHARES:
        L.append(f"| modelling, {p} % | {fmt(paired(res, f'hF{p}', f'hB{p}'))} |")
    if "hBM" in res:
        lv = [float(np.median(json.loads((DATA / f"{HID.lower()}_hr_s{d}" / "pmax90" / "levels.json").read_text())
                              ["blocked_pct"])) for d in DRAWS]
        L += ["", "## Maximum blocking: 90 % of the training photos, each at its own maximum", "",
              f"Blocked share per photo, median over draws: {np.median(lv):.0f} % (per draw "
              + ", ".join(f"{x:.0f}" for x in lv) + " %).", "",
              "| clean | kept | removal | modelling |", "|---|---|---|---|",
              f"| {mean(res, 'hA')} | {mean(res, 'hBM')} | {mean(res, 'hDM')} | {mean(res, 'hFM')} |", "",
              "| comparison | mean difference [mrad] | paired t p | fix better in | draws |", "|---|---|---|---|---|",
              f"| **removal vs kept** | {fmt(paired(res, 'hDM', 'hBM'))} |",
              f"| **modelling vs kept** | {fmt(paired(res, 'hFM', 'hBM'))} |"]
    L += ["", "Combined = one test per fix: per draw, its gain averaged over the 5 shares. The per-share rows are "
          "supporting detail and are not corrected for multiple comparisons.", "",
          "## Per draw [mrad]", "", "| arm | " + " | ".join(f"d{d}" for d in DRAWS) + " |",
          "|---|" + "---|" * len(DRAWS)]
    for a in (["hA"] + [f"{f}{p}" for f in ("hB", "hD", "hF") for p in SHARES] + (["hB4", "hD4", "hF4"] if "hB4" in res else [])
              + (["hBM", "hDM", "hFM"] if "hBM" in res else [])):
        L.append(f"| {a} | " + " | ".join(f"{res[a][d]:.3f}" if d in res.get(a, {}) else "-" for d in DRAWS) + " |")
    if HID == "BA72":
        old = OLD.read_text()
        for head in ("## Detection on the datasets", "## R3: detection rate", "## R2: sun-size", "## R4: pattern"):
            m = re.search(re.escape(head) + r".*?(?=\n## |\Z)", old, re.S)
            if m:
                L += ["", m.group(0).strip().replace("## ", "## (unchanged, same photos) ", 1)]
    else:
        L += pipeline_sections()
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    a = np.array(list(res.get("hA", {}).values()))
    ax.axhline(a.mean(), color=COL["clean"], lw=2, label="clean training")
    for key, prefix, marker in (("kept", "hB", "o"), ("removal", "hD", "s"), ("modelling", "hF", "^")):
        xs = [p for p in SHARES if res.get(f"{prefix}{p}")]
        ax.plot(xs, [np.mean(list(res[f"{prefix}{p}"].values())) for p in xs], marker=marker, lw=2,
                color=COL[key], label=key)
    ax.set_xticks(SHARES)
    ax.set_xlabel("share of training photos blocked [%]")
    ax.set_ylabel("pointing error [mrad], mean over draws")
    ax.set_ylim(0, None)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "share_curve.png", dpi=150)


if __name__ == "__main__":
    main()
