"""A detector score that real photos can pass: how far a photo's spot rotation sits from its own heliostat's nearby photos.

Same steps for every photo, simulated or real: sun-size fit, off-diagonal covariance term in the prediction's axes
(blocking moves it, the real spot's extra roundness does not), minus the median of the same heliostat's K photos nearest
in sun direction, absolute value. The limit is the 99th percentile of simulated unblocked photos, as in the paper.
Real photos with a simulated shadow are the check that a blocked real photo would still stand out.

Output: new_outputs/realdata_controls/core_edge/local_reference/ (RESULTS.md, scores.npz).
"""

from __future__ import annotations

import json

import numpy as np
from scipy import stats as st

import covariance_pattern as cp
import injected_real_check as ic

OUT = ic.RAW.parent / "local_reference"
K_VALUES = (3, 5, 8)


def table(hid: str, variant: str, splits: tuple[str, ...], name: str, far: bool) -> tuple[np.ndarray, np.ndarray]:
    """Off-diagonal term and sun direction of every photo."""
    tg = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
    c = json.loads((ic.ROOT / "new_outputs" / "realdata_controls" / f"{hid}.json").read_text()) if far else None
    photos = []
    for f in splits:
        keep = np.array([x["max_possible_pct"] < 4 for x in c if ic.FOLDER[x["split"]] == f]) if far else None
        photos += ic.load_group(hid, variant, f, keep)
    sun = ic.sun_directions(tg, hid, variant, name, photos)
    return np.array([cp.frame(p)["d"][2] for p in photos]), sun


def local(v: np.ndarray, sun: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros(len(v))
    for i in range(len(v)):
        ang = np.arccos(np.clip(sun[i] @ sun.T, -1, 1))
        ang[i] = np.inf
        out[i] = v[i] - np.median(v[np.argsort(ang)[:k]])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = json.loads((ic.BASE / "real_injected" / "injected.json").read_text())
    bl = np.array([x["blocked"] for x in log])
    pct = np.array([x["true_pct"] for x in log])
    T = {"sim clean": table("BA72", "clean", ("train",), "base", False),
         "sim mixed": table("BA72", "p50", ("train",), "base", False),
         "real none": table("BA72", "real_photos", ("train",), "base", False),
         "real mixed": table("BA72", "real_injected", ("train",), "inj", False)}
    T["real none"] = (T["real none"][0][:len(log)], T["real none"][1][:len(log)])
    ctrl = {h: table(h, "real_photos", ("train", "test", "val"), h, h in ic.FAR) for h in ic.CONTROLS}
    auc = lambda a, b: float(st.mannwhitneyu(a, b).statistic / (len(a) * len(b)))  # noqa: E731
    L = ["# Spot rotation against the heliostat's own nearby photos", "",
         "Score = |off-diagonal - median of the K photos nearest in sun direction|. Limit = 99th percentile of simulated "
         "unblocked. BA72: 49 photos, 24 blocked (simulated) or with the simulated shadow (real).", "",
         "| K | limit | sim unblocked median | sim blocked median | sim blocked over limit | sim false alarms in mixed set | "
         "real unblocked median | real unblocked over limit | real BA72 median | real BA72 over limit | real shadow median | "
         "real shadow over limit | real no-shadow in same set over limit | AUC sim | AUC real shadow |",
         "|" + "---|" * 15]
    save = {}
    for k in K_VALUES:
        s = {n: np.abs(local(*t, k)) for n, t in T.items()}
        c = np.concatenate([np.abs(local(*ctrl[h], k)) for h in ic.CONTROLS])
        lim = float(np.quantile(s["sim clean"], 0.99))
        over = lambda a: 100 * (a > lim).mean()  # noqa: E731
        sb, sn, rb, rn = s["sim mixed"][bl], s["sim mixed"][~bl], s["real mixed"][bl], s["real mixed"][~bl]
        L.append(f"| {k} | {lim:.3f} | {np.median(s['sim clean']):.3f} | {np.median(sb):.3f} | {over(sb):.0f} % | {over(sn):.0f} % | "
                 f"{np.median(c):.3f} | {over(c):.0f} % | {np.median(s['real none']):.3f} | {over(s['real none']):.0f} % | "
                 f"{np.median(rb):.3f} | {over(rb):.0f} % | {over(rn):.0f} % | {auc(sb, sn):.2f} | {auc(rb, rn):.2f} |")
        save.update({f"{k}__{n}": v for n, v in s.items()})
        save[f"{k}__control"] = c
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    np.savez(OUT / "scores.npz", blocked=bl, pct=pct, **save)


if __name__ == "__main__":
    main()
