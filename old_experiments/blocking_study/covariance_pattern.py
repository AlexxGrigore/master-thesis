"""How do real spot covariances differ from simulated ones after the sun-size fit, on photos that cannot be blocked?

Uses the images captured by core_edge_check.py (no rendering). For each photo the photo's covariance is written in the
prediction's own axes: long-axis width change, short-axis width change and off-diagonal (rotation) term, all relative.
Looks for a pattern three ways: size and sign per heliostat, share of the variation between versus within heliostats,
and how well sun position and spot shape predict it on a heliostat left out. The same numbers for simulated clean and
blocked photos, and for BA72's real photos with a simulated shadow, show whether blocking looks different.

Output: new_outputs/realdata_controls/core_edge/covariance/ (RESULTS.md, covariance_pattern.png).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

import injected_real_check as ic  # noqa: E402

OUT = ic.RAW.parent / "covariance"
NAMES = ("long axis", "short axis", "off-diagonal")


def frame(p: dict) -> dict:
    x, y = p["x"], p["y"]
    def mat(img):
        c = ic.moments(img, x, y)[1]
        return np.array([[c[0], c[2] / np.sqrt(2)], [c[2] / np.sqrt(2), c[1]]])
    P, G = mat(p["pred"]), mat(p["gt"])
    lam, V = np.linalg.eigh(P)
    lam, V = lam[::-1], V[:, ::-1]
    C = V.T @ G @ V
    d = np.array([C[0, 0] / lam[0] - 1, C[1, 1] / lam[1] - 1, C[0, 1] / np.sqrt(lam[0] * lam[1])])
    rel = np.array([G[0, 0] / P[0, 0] - 1, G[1, 1] / P[1, 1] - 1, (G[0, 1] - P[0, 1]) / np.sqrt(P[0, 0] * P[1, 1])])
    return {"d": d, "enu": rel, "ellip": float(np.sqrt(lam[0] / lam[1])),
            "angle": float(np.degrees(np.arctan2(V[1, 0], V[0, 0])) % 180), "size": float(np.sqrt(lam[0] * lam[1])),
            "bigdiff": float(np.linalg.norm(G - P) / np.linalg.norm(P))}


def group(hid: str, variant: str, tag: str, name: str, keep_far: bool = False) -> list[dict]:
    out = []
    if keep_far:
        c = json.loads((ic.ROOT / "new_outputs" / "realdata_controls" / f"{hid}.json").read_text())
    for f in (("train", "test", "val") if variant == "real_photos" and name != "base" else ("train",)):
        keep = None
        if keep_far:
            keep = np.array([x["max_possible_pct"] < 4 for x in c if ic.FOLDER[x["split"]] == f])
        out += ic.load_group(hid, variant, f, keep)
    sun = ic.sun_directions(tag, hid, variant, "base" if name in ("base", "inj", "sim") else name, out)
    res = []
    for p, s in zip(out, sun):
        r = frame(p)
        r.update(hid=hid, k=p["k"], el=float(np.degrees(np.arcsin(-s[2]))), az=float(np.degrees(np.arctan2(-s[0], -s[1])) % 360))
        res.append(r)
    return res


def features(rows: list[dict], sunfit: np.ndarray) -> np.ndarray:
    el, az = np.array([r["el"] for r in rows]), np.radians([r["az"] for r in rows])
    ang = np.radians([r["angle"] for r in rows])
    return np.column_stack([np.ones(len(rows)), el / 30, np.sin(az), np.cos(az), sunfit / 3, [r["ellip"] for r in rows],
                            [r["size"] for r in rows], np.cos(2 * ang), np.sin(2 * ang)])


def sunfit_of(rows: list[dict], hid: str, variant: str, splits: tuple[str, ...], keep_all: list[dict]) -> np.ndarray:
    """Fitted sun size per row, by (split order, k)."""
    z = [np.load(ic.RAW / f"{hid}_{variant}_{f}.npz")["sun"] for f in splits]
    out, fi, last = [], 0, -1
    for r in rows:
        if r["k"] <= last:
            fi += 1
        last = r["k"]
        out.append(z[fi][r["k"]])
    return np.array(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for h in ic.CONTROLS:
        data[h] = group(h, "real_photos", f"{h.lower()}_real", h, keep_far=h in ic.FAR)
        for r, s in zip(data[h], sunfit_of(data[h], h, "real_photos", ("train", "test", "val"), data[h])):
            r["sunfit"] = float(s)
    base = group("BA72", "real_photos", "ba72_hr", "base")
    inj = group("BA72", "real_injected", "ba72_hr", "inj")
    clean = group("BA72", "clean", "ba72_hr", "sim")
    p50 = group("BA72", "p50", "ba72_hr", "sim")
    for g, v in ((base, "real_photos"), (inj, "real_injected"), (clean, "clean"), (p50, "p50")):
        s = np.load(ic.RAW / f"BA72_{v}_train.npz")["sun"]
        for r in g:
            r["sunfit"] = float(s[r["k"]])
    log = json.loads((ic.BASE / "real_injected" / "injected.json").read_text())
    blocked = np.array([x["blocked"] for x in log])
    D = lambda rows, key="d": np.array([r[key] for r in rows])  # noqa: E731

    L = ["# Real versus simulated covariance after the sun-size fit, photos that cannot be blocked", "",
         "Relative change of the photo's covariance against the prediction, in the prediction's own axes (+0.10 = 10 % "
         "more variance along that axis).", "", "## Per group, median (sd)", "",
         "| photos | n | long axis | short axis | off-diagonal |", "|---|---|---|---|---|"]
    rows_print = [(h, data[h]) for h in ic.CONTROLS] + [("BA72 real", base), ("BA72 real, shadowed", [r for r, b in zip(inj, blocked) if b]),
                                                         ("simulated clean", clean), ("simulated blocked", [r for r, b in zip(p50, blocked) if b])]
    for n, g in rows_print:
        d = D(g)
        L.append(f"| {n} | {len(g)} | " + " | ".join(f"{np.median(d[:, j]):+.3f} ({d[:, j].std():.3f})" for j in range(3)) + " |")
    ctrl = [r for h in ic.CONTROLS for r in data[h]]
    d, hid = D(ctrl), np.array([r["hid"] for r in ctrl])
    L += ["", "## Between versus within heliostats", "", "| part | sd of heliostat means | sd within a heliostat | share between |", "|---|---|---|---|"]
    for j, n in enumerate(NAMES):
        means = np.array([d[hid == h, j].mean() for h in ic.CONTROLS])
        within = np.sqrt(np.mean([d[hid == h, j].var() for h in ic.CONTROLS]))
        L.append(f"| {n} | {means.std():.3f} | {within:.3f} | {100 * means.var() / (means.var() + within ** 2):.0f} % |")
    L += ["", "## Correlations with what we know, within a heliostat (pooled after removing each heliostat's mean)", "",
          "| part | sun elevation | sun azimuth (sin) | sun azimuth (cos) | fitted sun size |", "|---|---|---|---|---|"]
    def within(a):
        out = a.astype(float).copy()
        for h in ic.CONTROLS:
            out[hid == h] -= out[hid == h].mean()
        return out
    el, az = np.array([r["el"] for r in ctrl]), np.radians([r["az"] for r in ctrl])
    sf = np.array([r["sunfit"] for r in ctrl])
    for j, n in enumerate(NAMES):
        y = within(d[:, j])
        L.append(f"| {n} | " + " | ".join(f"{st.spearmanr(within(v), y)[0]:+.2f}" for v in (el, np.sin(az), np.cos(az), sf)) + " |")
    X = features(ctrl, sf)
    L += ["", "## Can it be predicted? Sun position, fitted sun size and spot shape, heliostat left out", "",
          "| part | R2, heliostat left out | R2, fitted and tested on the same heliostat (half the photos each) |", "|---|---|---|"]
    def ridge(A, b):
        return np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ b)
    pred_lo = np.zeros_like(d)
    for h in ic.CONTROLS:
        m = hid == h
        pred_lo[m] = X[m] @ ridge(X[~m], d[~m])
    pred_own = np.zeros_like(d)
    rng = np.random.default_rng(0)
    for h in ic.CONTROLS:
        idx = rng.permutation(np.flatnonzero(hid == h))
        for a, b in ((idx[::2], idx[1::2]), (idx[1::2], idx[::2])):
            pred_own[b] = X[b] @ ridge(X[a], d[a])
    for j, n in enumerate(NAMES):
        r2a = 1 - ((d[:, j] - pred_lo[:, j]) ** 2).sum() / ((d[:, j] - d[:, j].mean()) ** 2).sum()
        r2b = 1 - ((d[:, j] - pred_own[:, j]) ** 2).sum() / ((d[:, j] - d[:, j].mean()) ** 2).sum()
        L.append(f"| {n} | {r2a:+.2f} | {r2b:+.2f} |")
    sim_b = D([r for r, b in zip(p50, blocked) if b])
    sim_c = D([r for r, b in zip(p50, blocked) if b] and [r for r, b in zip(clean, blocked) if b])
    delta_sim = sim_b - sim_c
    delta_real = D([r for r, b in zip(inj, blocked) if b]) - D([r for r, b in zip(base, blocked) if b])
    L += ["", "## What a shadow does to the same photo", "", "| | long axis | short axis | off-diagonal |", "|---|---|---|---|",
          "| simulated, blocked minus clean, median (sd) | " + " | ".join(f"{np.median(delta_sim[:, j]):+.3f} ({delta_sim[:, j].std():.3f})" for j in range(3)) + " |",
          "| real, shadow minus none, median (sd) | " + " | ".join(f"{np.median(delta_real[:, j]):+.3f} ({delta_real[:, j].std():.3f})" for j in range(3)) + " |",
          "| real unblocked scatter, sd after the own-heliostat prediction | " + " | ".join(f"{(d[:, j] - pred_own[:, j]).std():.3f}" for j in range(3)) + " |"]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    colors = {"real unblocked": "#E8A317", "real BA72": "#7A4FBF", "simulated clean": "#00A6D6", "simulated blocked": "#C8102E"}
    sets = {"real unblocked": d, "real BA72": D(base), "simulated clean": D(clean), "simulated blocked": sim_b}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (i, j) in zip(axes[:2], ((0, 1), (0, 2))):
        for n, v in sets.items():
            ax.scatter(v[:, i], v[:, j], s=16, alpha=0.7, color=colors[n], label=n, linewidths=0)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_xlabel(f"{NAMES[i]}: photo vs prediction")
        ax.set_ylabel(f"{NAMES[j]}: photo vs prediction")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Difference after the sun-size fit")
    axes[1].set_title("Rotation term")
    ax = axes[2]
    for k, h in enumerate(ic.CONTROLS):
        v = np.array([r["d"][1] for r in data[h]])
        ax.scatter([r["el"] for r in data[h]], v, s=14, alpha=0.7, label=h, linewidths=0)
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("sun elevation [deg]")
    ax.set_ylabel("short axis: photo vs prediction")
    ax.set_title("Against sun elevation")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "covariance_pattern.png", dpi=170)


if __name__ == "__main__":
    main()
