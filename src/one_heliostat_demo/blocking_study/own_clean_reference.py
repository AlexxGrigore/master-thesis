"""Real data: detect blocking against the heliostat's OWN clean photos instead of other heliostats.

The detector score of a real photo is dominated by the model's spot-shape mismatch, which differs per heliostat
and changes with sun position (realdata_controls.py). Here each far heliostat (BA28, BE35, BE25) is its own
reference: its photos where the geometry allows no blocking (max possible < 4 %) give the expected score at a
sun position, and every photo is scored by how far it lies above that expectation (a robust z over the clean
photos' leave-one-out residuals). Two references: the mean of the K clean photos nearest in sun direction, and a
linear model in sun elevation and azimuth.

No ground truth exists on real photos, so the check is indirect: if the residual measures blocking, it must rise
with the most blocking the geometry allows (Spearman > 0) and separate photos that can be heavily blocked
(>= 20 %) from the clean ones (AUC > 0.5). The raw score is shown for comparison. Uses the scores already in
new_outputs/realdata_controls/<HID>.json (no rendering). BA72 has no photo under 4 % and cannot be tested.

Output: new_outputs/realdata_controls/own_reference/ (RESULTS.md, own_reference.png).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "new_outputs" / "realdata_controls"
OUT = SRC / "own_reference"
HELIOSTATS = ("BA28", "BE35", "BE25")
CLEAN_PCT, HEAVY_PCT, K = 4.0, 20.0, 5
FEATURES = ("z_max", "covariance_sun_proj", "registered_l1")


def sun_vec(az: np.ndarray, el: np.ndarray) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], 1)


def expected_knn(v: np.ndarray, y: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Mean score of the K clean photos nearest in sun direction (a photo never uses itself)."""
    ang = np.arccos(np.clip(v @ v[clean].T, -1, 1))
    idx = np.flatnonzero(clean)
    ang[idx, np.arange(len(idx))] = np.inf
    near = np.argsort(ang, 1)[:, :K]
    return y[clean][near].mean(1)


def expected_linear(az: np.ndarray, el: np.ndarray, y: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Least squares in (1, el, sin az, cos az) on the clean photos; clean photos left out one at a time."""
    X = np.column_stack([np.ones_like(el), el, np.sin(np.radians(az)), np.cos(np.radians(az))])
    beta = np.linalg.lstsq(X[clean], y[clean], rcond=None)[0]
    out = X @ beta
    for i in np.flatnonzero(clean):
        m = clean.copy()
        m[i] = False
        out[i] = X[i] @ np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(st.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, plot_data = [], {}
    for h in HELIOSTATS:
        d = json.loads((SRC / f"{h}.json").read_text())
        mp = np.array([x["max_possible_pct"] for x in d])
        az = np.array([x["sun_azimuth_deg"] for x in d])
        el = np.array([x["sun_elevation_deg"] for x in d])
        clean, heavy = mp < CLEAN_PCT, mp >= HEAVY_PCT
        v = sun_vec(az, el)
        for f in FEATURES:
            y = np.arcsinh(np.array([x["z_max"] if f == "z_max" else x["z"][f] for x in d]))
            variants = {"raw score": y,
                        f"vs {K} nearest clean": y - expected_knn(v, y, clean),
                        "vs linear model": y - expected_linear(az, el, y, clean)}
            for name, r in variants.items():
                c = r[clean]
                rz = (r - np.median(c)) / (1.4826 * np.median(np.abs(c - np.median(c))))
                rho, p = st.spearmanr(mp[~clean], rz[~clean])
                rows.append({"heliostat": h, "feature": f, "reference": name, "n_clean": int(clean.sum()),
                             "n_heavy": int(heavy.sum()), "rho": rho, "p": p,
                             "auc": auc(rz[heavy], rz[clean]),
                             "flag_clean": int((rz[clean] > 3).sum()), "flag_heavy": int((rz[heavy] > 3).sum())})
                if f == "z_max":
                    plot_data[(h, name)] = (mp, rz)
    L = ["# Real data: blocking against the heliostat's own clean photos", "",
         f"Clean = photos where the geometry allows < {CLEAN_PCT:.0f} % blocking (the reference); heavy = >= "
         f"{HEAVY_PCT:.0f} % possible. Residual = asinh(score) minus the score expected at that sun position from the "
         f"clean photos (leave-one-out), as a robust z over the clean photos. A blocking detector needs rho > 0 "
         f"(residual rises with the possible blocking, non-clean photos) and AUC > 0.5 (heavy above clean). "
         f"Flags = robust z > 3.", "",
         "| heliostat | score | reference | clean / heavy photos | Spearman rho (p) | AUC heavy vs clean | "
         "flagged clean | flagged heavy |", "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['heliostat']} | {x['feature']} | {x['reference']} | {x['n_clean']} / {x['n_heavy']} | "
                 f"{x['rho']:+.2f} ({x['p']:.2f}) | {x['auc']:.2f} | {x['flag_clean']}/{x['n_clean']} | "
                 f"{x['flag_heavy']}/{x['n_heavy']} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    refs = ("raw score", f"vs {K} nearest clean", "vs linear model")
    fig, axes = plt.subplots(len(HELIOSTATS), len(refs), figsize=(13, 9.5), sharex=True)
    for i, h in enumerate(HELIOSTATS):
        for j, name in enumerate(refs):
            ax = axes[i, j]
            mp, rz = plot_data[(h, name)]
            c = mp < CLEAN_PCT
            ax.scatter(mp[c], rz[c], s=16, color="#1baf7a", label="clean (reference)")
            ax.scatter(mp[~c], rz[~c], s=16, color="#eb6834", label="can be blocked")
            ax.axhline(3, color="#52514e", ls=(0, (4, 3)), lw=1)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(f"{h}\nrobust z")
            if i == len(HELIOSTATS) - 1:
                ax.set_xlabel("most blocking the geometry allows [%]")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "own_reference.png", dpi=150)


if __name__ == "__main__":
    main()
