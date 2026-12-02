"""How real spots differ from the simulated ones, per heliostat, on photos that cannot be blocked.

For each heliostat: one typical photo (the one whose three differences are closest to the heliostat's medians),
its simulated prediction after the sun-size fit, the difference of the two, and the three differences for all its
photos: long-axis width, short-axis width and tilt (off-diagonal term), relative to the prediction. A simulated
shadow on BA72 moves only the tilt, by -0.04 (covariance/RESULTS.md); it is drawn as a reference.
Uses the images captured by core_edge_check.py (no rendering). Far heliostats: photos with under 4 % possible blocking.

Output: new_outputs/realdata_controls/core_edge/covariance/mismatch_per_heliostat.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

import covariance_pattern as cp  # noqa: E402
import injected_real_check as ic  # noqa: E402

HELIOSTATS = ("AA49", "AE32", "AO32", "BA28", "BE35", "BE25", "BA72")
SHADOW_TILT = -0.04
PARTS = ("long axis", "short axis", "tilt")


def photos(hid: str) -> list[dict]:
    """Real photo and prediction of every usable photo, without the heavy null renders."""
    tg = "ba72_hr" if hid == "BA72" else f"{hid.lower()}_real"
    plates = json.loads((ic.RAW.parent / "plate_sizes.json").read_text())
    ctrl = None if hid == "BA72" else json.loads((ic.ROOT / "new_outputs" / "realdata_controls" / f"{hid}.json").read_text())
    out = []
    for split in ("train", "test", "val"):
        with np.load(ic.RAW / f"{hid}_real_photos_{split}.npz") as a:
            gt, pred = a["gt"], a["pred"]
        keep = np.ones(len(gt), bool)
        if hid in ic.FAR:
            keep = np.array([x["max_possible_pct"] < 4 for x in ctrl if ic.FOLDER[x["split"]] == split])
            assert len(keep) == len(gt)
        dirs = sorted((ic.ROOT / "datasets" / "synthetic" / f"{tg}_s0" / "real_photos" / "dataset" / split / hid).iterdir())
        w = gt.shape[1]
        cols, rows = np.meshgrid(np.arange(w), np.arange(w))
        for i in np.flatnonzero(keep):
            pw, ph = plates[str(json.loads((dirs[i] / "calibration_properties.json").read_text())["target_area_index"])]
            x, y = (cols / (w - 1) - 0.5) * pw, (rows / (w - 1) - 0.5) * ph
            p = {"x": x, "y": y, "gt": gt[i].astype(float), "pred": pred[i].astype(float)}
            p["d"] = cp.frame(p)["d"]
            out.append(p)
    return out


def cov(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, c, _ = ic.moments(img, x, y)
    return m, np.array([[c[0], c[2] / np.sqrt(2)], [c[2] / np.sqrt(2), c[1]]])


def ellipse(ax, m: np.ndarray, C: np.ndarray, **kw) -> None:
    lam, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(m, 4 * np.sqrt(lam[1]), 4 * np.sqrt(lam[0]), angle=ang, fill=False, **kw))


def main() -> None:
    fig, axes = plt.subplots(len(HELIOSTATS), 4, figsize=(13, 2.35 * len(HELIOSTATS)),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 2.2]))
    summary = []
    for r, hid in enumerate(HELIOSTATS):
        ps = photos(hid)
        d = np.array([p["d"] for p in ps])
        med, sd = np.median(d, 0), d.std(0)
        p = ps[int(np.argmin((((d - med) / sd) ** 2).sum(1)))]
        summary.append((hid, len(ps), med, sd))
        mp, Cp = cov(p["pred"], p["x"], p["y"])
        mg, Cg = cov(p["gt"], p["x"], p["y"])
        half = 3.2 * np.sqrt(np.linalg.eigvalsh(Cp).max())
        ext = [p["x"].min(), p["x"].max(), p["y"].min(), p["y"].max()]
        g, s = p["gt"] / p["gt"].sum(), p["pred"] / p["pred"].sum()
        top = max(g.max(), s.max())
        diff = g - s
        lim = np.abs(diff).max()
        for c, (img, cmap, vmin, vmax, title) in enumerate(((g, "inferno", 0, top, "real photo"),
                                                             (s, "inferno", 0, top, "simulated"),
                                                             (diff, "RdBu_r", -lim, lim, "real - simulated\n(red: more light in real)"))):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", extent=ext, interpolation="nearest")
            ax.set_facecolor("black" if c < 2 else "white")
            if c < 2:
                ellipse(ax, mp, Cp, color="white", lw=1.2, ls=(0, (3, 2)))
                ellipse(ax, mg, Cg, color="#00E0FF", lw=1.4)
            ax.set_xlim(mp[0] - half, mp[0] + half)
            ax.set_ylim(mp[1] - half, mp[1] + half)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=11)
        axes[r, 0].set_ylabel(f"{hid}\n{len(ps)} photos", rotation=0, ha="right", va="center", fontsize=11)
        ax = axes[r, 3]
        rng = np.random.default_rng(r)
        for j in range(3):
            yj = 2 - j
            ax.scatter(d[:, j], yj + rng.uniform(-0.22, 0.22, len(d)), s=9, color="#E8A317" if hid != "BA72" else "#7A4FBF",
                       alpha=0.6, linewidths=0)
            ax.plot([med[j]] * 2, [yj - 0.32, yj + 0.32], color="#1a1a1a", lw=2)
        ax.axvline(0, color="#00A6D6", lw=1.4)
        ax.annotate("", xy=(SHADOW_TILT, -0.45), xytext=(0, -0.45),
                    arrowprops=dict(arrowstyle="-|>", color="#C8102E", lw=2.2, mutation_scale=12))
        ax.text(SHADOW_TILT - 0.02, -0.45, "shadow", color="#C8102E", fontsize=8, ha="right", va="center")
        ax.set_yticks([2, 1, 0], [f"{n}  {m:+.2f}" for n, m in zip(PARTS, med)], fontsize=9)
        ax.set_ylim(-0.7, 2.5)
        ax.set_xlim(-0.45, 1.0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if r == 0:
            ax.set_title("all photos vs simulation (0 = same)", fontsize=11)
        if r < len(HELIOSTATS) - 1:
            ax.set_xticklabels([])
    axes[-1, 3].set_xlabel("relative difference (+0.1 = 10 % more)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="#00E0FF", lw=1.4), Line2D([], [], color="#888888", lw=1.2, ls=(0, (3, 2))),
               Line2D([], [], color="#1a1a1a", lw=2), Line2D([], [], color="#00A6D6", lw=1.4),
               Line2D([], [], color="#C8102E", lw=2.2)]
    fig.legend(handles, ["real spot width (2 sd)", "simulated spot width (2 sd)", "median of the heliostat",
                         "simulated unblocked photos", "tilt change from a shadow (BA72)"],
               loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    out = ic.RAW.parent / "covariance" / "mismatch_per_heliostat.png"
    fig.savefig(out, dpi=150)
    for hid, n, med, sd in summary:
        print(hid, n, "median", med.round(3), "sd", sd.round(3))


if __name__ == "__main__":
    main()
