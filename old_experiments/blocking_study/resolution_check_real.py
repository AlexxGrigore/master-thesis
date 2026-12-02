"""Does a finer mirror sampling make the model match real PAINT photos better? (no training)

For BA72 and BE25, the same 24 real photos as scan_model_match.py. Per photo and per sampling setting
(surface points per facet x rays per point): prediction = nominal kinematics, deflectometry surface, camera
blur, mean of 4 renders, shifted onto the photo's centroid, sun size chosen per photo to minimise the
misplaced flux (0.5 * L1 of unit-sum images). Floor = one more render against the 4-render mean (ray noise).
Gap = misplaced - floor = the part of the mismatch that is NOT ray noise (the part that blinds detection).

Output: new_outputs/model_match_scan/resolution_check/ (results.json, resolution_check.png, residuals_*.png)
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.ndimage import shift as nd_shift  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import gen_kr_dataset as gen  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from realdata_controls import load_samples  # noqa: E402
from scan_model_match import N_PHOTOS, centroid, unit  # noqa: E402

HELIOSTATS = ("BA72", "BE25")
SETTINGS = ((25, 100), (50, 20), (100, 20))  # (surface points per facet, rays per point)
N_RESIDUAL = 6
OUT = gen._ROOT / "new_outputs" / "model_match_scan" / "resolution_check"
COL = {25: "#8C8C8C", 50: "#0072B2", 100: "#D55E00"}


def label(sp: int, rays: int) -> str:
    return f"{sp}x{sp} pts, {rays} rays ({4 * sp * sp * rays / 1000:.0f}k rays)"


def run() -> dict:
    res = json.loads((OUT / "results.json").read_text()) if (OUT / "results.json").exists() else {}
    arrays = {}
    for hid in HELIOSTATS:
        samples, picks = None, None
        for sp, rays in SETTINGS:
            key = f"{hid}_{sp}_{rays}"
            if key in res:
                continue
            t0 = time.time()
            r = LadderRenderer(heliostat_id=hid, rays=rays, surface_points=sp, stage1_kinematics=False)
            if samples is None:
                samples = load_samples(hid, r)
                picks = np.unique(np.linspace(0, len(samples) - 1, N_PHOTOS).round().astype(int))
            rows = []
            for j, i in enumerate(picks):
                smp = samples[i]
                photo = unit(smp["flux"].astype(float))
                cp = centroid(photo)
                sun, aim, tt = smp["sun"].view(1, 4), smp["centroid"].view(1, 4).float(), smp["target"]

                def pred(s, seeds=range(3000, 3004)):
                    r.set_sunshape(float(s))
                    f = unit(np.mean([r.render(sun, [], None, False, seed=k, aim_point=aim, target_index=tt)[0]
                                      for k in seeds], axis=0))
                    return unit(nd_shift(f, cp - centroid(f), order=1))

                o = minimize_scalar(lambda s: 0.5 * np.abs(photo - pred(s)).sum(), bounds=(1.2, 6.0),
                                    method="bounded", options={"xatol": 0.05})
                best = pred(o.x)
                floor = 0.5 * np.abs(pred(o.x, [7000]) - best).sum()
                rows.append({"index": int(i), "target": tt, "sun": float(o.x), "misplaced": float(o.fun),
                             "floor": float(floor)})
                if j < N_RESIDUAL:
                    arrays[f"{key}_{j}_photo"], arrays[f"{key}_{j}_pred"] = photo, best
            res[key] = {"hid": hid, "surface_points": sp, "rays": rays, "photos": rows,
                        "seconds": time.time() - t0}
            m = np.array([x["misplaced"] for x in rows]) * 100
            f = np.array([x["floor"] for x in rows]) * 100
            print(f"{hid} {label(sp, rays)}: misplaced {np.median(m):.2f} %, floor {np.median(f):.2f} %, "
                  f"gap {np.median(m - f):.2f} +- {np.std(m - f):.2f} pts, sun {np.median([x['sun'] for x in rows]):.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
            (OUT / "results.json").write_text(json.dumps(res, indent=1))
    if arrays:
        old = dict(np.load(OUT / "residuals.npz")) if (OUT / "residuals.npz").exists() else {}
        np.savez_compressed(OUT / "residuals.npz", **{**old, **{k: v.astype(np.float32) for k, v in arrays.items()}})
    return res


def plot(res: dict) -> None:
    fig, axes = plt.subplots(1, len(HELIOSTATS), figsize=(7 * len(HELIOSTATS), 5), sharey=True)
    for ax, hid in zip(np.atleast_1d(axes), HELIOSTATS):
        for j, (sp, rays) in enumerate(SETTINGS):
            rows = res[f"{hid}_{sp}_{rays}"]["photos"]
            m = np.array([x["misplaced"] for x in rows]) * 100
            f = np.array([x["floor"] for x in rows]) * 100
            x0 = 3 * j
            ax.scatter(np.full(len(m), x0) + np.random.default_rng(0).uniform(-0.25, 0.25, len(m)), m, s=18,
                       color=COL[sp], alpha=0.7)
            ax.scatter(np.full(len(f), x0 + 1) + np.random.default_rng(1).uniform(-0.25, 0.25, len(f)), f, s=18,
                       color=COL[sp], alpha=0.35, marker="s")
            ax.hlines([np.median(m), np.median(f)], [x0 - 0.4, x0 + 0.6], [x0 + 0.4, x0 + 1.4], color="k", lw=2)
            ax.text(x0 + 0.5, 0.97, f"gap {np.median(m - f):.1f} pts", ha="center", va="top", fontsize=10,
                    transform=ax.get_xaxis_transform())
        ax.set_xticks([3 * j + 0.5 for j in range(len(SETTINGS))],
                      [label(sp, rays).replace(" (", "\n(") for sp, rays in SETTINGS], fontsize=9)
        ax.set_title(f"{hid}: real photo vs model (dots), model vs itself = ray noise (squares)", fontsize=10, pad=8)
        ax.grid(axis="y", alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("misplaced flux [%]  (black line = median)")
    fig.tight_layout()
    fig.savefig(OUT / "resolution_check.png", dpi=140)
    plt.close(fig)

    arr = np.load(OUT / "residuals.npz")
    for hid in HELIOSTATS:
        fig, axes = plt.subplots(N_RESIDUAL, 1 + len(SETTINGS), figsize=(4 * (1 + len(SETTINGS)), 3.1 * N_RESIDUAL))
        for j in range(N_RESIDUAL):
            photo = arr[f"{hid}_{SETTINGS[0][0]}_{SETTINGS[0][1]}_{j}_photo"]
            axes[j, 0].imshow(photo, origin="lower", cmap="inferno")
            axes[j, 0].set_ylabel(f"photo {j + 1}")
            for c, (sp, rays) in enumerate(SETTINGS, start=1):
                diff = gaussian_filter(photo - arr[f"{hid}_{sp}_{rays}_{j}_pred"], 2) / photo.max()
                axes[j, c].imshow(diff, origin="lower", cmap="RdBu_r", vmin=-0.25, vmax=0.25)
                if j == 0:
                    axes[j, c].set_title(f"photo - model, {sp}x{sp} / {rays} rays\nred = photo brighter", fontsize=10)
            if j == 0:
                axes[j, 0].set_title("real photo", fontsize=10)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{hid}: where the model misses the real photo (smoothed, relative to the photo's peak)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(OUT / f"residuals_{hid}.png", dpi=110)
        plt.close(fig)


def main() -> None:
    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    plot(run())


if __name__ == "__main__":
    main()
