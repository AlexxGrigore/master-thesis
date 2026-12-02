"""How well does the model's blocking-free spot match real PAINT photos, per heliostat?

For each candidate heliostat (real blocking 10-22 % with neighbours pointing, blocking pre-study) and BA72:
N_PHOTOS real photos spread over its 50-20-20 benchmark samples; the prediction (nominal kinematics,
deflectometry surface, camera blur, mean of 4 renders) is shifted onto the photo's centroid, and the sun size
is chosen per photo to minimise the misplaced flux (0.5 * L1 of unit-sum images). The floor is one more
render against the 4-render mean (ray noise only). Blocking is NOT modelled, so part of the mismatch on
blockable photos can be blocking; the per-target split shows the multi-focus-tower effect.

Output: new_outputs/model_match_scan/ (scan.json, scan.png)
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
from scipy.ndimage import shift as nd_shift  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import gen_kr_dataset as gen  # noqa: E402
import gen_study_dataset as gsd  # noqa: E402
from blocking_detection_flux_ladder import LadderRenderer  # noqa: E402
from realdata_controls import load_samples  # noqa: E402

CANDIDATES = ("BF39", "AX39", "AP29", "AM38", "AY36", "AY39", "AO34", "BA35", "AY37", "BD39", "AZ41", "BE25", "BA72")
N_PHOTOS = 24
OUT = gen._ROOT / "new_outputs" / "model_match_scan"
TARGETS = {0: "multi-focus", 1: "lower", 2: "upper"}


def unit(f):
    f = np.clip(f, 0, None)
    return f / f.sum()


def centroid(f):
    r, c = np.indices(f.shape)
    return np.array([(r * f).sum(), (c * f).sum()]) / f.sum()


def main() -> None:
    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / "scan.json").read_text()) if (OUT / "scan.json").exists() else {}
    for hid in CANDIDATES:
        if hid in res:
            continue
        t0 = time.time()
        r = LadderRenderer(heliostat_id=hid, rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET,
                           stage1_kinematics=False)
        samples = load_samples(hid, r)
        picks = np.unique(np.linspace(0, len(samples) - 1, N_PHOTOS).round().astype(int))
        rows = []
        for i in picks:
            smp = samples[i]
            photo = unit(smp["flux"].astype(float))
            cp = centroid(photo)
            sun, aim, tt = smp["sun"].view(1, 4), smp["centroid"].view(1, 4).float(), smp["target"]

            def pred(s, seeds=range(3000, 3004)):
                r.set_sunshape(float(s))
                f = unit(np.mean([r.render(sun, [], None, False, seed=k, aim_point=aim, target_index=tt)[0]
                                  for k in seeds], axis=0))
                return unit(nd_shift(f, cp - centroid(f), order=1))

            o = minimize_scalar(lambda s: 0.5 * np.abs(photo - pred(s)).sum(), bounds=(1.2, 6.0), method="bounded",
                                options={"xatol": 0.05})
            floor = 0.5 * np.abs(pred(o.x, [7000]) - pred(o.x)).sum()
            rows.append({"target": tt, "sun": float(o.x), "misplaced": float(o.fun), "floor": float(floor)})
        res[hid] = {"tower_m": r.hel_dist_m, "photos": rows}
        m = np.array([x["misplaced"] for x in rows]) * 100
        print(f"{hid} {r.hel_dist_m:4.0f} m: misplaced median {np.median(m):.1f}% | by target "
              + ", ".join(f"{TARGETS[t]} {np.median([x['misplaced'] * 100 for x in rows if x['target'] == t]):.1f}% "
                          f"(n={sum(x['target'] == t for x in rows)})" for t in (0, 1, 2) if any(x['target'] == t for x in rows))
              + f" | floor {np.median([x['floor'] for x in rows]) * 100:.1f}% | sun {np.median([x['sun'] for x in rows]):.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        (OUT / "scan.json").write_text(json.dumps(res, indent=1))
    plot(res)


def plot(res: dict) -> None:
    hids = sorted(res, key=lambda h: np.median([x["misplaced"] for x in res[h]["photos"] if x["target"] != 0] or [9]))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    col = {0: "#009E73", 1: "#0072B2", 2: "#D55E00"}
    for i, h in enumerate(hids):
        for t in (0, 1, 2):
            v = [x["misplaced"] * 100 for x in res[h]["photos"] if x["target"] == t]
            if v:
                ax.scatter(i + (t - 1) * 0.22 + np.random.default_rng(t).uniform(-0.06, 0.06, len(v)), v, s=14,
                           color=col[t], edgecolor="black", lw=0.3)
        rec = [x["misplaced"] * 100 for x in res[h]["photos"] if x["target"] != 0]
        if rec:
            ax.hlines(np.median(rec), i - 0.35, i + 0.35, color="black", lw=2)
        ax.hlines(np.median([x["floor"] * 100 for x in res[h]["photos"]]), i - 0.35, i + 0.35, color="#999999",
                  lw=2, ls=":")
    for t, lab in TARGETS.items():
        ax.scatter([], [], color=col[t], label=f"{lab} target")
    ax.plot([], [], color="black", lw=2, label="median, receiver targets")
    ax.plot([], [], color="#999999", lw=2, ls=":", label="ray-noise floor")
    ax.set_xticks(range(len(hids)))
    ax.set_xticklabels([f"{h}\n{res[h]['tower_m']:.0f} m" for h in hids], fontsize=8)
    ax.set_ylabel("misplaced flux, photo vs model [%]")
    ax.set_title("How well does the blocking-free model match real photos? (lower = better; sorted by receiver-target median)")
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "scan.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
