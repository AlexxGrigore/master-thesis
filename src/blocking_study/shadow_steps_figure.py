"""How an added shadow is made, step by step, for a few real photos (random and worst shadow).

Recomputes exactly what ``score_variants.inject`` / ``inject_worst`` did (same seeds, tilts from
``injected.json``): unblocked and blocked renders (16 seeds each), Gaussian smoothing sigma 3 px,
transmission = clip((blocked + eps) / (unblocked + eps), 0, 1) with eps = 1 % of the unblocked peak,
moved onto the real spot centre and multiplied onto the real photo.
Run from ``src``: ``python -m blocking_study.shadow_steps_figure``
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.ndimage import shift as nd_shift  # noqa: E402

from blocking_study import score_variants as sv  # noqa: E402
from blocking_study.score import Shape, physical_up  # noqa: E402

CASES = [("BA72", 11, "real_shadow"), ("BA72", 11, "real_worst"), ("AX39", 17, "real_shadow"), ("AX39", 17, "real_worst")]


def steps(world, split_index, hid, k, kind):
    inj = {x["k"]: x for x in json.loads((sv.DATA / hid / kind / "injected.json").read_text())}[k]
    p = next(q for q in sv.photo_list(hid, "real") if q["k"] == k)
    i = split_index[("train", k)]
    real_up, spot = sv._load(p, world, i)
    aim = spot.view(1, 4).float()
    world.set_sun(p["sun"])
    names = list(world.hg.names)
    tilts = {names.index(n): t for n, t in inj["tilts"].items()}
    raw_clean = np.mean([physical_up(world.render(i, aim=aim, seed=500000 + s)[0]) for s in range(sv.INJECT_SEEDS)], 0)
    surf = world.neighbour_surfaces(i, tilts, aim)
    bl, frac = [], []
    for s in range(sv.INJECT_SEEDS):
        f, b, _, _ = world.render(i, aim=aim, seed=500000 + s, surfaces=surf)
        bl.append(physical_up(f))
        frac.append(b)
    pct = float(np.mean(frac))
    raw_blk = np.mean(bl, 0)
    clean = gaussian_filter(raw_clean, sv.INJECT_SMOOTH_PX)
    blk = gaussian_filter(raw_blk, sv.INJECT_SMOOTH_PX)
    blk = blk * (1 - pct / 100) * clean.sum() / blk.sum()
    eps = sv.INJECT_FLOOR * clean.max()
    w, h = world.plate_size(i)
    px = (Shape(real_up, w, h).mu - Shape(clean, w, h).mu) / Shape(clean, w, h).px_m
    trans = nd_shift(np.clip((blk + eps) / (clean + eps), 0, 1), (px[1], px[0]), order=1, mode="nearest")
    return dict(raw_clean=raw_clean, raw_blk=raw_blk, trans=trans, real=real_up, out=real_up * trans,
                pct=pct, tilts=inj["tilts"], label=f"{hid} photo {k}, {'random' if kind == 'real_shadow' else 'worst'} shadow")


def main():
    worlds = {}
    rows = []
    for hid, k, kind in CASES:
        if hid not in worlds:
            w_, _, si = sv._world(hid)
            worlds[hid] = (w_, si)
        rows.append(steps(*worlds[hid], hid, k, kind))
    titles = ["1. ray-traced, no blocking", "2. ray-traced, blockers tilted", "3. shadow = 2 / 1\n(smoothed, 0..1)",
              "4. real photo\n(own peak = 1)", "5. real photo x shadow,\nrenormalised (own peak = 1)",
              "6. what the score sees: shape change\n(5 - 4, both scaled to sum 1)"]
    fig, axes = plt.subplots(len(rows), 6, figsize=(16, 2.9 * len(rows)))
    for r, d in enumerate(rows):
        lev = gaussian_filter(d["raw_clean"], 3)
        ys, xs = np.where(lev >= 0.03 * lev.max())
        c = (slice(max(ys.min() - 6, 0), ys.max() + 6), slice(max(xs.min() - 6, 0), xs.max() + 6))
        vmax = d["raw_clean"][c].max()
        a, b = d["real"] / d["real"].max(), d["out"] / d["out"].max()
        diff = d["out"] / d["out"].sum() - d["real"] / d["real"].sum()
        dl = np.abs(diff[c]).max()
        imgs = [(d["raw_clean"], "inferno", 0, vmax), (d["raw_blk"], "inferno", 0, vmax), (d["trans"], "gray", 0, 1),
                (a, "inferno", 0, 1), (b, "inferno", 0, 1), (diff, "RdBu_r", -dl, dl)]
        for j, (img, cmap, lo, hi) in enumerate(imgs):
            ax = axes[r, j]
            im = ax.imshow(img[c], origin="lower", cmap=cmap, vmin=lo, vmax=hi)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[j], fontsize=9)
            if j in (2, 5):
                ax.contour(lev[c], levels=[0.25 * lev.max()], colors="cyan", linewidths=0.8)
        tilt_txt = ", ".join(f"{n} {t:.2f}" for n, t in d["tilts"].items())
        axes[r, 0].set_ylabel(f"{d['label']}\n{d['pct']:.0f} % blocked\ntilts {tilt_txt}", fontsize=8)
    fig.text(0.01, 0.005, "Same colour scale in 1 and 2 (the blocked render is dimmer), and in 4 and 5. Shadow: black = all light "
             "removed, white = none; cyan = 25 % line of the spot. Column 6: red = relatively more light after the shadow, blue = less. "
             "Tilt 0 = upright facing the beam, 1 = horizontal.",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(sv.OUT / "figures" / "shadow_steps.png", dpi=140)
    for d in rows:  # how much of the shape actually changes
        diff = d["out"] / d["out"].sum() - d["real"] / d["real"].sum()
        print(d["label"], f"blocked {d['pct']:.0f} %, light misplaced after renormalising {0.5 * np.abs(diff).sum() * 100:.1f} %")
    print("ok")


if __name__ == "__main__":
    main()
