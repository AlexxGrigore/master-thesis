"""Which part of the spot carries the shadow, and which part the real-photo mismatch?

For every real photo with an added shadow (``score_variants`` inject), on the 4 paper heliostats:

  shadow signal = shadowed photo - plain photo       (unit-sum images; what blocking changes)
  mismatch      = plain photo - unblocked model       (unit-sum images; what the model gets wrong)

Pixels are grouped into rings by the smoothed unblocked model's brightness (share of its peak), the
same quantity the 25 % core mask uses. Per ring: share of the photo's light, of the shadow-signal
energy and of the mismatch energy, and the mismatch spread between photos.

Outputs ``new_outputs/score_variants/mask_regions/``: ``rings.png`` (example photos with the ring
contours, the shadow signal and the mismatch), ``ring_energy.png`` and ``rings.json``.
Run from ``src``: ``python -m blocking_study.mask_regions``
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from blocking_study import score_variants as sv  # noqa: E402

OUT = sv.OUT / "mask_regions"
LEVELS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.01)
RING_NAMES = ("< 10 %", "10-25 %", "25-50 %", "50-75 %", "> 75 %")
EXAMPLES = {"BA72": 11, "BF39": None, "AX39": None, "AM38": None}  # None = the median-shadow photo


def unit(a):
    a = np.clip(np.asarray(a, float), 0, None)
    return a / max(a.sum(), 1e-30)


def collect():
    from blocking_study import score as sc
    rows, examples = [], {}
    for hid in sv.HIDS:
        world, _, split_index = sv._world(hid)
        inj = {x["k"]: x for x in json.loads((sv.DATA / hid / "real_shadow" / "injected.json").read_text())}
        plain = {p["k"]: p for p in sv.photo_list(hid, "real")}
        shad = {p["k"]: p for p in sv.photo_list(hid, "real_shadow")}
        want = EXAMPLES[hid]
        if want is None:
            ks = sorted(inj, key=lambda k: inj[k]["true_pct"])
            want = ks[len(ks) // 2]
        for k in sorted(shad):
            p, q = plain[k], shad[k]
            i = split_index[("train", k)]
            img_p, spot = sv._load(p, world, i)
            img_s, _ = sv._load(q, world, i)
            w, h = world.plate_size(i)
            ph = sc.Shape(sc.blur_image(img_p), w, h)
            world.set_sun(p["sun"])
            rr = sc._renderer(world, i, spot.view(1, 4).float())(None, 4, sc.FIT_SEED0)
            model = sc._shifted_mean(rr, ph, w, h)
            sm = gaussian_filter(model, 2.0)
            lev = sm / sm.max()
            P, S, U = unit(img_p), unit(img_s), unit(model)
            sig, mis = S - P, P - U
            ring = np.digitize(lev, LEVELS[1:-1])
            row = dict(hid=hid, k=k, pct=inj[k]["true_pct"],
                       light=[float(P[ring == j].sum()) for j in range(5)],
                       sig=[float((sig[ring == j] ** 2).sum()) for j in range(5)],
                       mis=[float((mis[ring == j] ** 2).sum()) for j in range(5)],
                       )
            rows.append(row)
            if k == want:
                examples[hid] = dict(P=P, S=S, U=U, lev=lev, k=k, pct=inj[k]["true_pct"])
        print(hid, "done", flush=True)
    return rows, examples


def plot_examples(examples):
    fig, axes = plt.subplots(len(examples), 4, figsize=(13, 3.2 * len(examples)))
    for r, (hid, e) in enumerate(examples.items()):
        lev = e["lev"]
        ys, xs = np.where(lev >= 0.05)
        pad = 8
        crop = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
        sig, mis = (e["S"] - e["P"])[crop], (e["P"] - e["U"])[crop]
        lim = max(np.abs(sig).max(), np.abs(mis).max())
        panels = [(f"{hid} photo {e['k']}: real", e["P"][crop], "inferno", None),
                  (f"+ added shadow ({e['pct']:.0f} % blocked)", e["S"][crop], "inferno", None),
                  ("shadow signal\n(shadowed - plain)", sig, "RdBu_r", lim),
                  ("mismatch\n(plain - model, no blocking)", mis, "RdBu_r", lim)]
        for c, (t, img, cmap, l) in enumerate(panels):
            ax = axes[r, c]
            if l is None:
                ax.imshow(img, origin="lower", cmap=cmap)
            else:
                ax.imshow(img, origin="lower", cmap=cmap, vmin=-l, vmax=l)
            cs = ax.contour(lev[crop], levels=[0.10, 0.25, 0.50, 0.75],
                            colors=["#56B4E9", "#00FFFF", "#009E73", "#F0E442"], linewidths=[0.8, 2.0, 0.8, 0.8])
            if r == 0 and c == 0:
                ax.clabel(cs, fmt={0.10: "10 %", 0.25: "25 %", 0.50: "50 %", 0.75: "75 %"}, fontsize=7)
            ax.set_title(t, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
    fig.text(0.01, 0.005, "Contours: brightness of the model without blocking, as a share of its peak. Thick cyan = the "
             "25 % line; the score uses everything inside it. Red = more light than the reference, blue = less. Both "
             "difference panels share one colour scale.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "rings.png", dpi=150)
    plt.close(fig)


def plot_energy(rows):
    light = np.mean([r["light"] for r in rows], 0) * 100
    sig = np.array([r["sig"] for r in rows])
    mis = np.array([r["mis"] for r in rows])
    sig_share = np.mean(sig / sig.sum(1, keepdims=True), 0) * 100
    mis_share = np.mean(mis / mis.sum(1, keepdims=True), 0) * 100
    ratio = [float(np.median(sig[:, j] / np.maximum(mis[:, j], 1e-30))) for j in range(5)]
    x = np.arange(5)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    wdt = 0.27
    a1.bar(x - wdt, light, wdt * 0.92, color="#999999", label="light of the photo")
    a1.bar(x, sig_share, wdt * 0.92, color="#CC79A7", label="shadow signal")
    a1.bar(x + wdt, mis_share, wdt * 0.92, color="#000000", label="mismatch to the model")
    a1.set_xticks(x, RING_NAMES)
    a1.set_xlabel("Ring (brightness of the model, share of its peak)")
    a1.set_ylabel("Share [%]")
    a1.axvspan(1.5, 4.5, color="#00FFFF", alpha=0.12)
    a1.text(3.0, a1.get_ylim()[1] * 0.98, "used by the score (inside the 25 % line)", ha="center", va="top",
            fontsize=8, color="#555555")
    a1.legend(frameon=False, fontsize=8)
    a1.spines[["top", "right"]].set_visible(False)
    a2.bar(x, ratio, 0.6, color="#CC79A7")
    a2.set_xticks(x, RING_NAMES)
    a2.set_xlabel("Ring")
    a2.set_ylabel("shadow signal / mismatch (median over photos)")
    a2.set_title("Where a shadow stands out most (higher = better for detection)", fontsize=9)
    a2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ring_energy.png", dpi=160)
    plt.close(fig)
    return dict(rings=RING_NAMES, light_pct=light.tolist(), shadow_pct=sig_share.tolist(),
                mismatch_pct=mis_share.tolist(), shadow_over_spread=ratio, n=len(rows))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows, examples = collect()
    plot_examples(examples)
    summary = plot_energy(rows)
    (OUT / "rings.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
