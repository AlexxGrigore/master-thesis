"""Does the fitted tilt set reproduce the TRUE shadow pattern? (BA72 simulated, modelall fits, rendering only)

For every blocked train photo of the modelall run (p50 and pmax90, draws 0-3): render, with the same sun size,
aim and ray seeds, the unblocked spot and the blocked spot at (a) the true tilts, (b) the core chi2 tilts,
(c) the core score tilts. Removed light R = unblocked - blocked (unit flux = unblocked total).
Compared with the truth: pattern correlation of R, relative L1 error of R, and the centroid shift caused by
blocking (what the centroid loss sees), in mm and as an angle seen from BA72 [mrad].

Usage::  python modelall_pattern.py run [shard n]   |   python modelall_pattern.py report
"""
import json
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("BLOCKMIX_HID", "BA72")
os.environ.setdefault("BLOCKMIX_TAG", "ba72_hr")
os.environ.setdefault("BLOCKMIX_SCREEN", "")
os.environ.setdefault("HR_N_DRAWS", "8")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/thesis-mpl")

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

import modelall_ba72 as ma  # noqa: E402

OUT = ma.RESULTS / "pattern_iou"
SEEDS = 8
SEED0 = 700000
CONFIGS = ("true", "chi2", "score")
IOU_LEVELS = (0.5, 0.25)  # shadow region = smoothed removed light >= level x its own peak
IOU_SMOOTH_PX = 2.0


def photo(r, f):
    import torch

    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    from blocking_utils import aimed_neighbour_surfaces, blocker_rotation_facing_direction, manually_rotated_surfaces
    from heliostat_context import target_plate_dimensions

    hg, dev = r.hg, r.device
    folder = ma.root(f["draw"]) / f["src"] / "dataset" / "train" / ma.HID / f"{f['k']:04d}"
    cal = json.loads((folder / "calibration_properties.json").read_text())
    tt = int(cal["target_area_index"])
    sun = torch.tensor(cal["incident_ray_direction"], dtype=torch.float, device=dev).view(1, 4)
    aim = torch.tensor(cal["focal_spot_enu"], dtype=torch.float, device=dev).view(1, 4)
    hel_pos = hg.positions[r.hel_idx, :3].detach().cpu()
    los = aim[0, :3].detach().cpu() - hel_pos
    receiver = r.scenario.solar_tower.target_name_to_index[gen.BLOCKER_TARGET]
    w, h = target_plate_dimensions(r.scenario, tt)
    r.set_sunshape(f["sun_mrad"])
    with torch.no_grad():
        base = aimed_neighbour_surfaces(hg, r.scenario, sun[0], tt, dev, target_index_override=receiver)

    def mean_render(tilts):
        surf = None
        if tilts is not None:
            surf = base.clone()
            for n, t in tilts.items():
                row = hg.names.index(n)
                surf[row] = manually_rotated_surfaces(hg, row, blocker_rotation_facing_direction(los, float(t))).to(dev)
        acc, bf = [], []
        for s in range(SEEDS):
            img, b = r.render(sun, [], None, surf is not None, seed=SEED0 + s, blur_sigma=0, aim_point=aim,
                              target_index=tt, surfaces=surf)
            acc.append(img)
            bf.append(b)
        return np.mean(acc, 0), float(np.mean(bf)) * 100

    clean, _ = mean_render(None)
    tot = clean.sum()
    yy, xx = np.indices(clean.shape)
    x = (xx / (clean.shape[1] - 1) - .5) * w
    y = (yy / (clean.shape[0] - 1) - .5) * h

    def centroid(img):
        return np.array([(img * x).sum(), (img * y).sum()]) / img.sum()

    c0 = centroid(clean)
    slant = float(np.linalg.norm(los.numpy()))
    rec = dict(draw=f["draw"], src=f["src"], k=f["k"], true_pct=f["true_pct"])
    maps = {}
    for c in CONFIGS:
        tilts = f["true_tilts"] if c == "true" else f[c]["best_tilts"]
        img, pct = mean_render(tilts)
        maps[c] = (clean - img) / tot
        rec[c] = dict(pct=pct, shift_m=(centroid(img) - c0).tolist())
    rt = maps["true"]

    def region(m, level):
        sm = gaussian_filter(m, IOU_SMOOTH_PX)
        return sm >= level * sm.max() if sm.max() > 0 else np.zeros(m.shape, bool)
    for c in ("chi2", "score"):
        rc = maps[c]
        for level in IOU_LEVELS:
            a, b = region(rt, level), region(rc, level)
            rec[c][f"iou_{level}"] = float((a & b).sum() / max((a | b).sum(), 1))
        rec[c]["corr"] = float(np.corrcoef(rt.ravel(), rc.ravel())[0, 1])
        rec[c]["rel_l1"] = float(np.abs(rc - rt).sum() / np.abs(rt).sum())
        d = np.array(rec[c]["shift_m"]) - np.array(rec["true"]["shift_m"])
        rec[c]["shift_err_mm"] = float(np.linalg.norm(d) * 1000)
        rec[c]["shift_err_mrad"] = float(np.linalg.norm(d) / slant * 1000)
    rec["true"]["shift_mrad"] = float(np.linalg.norm(rec["true"]["shift_m"]) / slant * 1000)
    return rec, maps


def blocked_fits():
    return sorted([f for f in ma.load_fits().values() if f["blocked"]], key=lambda f: (f["draw"], f["src"], f["k"]))


def worker(shard, n):
    import logging

    import hr_draft_ba72 as hd

    logging.disable(logging.INFO)
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"shard{shard}.json"
    done = json.loads(dest.read_text()) if dest.exists() else []
    have = {(x["draw"], x["src"], x["k"]) for x in done}
    r = hd.renderer()
    todo = [f for f in blocked_fits()[shard::n] if (f["draw"], f["src"], f["k"]) not in have]
    examples = {}
    for f in todo:
        t0 = time.monotonic()
        rec, maps = photo(r, f)
        done.append(rec)
        if f["draw"] == 0 and len(examples) < 6:
            examples[f"{f['src']}_{f['k']}"] = np.stack([maps[c] for c in CONFIGS])
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(done))
        tmp.replace(dest)
        print(f"{f['draw']} {f['src']} {f['k']} corr chi2 {rec['chi2']['corr']:.2f} score {rec['score']['corr']:.2f} "
              f"{time.monotonic() - t0:.0f} s", flush=True)
    if examples:
        np.savez_compressed(OUT / f"examples{shard}.npz", **examples)


def run():
    with ThreadPoolExecutor(3) as pool:
        codes = list(pool.map(lambda i: subprocess.call(
            [sys.executable, __file__, "shard", str(i), "3"], stdout=open(OUT / f"shard{i}.log", "a"),
            stderr=subprocess.STDOUT, cwd=str(ma._here)), range(3)))
    print("exit", codes)


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as st

    R = [x for p in sorted(OUT.glob("shard*.json")) for x in json.loads(p.read_text())]
    L = ["# BA72 simulated: does the fitted tilt set reproduce the true shadow?", "",
         "Every blocked train photo of the modelall run (draws 0-3). Same sun size, aim and 8 ray seeds for all "
         "renders; removed light = unblocked minus blocked. Shift = centroid moved by blocking.", ""]
    for src, name in (("p90", "p50 (random tilts)"), ("pmax90", "pmax90 (maximum blocking)")):
        S = [x for x in R if x["src"] == src]
        ts = np.array([x["true"]["shift_mrad"] for x in S])
        L += [f"## {name}, n = {len(S)}", "", f"True blocking shift of the centroid: median {np.median(ts):.3f} mrad, "
              f"90th percentile {np.quantile(ts, .9):.3f} mrad.", "",
              "| Fit | IoU, half-peak region (median, 10th pct) | IoU, quarter-peak region (median, 10th pct) | "
              "IoU < 0.5 | blocked % abs error (median) | shift error mrad (median, 90th pct) |",
              "|---|---:|---:|---:|---:|---:|"]
        for c in ("chi2", "score"):
            co = np.array([x[c]["corr"] for x in S])
            l1 = np.array([x[c]["rel_l1"] for x in S])
            se = np.array([x[c]["shift_err_mrad"] for x in S])
            i5 = np.array([x[c]["iou_0.5"] for x in S])
            i2 = np.array([x[c]["iou_0.25"] for x in S])
            pe = np.array([abs(x[c]["pct"] - x["true"]["pct"]) for x in S])
            L.append(f"| core {c} | {np.median(i5):.2f}, {np.quantile(i5, .1):.2f} | {np.median(i2):.2f}, "
                     f"{np.quantile(i2, .1):.2f} | {np.mean(i5 < .5):.0%} | {np.median(pe):.1f} | "
                     f"{np.median(se):.3f}, {np.quantile(se, .9):.3f} |")
        a = [x["chi2"]["iou_0.5"] for x in S]
        b = [x["score"]["iou_0.5"] for x in S]
        L += ["", f"Score vs chi2, IoU (half peak): Wilcoxon p {st.wilcoxon(a, b).pvalue:.2g}; "
              f"score better on {sum(y > z for z, y in zip(a, b))}/{len(S)}.", ""]
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    ex = {}
    for p in sorted(OUT.glob("examples*.npz")):
        ex.update(dict(np.load(p)))
    keys = sorted(ex)[:4]
    by = {(x["src"], x["k"]): x for x in R if x["draw"] == 0}
    fig, axes = plt.subplots(len(keys), 3, figsize=(8.4, 2.6 * len(keys)))
    for i, key in enumerate(keys):
        src, k = key.rsplit("_", 1)
        m = ex[key]
        rec = by[(src, int(k))]
        nz = np.argwhere(np.abs(m).max(0) > 0.02 * np.abs(m).max())
        (y0, x0), (y1, x1) = nz.min(0) - 6, nz.max(0) + 6
        vmax = np.abs(m).max()
        for j, c in enumerate(CONFIGS):
            ax = axes[i, j]
            ax.imshow(m[j], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_xlim(max(x0, 0), x1)
            ax.set_ylim(max(y0, 0), y1)
            ax.set_xticks([])
            ax.set_yticks([])
            lab = f"{rec[c]['pct']:.0f} % blocked" + ("" if c == "true" else f", IoU {rec[c]['iou_0.5']:.2f}")
            ax.set_xlabel(lab, fontsize=8)
            if i == 0:
                ax.set_title({"true": "true tilts", "chi2": "core chi2 tilts", "score": "core score tilts"}[c])
        axes[i, 0].set_ylabel(f"{'p50' if src == 'p90' else 'pmax90'} photo {k}", fontsize=8)
    fig.suptitle("Removed light (red), draw 0 examples")
    fig.tight_layout()
    fig.savefig(OUT / "pattern_examples.png", dpi=150)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "shard":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif a == "run":
        OUT.mkdir(parents=True, exist_ok=True)
        run()
        report()
    elif a == "report":
        report()
