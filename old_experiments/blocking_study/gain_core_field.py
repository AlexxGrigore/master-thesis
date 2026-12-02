"""Core-cut test on more heliostats (BE35, BF39, AX39, AM38): the BA72 runs, unchanged, per heliostat.

Same difference score and the same four masks as ``gain_core_one_draw.py`` (full image, >= 10/25/50 % of the
smoothed unblocked prediction's peak), same renders, seeds and sun-size rules. Per heliostat (5 draws):

  clean    simulated unblocked, train (all draws)                 -> the limit (99th percentile)
  blocked  simulated random tilts (p90 for BE35, p50 for the others), blocked photos only, all splits, all draws
  worst    simulated worst case (pmax90), blocked train photos, all draws
  real     real photos, all splits (draw 0 family)
  shadow   real TRAIN photos with each draw's random-tilt shadow added (test and val photos untouched)

Possible blocking of a real photo = the plan's per-photo maximum (real blockers tilted together, 0-0.6).
Rendering and scoring only, no training.

Usage (from this directory)::

    python gain_core_field.py run BF39 [BF39 ...]     # 3 worker processes over the heliostats' jobs
    python gain_core_field.py report BF39
    python gain_core_field.py smoke BF39              # one photo of every job kind
"""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, shift

_ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]
SYN = _ROOT / "datasets" / "synthetic"
OUT_ROOT = _ROOT / "new_outputs" / "realdata_controls" / "core_edge" / "gain" / "core_field"
DRAWS = [int(x) for x in os.environ.get("CORE_DRAWS", "0,1,2,3,4").split(",")]
NO_SHADOW = os.environ.get("CORE_NO_SHADOW") == "1"  # BA72: shadows already in core_injected_draws
SPLITS = ("train", "test", "val")
N_WORKERS = 3
LEVELS = ["0.0", "0.1", "0.25", "0.5"]
NAMES = {"0.0": "Full image", "0.1": "Core >= 10% peak", "0.25": "Core >= 25% peak", "0.5": "Core >= 50% peak"}
SMOOTH_PX = 2.0   # as injected_real_check
FLOOR = None      # read from injected_real_check at use


def tag(hid):
    return f"{hid.lower()}_hr"


def random_variant(hid):
    return "p90" if (SYN / f"{tag(hid)}_s0" / "p90").exists() else "p50"


def env_for(hid):
    return dict(os.environ, BLOCKMIX_HID=hid, BLOCKMIX_TAG=tag(hid), BLOCKMIX_SCREEN="",
                HR_N_DRAWS="8" if hid == "BA72" else "5", MPLCONFIGDIR="/private/tmp/thesis-mpl")


def out_dir(hid):
    return OUT_ROOT / hid


# ------------------------------------------------------------------------------------------ jobs
def _blocked_ids(base, split):
    return [t["train_index"] for t in json.loads((base / f"truth_{split}.json").read_text()) if t["blocked"]]


def _all_ids(base, split, hid):
    return [int(p.name) for p in sorted((base / "dataset" / split / hid).iterdir())]


def make_shadows(hid):
    """Each draw's random-tilt shadow on the matching real train photo (as injected_real_check.shadow)."""
    import injected_real_check as ic

    out = out_dir(hid) / "shadow_images"
    log_path = out_dir(hid) / "shadows.json"
    if log_path.exists():
        return json.loads(log_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    rv = random_variant(hid)
    real_root = SYN / f"{tag(hid)}_s0" / "real_photos" / "dataset" / "train" / hid
    png = lambda p: np.asarray(Image.open(p), dtype=float)  # noqa: E731
    log = []
    for d in DRAWS:
        base = SYN / f"{tag(hid)}_s{d}"
        for t in json.loads((base / rv / "truth_train.json").read_text()):
            if not t["blocked"]:
                continue
            k = t["train_index"]
            cr = json.loads((real_root / f"{k:04d}" / "calibration_properties.json").read_text())
            cs = json.loads((base / rv / "dataset/train" / hid / f"{k:04d}" / "calibration_properties.json").read_text())
            assert np.allclose(cr["incident_ray_direction"], cs["incident_ray_direction"], atol=1e-6), (hid, d, k)
            real = png(real_root / f"{k:04d}" / "flux_image.png")
            clean = gaussian_filter(png(base / "clean/dataset/train" / hid / f"{k:04d}" / "flux_image.png"), ic.SMOOTH_PX)
            blk = gaussian_filter(png(base / rv / "dataset/train" / hid / f"{k:04d}" / "flux_image.png"), ic.SMOOTH_PX)
            blk = blk * (1 - t["blocked_pct"] / 100) * clean.sum() / blk.sum()
            eps = ic.FLOOR * clean.max()
            trans = shift(np.clip((blk + eps) / (clean + eps), 0, 1), ic.centroid(real) - ic.centroid(clean),
                          order=1, mode="nearest")
            f = real * trans
            Image.fromarray((f / f.max() * 255).clip(0, 255).astype(np.uint8), mode="L").save(out / f"d{d}_k{k:04d}.png")
            log.append(dict(draw=d, k=k, true_pct=t["blocked_pct"], removed_pct=100 * (1 - f.sum() / real.sum())))
    log_path.write_text(json.dumps(log, indent=1))
    return log


def jobs(hid):
    """All (kind, draw, split, k) photos to score for one heliostat."""
    rv = random_variant(hid)
    out = []
    for d in DRAWS:
        base = SYN / f"{tag(hid)}_s{d}"
        for s in SPLITS:  # all splits: test/val unblocked photos give false alarms outside train
            out += [("clean", d, s, k) for k in _all_ids(base / "clean", s, hid)]
        for s in SPLITS:
            out += [(rv, d, s, k) for k in _blocked_ids(base / rv, s)]
        out += [("pmax90", d, "train", k) for k in _blocked_ids(base / "pmax90", "train")]
    for s in SPLITS:
        out += [("real_photos", 0, s, k) for k in _all_ids(SYN / f"{tag(hid)}_s0" / "real_photos", s, hid)]
    if not NO_SHADOW:
        out += [("shadow", x["draw"], "train", x["k"]) for x in make_shadows(hid)]
    return out


def all_rows(hid):
    """Every scored photo of a heliostat: all shard files plus imported earlier runs (deduplicated)."""
    seen, rows = set(), []
    for f in sorted(out_dir(hid).glob("shard*.json")) + sorted(out_dir(hid).glob("imported*.json")):
        for x in json.loads(f.read_text()):
            key = (x["kind"], x["draw"], x["split"], x["k"])
            if key not in seen:
                seen.add(key)
                rows.append(x)
    return rows


# ---------------------------------------------------------------------------------------- worker
def worker(hid, shard, n_shards, limit=None):
    """Score every n_shards-th photo of this heliostat's jobs; resumable."""
    import gain_score as gs
    import gain_core_pilot as pilot
    import gain_core_one_draw as one

    gs._imports()
    logging.disable(logging.INFO)
    bm = gs.bm
    assert bm.HID == hid
    todo = jobs(hid)[shard::n_shards]
    if limit:  # smoke: one not-yet-scored photo of every kind
        prior = {(x["kind"], x["draw"], x["split"], x["k"]) for x in all_rows(hid)}
        seen, sel = set(), []
        for j in todo:
            if tuple(j) in prior:
                continue
            if j[0] not in seen:
                seen.add(j[0])
                sel.append(j)
        todo = sel
    dest = out_dir(hid) / (f"smoke{shard}.json" if limit else f"shard{shard}.json")
    results = json.loads(dest.read_text()) if dest.exists() else []
    done = {(x["kind"], x["draw"], x["split"], x["k"]) for x in all_rows(hid)} | \
        {(x["kind"], x["draw"], x["split"], x["k"]) for x in results}
    r = gs.hd.renderer()
    rows = [r.hg.names.index(n) for n in bm.REAL_BLOCKERS]
    jac = {}
    original = r.render
    saved_sun = {}
    for kind, d, split, k in todo:
        if (kind, d, split, k) in done:
            continue
        start = time.monotonic()
        variant = "real_photos" if kind == "shadow" else kind
        folder = SYN / f"{tag(hid)}_s{d if kind != 'shadow' else 0}" / variant / "dataset" / split / hid / f"{k:04d}"
        cal = json.loads((folder / "calibration_properties.json").read_text())
        if kind == "shadow":
            img = np.asarray(Image.open(out_dir(hid) / "shadow_images" / f"d{d}_k{k:04d}.png"), dtype=np.float32) / 255
        else:
            img = np.asarray(Image.open(folder / "flux_image.png"), dtype=np.float32) / 255
        key = (kind, d, split)  # kind, not variant: a shadowed photo must never reuse its original's sun fit
        if key not in saved_sun:
            p = SYN / f"{tag(hid)}_s{d}" / variant / f"scores_{split}.json"
            saved_sun[key] = ({x["train_index"]: x["sun_fit_mrad"] for x in json.loads(p.read_text())}
                              if p.exists() and kind != "shadow" else {})
        if k in saved_sun[key]:
            size, sun_source = float(saved_sun[key][k]), "saved pipeline fit"
        else:
            size, sun_source = one.estimate_sun(r, cal, img), "three-point variance fit"
        calls = []

        def capture(*args, **kwargs):
            f, b = original(*args, **kwargs)
            calls.append((args[3], f.copy()))
            return f, b

        r.render = capture
        try:
            result = gs.photo_gain(r, cal, img, size, None, None, rows, jac)
        finally:
            r.render = original
        unb = [f for blocking, f in calls if not blocking]
        pred = one.average(unb[-gs.SEEDS:])
        lo = one.average(unb[-3 * gs.SEEDS:-2 * gs.SEEDS])
        hi = one.average(unb[-2 * gs.SEEDS:-gs.SEEDS])
        bcalls = [f for blocking, f in calls if blocking]
        cursor, candidates = 0, []
        for pose in result["poses"]:
            cursor += 1
            if pose["gain"] is not None:
                candidates.append((pose["pose"], one.average(bcalls[cursor:cursor + gs.SEEDS])))
                cursor += gs.SEEDS
        w, h = bm.target_plate_dimensions(r.scenario, int(cal["target_area_index"]))
        scores = pilot.masked_scores(np.flipud(img), pred, candidates, lo, hi, w, h)
        disc = abs(scores["0.0"]["gain"] - result["gain"])
        assert disc < 1e-8, (hid, kind, d, split, k, disc)
        results.append(dict(kind=kind, draw=d, split=split, k=k, scores=scores, sun_fit_mrad=size,
                            sun_source=sun_source, best_pct=result["best_pct"], seconds=time.monotonic() - start))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(results))
        tmp.replace(dest)
        print(hid, kind, d, split, k, "done", len(results), "/", len(todo), "s", round(results[-1]["seconds"], 1),
              flush=True)


def run(hids):
    """Jobs of all listed heliostats, N_WORKERS processes at a time (one heliostat after the other)."""
    for hid in hids:
        out_dir(hid).mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, __file__, "prepare", hid], env=env_for(hid), check=True)

        def launch(shard):
            with (out_dir(hid) / f"shard{shard}.log").open("a") as fh:
                return subprocess.call([sys.executable, __file__, "shard", hid, str(shard)], env=env_for(hid),
                                       stdout=fh, stderr=subprocess.STDOUT)

        t0 = time.time()
        with ThreadPoolExecutor(N_WORKERS) as pool:
            codes = list(pool.map(launch, range(N_WORKERS)))
        print(hid, "exit codes", codes, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if any(codes):
            print(hid, "FAILED, continuing with the next heliostat", flush=True)
            continue
        if os.environ.get("CORE_NO_REPORT") != "1":  # paper-detection rerun: separate summary, keep old RESULTS.md
            subprocess.run([sys.executable, __file__, "report", hid], env=env_for(hid))


# ---------------------------------------------------------------------------------------- report
def _auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def report(hid):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    od = out_dir(hid)
    rows = all_rows(hid)
    expected = len(jobs(hid))
    rv = random_variant(hid)
    plan = json.loads((SYN / f"{tag(hid)}_plan.json").read_text())
    possible = lambda x: plan[x["split"]]["max_pct"][str(x["k"])]  # noqa: E731
    by = lambda kind: [x for x in rows if x["kind"] == kind]  # noqa: E731
    clean, blocked, worst, real, shad = by("clean"), by(rv), by("pmax90"), by("real_photos"), by("shadow")
    far = [x for x in real if possible(x) < 4.0]
    real_by_k = {x["k"]: x for x in real if x["split"] == "train"}
    lines = [f"# {hid}: core-cut test (same runs as BA72)", "",
             f"{len(rows)}/{expected} photos scored. Simulated: 5 draws. Unblocked train {len(clean)}, random tilts "
             f"({rv}, all splits) {len(blocked)}, worst case (pmax90 train) {len(worst)}. Real photos {len(real)}, of "
             f"which {len(far)} can be blocked by under 4 % (plan maximum, real blockers tilted together). Shadows added to real train photos: {len(shad)}. Limit: 99th percentile of the "
             "simulated unblocked train photos of all 5 draws.", "",
             "| Pixels used | Unblocked median | Random median | Worst median | Real median | Random vs real AUC | "
             "Worst vs real AUC | Random over limit | Worst over limit | Real over limit | Real under 4 % possible over limit |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pair = ["", "## Real train photos with an added shadow (pair = same photo without)", "",
            "| Pixels used | Score up | Median rise / real spread | Over limit without | Over limit with |",
            "|---|---:|---:|---:|---:|"]
    fig, axes = plt.subplots(5, 4, figsize=(17, 13), sharex="col")
    groups = [("Simulated unblocked", clean, "#1f9bd1"), ("Simulated blocked: random tilts", blocked, "#c8102e"),
              ("Simulated blocked: worst case", worst, "#7a0019"), (f"Real {hid}", real, "#7b4fbf"),
              (f"Real {hid}, under 4 % possible blocking", far, "#3a7d44")]
    for j, lv in enumerate(LEVELS):
        g = lambda x: x["scores"][lv]["gain"]  # noqa: E731
        lim = float(np.quantile([g(x) for x in clean], 0.99))
        G = {n: np.array([g(x) for x in grp]) for n, grp, _ in groups}
        rr = G[f"Real {hid}"]
        fa = G[f"Real {hid}, under 4 % possible blocking"]
        lines.append(f"| {NAMES[lv]} | {np.median(G['Simulated unblocked']):.7f} | "
                     f"{np.median(G['Simulated blocked: random tilts']):.7f} | "
                     f"{np.median(G['Simulated blocked: worst case']):.7f} | {np.median(rr):.7f} | "
                     f"{_auc(G['Simulated blocked: random tilts'], rr):.3f} | {_auc(G['Simulated blocked: worst case'], rr):.3f} | "
                     f"{np.mean(G['Simulated blocked: random tilts'] > lim):.0%} | "
                     f"{np.mean(G['Simulated blocked: worst case'] > lim):.0%} | {np.mean(rr > lim):.0%} | "
                     f"{(np.mean(fa > lim) if len(fa) else float('nan')):.0%} (n={len(fa)}) |")
        if shad:
            a = np.array([g(real_by_k[x["k"]]) for x in shad])
            b = np.array([g(x) for x in shad])
            tr = np.array([g(x) for x in real_by_k.values()])
            spread = np.subtract(*np.quantile(tr, [0.75, 0.25]))
            pair.append(f"| {NAMES[lv]} | {np.mean(b > a):.0%} | {np.median(b - a) / spread:.2f} | "
                        f"{np.mean(a > lim):.0%} | {np.mean(b > lim):.0%} |")
        allv = np.concatenate([v for v in G.values() if len(v)])
        lt = 1e-5
        edges = np.concatenate([-np.logspace(np.log10(max(-allv.min(), lt * 1.01)), np.log10(lt), 12),
                                np.linspace(-lt, lt, 9)[1:-1], np.logspace(np.log10(lt), np.log10(max(allv.max(), lt * 1.01)), 25)])
        edges = np.unique(edges)
        for i, (n, grp, col) in enumerate(groups):
            ax = axes[i, j]
            v = G[n]
            if len(v):
                ax.hist(v, bins=edges, weights=np.full(len(v), 100 / len(v)), color=col)
                ax.axvline(np.median(v), color="k", lw=1.5)
                ax.text(0.98, 0.9, f"median {np.median(v):.6f}\nover limit {np.mean(v > lim):.0%}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=8.5)
            ax.axvline(lim, color="0.4", ls="--", lw=1)
            ax.set_xscale("symlog", linthresh=lt)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{n}\n(n={len(v)}) photos (%)", fontsize=8.5)
            if i == 0:
                ax.set_title(NAMES[lv])
            if i == len(groups) - 1:
                ax.set_xlabel("Difference score")
    fig.suptitle(f"{hid}: difference score per pixel cut\nsolid: median; dashed: limit (99th percentile, simulated unblocked)",
                 fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(od / f"core_field_{hid}.png", dpi=130, bbox_inches="tight")
    (od / "RESULTS.md").write_text("\n".join(lines + pair) + "\n")
    print("\n".join(lines + pair), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "shard":
        worker(sys.argv[2], int(sys.argv[3]), N_WORKERS)
    elif cmd == "smoke":
        hid = sys.argv[2]
        out_dir(hid).mkdir(parents=True, exist_ok=True)
        worker(hid, 0, 1, limit=True)
    elif cmd == "prepare":
        if not NO_SHADOW:
            make_shadows(sys.argv[2])
        print(sys.argv[2], "jobs", len(jobs(sys.argv[2])), flush=True)
    elif cmd == "run":
        run(sys.argv[2:])
    elif cmd == "report":
        report(sys.argv[2])
