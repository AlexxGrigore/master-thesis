"""Per-photo sun estimate: accuracy (simulated) and how well the render matches the photo (both).

For every photo, the unblocked spot is rendered at the photo's own sun estimate (the per-photo
estimate from its sun curve, already on disk), averaged over a few seeds and moved onto the photo's
centroid, so only the shape is compared. On simulated photos it is also rendered at the true sun,
which gives the best match a perfect estimate could reach (the ceiling).

Match measures (images blurred like everywhere else, then each scaled to unit total light):

* ``overlap``  share of light the two images have in common, sum(min(p, q)); 1 = identical
* ``dice10``   Dice of the masks above 10 % of each image's peak (the whole spot)
* ``dice50``   Dice of the masks above 50 % of each image's peak (the core)

Rendering only, no training. Heliostats: the 43 of the v3 runs (33 simulated + 10 real controls).

Usage (from ``src/``)::

    python -m blocking_study.sun_match sim BA72            # one simulated heliostat
    python -m blocking_study.sun_match real BA72 AA31      # real photos
    python -m blocking_study.sun_match report              # tables + figure
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as paths  # noqa: E402

SIM_43 = ("AM38 AP33 AP35 AP37 AP60 AP61 AX39 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 "
          "BA72 BA73 BB71 BB72 BC32 BC60 BC61 BC62 BD34 BE29 BE59 BF39 BG56 BG60 BG65").split()
# Paper sets (2026-11-23, from sonnet_experiments): simulated 30 = the 33 minus AM38, AX39, BF39 (they never
# reach every blocked share); real 30 = simulated 30 with BC61 (real calibration fails, 27-39 mrad) -> BF39.
SIM_30 = ("AP33 AP35 AP37 AP60 AP61 AY55 AY56 AY57 AY60 AY68 AY72 AZ47 BA62 BA63 BA70 BA71 BA72 BA73 BB71 BB72 "
          "BC32 BC60 BC61 BC62 BD34 BE29 BE59 BG56 BG60 BG65").split()
REAL_30 = [h for h in SIM_30 if h != "BC61"] + ["BF39"]
CONTROLS = "AA31 AA32 AA44 AB27 AB29 AB33 AC28 AC31 AC35 AE36".split()
ALL_43 = CONTROLS + SIM_43
SIM_CURVES = paths.OUTPUT_ROOT / "daic_2026-11-16" / "simulated"
REAL_CURVES = paths.OUTPUT_ROOT / "real" / "sun" / "curves"
import os  # noqa: E402

# Paper setting (2026-11-22): the pipeline's own 1 px blur (score.IMAGE_BLUR_PX, applied to photo and
# renders) and 4-seed renders, no extra blur here. Floor (simulated unblocked vs true sun) ~3 %.
SEEDS = int(os.environ.get("SUN_MATCH_SEEDS", 4))
BLUR_PX = float(os.environ.get("SUN_MATCH_BLUR_PX", 0.0))
OUT = paths.OUTPUT_ROOT / os.environ.get("SUN_MATCH_OUT", "sun_match_blur1")


def match(photo: np.ndarray, render: np.ndarray) -> dict:
    """Overlap of light and Dice of the 10 % / 50 % masks of two same-size images."""
    if BLUR_PX > 0:
        from scipy.ndimage import gaussian_filter
        photo = gaussian_filter(np.asarray(photo, dtype=float), BLUR_PX, mode="constant")
        render = gaussian_filter(np.asarray(render, dtype=float), BLUR_PX, mode="constant")
    p = np.clip(photo, 0, None)
    q = np.clip(render, 0, None)
    if p.sum() <= 0 or q.sum() <= 0:
        return {"overlap": float("nan"), "dice10": float("nan"), "dice50": float("nan")}
    out = {"overlap": float(np.minimum(p / p.sum(), q / q.sum()).sum())}
    for name, frac in (("dice10", 0.10), ("dice50", 0.50)):
        a, b = p >= frac * p.max(), q >= frac * q.max()
        out[name] = float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))
    return out


def _render(world, i: int, photo_b: np.ndarray, aim, sun: float) -> np.ndarray:
    from blocking_study.score import Shape, _renderer, _shifted_mean

    w, h = world.plate_size(i)
    world.set_sun(sun)
    return _shifted_mean(_renderer(world, i, aim)(None, SEEDS, 0), Shape(photo_b, w, h), w, h)


def _store(path: pathlib.Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def run_sim(hid: str) -> None:
    """Simulated photos of one heliostat: clean (all splits), randomly and worst-case blocked (train)."""
    from artist.util import get_device

    from blocking_study.score import blur_image
    from blocking_study.world import PhotoWorld
    from run_simulated import _load_photo

    path = OUT / "sim" / f"{hid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {}
    plan = json.loads((paths.SIMULATED_DATA_DIR / hid / "plan.json").read_text())
    pct = {"rand": {int(k): v for k, v in plan.get("rand_pct", {}).items()},
           "worst": {int(k): v for k, v in plan.get("worst_pct", {}).items()}}
    world = PhotoWorld(hid, get_device(), surface_points=plan.get("surface_points", 100),
                       rays=plan.get("rays", 10))
    index = {}
    for s, folder in (("train", "train"), ("validation", "val"), ("test", "test")):
        idx = [i for i, sp in enumerate(world.split_of) if sp == s]
        index.update({(folder, k): i for k, i in enumerate(idx)})
    t0 = time.monotonic()
    for src in ("clean", "rand", "worst"):
        curves = json.loads((SIM_CURVES / hid / "curves" / f"{src}.json").read_text())
        for key, c in sorted(curves.items()):
            rid = f"{src}/{key}"
            if rid in done:
                continue
            if not np.isfinite(c["sun_estimate_mrad"]):  # flat curve: no estimate, nothing to render
                done[rid] = {"source": src, "split": key.split("/")[0], "no_estimate": True}
                _store(path, done)
                continue
            split, k = key.split("/")
            k = int(k)
            i = index[(split, k)]
            pool = paths.SIMULATED_DATA_DIR / hid / "pool" / src
            photo, spot = _load_photo((pool / split if src == "clean" else pool) / f"{k:04d}")
            photo_b = blur_image(photo)
            aim = spot.view(1, 4).float()
            rec = {"source": src, "split": split, "est": c["sun_estimate_mrad"], "true": c["true_sun_mrad"],
                   "window": c["window"], "blocked_pct": pct[src].get(k, 0.0) if src != "clean" else 0.0,
                   "at_own": match(photo_b, _render(world, i, photo_b, aim, c["sun_estimate_mrad"])),
                   "at_true": match(photo_b, _render(world, i, photo_b, aim, c["true_sun_mrad"]))}
            done[rid] = rec
            _store(path, done)
    logging.info("%s sim: %d photos, %.0f s", hid, len(done), time.monotonic() - t0)


def run_real(hid: str) -> None:
    """Real benchmark photos of one heliostat at their own sun estimate."""
    from artist.util import get_device
    from PIL import Image

    from blocking_study.score import blur_image, physical_up
    from blocking_study.world import PhotoWorld, _mapping

    path = OUT / "real" / f"{hid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {}
    curves = json.loads((REAL_CURVES / f"{hid}.json").read_text())
    world = PhotoWorld(hid, get_device(), surface_points=100, rays=10)
    index = {}
    for s in ("train", "validation", "test"):
        idx = [i for i, sp in enumerate(world.split_of) if sp == s]
        index.update({(s, k): i for k, i in enumerate(idx)})
    t0 = time.monotonic()
    for pid, c in sorted(curves.items()):
        if pid in done:
            continue
        if not np.isfinite(c["sun_estimate_mrad"]):
            done[pid] = {"split": c["split"], "no_estimate": True}
            _store(path, done)
            continue
        i = index[(c["split"], c["index"])]
        flux_path = _mapping(c["split"])[hid][1][c["index"]]
        photo = physical_up(np.asarray(Image.open(flux_path).convert("L"), dtype=np.float64) / 255.0)
        photo_b = blur_image(photo)
        aim = world.spots[i].view(1, 4).float()
        done[pid] = {"split": c["split"], "est": c["sun_estimate_mrad"], "window": c["window"],
                     "at_own": match(photo_b, _render(world, i, photo_b, aim, c["sun_estimate_mrad"]))}
        _store(path, done)
    logging.info("%s real: %d photos, %.0f s", hid, len(done), time.monotonic() - t0)


ARTIST_DEFAULT_MRAD = 2.09


def run_fixed(kind: str, hid: str) -> None:
    """Unblocked simulated (``kind='sim'``) or real photos rendered at fixed sun widths: ARTIST's
    default 2.09 mrad and the median of all per-photo estimates of that data type (best constant)."""
    from artist.util import get_device
    from PIL import Image

    from blocking_study.score import blur_image, physical_up
    from blocking_study.world import PhotoWorld, _mapping
    from run_simulated import _load_photo

    src = OUT / kind / f"{hid}.json"
    path = OUT / "fixed" / kind / f"{hid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {}
    own = json.loads(src.read_text())
    groups = [ALL_43 if kind == "real" else SIM_43]
    ests = [r["est"] for h in groups[0] if (OUT / kind / f"{h}.json").exists()
            for r in json.loads((OUT / kind / f"{h}.json").read_text()).values()
            if not r.get("no_estimate") and r.get("source", "clean") == "clean" and r["est"] < 9.99]
    widths = {"artist_2.09": ARTIST_DEFAULT_MRAD, "median": round(float(np.median(ests)), 3)}
    # median over the 33 studied heliostats only (2026-11-23 paper figure: controls left out)
    # real: the paper's real 30 (simulated 30 with BC61 -> BF39); simulated: the 33 (median 3.419 mrad,
    # 3.424 over the simulated 30: 0.005 mrad apart, renders already made with 3.419)
    studied = [r["est"] for h in (REAL_30 if kind == "real" else SIM_43) if (OUT / kind / f"{h}.json").exists()
               for r in json.loads((OUT / kind / f"{h}.json").read_text()).values()
               if not r.get("no_estimate") and r.get("source", "clean") == "clean" and 1.001 < r["est"] < 9.99]
    widths["median_studied"] = round(float(np.median(studied)), 3)
    world = PhotoWorld(hid, get_device(), surface_points=100, rays=10)
    index = {}
    for s_, folder in (("train", "train"), ("validation", "val"), ("test", "test")):
        idx = [i for i, sp in enumerate(world.split_of) if sp == s_]
        index.update({((folder if kind == "sim" else s_), k): i for k, i in enumerate(idx)})
    for rid, r in sorted(own.items()):
        if r.get("no_estimate") or r.get("source", "clean") != "clean":
            continue
        if rid in done and all(k in done[rid] for k in widths):
            continue
        if kind == "sim":
            split, k = rid.split("/")[1], int(rid.split("/")[2])
            photo, spot = _load_photo(paths.SIMULATED_DATA_DIR / hid / "pool" / "clean" / split / f"{k:04d}")
        else:
            c = json.loads((REAL_CURVES / f"{hid}.json").read_text())[rid]
            split, k = c["split"], c["index"]
            photo = physical_up(np.asarray(Image.open(_mapping(split)[hid][1][k]).convert("L"),
                                           dtype=np.float64) / 255.0)
            spot = None
        i = index[(split, k)]
        spot = world.spots[i].detach().cpu() if spot is None else spot
        photo_b = blur_image(photo)
        aim = spot.view(1, 4).float()
        rec = done.get(rid, {})
        for name, w in widths.items():
            if name not in rec:
                rec[name] = dict(match(photo_b, _render(world, i, photo_b, aim, w)), width=w)
        done[rid] = rec
        _store(path, done)
    logging.info("%s fixed %s: %d photos", hid, kind, len(done))


def _q(x) -> str:
    x = np.asarray([v for v in x if np.isfinite(v)])
    return f"{np.median(x):.3f} ({np.percentile(x, 95):.3f})" if len(x) else "-"


def _qm(x) -> str:
    """Median and 5th percentile (low tail matters for a match score)."""
    x = np.asarray([v for v in x if np.isfinite(v)])
    return f"{np.median(x):.3f} ({np.percentile(x, 5):.3f})" if len(x) else "-"


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = {h: json.loads((OUT / "sim" / f"{h}.json").read_text()) for h in SIM_43 if (OUT / "sim" / f"{h}.json").exists()}
    real = {h: {k: r for k, r in json.loads((OUT / "real" / f"{h}.json").read_text()).items()
                if not r.get("no_estimate")} for h in ALL_43 if (OUT / "real" / f"{h}.json").exists()}
    rows = [dict(r, hid=h)
            for h, d in sim.items() for r in d.values() if not r.get("no_estimate")]
    no_est = sum(r.get("no_estimate", False) for d in sim.values() for r in d.values())
    groups = {
        "unblocked (all splits)": [r for r in rows if r["source"] == "clean"],
        "blocked 0-10 %": [r for r in rows if r["source"] != "clean" and 0 < r["blocked_pct"] <= 10],
        "blocked 10-20 %": [r for r in rows if r["source"] != "clean" and 10 < r["blocked_pct"] <= 20],
        "blocked 20-40 %": [r for r in rows if r["source"] != "clean" and 20 < r["blocked_pct"] <= 40],
        "blocked > 40 %": [r for r in rows if r["source"] != "clean" and r["blocked_pct"] > 40],
    }
    L = ["# Per-photo sun estimate: accuracy and render match", "",
         f"Simulated: {len(sim)} heliostats, {len(rows)} photos (unblocked photos of all splits; randomly and "
         "worst-case blocked training photos). Real: "
         f"{len(real)} heliostats, {sum(len(d) for d in real.values())} benchmark photos. Renders: unblocked spot at "
         f"the given sun, mean of {SEEDS} seeds, moved onto the photo's centroid (shape only). Simulated photos "
         f"without a sun estimate (flat curve, light off the plate): {no_est}, left out.", "",
         "Match: overlap = share of light in common (1 = identical); Dice10 / Dice50 = Dice of the masks above "
         "10 % / 50 % of each image's peak (whole spot / core). Reported as median (5th percentile).", "",
         "## Simulated: error of the sun estimate [mrad], median (95th percentile)", "",
         "| Photos | n | per photo |", "|---|---|---|"]
    for name, g in groups.items():
        L.append(f"| {name} | {len(g)} | {_q([abs(r['est'] - r['true']) for r in g])} |")
    L += ["", "Share of photos with a per-photo error above 0.3 mrad: "
          + ", ".join(f"{k} {100 * np.mean([abs(r['est'] - r['true']) > 0.3 for r in g]):.1f} %"
                      for k, g in groups.items() if g), "",
          "## Render match, median (5th percentile)", "",
          "| Data | Photos | n | overlap | Dice10 | Dice50 |", "|---|---|---|---|---|---|"]
    for name, g in groups.items():
        for at in ("at_own", "at_true"):
            lab = "own estimate" if at == "at_own" else "true sun (ceiling)"
            L.append(f"| simulated, {lab} | {name} | {len(g)} | " + " | ".join(
                _qm([r[at][m] for r in g]) for m in ("overlap", "dice10", "dice50")) + " |")
    rr = {"real, 33 simulated heliostats": [r for h, d in real.items() if h in SIM_43 for r in d.values()],
          "real, 10 controls": [r for h, d in real.items() if h in CONTROLS for r in d.values()]}
    for name, g in rr.items():
        L.append(f"| {name}, own estimate | all | {len(g)} | " + " | ".join(
            _qm([r["at_own"][m] for r in g]) for m in ("overlap", "dice10", "dice50")) + " |")
    L += ["", "## Per heliostat (median overlap at own estimate)", "", "| Heliostat | simulated unblocked | real |",
          "|---|---|---|"]
    for h in ALL_43:
        s = _qm([r["at_own"]["overlap"] for r in sim.get(h, {}).values() if r["source"] == "clean" and "at_own" in r]) if h in sim else "-"
        L.append(f"| {h} | {s} | {_qm([r['at_own']['overlap'] for r in real.get(h, {}).values()])} |")
    (OUT / "RESULTS.md").write_text("\n".join(L) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    ax = axes[0]
    names = list(groups)
    ax.boxplot([[abs(r["est"] - r["true"]) for r in groups[n]] for n in names], showfliers=False,
               positions=np.arange(len(names)), widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#4c72b0"), medianprops=dict(color="k"))
    ax.axhline(0.3, color="0.5", ls=":", lw=1)
    ax.set_xticks(range(len(names)), ["unbl.", "0-10", "10-20", "20-40", ">40"])
    ax.set_xlabel("blocked light [%]")
    ax.set_ylabel("sun error [mrad]")
    ax.set_title("simulated: error of the per-photo sun estimate", fontsize=8)
    for ax, m in zip(axes[1:], ("overlap", "dice50")):
        data = [[r["at_true"][m] for r in groups["unblocked (all splits)"]],
                [r["at_own"][m] for r in groups["unblocked (all splits)"]],
                [r["at_own"][m] for g in list(groups)[1:] for r in groups[g]],
                [r["at_own"][m] for r in rr["real, 33 simulated heliostats"]],
                [r["at_own"][m] for r in rr["real, 10 controls"]]]
        ax.boxplot([[v for v in d if np.isfinite(v)] for d in data], showfliers=False)
        ax.set_xticks(range(1, 6), ["sim\ntrue sun", "sim\nown", "sim blocked\nown", "real\n33", "real\ncontrols"],
                      fontsize=7)
        ax.set_title({"overlap": "share of light in common", "dice50": "Dice of the core (50 % mask)"}[m], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "sun_match.png", dpi=160)
    print("\n".join(L))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("artist", "artist.scene.sun", "artist.field.kinematics_rigid_body"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=("sim", "real", "report", "fixed_sim", "fixed_real"))
    parser.add_argument("ids", nargs="*")
    args = parser.parse_args()
    if args.action == "report":
        report()
        return
    for hid in args.ids:
        if args.action.startswith("fixed_"):
            run_fixed(args.action.split("_")[1], hid)
        else:
            (run_sim if args.action == "sim" else run_real)(hid)


if __name__ == "__main__":
    main()
