"""How much blocking is actually present in the REAL calibration samples, per neighbour-pose convention.

The real-data loss study needs a "blocking modelled" condition, but PAINT never recorded where the
neighbours were pointing when each image was taken. Two conventions bracket the truth:

    receiver        every identified blocker aims at the receiver, i.e. the plant is producing and
                    one heliostat has been taken out for calibration.
    receiver_stow   same, but the front row is stowed horizontal. Mildest case.
    same_target     every blocker aims at the same calibration target as the studied heliostat.
                    Worst case, and the convention every earlier blocking script here used.
    same_stow       same_target with the front row stowed horizontal.

Reference is the same sample with no blocking at all. Whichever conventions turn out
indistinguishable from each other do not need separate conditions in the real-data loss study.

Aim points are the MEASURED centroids, never the target centre, matching the calibration convention.

Usage
-----
    python realdata_blocking_prestudy.py AE32
    python realdata_blocking_prestudy.py --aggregate
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.util import set_logger_config  # noqa: E402

import config as cfg  # noqa: E402
from be25_centroid_scatter_no_blocking import (ARTIST_DEFAULT_SUNSHAPE_STD_MRAD,  # noqa: E402
                                               apply_sunshape, calibrated_sunshape_std_mrad)
from blocking_utils import aimed_neighbour_surfaces, one_hot_mask  # noqa: E402
from brute_blocking import exact_blocking  # noqa: E402
from pose_diversity_blocking_sweep import _classify_front_row  # noqa: E402
from train import _load_scenario, _load_split_real  # noqa: E402

log = logging.getLogger(__name__)
_ROOT = _here.parents[2]
NEIGHBOURHOODS = _ROOT / "scenarios" / "neighbourhoods"
OUT = _ROOT / "new_outputs" / "realdata_blocking_prestudy"
RECEIVER = "receiver"
CONVENTIONS = ("receiver", "receiver_stow", "same_target", "same_stow")
N_SAMPLES = 15
RAYS = 8
SURFACE_POINTS = 25
# Front row = a candidate blocker with no other candidate blocker standing closer in roughly the
# same line of sight (the angular test validated in pose_diversity_blocking_sweep). An earlier
# version also required the blocker to be within 7 m, which silently stowed nothing on heliostats
# whose nearest row sits just beyond that, so the distance cut is gone.


def candidate_blockers(hid: str, target_name: str) -> list[str]:
    b = json.loads((NEIGHBOURHOODS / hid / "blockers.json").read_text())
    names = b["per_target"].get(target_name, b["blockers"])
    return [n for n in names if n != hid]


def trace(scenario, hg, hel_idx, sun, target_index, aim_point, surfaces, device, seed=7):
    """One forward pass, returning (blocked fraction, centroid in world coords)."""
    mask = one_hot_mask(hel_idx, 1, hg.number_of_heliostats, device)
    with torch.no_grad():
        hg.activate_heliostats(active_heliostats_mask=mask, device=device)
        hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim_point.view(1, 4), incident_ray_directions=sun.view(1, 4),
            active_heliostats_mask=mask, device=device)
        rt = HeliostatRayTracer(scenario=scenario, heliostat_group=hg, blocking_active=False,
                                world_size=1, rank=0, batch_size=1, random_seed=seed)
        idx = torch.tensor([target_index], device=device)
        if surfaces is None:
            flux, _, _, bf = rt.trace_rays(incident_ray_directions=sun.view(1, 4),
                                           active_heliostats_mask=mask,
                                           target_area_indices=idx, device=device)
        else:
            rt.blocking_active = True
            rt.blocking_heliostat_surfaces_active = surfaces.to(device)
            with exact_blocking():
                flux, _, _, bf = rt.trace_rays(incident_ray_directions=sun.view(1, 4),
                                               active_heliostats_mask=mask,
                                               target_area_indices=idx, device=device)
    if float(flux.sum().item()) <= 0.0:
        return None, None
    com = get_center_of_mass(bitmaps=flux, device=device)
    cent = bitmap_coordinates_to_target_coordinates(
        bitmap_coordinates=com, bitmap_resolution=rt.bitmap_resolution,
        solar_tower=scenario.solar_tower, target_area_indices=idx, device=device)[0]
    return float(1.0 - bf.item()), cent[:3].cpu().numpy()


def run(hid: str) -> dict:
    device = torch.device("cpu")
    cfg.SURFACE_POINTS_PER_FACET = SURFACE_POINTS
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=NEIGHBOURHOODS / hid / "scenario.h5")
    scenario.set_number_of_rays(RAYS)
    apply_sunshape(scenario, RAYS, calibrated_sunshape_std_mrad(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, device)

    data = _load_split_real(hid, cfg, "train", hg, scenario, device)
    if data is None:
        raise RuntimeError(f"{hid}: no real train split")
    _flux, centroids, rays, _motor, _active, target_mask = data
    n = rays.shape[0]
    pick = np.linspace(0, n - 1, min(N_SAMPLES, n)).round().astype(int)
    log.info(f"{hid}: {n} real train samples, using {len(pick)}")

    receiver_index = int(scenario.solar_tower.target_name_to_index[RECEIVER])
    names = [str(x) for x in hg.names]
    records = []
    for i in pick:
        i = int(i)
        sun = rays[i].float().to(device)
        target_index = int(target_mask[i])
        target_name = [k for k, v in scenario.solar_tower.target_name_to_index.items()
                       if int(v) == target_index][0]
        aim = centroids[i].float().to(device)

        blockers = candidate_blockers(hid, target_name)
        rows = [names.index(b) for b in blockers if b in names]
        if not rows:
            continue
        front_flag, dist, _ = _classify_front_row(hid, blockers)
        front = [b for b in blockers if front_flag[b]]
        front_rows = [names.index(b) for b in front if b in names]

        ref_bf, ref_c = trace(scenario, hg, hel_idx, sun, target_index, aim, None, device)
        if ref_c is None:
            continue
        rec = {"sample": i, "target": target_name, "n_blockers": len(rows), "front_row": front}
        ok = True
        for name, override, stow in (("receiver", receiver_index, False),
                                     ("receiver_stow", receiver_index, True),
                                     ("same_target", None, False),
                                     ("same_stow", None, True)):
            surf = aimed_neighbour_surfaces(
                hg, scenario, sun, target_index, device, target_index_override=override,
                fixed_tilt_rows=front_rows if stow else None, fixed_tilt=1.0 if stow else None)
            bf, c = trace(scenario, hg, hel_idx, sun, target_index, aim, surf, device)
            if c is None:
                ok = False
                break
            rec[f"{name}_blocked_frac"] = bf
            rec[f"{name}_shift_mrad"] = float(np.linalg.norm(c - ref_c) / hel_dist_m * 1000.0)
        if not ok:
            continue
        records.append(rec)
        log.info(f"  [{len(records)}/{len(pick)}] {target_name[:18]:18s} " + "  ".join(
            f"{k} {rec[k + '_blocked_frac'] * 100:4.1f}%/{rec[k + '_shift_mrad']:.2f}"
            for k in ("receiver", "receiver_stow", "same_target", "same_stow")))

    res = {"heliostat": hid, "tower_distance_m": hel_dist_m, "records": records}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{hid}.json").write_text(json.dumps(res, indent=1))
    if records:
        for key in CONVENTIONS:
            bf = np.array([r[f"{key}_blocked_frac"] for r in records]) * 100
            sh = np.array([r[f"{key}_shift_mrad"] for r in records])
            log.info(f"{hid} {key}: blocked {bf.mean():.1f}% (max {bf.max():.1f}), "
                     f"shift median {np.median(sh):.2f} max {sh.max():.2f} mrad")
    return res


def attribute(hid: str) -> dict:
    """Per-neighbour blocking attribution: how many rays does EACH candidate actually remove?

    `blockers.json` is a geometric cone test, so its list is candidates, not verified blockers. For
    each candidate in turn, every OTHER candidate is stowed horizontal and the sample is traced, so
    what is left is that one neighbour's own contribution above the all-stowed floor.

    Run over EVERY sample of EVERY split, not a subsample: a neighbour can block at one sun position
    and not at another, and the trimmed scenarios built from this are evaluated on the test split
    too, so measuring on train alone would leave an untested assumption. The summary reports the
    worst sample and on what share of samples the neighbour blocks at all, next to the mean.

    ARTIST's own `soft_ray_blocking_mask` returns a per-primitive mask and could answer this in one
    pass, but which primitives reach it is decided by `lbvh_filter_blocking_planes`, the filter that
    silently drops blockers (see `brute_blocking`), so this goes through `exact_blocking` instead.
    """
    device = torch.device("cpu")
    cfg.SURFACE_POINTS_PER_FACET = SURFACE_POINTS
    scenario, hg, hel_dist_m, hel_idx = _load_scenario(
        hid, cfg, device, scenario_path=NEIGHBOURHOODS / hid / "scenario.h5")
    scenario.set_number_of_rays(RAYS)
    apply_sunshape(scenario, RAYS, calibrated_sunshape_std_mrad(hid) or ARTIST_DEFAULT_SUNSHAPE_STD_MRAD, device)
    parts = [_load_split_real(hid, cfg, sp, hg, scenario, device)
             for sp in ("train", "validation", "test")]
    parts = [p_ for p_ in parts if p_ is not None]
    centroids = torch.cat([p_[1] for p_ in parts], dim=0)
    rays = torch.cat([p_[2] for p_ in parts], dim=0)
    target_mask = torch.cat([p_[5] for p_ in parts], dim=0)

    pick = list(range(rays.shape[0]))          # every sample of every split
    receiver_index = int(scenario.solar_tower.target_name_to_index[RECEIVER])
    names = [str(x) for x in hg.names]
    per: dict[str, list[float]] = {}
    floor: list[float] = []
    for i in pick:
        sun, ti, aim = rays[i].float().to(device), int(target_mask[i]), centroids[i].float().to(device)
        tname = [k for k, v in scenario.solar_tower.target_name_to_index.items() if int(v) == ti][0]
        cand = [b for b in candidate_blockers(hid, tname) if b in names]
        rows = [names.index(b) for b in cand]
        base, _ = trace(scenario, hg, hel_idx, sun, ti, aim, aimed_neighbour_surfaces(
            hg, scenario, sun, ti, device, target_index_override=receiver_index,
            fixed_tilt_rows=rows, fixed_tilt=1.0), device)     # everyone stowed: the floor
        if base is None:
            continue
        floor.append(base)
        for b, r in zip(cand, rows):
            others = [x for x in rows if x != r]
            surf = aimed_neighbour_surfaces(hg, scenario, sun, ti, device,
                                            target_index_override=receiver_index,
                                            fixed_tilt_rows=others or None,
                                            fixed_tilt=1.0 if others else None)
            bf, _ = trace(scenario, hg, hel_idx, sun, ti, aim, surf, device)
            if bf is not None:
                per.setdefault(b, []).append(max(0.0, bf - base))
    out = {"heliostat": hid, "n_samples": len(floor),
           "floor_blocked_frac": float(np.mean(floor)) if floor else 0.0,
           "per_blocker": {b: {"mean_pct": float(np.mean(v) * 100),
                               "max_pct": float(np.max(v) * 100),
                               "share_of_samples_blocking": float(np.mean(np.array(v) >= 0.005))}
                           for b, v in per.items()}}
    (OUT / "attribution").mkdir(parents=True, exist_ok=True)
    (OUT / "attribution" / f"{hid}.json").write_text(json.dumps(out, indent=1))
    real = {b: v for b, v in out["per_blocker"].items() if v["max_pct"] >= 0.5}
    log.info(f"{hid}: {len(real)}/{len(out['per_blocker'])} candidates block on at least one of "
             f"{len(floor)} samples: " + ", ".join(
                 f"{b} mean {v['mean_pct']:.1f}% max {v['max_pct']:.1f}% on "
                 f"{v['share_of_samples_blocking'] * 100:.0f}% of samples"
                 for b, v in sorted(real.items(), key=lambda kv: -kv[1]["max_pct"])))
    return out


def aggregate() -> None:
    files = sorted(OUT.glob("*.json"))
    rows = []
    for f in files:
        if f.name.startswith("_"):
            continue
        d = json.loads(f.read_text())
        rec = d["records"]
        if not rec:
            continue
        g = lambda k: np.array([r[k] for r in rec])  # noqa: E731
        row = {"heliostat": d["heliostat"], "tower_m": d["tower_distance_m"],
               "n_blockers": int(np.median(g("n_blockers"))),
               "n_front": int(np.median([len(r["front_row"]) for r in rec]))}
        for k in CONVENTIONS:
            row[f"{k}_blocked_pct"] = float(g(f"{k}_blocked_frac").mean() * 100)
            row[f"{k}_shift_mrad"] = float(np.median(g(f"{k}_shift_mrad")))
        rows.append(row)
    rows.sort(key=lambda r: -r["same_target_blocked_pct"])
    print(f"{'hel':6s} {'tower':>6s} {'blk':>4s} {'frnt':>4s} | " +
          " | ".join(f"{k[:9]:>9s} %/mrad" for k in CONVENTIONS))
    for r in rows:
        cells = " | ".join(f"{r[k + '_blocked_pct']:5.1f}/{r[k + '_shift_mrad']:5.2f}" for k in CONVENTIONS)
        print(f"{r['heliostat']:6s} {r['tower_m']:6.0f} {r['n_blockers']:4d} {r['n_front']:4d} | {cells}")
    (OUT / "_summary.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {OUT / '_summary.json'} ({len(rows)} heliostats)")


def plot() -> None:
    """Blocking severity against tower distance, for the two neighbour poses that differ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((OUT / "_summary.json").read_text())
    d = np.array([r["tower_m"] for r in rows])
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 140})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    for ax, key, ylab in ((axes[0], "blocked_pct", "Blocked rays [%]"),
                          (axes[1], "shift_mrad", "Centroid shift from blocking [mrad]")):
        ax.scatter(d, [r[f"receiver_stow_{key}"] for r in rows], c="#2ca02c", marker="s", s=52,
                   label="front row stowed", zorder=3, edgecolors="none")
        ax.scatter(d, [r[f"receiver_{key}"] for r in rows], facecolors="none", marker="o", s=92,
                   edgecolors="#d62728", linewidths=1.8, label="every neighbour pointing", zorder=4)
        ax.set_xlabel("Distance to the tower [m]")
        ax.set_ylabel(ylab)
        top = ax.get_ylim()[1]
        for x0, x1, name in ((52, 88, "near"), (88, 130, "mid"), (150, 235, "far")):
            ax.axvspan(x0, x1, color="0.93", zorder=0)
            ax.text((x0 + x1) / 2, top * 0.99, name, ha="center", va="top", color="0.4",
                    fontsize=11)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("How much blocking the real calibration samples actually contain",
                 fontsize=15, fontweight="bold")
    fig.text(0.5, 0.005, "The front row accounts for nearly all of it: stowing it leaves under 2 % "
                         "everywhere. 61 heliostats, 15 real samples each.",
             ha="center", fontsize=11, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    q = OUT / "blocking_vs_distance.png"
    fig.savefig(q, bbox_inches="tight")
    print("wrote", q)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("heliostat", nargs="?")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--attribute", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--benchmark", help="PAINT benchmark name to read the real samples from")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.benchmark:
        base = pathlib.Path(cfg.PAINT_DIR)
        cfg.BENCHMARK_NAME = args.benchmark
        cfg.BENCHMARK_CSV = base / "splits" / f"{args.benchmark}.csv"
        cfg.CALIBRATION_DIR = base / args.benchmark / "calibration_properties"
        cfg.REAL_FLUX_DIR = base / args.benchmark / "flux_image"
    if args.attribute:
        attribute(args.heliostat)
    elif args.plot:
        plot()
    elif args.aggregate:
        aggregate()
    else:
        run(args.heliostat)


if __name__ == "__main__":
    main()
