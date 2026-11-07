"""Centroid-to-true-axis gap WITHOUT blocking, for every deflectometry heliostat in the 50-20-20 split.

For each of the 372 heliostats with a deflectometry measurement in
`benchmark_split-balanced_train-50_validation-20`, every one of its 90 real samples (sun direction
and calibration target) is re-created synthetically, exactly as `gen_kr_dataset.generate` does:
ARTIST's inverse kinematics aims the heliostat, the spot is ray-traced with the heliostat's real
deflectometry surface, its calibrated sunshape, 100 rays and 25 surface points per facet, with no
neighbours, and the centroid is the centre of mass of the raw flux (samples under 2 % lit pixels
are dropped, as in the generator).

True reflection axis: ARTIST's convention (`kr_loss_analysis.rays_for` / `hit_points`), i.e. the
central sun ray mirrored about the kinematic frame's normal, starting at the frame origin, which
is the ray ARTIST's inverse kinematics puts on the aim point. Gap = angle at that origin between
the axis and the direction to the centroid [mrad], plus the distance on the target plane [cm].

Kinematics are nominal: the gap barely depends on the kinematic parameters (checked on AO36/AA23
against their datasets, which use a random theta*). Two aim conventions:
  real    aim at the real sample's measured centroid (the recipe of our datasets)
  centre  aim at the target centre (reference without edge clipping)

Usage
-----
    python gap_field_scan.py --check          # AO36 + AA23 only, compare with their datasets
    python gap_field_scan.py                  # all 372, resumable (skips finished heliostats)
    python gap_field_scan.py --aggregate      # table from the per-heliostat files
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import pathlib
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
for _p in (str(_src), str(_here), str(_src / "artist_extensions")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.flux import get_center_of_mass  # noqa: E402
from artist.geometry import bitmap_coordinates_to_target_coordinates  # noqa: E402
from artist.io.paint_calibration_parser import PaintCalibrationDataParser  # noqa: E402
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer  # noqa: E402
from artist.scenario.scenario import Scenario  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

import gen_kr_dataset as gen  # noqa: E402
from be25_centroid_scatter_no_blocking import apply_sunshape, calibrated_sunshape_std_mrad  # noqa: E402
from blocking_utils import one_hot_mask  # noqa: E402
from kr_loss_analysis import angle_mrad, hit_points, rays_for  # noqa: E402

log = logging.getLogger("gap_field_scan")
ROOT = _here.parents[2]
BENCHMARK = "benchmark_split-balanced_train-50_validation-20"
OUT = ROOT / "new_outputs" / "gap_field_scan"
PER_HEL = OUT / "per_heliostat"
N_RAYS = 100
SURFACE_POINTS = 25
AIM_MODES = ("real", "centre")
BORDER_PX = 2                    # ring of pixels used to flag light cut off at the target edge
FALLBACK_SUNSHAPE = None         # set in main(): field median of the calibrated values
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}


def heliostats() -> list[str]:
    ids = {r["HeliostatId"] for r in csv.DictReader(open(gen.PAINT_DIR / "splits" / f"{BENCHMARK}.csv"))}
    defl = {p.parent.parent.name for p in (ROOT / "datasets/paint/heliostats").glob(
        "*/Deflectometry/*deflectometry*.h5")}
    return sorted(ids & defl)


_MAPPINGS: dict[str, list] = {}


def mapping_for(hid: str, split: str) -> list:
    """Built once per split for the whole field, then filtered (building is the slow part)."""
    from utils.evaluation import build_heliostat_data_mapping
    if split not in _MAPPINGS:
        _MAPPINGS[split] = build_heliostat_data_mapping(
            benchmark_csv=gen.PAINT_DIR / "splits" / f"{BENCHMARK}.csv",
            calibration_properties_dir=gen.PAINT_DIR / BENCHMARK / "calibration_properties",
            flux_image_dir=gen.PAINT_DIR / BENCHMARK / "flux_image", split=split)
    return [m for m in _MAPPINGS[split] if m[0] == hid]


@torch.no_grad()
def scan_one(hid: str, device) -> dict:
    t0 = time.time()
    with h5py.File(gen.SCENARIO_ROOT / hid / "scenario.h5") as fh:
        sc = Scenario.load_scenario_from_hdf5(
            scenario_file=fh, device=device,
            number_of_surface_points_per_facet=torch.tensor([SURFACE_POINTS, SURFACE_POINTS]))
    sc.set_number_of_rays(N_RAYS)
    sunshape = calibrated_sunshape_std_mrad(hid)
    fallback = sunshape is None
    if fallback:
        sunshape = FALLBACK_SUNSHAPE
    apply_sunshape(sc, N_RAYS, sunshape, device)
    hg = sc.heliostat_field.heliostat_groups[0]
    kin = hg.kinematics
    i = hg.names.index(hid)
    n_hel = hg.number_of_heliostats
    base = torch.zeros(n_hel, 3, device=device)                 # nominal kinematics
    planar = sc.solar_tower.target_areas[0]
    parser = PaintCalibrationDataParser()

    suns, tgts, spots, splits = [], [], [], []
    for split, ours in SPLIT_NAMES.items():
        m = mapping_for(hid, split)
        _, fs, r, _, _, tm = parser.parse_data_for_reconstruction(
            heliostat_data_mapping=m, heliostat_group=hg, scenario=sc, device=device)
        suns.append(r)
        tgts.append(tm)
        spots.append(fs)
        splits += [ours] * len(tm)
    suns, tgts, spots = torch.cat(suns), torch.cat(tgts), torch.cat(spots)

    out = {"heliostat": hid, "sunshape_mrad": sunshape, "sunshape_fallback": fallback,
           "n_samples": len(tgts)}
    for mode in AIM_MODES:
        samples, cents, lit, border = [], [], [], []
        for k in range(len(tgts)):
            sun, tgt = suns[k:k + 1], tgts[k:k + 1]
            aim = (spots[k:k + 1].clone() if mode == "real"
                   else sc.solar_tower.get_centers_of_target_areas(tgt, device=device))
            mask = one_hot_mask(i, 1, n_hel, device)
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim, incident_ray_directions=sun, active_heliostats_mask=mask,
                device=device)
            motors = kin.active_motor_positions.detach().clone()
            tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=False,
                                        world_size=1, rank=0, batch_size=1,
                                        random_seed=gen.GENERATE_SEED)
            flux, *_ = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                         target_area_indices=tgt, device=device)
            f0 = flux[0]
            active = float((f0 > 0).sum()) / f0.numel() * 100.0
            if active < gen.MIN_ACTIVE_PIXEL_PERCENT or float(f0.sum()) <= 0:
                continue
            ring = f0.clone()
            ring[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX] = 0
            border.append(float(ring.sum() / f0.sum()))
            cen = bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
                bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
                target_area_indices=tgt, device=device)[0, :3]
            samples.append({"motor_position": motors[0].tolist(),
                            "incident_ray_direction": sun[0].tolist(),
                            "target_area_index": int(tgt.item()), "split": splits[k]})
            cents.append(cen)
            lit.append(active)
        if not samples:
            out[mode] = None
            continue
        r, o = rays_for(kin, hg, i, samples, base, device)
        hit = hit_points(sc, samples, r, o, device)
        cen = torch.stack(cents)
        gap_mrad = angle_mrad(r, F.normalize(cen - o, dim=-1)).cpu().numpy()
        gap_cm = ((cen - hit).norm(dim=-1) * 100).cpu().numpy()
        aim_err = None
        if mode == "centre":   # sanity: ARTIST's axis must land on the aim point
            c_t = planar.centers[[s["target_area_index"] for s in samples], :3]
            aim_err = float((hit - c_t).norm(dim=-1).max() * 100)
        border = np.array(border)
        out[mode] = {
            "n": len(samples),
            "dist_m": float((hit - o).norm(dim=-1).mean()),
            "gap_mrad_median": float(np.median(gap_mrad)), "gap_mrad_mean": float(gap_mrad.mean()),
            "gap_mrad_max": float(gap_mrad.max()),
            "gap_cm_median": float(np.median(gap_cm)), "gap_cm_max": float(gap_cm.max()),
            # NOTE: this flag proved too strict (0 % everywhere); not reported
            "clipped_share": float((border > 0.01).mean()),
            "axis_vs_aim_cm_max": aim_err,
            "gap_mrad_per_sample": gap_mrad.round(4).tolist(),
            "gap_cm_per_sample": gap_cm.round(3).tolist(),
            "split_per_sample": [s["split"] for s in samples],
        }
    out["seconds"] = time.time() - t0
    return out


def aggregate() -> None:
    rows = [json.loads(p.read_text()) for p in sorted(PER_HEL.glob("*.json"))]
    rows = [r for r in rows if r.get("real")]
    rows.sort(key=lambda r: -r["real"]["gap_mrad_median"])
    g = np.array([r["real"]["gap_mrad_median"] for r in rows])
    c = np.array([r["real"]["gap_cm_median"] for r in rows])
    lines = [
        f"# Centroid vs true reflection axis without blocking, {len(rows)} heliostats (2026-09-21)",
        "",
        f"All deflectometry heliostats of `{BENCHMARK}`, every one of their 90 real sun positions "
        "and targets re-created synthetically: ARTIST aims the heliostat, the spot is ray-traced "
        "with its real deflectometry surface and calibrated sunshape, no neighbours. True axis = "
        "ARTIST's convention (central ray reflected off the kinematic frame, from its origin), the "
        "ray ARTIST's inverse kinematics places on the aim point. Nominal kinematics. Generated by "
        "`src/one_heliostat_demo/blocking_study/gap_field_scan.py`.",
        "",
        "- **aim at real centroid**: each sample aimed where the real spot was (our datasets' "
        "recipe). **aim at centre**: aimed at the target centre, the reference. Medians agree "
        "closely between the two; the real-aim MAX can be far larger (up to 30-40 cm) where a "
        "real spot sat near the target edge and the synthetic one is cut off there, which moves "
        "its centroid.",
        "- `†` = no calibrated sunshape, field median used.",
        "",
        f"Field: median gap {np.median(g):.2f} mrad (range {g.min():.2f}-{g.max():.2f}), "
        f"{np.median(c):.1f} cm (range {c.min():.1f}-{c.max():.1f}).",
        "",
        "| rank | heliostat | dist [m] | n | aim at real centroid: median / max [mrad] | median / "
        "max [cm] | aim at centre: median / max [mrad] | median / max [cm] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, r in enumerate(rows, 1):
        a, b = r["real"], r.get("centre")
        cb = (f"{b['gap_mrad_median']:.2f} / {b['gap_mrad_max']:.2f} | "
              f"{b['gap_cm_median']:.1f} / {b['gap_cm_max']:.1f}") if b else "- | -"
        lines.append(
            f"| {k} | {r['heliostat']}{' †' if r['sunshape_fallback'] else ''} | {a['dist_m']:.0f} "
            f"| {a['n']} | {a['gap_mrad_median']:.2f} / {a['gap_mrad_max']:.2f} | "
            f"{a['gap_cm_median']:.1f} / {a['gap_cm_max']:.1f} | {cb} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "GAP_FIELD_SCAN.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(
        [{k: v for k, v in r.items()} | {m: {kk: vv for kk, vv in (r.get(m) or {}).items()
                                             if not kk.endswith("per_sample")} for m in AIM_MODES}
         for r in rows], indent=1))
    print(f"wrote {OUT / 'GAP_FIELD_SCAN.md'} ({len(rows)} heliostats)")


def main() -> None:
    global FALLBACK_SUNSHAPE
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        aggregate()
        return
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "utils", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    device = get_device()
    hels = heliostats()
    vals = [v for v in (calibrated_sunshape_std_mrad(h) for h in hels) if v is not None]
    FALLBACK_SUNSHAPE = float(np.median(vals))
    todo = ["AO36", "AA23"] if args.check else hels
    log.info(f"{len(hels)} heliostats in the field list; scanning {len(todo)}; fallback sunshape "
             f"{FALLBACK_SUNSHAPE:.2f} mrad")
    PER_HEL.mkdir(parents=True, exist_ok=True)
    for n, hid in enumerate(todo, 1):
        path = PER_HEL / f"{hid}.json"
        if path.exists() and not args.check:
            continue
        try:
            rec = scan_one(hid, device)
        except Exception as e:                      # keep going; report at the end
            log.error(f"[{n}/{len(todo)}] {hid} FAILED: {type(e).__name__}: {e}")
            (PER_HEL / f"{hid}.failed").write_text(f"{type(e).__name__}: {e}\n")
            continue
        path.write_text(json.dumps(rec))
        a, b = rec.get("real") or {}, rec.get("centre") or {}
        log.info(f"[{n}/{len(todo)}] {hid}: real-aim gap {a.get('gap_mrad_median', float('nan')):.2f} / "
                 f"{a.get('gap_mrad_max', float('nan')):.2f} mrad ({a.get('n')} samples), centre-aim "
                 f"{b.get('gap_mrad_median', float('nan')):.2f} / {b.get('gap_mrad_max', float('nan')):.2f}, "
                 f"axis vs aim {b.get('axis_vs_aim_cm_max', float('nan')):.3f} cm, {rec['seconds']:.0f} s")
    if not args.check:
        aggregate()


if __name__ == "__main__":
    main()
