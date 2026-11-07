"""Build neighbourhood scenarios that carry only the neighbours which measurably block.

`blockers.json` comes from a geometric cone test and lists 3 to 23 candidates per heliostat, but
the attribution pass shows one to three of them ever remove a ray. Exact blocking costs
O(rays x primitives), so the rest is pure overhead in every blocking-aware run.

This writes the measured member lists, builds a real-surface and a matching ideal-surface scenario
for each, and verifies that the trimmed scenario reproduces the full one's blocked fractions.

Usage
-----
    python build_trimmed_scenarios.py --write-members
    python build_trimmed_scenarios.py --build
    python build_trimmed_scenarios.py --verify
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import shutil
import sys

import h5py
import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_sh = _src / "one_heliostat_demo" / "single_heliostat"
for _p in (str(_src), str(_sh), str(_here)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.util import set_logger_config  # noqa: E402

import build_neighbourhood_scenario as builder  # noqa: E402
import config as cfg  # noqa: E402
import realdata_blocking_prestudy as pre  # noqa: E402
from blocking_utils import aimed_neighbour_surfaces  # noqa: E402
from train import _load_scenario, _load_split_real  # noqa: E402

log = logging.getLogger(__name__)
_ROOT = _here.parents[2]
FULL_ROOT = _ROOT / "scenarios" / "neighbourhoods"
TRIM_ROOT = _ROOT / "scenarios" / "neighbourhoods_trim"
ATTR = _ROOT / "new_outputs" / "realdata_blocking_prestudy" / "attribution"
MEMBERS = _ROOT / "new_outputs" / "realdata_blocking_prestudy" / "measured_blockers.json"
BENCHMARK = "benchmark_split-balanced_train-50_validation-20"
HELIOSTATS = ("AE32", "AF46", "AA23", "AI38", "AO29", "AY37", "BE25", "BE37", "BC60", "BA72")
KEEP_PCT = 0.1          # keep a neighbour that takes this share of rays on any single sample
VERIFY_TOL_PCT = 0.1    # trimmed and full blocked fractions must agree this closely
VERIFY_SAMPLES = 20
RAYS, SURFACE_POINTS = 8, 25


def use_benchmark() -> None:
    base = pathlib.Path(cfg.PAINT_DIR)
    cfg.BENCHMARK_NAME = BENCHMARK
    cfg.BENCHMARK_CSV = base / "splits" / f"{BENCHMARK}.csv"
    cfg.CALIBRATION_DIR = base / BENCHMARK / "calibration_properties"
    cfg.REAL_FLUX_DIR = base / BENCHMARK / "flux_image"


def write_members() -> dict:
    out: dict[str, list[str]] = {}
    detail = {}
    for hid in HELIOSTATS:
        a = json.loads((ATTR / f"{hid}.json").read_text())
        keep = sorted(b for b, v in a["per_blocker"].items() if v["max_pct"] >= KEEP_PCT)
        out[hid] = [hid] + keep
        detail[hid] = {"n_samples": a["n_samples"], "dropped": len(a["per_blocker"]) - len(keep),
                       "kept": {b: a["per_blocker"][b] for b in keep}}
        log.info(f"{hid}: keep {len(keep)} of {len(a['per_blocker'])} candidates {keep}")
    MEMBERS.write_text(json.dumps(
        {"threshold_pct_of_rays_on_any_sample": KEEP_PCT, "benchmark": BENCHMARK,
         "members": out, "detail": detail}, indent=1))
    log.info(f"wrote {MEMBERS}")
    return out


def build_all(force: bool) -> None:
    members = json.loads(MEMBERS.read_text())["members"]
    device = torch.device("cpu")
    for hid in HELIOSTATS:
        for ideal in (False, True):
            path = builder.build(
                heliostat_id=hid, paint_dir=pathlib.Path(cfg.PAINT_DIR), scenario_root=TRIM_ROOT,
                ideal_only=ideal, forward_m=30.0, lateral_m=6.0, force=force, device=device,
                members_override=members[hid])
            if ideal:
                matched = path.with_name("scenario_ideal_matched.h5")
                shutil.move(path, matched)
                path = matched
            log.info(f"  -> {path}")
        names = []
        for f in ("scenario.h5", "scenario_ideal_matched.h5"):
            with h5py.File(TRIM_ROOT / hid / f, "r") as fh:
                names.append(sorted(fh["heliostats"].keys()))
        if names[0] != names[1] or names[0] != sorted(members[hid]):
            raise RuntimeError(f"{hid}: member mismatch real={names[0]} ideal={names[1]} "
                               f"expected={sorted(members[hid])}")
        log.info(f"{hid}: {len(names[0])} members, real and ideal match")


@torch.no_grad()
def verify() -> None:
    """Trace the same samples through the full and the trimmed scenario and compare."""
    use_benchmark()
    cfg.SURFACE_POINTS_PER_FACET = SURFACE_POINTS
    device = torch.device("cpu")
    worst_all = []
    for hid in HELIOSTATS:
        per_root = {}
        for tag, root in (("full", FULL_ROOT), ("trim", TRIM_ROOT)):
            scenario, hg, _d, hel_idx = _load_scenario(
                hid, cfg, device, scenario_path=root / hid / "scenario.h5")
            scenario.set_number_of_rays(RAYS)
            pre.apply_sunshape(scenario, RAYS,
                               pre.calibrated_sunshape_std_mrad(hid) or pre.ARTIST_DEFAULT_SUNSHAPE_STD_MRAD,
                               device)
            _f, cents, rays, _m, _a, tmask = _load_split_real(hid, cfg, "test", hg, scenario, device)
            rec = int(scenario.solar_tower.target_name_to_index[pre.RECEIVER])
            pick = [int(i) for i in np.linspace(0, rays.shape[0] - 1,
                                                min(VERIFY_SAMPLES, rays.shape[0])).round()]
            vals = []
            for i in pick:
                sun, ti, aim = rays[i].float(), int(tmask[i]), cents[i].float()
                surf = aimed_neighbour_surfaces(hg, scenario, sun, ti, device,
                                                target_index_override=rec)
                bf, _c = pre.trace(scenario, hg, hel_idx, sun, ti, aim, surf, device)
                vals.append(np.nan if bf is None else bf * 100)
            per_root[tag] = np.array(vals)
        d = np.abs(per_root["full"] - per_root["trim"])
        worst = float(np.nanmax(d))
        worst_all.append((hid, worst))
        flag = "OK " if worst <= VERIFY_TOL_PCT else "FAIL"
        log.info(f"{flag} {hid}: full {np.nanmean(per_root['full']):5.1f} % vs trimmed "
                 f"{np.nanmean(per_root['trim']):5.1f} % mean, worst sample differs by {worst:.2f} pp")
    bad = [h for h, w in worst_all if w > VERIFY_TOL_PCT]
    print("\nverification:", "all heliostats agree" if not bad else f"MISMATCH on {bad}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-members", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.write_members:
        write_members()
    if args.build:
        build_all(args.force)
    if args.verify:
        verify()


if __name__ == "__main__":
    main()
