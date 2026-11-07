"""Rank heliostats by the gap between the measured centroid and the TRUE reflection axis.

On the synthetic KR datasets both are known for every sample: the image centroid is stored as
`focal_spot_enu`, and theta* gives the true reflected central ray at the recorded motors. The gap
is the angle, seen from the mirror, between the true axis and the direction to the centroid
(the pointing error a perfect centroid fit would inherit), plus the distance on the target.

Every sample of every split is used. The `ideal_free` variant (ideal mirror, no blocking) is the
control: its gap must be small, which also validates the coordinate conventions.

Usage
-----
    python centroid_axis_gap_scan.py                    # -> centroid_axis_gap.{json,md}
    python centroid_axis_gap_scan.py --no-blocking      # also ranks by the no-blocking gap
                                                        # -> centroid_axis_gap_noblocking.md
"""
from __future__ import annotations

import json
import logging
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from artist.util import get_device, set_logger_config  # noqa: E402
from gen_kr_dataset import DATASET_ROOT  # noqa: E402
from heliostat_context import load_neighbourhood_scenario  # noqa: E402
from kr_loss_analysis import angle_mrad, apply_theta_star, hit_points, rays_for  # noqa: E402
from run_kr_loss_study import HELIOSTATS  # noqa: E402

log = logging.getLogger(__name__)
OUT = _here.parents[2] / "new_outputs" / "kr_loss_study"
VARIANTS = ("defl_block", "defl_free", "ideal_free")
# Variants whose generating theta* is no longer on disk. AD30's defl_block (2026-09-19) was made
# with a perturbation that never survived in perturbations.json (parallel generators overwrote
# each other's read-modify-write); its defl_free (2026-09-21) drew a new, stored one.
LOST_THETA = {"AD30": {"defl_block"}}
SPLITS = ("train", "val", "test")


def samples_for(variant: str, hid: str) -> list[dict]:
    out = []
    for sp in SPLITS:
        for d in sorted((DATASET_ROOT / variant / "dataset" / sp / hid).glob("[0-9]*")):
            out.append(json.loads((d / "calibration_properties.json").read_text()))
    return out


@torch.no_grad()
def main() -> None:
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    device = get_device()
    pert = json.loads((DATASET_ROOT / "perturbations.json").read_text())
    hels = [h for h in sorted(pert)
            if (DATASET_ROOT / "defl_block" / "dataset" / "train" / h).exists()
            or (DATASET_ROOT / "defl_free" / "dataset" / "train" / h).exists()]
    log.info(f"{len(hels)} heliostats with a dataset")

    rows = []
    for hid in hels:
        scenario = load_neighbourhood_scenario(hid, "real", device, surface_points_per_facet=2)
        hg = scenario.heliostat_field.heliostat_groups[0]
        kin = hg.kinematics
        hel_idx = hg.names.index(hid)
        base = apply_theta_star(kin, hid, hel_idx, device)
        rec = {"heliostat": hid, "in_study": hid in HELIOSTATS}
        for variant in VARIANTS:
            if variant in LOST_THETA.get(hid, ()):
                continue
            s = samples_for(variant, hid)
            if not s:
                continue
            r, o = rays_for(kin, hg, hel_idx, s, base, device)
            hit = hit_points(scenario, s, r, o, device)
            cen = torch.tensor([x["focal_spot_enu"][:3] for x in s], dtype=torch.float32,
                               device=device)
            gap_mrad = angle_mrad(r, F.normalize(cen - o, dim=-1)).cpu().numpy()
            gap_cm = ((cen - hit).norm(dim=-1) * 100).cpu().numpy()
            rec[variant] = {
                "n": len(s),
                "dist_m": float((hit - o).norm(dim=-1).mean()),
                "gap_mrad_median": float(np.median(gap_mrad)),
                "gap_mrad_mean": float(gap_mrad.mean()),
                "gap_mrad_max": float(gap_mrad.max()),
                "gap_cm_median": float(np.median(gap_cm)),
                "gap_cm_max": float(gap_cm.max()),
                "gap_mrad_per_sample": gap_mrad.tolist(),
            }
        rows.append(rec)
        b = rec.get("defl_block", {})
        log.info(f"{hid}: defl_block gap median {b.get('gap_mrad_median', float('nan')):.2f} mrad")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "centroid_axis_gap.json").write_text(json.dumps(rows, indent=1))

    blocked_rows = sorted((r for r in rows if "defl_block" in r),
                          key=lambda r: -r["defl_block"]["gap_mrad_mean"])
    lines = [
        "# Gap between measured centroid and true reflection axis (2026-09-21)",
        "",
        "Synthetic KR datasets, every sample of every split. Gap = angle at the mirror between the "
        "true reflected central ray (theta*, recorded motors) and the direction to the image "
        "centroid. Sorted by the mean gap with real mirror and blocking. `*` = one of the 10 "
        "loss-study heliostats. Generated by `centroid_axis_gap_scan.py`.",
        "",
        "| heliostat | dist [m] | n | real mirror + blocking: median / mean / max [mrad] | "
        "max [cm] | real mirror, no blocking: median / max | ideal, no blocking: median / max |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in blocked_rows:
        b, f_, i = r["defl_block"], r.get("defl_free"), r.get("ideal_free")
        fmt = lambda v: f"{v['gap_mrad_median']:.2f} / {v['gap_mrad_max']:.2f}" if v else "-"  # noqa: E731
        lines.append(
            f"| {r['heliostat']}{' *' if r['in_study'] else ''} | {b['dist_m']:.0f} | {b['n']} | "
            f"{b['gap_mrad_median']:.2f} / {b['gap_mrad_mean']:.2f} / {b['gap_mrad_max']:.2f} | "
            f"{b['gap_cm_max']:.0f} | {fmt(f_)} | {fmt(i)} |")
    (OUT / "centroid_axis_gap.md").write_text("\n".join(lines) + "\n")
    log.info(f"wrote {OUT / 'centroid_axis_gap.md'}")

    if "--no-blocking" in sys.argv:
        free = [r for r in rows if "defl_free" in r]
        free.sort(key=lambda r: -r["defl_free"]["gap_mrad_median"])
        lines = [
            "# Centroid vs true axis WITHOUT blocking (2026-09-21)",
            "",
            "Same metric as `centroid_axis_gap.md`, on the `defl_free` datasets (real mirror, "
            "no neighbours), sorted by the median gap. Where an ideal-mirror twin exists (the 10 "
            "loss-study heliostats) it shows the same gap, so without blocking the gap is set by "
            "the geometry (an oblique, canted mirror makes a lopsided spot), not by the "
            "deflectometry surface errors. The median gap is 0.9-2.9 cm on the target for every "
            "heliostat (max 2-6 cm), so in mrad the nearest heliostats rank highest; in cm AA23 "
            "leads (2.9 cm median). `*` = loss-study heliostat. AD30's "
            "blocking dataset is excluded: the theta* it was generated with is no longer on disk.",
            "",
            "| rank | heliostat | dist [m] | n | no blocking: median / mean / max [mrad] | max [cm] "
            "| ideal mirror: median | with blocking: median |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for k, r in enumerate(free, 1):
            f_, i, b = r["defl_free"], r.get("ideal_free"), r.get("defl_block")
            lines.append(
                f"| {k} | {r['heliostat']}{' *' if r['in_study'] else ''} | {f_['dist_m']:.0f} | "
                f"{f_['n']} | {f_['gap_mrad_median']:.2f} / {f_['gap_mrad_mean']:.2f} / "
                f"{f_['gap_mrad_max']:.2f} | {f_['gap_cm_max']:.0f} | "
                f"{i['gap_mrad_median']:.2f} | " if i else
                f"| {k} | {r['heliostat']}{' *' if r['in_study'] else ''} | {f_['dist_m']:.0f} | "
                f"{f_['n']} | {f_['gap_mrad_median']:.2f} / {f_['gap_mrad_mean']:.2f} / "
                f"{f_['gap_mrad_max']:.2f} | {f_['gap_cm_max']:.0f} | - | ")
            lines[-1] += (f"{b['gap_mrad_median']:.2f} |" if b else
                          "theta* lost |" if "defl_block" in LOST_THETA.get(r["heliostat"], ()) else "- |")
        (OUT / "centroid_axis_gap_noblocking.md").write_text("\n".join(lines) + "\n")
        log.info(f"wrote {OUT / 'centroid_axis_gap_noblocking.md'}")


if __name__ == "__main__":
    main()
