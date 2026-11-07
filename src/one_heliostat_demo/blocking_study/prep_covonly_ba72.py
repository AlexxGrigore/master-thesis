"""Covariance-only detection (registered L1 dropped, 2026-09-30): new flags, removal datasets and fitted specs.

For the 3-tilt world (sunvar) and the robustness world (sunaim), draws 0-7, from the STORED detector scores
(no re-rendering): flag = z of the covariance feature above the 99th percentile of the same z on the other
draws' clean sets. Then
  <world>_detected_cov/                  flagged photos removed            -> arms D3c / D4c
  <world>/blocker_spec3c_fitted.json     3 tilts per flagged photo         -> arms F3c / F4c
Photos newly flagged get the 3-tilt fit (sunblock_pipeline_ba72.fit); the other fits are reused.
Summary: new_outputs/BA72/blockmix/covonly_flags.md
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import tempfile

import numpy as np
import torch

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here))

log = logging.getLogger("covonly")
DRAWS = range(8)
FEATURE = "covariance_sun_proj"
WORLDS = {"sunvar": "blocker_spec3c_fitted.json", "sunaim": "blocker_spec4c_fitted.json"}


def records_dir(world: str, draw: int) -> pathlib.Path:
    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    if world == "sunvar" and draw == 0:
        return gen._ROOT / "new_outputs" / "BA72" / "sunblock_pipeline"
    return bm.root(draw) / world / "pipeline"


def main() -> None:
    import blockmix3_ba72 as b3
    import blockmix_ba72 as bm
    import gen_kr_dataset as gen
    import gen_study_dataset as gsd
    import sunblock_pipeline_ba72 as sp
    from blocking_detection_flux_ladder import LadderRenderer
    from blocking_utils import blocker_rotation_facing_direction, sample_key

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib", "gen_study", "sunblock", "blockmix"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    r = LadderRenderer(rays=gsd.N_RAYS, surface_points=gen.SURFACE_POINTS_PER_FACET, stage1_kinematics=False)
    hel_pos = r.hg.positions[r.hel_idx, :3].detach().cpu()
    name_row = {n: j for j, n in enumerate(r.hg.names)}
    clean = {d: json.loads((bm.root(d) / "defl_free" / "detector_scores.json").read_text()) for d in DRAWS}
    lines = ["# Covariance-only detection: flags per draw", "",
             "| world | draw | limit | caught | false alarms | kept | newly fitted |", "|---|---|---|---|---|---|---|"]
    for world, spec_name in WORLDS.items():
        for d in DRAWS:
            lim = float(np.quantile([x["z"][FEATURE] for o in DRAWS if o != d for x in clean[o]], 1 - bm.CALIB_FPR))
            scores = json.loads((bm.root(d) / world / "detector_scores.json").read_text())
            truth = {t["train_index"]: t for t in json.loads((bm.root(d) / world / "truth.json").read_text())}
            flagged = {x["train_index"] for x in scores if x["z"][FEATURE] > lim}
            blocked = {k for k, t in truth.items() if t["blocked"]}
            rec_path = records_dir(world, d) / "records.json"
            records = {x["train_index"]: x for x in json.loads(rec_path.read_text())}
            missing = sorted(flagged - set(records))
            if missing:  # fit the newly flagged photos in a scratch folder, then merge
                b3.configure(d)
                sp.VARIANT = world
                with tempfile.TemporaryDirectory() as tmp:
                    sp.OUT = pathlib.Path(tmp)
                    sp.fit(r, only=set(missing))
                    for x in json.loads((sp.OUT / "records.json").read_text()):
                        records[x["train_index"]] = x
                rec_path.write_text(json.dumps([records[k] for k in sorted(records)], indent=1))
            kept = b3._copy_without(bm.root(d) / world / "dataset", bm.root(d) / f"{world}_detected_cov" / "dataset",
                                    flagged)
            (bm.root(d) / f"{world}_detected_cov" / "removed.json").write_text(json.dumps(sorted(flagged)))
            spec, rows_out = {}, []
            for k in sorted(flagged):
                rec = records[k]
                if not rec["fit_tilts"]:
                    continue
                cal = json.loads((bm.root(d) / world / "dataset" / "train" / bm.HID / f"{k:04d}" /
                                  "calibration_properties.json").read_text())
                los = torch.tensor(cal["focal_spot_enu"][:3], dtype=torch.float) - hel_pos
                spec[sample_key(torch.tensor(cal["incident_ray_direction"], dtype=torch.float))] = {
                    name_row[n]: blocker_rotation_facing_direction(los, t) for n, t in rec["fit_tilts"].items()}
                rows_out.append({"train_index": k, "fit_tilts": rec["fit_tilts"], "fit_pct": rec["fit_pct"],
                                 "true_pct": rec["true_pct"]})
            (bm.root(d) / world / spec_name).write_text(json.dumps(bm._spec_json(spec, {
                "samples": rows_out, "detector": "covariance only", "limit": lim}), indent=1))
            line = (f"| {world} | {d} | {lim:.2f} | {len(flagged & blocked)}/{len(blocked)} | "
                    f"{len(flagged - blocked)}/{len(truth) - len(blocked)} | {kept} | {len(missing)} |")
            lines.append(line)
            log.info(line)
    out = gen._ROOT / "new_outputs" / "BA72" / "blockmix" / "covonly_flags.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
