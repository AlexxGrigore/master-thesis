"""Calibrated beams of finished REAL-data fits on their test photos (evaluation only, no training).

For each heliostat and run (experiment folder x mode) this loads the saved
``stage2_checkpoint.pt`` through ``train.run``'s ``stage1_checkpoint`` path, captures the
reflected beam of every test photo inside ``_direction_error_mrad`` (the same beam the
direction error uses: sun reflected about the kinematic normal at the recorded motors) and
stops before any optimisation. Two runs of the same heliostat share the test photos, so the
angle between their beams measures how far one calibration moved from the other.

Writes one JSON line per run: heliostat, experiment, mode, the captured direction error
(mean, as a check against run_meta.json) and ``r_pred`` (unit vectors, ENU).

Usage (from ``src/``, on DAIC)::

    python slurm/real_axis_vectors.py --out real_beams.jsonl \
        --runs blocking_calibration_v3/no_blocking_window_sun blocking_calibration_v3/score_tilts ...
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import config as paths  # noqa: E402


class _Captured(Exception):
    """Raised to stop ``train.run`` once the loaded fit has been evaluated."""


def evaluate(hid: str, ckpt: pathlib.Path, tmp: pathlib.Path) -> dict:
    """Direction error and calibrated beams of one finished real fit."""
    import run_calibration
    from artist.scenario.scenario import Scenario
    from artist.util import constants as _const
    from artist.util import get_device, setup_distributed_environment

    from calibration import train

    ns = types.SimpleNamespace(stage1_epochs=100, stage2_epochs=500, surface_points=100, rays=10,
                               patience=0, min_delta=0.1, smoke_test=False, seed=0)
    cfg = run_calibration.build_config(ns)
    scenario = pathlib.Path(paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=hid))
    calls: list[tuple[np.ndarray, np.ndarray]] = []
    original = train._direction_error_mrad

    def capture(kinematic, hg, motor_positions, incident_rays, target_centroids, active_mask, base_pos_dev, device):
        errs = original(kinematic, hg, motor_positions, incident_rays, target_centroids, active_mask,
                        base_pos_dev, device)
        with torch.no_grad():  # the same reflected beam as the original, kept as vectors
            hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
            rep = base_pos_dev.repeat_interleave(active_mask, dim=0)
            kinematic.active_heliostat_positions = kinematic.active_heliostat_positions + torch.cat(
                [rep, torch.zeros(rep.shape[0], 1, device=device)], dim=1)
            n = train._concentrator_normal_from_motors(kinematic, motor_positions, device)
            d_in = torch.nn.functional.normalize(incident_rays[:, :3].to(device), dim=-1)
            r = torch.nn.functional.normalize(d_in - 2 * (d_in * n).sum(-1, keepdim=True) * n, dim=-1)
        calls.append((r.double().cpu().numpy(), errs))
        if len(calls) == 2:  # 1 = before training, 2 = the loaded Stage-2 fit
            raise _Captured
        return errs

    train._direction_error_mrad = capture
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        n_groups = Scenario.get_number_of_heliostat_groups_from_hdf5(scenario)
        with setup_distributed_environment(number_of_heliostat_groups=n_groups, device=get_device()) as ddp:
            try:
                train.run(heliostat_id=hid, dataset_dir=None, output_dir=tmp, cfg=cfg, device=ddp[_const.device],
                          scenario_path=scenario, make_plots=False, stage1_checkpoint=ckpt)
            except _Captured:
                pass
    finally:
        train._direction_error_mrad = original
    if len(calls) < 2:
        raise RuntimeError(f"{hid} {ckpt}: fit was not evaluated")
    r, errs = calls[1]
    return {"direction_mrad_mean": float(np.mean(errs)), "r_pred": r.tolist()}


def main() -> None:
    """Evaluate every finished run under the given experiment/mode folders."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--root", type=pathlib.Path, default=paths.DAIC_UMBRELLA / "outputs")
    ap.add_argument("--runs", nargs="+", required=True, help="<experiment>/<mode> folders under --root")
    ap.add_argument("--hids", nargs="*", default=None, help="only these heliostats (tests)")
    ap.add_argument("--tmp", type=pathlib.Path, default=pathlib.Path("/tmp/agrigore_real_axis"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    done = set()
    if args.out.exists():
        done = {(r["run"], r["heliostat"]) for r in map(json.loads, args.out.read_text().splitlines())}
    for run in args.runs:
        for d in sorted((args.root / run).iterdir()):
            ckpt, meta = d / "stage2_checkpoint.pt", d / "run_meta.json"
            if (args.hids and d.name not in args.hids) or (run, d.name) in done or not ckpt.exists() \
                    or not meta.exists():
                continue
            rec = evaluate(d.name, ckpt, args.tmp / run.replace("/", "_") / d.name)
            ref = json.loads(meta.read_text())["test_after_stage2"]["direction_mrad_mean"]
            rec = {"run": run, "heliostat": d.name, "run_meta_direction_mrad_mean": ref, **rec}
            with open(args.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"{run} {d.name} direction {rec['direction_mrad_mean']:.4f} (run_meta {ref:.4f})", flush=True)


if __name__ == "__main__":
    main()
