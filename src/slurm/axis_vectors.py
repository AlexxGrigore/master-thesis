"""Direction of the true-axis error of finished simulated v3 fits (evaluation only, no training).

For each heliostat and fit (dataset x arm) this loads the saved ``stage2_checkpoint.pt``
through ``train.run``'s ``stage1_checkpoint`` path, captures the fitted and the
ground-truth reflected beams of the test photos inside ``_true_axis_error_mrad``,
and stops before any optimisation. The per-photo error vector (fitted minus true
beam) is projected along the true beam onto the north-facing target plane, giving
an east (sideways) and an up (vertical) component in mrad.

Writes one JSON line per fit to ``<out>``: heliostat, dataset, arm, the mean
sideways/vertical error over the test photos, the per-photo components, and the
true-axis error magnitudes (median/mean) as a check against ``run_meta.json``.

Usage::

    python slurm/axis_vectors.py --out axis_vectors.jsonl [--hids BC60 BA72] \
        [--datasets clean worst] [--arms off flat] [--run-tag v3_sp100]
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

log = logging.getLogger("axis_vectors")


class _Captured(Exception):
    """Raised to stop ``train.run`` once the loaded fit has been evaluated."""


def evaluate(hid: str, ds: str, arm: str, run_tag: str, tmp: pathlib.Path,
             data_root: pathlib.Path, out_root: pathlib.Path) -> dict | None:
    """Return the error-direction summary of one finished fit, or None if it is missing."""
    import run_calibration
    from artist.scenario.scenario import Scenario
    from artist.util import constants as _const
    from artist.util import get_device, setup_distributed_environment

    from calibration import train

    run_dir = out_root / hid / run_tag / ds / arm
    ckpt = run_dir / "stage2_checkpoint.pt"
    if not ckpt.exists():
        return None
    meta = json.loads((run_dir / "run_meta.json").read_text())
    ns = types.SimpleNamespace(stage1_epochs=100, stage2_epochs=500, surface_points=100, rays=10,
                               patience=0, min_delta=0.1, smoke_test=False)
    cfg = run_calibration.build_config(ns)
    cfg.DATA_MODE = "synthetic"
    cfg.USE_FIXED_SPLIT = True
    scenario = pathlib.Path(paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=hid))
    # every dataset shares the same clean val/test photos; only the test photos are evaluated
    dataset_dir = data_root / hid / "datasets" / "clean"

    calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    original = train._true_axis_error_mrad

    def capture(kinematic, hg, motor_positions, incident_rays, active_mask, base_pos_dev,
                nominal_snapshot, pert_tensors, device):
        errs = original(kinematic, hg, motor_positions, incident_rays, active_mask, base_pos_dev,
                        nominal_snapshot, pert_tensors, device)
        # Recompute both beams exactly as the original does, keeping the vectors.
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
            rep = base_pos_dev.repeat_interleave(active_mask, dim=0)
            origins_dev = torch.cat([rep, torch.zeros(rep.shape[0], 1, device=device)], dim=1)
            kinematic.active_heliostat_positions = kinematic.active_heliostat_positions + origins_dev
            d_in = torch.nn.functional.normalize(incident_rays[:, :3].to(device), dim=-1)

            def reflected():
                n = train._concentrator_normal_from_motors(kinematic, motor_positions, device)
                return torch.nn.functional.normalize(d_in - 2 * (d_in * n).sum(-1, keepdim=True) * n, dim=-1)

            r_pred = reflected()
            fitted = train._snapshot_kinematic(kinematic)
            train._restore_kinematic(kinematic, nominal_snapshot)
            pert_snap = train.apply_perturbations(kinematic, pert_tensors, device)
            hg.activate_heliostats(active_heliostats_mask=active_mask, device=device)
            kinematic.active_heliostat_positions = kinematic.active_heliostat_positions + origins_dev
            r_gt = reflected()
            train.reset_perturbations(kinematic, pert_snap)
            train._restore_kinematic(kinematic, fitted)
        calls.append((r_pred.double().cpu().numpy(), r_gt.double().cpu().numpy(), errs))
        if len(calls) == 2:  # 1 = before training, 2 = the loaded Stage-2 fit
            raise _Captured
        return errs

    train._true_axis_error_mrad = capture
    out = tmp / hid / ds / arm
    out.mkdir(parents=True, exist_ok=True)
    try:
        n_groups = Scenario.get_number_of_heliostat_groups_from_hdf5(scenario)
        with setup_distributed_environment(number_of_heliostat_groups=n_groups, device=get_device()) as ddp:
            try:
                train.run(heliostat_id=hid, dataset_dir=dataset_dir, output_dir=out, cfg=cfg,
                          device=ddp[_const.device], scenario_path=scenario, make_plots=False,
                          stage1_checkpoint=ckpt)
            except _Captured:
                pass
    finally:
        train._true_axis_error_mrad = original
    if len(calls) < 2:
        raise RuntimeError(f"{hid}/{ds}/{arm}: fit was not evaluated")

    r_pred, r_gt, errs = calls[1]
    # Error vector projected along the true beam onto the north-facing target plane
    # (east = sideways, up = vertical), in mrad.
    e = r_pred - r_gt
    shift = e - r_gt * (e[:, 1:2] / r_gt[:, 1:2])
    east, up = shift[:, 0] * 1000.0, shift[:, 2] * 1000.0
    ref = meta.get("test_after_stage2", {}).get("true_direction_mrad_median")
    return {
        "heliostat": hid, "dataset": ds, "arm": arm,
        "mean_east_mrad": float(east.mean()), "mean_up_mrad": float(up.mean()),
        "east_mrad": east.tolist(), "up_mrad": up.tolist(),
        "true_axis_median_mrad": float(np.median(errs)), "true_axis_mean_mrad": float(np.mean(errs)),
        "run_meta_true_axis_median_mrad": ref,
        # fitted beam per test photo (unit vectors, ENU), to compare two calibrations directly
        "r_pred": r_pred.tolist(),
    }


def main() -> None:
    """Evaluate every requested fit and append one JSON line per fit."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--hids", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=["clean", "worst"])
    ap.add_argument("--arms", nargs="*", default=["off", "flat"])
    ap.add_argument("--run-tag", default="v3_sp100")
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.SIMULATED_DATA_DIR)
    ap.add_argument("--out-root", type=pathlib.Path, default=paths.SIMULATED_OUTPUT_DIR)
    ap.add_argument("--tmp", type=pathlib.Path, default=pathlib.Path("/tmp/agrigore_axis_vectors"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    hids = args.hids or sorted(p.parent.name for p in args.out_root.glob(f"*/{args.run_tag}"))
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["heliostat"], r["dataset"], r["arm"]))
    for hid in hids:
        for ds in args.datasets:
            for arm in args.arms:
                if (hid, ds, arm) in done:
                    continue
                r = evaluate(hid, ds, arm, args.run_tag, args.tmp, args.data_root, args.out_root)
                if r is None:
                    print(f"skip {hid} {ds} {arm}: no checkpoint", flush=True)
                    continue
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(f"{hid} {ds:6s} {arm:5s} east {r['mean_east_mrad']:+.3f} up {r['mean_up_mrad']:+.3f} "
                      f"| true-axis median {r['true_axis_median_mrad']:.4f} "
                      f"(run_meta {r['run_meta_true_axis_median_mrad']})", flush=True)


if __name__ == "__main__":
    main()
