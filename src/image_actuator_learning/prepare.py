"""Select a reproducible field-spanning pilot without selecting on test errors."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from fine_error_learning.config import HELDOUT_IDS
from fine_error_learning.prepare_real_scaling_splits import _farthest_point_order
from image_actuator_learning import config


def main() -> None:
    """Audit availability and write the selected cohort, report and field plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=config.ROOT)
    parser.add_argument("--output", type=Path, default=config.COHORT)
    parser.add_argument(
        "--verify-renderer",
        action="store_true",
        help="Verify all selected train fluxes at production ray settings",
    )
    args = parser.parse_args()
    paths = config.paths(args.root)
    frame = pd.read_csv(paths["REAL_BENCHMARK_CSV"])
    positions, metadata, rejected = {}, {}, {}
    for hid, rows in frame.groupby("HeliostatId", sort=True):
        scenario = Path(paths["SCENARIO_PATH_TEMPLATE"].format(heliostat_id=hid))
        checkpoint = paths["STAGE1_CHECKPOINT_DIR"] / hid / "stage1_checkpoint.pt"
        result_path = checkpoint.parent / "results.json"
        if hid in {"AC33", "AW36"}:
            rejected[hid] = "Previously documented data fault"
            continue
        if not all(p.is_file() for p in (scenario, checkpoint, result_path)):
            rejected[hid] = "Missing scenario, checkpoint or Stage-1 result"
            continue
        result = json.loads(result_path.read_text())
        if result["n_train"] != 50 or (rows.Split == "train").sum() != 50:
            rejected[hid] = "Not exactly 50 Stage-1/benchmark training observations"
            continue
        missing = False
        for row in rows.itertuples():
            if not (
                (
                    paths["REAL_CALIBRATION_DIR"]
                    / row.Split
                    / f"{row.Id}-calibration-properties.json"
                ).is_file()
                and (
                    paths["REAL_FLUX_DIR"] / row.Split / f"{row.Id}-flux.png"
                ).is_file()
            ):
                missing = True
                break
        if missing:
            rejected[hid] = "Incomplete local calibration/flux pairs"
            continue
        with h5py.File(scenario) as f:
            position = f[f"heliostats/{hid}/position"][:3].tolist()
        positions[hid] = tuple(position[:2])
        metadata[hid] = {"position_enu_m": position, "n_train": 50}

    # Reserve the established held-out identities before spatial selection.
    reserved = sorted(set(HELDOUT_IDS) & positions.keys())
    order = _farthest_point_order(
        {h: p for h, p in positions.items() if h not in reserved}
    )
    exclusions = json.loads(
        Path(__file__).with_name("training_exclusions.json").read_text()
    )
    selected = []
    for hid in order:
        if hid in exclusions:
            rejected[hid] = (
                "Empty training baseline flux at 25x25 surface points / 10 rays"
            )
            continue
        rows = frame[(frame.HeliostatId == hid) & (frame.Split == "train")]
        targets, elevations, azimuths, valid = Counter(), [], [], True
        for row in rows.itertuples():
            props = json.loads(
                (
                    paths["REAL_CALIBRATION_DIR"]
                    / "train"
                    / f"{row.Id}-calibration-properties.json"
                ).read_text()
            )
            with Image.open(
                paths["REAL_FLUX_DIR"] / "train" / f"{row.Id}-flux.png"
            ) as image:
                values = np.asarray(image, dtype=float)
            if values.ndim != 2 or not np.isfinite(values).all() or values.max() <= 0:
                valid = False
                break
            # Native-image analogue of the loader's active-flux gate; loader is authoritative.
            if np.mean(values / values.max() > 0.01) < 0.02:
                valid = False
                break
            targets[props["target_name"]] += 1
            elevations.append(props["sun_elevation"])
            azimuths.append(props["sun_azimuth"])
        if not valid:
            rejected[hid] = "Training PNG quality gate"
            continue
        if args.verify_renderer:
            from types import SimpleNamespace

            import torch

            from fine_error_learning.data import load_measurements_for_cfg
            from fine_error_learning.pipeline import predict_flux
            from image_actuator_learning.main import load_state

            torch.set_num_threads(4)
            device = torch.device("cpu")
            cfg = SimpleNamespace(**paths, rays=config.RAYS)
            state = load_state(hid, cfg, device)
            measurement = load_measurements_for_cfg(
                cfg, "train", hid, state.heliostat_group, state.scenario, device
            )
            visible = 0
            with torch.no_grad():
                for start in range(0, measurement.n, 4):
                    flux, _, _ = predict_flux(
                        state,
                        state.theta_kr,
                        measurement.incident_rays[start : start + 4],
                        measurement.motor_positions[start : start + 4],
                        measurement.target_indices[start : start + 4],
                        device,
                        config.SEED,
                    )
                    visible += int(
                        (
                            torch.isfinite(flux).flatten(1).all(1)
                            & (flux.sum((-2, -1)) > 0)
                        ).sum()
                    )
            print(
                f"Production training audit {hid}: {visible}/{measurement.n}",
                flush=True,
            )
            if measurement.n != 50 or visible != 50:
                rejected[hid] = "Production training renderer readiness gate"
                exclusions[hid] = dict(
                    valid_training_baselines=visible,
                    total=measurement.n,
                    surface_points=config.SURFACE_POINTS,
                    rays=config.RAYS,
                )
                continue
            metadata[hid]["production_training_baselines"] = visible
        metadata[hid].update(
            target_counts=dict(targets),
            elevation_range_deg=[min(elevations), max(elevations)],
            azimuth_range_deg=[min(azimuths), max(azimuths)],
            train_measurement_ids=rows.Id.astype(int).tolist(),
        )
        selected.append(hid)
        if len(selected) == config.TRAIN_HELIOSTATS:
            break
    if len(selected) != 64:
        raise RuntimeError(f"Only {len(selected)} eligible heliostats")
    Path(__file__).with_name("training_exclusions.json").write_text(
        json.dumps(exclusions, indent=2) + "\n"
    )
    payload = dict(
        seed=config.SEED,
        benchmark=config.BENCHMARK,
        train_ids=selected,
        reserved_test_ids=reserved,
        selected={h: metadata[h] for h in selected},
        rejected=rejected,
        eligible_before_png_audit=len(positions),
        selection="Greedy farthest-point EN traversal; complete data; 50 Stage-1 train samples; known faults excluded. No held-out error filtering.",
        split_mapping={"train": "train", "validation": "test", "test": "validation"},
        surface_model="ideal",
        training_baseline_exclusions=exclusions,
        benchmark_sha256=hashlib.sha256(
            paths["REAL_BENCHMARK_CSV"].read_bytes()
        ).hexdigest(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    args.output.with_name("train_64.txt").write_text("\n".join(selected) + "\n")
    counts = sum((Counter(metadata[h]["target_counts"]) for h in selected), Counter())
    lines = [
        "# Selected 64-heliostat pilot",
        "",
        payload["selection"],
        "",
        f"Eligible before selected-PNG audit: {len(positions)}. Selected: 64 × 50 = 3,200 training observations.",
        f"Reserved existing held-out identities: {', '.join(reserved)}.",
        "",
        "Ideal surfaces match the 1,277-heliostat Stage-1 run. Model mismatch from real surfaces remains.",
        "",
        f"Production-render verified training baselines: {sum(metadata[h].get('production_training_baselines', 0) for h in selected)}/3200 (only populated with --verify-renderer).",
        f"Training-baseline exclusions: {', '.join(sorted(exclusions))}.",
        f"Training target counts: {dict(counts)}",
        "",
        "Validation uses benchmark `test`; final test uses benchmark `validation`, matching the existing FEL loader.",
        "Stage-1 used validation for checkpoint selection; these are conditional-on-Stage-1 splits, not untouched end-to-end test data.",
        "",
        "| Heliostat | East m | North m | Training targets |",
        "|---|---:|---:|---|",
    ]
    for hid in selected:
        m = metadata[hid]
        lines.append(
            f"| {hid} | {m['position_enu_m'][0]:.1f} | {m['position_enu_m'][1]:.1f} | {m['target_counts']} |"
        )
    args.output.with_name("COHORT_REPORT.md").write_text("\n".join(lines) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 8))
    xy = np.array(list(positions.values()))
    ax.scatter(*xy.T, s=8, color="0.8", label="Eligible field")
    xy = np.array([positions[h] for h in selected])
    ax.scatter(*xy.T, s=28, color="#2457a6", label="64 selected")
    for hid in selected:
        ax.annotate(
            hid, positions[hid], fontsize=6, xytext=(3, 2), textcoords="offset points"
        )
    if reserved:
        xy = np.array([positions[h] for h in reserved])
        ax.scatter(
            *xy.T, s=35, marker="x", color="#d77818", label="Reserved heliostats"
        )
    ax.set(
        xlabel="East [m]",
        ylabel="North [m]",
        title="Shared actuator correction: 64-heliostat training cohort",
    )
    ax.set_aspect("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output.with_name("cohort_field.png"), dpi=180)
    plt.close(fig)
    print(
        json.dumps(
            {"selected": selected, "target_counts": counts, "eligible": len(positions)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
