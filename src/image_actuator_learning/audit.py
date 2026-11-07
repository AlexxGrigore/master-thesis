"""Check selected training observations using the live PAINT parser and renderer."""

import json
import logging
from types import SimpleNamespace

import torch

from fine_error_learning.data import load_measurements_for_cfg
from fine_error_learning.pipeline import predict_flux
from image_actuator_learning import config
from image_actuator_learning.main import load_state


def main():
    """Write a train-only low-cost readiness audit; do not change the cohort."""
    logging.basicConfig(level=logging.WARNING)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    cfg = SimpleNamespace(**config.paths(config.ROOT), rays=2)
    cfg.SURFACE_POINTS_PER_FACET = 5
    cohort = json.loads(config.COHORT.read_text())
    rows = []
    for hid in cohort["train_ids"]:
        state = load_state(hid, cfg, device)
        m = load_measurements_for_cfg(
            cfg, "train", hid, state.heliostat_group, state.scenario, device
        )
        with torch.no_grad():
            flux, _, _ = predict_flux(
                state,
                state.theta_kr,
                m.incident_rays,
                m.motor_positions,
                m.target_indices,
                device,
                config.SEED,
            )
        valid = torch.isfinite(flux).flatten(1).all(1) & (flux.sum((-2, -1)) > 0)
        row = dict(
            heliostat=hid,
            parsed_train=m.n,
            valid_baseline=int(valid.sum()),
            targets=sorted(m.target_indices.unique().tolist()),
        )
        rows.append(row)
        print(row, flush=True)
    out = config.ROOT / "outputs/image_actuator_learning/readiness"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(rows, indent=2))
    if any(r["parsed_train"] != 50 or r["valid_baseline"] != 50 for r in rows):
        raise RuntimeError("Some selected training data need review; see audit.json")


if __name__ == "__main__":
    main()
