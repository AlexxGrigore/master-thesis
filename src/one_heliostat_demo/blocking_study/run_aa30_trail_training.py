"""Re-train AA30 (no blocking, real-centroid dataset) with the per-epoch kinematics saved.

Exactly the converged study settings (`run_aa23_noblocking_study.py ... lr_act_pc`: actuator
group at BASE_LR in Stage 2, centroid target from the preprocessed image): Stage 1 forward aim,
then Stage 2 with the centroid loss for 300 epochs. The only difference is DUMP_EPOCH_PARAMS, so
`plot_training_trails.py` can draw where the aim and the centroid went, epoch by epoch.

Usage
-----
    python run_aa30_trail_training.py      # -> outputs/new_mapping_function/aa30_trail/
"""
from __future__ import annotations

import json
import logging
import sys
import time

HELIOSTAT = "AA30"
S2_EPOCHS = 300
sys.argv = [sys.argv[0], "train", HELIOSTAT, "-", "lr_act_pc", str(S2_EPOCHS)]
import run_aa23_noblocking_study as st  # noqa: E402

OUT = st.study.OUT_ROOT.parent / "aa30_trail"
log = logging.getLogger("aa30_trail")


def main() -> None:
    st.set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    for noisy in ("artist", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    device = st.get_device()
    common = dict(heliostat_id=HELIOSTAT, dataset_dir=st.DATASET, cfg=st.cfg, device=device,
                  make_plots=False, scenario_path=st.scenario_path(),
                  sunshape_std_mrad=st.study.calibrated_sunshape_std_mrad(HELIOSTAT))

    s1 = OUT / "stage1"
    if not (s1 / "stage1_checkpoint.pt").exists():
        st.common_cfg(1)
        st.cfg.DUMP_EPOCH_PARAMS = True
        t0 = time.time()
        res = st.tr.run(output_dir=s1, skip_stage2=True, **common)
        res["minutes"] = (time.time() - t0) / 60
        (s1 / "stage1_summary.json").write_text(json.dumps(res, indent=2, default=str))

    s2 = OUT / "stage2_centroid"
    if not (s2 / "stage2_checkpoint.pt").exists():
        st.common_cfg(2)
        st.cfg.STAGE2_LOSS = "focal_spot"
        st.cfg.DUMP_EPOCH_PARAMS = True
        t0 = time.time()
        res = st.tr.run(output_dir=s2, skip_stage2=False, blocking=False,
                        stage1_checkpoint=s1 / "stage1_checkpoint.pt", **common)
        res["minutes"] = (time.time() - t0) / 60
        (s2 / "stage2_summary.json").write_text(json.dumps(res, indent=2, default=str))
    log.info(f"done -> {OUT}")


if __name__ == "__main__":
    main()
