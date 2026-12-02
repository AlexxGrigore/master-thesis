"""Train every Stage-2 loss to convergence, unattended (AA30, no blocking, real-centroid dataset).

Variant `lr_act_pc` of `run_aa23_noblocking_study.py`: actuator group at BASE_LR in Stage 2, and
the centroid target taken from the PREPROCESSED measured image in both stages. Epoch budgets are
tried in order; after each budget every still-pending loss is checked for convergence on its
validation (selection-split) curve, and only the unconverged ones are rerun with the next budget.

Convergence: the best validation loss of the last window (the last 20 % of epochs, at least 20)
improves on the best of the window before it by less than REL_TOL. The final table takes, per
loss, the first budget that converged, or the largest budget if none did (flagged).

Usage
-----
    python overnight_convergence.py AA30   # -> new_outputs/AA30/noblocking_loss_study_lr_act_pc/
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HELIOSTAT = sys.argv[1] if len(sys.argv) > 1 else "AA30"
BUDGETS = (300, 600, 1000)
REL_TOL = 0.01
LOSSES = ("centroid", "contour", "pixel", "projection", "projection_pixel")
LABELS = {"centroid": "centroid", "contour": "upper contour", "pixel": "pixel",
          "projection": "projection", "projection_pixel": "projection + pixel"}
# env STUDY_VARIANT=defl_block: blocked data, model without blocking (passed on to the runner)
VARIANT = os.environ.get("STUDY_VARIANT", "defl_free")
# env STUDY_MODEL_BLOCKING=1: blocking also in the Stage-2 model (the correct model)
MODEL_BLOCKING = os.environ.get("STUDY_MODEL_BLOCKING", "0") == "1"
EXP = ("_blockmodel" if MODEL_BLOCKING else "_blockdata" if VARIANT == "defl_block" else "") \
    + "_lr_act_pc"
LOGS = ROOT / "new_outputs" / HELIOSTAT / f"noblocking_loss_study{EXP}"
OUT_MD = LOGS / "CONVERGENCE_RESULTS.md"


def runs_dir(budget: int) -> pathlib.Path:
    return (ROOT / "outputs" / "new_mapping_function"
            / f"{HELIOSTAT.lower()}_noblocking_study{EXP}_e{budget}")


def results_json(budget: int) -> pathlib.Path:
    return ROOT / "new_outputs" / HELIOSTAT / f"noblocking_loss_study{EXP}_e{budget}" / "results.json"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with (LOGS / "overnight.log").open("a") as f:
        f.write(line + "\n")


def run(args: list[str], env_losses: list[str] | None, logfile: pathlib.Path) -> int:
    env = dict(os.environ)
    if env_losses is not None:
        env["STUDY_LOSSES"] = ",".join(env_losses)
    with logfile.open("a") as f:
        return subprocess.call([sys.executable, *args], cwd=HERE, env=env, stdout=f,
                               stderr=subprocess.STDOUT)


def convergence(loss: str, budget: int) -> tuple[bool, float, int]:
    """(converged, relative improvement over the last window, best epoch)."""
    f = runs_dir(budget) / f"stage2_{loss}" / "stage2_epoch_history.csv"
    rows = list(csv.DictReader(f.open()))
    v = np.array([float(r["val_loss"]) for r in rows])
    n = len(v)
    w = max(20, n // 5)
    prev, last = np.nanmin(v[-2 * w:-w]), np.nanmin(v[-w:])
    rel = float((prev - last) / prev) if prev > 0 else 0.0
    return rel < REL_TOL, rel, int(np.nanargmin(v)) + 1


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    runner = "run_aa23_noblocking_study.py"
    pending = list(LOSSES)
    final: dict[str, dict] = {}
    for budget in BUDGETS:
        if not pending:
            break
        log(f"budget {budget} epochs: training {pending}")
        rc = run([runner, "train", HELIOSTAT, "-", "lr_act_pc", str(budget)], pending,
                 LOGS / f"train_e{budget}.log")
        log(f"  train exit {rc}")
        rc = run([runner, "evaluate", HELIOSTAT, "-", "lr_act_pc", str(budget)], None,
                 LOGS / f"eval_e{budget}.log")
        log(f"  evaluate exit {rc}")
        run(["plot_noblocking_loss_curves.py", HELIOSTAT, f"{EXP[1:]}_e{budget}"], None,
            LOGS / f"plot_e{budget}.log")
        if not any((runs_dir(budget) / f"stage2_{l}" / "stage2_summary.json").exists()
                   for l in pending):
            log(f"  nothing trained at {budget} epochs: stopping, see train_e{budget}.log")
            break
        still = []
        for loss in pending:
            ck = runs_dir(budget) / f"stage2_{loss}" / "stage2_summary.json"
            if not ck.exists():
                log(f"  {loss}: no result at {budget} epochs (crashed?), retried at next budget")
                still.append(loss)
                continue
            ok, rel, best = convergence(loss, budget)
            log(f"  {loss}: {'CONVERGED' if ok else 'still improving'} "
                f"(last-window gain {rel * 100:.2f} %, best epoch {best}/{budget})")
            final[loss] = {"budget": budget, "converged": ok, "rel_gain": rel, "best_epoch": best}
            if not ok:
                still.append(loss)
        pending = still

    # ---- summary -------------------------------------------------------------------------------
    def stats(v):
        v = np.asarray(v)
        return f"{np.median(v):.2f} / {v.mean():.2f} / {v.max():.2f}"

    what = ("blocking in the data AND the model" if MODEL_BLOCKING else
            "blocking in the data, NOT in the model" if VARIANT == "defl_block" else "no blocking")
    lines = [f"# {HELIOSTAT}, {what}, trained to convergence ({time.strftime('%Y-%m-%d')})",
             "",
             "Dataset `datasets/synthetic/{0}_study/{1}` (aimed at the real GT centroids, "
             "random theta*, 50-20-20). Stage 2 with the actuator group (a_i, b_i) at BASE_LR "
             "instead of x20, and the centroid target c_gt taken from the PREPROCESSED measured "
             "image in both stages. Epoch budgets 300 -> 600 -> 1000: a loss is rerun with the next "
             "budget only while its validation loss still improves by >= 1 % over the last 20 % of "
             "epochs. Scored on the held-out `val` folder, true reflection axis. Generated by "
             "`overnight_convergence.py`.".format(HELIOSTAT.lower(), VARIANT), "",
             "| method | epochs used | converged | best epoch | direction: median / mean / max "
             "[mrad] | hit on target: median / mean / max [cm] |",
             "|---|---|---|---|---|---|"]
    first = results_json(BUDGETS[0])
    if first.exists():
        m = json.loads(first.read_text())["methods"]
        for k, lbl in (("pre", "before training"), ("stage1", "alignment only (Stage 1)")):
            lines.append(f"| {lbl} | - | - | - | {stats(m[k]['axis_dir_mrad'])} | "
                         f"{stats(m[k]['axis_hit_cm'])} |")
    for loss in LOSSES:
        f = final.get(loss)
        if f is None or not results_json(f["budget"]).exists():
            lines.append(f"| {LABELS[loss]} | - | failed | - | - | - |")
            continue
        m = json.loads(results_json(f["budget"]).read_text())["methods"].get(loss)
        if m is None:
            lines.append(f"| {LABELS[loss]} | {f['budget']} | eval missing | - | - | - |")
            continue
        lines.append(f"| {LABELS[loss]} | {f['budget']} | "
                     f"{'yes' if f['converged'] else 'NO (gain %.1f %%)' % (f['rel_gain'] * 100)} | "
                     f"{f['best_epoch']} | {stats(m['axis_dir_mrad'])} | {stats(m['axis_hit_cm'])} |")
    lines += ["", f"Loss curves per budget: `new_outputs/{HELIOSTAT}/noblocking_loss_study{EXP}_e<N>/"
              "loss_curves.png`. Log: `overnight.log`."]
    OUT_MD.write_text("\n".join(lines) + "\n")
    log(f"summary -> {OUT_MD}")


if __name__ == "__main__":
    main()
