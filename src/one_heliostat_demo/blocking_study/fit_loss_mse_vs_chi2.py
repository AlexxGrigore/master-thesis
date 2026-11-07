"""Blocker tilt fit: noise-weighted chi-square (as used) vs plain MSE, both with the Monte Carlo noise correction.

BA72, ba72_hr draw 0, p90 variant, the flagged training photos that the pipeline fitted
(p90/pipeline/records_train.json). The chi-square fits are those records; this script re-runs the same fit
(same renders, seeds, grid and Nelder-Mead) with every pixel weighted equally, i.e.
sum((photo - mean)^2 - var(mean)), and compares the fitted blocked share with the truth.

Rendering only, no training.

Usage: python -W ignore fit_loss_mse_vs_chi2.py [--max-photos N]
       python fit_loss_mse_vs_chi2.py report
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import hr_draft_ba72 as hd  # noqa: E402  (sets BLOCKMIX_TAG=ba72_hr and the 100x100 x 10-ray settings)
import numpy as np  # noqa: E402

import blockmix_ba72 as bm  # noqa: E402
import gen_kr_dataset as gen  # noqa: E402
import sunblock_pipeline_ba72 as sp  # noqa: E402
from blocking_amount_fit import chi2 as chi2_weighted  # noqa: E402

DRAW, VARIANT = 0, "p90"
OUT = gen._ROOT / "new_outputs" / "BA72" / "fit_loss_compare"
CHI2_RECORDS = bm.root(DRAW) / VARIANT / "pipeline" / "records_train.json"


def mse_corrected(sample: np.ndarray, model: tuple[np.ndarray, np.ndarray], weight: np.ndarray) -> float:
    """The same noise-corrected squared difference, with every pixel weighted equally."""
    return chi2_weighted(sample, model, np.ones_like(weight))


def run(max_photos: int | None) -> None:
    chi = json.loads(CHI2_RECORDS.read_text())
    only = {x["train_index"] for x in chi if x["fit_tilts"] or x["flagged"] or x["truly_blocked"]}
    OUT.mkdir(parents=True, exist_ok=True)
    sp.DRAW, sp.VARIANT, sp.OUT = DRAW, VARIANT, OUT
    sp.chi2 = mse_corrected
    if max_photos:
        only = set(sorted(only)[:max_photos])
    sp.fit(hd.renderer(), only=only, split_name="train", truth_name="truth_train.json",
           scores_name="scores_train.json", out_name="records_mse.json")
    report()


def report() -> None:
    chi = {x["train_index"]: x for x in json.loads(CHI2_RECORDS.read_text())}
    mse = {x["train_index"]: x for x in json.loads((OUT / "records_mse.json").read_text())}
    keys = sorted(set(chi) & set(mse))
    rows = []
    for k in keys:
        t = chi[k]["true_pct"]
        rows.append((k, t, chi[k]["fit_pct"], mse[k]["fit_pct"]))
    a = np.array([r[1:] for r in rows])
    err_c, err_m = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    lines = ["# Blocker tilt fit: chi-square vs MSE (both noise-corrected)", "",
             f"BA72, draw {DRAW}, {VARIANT}, {len(keys)} flagged training photos.", "",
             "| | chi-square (used) | MSE |", "|---|---|---|",
             f"| median abs. error of blocked share [pp] | {np.median(np.abs(err_c)):.2f} | {np.median(np.abs(err_m)):.2f} |",
             f"| mean abs. error [pp] | {np.mean(np.abs(err_c)):.2f} | {np.mean(np.abs(err_m)):.2f} |",
             f"| max abs. error [pp] | {np.max(np.abs(err_c)):.2f} | {np.max(np.abs(err_m)):.2f} |",
             f"| mean signed error (bias) [pp] | {np.mean(err_c):+.2f} | {np.mean(err_m):+.2f} |",
             f"| photos with abs. error < 2 pp | {np.sum(np.abs(err_c) < 2)} | {np.sum(np.abs(err_m) < 2)} |",
             f"| fitted as 'no blocking' | {np.sum(a[:, 1] == 0)} | {np.sum(a[:, 2] == 0)} |",
             f"| better of the two (photos) | {np.sum(np.abs(err_c) < np.abs(err_m))} | {np.sum(np.abs(err_m) < np.abs(err_c))} |",
             "", "| photo | true % | chi-square % | MSE % |", "|---|---|---|---|"]
    lines += [f"| {k} | {t:.1f} | {c:.1f} | {m:.1f} |" for k, t, c, m in rows]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:13]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("mode", nargs="?", default="run", choices=["run", "report"])
    p.add_argument("--max-photos", type=int, default=None)
    args = p.parse_args()
    report() if args.mode == "report" else run(args.max_photos)
