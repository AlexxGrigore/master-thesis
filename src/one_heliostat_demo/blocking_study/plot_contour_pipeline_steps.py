"""Step-by-step anatomy of the contour-loss extraction pipeline (slide figure).

Runs `ContourExtractor.intermediate_steps()` on one real, unblocked BE25 GT
flux image (test sample idx 2 — same sample used in
`plot_be25_sample02_loss_comparison.py` and `plot_contour_mechanism_be25.py`)
with the exact CONTOUR_* hyperparameters used in that heliostat's training run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path("/Users/alexandru/Master Thesis/master-thesis/src")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "one_heliostat_demo" / "blocking_study"))

from artist_extensions.contour_loss import ContourExtractor  # noqa: E402

DATA = ROOT.parent / "datasets/synthetic/be25_paired_centroid_50"
OUT = ROOT.parent / "new_outputs/BE25/paired_centroid_50/orientation_only"
SAMPLE_IDX = 2

STEP_LABELS = {
    "Raw": "1. Raw flux (ray-traced)",
    "Normalized": "2. Normalized [0, 1]",
    "Denoised": "3. Denoised (bilinear + Gaussian blur)",
    "Renormalized": "4. Renormalized",
    "Soft mask": "5. Soft threshold (sigmoid, tau=0.58)",
    "Eroded": "6. Soft erosion (3x3 mean)",
    "Upper contour (raw)": "7. Vertical Sobel + ReLU (upper edge)",
    "Upper contour": "8. Final contour (band_sigma=0, no-op here)",
}

CMAPS = {
    "Raw": "inferno",
    "Normalized": "inferno",
    "Denoised": "inferno",
    "Renormalized": "inferno",
    "Soft mask": "gray",
    "Eroded": "gray",
    "Upper contour (raw)": "magma",
    "Upper contour": "magma",
}


def main() -> None:
    npz = np.load(DATA / "paired" / "test" / f"{SAMPLE_IDX:04d}.npz")
    flux = torch.from_numpy(npz["unblocked"]).float()

    extractor = ContourExtractor(
        tau=0.58,
        eta=70.0,
        smoothing_rounds=2,
        gaussian_sigma=5.0,
        gaussian_kernel_size=21,
        band_sigma=0.0,
        edge_threshold=0.4,
    )
    steps = extractor.intermediate_steps(flux)

    # "Upper contour (raw)" and "Upper contour" are identical when band_sigma=0;
    # drop the duplicate so each panel shows something new.
    steps = [s for s in steps if s[0] != "Upper contour (raw)"]

    n = len(steps)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.3 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, (name, arr) in zip(axes, steps):
        cmap = CMAPS.get(name, "inferno")
        im = ax.imshow(arr, cmap=cmap, origin="upper", aspect="equal")
        ax.set_title(STEP_LABELS.get(name, name), fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes[len(steps):]:
        ax.axis("off")

    fig.suptitle(
        "Contour-loss extraction pipeline, step by step\n"
        "(BE25, real deflectometry, unblocked GT flux image, test sample idx 2)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "contour_pipeline_steps.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
