"""Audit upper-contour connectivity and clean translation response on cached flux.

Run plot_blocked_flux_contours.py first. This diagnostic does not tune on a
desired blocking outcome and does not change the training loss defaults.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import label

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from artist_extensions.contour_loss import ContourExtractor

OUT = SRC.parent / "new_outputs/BA72/contour_audit"
CACHE = SRC.parent / "new_outputs/BA72/loss_blocking_sensitivity"


def components(mask: np.ndarray) -> tuple[int, float]:
    """Return significant component count and largest-component pixel fraction."""
    labels, count = label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    if not count:
        return 0, 0.0
    return int((sizes >= 3).sum()), float(sizes.max() / sizes.sum())


def main() -> None:
    """Create extraction diagnostics with independently varied edge thresholds."""
    torch.set_num_threads(1)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for pose in ("sunrise", "noon"):
        cache = np.load(CACHE / f"ba72_{pose}_flux_cache.npz")
        flux = torch.from_numpy(cache["flux"])
        reference = flux[:1]
        fig, axes = plt.subplots(3, 4, figsize=(15, 11), constrained_layout=True)
        for row, sigma in enumerate((1.0, 3.0, 5.0)):
            ext = ContourExtractor(
                tau=0.58,
                eta=70,
                gaussian_sigma=sigma,
                gaussian_kernel_size=int(4 * sigma + 1),
            )
            steps = dict(ext.intermediate_steps(reference[0]))
            contour = ext(reference)[0].numpy()
            smooth = steps["Renormalized"]
            axes[row, 0].imshow(smooth, origin="upper", cmap="inferno")
            axes[row, 0].contour(smooth, levels=[ext.tau], colors="cyan")
            axes[row, 0].set_title(f"sigma={sigma:g}: actual 58% flux boundary")
            axes[row, 1].imshow(contour, origin="upper", cmap="magma")
            axes[row, 1].set_title("Soft positive vertical Sobel response")
            for col, threshold in ((2, 0.58), (3, 0.10)):
                mask = contour > threshold
                n, fraction = components(mask)
                axes[row, col].imshow(smooth, origin="upper", cmap="inferno")
                axes[row, col].imshow(
                    np.ma.masked_where(~mask, mask),
                    origin="upper",
                    cmap="cool",
                    alpha=0.8,
                    vmin=0,
                    vmax=1,
                )
                axes[row, col].set_title(
                    f"Edge threshold={threshold:g}: {n} components\n"
                    f"largest contains {fraction:.1%} of edge pixels"
                )
            for ax in axes[row]:
                ax.set_xlim(75, 185)
                ax.set_ylim(190, 75)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(
            f"BA72 {pose}: true unblocked reference — flux threshold and edge threshold differ"
        )
        fig.savefig(OUT / f"{pose}_extraction.png", dpi=150)
        plt.close(fig)

        for tau in (0.4, 0.5, 0.58, 0.65, 0.7):
            for sigma in (1.0, 2.0, 3.0, 4.0, 5.0):
                ext = ContourExtractor(
                    tau=tau,
                    eta=70,
                    gaussian_sigma=sigma,
                    gaussian_kernel_size=int(4 * sigma + 1),
                )
                contours = ext(flux)
                for threshold in (0.05, 0.1, 0.2, 0.4, 0.58):
                    metrics = [components(c.numpy() > threshold) for c in contours]
                    results.append(
                        dict(
                            pose=pose,
                            tau=tau,
                            sigma=sigma,
                            edge_threshold=threshold,
                            reference_components=metrics[0][0],
                            reference_largest_fraction=metrics[0][1],
                            min_largest_fraction=min(m[1] for m in metrics),
                            max_components=max(m[0] for m in metrics),
                        )
                    )

        # Explicitly check the original fine term at identical images.
        ext = ContourExtractor(
            tau=0.58, eta=70, gaussian_sigma=3, gaussian_kernel_size=13
        )
        c = ext(reference)
        identity_fine = float(1 - (2 * c.square().sum() + 1e-6) / (2 * c.sum() + 1e-6))
        print(
            f"{pose}: original fine loss at identical images={identity_fine:.6f}; "
            f"maximum contour value={float(c.max()):.6f}",
            flush=True,
        )
    (OUT / "extraction_sweep.json").write_text(json.dumps(results, indent=2))
    for pose in ("sunrise", "noon"):
        print(
            pose,
            [
                r
                for r in results
                if r["pose"] == pose and r["tau"] == 0.58 and r["sigma"] == 3
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
