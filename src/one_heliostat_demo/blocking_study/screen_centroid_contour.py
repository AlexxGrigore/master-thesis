"""Screen blocking-induced registration bias without kinematic training.

Only centroid and upper-contour objectives are compared. Integer translations
of an unblocked prediction retain the true alignment at zero. These are image
registration diagnostics, not evidence of held-out calibration performance.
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
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from artist_extensions.contour_loss import ContourExtractor, contour_center_of_mass

OUT = SRC.parent / "new_outputs/BA72/contour_audit"
CACHE = SRC.parent / "new_outputs/BA72/loss_blocking_sensitivity"


def translated_batch(image: torch.Tensor, offsets: np.ndarray) -> torch.Tensor:
    """Translate an image on an integer grid with zero padding."""
    h, w = image.shape
    pad = int(np.abs(offsets).max())
    padded = F.pad(image, (pad, pad, pad, pad))
    return torch.stack(
        [padded[pad - dy : pad - dy + h, pad - dx : pad - dx + w] for dx, dy in offsets]
    )


def terms(
    pred: torch.Tensor,
    target: torch.Tensor,
    spacing: torch.Tensor,
    threshold: float,
    squared: bool,
) -> torch.Tensor:
    """Evaluate exactly the coarse, fine and gravity formulas on contour arrays."""
    distance = torch.from_numpy(
        distance_transform_edt(~(target.numpy() > threshold)).astype(np.float32)
    )
    coarse = (pred * distance).sum((-2, -1))
    denom = (
        pred.square().sum((-2, -1)) + target.square().sum()
        if squared
        else pred.sum((-2, -1)) + target.sum()
    )
    fine = 1 - (2 * (pred * target).sum((-2, -1)) + 1e-6) / (denom + 1e-6)
    delta = contour_center_of_mass(pred) - contour_center_of_mass(target[None])
    gravity = (delta * spacing).norm(dim=-1)
    return torch.stack((coarse, fine, gravity), -1)


def main() -> None:
    """Save parameter-controlled registration comparisons and connected overlays."""
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    shifts = np.arange(-12, 13)
    offsets = np.array([(dx, dy) for dy in shifts for dx in shifts])
    zero = int(np.flatnonzero((offsets == 0).all(1))[0])
    # Fixed extraction selection: retain flux tau, increase smoothing until the
    # contour is connected in both clean references; no selection on loss wins.
    configs = {
        "original": (3.0, 0.58, False),
        "connected_legacy": (5.0, 0.4, False),
        "connected_squared": (5.0, 0.4, True),
    }
    records = []
    for pose in ("sunrise", "noon"):
        cache = np.load(CACHE / f"ba72_{pose}_flux_cache.npz")
        flux = torch.from_numpy(cache["flux"])
        spacing = torch.tensor(cache["target_dimensions"] / flux.shape[-1])
        centroid = contour_center_of_mass(flux)
        fields = {}
        for key, (sigma, threshold, squared) in configs.items():
            ext = ContourExtractor(
                tau=0.58,
                eta=70,
                gaussian_sigma=sigma,
                gaussian_kernel_size=int(4 * sigma + 1),
                edge_threshold=threshold,
            )
            contours = ext(flux)
            pred = translated_batch(contours[0], offsets)
            for idx, name in enumerate(cache["names"]):
                t = terms(pred, contours[idx], spacing, threshold, squared)
                values = 0.0001 * t[:, 0] + 0.6999 * t[:, 1] + 0.3 * t[:, 2]
                best = int(values.argmin())
                centroid_shift = (centroid[idx] - centroid[0]).numpy()
                record = dict(
                    pose=pose,
                    name=str(name),
                    configuration=key,
                    blocked_fraction=float(cache["blocked_fraction"][idx]),
                    contour_shift_px=offsets[best].tolist(),
                    contour_bias_px=float(np.linalg.norm(offsets[best])),
                    centroid_shift_px=centroid_shift.tolist(),
                    centroid_bias_px=float(np.linalg.norm(centroid_shift)),
                    boundary_minimum=bool((np.abs(offsets[best]) == 12).any()),
                    loss_at_truth=float(values[zero]),
                    minimum_loss=float(values[best]),
                    fine_at_truth=float(t[zero, 1]),
                )
                records.append(record)
                fields[(key, str(name))] = values.numpy().reshape(25, 25)
            if key == "connected_squared":
                fig, axes = plt.subplots(
                    3, 4, figsize=(15, 11), constrained_layout=True
                )
                for idx, ax in enumerate(axes.flat):
                    ax.imshow(flux[idx], cmap="inferno", origin="upper")
                    ax.contour(
                        contours[0],
                        levels=[threshold],
                        colors="white",
                        linewidths=0.8,
                        linestyles="dashed",
                    )
                    band = contours[idx].numpy() > threshold
                    rgba = np.zeros((*band.shape, 4))
                    rgba[..., :3] = [0, 1, 1]
                    rgba[..., 3] = band * 0.85
                    ax.imshow(rgba, origin="upper")
                    ax.set_title(
                        f"{cache['names'][idx]} | "
                        f"{cache['blocked_fraction'][idx]:.1%} rays blocked",
                        fontsize=10,
                    )
                    ax.set_xlim(70, 190)
                    ax.set_ylim(195, 70)
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.suptitle(
                    f"BA72 {pose}: upper contour — tau=.58, sigma=5, edge threshold=.4\n"
                    "Cyan: current edge band; dashed white: true unblocked reference"
                )
                fig.savefig(OUT / f"{pose}_connected_contours.png", dpi=140)
                plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
        for ax, key in zip(axes, configs):
            vals = fields[(key, "ref")]
            ax.imshow(
                vals - vals.min(),
                origin="lower",
                extent=[-12.5, 12.5, -12.5, 12.5],
                cmap="viridis",
            )
            ax.plot(0, 0, "+", color="white", ms=12)
            rec = next(
                r
                for r in records
                if r["pose"] == pose
                and r["configuration"] == key
                and r["name"] == "ref"
            )
            ax.plot(*rec["contour_shift_px"], "x", color="red", ms=10)
            ax.set_title(
                f"{key}\nclean optimum {rec['contour_shift_px']} px", fontsize=10
            )
            ax.set_xlabel("Horizontal shift [px]")
            ax.set_ylabel("Downward image shift [px]")
        fig.suptitle(f"{pose}: clean self-registration check (white + is truth)")
        fig.savefig(OUT / f"{pose}_clean_registration.png", dpi=140)
        plt.close(fig)
    (OUT / "registration_screen.json").write_text(json.dumps(records, indent=2))
    for pose in ("sunrise", "noon"):
        subset = [
            r
            for r in records
            if r["pose"] == pose
            and r["configuration"] == "connected_squared"
            and r["name"].startswith("aimed_")
        ]
        subset.sort(key=lambda r: r["contour_bias_px"] - r["centroid_bias_px"])
        print(pose, json.dumps(subset[:3], indent=2), flush=True)


if __name__ == "__main__":
    main()
