"""Plot the points and translated flux preferred by centroid loss."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _path in (str(_SRC), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from visual_loss_blocking_response import (  # noqa: E402
    OUT_DIR,
    POSES,
    _centroid_px,
    _crop_bounds,
    _load_pose,
    _normalize_for_display,
    _shift_image,
)


def main() -> None:
    """Generate a centroid-loss overlay for selected blocking levels."""
    result_path = OUT_DIR / "visual_loss_blocking_response.json"
    results = json.loads(result_path.read_text())
    selected = (0, 3, 6, 9)
    figure, axes = plt.subplots(2, 4, figsize=(14.5, 8.8), dpi=160)

    for row, pose in enumerate(POSES):
        fluxes, blocked = _load_pose(pose)
        reference = fluxes[0]
        fits = results[pose]["fits"]["centroid"]
        predictions = [
            _shift_image(reference, int(item["de"]), int(item["du"]))
            for item in fits
        ]
        e0, e1, u0, u1 = _crop_bounds(
            [fluxes[index] for index in selected]
            + [predictions[index] for index in selected]
        )
        reference_centroid = _centroid_px(reference)[0].numpy()

        for col, index in enumerate(selected):
            target = fluxes[index]
            prediction = predictions[index]
            fit = fits[index]
            target_centroid = _centroid_px(target)[0].numpy()
            prediction_centroid = _centroid_px(prediction)[0].numpy()
            target_display = _normalize_for_display(target)
            prediction_display = _normalize_for_display(prediction)

            axis = axes[row, col]
            axis.imshow(
                target_display,
                cmap="inferno",
                origin="upper",
                vmin=0.0,
                vmax=1.0,
            )
            axis.contour(
                prediction_display,
                levels=[0.16],
                colors=["cyan"],
                linewidths=1.0,
            )
            axis.plot(
                reference_centroid[0],
                reference_centroid[1],
                "o",
                ms=7,
                mfc="none",
                mec="magenta",
                mew=1.5,
            )
            axis.plot(
                prediction_centroid[0],
                prediction_centroid[1],
                "x",
                ms=7,
                mew=1.5,
                color="cyan",
                zorder=5,
            )
            axis.plot(
                target_centroid[0],
                target_centroid[1],
                "+",
                ms=11,
                mew=1.8,
                color="white",
                zorder=6,
            )
            if index:
                axis.annotate(
                    "",
                    xy=target_centroid,
                    xytext=reference_centroid,
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "white",
                        "lw": 1.2,
                    },
                )
            axis.set_xlim(e0, e1)
            axis.set_ylim(u1, u0)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(
                f"{blocked[index]:.0f}% blocked\n"
                f"preferred Δe={int(fit['de']):+d}, "
                f"Δu={int(fit['du']):+d} px; "
                f"L={float(fit['best_loss']):.3g}",
                fontsize=8,
            )
            if col == 0:
                axis.set_ylabel(pose, fontsize=10)

            # Centroid displacements are small relative to the flux footprint;
            # the inset exposes the point registration without losing context.
            inset = axis.inset_axes([0.64, 0.04, 0.32, 0.32])
            inset.imshow(
                target_display,
                cmap="inferno",
                origin="upper",
                vmin=0.0,
                vmax=1.0,
            )
            inset.plot(
                reference_centroid[0],
                reference_centroid[1],
                "o",
                ms=6,
                mfc="none",
                mec="magenta",
                mew=1.4,
            )
            inset.plot(
                prediction_centroid[0],
                prediction_centroid[1],
                "x",
                ms=7,
                mew=1.5,
                color="cyan",
                zorder=5,
            )
            inset.plot(
                target_centroid[0],
                target_centroid[1],
                "+",
                ms=10,
                mew=1.8,
                color="white",
                zorder=6,
            )
            points = np.stack(
                (reference_centroid, target_centroid, prediction_centroid)
            )
            inset.set_xlim(float(points[:, 0].min()) - 3, float(points[:, 0].max()) + 3)
            inset.set_ylim(float(points[:, 1].max()) + 3, float(points[:, 1].min()) - 3)
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_color("white")
                spine.set_linewidth(0.8)

    handles = [
        plt.Line2D(
            [0], [0], marker="o", mfc="none", mec="magenta", mew=1.5,
            linestyle="none", label="correct unblocked centroid"
        ),
        plt.Line2D(
            [0], [0], marker="+", color="black", mew=1.7,
            linestyle="none", label="blocked target centroid"
        ),
        plt.Line2D(
            [0], [0], marker="x", color="cyan", mew=1.5,
            linestyle="none", label="centroid-loss-preferred prediction"
        ),
        plt.Line2D(
            [0], [0], color="cyan", lw=1.2,
            label="translated prediction outline (visual guide)"
        ),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, fontsize=9)
    figure.suptitle(
        "Centroid loss: blocking shifts the single target point\n"
        "Background is the blocked observation; inset magnifies centroid registration",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0.09, 1, 0.92), h_pad=2.2, w_pad=0.4)
    output = OUT_DIR / "centroid_loss_overlay.png"
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
