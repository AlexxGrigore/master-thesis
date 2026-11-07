"""Create thesis-ready explanatory figures for MultiScaleProjectionLoss."""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap

_HERE = pathlib.Path(__file__).resolve().parent
_SRC = _HERE.parent
sys.path.insert(0, str(_SRC))

from artist_extensions.projection_loss import MultiScaleProjectionLoss  # noqa: E402

INK = "#17202a"
BLUE = "#2f6f9f"
ORANGE = "#e07a2d"
GREEN = "#2a9d6f"
PURPLE = "#8e5ea2"
RED = "#c84b31"
GRAY = "#7b8794"
LIGHT = "#e8edf2"
CMAP = LinearSegmentedColormap.from_list(
    "flux", ["#07111d", "#254c73", "#e07a2d", "#fff2b2"]
)


def make_flux(
    size: int = 128,
    shift_e_px: float | torch.Tensor = 0.0,
    shift_u_px: float | torch.Tensor = 0.0,
    width_scale: float = 1.0,
) -> torch.Tensor:
    """Return a smooth, asymmetric synthetic heliostat flux distribution."""
    dtype = shift_e_px.dtype if isinstance(shift_e_px, torch.Tensor) else torch.float32
    coordinates = torch.linspace(-1.0, 1.0, size, dtype=dtype)
    u, e = torch.meshgrid(coordinates, coordinates, indexing="ij")
    shift_e = torch.as_tensor(shift_e_px, dtype=dtype) * 2.0 / (size - 1)
    shift_u = torch.as_tensor(shift_u_px, dtype=dtype) * 2.0 / (size - 1)
    e = e - shift_e
    u = u - shift_u
    main = torch.exp(
        -0.5
        * (
            ((e + 0.04) / (0.20 * width_scale)) ** 2
            + ((u - 0.01) / (0.145 * width_scale)) ** 2
            + 0.9 * e * u / (0.20 * 0.145 * width_scale**2)
        )
    )
    shoulder = 0.30 * torch.exp(
        -0.5
        * (
            ((e - 0.20) / (0.11 * width_scale)) ** 2
            + ((u + 0.12) / (0.09 * width_scale)) ** 2
        )
    )
    return (main + shoulder).unsqueeze(0)


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """Peak-normalize one or more flux images."""
    image = image.clamp_min(0)
    return image / image.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def save_figure(figure: plt.Figure, output_dir: pathlib.Path, name: str) -> None:
    """Save one figure as PNG and vector PDF."""
    figure.savefig(output_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_pipeline(output_dir: pathlib.Path) -> None:
    """Show preprocessing, the pyramid, and the final component mixture."""
    measured = normalize_image(make_flux())
    predicted = normalize_image(
        make_flux(shift_e_px=14, shift_u_px=-7, width_scale=1.08)
    )
    scales = (16, 32, 64)

    figure = plt.figure(figsize=(14, 7.6), constrained_layout=True)
    grid = figure.add_gridspec(2, 4, height_ratios=(1.0, 1.0))
    top_images = (
        (measured, "Measured flux $I_{gt}$"),
        (predicted, "Predicted flux $I_{pred}$"),
        ((predicted - measured).abs(), "Absolute pixel difference"),
    )
    for column, (image, title) in enumerate(top_images):
        axis = figure.add_subplot(grid[0, column])
        axis.imshow(image[0].detach(), cmap=CMAP, origin="upper", vmin=0, vmax=1)
        axis.set_title(title, color=INK, fontsize=12, fontweight="bold")
        axis.set_xlabel("receiver e pixel")
        axis.set_ylabel("receiver u pixel")

    summary = figure.add_subplot(grid[0, 3])
    summary.axis("off")
    summary.text(
        0.04,
        0.88,
        "Per scale",
        color=INK,
        fontsize=13,
        fontweight="bold",
        transform=summary.transAxes,
    )
    summary.text(
        0.04,
        0.70,
        r"$L_s = 0.7\,L_{CDF} + 0.3\,L_{pixel}$",
        color=INK,
        fontsize=14,
        transform=summary.transAxes,
    )
    summary.text(
        0.04,
        0.48,
        "Across scales",
        color=INK,
        fontsize=13,
        fontweight="bold",
        transform=summary.transAxes,
    )
    summary.text(
        0.04,
        0.30,
        "$L_{image}=0.5L_{16}+0.3L_{32}+0.2L_{64}$",
        color=INK,
        fontsize=13,
        transform=summary.transAxes,
    )
    summary.text(
        0.04,
        0.08,
        r"$L_{S2}=0.9L_{image}+0.1L_{forward\ aim}$",
        color=PURPLE,
        fontsize=13,
        fontweight="bold",
        transform=summary.transAxes,
    )

    for column, scale in enumerate(scales):
        axis = figure.add_subplot(grid[1, column])
        pred_scale = F.adaptive_avg_pool2d(predicted.unsqueeze(1), (scale, scale))[0, 0]
        gt_scale = F.adaptive_avg_pool2d(measured.unsqueeze(1), (scale, scale))[0, 0]
        axis.imshow((pred_scale - gt_scale).abs(), cmap="magma", origin="upper")
        axis.set_title(
            f"Scale {scale}×{scale}  ·  weight {(0.5, 0.3, 0.2)[column]:.1f}",
            color=INK,
            fontsize=12,
            fontweight="bold",
        )
        axis.set_xlabel("coarse receiver e bin")
        axis.set_ylabel("coarse receiver u bin")

    purpose = figure.add_subplot(grid[1, 3])
    purpose.axis("off")
    items = (
        ("16²", "wide capture range; averages ray noise", BLUE),
        ("32²", "mid-scale spot displacement and spread", GREEN),
        ("64²", "fine asymmetry and local structure", ORANGE),
        ("Aim", "prevents optics mismatch becoming kinematics", PURPLE),
    )
    for row, (label, text, color) in enumerate(items):
        y = 0.87 - row * 0.22
        purpose.text(
            0.03, y, label, color=color, fontsize=12, fontweight="bold", va="top"
        )
        purpose.text(0.22, y, text, color=INK, fontsize=11, va="top", wrap=True)

    figure.suptitle(
        "Multi-scale projection loss: from flux images to the Stage-2 objective",
        fontsize=17,
        fontweight="bold",
        color=INK,
    )
    save_figure(figure, output_dir, "projection_loss_pipeline")


def plot_projections(output_dir: pathlib.Path) -> None:
    """Show the exact marginals and cumulative distributions being compared."""
    measured = normalize_image(make_flux())
    predicted = normalize_image(
        make_flux(shift_e_px=14, shift_u_px=-7, width_scale=1.08)
    )
    scale = 32
    loss = MultiScaleProjectionLoss(scales=(scale,), scale_weights=(1.0,))
    measured = F.adaptive_avg_pool2d(measured.unsqueeze(1), (scale, scale)).squeeze(1)
    predicted = F.adaptive_avg_pool2d(predicted.unsqueeze(1), (scale, scale)).squeeze(1)

    labels = {
        "e": "Horizontal (e)",
        "u": "Vertical (u)",
        "diag_pos": "Diagonal e + u",
        "diag_neg": "Diagonal e − u",
    }
    figure, axes = plt.subplots(2, 4, figsize=(15, 6.6), constrained_layout=True)
    for column, direction in enumerate(loss.directions):
        gt_projection = loss._normalize_projection(
            loss._projection(measured, scale, direction)
        )[0]
        pred_projection = loss._normalize_projection(
            loss._projection(predicted, scale, direction)
        )[0]
        gt_cdf = gt_projection.cumsum(0)
        pred_cdf = pred_projection.cumsum(0)
        bins = np.arange(gt_projection.numel())

        marginal_axis = axes[0, column]
        marginal_axis.plot(bins, gt_projection, color=BLUE, lw=2.2, label="Measured")
        marginal_axis.plot(
            bins, pred_projection, color=ORANGE, lw=2.2, label="Predicted"
        )
        marginal_axis.fill_between(
            bins,
            gt_projection,
            pred_projection,
            color=GRAY,
            alpha=0.15,
        )
        marginal_axis.set_title(labels[direction], fontweight="bold", color=INK)
        marginal_axis.set_xlabel("projection bin")
        marginal_axis.set_ylabel("normalized flux mass")
        marginal_axis.grid(alpha=0.2)

        cdf_axis = axes[1, column]
        cdf_axis.plot(bins, gt_cdf, color=BLUE, lw=2.2)
        cdf_axis.plot(bins, pred_cdf, color=ORANGE, lw=2.2)
        cdf_axis.fill_between(bins, gt_cdf, pred_cdf, color=RED, alpha=0.22)
        cdf_axis.set_xlabel("projection bin")
        cdf_axis.set_ylabel("cumulative flux mass")
        cdf_axis.set_ylim(-0.02, 1.02)
        cdf_axis.grid(alpha=0.2)
        cdf_axis.text(
            0.04,
            0.92,
            "shaded area → robust CDF loss",
            transform=cdf_axis.transAxes,
            va="top",
            fontsize=9,
            color=RED,
        )

    axes[0, 0].legend(frameon=False, loc="upper right")
    figure.suptitle(
        "Four projections preserve displacement and shape without a 2-D transport matrix",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )
    save_figure(figure, output_dir, "projection_loss_directional_cdfs")


def loss_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Calculate loss and translation-gradient curves from the actual code."""
    target = normalize_image(make_flux())
    shifts = np.linspace(0, 55, 111)
    losses = {
        "Pixel MSE": [],
        "Pyramid pixel": [],
        "Projection only": [],
        "Combined image": [],
    }
    gradients = {key: [] for key in losses}
    pixel_pyramid = MultiScaleProjectionLoss(
        scales=(16, 32, 64),
        scale_weights=(0.5, 0.3, 0.2),
        projection_weight=0.0,
    )
    projection_only = MultiScaleProjectionLoss(
        scales=(16, 32, 64),
        scale_weights=(0.5, 0.3, 0.2),
        projection_weight=1.0,
    )
    combined = MultiScaleProjectionLoss(
        scales=(16, 32, 64),
        scale_weights=(0.5, 0.3, 0.2),
        projection_weight=0.7,
    )

    for shift_value in shifts:
        shift = torch.tensor(float(shift_value), requires_grad=True)
        prediction = normalize_image(make_flux(shift_e_px=shift))
        values = {
            "Pixel MSE": (prediction - target).square().mean(),
            "Pyramid pixel": pixel_pyramid(prediction, target).mean(),
            "Projection only": projection_only(prediction, target).mean(),
            "Combined image": combined(prediction, target).mean(),
        }
        for name, value in values.items():
            derivative = torch.autograd.grad(value, shift, retain_graph=True)[0]
            losses[name].append(float(value.detach()))
            gradients[name].append(float(derivative.detach()))

    result = {}
    for name in losses:
        values = np.asarray(losses[name])
        scale = max(values.max(), 1e-12)
        result[name] = (values / scale, np.asarray(gradients[name]) / scale)
    result["shifts"] = (shifts, shifts)
    return result


def plot_pixel_comparison(output_dir: pathlib.Path) -> None:
    """Contrast pixel and projection capture ranges and gradients."""
    curves = loss_curves()
    shifts = curves.pop("shifts")[0]
    colors = {
        "Pixel MSE": GRAY,
        "Pyramid pixel": GREEN,
        "Projection only": BLUE,
        "Combined image": ORANGE,
    }
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)
    for name, (values, gradients) in curves.items():
        width = 2.8 if name == "Combined image" else 1.9
        axes[0].plot(shifts, values, color=colors[name], lw=width, label=name)
        axes[1].plot(shifts, gradients, color=colors[name], lw=width, label=name)

    axes[0].set_title("Loss as the spot moves away", fontweight="bold", color=INK)
    axes[0].set_xlabel("horizontal displacement [pixels]")
    axes[0].set_ylabel("loss [normalized by each curve's maximum]")
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False)

    axes[1].set_title("Available correction signal", fontweight="bold", color=INK)
    axes[1].set_xlabel("horizontal displacement [pixels]")
    axes[1].set_ylabel("∂ normalized loss / ∂ displacement")
    axes[1].grid(alpha=0.2)
    axes[1].axhline(0, color=INK, lw=0.9)
    axes[1].axvspan(35, shifts.max(), color=GRAY, alpha=0.08)
    axes[1].text(
        36,
        axes[1].get_ylim()[1] * 0.88,
        "little image overlap",
        color=GRAY,
        fontsize=10,
    )
    axes[1].text(
        0.04,
        0.08,
        "positive gradient → descent moves the spot back",
        transform=axes[1].transAxes,
        color=INK,
        fontsize=9,
    )
    figure.suptitle(
        "Why not ordinary pixel loss? Cumulative projections retain a long-range signal",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )
    save_figure(figure, output_dir, "projection_vs_pixel_capture_range")


def component_values() -> tuple[list[str], list[str], np.ndarray]:
    """Evaluate controlled perturbations for a component-sensitivity heatmap."""
    size = 64
    reference = normalize_image(make_flux(size=size))
    horizontal = normalize_image(make_flux(size=size, shift_e_px=10))
    vertical = normalize_image(make_flux(size=size, shift_u_px=10))
    wider = normalize_image(make_flux(size=size, width_scale=1.35))

    correlation_a = torch.zeros(1, size, size)
    correlation_b = torch.zeros_like(correlation_a)
    correlation_a[0, 18:25, 18:25] = 1
    correlation_a[0, 39:46, 39:46] = 1
    correlation_b[0, 18:25, 39:46] = 1
    correlation_b[0, 39:46, 18:25] = 1

    cases = [
        ("e shift", reference, horizontal),
        ("u shift", reference, vertical),
        ("same e/u marginals", correlation_a, correlation_b),
        ("spread change", reference, wider),
    ]
    components = [
        ("e CDF", 1.0, ("e",)),
        ("u CDF", 1.0, ("u",)),
        ("e+u CDF", 1.0, ("e", "u")),
        ("four CDFs", 1.0, ("e", "u", "diag_pos", "diag_neg")),
        ("pixel pyramid", 0.0, ("e",)),
        ("combined", 0.7, ("e", "u", "diag_pos", "diag_neg")),
    ]
    values = np.zeros((len(cases), len(components)))
    for row, (_, first, second) in enumerate(cases):
        for column, (_, projection_weight, directions) in enumerate(components):
            loss = MultiScaleProjectionLoss(
                scales=(16, 32, 64),
                scale_weights=(0.5, 0.3, 0.2),
                projection_weight=projection_weight,
                directions=directions,
            )
            values[row, column] = float(loss(first, second))
    # Rows answer different questions and have different natural magnitudes;
    # normalize within each controlled perturbation to show sensitivity.
    values /= np.maximum(values.max(axis=1, keepdims=True), 1e-12)
    return [item[0] for item in cases], [item[0] for item in components], values


def plot_component_justification(output_dir: pathlib.Path) -> None:
    """Show what information each component contributes."""
    rows, columns, values = component_values()
    figure, axis = plt.subplots(figsize=(11, 5.4), constrained_layout=True)
    image = axis.imshow(values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(np.arange(len(columns)), columns, rotation=22, ha="right")
    axis.set_yticks(np.arange(len(rows)), rows)
    axis.set_xlabel("loss component")
    axis.set_ylabel("controlled image difference")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            color = "white" if values[row, column] > 0.58 else INK
            axis.text(
                column,
                row,
                f"{values[row, column]:.2f}",
                ha="center",
                va="center",
                color=color,
                fontsize=10,
            )
    colorbar = figure.colorbar(image, ax=axis, shrink=0.82)
    colorbar.set_label("relative sensitivity within each row")
    axis.set_title(
        "Component ablation: why four projections and a pixel term are retained",
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    save_figure(figure, output_dir, "projection_loss_component_ablation")


def main() -> None:
    """Generate all explanatory figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=_SRC.parent
        / "outputs"
        / "new_mapping_function"
        / "projection_loss_explainer",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.edgecolor": LIGHT,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    plot_pipeline(args.output_dir)
    plot_projections(args.output_dir)
    plot_pixel_comparison(args.output_dir)
    plot_component_justification(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
