"""Create a non-destructive comparison report for the real 62-heliostat FEL runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_baseline(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Load the Stage-1 and Stage-2 metrics keyed by heliostat ID."""
    result: dict[str, dict[str, dict[str, float]]] = {}
    for result_path in path.glob("*/results.json"):
        payload = json.loads(result_path.read_text())
        result[result_path.parent.name] = {
            "stage1": payload["after_stage1"],
            "stage2": payload["after_stage2"],
        }
    if len(result) != 62:
        raise ValueError(f"Expected 62 baseline results, found {len(result)}.")
    return result


def _load_fel(path: Path) -> dict[str, dict[str, float]]:
    """Load post-FEL metrics keyed by heliostat ID."""
    payload = json.loads(path.read_text())
    rows = payload["per_heliostat"]
    if len(rows) != 62:
        raise ValueError(f"Expected 62 FEL results, found {len(rows)}.")
    return {row["heliostat_id"]: row for row in rows}


def _summary(values: np.ndarray) -> tuple[float, float]:
    """Return mean and median for an array."""
    return float(values.mean()), float(np.median(values))


def _write_report(
    output_path: Path,
    stage1_centroid: np.ndarray,
    stage1_direction: np.ndarray,
    stage2_centroid: np.ndarray,
    stage2_direction: np.ndarray,
    deepsets_centroid: np.ndarray,
    deepsets_direction: np.ndarray,
    transformer_centroid: np.ndarray,
    transformer_direction: np.ndarray,
) -> None:
    """Write aggregate metrics and interpretation as Markdown."""
    methods = [
        ("Stage 1", stage1_centroid, stage1_direction),
        ("Stage 2 (focal-spot)", stage2_centroid, stage2_direction),
        ("DeepSets6 FEL", deepsets_centroid, deepsets_direction),
        ("Transformer6 FEL", transformer_centroid, transformer_direction),
    ]
    lines = [
        "# Real deflectometry — 62-heliostat comparison",
        "",
        "All values are per-heliostat test-set means in mrad, aggregated equally "
        "across the 62 heliostats. Stage 1/2 use their native baseline evaluation; "
        "FEL values use the same Stage-1 warm starts and the FEL evaluation.",
        "",
        "| method | centroid mean | centroid median | direction mean | direction median |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, centroid, direction in methods:
        cm, cmed = _summary(centroid)
        dm, dmed = _summary(direction)
        lines.append(f"| {name} | {cm:.3f} | {cmed:.3f} | {dm:.3f} | {dmed:.3f} |")

    lines.extend(
        [
            "",
            "## Change from Stage 1",
            "",
            "| method | centroid Δ mean | centroid improved | direction Δ mean | direction improved |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, centroid, direction in methods[1:]:
        cdelta = centroid - stage1_centroid
        ddelta = direction - stage1_direction
        lines.append(
            f"| {name} | {cdelta.mean():+.3f} | {(cdelta < 0).sum()}/62 | "
            f"{ddelta.mean():+.3f} | {(ddelta < 0).sum()}/62 |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Stage 2 is the only tested correction that produces a material centroid improvement.",
            "- The two current FELs alter the six predicted parameters by only sub-mrad amounts; "
            "their aggregate improvements are effectively zero and direction error slightly worsens.",
            "- Therefore this is not a question of extra training time: both models plateaued while "
            "learning a near-zero correction on real flux-summary inputs.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n")


def _plot(
    output_path: Path,
    ids: list[str],
    stage1_centroid: np.ndarray,
    stage1_direction: np.ndarray,
    stage2_centroid: np.ndarray,
    stage2_direction: np.ndarray,
    deepsets_centroid: np.ndarray,
    deepsets_direction: np.ndarray,
    transformer_centroid: np.ndarray,
    transformer_direction: np.ndarray,
) -> None:
    """Plot the four methods for every heliostat, sorted by Stage-1 error."""
    fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=False, constrained_layout=True)
    methods = [
        ("Stage 1", stage1_centroid, stage1_direction, "#5b6470", "o"),
        ("Stage 2 focal-spot", stage2_centroid, stage2_direction, "#e08e0b", "s"),
        ("DeepSets6 FEL", deepsets_centroid, deepsets_direction, "#1b9e77", "^") ,
        ("Transformer6 FEL", transformer_centroid, transformer_direction, "#7570b3", "D"),
    ]
    for axis, metric_index, title in [
        (axes[0], 1, "Centroid error"),
        (axes[1], 2, "Direction error"),
    ]:
        order = np.argsort(methods[0][metric_index])[::-1]
        x = np.arange(len(ids))
        for name, centroid, direction, color, marker in methods:
            values = (centroid if metric_index == 1 else direction)[order]
            axis.plot(x, values, marker=marker, ms=4, lw=1.3, label=name, color=color)
        axis.set_title(f"{title} by heliostat (sorted by Stage-1 {title.lower()})")
        axis.set_ylabel("test error [mrad]")
        axis.grid(True, alpha=0.25)
        axis.legend(ncol=4, loc="upper right")
        axis.set_xticks(x)
        axis.set_xticklabels([ids[index] for index in order], rotation=90, fontsize=8)
    axes[1].set_xlabel("heliostat")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Parse paths and create new report files without overwriting existing ones."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--deepsets", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing path: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    baseline = _load_baseline(args.baseline)
    deepsets = _load_fel(args.deepsets)
    transformer = _load_fel(args.transformer)
    ids = sorted(baseline)

    stage1_centroid = np.array([baseline[key]["stage1"]["centroid_mrad_mean"] for key in ids])
    stage1_direction = np.array([baseline[key]["stage1"]["direction_mrad_mean"] for key in ids])
    stage2_centroid = np.array([baseline[key]["stage2"]["centroid_mrad_mean"] for key in ids])
    stage2_direction = np.array([baseline[key]["stage2"]["direction_mrad_mean"] for key in ids])
    deepsets_centroid = np.array([deepsets[key]["mrad_after_mean"] for key in ids])
    deepsets_direction = np.array([deepsets[key]["direction_mrad_after_mean"] for key in ids])
    transformer_centroid = np.array([transformer[key]["mrad_after_mean"] for key in ids])
    transformer_direction = np.array([transformer[key]["direction_mrad_after_mean"] for key in ids])

    _write_report(
        args.output_dir / "comparison.md",
        stage1_centroid,
        stage1_direction,
        stage2_centroid,
        stage2_direction,
        deepsets_centroid,
        deepsets_direction,
        transformer_centroid,
        transformer_direction,
    )
    _plot(
        args.output_dir / "per_heliostat_errors.png",
        ids,
        stage1_centroid,
        stage1_direction,
        stage2_centroid,
        stage2_direction,
        deepsets_centroid,
        deepsets_direction,
        transformer_centroid,
        transformer_direction,
    )


if __name__ == "__main__":
    main()
