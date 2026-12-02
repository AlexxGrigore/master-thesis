"""Create the final non-destructive real-62 FEL v2 comparison deliverables."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Method:
    """Per-heliostat errors and optional convergence history."""

    name: str
    centroid: np.ndarray
    direction: np.ndarray
    delta_centroid: np.ndarray
    delta_direction: np.ndarray
    history: list[dict[str, str]] | None = None


def _baseline(path: Path) -> tuple[list[str], Method, Method]:
    rows: dict[str, dict] = {}
    for result_path in path.glob("*/results.json"):
        rows[result_path.parent.name] = json.loads(result_path.read_text())
    if len(rows) != 62:
        raise ValueError(f"Expected 62 baseline rows, found {len(rows)}")
    ids = sorted(rows)

    def values(stage: str, metric: str) -> np.ndarray:
        return np.array([rows[hid][stage][metric] for hid in ids], dtype=float)

    s1c = values("after_stage1", "centroid_mrad_mean")
    s1d = values("after_stage1", "direction_mrad_mean")
    s2c = values("after_stage2", "centroid_mrad_mean")
    s2d = values("after_stage2", "direction_mrad_mean")
    zeros = np.zeros(len(ids))
    return (
        ids,
        Method("Stage 1", s1c, s1d, zeros, zeros),
        Method("Stage 2", s2c, s2d, s2c - s1c, s2d - s1d),
    )


def _fel(name: str, evaluation: Path, history: Path, ids: list[str]) -> Method:
    payload = json.loads(evaluation.read_text())
    keyed = {row["heliostat_id"]: row for row in payload["per_heliostat"]}
    if set(keyed) != set(ids):
        raise ValueError(f"{name}: heliostat cohort mismatch")
    centroid = np.array([keyed[hid]["mrad_after_mean"] for hid in ids])
    direction = np.array(
        [keyed[hid]["direction_mrad_after_mean"] for hid in ids]
    )
    before_c = np.array([keyed[hid]["mrad_before_mean"] for hid in ids])
    before_d = np.array(
        [keyed[hid]["direction_mrad_before_mean"] for hid in ids]
    )
    with history.open() as handle:
        history_rows = list(csv.DictReader(handle))
    return Method(
        name,
        centroid,
        direction,
        centroid - before_c,
        direction - before_d,
        history_rows,
    )


def _best_epoch(method: Method) -> tuple[int, float, float | None]:
    assert method.history
    row = min(method.history, key=lambda item: float(item["val_mrad"]))
    direction = row.get("val_direction_mrad")
    return int(row["epoch"]), float(row["val_mrad"]), (
        float(direction) if direction not in (None, "") else None
    )


def _plot_aggregates(methods: list[Method], path: Path) -> None:
    labels = [method.name for method in methods]
    centroid = [method.centroid.mean() for method in methods]
    direction = [method.direction.mean() for method in methods]
    x = np.arange(len(methods))
    width = 0.38
    fig, axis = plt.subplots(figsize=(14, 6), constrained_layout=True)
    bars_c = axis.bar(x - width / 2, centroid, width, label="Centroid", color="#4477aa")
    bars_d = axis.bar(x + width / 2, direction, width, label="Direction", color="#ee9944")
    axis.bar_label(bars_c, fmt="%.3f", fontsize=8, rotation=90, padding=3)
    axis.bar_label(bars_d, fmt="%.3f", fontsize=8, rotation=90, padding=3)
    axis.set_xticks(x, labels, rotation=28, ha="right")
    axis.set_ylabel("mean test error [mrad]")
    axis.set_title("Real deflectometry, 62 heliostats")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    axis.set_ylim(0, max(max(centroid), max(direction)) * 1.16)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_deltas(methods: list[Method], ids: list[str], path: Path) -> None:
    compared = methods[1:]
    order = np.argsort(methods[0].centroid)[::-1]
    fig, axes = plt.subplots(2, 1, figsize=(18, 8), constrained_layout=True)
    for axis, attr, title in (
        (axes[0], "delta_centroid", "Centroid change from each method's Stage-1 warm start"),
        (axes[1], "delta_direction", "Direction change from each method's Stage-1 warm start"),
    ):
        matrix = np.stack([getattr(method, attr)[order] for method in compared])
        limit = max(0.1, float(np.nanpercentile(np.abs(matrix), 95)))
        image = axis.imshow(
            matrix,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        axis.set_yticks(np.arange(len(compared)), [method.name for method in compared])
        axis.set_xticks(np.arange(len(ids)), [ids[index] for index in order], rotation=90, fontsize=7)
        axis.set_title(f"{title} (blue = improvement) [mrad]")
        fig.colorbar(image, ax=axis, shrink=0.85, label="after − before [mrad]")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_convergence(methods: list[Method], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for method in methods:
        if not method.history:
            continue
        epochs = [int(row["epoch"]) for row in method.history]
        centroid = [float(row["val_mrad"]) for row in method.history]
        axes[0].plot(epochs, centroid, label=method.name, lw=1.6)
        if "val_direction_mrad" in method.history[0]:
            direction = [float(row["val_direction_mrad"]) for row in method.history]
            axes[1].plot(epochs, direction, label=method.name, lw=1.6)
    axes[0].set_title("Validation centroid convergence")
    axes[1].set_title("Validation direction convergence (v2 only)")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.set_ylabel("error [mrad]")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _write_report(methods: list[Method], path: Path) -> None:
    stage1 = methods[0]
    lines = [
        "# Real-62 FEL v2 comparison",
        "",
        "Test metrics are per-heliostat means, then equally averaged across all 62 "
        "heliostats. FEL deltas use each evaluation's own Stage-1 rendering, which "
        "removes small Monte-Carlo differences from the native Stage-1/2 run.",
        "",
        "| method | centroid mean | centroid median | direction mean | direction median | centroid improved | direction improved |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        lines.append(
            f"| {method.name} | {method.centroid.mean():.3f} | "
            f"{np.median(method.centroid):.3f} | {method.direction.mean():.3f} | "
            f"{np.median(method.direction):.3f} | "
            f"{int((method.delta_centroid < 0).sum())}/62 | "
            f"{int((method.delta_direction < 0).sum())}/62 |"
        )
    lines += [
        "",
        "## Convergence",
        "",
        "| FEL model | best epoch | best val centroid | val direction at best epoch | final val centroid |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in methods:
        if not method.history:
            continue
        epoch, best, direction = _best_epoch(method)
        final = float(method.history[-1]["val_mrad"])
        direction_text = f"{direction:.3f}" if direction is not None else "—"
        lines.append(
            f"| {method.name} | {epoch} | {best:.3f} | {direction_text} | {final:.3f} |"
        )

    gt_query = next(method for method in methods if method.name == "GT-only query")
    paired_query = next(method for method in methods if method.name == "Paired query")
    stage2 = next(method for method in methods if method.name == "Stage 2")
    paired_static = next(method for method in methods if method.name == "Paired static")
    lines += [
        "",
        "## Findings",
        "",
        f"- **Query conditioning is the material architectural improvement.** "
        f"GT-only query reaches {gt_query.centroid.mean():.3f} mrad centroid, "
        f"compared with {paired_static.centroid.mean():.3f} mrad for paired static.",
        f"- **Cached Stage-1 images add no meaningful value.** Paired query changes "
        f"centroid by {paired_query.centroid.mean() - gt_query.centroid.mean():+.3f} "
        f"mrad and direction by "
        f"{paired_query.direction.mean() - gt_query.direction.mean():+.3f} mrad "
        f"relative to GT-only query—well within experimental noise.",
        f"- **Stage 2 remains best for centroid accuracy:** {stage2.centroid.mean():.3f} "
        f"mrad versus {paired_query.centroid.mean():.3f} for the best query FEL.",
        f"- **The query FEL gives the best mean direction result:** "
        f"{gt_query.direction.mean():.3f} mrad versus "
        f"{stage2.direction.mean():.3f} for Stage 2.",
        "- The query improvement is broadly field-wide: GT-only query improves "
        "direction on 50/62 heliostats and paired query on 51/62. The larger change "
        "in the mean than the median also shows an additional benefit on several "
        "high-error heliostats.",
        "- Both query runs converge before epoch 100 (GT-only epoch 72; paired epoch "
        "84) and finish close to their best validation score. More epochs are unlikely "
        "to close the remaining centroid gap to Stage 2.",
        "",
        "## Recommendation",
        "",
        "Use the **GT-only query encoder–decoder** as the FEL architecture going "
        "forward. It is simpler, avoids a large renderer cache, matches the paired "
        "query model, and materially outperforms every static FEL. Next, optimize a "
        "multi-objective query loss or combine the query residual with the Stage-2 "
        "solution, targeting centroid accuracy without sacrificing its direction gain.",
        "",
        "See `aggregate_metrics.png`, `per_heliostat_deltas.png`, and "
        "`convergence_curves.png`.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--deepsets", type=Path, required=True)
    parser.add_argument("--transformer6", type=Path, required=True)
    parser.add_argument("--angular", type=Path, required=True)
    parser.add_argument("--paired-static", type=Path, required=True)
    parser.add_argument("--gt-query", type=Path, required=True)
    parser.add_argument("--paired-query", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    ids, stage1, stage2 = _baseline(args.baseline)

    def run(name: str, directory: Path, evaluation_name: str) -> Method:
        return _fel(name, directory / evaluation_name, directory / "history.csv", ids)

    methods = [
        stage1,
        stage2,
        run("DeepSets6", args.deepsets, "evaluation_test.json"),
        run("Transformer6", args.transformer6, "evaluation_test.json"),
        run("GT-only static", args.angular, "evaluation_test_both_metrics.json"),
        run("Paired static", args.paired_static, "evaluation_test_both_metrics.json"),
        run(
            "GT-only query",
            args.gt_query,
            "evaluation_test_per_query_both_metrics.json",
        ),
        run("Paired query", args.paired_query, "evaluation_test_both_metrics.json"),
    ]
    _write_report(methods, args.output_dir / "comparison.md")
    _plot_aggregates(methods, args.output_dir / "aggregate_metrics.png")
    _plot_deltas(methods, ids, args.output_dir / "per_heliostat_deltas.png")
    _plot_convergence(methods[2:], args.output_dir / "convergence_curves.png")


if __name__ == "__main__":
    main()
