"""Plot BA72 test-set focal-spot centroid loss for the final arm study.

The saved ``arm_results.json`` files contain per-sample test-set centroid
landing errors in mrad plus the heliostat-to-tower distance. ARTIST's
``FocalSpotLoss`` is the Euclidean distance between predicted and measured
focal-spot centroids on the target plane, in metres. Therefore each saved
per-sample centroid loss is exactly ``error_mrad * distance_m / 1000``.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
RESULTS_ROOT = ROOT / "outputs" / "new_mapping_function"
OUT_DIR = RESULTS_ROOT / "blocking_study" / "ba72_final_comparison"

STUDIES = (
    (
        RESULTS_ROOT / "ba72_occlusion_ideal" / "stage2_arms",
        "BA72 — Synthetic occlusion data",
        "ba72_synthetic_centroid_loss_bars.png",
    ),
    (
        RESULTS_ROOT / "ba72_real_data_ideal" / "stage2_arms",
        "BA72 — Real PAINT data",
        "ba72_real_centroid_loss_bars.png",
    ),
)


def centroid_losses(result: dict, key: str) -> np.ndarray:
    """Return per-sample ARTIST FocalSpotLoss values in metres."""
    error_mrad = np.asarray(result["per_sample_test"][key], dtype=float)
    return error_mrad * float(result["hel_dist_m"]) / 1000.0


def make_plot(arms_root: pathlib.Path, title: str, output_name: str) -> dict:
    """Create one Stage-1 versus Stage-2 centroid-loss bar plot."""
    rows = []
    metrics = {}
    for arm_dir in sorted(path for path in arms_root.iterdir() if path.is_dir()):
        result = json.loads((arm_dir / "arm_results.json").read_text())
        stage1 = centroid_losses(result, "s1_centroid_mrad")
        stage2 = centroid_losses(result, "s2_centroid_mrad")
        label = arm_dir.name.replace("blocking_", "").replace("_", " ").title()
        rows.append((label, float(stage1.mean()), float(stage2.mean())))
        metrics[arm_dir.name] = {
            "n_test": int(stage1.size),
            "stage1_mean_m": float(stage1.mean()),
            "stage1_median_m": float(np.median(stage1)),
            "stage2_mean_m": float(stage2.mean()),
            "stage2_median_m": float(np.median(stage2)),
            "stage2_change_percent": float(
                (stage2.mean() - stage1.mean()) / stage1.mean() * 100.0
            ),
        }

    labels = [row[0] for row in rows]
    stage1_means = np.asarray([row[1] for row in rows])
    stage2_means = np.asarray([row[2] for row in rows])
    x = np.arange(len(rows))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    before = ax.bar(
        x - width / 2,
        stage1_means,
        width,
        color="#8da0cb",
        label="After alignment loss",
    )
    after = ax.bar(
        x + width / 2,
        stage2_means,
        width,
        color="#fc8d62",
        label="After focal-spot loss",
    )
    ax.bar_label(before, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(after, fmt="%.3f", padding=3, fontsize=9)
    ax.set_title(f"{title}\nTest-set focal-spot centroid loss", weight="bold")
    ax.set_ylabel("Mean centroid loss [m; lower is better]")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.set_ylim(0.0, max(stage1_means.max(), stage2_means.max()) * 1.18)
    fig.tight_layout()
    fig.savefig(OUT_DIR / output_name, dpi=180)
    plt.close(fig)
    return metrics


def main() -> None:
    """Build the synthetic and real-data plots plus a JSON metric summary."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "metric": "ARTIST FocalSpotLoss: Euclidean centroid distance on target plane [m]",
        "studies": {},
    }
    for arms_root, title, output_name in STUDIES:
        study_name = "synthetic" if "occlusion" in str(arms_root) else "real"
        summary["studies"][study_name] = make_plot(arms_root, title, output_name)
    (OUT_DIR / "ba72_centroid_loss_results.json").write_text(
        json.dumps(summary, indent=2)
    )


if __name__ == "__main__":
    main()
