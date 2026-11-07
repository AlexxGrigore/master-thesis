"""Aggregate per-heliostat `aim_recovery_loss_comparison.py` results across
the whole field into one comparison per predicted-surface variant.

For each heliostat, takes the MEDIAN reflection-axis error (across its own
sun-position samples) per loss (centroid / projection / contour), then plots
the distribution of those per-heliostat medians across the field -- one plot
for the 'ideal' predicted-surface variant (realistic blind-calibration setup:
the model doesn't know the true mirror shape), one for the 'deflectometry'
variant (ablation: predicted branch uses the SAME real surface as GT, a
perfect digital twin), so the two can be compared side by side to see whether
knowing the true surface shape changes which loss wins.

Usage
-----
    python aim_recovery_field_aggregate.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]
BASE_DIR = _ROOT / "outputs" / "new_mapping_function" / "aim_recovery_comparison"
OUT_DIR = BASE_DIR / "_field_aggregate"

METHODS = [("centroid", "#c44e52", "o"), ("projection", "#4c72b0", "^"), ("contour", "#55a868", "s")]


def load_variant(suffix: str | None) -> list[dict]:
    """suffix=None -> 'ideal' variant (plain <ID> dirs); suffix='_predicted_deflectometry' -> ablation dirs."""
    out = []
    for d in sorted(BASE_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        is_ablation = d.name.endswith("_predicted_deflectometry")
        if suffix is None and is_ablation:
            continue
        if suffix is not None and not is_ablation:
            continue
        f = d / "results.json"
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        recs = data.get("results", {}).get("no_blocking")
        if not recs:
            continue
        hid = data["heliostat_id"]
        medians = {m: float(np.median([r[f"{m}_err_mrad"] for r in recs])) for m, _, _ in METHODS}
        out.append({"heliostat_id": hid, "n_samples": len(recs), **medians})
    return out


def _plot_variant(data: list[dict], title: str, out_path: pathlib.Path) -> None:
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 6.6))
    positions = np.arange(len(METHODS))
    method_names = [m for m, _, _ in METHODS]

    per_method = {m: np.array([d[m] for d in data]) for m, _, _ in METHODS}
    box_data = [per_method[m] for m in method_names]
    bp = ax.boxplot(box_data, positions=positions, widths=0.35, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.6), whiskerprops=dict(color="0.3"),
                     capprops=dict(color="0.3"), zorder=3)
    for patch, (m, color, _marker) in zip(bp["boxes"], METHODS):
        patch.set_facecolor(color); patch.set_alpha(0.35); patch.set_edgecolor(color)

    rng = np.random.default_rng(0)
    for m, color, marker in METHODS:
        x = positions[method_names.index(m)]
        jitter = rng.uniform(-0.1, 0.1, size=len(per_method[m]))
        ax.scatter(x + jitter, per_method[m], color=color, marker=marker, s=14, alpha=0.35,
                   edgecolor="none", zorder=2)
        ax.scatter([x], [per_method[m].mean()], color=color, marker="D", s=140, edgecolor="k",
                   linewidths=1.2, zorder=6, label=f"{m}: field mean of medians")

    ax.set_xticks(positions)
    ax.set_xticklabels(method_names)
    ax.set_xlim(-0.6, len(method_names) - 0.4)
    ax.set_ylabel("per-heliostat MEDIAN reflection-axis error [mrad]")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.9)
    ax.grid(alpha=0.25, axis="y")
    stats = ", ".join(f"{m}={per_method[m].mean():.4f}" for m, _, _ in METHODS)
    ax.annotate(f"field means of per-heliostat medians (mrad): {stats}\n({len(data)} heliostats)",
                xy=(0.02, -0.12), xycoords="axes fraction", fontsize=8.5, color="#555555")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ideal_data = load_variant(None)
    print(f"'ideal' predicted-surface variant: {len(ideal_data)} heliostats")
    if ideal_data:
        _plot_variant(
            ideal_data,
            "Field-wide: predicted reflection-axis accuracy\n"
            "(predicted branch: ideal/flat template -- realistic blind-calibration setup)",
            OUT_DIR / "aim_recovery_field_ideal.png",
        )

    defl_data = load_variant("_predicted_deflectometry")
    print(f"'deflectometry' predicted-surface variant: {len(defl_data)} heliostats")
    if defl_data:
        _plot_variant(
            defl_data,
            "Field-wide: predicted reflection-axis accuracy\n"
            "(predicted branch: SAME real deflectometry surface as GT -- perfect digital twin)",
            OUT_DIR / "aim_recovery_field_deflectometry.png",
        )

    (OUT_DIR / "field_aggregate.json").write_text(json.dumps({
        "ideal": ideal_data, "deflectometry": defl_data,
    }, indent=2))


if __name__ == "__main__":
    main()
