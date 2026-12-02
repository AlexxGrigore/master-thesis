"""Minimal conceptual diagram of the guess-simulate-compare-nudge loop used
by the projection/contour aim-point recovery (see aim_recovery_explainer.py
for the full worked example on real data; this is just the idea, no data).

Usage
-----
    python aim_recovery_loop_diagram.py
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

_here = pathlib.Path(__file__).resolve().parent
_ROOT = _here.parents[2]


class Box:
    def __init__(self, ax, cx, cy, w, h, text, facecolor, fontsize=11.5, edgecolor="k"):
        self.cx, self.cy, self.w, self.h = cx, cy, w, h
        box = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.6, edgecolor=edgecolor, facecolor=facecolor, zorder=3,
        )
        ax.add_patch(box)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, zorder=4, linespacing=1.4)

    def edge(self, side, frac=0.5):
        """Point on the given side ('top'/'bottom'/'left'/'right'), frac along it (0..1)."""
        if side == "top":
            return (self.cx - self.w / 2 + frac * self.w, self.cy + self.h / 2)
        if side == "bottom":
            return (self.cx - self.w / 2 + frac * self.w, self.cy - self.h / 2)
        if side == "left":
            return (self.cx - self.w / 2, self.cy - self.h / 2 + frac * self.h)
        if side == "right":
            return (self.cx + self.w / 2, self.cy - self.h / 2 + frac * self.h)
        raise ValueError(side)


def _arrow(ax, start, end, text=None, text_xy=None, color="#333333", rad=0.0, fontsize=9.5, lw=1.8):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                         connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2),
        zorder=2,
    )
    if text:
        if text_xy is None:
            text_xy = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(*text_xy, text, ha="center", va="center", fontsize=fontsize, color=color, zorder=4,
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 11.5)
    ax.axis("off")

    ax.text(6.5, 11.1, "How projection / contour loss predicts the reflection axis",
             ha="center", va="top", fontsize=15, fontweight="bold")
    ax.text(6.5, 10.5,
            "no closed form -- start AT the true reflection axis, predict an image, compare to\n"
            "the simulated GT image, improve the prediction, repeat",
             ha="center", va="top", fontsize=10.5, color="#444444")

    # Main loop: guess (top-left) -> simulate (top-right) -> compare (bottom-right) -> nudge (bottom-left) -> guess.
    b_guess = Box(ax, 3.0, 8.6, 3.4, 1.3, "1. START\npredicted reflection axis\n= true reflection axis (zero offset)", "#e3e8f2", fontsize=10.5)
    b_sim = Box(ax, 9.5, 8.6, 3.6, 1.3, "2. PREDICT\nray-trace an IDEAL mirror\naimed at that prediction", "#dcecdc")
    b_compare = Box(ax, 9.5, 5.4, 3.6, 1.5, "3. COMPARE\npredicted image vs.\nsimulated GT image\n(loss = mismatch score)", "#f6d6d6")
    b_nudge = Box(ax, 3.0, 5.4, 3.4, 1.3, "4. UPDATE the prediction\ntoward less mismatch", "#e3e8f2")

    # Reference box, placed clear of the loop, feeding into COMPARE from the left.
    b_real = Box(ax, 3.0, 3.0, 3.4, 1.5, "Simulated GT image\n(rendered at the TRUE\nreflection axis) -- fixed,\nnever changes", "#f2e2c4", fontsize=10)

    # Loop arrows, routed along box edges so nothing crosses a box.
    _arrow(ax, b_guess.edge("right"), b_sim.edge("left"), text="", )
    ax.text((b_guess.edge('right')[0] + b_sim.edge('left')[0]) / 2, 9.1, "render it", fontsize=9.5, ha="center",
            color="#333333")
    _arrow(ax, b_sim.edge("bottom"), b_compare.edge("top"))
    ax.text(9.9, 7.0, "does the shape/position\nmatch better or worse?", fontsize=9, ha="left", va="center",
            color="#333333")
    _arrow(ax, b_compare.edge("left"), b_nudge.edge("right"))
    _arrow(ax, b_nudge.edge("top"), b_guess.edge("bottom"), rad=0.0)
    ax.text(1.15, 7.0, "repeat\n~60 times", fontsize=9.5, ha="center", va="center", color="#333333")

    # GT image feeds into COMPARE, from below -- a short vertical arrow, clear of every other line.
    _arrow(ax, b_real.edge("right"), b_compare.edge("bottom"), color="#8a6d3b", rad=-0.25)

    # Exit: after the loop stops improving, the final prediction becomes the answer.
    b_final = Box(ax, 9.5, 1.0, 4.6, 1.4, "PREDICTED reflection axis\n= wherever the prediction ended up", "#cfe0f7", fontsize=11.5)
    _arrow(ax, b_compare.edge("bottom", frac=0.85), b_final.edge("top", frac=0.7), color="#333333", rad=0.15)
    ax.text(11.9, 3.0, "once the loop stops\nimproving", fontsize=9, ha="center", va="center", color="#333333")

    ax.text(3.0, 1.0,
            "Centroid needs none of this: it's a direct\n"
            "one-step measurement (the average position\n"
            "of light in the simulated GT image).\n"
            "Projection / contour have no such shortcut --\n"
            "this loop is how they predict a reflection axis at all.",
            ha="center", va="center", fontsize=9.5, color="#444444", style="italic")

    fig.tight_layout()
    out_path = _ROOT / "outputs" / "new_mapping_function" / "aim_recovery_comparison" / "aim_recovery_loop_diagram.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
