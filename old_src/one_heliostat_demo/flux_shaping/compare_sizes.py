"""Summarize the flux-shaping runs across field sizes (2, 5, 10, 30, 50, 100 heliostats)."""
from __future__ import annotations

import json
import pathlib
import statistics as st
import sys

OUT = pathlib.Path(__file__).resolve().parents[3] / "new_outputs" / "flux_shaping"
LOSSES = ("projection", "pixel", "kl", "centroid")


def rows(runs: list[tuple[str, int, str]]):
    for scenario, n, target in runs:
        path = OUT / f"{scenario}_{target}_noon" / "results.json"
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        yield n, target, d


def main() -> None:
    runs = [("be25_be37", 2, t) for t in ("rendered_pair", "rendered_spread")]
    runs += [("be_row5", 5, t) for t in ("rendered_pair", "rendered_spread")]
    runs += [("be_row10", 10, t) for t in ("rendered_pair", "rendered_spread")]
    runs += [(f"near{n}", n, t) for n in (30, 50, 100) for t in ("rendered_pair", "rendered_spread")]
    data = list(rows(runs))
    losses = [l for l in LOSSES if any(l in d for _, _, d in data)]

    def table(title, fmt, pick):
        lines = [f"### {title}", "", "| heliostats | target | aim at centre | " + " | ".join(losses) + " |",
                 "|---|---|---|" + "---|" * len(losses)]
        for n, target, d in sorted(data, key=lambda x: (x[1], x[0])):
            base = pick(d.get("aim_at_centre", {}))
            cells = [fmt(pick(d[l])) if l in d else "-" for l in losses]
            lines.append(f"| {n} | {target.replace('rendered_', '')} | "
                         f"{fmt(base) if base is not None else '-'} | " + " | ".join(cells) + " |")
        return lines + [""]

    out = ["# Flux shaping across field sizes", "",
           "Same desired distributions (rendered from the heliostats themselves), same "
           "preprocessing, same constraints. The flux limit is 50% of each configuration's own "
           "concentrated peak, so the percentages are comparable across sizes.", ""]
    out += table("Peak flux above the limit [%]", lambda v: f"{v:.0f}",
                 lambda r: r.get("peak_over_limit_pct"))
    out += table("Misplaced flux [%]", lambda v: f"{v:.1f}",
                 lambda r: r.get("total_variation_pct"))
    out += table("Spillage [%]", lambda v: f"{v:.1f}", lambda r: r.get("spillage_pct"))
    out += table("Median aiming error [m]", lambda v: f"{v:.2f}" if v is not None else "-",
                 lambda r: st.median(r["aim_error_m"]) if r.get("aim_error_m") else None)
    out += ["### Power on target [kW]", "", "| heliostats | kW |", "|---|---|"]
    seen = set()
    for n, _, d in sorted(data, key=lambda x: x[1]):
        if n not in seen:
            out.append(f"| {n} | {d['aim_at_centre']['power_on_target_kw']:.1f} |")
            seen.add(n)
    text = "\n".join(out) + "\n"
    (OUT / "SIZE_COMPARISON.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
