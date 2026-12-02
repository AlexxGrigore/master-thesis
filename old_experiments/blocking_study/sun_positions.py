"""Pick representative sun-position samples for the blocking-vs-centroid plots.

Sun directions are heliostat-independent (the same physical sun moves the
same way regardless of which heliostat you study), so the TRAIN/AY36 sample
list from `validate_blocking_flux.load_train_sun_positions` is reused as-is
for any heliostat.

`select_sunrise_noon_sunset` gives one low-elevation sample on each side of
solar noon (by azimuth, not by clock time) plus a high-elevation sample near
noon -- a fixed, deterministic 3-sample subset so the same experiment (3D
geometry -> per-facet flux -> per-facet blocking) can be repeated for a
different heliostat with identical sun positions, for a like-for-like
comparison.

"Sunrise"/"sunset" deliberately do NOT use the single most extreme
(lowest-elevation) sample in the dataset: the most extreme sample is often
right at or beyond a real heliostat's actuator limits, producing a degenerate
almost-empty flux image rather than a usable spot to study blocking on. Both
labels instead target a fixed, moderate low-elevation percentile (a "low but
comfortably reachable" sun position) and fall back to nearby samples if that
one still turns out to miss the target for a given heliostat.
"""

from __future__ import annotations

import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from validate_blocking_flux import load_train_sun_positions  # noqa: E402

SUN_LABELS = ("sunrise", "noon", "sunset")
LOW_ELEVATION_PERCENTILE = 20.0  # target percentile within each side's elevation range (0 = most extreme)


def _percentile_elevation(group: list[dict], percentile: float) -> float:
    elevations = sorted(s["sun_elevation_deg"] for s in group)
    idx = int(round(percentile / 100.0 * (len(elevations) - 1)))
    return elevations[idx]


def _ordered_by_closeness(group: list[dict], target_elevation: float, max_candidates: int) -> list[dict]:
    return sorted(group, key=lambda s: abs(s["sun_elevation_deg"] - target_elevation))[:max_candidates]


def select_sunrise_noon_sunset(samples: list[dict] | None = None) -> dict[str, dict]:
    """Return {"sunrise": sample, "noon": sample, "sunset": sample} (best candidate each)."""
    return {label: candidates[0] for label, candidates in sunrise_noon_sunset_candidates(samples).items()}


def sunrise_noon_sunset_candidates(samples: list[dict] | None = None, max_candidates: int = 6) -> dict[str, list[dict]]:
    """Ordered fallback candidates for each of sunrise/noon/sunset.

    `noon` = near the highest solar elevation in the set. `sunrise`/`sunset` =
    a moderate low-elevation sample (see `LOW_ELEVATION_PERCENTILE`, not the
    absolute extreme) on the east (azimuth < noon's) / west (azimuth >=
    noon's) side, so the split follows the sun's own path rather than a fixed
    180 deg cut.

    Each label's list is ordered by closeness to its target elevation, so a
    caller trying candidates in order and keeping the first one whose traced
    beam actually lands on the target (some heliostats' real actuators can't
    reach every orientation) stays as close as possible to "a good, usable
    sunrise/noon/sunset sample" rather than jumping to an unrelated extreme.
    """
    if samples is None:
        samples = load_train_sun_positions()
    if not samples:
        raise ValueError("no sun samples available")

    noon_sample = max(samples, key=lambda s: s["sun_elevation_deg"])
    east = [s for s in samples if s["sun_azimuth_deg"] < noon_sample["sun_azimuth_deg"]]
    west = [s for s in samples if s["sun_azimuth_deg"] >= noon_sample["sun_azimuth_deg"] and s is not noon_sample]

    east_pool = east or [s for s in samples if s is not noon_sample]
    west_pool = west or [s for s in samples if s is not noon_sample]

    sunrise_target = _percentile_elevation(east_pool, LOW_ELEVATION_PERCENTILE)
    sunset_target = _percentile_elevation(west_pool, LOW_ELEVATION_PERCENTILE)
    noon_target = max(s["sun_elevation_deg"] for s in samples)

    return {
        "sunrise": _ordered_by_closeness(east_pool, sunrise_target, max_candidates),
        "noon": _ordered_by_closeness(samples, noon_target, max_candidates),
        "sunset": _ordered_by_closeness(west_pool, sunset_target, max_candidates),
    }


if __name__ == "__main__":
    picked = select_sunrise_noon_sunset()
    for label, s in picked.items():
        print(f"{label:8s} sample={s['sample_id']}  az={s['sun_azimuth_deg']:.1f} deg  "
              f"el={s['sun_elevation_deg']:.1f} deg")
