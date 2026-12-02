"""Build a scenario where SEVERAL heliostats have their measured deflectometry surface.

`blocking_study/build_neighbourhood_scenario.py` fits the deflectometry surface of one studied
heliostat and gives every neighbour an ideal surface, because there only the neighbours'
silhouettes matter. Flux shaping is different: every heliostat in the group contributes its own
spot to the combined flux on the target, so each one needs its real surface.

Optionally adds the union of the members' blockers with ideal surfaces, so blocking can be
ray-traced as in the calibration experiments.

Usage
-----
    python build_group_scenario.py BE25 BE37
    python build_group_scenario.py BE25 BE37 --with-blockers --name be25_be37
"""
from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys

import torch

_here = pathlib.Path(__file__).resolve().parent
_src = _here.parents[1]
_blocking = _src / "one_heliostat_demo" / "blocking_study"
for _p in (str(_src), str(_blocking)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artist.io import paint_scenario_parser  # noqa: E402
from artist.scenario.h5_scenario_generator import H5ScenarioGenerator  # noqa: E402
from artist.util import get_device, set_logger_config  # noqa: E402

from blockers import load_field, select_blockers  # noqa: E402
from build_neighbourhood_scenario import (  # noqa: E402
    _N_CONTROL_POINTS, _DEFL_STEP_SIZE, _FIT_METHOD, _FIT_MAX_EPOCH, _FIT_TOLERANCE,
    _deflectometry_path, _light_source_config, _nurbs_optimizer_scheduler, _properties_path,
)

log = logging.getLogger(__name__)
_ROOT = _here.parents[2]
SCENARIO_ROOT = _ROOT / "scenarios" / "flux_shaping"


def build(members: list[str], name: str, with_blockers: bool, device: torch.device) -> pathlib.Path:
    paint_dir = _ROOT / "datasets" / "paint"
    heliostats_dir = paint_dir / "heliostats"
    out_dir = SCENARIO_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "scenario.h5"

    blockers: list[str] = []
    if with_blockers:
        field = load_field(heliostats_dir, device=torch.device("cpu"))
        seen = set(members)
        for hid in members:
            for h in select_blockers(hid, field)["union"]:
                if h not in seen and _properties_path(heliostats_dir, h).exists():
                    blockers.append(h)
                    seen.add(h)

    tower_file = heliostats_dir / "WRI1030197-tower-measurements.json"
    power_plant_config, planar_config, cylindrical_config = (
        paint_scenario_parser.extract_paint_tower_measurements(
            tower_measurements_path=tower_file, device=device
        )
    )

    fitted_paths = []
    for hid in members:
        defl = _deflectometry_path(heliostats_dir, hid)
        if defl is None:
            raise SystemExit(f"{hid}: no deflectometry data, cannot use it for flux shaping")
        fitted_paths.append((hid, _properties_path(heliostats_dir, hid), defl))
        log.info(f"{hid}: deflectometry {defl.name}")

    optimizer, scheduler = _nurbs_optimizer_scheduler()
    heliostat_list_config, prototype_config = (
        paint_scenario_parser.extract_paint_heliostats_fitted_surface(
            paths=fitted_paths,
            power_plant_position=power_plant_config.power_plant_position,
            number_of_nurbs_control_points=_N_CONTROL_POINTS,
            deflectometry_step_size=_DEFL_STEP_SIZE,
            nurbs_fit_method=_FIT_METHOD,
            nurbs_fit_tolerance=_FIT_TOLERANCE,
            nurbs_fit_max_epoch=_FIT_MAX_EPOCH,
            nurbs_fit_optimizer=optimizer,
            nurbs_fit_scheduler=scheduler,
            device=device,
        )
    )
    if blockers:
        ideal_list, _ = paint_scenario_parser.extract_paint_heliostats_ideal_surface(
            paths=[(h, _properties_path(heliostats_dir, h)) for h in blockers],
            power_plant_position=power_plant_config.power_plant_position,
            number_of_nurbs_control_points=_N_CONTROL_POINTS,
            device=device,
        )
        heliostat_list_config.heliostat_list = (
            heliostat_list_config.heliostat_list + ideal_list.heliostat_list
        )

    log.info(f"building {out_path} with {len(members)} measured + {len(blockers)} ideal heliostats")
    H5ScenarioGenerator(
        file_path=out_path,
        power_plant_config=power_plant_config,
        target_area_list_planar_config=planar_config,
        target_area_list_cylindrical_config=cylindrical_config,
        light_source_list_config=_light_source_config(),
        prototype_config=prototype_config,
        heliostat_list_config=heliostat_list_config,
    ).generate_scenario()
    (out_dir / "members.json").write_text(
        json.dumps({"members": members, "blockers": blockers}, indent=2)
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("heliostats", nargs="+")
    ap.add_argument("--name", default=None)
    ap.add_argument("--with-blockers", action="store_true")
    args = ap.parse_args()
    set_logger_config()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    name = args.name or "_".join(h.lower() for h in args.heliostats)
    build(args.heliostats, name, args.with_blockers, get_device())


if __name__ == "__main__":
    main()
