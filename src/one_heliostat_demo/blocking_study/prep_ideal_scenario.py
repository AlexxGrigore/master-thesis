"""Build a heliostat's ideal-surface neighbourhood scenario with the SAME members as its real one.

The stock scenario_ideal.h5 (when it exists at all) can contain a different neighbour set, which
would make the M1 condition change the blocking as well as the surface. This rebuilds it and only
installs it as scenario_ideal_matched.h5 when the member lists agree.

Usage: python prep_ideal_scenario.py BA72
"""
from __future__ import annotations
import pathlib, shutil, subprocess, sys, tempfile, torch

_here = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_here)); sys.path.insert(0, str(_here.parents[1]))
from heliostat_context import load_neighbourhood_scenario  # noqa: E402

def main() -> None:
    hid = sys.argv[1]
    root = _here.parents[2]
    dest = root / "scenarios" / "neighbourhoods" / hid / "scenario_ideal_matched.h5"
    if dest.exists():
        print(f"[SKIP] {hid} already has a matched ideal scenario")
        return
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(_here / "build_neighbourhood_scenario.py"), hid,
                        "--ideal-only", "--output-dir", tmp], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        built = pathlib.Path(tmp) / hid / "scenario_ideal.h5"
        real = load_neighbourhood_scenario(hid, "real", torch.device("cpu"), surface_points_per_facet=2)
        ideal = load_neighbourhood_scenario(hid, "ideal", torch.device("cpu"), scenario_path=built,
                                            surface_points_per_facet=2)
        rn = list(real.heliostat_field.heliostat_groups[0].names)
        idn = list(ideal.heliostat_field.heliostat_groups[0].names)
        if rn != idn:
            raise RuntimeError(f"{hid}: member mismatch real={rn} ideal={idn}")
        shutil.copy(built, dest)
        print(f"{hid}: installed, {len(rn)} members")

if __name__ == "__main__":
    main()
