# Blocking-aware heliostat calibration

**Paper:** link coming soon.

Code for calibrating the kinematics of a heliostat from calibration photos when neighbouring
heliostats partly block the reflected light. It builds on
[ARTIST](https://github.com/ARTIST-Association/ARTIST) (differentiable ray tracer) and the
[PAINT](https://github.com/ARTIST-Association/PAINT) calibration database. The pipeline

1. downloads PAINT data and builds a scenario of each heliostat with its possible blockers,
2. screens which neighbours can block it and how much of its light they can remove,
3. calibrates the kinematics in two stages on real or simulated photos,
4. models blocking per photo (detection score and fitted neighbour tilts) and feeds it into the
   calibration.

## Where things are

| Step | Code |
|---|---|
| Download PAINT data | [`src/data/download.py`](src/data/download.py) |
| Scenario with a heliostat and its blockers | [`src/blocking_study/build_neighbourhood_scenario.py`](src/blocking_study/build_neighbourhood_scenario.py) |
| Which neighbours block, and by how much | [`src/blocking_study/screen_field.py`](src/blocking_study/screen_field.py) |
| Exact blocking of a photo, blocked share | [`src/blocking_study/world.py`](src/blocking_study/world.py), [`brute_blocking.py`](src/blocking_study/brute_blocking.py), [`blocking_utils.py`](src/blocking_study/blocking_utils.py) |
| Detection score and neighbour tilt fit | [`src/blocking_study/score.py`](src/blocking_study/score.py) |
| Sun width per photo | [`src/real/sun_curves.py`](src/real/sun_curves.py), [`src/data/sun_windows.py`](src/data/sun_windows.py), [`src/simulated/sun_combine.py`](src/simulated/sun_combine.py) |
| Simulated datasets | [`src/simulated/generate.py`](src/simulated/generate.py) |
| Geometric initialisation | [`src/calibration/geometric_init.py`](src/calibration/geometric_init.py) |
| Two-stage calibration | [`src/calibration/train.py`](src/calibration/train.py), defaults in [`defaults.py`](src/calibration/defaults.py) |
| Losses | forward aim, [`loss_functions_ext.py`](src/artist_extensions/loss_functions_ext.py); centroid, ARTIST's focal-spot loss inside `train.py`; [`projection_loss.py`](src/artist_extensions/projection_loss.py); [`contour_loss.py`](src/artist_extensions/contour_loss.py) |
| Entry points | [`run_calibration.py`](src/run_calibration.py) (real photos, blocking off or neighbours flat), [`run_real.py`](src/run_real.py) (real photos, fitted tilts), [`run_simulated.py`](src/run_simulated.py) (simulated photos, all arms) |

Stage 1 fits the kinematic parameters with the forward-aim loss (no ray tracing) from the
geometric initialisation. Stage 2 refines them on the photos with the centroid, projection or
upper-contour loss (`STAGE2_LOSS` in `defaults.py`).

## Setup

```bash
conda env create -f environment.yml
conda activate blocking-calibration
```

This installs torch 2.5.1 and ARTIST and PAINT at the commits used for the paper. For a GPU
cluster, build the container with `apptainer build blocking-calibration.sif container/apptainer.def`
(see [`docs/cluster.md`](docs/cluster.md)).

Paths come from [`src/config.py`](src/config.py): data in `datasets/`, scenarios in `scenarios/`,
results in `outputs/`, each overridable with `THESIS_DATA_ROOT`, `THESIS_SCENARIO_ROOT` and
`THESIS_OUTPUT_ROOT`. All commands run from `src/`.

## Reproduce

```bash
cd src

# 1. data: the 50/20/20 benchmark, kinematic properties, tower geometry, mirror surfaces
python -m data.download benchmark
python -m data.download properties
python -m data.download tower
python -m data.download deflectometry --benchmark

# 2. scenarios, and the screen of who can block whom
python -m data.heliostats --write slurm/heliostats.txt
python -m blocking_study.build_neighbourhood_scenario BA72
python -m blocking_study.screen_field BA72 --points 100 --rays 10

# 3. real photos: calibration without blocking, then with neighbours flat
python run_calibration.py BA72 --mode no_blocking --sun default
python run_calibration.py BA72 --mode flat_neighbours --sun default
#    The paper traces every photo at the sun width of its 30-minute window; that needs the
#    sun-width curves of all photos of the field first (long, cluster-sized):
python -m data.sun_windows
python -m real.sun_curves curves BA72 AM38 ...     # one json per heliostat
python -m real.sun_curves combine                  # shared width per window
python run_calibration.py BA72 --mode no_blocking --sun window

# 4. real photos with fitted neighbour tilts
python run_real.py BA72

# 5. simulated photos with known truth: datasets and curves, shared sun widths, fits and arms
python run_simulated.py BA72 --pass 1
python -m simulated.sun_combine                    # across all heliostats of the study
python run_simulated.py BA72 --pass 2
#    one heliostat alone: python run_simulated.py BA72 --combine-self
```

Add `--smoke-test` to any entry point for a run with a few epochs and small ray counts, to check
the setup. Each run writes `run_meta.json` with the test errors before training, after Stage 1 and
after Stage 2; real data is judged by the direction error, simulated data by the true direction
error.

The calibration of the whole field runs as SLURM job arrays, one task per heliostat
([`src/slurm/`](src/slurm/)).

## Tests

```bash
pytest                      # everything; tests that need data skip themselves
pytest -m "not slow"        # skip the short end-to-end calibrations
```

| File | Checks |
|---|---|
| `tests/test_environment.py` | Python and torch versions, ARTIST and PAINT import, every pipeline module imports |
| `tests/test_config.py` | path roots and environment variables, defaults, blocker-screen thresholds |
| `tests/test_data_layout.py` | the downloaded data: 50/20/20 split, calibration items, properties, tower file |
| `tests/test_calibration_smoke.py` | a short calibration of BA72 with each Stage 2 loss and with neighbours flat: files written, errors finite, Stage 1 beats the uncalibrated model |
| `tests/test_projection_loss.py`, `tests/test_contour_audit.py` | the projection and contour losses |

After setting up, `pytest` is the quickest way to see whether the environment, the data and the
calibration all work.

## License

MIT, see [LICENSE](LICENSE).
