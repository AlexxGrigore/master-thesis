# src - code that runs locally and on DAIC

The same code runs on the laptop and on the TU Delft DAIC cluster. Nothing in `src/`
hard-codes an absolute path or checks a `--daic` flag; `config.py` decides where files
are. Cluster access (VPN, SSH, keychain, autossh) is described in `../DAIC.md`; parts of
that file about the old FEL experiments are outdated.

## Layout

| Folder / file | Role |
|---|---|
| `config.py` | Single source of paths. Detects the cluster (the umbrella share exists) or `THESIS_ENV=local\|daic`. Sets `DATA_ROOT`, `OUTPUT_ROOT`, benchmark, scenario paths, `output_dir(...)`. |
| `run_calibration.py` | Unit of the large-scale runs: calibrate ONE heliostat on real data. `--mode no_blocking` (Run A) or `--mode flat_neighbours` (Run B). Writes `run_meta.json`. |
| `calibration/` | `train.py` (two-stage loop: Stage 1 forward-aim, Stage 2 ray-traced centroid loss; early stopping; per-epoch `epoch_log.csv`) and `defaults.py`. |
| `blocking_study/` | Blocking tools: `world.py` (photo world, blocked share), `screen_field.py` (which neighbours can block, how much), `blockers.py`, `brute_blocking.py` (exact blocking, use instead of ARTIST's buggy LBVH filter), `build_neighbourhood_scenario.py`. |
| `data/heliostats.py` | The study set: benchmark and deflectometry minus exclusions (372). `--write slurm/heliostats.txt`. |
| `artist_extensions/` | Subclasses and losses that extend ARTIST. ARTIST and PAINT themselves are never edited. |
| `utils/` | Evaluation, checkpointing, plotting, flux preprocessing, synthetic data helpers. |
| `slurm/` | `calibrate_array.sh`, `screen_array.sh`, and `heliostats.txt` (one id per line). |

Older code lives in `../old_src/` and `../old_experiments/` (reference only).

## Rules for code that runs on DAIC

1. **One task = one heliostat.** Scripts take a heliostat id and write all results under
   `OUTPUT_ROOT/<experiment>/<mode>/<id>/`. Arrays run one task per line of `slurm/heliostats.txt`
   (array index = line number - 1).
2. **Restartable.** A finished task leaves `run_meta.json` (or `<id>.json`) and is skipped on a
   rerun, so a failed or timed-out array is fixed by resubmitting the missing indices.
3. **All paths from `config.py`.** Test locally first (`--smoke-test`, 1-2 heliostats), then submit.
4. **Log what is needed to size the next run:** wall time per stage, stopped epoch, train/val loss
   per epoch, final test evaluation (`run_meta.json`, `epoch_log.csv`).
5. **Metric:** direction error, median over the test photos of one heliostat (real data); true
   direction for simulated data. Centroid error is not reported.
6. **Never start jobs without the user's go.** Propose setup and runtime first.

## What we know about DAIC

- **Image:** every job runs inside `artist-local.sif` (python 3.10, torch 2.5.1+cu124) via
  `apptainer exec --nv --bind /tudelft.net:/tudelft.net`. ARTIST and PAINT are copied into the
  image at build time, so the clones must match the laptop commits (ARTIST `d41f94f` with the local
  `artist/io/__init__.py` lazy-import patch, PAINT `5c6d78d`). Do not upgrade them.
- **Code deployment:** `rsync` this repo to `/home/nfs/agrigore/projects/githubProjects/master-thesis-blocking`
  (no git pull on the cluster; its git is too old for `-C` and `stash push`).
- **Storage:** home (`/home/nfs/agrigore`) is small, keep only code and logs there. Data, outputs and
  the image live on `/tudelft.net/staff-umbrella/StudentsCVlab/agrigore/` (`datasets/paint`, `outputs`).
  Scenarios are under `<repo>/scenarios/neighbourhoods/<id>/`.
- **Benchmark:** `benchmark_split-balanced_train-50_validation-20`, 50/20/20 per heliostat.
- **Queue:** partition `general`, QOS `short` (limit 4 h); longer needs `--qos=medium`. GPU
  `gpu:a40:1`, but any GPU is fine. In practice only about 12 of our tasks ran at once, set by
  free GPUs, not by the `%30` throttle. Estimates from `squeue --start` are poor.
- **Resources (measured, 100x100 points, 10 rays):** peak memory about 1.7 GB; the job is GPU-bound
  and uses well under 1 CPU. Request `--cpus-per-task=2 --mem=4G` (CPUs come in pairs). Set the time
  limit to about 1.25x the measured time. DAIC mails a daily usage report and complains about slack.
- **Timings:** Run A (blocking off) median 4.1 min per heliostat (max 16); Run B (flat neighbours)
  median 11.5 min (max 54, because the blocking filter makes Stage 2 about 3x slower per epoch);
  blocking screen about 4 min. A few hard heliostats (AC25, AC33, AE26, AW41 and others) need 20-60 min,
  so resubmit timeouts with a longer limit instead of raising the limit for everyone.
- **Gotchas:** the job-array index shifts if `heliostats.txt` changes, so never edit it while tasks are
  pending. The connection needs the VPN; autossh dies with it and must be restarted (see `../DAIC.md`).
  `rsync` to the umbrella share prints permission errors (use `--no-perms`; exit code 23 is harmless).

## Submitting (from the repo root on the login node)

```bash
# Run A: blocking off (writes the Stage 1 checkpoint Run B starts from)
sbatch --time=00:10:00 --cpus-per-task=2 --mem=4G \
  --export=ALL,MODE=no_blocking,STAGE1_EPOCHS=500,STAGE2_EPOCHS=500 \
  --array=0-371%30 src/slurm/calibrate_array.sh

# Run B: blocking on, all neighbours flat (needs Run A's checkpoints)
sbatch --time=00:20:00 --cpus-per-task=2 --mem=4G \
  --export=ALL,MODE=flat_neighbours,STAGE1_EPOCHS=500,STAGE2_EPOCHS=500 \
  --array=0-371%30 src/slurm/calibrate_array.sh

# Blocking screen of the field
sbatch --array=0-371%30 src/slurm/screen_array.sh

# Redo only some tasks (timeouts), longer limit
sbatch --time=01:00:00 --export=ALL,MODE=flat_neighbours,STAGE1_EPOCHS=500,STAGE2_EPOCHS=500 \
  --array=4,40,48,80 src/slurm/calibrate_array.sh
```

## Simulated blocking study (`run_simulated.py`)

One process per heliostat, several per GPU (`slurm/run_pack.py`). The sun width is shared by every
photo of a 30-minute window, across heliostats, so the study runs in two passes with one field-wide
step between them:

| Step | What | Code |
|---|---|---|
| Window table (once, on the laptop) | photo -> 30-minute window; simulated true sun 3-4 mrad per window, drifting 0.1 mrad per 10 min | `python -m data.sun_windows` -> `DATA_ROOT/sun_windows.json` (copy to DAIC) |
| Pass 1, per heliostat | datasets clean, p10..p90 (reachable shares), worst; sun curve (2.4/3.4/4.4 mrad) of every distinct photo | `run_simulated.py <id> --pass 1` |
| Combine, once | one shared width per window (and per photo source clean/rand/worst) | `python -m simulated.sun_combine` |
| Pass 2, per heliostat | score + tilt fit of every distinct photo with its window width; clean reference + 5 arms per dataset | `run_simulated.py <id> --pass 2` |

Arms: `off`, `flat`, `remove`, `detect_model`, `model_all` (see the script docstring). Detection
flag limit = 99th percentile of the heliostat's clean scores. Shared code: `simulated/generate.py`
(truth world, datasets), `blocking_study/score.py` (sun curve, shared width, score and tilt fit),
`run_calibration.calibrate()` (same calibration as real Runs A/B). Headline metric: true direction.

Local checks: `python -m simulated.port_check` (new fit vs the old BA72 fits),
`python -m simulated.curve_check` (is the sun curve straight; far spots running off the plate),
`python run_simulated.py BA72 --smoke-test --combine-self`.

DAIC: `slurm/simulated_timing.sh` (timing test, 1 and 6 heliostats), then
`slurm/simulated_tasks.py` + `slurm/simulated_pack.sh` (passes and combine, chained with
`--dependency`).

## Local check before submitting

```bash
cd src
python data/heliostats.py --check
python run_calibration.py BA72 --mode no_blocking --smoke-test
python run_calibration.py BA72 --mode flat_neighbours --smoke-test
python -m blocking_study.screen_field BA72 --out /tmp/screen_check
```

## Adding a new experiment

Add a folder under `src/` with one entry script that takes a heliostat id, reads paths from
`config.py`, and writes its results to `output_dir(<experiment>, ...)`. Add a small array script in
`slurm/` that copies the pattern of `screen_array.sh` (read the id from `heliostats.txt`, skip if done).
Test locally on 1-2 heliostats, time one run on DAIC, then size the array limit at 1.25x that time.
