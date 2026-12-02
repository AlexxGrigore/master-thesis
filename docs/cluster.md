# Running on a GPU cluster

The scripts in [`src/slurm/`](../src/slurm/) run the field-wide experiments as SLURM job arrays
in an Apptainer container. Each array task handles one heliostat and leaves a result file, so a
finished task is skipped when the array is submitted again.

## Container

```bash
apptainer build blocking-calibration.sif container/apptainer.def
```

The recipe installs torch 2.5.1 with CUDA 12.4 and ARTIST and PAINT at the commits used for the
paper. Export the image path for the job scripts:

```bash
export SIF=/path/to/blocking-calibration.sif
```

## Storage

Keep code and logs in the home directory and put data and results on a larger disk:

```bash
export THESIS_DATA_ROOT=/path/to/large/disk/datasets
export THESIS_OUTPUT_ROOT=/path/to/large/disk/outputs
export THESIS_SCENARIO_ROOT=/path/to/large/disk/scenarios   # optional
export BIND=/path/to/large/disk                              # directory the container must see
```

Submit with `sbatch --export=ALL ...` so the job sees these variables.

## Jobs

Run from the repository root. `slurm/heliostats.txt` lists one heliostat per line; array index
`i` is line `i + 1`. Do not edit the file while tasks are pending.

```bash
(cd src && python -m data.heliostats --write slurm/heliostats.txt)

# blocking screen of every heliostat (100 x 100 surface points, 10 rays)
sbatch --array=0-371%30 src/slurm/screen_array.sh

# real photos: Run A (blocking off), then Run B (neighbours flat) from Run A's Stage 1
A=$(sbatch --parsable --export=ALL,MODE=no_blocking --array=0-371%20 src/slurm/calibrate_array.sh)
sbatch --export=ALL,MODE=flat_neighbours --array=0-371%20 --dependency=aftercorr:$A src/slurm/calibrate_array.sh

# simulated datasets of the heliostats that can be blocked
(cd src && python -m data.heliostats --blockable --write slurm/blockable.txt)
sbatch --array=0-25 src/slurm/simulated_generate.sh
```

Settings go through environment variables: `STAGE1_EPOCHS`, `STAGE2_EPOCHS`, `SUN` (`window` or
`default`) for the calibration; `POINTS`, `RAYS`, `SUN_MRAD`, `RULE` (`flat` or `receiver`) for
the screen. Tune `--time`, `--mem` and `--gres` in the script headers to your cluster.

Measured on one A40 GPU with 100 x 100 surface points and 10 rays: Run A takes a median of 4 min
per heliostat, Run B 12 min (the blocking filter makes Stage 2 about three times slower per
epoch), the screen about 4 min. A few heliostats need up to an hour; resubmit those with a longer
limit instead of raising it for the whole array.
