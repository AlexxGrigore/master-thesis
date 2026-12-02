# Shared image-conditioned actuator correction: 64 × 50

This isolated experiment trains one small network across 64 heliostats. A measured flux image, its frozen Stage-1 rendering, and 35 physical scalars produce two actuator **initial-angle** corrections in radians. Corrections are inserted at indices 13:15 of the existing 24-value calibration vector. The recorded motor commands are held fixed.

The existing fine_error_learning defaults and upstream ARTIST/PAINT are unchanged.

## Dataset and selected heliostats

See [COHORT_REPORT.md](COHORT_REPORT.md), [cohort_field.png](cohort_field.png), [train_64.txt](train_64.txt), and the machine-readable [cohort.json](cohort.json).

Selection starts from the 1,277-heliostat Stage-1 overview. It requires the ideal scenario, checkpoint, exactly 50 training observations, and complete local benchmark file pairs. Known faults AC33/AW36 are excluded. A deterministic farthest-point traversal gives broad East/North coverage. `--verify-renderer` checks all candidate training images at 25×25 surface points and ten rays before accepting a candidate. The established available held-out identities are reserved first. Training-only baseline rendering failures are recorded in `training_exclusions.json`; no held-out error ranking is used. The selection emphasizes field extent, not the field's original sampling density; report this pilot as a selected cohort, not an unbiased field average.

The live PAINT loader is authoritative for quality filtering. Training/cache preparation fails if any selected heliostat has fewer than 50 valid training samples. The full-field overview uses ideal surfaces, so this experiment does too. It may learn effective corrections for surface/model mismatch; it does not establish recovery of true mechanical geometry. The current reused renderer disables blocking.

Split convention is inherited from FEL: benchmark train → training, benchmark test → validation/model selection, benchmark validation → final test. Do not swap these again. Stage-1 checkpoint selection has already used validation; evaluations are conditional on those frozen checkpoints. The previously studied field overview also means this is not a pristine prospective test set.

## Architecture

- Paired image input: `[B,2,256,256]`, pooled to 64×64 for the CNN only.
- CNN: channels 2→8→16→16, 3×3 kernels, stride 2, padding 1, SiLU; pool to 4×4; flatten 256→32.
- Context: `[theta(24), heliostat ENU(3), incident xyz(3), motor ticks(2), target center ENU(3)]`, standardized using training observations only; MLP 35→32→16.
- Fusion: concatenate 48 features; MLP 48→16→2; zero-initialized output; `3 mrad × tanh`.
- 14,362 trainable parameters. No ID embedding; heliostat differences enter through geometry and calibration.
- Two outputs update only initial-angle entries 13 and 14. Length offsets at 17 and 18 are unchanged.

The two channels make this an **image-conditioned measurement correction**, not prediction at future sun positions without a measurement. Supplying a held-out image at inference is valid for that task, but a lower error on that image is not evidence of image-free forecasting or transferable parameter recovery.

## Commands

Run from `master-thesis/src` in `thesisenv` locally or the existing ARTIST container on DAIC:

```bash
# Regenerate the selection and its map (uses local overview/data/scenarios).
python -m image_actuator_learning.prepare --verify-renderer

# Cheap live parser/ray-tracer audit of all 3,200 selected training images.
python -m image_actuator_learning.audit

# Two-observation CPU smoke: real data + ARTIST + backward for BOTH losses.
python -m image_actuator_learning.main smoke \
  --output ../outputs/image_actuator_learning/smoke --device cpu

# Production-resolution baseline cache; no NN training.
python -m image_actuator_learning.main cache \
  --output ../outputs/image_actuator_learning/cache_setup --device cuda

# Separate paired loss runs; both use the same cached baseline images.
python -m image_actuator_learning.main train --loss projection \
  --output ../outputs/image_actuator_learning/projection_seed7 --device cuda
python -m image_actuator_learning.main train --loss centroid \
  --output ../outputs/image_actuator_learning/centroid_seed7 --device cuda

# Full final evaluation on the selected heliostats' final measurement split.
python -m image_actuator_learning.main evaluate --split test \
  --checkpoint ../outputs/image_actuator_learning/projection_seed7/best.pt \
  --output ../outputs/image_actuator_learning/projection_seed7/test --device cuda
```

Use `--root /path/to/master-thesis` if needed. The layout under that root must contain the same benchmark, Stage-1 output and ideal scenarios. `--cache` selects a shared cache directory. Existing incompatible caches are rejected; use a new directory if geometry/render settings change. `--reserved-heliostats` on evaluate tests the reserved identities, still conditioned on their measured images. These identities have not yet been audited at production ray settings.

An optional SLURM launcher is in `src/sbatch_files/run_image_actuator64.sh`. It requires `THESIS_REPO` and `ARTIST_SIF` environment variables; no cluster job is submitted automatically.

## Budget and validation

Defaults live in `config.py`: 30 epochs, four observations per heliostat per epoch, 25×25 surface points per facet, ten rays per point, Adam 1e-3, gradient clipping at 1.0. Training rotates shuffled queues so all 50 observations are visited before repetition. There are 256 gradient-bearing rendered observations per epoch. Validation uses all 20 observations per heliostat (another 1,280 renders); full evaluate uses all 20 final-split observations. The loader requires exactly 20 valid validation/test observations per heliostat.

The baseline cache uses all 50 training and all retained validation observations. It may occupy a few GB because it stores measured and baseline float images. Only one heliostat state and its measurements are loaded for each training unit, avoiding retaining all GPU scenarios. State loading is intentionally simple and may be an I/O bottleneck; profile before optimizing it. The cached baseline uses a fixed seed; training also uses a fixed ray seed for reproducibility. Additional-ray evaluation is a subsequent robustness check.

Loss options:

- `projection`: **pure** cumulative projections, directions E/U/two diagonals, scales 16/32/64, weights 0.5/0.3/0.2, smooth-L1 delta 0.02; no pixel mixture.
- `centroid`: squared target-plane centroid error converted to approximate mrad² using heliostat-to-selected-target-center distance.
- Both add `0.01 × mean((angle / bound)^2)` initially. Their data terms have different units, so equal numeric regularization is not a matched-strength comparison. Tune this coefficient on validation with equal budgets before making a final superiority claim.

`best.pt` is selected using the same validation centroid metric for both losses; `last.pt`, the run manifest, and epoch history are retained. Evaluation reports baseline/corrected per-observation centroid errors and angle corrections. Nonfinite/empty images fail visibly instead of being silently removed. Do not interpret improvement on input measurements as true parameter recovery.

## Verification

`tests/test_image_actuator_learning.py` checks exact zero initialization, bounded output, exclusive updates of indices 13:15, and gradient connectivity to both image and context branches. The live smoke additionally checks finite nonzero ARTIST-to-network gradients for centroid and projection objectives. A low-ray smoke does not measure scientific performance or production runtime.
