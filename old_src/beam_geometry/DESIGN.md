# beam_geometry: where does the beam land, and how far is it from the centroid?

A small, self-contained module that reproduces the computation behind Fig. 3 of the
paper (the offset of the ideal heliostat) and explains it step by step. It is meant to
be read and run by someone who wants to check how the miss on the target is computed.
It does not train anything.

## The question

For one calibration photo we know the recorded motor positions, the sun direction and
the measured centroid `c` on the target. If we trust the motor positions and the ideal
heliostat (the PAINT kinematics, all deviation parameters zero), where does the beam
land, and how far is that point `p` from `c`?

## The computation, step by step

All vectors are in the ENU frame of the scenario (east, north, up), in metres. All
directions are unit vectors. Angles are in rad internally and reported in mrad.

**Inputs per photo**

| Symbol | Meaning | Source |
|---|---|---|
| `o` | heliostat position (origin of both beams) | scenario (PAINT `heliostat_position`) |
| `m` | recorded motor positions (2 axes, steps) | PAINT `calibration_properties.json` |
| `d` | incoming sun ray direction (sun to heliostat) | PAINT `calibration_properties.json` |
| `c` | measured centroid on the target (UTIS) | PAINT `calibration_properties.json` |
| `n_T` | normal of the target plane, `(0, 1, 0)` for the Jülich targets | PAINT tower measurements |

**Step 1: mirror normal A, from the recorded motor positions (forward kinematics)**

`n_A = R(m; θ0) · (0, -1, 0)`, where `R` is ARTIST's rigid-body forward kinematics and
`θ0` the ideal parameters.

**Step 2: mirror normal B, the one that would aim at the centroid (inverse kinematics)**

Compute the motor positions `m_B` that aim the beam at `c` with ARTIST's inverse
kinematics, then put them through the forward kinematics again: `n_B = R(m_B; θ0) · (0, -1, 0)`.

ARTIST does this in `KinematicsRigidBody.incident_ray_directions_to_orientations`
(`ARTIST/artist/field/kinematics_rigid_body.py:540`). Starting from motor positions 0,
it repeats up to 4 times: forward kinematics gives the current mirror centre; the
desired normal is the bisector of the direction to the sun and the direction from that
mirror centre to `c`; the private method `_compute_motor_positions_from_normal`
(`:326`) turns this normal into joint angles and then motor positions. It iterates
because the mirror centre moves slightly when the mirror turns. The result is stored in
`kinematics.active_motor_positions`.

Cross-check: by the law of reflection, `n_B` must equal the bisector
`(s + u_c) / |s + u_c|`, with `s = -d` the direction to the sun and
`u_c = (c - o) / |c - o|`. The demo prints the angle between the two; it should be
close to zero. Since ARTIST builds the same bisector internally, this checks the
round trip of inverse and forward kinematics, not the reflection law itself.

**Step 3: the two reflection axes (law of reflection)**

`r_A = d - 2 (d · n_A) n_A` (where the beam goes with the recorded motors)
`r_B = d - 2 (d · n_B) n_B` (should point exactly at `c`, so `r_B ≈ u_c`)

**Step 4: the angle between the beams**

`α = arccos(r_A · r_B)`. As a side output, the angle between `n_A` and `n_B` should be
about `α / 2` (between `α / 2` and `α / (2 cos θ_i)`, with `θ_i` the incidence angle).

**Step 5: the triangle o, c, p and the law of sines**

- Side `L = |c - o|`, the length of beam B.
- Angle at `o`: `α`.
- Angle at `c`: `γ = 180° - θ`, where `θ` is the angle between beam B (continued
  past `c`) and the target surface, in the plane of the two beams. `θ` follows from
  `r_B`, `r_A` and `n_T`.
- Angle at `p`: `180° - α - γ`.

Law of sines, `L / sin(α + γ) = |op| / sin γ = |pc| / sin α`:

- length of beam A: `|op| = L · sin γ / sin(α + γ)`
- distance from c to p: `Δ = |pc| = |op| · sin α / sin γ = L · sin α / sin(α + γ)`

**Step 6: cross-check with the direct intersection**

Extend beam A to the target plane:
`t = ((c - o) · n_T) / (r_A · n_T)`, `p = o + t · r_A`, `Δ = |p - c|`.
`t` must equal `|op|` from step 5, and both `Δ` must agree. Also report the miss split
into its east and up parts on the target, `p - c`.

**Step 7 (reference only): the approximation used in Fig. 3**

`Δ ≈ L · tan α`, i.e. the law of sines with `γ = 90°` (target perpendicular to beam B).
The demo prints it next to the exact value, so the difference is visible.

## Files

```
src/beam_geometry/
├── DESIGN.md          this file
├── geometry.py        pure math on tensors, no ARTIST, no files
├── heliostat.py       thin wrappers around ARTIST (load model, forward/inverse kinematics)
├── demo.py            runs steps 1-7 for one heliostat and prints a table
└── test_geometry.py   pytest checks of the math on toy examples
```

### `geometry.py` (pure functions, NumPy-style docstrings, no ARTIST import)

| Function | Returns |
|---|---|
| `reflect(d, n)` | `d - 2 (d · n) n`, normalised |
| `bisector_normal(o, sun_dir, c)` | the normal that reflects the sun onto `c` |
| `angle_between(a, b)` | angle in rad, computed with `atan2(|a × b|, a · b)` for small angles |
| `triangle_at_target(o, c, r_A, r_B, n_T)` | `L`, `α`, `γ`, `|op|`, `Δ` from the law of sines |
| `intersect_plane(o, r, point, normal)` | `t` and `p` of the beam-plane intersection |
| `miss_on_target(p, c)` | `Δ` and its east / up parts |

All functions work on single vectors `[3]` and on batches `[N, 3]`.

### `heliostat.py` (the only file that imports ARTIST)

| Function | Does |
|---|---|
| `load_ideal_heliostat(heliostat_id)` | loads the single-heliostat scenario (`scenarios/one_heliostat_scenarios/<ID>/scenario.h5`), all deviations zero |
| `load_photos(heliostat_id, split="train")` | motor positions, sun directions and UTIS centroids of the balanced 100/50/50 split, as tensors |
| `normal_from_motors(kinematics, m)` | step 1 / end of step 2, same convention as `train.py:_concentrator_normal_from_motors` |
| `motors_from_aim(kinematics, d, c)` | step 2: calls ARTIST's public `incident_ray_directions_to_orientations(d, c)` and returns `kinematics.active_motor_positions` |
| `target_normal(scenario, target_index)` | `n_T` of the photo's target |

Point to settle when writing it: `train.py` uses `_compute_orientations_from_motor_positions`
(without `initial_orientation_offsets`), while ARTIST's public
`motor_positions_to_orientations` multiplies by them. Use the same convention as
`train.py`, so the numbers match Fig. 3, and say so in the docstring.

### `demo.py`

```
python src/beam_geometry/demo.py AY39            # one heliostat, all training photos
python src/beam_geometry/demo.py AY39 --photo 0  # one photo, every intermediate value
```

Prints per heliostat the median over the photos of: `α` [mrad], angle between the
normals [mrad], `L` [m], `γ` [deg], `|op|` [m], `Δ` from the law of sines [m], `Δ` from
the intersection [m], `L · tan α` [m], and the check `angle(n_B, bisector)` [mrad].
With `--photo`, prints every step of the computation for that photo.
Expected: AY37 ≈ 10 mrad / 1.7 m, AY36 ≈ 61 mrad / 10 m, AY39 ≈ 233 mrad / 39 m.

### `test_geometry.py`

Toy examples with known answers, no data needed:

1. `reflect`: a mirror tilted by `δ` turns the beam by `2δ` (in the plane of incidence).
2. `bisector_normal`: reflecting the sun on it points exactly at `c`.
3. Target perpendicular to beam B: `Δ = L · tan α`.
4. Tilted target: law of sines and plane intersection give the same `Δ` and `|op| = t`.
5. `α = 0` gives `Δ = 0`.

## Out of scope

Ray tracing of the spot, calibration (stages 1 and 2), blocking. The module only
looks at the reflection axes of the ideal heliostat.
