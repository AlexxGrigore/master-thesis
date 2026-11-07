# Image-conditioned actuator correction network

Proposed architecture, grounded in the current `src/fine_error_learning/` interfaces. This document does not implement or change training. Dimensions below omit the leading measurement batch dimension B.

## Verified inputs and outputs

| Input | Size | Code source |
|---|---:|---|
| Measured flux | 256 × 256 | `data.py`, `HeliostatMeasurements.flux` |
| Optional cached warm-start flux | 256 × 256 | `data.py`, `predicted_flux` and paired-image loader |
| Incident-ray direction xyz | 3 | `data.py`, `raw_scalars`; the raw homogeneous tensor has 4 entries |
| Recorded motor positions | 2 | `data.py`, encoder ticks |
| Selected target center ENU | 3 | `data.py`, `raw_scalars` |
| Frozen calibration vector | 24 | `pipeline.py`, `N_PARAMS` and `PARAMETER_NAMES` |
| Nominal heliostat position ENU | 3 | `model.py`, model globals |
| Proposed output | 2 | Actuator initial-angle corrections, radians, inserted at indices 13 and 14 |

The scalar branch therefore has 3 + 2 + 3 + 24 + 3 = **35 inputs**. Target index is separately passed to the renderer to select scenario target geometry. The three target centers are represented by one selected 3D center per observation, not nine inputs. Preserve the incident-ray sign convention used by the parser.

The 24-vector is the pipeline's selected calibration representation, not every constant in ARTIST: rotation deviations 4; translations 9; initial angles 2; initial strokes 2; offsets 2; pivot radii 2; base-position deviations 3. Other actuator constants and surface/target geometry remain in the scenario.

## Proposed training architecture

```mermaid
flowchart TB
    subgraph INPUT[One calibration observation]
        IMG["Measured flux + cached baseline flux<br/>B × 2 × 256 × 256"]
        CTX["24 calibration values + 3 heliostat coordinates<br/>3 incident-ray components + 2 motor ticks + 3 target coordinates<br/>B × 35 · normalize by quantity"]
    end
    subgraph NN[Proposed shared correction network]
        CNN["Conv 2→8 · 128×128<br/>Conv 8→16 · 64×64<br/>Conv 16→32 · 32×32<br/>3×3 kernels · stride 2 · padding 1 · SiLU"]
        POOL["Pool to 4×4 → flatten 512<br/>Linear 512→64 + SiLU"]
        MLP["Linear 35→64 + SiLU<br/>Linear 64→32 + SiLU"]
        CAT["Concatenate image and context features<br/>B × 96"]
        HEAD["Linear 96→32 + SiLU<br/>Linear 32→2 · zero initialization<br/>Bounded tanh output"]
        DELTA["B × 2 corrections, radians<br/>Δ initial_angle_0 · Δ initial_angle_1"]
        IMG --> CNN --> POOL --> CAT
        CTX --> MLP --> CAT --> HEAD --> DELTA
    end
    INJECT["Insert into zero 24-vector at indices 13:15<br/>θ corrected = θ frozen + Δθ"]
    RENDER["Existing ARTIST forward model<br/>Recorded motor ticks → orientation → ray tracing<br/>Selected target geometry + incident rays + scenario surface"]
    PRED["Corrected flux: B × 256 × 256<br/>Existing predicted-flux preprocessing"]
    LOSS["Projection loss OR centroid loss<br/>against the measured observation<br/>+ small normalized correction penalty"]
    DELTA --> INJECT --> RENDER --> PRED --> LOSS
    IMG -. measured channel only .-> LOSS
    LOSS -. backpropagate through renderer; update NN weights .-> HEAD
    classDef learned fill:#e8efff,stroke:#5476bc,color:#172a4d
    classDef physics fill:#e5f5ee,stroke:#40896b,color:#173d2d
    classDef objective fill:#fff1d9,stroke:#b78734,color:#553b12
    class CNN,POOL,MLP,CAT,HEAD,DELTA learned
    class INJECT,RENDER,PRED physics
    class LOSS objective
```

The proposed network has **45,730 trainable parameters**, using biases in all convolutional and linear layers. With the measured image alone, use one input channel; that variant has 45,658 parameters. Paired images are recommended here to make the current mismatch explicit, but are not required by the user's concept.

The output choice follows the existing query decoder: initial-angle corrections at `theta[13:15]`, in radians. These are not the actuator length offsets at `theta[17:19]` and are not encoder-tick command increments. The existing query bound is 3 mrad; reuse it as an initial experimental bound, not as a validated optimum. Initialize the final linear layer to zero.

## How training works

1. Load frozen Stage-1 calibration and the observed command, incident rays, selected target, and flux image. Obtain a cached baseline rendering under that calibration.
2. Normalize inputs and predict two angle corrections. Build the 24-D delta functionally so its gradient remains connected to the network.
3. Add it to the frozen calibration and call `pipeline.predict_flux` for the same observation. Keep recorded motor ticks fixed.
4. Compare the corrected rendering to the measurement. Projection loss takes full images and internally pools to 16, 32, and 64 pixels. Centroid loss uses the measured focal spot, stored as a homogeneous ENU point of length 4.
5. Backpropagate through ARTIST into the network. Base calibration is frozen, but the corrected rendering must retain autograd.

Each observation gets its own correction. The existing `predict_flux` accepts one 24-vector per invocation, so different corrections require per-observation calls, as the existing query-training loop already does; the diagram's B is a conceptual batch, not an existing vectorized renderer API.

## Existing implementation versus proposal

- Current config defaults to `ARCHITECTURE = "deepsets6"`, `QUERY_DECODER = False`, `PAIRED_IMAGES = False`. It uses measurement sets (K=50), six flux moments and scalar features, with five active static outputs `(0,1,3,13,14)` embedded in a 24-vector.
- The optional transformer uses a CNN producing 64 image features and eight measurement scalars. Its existing CNN pools to 1×1. The proposed 4×4 pooling preserves more explicit spatial layout and is a design change.
- The optional query decoder already predicts two bounded initial-angle corrections at 13:15, but adds them to a static residual. It is not the simple per-image network above.
- The scalar-feature implementation is eight-dimensional; a `build_model_tokens` docstring saying five is stale. Several module summaries describe older configurations; the executable code and current config determine the dimensions above.
- The FEL forward renderer currently sets `blocking_active=False`. Image mismatches caused by blocking may therefore be absorbed into an effective angle correction; this architecture does not resolve that modeling issue.

This is an image-conditioned update: its inference requires a measured flux image. Matching that input image demonstrates observation fitting. To claim transferable calibration, infer updates from support observations and test on separate observations without feeding their measured images to the network.

## Source locations

- `src/fine_error_learning/data.py`: `N_SCALARS`, `HeliostatMeasurements`, `raw_scalars`, paired-cache loading.
- `src/fine_error_learning/pipeline.py`: `N_PARAMS`, `PARAMETER_NAMES`, `apply_parameter_vector`, `predict_flux`.
- `src/fine_error_learning/model.py`: `FluxCNN`, `FelTransformerModel.forward_queries`, `FelDeepSets6Model`.
- `src/fine_error_learning/config.py`: active architecture, output indices, image pairing, projection scales, query bound.
- `../ARTIST/artist/util/indices.py`: `bitmap_resolution = 256`.
