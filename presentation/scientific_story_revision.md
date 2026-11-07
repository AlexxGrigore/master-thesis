# Revised thesis story: real-data extension of image-based heliostat calibration

Prepared 17 September 2026 after the thesis-scope clarification. This document supersedes the recommended framing and presentation outline in `scientific_story_analysis.md`. The earlier document remains useful as an experiment inventory and evidence audit. Fine error learning is historical exploratory work and is outside the main presentation.

## Central framing

**Working title:** Evaluating Image-Based Heliostat Calibration on Real Flux Measurements

**More specific option:** Flux-Image Losses for Heliostat Calibration: From Synthetic Occlusion to Real Measurements

**Research question:** Does an image-based calibration loss, developed and validated on synthetic flux images, improve heliostat calibration on real PAINT measurements compared with a centroid-based loss? How do physically modeled blocking, mirror-surface mismatch, and image processing affect that comparison?

The thesis is a continuation and critical external test of Tristan Wortberg's 2025 thesis, *Image Based Heliostat-Calibration in Solar Tower Power Plants with Differentiable Kinematics and Artificial Intelligence*. Its core method and hypothesis already exist. The prospective contribution is evaluating and adapting them under real-data conditions, explaining any performance gap, and establishing when an image-based objective helps.

**Provisional contribution statement:**

> This thesis adapts an upper-contour image loss for calibration with measured PAINT flux images and recorded motor positions. It compares that loss with centroid-based calibration under matched training conditions, uses controlled ray-traced blocking experiments to test the proposed robustness mechanism, and identifies which assumptions from synthetic validation transfer to real measurements.

This statement should be narrowed or strengthened after the final experiments. There is currently no evidence for saying that the image-based loss is generally better on real data.

## The precise relationship to Tristan's work

Wortberg implemented an image-based upper-contour objective and reported strong performance on synthetic scenarios with partial occlusion. The synthetic blocking and shading came from a vertically attenuating flux image augmentation. A simplified two-dimensional geometric model estimated an occlusion factor; the augmentation then changed normalized image intensities. The synthetic scenario varied factor and frequency of affected samples. The thesis calls for ray-tracing that accounts for heliostat-to-heliostat blocking and shading, followed by evaluation on measured flux data. See Sections 4.1, 5.1, 7.1 and 7.2 of [the thesis PDF](https://elib.dlr.de/218951/1/Master_Thesis___Tristan_Wortberg.pdf).

This is more accurate than saying Tristan had no blocking functionality at all. He modeled it through image augmentation and simplified geometry. He did **not** simulate blocking through intersections of reflected rays with actual neighboring heliostats in the experiments described there. He also combined blocking and shading in the augmentation, while the current ARTIST route modeled in this workspace handles reflected-ray blocking and does not model incident-ray shading. These are materially different physical models.

Wortberg reports about 0.34 mrad for contour loss versus 1.09 mrad for conventional alignment loss in his “Realistic” **synthetic** scenario. Those numbers should not be compared directly with this project's real PAINT test values: the datasets, reference truth, loss implementation, scenario generation, and metric may differ. The correct comparison is a reproduced matched experiment, followed by a clearly separated real-data evaluation.

## What current results say

The controlled real PAINT AA23 experiment starts every Stage-2 arm from the same Stage-1 checkpoint and uses a 50/20/20 split. Its reported test means are 5.34 mrad centroid error for focal-spot/centroid loss, 6.12 for contour loss, and 5.59 for projection loss. The corresponding direction means are 3.25, 3.75 and 3.37 mrad. Thus the tested contour implementation did not outperform the centroid objective for this heliostat. This is one case with its specific surface, blocking exposure, preprocessing, and loss settings. Source: [AA23 loss comparison](../outputs/new_mapping_function/aa23_loss_comparison/AA23_LOSS_COMPARISON.md).

The paired synthetic BA72 study shows how omitted ray-traced blocking can bias a fitted alignment, but a later orientation-only experiment also finds that the current contour formulation does not always avoid that bias. An earlier selected BA72 contour pilot found a larger contour advantage. The combination argues for reporting conditions and sensitivity rather than selecting a single favorable case. Sources: [BA72 contour audit](../new_outputs/BA72/contour_audit/REPORT.md), [BA72 paired contour comparison](../new_outputs/BA72/paired_centroid_50/orientation_only/CONTOUR_REPORT.md).

The latest aim-recovery experiments isolate optical loss behavior from full kinematic recovery. These are useful mechanistic evidence, but must be labeled as synthetic, known-truth diagnostics. In particular, a shared fitted offset's distance from the true axis has been labeled “test error” in code; it is a parameter-space diagnostic, not an independent test-image prediction score. Source: [aim-recovery metric code](../src/one_heliostat_demo/blocking_study/aim_recovery_joint_fit.py).

## Explanations of the discrepancy to test

The blocking-model difference is a leading **hypothesis**, not yet a finding. Image attenuation removes a vertically specified part of an already rendered focal spot. Ray-level blocking removes rays according to actual mirror geometry, relative pose and sun direction. The latter may alter the supposed stable upper contour, especially when the blocker clips facets or the spot has irregular shape. The observed differences could also reflect:

1. Real versus ideal mirror surface geometry, and whether deflectometry is used in the data and prediction branches.
2. Real-image noise, camera calibration, target registration and preprocessing.
3. Different contour extraction, thresholds, smoothing and loss formula. The local implementation has revised extraction settings and a corrected squared Dice term; compare versions explicitly.
4. Different surrounding heliostat poses or absence of shading in the ray-traced model.
5. Different calibration parameters, initialization, optimization budget and checkpoint rule.
6. Different metrics: image discrepancy, observed centroid error, synthetic true-axis error, and geometric direction error answer different questions.

The minimum decisive ablation uses one fixed kinematic scenario, sun-position set, surface, train/validation/test split, and loss implementation. Generate three versions of each image: unblocked, augmented with Tristan-style attenuation, and ray blocked by actual neighbors. Train centroid and contour arms from the same initialization, then compare both image fit and held-out known-axis error. Only the occlusion mechanism should change between the two blocked conditions. A separate real PAINT experiment should then use the same optimization protocol and predeclared metrics. Include a no-blocking or low-exposure control and more than one heliostat. If reproduction of Tristan's exact augmentation is incomplete, state the differences explicitly.

The workspace's blocking study reports an ARTIST acceleration-path issue and uses an `exact_blocking()` wrapper for its neighborhood experiments. That implementation detail affects whether ray-level blocking is simulated correctly and belongs in methods or validation. The same report notes that shading is absent. Source: [blocking-study design](../src/one_heliostat_demo/blocking_study/DESIGN.md). Verify the exact wrapper and scenario configuration for every figure used in the final deck.

## Scientific presentation structure

A supervisor presentation should lead with the thesis argument, then distinguish the real-data result from the synthetic mechanism tests. Suggested core sequence:

| Slide | Section | Main content |
|---|---|---|
| 1 | Title | Working title and research question |
| 2 | Introduction | Heliostat calibration task, PAINT flux images and motor records |
| 3 | Background | Kinematics, reflection axis, flux image and centroid |
| 4 | State of the art | ARTIST baseline and Wortberg's upper-contour method |
| 5 | Gap | Synthetic image augmentation versus measured images and physical ray blocking |
| 6 | Objectives | Real-data comparison and explanation of any transfer gap |
| 7 | Methodology | Reproduction/adaptation of contour and centroid objectives from a common initialization |
| 8 | Methodology | Data, splits, surfaces, blocker geometry, preprocessing and evaluation metrics |
| 9 | Results | Matched real PAINT comparison, with cohort limitations stated |
| 10 | Results | Paired ray-blocking mechanism and controls |
| 11 | Results | Direct augmentation-versus-ray-blocking ablation when completed |
| 12 | Discussion | Conditions where contour is useful, conditions where it loses, competing explanations |
| 13 | Conclusions | Answers to objectives, limitations and next experiment |

The real-data evaluation is the main result. Synthetic studies explain what may cause it. Remove the planned direct ablation slide until that experiment is completed; do not imply the hypothesis is proven. Place fine error learning only in a brief project-context sentence if the supervisor needs to understand the change of scope. It does not belong in the research questions, methods or contribution slides.

## Before making performance claims

- Confirm whether the intended scientific claim is **general improvement over centroid calibration** or a conditional improvement under particular occlusion. Current evidence supports the latter as an open question.
- Match Tristan's loss implementation and metric as closely as possible. If the new method changes them, describe it as an adaptation and test the change.
- Use one predeclared primary outcome for the real-data comparison, with both centroid and direction metrics as supporting outcomes where appropriate.
- Aggregate across multiple heliostats and show variability. A single real heliostat or favorable synthetic pilot cannot establish a broad advantage.
- Separate motor-command prediction or true kinematic recovery from matching measured flux. On real data, true mechanical parameters and true reflection axes are not directly observed.
- Clearly distinguish ray-level blocking from shading; the latter remains absent from the current ARTIST study.
