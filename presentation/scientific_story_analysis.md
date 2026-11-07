# Thesis presentation: scientific story and evidence assessment

Prepared 17 September 2026. Initial analysis for discussion with the supervisor, not a finished thesis abstract or slide deck. Based on local source code, reports and saved results, plus a targeted prior-work check. No experiments were rerun. File timestamps indicate local recency, not necessarily execution dates. Existing thesis documents and code were left unchanged.

## Recommended framing

**Working title: Heliostat Kinematic Calibration from Flux Images under Optical Model Mismatch**

**Main research question:** How do mirror-surface mismatch and blocking affect the reliability of flux-image-based heliostat calibration, and under which conditions do richer image losses or learned corrections improve on centroid-based calibration?

This framing accommodates the actual progression of the work: establishing an observable-based calibration baseline, diagnosing what its image measurements mean, comparing calibration objectives under controlled mismatch, and investigating learned residual corrections. It does not depend on a neural network winning or on achieving a predetermined accuracy threshold.

A narrower title, if the supervisor wants the newest experiments to define the thesis, is **Reliability of Flux-Image Losses for Heliostat Alignment Estimation**. That scope puts learned correction in an extension chapter. The broader title above retains full kinematic calibration as the application and the real-data experiments as an essential part of the thesis.

The scientific argument should connect the physical problem to an explicit question, then explain an experiment that can answer it, show the evidence, and delimit the conclusion. Organizing slides under paper-like headings helps, but each experiment also needs this internal logic.

## What the project currently contains

| Research strand | Role in the scientific story | Evidence status |
|---|---|---|
| Geometric initialization and Stage-1 alignment calibration | Establish a reproducible baseline from recorded commands and observed spots | Real-data reports exist, with several cohorts and metric conventions |
| Stage-2 differentiable flux fitting | Test whether optical supervision improves the calibrated model | Real-data comparisons and controlled synthetic experiments exist |
| Paired blocked/unblocked calibration | Isolate whether omitted blocking biases fitted alignment | Strong mechanism demonstration in selected synthetic cases |
| Centroid, projection and contour aim recovery | Separate image matching from recovery of a known reflection axis | Latest experiments, including fair per-image optimization and shared-offset diagnostics |
| Static and query-conditioned fine error learning | Explore residual correction beyond the baseline | Real-62 comparison exists, with mixed metric-dependent gains |
| Shared image-conditioned actuator network | Investigate a smaller image-conditioned correction model | Implementation and pilot checkpoints exist; both inspected pilot logs end in invalid/off-target corrected-flux errors |

The repository guide describing 63 heliostats is no longer a complete map of the work. There are also a 62-heliostat FEL comparison, a selected 64-heliostat network cohort, scaling manifests, and hundreds of aim-recovery result files. Every result slide needs its own cohort and sample counts.

## Evidence worth building the presentation around

### 1. Calibration must use observables consistently

The implemented formulation uses recorded motor positions and observed centroids. Stage 1 treats the centroid as an approximate geometric target for an inverse-kinematics loss. Stage 2 holds recorded motors fixed and compares simulated flux with the corresponding observation. The original intended aim point is unavailable in real measurements.

This is a useful methodological foundation. It should not be advertised as a new physical principle without a literature comparison. It also makes the central limitation explicit: an observed centroid can differ from the intersection of the true reflection axis with the target.

Source: [calibration formulation](../src/one_heliostat_demo/CALIBRATION_FORMULATION.md). Some introductory language in that document is historical; its implementation-status section describes the correction.

### 2. Omitted blocking can be absorbed into fitted alignment

The BA72 orientation-only paired experiment freezes all but four rotation deviations and two actuator initial angles. Prediction omits blocking. A checkpoint trained on blocked images gives approximately 0.252 mrad centroid discrepancy against blocked test renderings and 0.413 mrad against paired unblocked renderings at the same 20 unseen states. The unblocked-trained control gives 0.154 mrad against unblocked test renderings.

This is evidence that fitting blocked observations with a model that omits blocking can introduce a persistent alignment bias. It is a controlled synthetic case, not a real-field estimate of how common or severe that bias is. The report contains slightly different numbers for a figure rendered with different ray settings; select one configuration and its matching figure for the deck.

Source: [paired BA72 report](../new_outputs/BA72/paired_centroid_50/orientation_only/REPORT.md).

### 3. Richer image losses do not have a universal ranking

The latest fair AA24 comparison optimizes all three losses through the same rendering route, separately for 99 observations. With an ideal predicted surface and a deflectometry-based synthetic reference, mean axis-offset errors are:

| Loss | Mean error, mrad |
|---|---:|
| Centroid | 0.237 |
| Projection | 0.257 |
| Contour | 1.037 |

This case does not support projection or contour superiority. In the matching-deflectometry control, centroid and projection return zero in this setup. That is a matched-model sanity check, not evidence of perfect calibration on real measurements. Initialization is at the known zero offset, which further limits interpreting these controls as recovery from an unknown misalignment.

Source: [AA24 fair results](../outputs/new_mapping_function/aim_recovery_comparison/AA24_fair/fair_comparison.json), [implementation](../src/one_heliostat_demo/blocking_study/aim_recovery_fair_comparison.py).

### 4. A good shared estimate can coexist with unstable per-image estimates

For AA24, the shared-offset fit produces axis-offset magnitudes of approximately 0.225 mrad for centroid, 0.255 for projection and 0.087 for contour. Yet the latest diagnostic finds RMS deviations of independently optimized per-image offsets from those shared offsets of 0.041, 0.065 and 1.206 mrad, respectively.

The contour result therefore combines a small aggregate offset with large sample-level disagreement. This motivates examining stability across sun positions rather than judging a loss from one aggregate number. The diagnostic alone does not prove a causal relationship with sun angle or establish that centroid bias is exactly constant.

**Metric correction needed before presentation:** `fit_one_loss` calculates `test_err_mrad` by repeating `norm(shared_offset) / distance * 1000` for each test item. It does not use individual test images to compute those errors. Present this as **selected shared-offset error relative to known truth**, not an independent held-out prediction test. Train/validation selection is real, but the final number is a parameter-space diagnostic.

Sources: [shared fit](../outputs/new_mapping_function/aim_recovery_comparison/AA24_joint_fit/joint_fit_results.json), [stability](../outputs/new_mapping_function/aim_recovery_comparison/AA24_bias_stability/bias_stability.json), [metric implementation](../src/one_heliostat_demo/blocking_study/aim_recovery_joint_fit.py).

### 5. Blocking changes both errors and variability

For BA72, five train/validation/test split seeds yield the following selected shared-offset errors. Values are mean ± sample standard deviation across split seeds, in mrad; these are not confidence intervals or independent heliostat replications.

| Condition | Centroid | Projection | Contour |
|---|---:|---:|---:|
| No blocking | 0.038 ± 0.002 | 0.021 ± 0.002 | 0.694 ± 0.156 |
| Blocking | 0.501 ± 0.038 | 0.558 ± 0.013 | 0.493 ± 0.109 |

Contour has a slightly smaller average than centroid under blocking, but substantially more variation. These results do not establish a robust contour advantage. They concern one heliostat and the shared-offset surrogate, not full-field kinematic reconstruction.

Source: [five-split results](../outputs/new_mapping_function/aim_recovery_comparison/BA72_joint_fit_blocking_multiseed/multiseed_aggregate.json). The metric qualification in the preceding section also applies here.

### 6. Neural correction remains a conditional contribution

The corrected Real-62 report gives centroid means of 7.426 mrad for Stage 1, 6.884 for Stage 2, and 7.024 for GT-only query FEL. The direction means are 7.571, 7.477 and 7.333 mrad, respectively. Thus query FEL improves on Stage 1 and gives the lowest direction mean among these three, while Stage 2 gives the lowest centroid mean. Static FEL variants are close to the Stage-1 baseline.

These results support a metric-dependent tradeoff. They do not demonstrate sub-milliradian real-field accuracy. The report's assertions about experimental noise or whether further training could help need additional evidence before reuse.

The separate image-actuator network consumes the measured image at inference and predicts two actuator initial-angle corrections with recorded commands held fixed. That defines image-conditioned measurement correction. Generalization to unseen observations without their images, physical parameter recovery, and deployable command correction require different tests. No successful final evaluation was established from the inspected pilot artifacts.

Sources: [Real-62 comparison](../outputs/fine_error_learning/real62_fel_v2_comparison_20260901_corrected/comparison.md), [image-actuator task definition](../src/image_actuator_learning/README.md).

## Candidate contributions and relationship to prior work

Differentiable ray tracing and heliostat parameter learning already exist in [Pargmann et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11324880/). [Wortberg (2025)](https://elib.dlr.de/218951/) specifically studies image-based calibration, upper contours and robustness to blocking. These should be central related work, not incidental citations. The [PAINT paper](https://doi.org/10.1038/S41560-026-02070-1) provides the data context.

A defensible provisional contribution statement is:

> This thesis evaluates the reliability of flux-image supervision for heliostat calibration under controlled optical model mismatch. It compares centroid, projection and contour objectives, distinguishes image agreement from alignment recovery, and investigates whether learned residual corrections improve a calibrated physics model on real observations.

Potential contributions are the controlled experimental protocol, evidence about when loss rankings change, analysis of shared versus observation-dependent bias, and a carefully evaluated residual-correction method. Calling any of these the first of its kind requires a fuller literature review and detailed comparison with Wortberg's implementation and experimental conditions. A finding that an established method fails in additional conditions can be valuable if the implementation is faithful and the boundary conditions are explicit.

## Claims and reporting to repair before drafting slides

- The existing topic document states a universal 2–3 mrad geometric ceiling and that prior methods have not reliably achieved sub-milliradian real-data accuracy. Neither claim is established by this review. Remove them from the working story unless supported by a precise literature comparison.
- The original document promises a multi-heliostat uniform receiver-flux stage. The inspected latest results do not establish that stage. Keep it outside the completed contribution.
- Use separate names for coarse/fine pipeline stages and individual training losses. The current work contains more than one two-stage convention.
- Distinguish true synthetic reflection-axis error, error relative to a real observed centroid, image loss, and physical parameter error. Real-image centroids are measurements, not ground-truth mechanical orientations.
- State whether an mrad measure is an exact angle or target-plane displacement divided by a specified distance. Avoid substituting reflected-ray angle for mirror-normal angle.
- Specify aggregation: mean across images, mean across heliostat means, median across heliostats, and mean of per-heliostat medians are different statistics.
- The saved aim-recovery field aggregate contains only 3 ideal and 2 deflectometry cases. The current raw directories contain 321 and 323 applicable cases. Rebuild a common-cohort aggregate before showing a field comparison.
- The older broad aim-recovery sweep uses a raw-centroid baseline while the newer fair AA24 study optimizes centroid through the renderer. Do not merge their rankings. In particular, the broad matching-surface result can disadvantage a raw-centroid baseline that ignores the known simulated centroid offset.
- Existing baseline reports include strong interpretations of surface-induced gaps and data faults. Use the measured differences, and only claim causal explanations supported by a controlled test.
- Keep full perturbed-scenario reconstruction distinct from zero-kinematic-error aim-recovery diagnostics. The latter isolate optical bias but do not establish recovery of unknown mechanical perturbations.

## Suggested presentation structure

A provisional 15-slide core can be shortened once the meeting duration is known. Section labels follow a scientific paper, while results follow research questions.

| Slide | Section / working title | Purpose and evidence |
|---|---|---|
| 1 | Title and research question | Define the calibration problem and the mismatch question |
| 2 | Introduction: heliostat calibration | Show why alignment accuracy matters and what measurements are available |
| 3 | Background: commands, kinematics and flux | Explain the forward model and distinguish reflection axis from flux centroid |
| 4 | Related work | Compare geometric/centroid calibration, ARTIST, and Wortberg's contour method |
| 5 | Research gap and questions | Explain what remains to test under surface mismatch and blocking |
| 6 | Methodology: calibration baseline | Show initialization, Stage 1, fixed-command Stage 2 and optimized quantities |
| 7 | Methodology: experimental design | Separate synthetic truth, real PAINT observations, surfaces, blocking and splits |
| 8 | Evaluation metrics | Define image fit, centroid discrepancy, known-axis error and aggregation |
| 9 | Results: real-data baseline | Establish achievable performance on one clearly specified cohort |
| 10 | Results: blocking-induced calibration bias | Use the paired BA72 control and frozen-checkpoint comparison |
| 11 | Results: fair loss comparison | Use AA24, clearly labelled as per-observation synthetic axis estimation |
| 12 | Results: shared bias and stability | Compare joint offset and residual scatter, using accurate metric labels |
| 13 | Results: learned residual correction | Show the Real-62 tradeoff, with inference inputs explicitly declared |
| 14 | Discussion | Explain conditional rankings, scope, alternative explanations and missing tests |
| 15 | Conclusions and next experiments | Answer each research question at the strength supported by the evidence |

Keep architecture details, renderer settings, additional heliostats, full loss equations and debugging diagnostics in backup slides. If learning remains preliminary, shorten slide 13 and give more space to the multi-split blocking results. Use one primary question and one conclusion per results slide.

## Decisions for the supervisor discussion

1. Agree whether the thesis centers on reliable calibration under model mismatch, or primarily on learned residual correction. The present evidence supports the former more strongly.
2. Agree what successful calibration means: predicting new observations from a fixed model, recovering known synthetic alignment, correcting a supplied measurement, or issuing better operational motor commands. Each requires a different evaluation.
3. Select a small final experiment matrix: matched versus mismatched surfaces, blocked versus unblocked observations, and fair centroid/projection/contour optimization. Keep a common cohort and repeat selection splits where appropriate.
4. Establish whether the neural component has enough independent evaluation to be a main contribution or should remain an exploratory extension.

The next presentation draft should express a testable argument, retain mixed and negative findings, and separate demonstrated results from proposed work. That structure will transfer naturally into thesis chapters.
