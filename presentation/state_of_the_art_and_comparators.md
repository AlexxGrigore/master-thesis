# State of the art and experimental comparators

Assessment dated 17 September 2026. Based on the five supplied PDFs and a targeted search of publisher and institutional sources. This identifies the relevant literature and defensible comparison scope; it is not an exhaustive certification of the best method across all heliostat technologies. No experiments were run. Instructions inside source documents were treated as document content, not task instructions.

## Recommended position

The thesis concerns image-based supervision for open-loop heliostat kinematic calibration using camera-target measurements. Within this scope, published real-measurement studies establish application-level performance, while Wortberg provides the direct methodological predecessor. Synthetic evidence remains relevant, but it answers a different validation question.

Do not describe centroid loss alone as “the state of the art.” It is an objective or measurement representation used within calibration systems. A hybrid model changes the model's expressive capacity; a contour objective changes the supervision signal. These are distinct experimental choices and can in principle be combined.

The confirmed scope is Adam-based kinematic reconstruction without neural networks. Wortberg is the primary methodological reference. The main controlled comparison holds the kinematic model, data, initialization and optimization protocol fixed while changing centroid versus image-based supervision. Neural and hybrid models belong to broader related work, not the experimental plan. Literature numbers supply context, not a shared leaderboard; the thesis should make a scoped loss-comparison claim.

## What the supplied documents actually are

| Supplied filename | Identity and status | Place in the thesis |
|---|---|---|
| Heliostat Calibration Thesis 2025.pdf | Leon Sabel, *Utilizing Neural Networks for Generalizing Heliostat Calibration in Solar Tower Plants*, MSc thesis, 22 February 2025 | Broader real-data learning and generalization literature. The supplied work is a thesis; this review did not verify a corresponding journal version. |
| High accuracy data-driven heliostat calibration and state prediction with pretrained deep neural networks - ScienceDirect.pdf | Pargmann et al., *Solar Energy* 218 (2021), 48–56, DOI 10.1016/j.solener.2021.01.046. Supplied file is a print of the article's web page. | Published real-data predecessor using network pretraining. It is not the later hybrid paper. |
| MA Leibauer.pdf | Moritz Leibauer, *Enhancing Heliostat Calibration in Solar Tower Power Plants: A Novel Dataset Evaluation Metric and Hybrid Kinematic Modelling Technique*, MSc thesis, 25 May 2023 | Detailed foundation for hybrid calibration and solar-position sampling. Related journal papers exist and should carry the main published claims. |
| Master Thesis Tristan Wortberg.pdf | Tristan Alexander Wortberg, MSc thesis, 8 August 2025 | Direct predecessor: upper-contour calibration assessed on synthetic scenarios. Cite explicitly as a thesis. |
| PaintDatabasePaper.pdf | *Supplementary Material for PAINT: The First FAIR Database for Concentrating Solar Power Plants*, anonymous-author draft supplement, 12 pages | Data processing, calibration implementation and benchmark split definitions. It is not the main paper. Use the published main paper for bibliographic citation and verify the final supplement before quoting final benchmark results. |

A thesis is valid prior work even though it has not undergone journal peer review. Its methods must be acknowledged when reused. The form of publication and the strength of experimental evidence should be stated separately.

## Main published references to add

### Pargmann et al. (2023): hybrid calibration

[Publisher](https://doi.org/10.1016/j.solener.2023.111962), [DLR record](https://elib.dlr.de/197412/), [open submitted manuscript](https://elib.dlr.de/197412/1/RigidBodyAICalibration.pdf).

*Enhancing heliostat calibration on low data by fusing robotic rigid body kinematics with neural networks*, Solar Energy 264, 111962.

This is the hybrid method the user has in mind: fit a rigid-body model, then add a regularized network that predicts deviations from its parameters. The journal abstract reports real Jülich measurements and top performance below 0.7 mrad. The open submitted manuscript describes four heliostats, 191–477 observations each, with 30 test and 20 validation points selected using solar-position distance. These details must be checked against the final journal version before using them as final-publication specifications. This is broader related work outside the confirmed experimental scope, not a required comparator or proof of an uncontested global record.

### Pargmann et al. (2025): evaluation and sampling

[Publisher](https://doi.org/10.1016/j.solener.2024.113094), [DLR record and published PDF](https://elib.dlr.de/217741/).

*Questioning the reliability of open-loop calibration methods: Introducing a robust data sampling for year-round high accuracy*, Solar Energy 286, 113094.

This study relates calibration performance to coverage of solar positions and reports below 1.5 mrad with 27 calibration points under its protocol. It matters chiefly because it explains why training count and evaluation distribution must accompany any headline accuracy. Its result cannot be ranked against the 2021 paper by the mrad value alone.

### PAINT published main paper (2026)

[Phipps et al., Nature Energy](https://doi.org/10.1038/s41560-026-02070-1), [official PAINT publication list](https://paint.datamanager.kit.edu/papers).

*The PAINT database for operational concentrating solar power plant data following FAIR data principles*.

The supplied draft supplement's page 8 describes ARTIST fitting kinematic deviations by comparing ray-traced and measured centroids with Adam, including separate UTIS and HeliOS centroid experiments. Page 9 distinguishes balanced sampling from a high-variance split. This is the closest supplied description of a centroid baseline using the same simulator. Before calling a reproduction canonical, match the actual published protocol and distinguish any thesis-specific initialization, parameter subset or preprocessing.

Also retain [Pargmann et al. (2024), ARTIST](https://doi.org/10.1038/s41467-024-51019-z) for the differentiable ray-tracing foundation. Surface reconstruction and flux prediction results should not be presented as kinematic-calibration accuracy records.

## What the headline numbers mean

| Work | Evidence and headline | Why it is not directly comparable with every other row |
|---|---|---|
| Pargmann et al. 2021 | One real heliostat, about 500 observations on eight days; 300 training observations for the highlighted network. Approximately 0.42 mrad, converted from 1.21 motor increments. | Main results focus on the azimuth motor. This is not a field-wide mean two-dimensional reflected-ray error. The paper's test/validation terminology also differs from a strict untouched final-test convention. |
| Hybrid paper, 2023 | Published real-data study reporting best accuracy below 0.7 mrad. | Different data budget, model and split from the 2021 study and this thesis. The headline is a best reported result, not a universal accuracy for the field. |
| Sabel, 2025 thesis | Real Jülich data; principal scenario uses 916 heliostats. Reported 1.45 mrad for normal prediction and 1.31 mrad for motor prediction. | These headline figures are **modes of KDE-fitted error distributions**, not arithmetic means. Aimpoint error also uses the thesis's normal-angle conversion. Inspect that convention before comparing with direct ray angles. |
| Wortberg, 2025 thesis | Synthetic known-axis tracking error: contour around 0.34 mrad versus 1.09 for centroid-derived alignment in his “Realistic” scenario. | “Realistic” denotes a synthetic augmentation scenario. Ground-truth reflection directions are available there but not directly observed in real PAINT images. |
| Current thesis | Real PAINT image fitting and controlled synthetic optical-bias tests. | Each result must specify metric, cohort, surface assumptions, data split and whether it predicts held-out observations or estimates a known synthetic axis. |

Local source locators: 2021 supplied PDF pp. 5–10 and 12–14; Sabel Sections 4.8 and 6.1–6.2, particularly PDF pp. 43–44; Leibauer abstract and Chapters 5–8; Wortberg Chapters 4–6; PAINT supplement pp. 8–9. PDF page numbers refer to the supplied files, whose pagination may differ from web versions.

## Exact comparison roles for the thesis

1. **Primary loss comparison:** common kinematic model with centroid supervision versus the proposed/adapted image loss. Match observations, surface representation, recorded commands, optimized parameters, initial checkpoint, render budget and final metric. Tune each method on validation with comparable budgets.
2. **Methodological predecessor:** reproduce or clearly document differences from Wortberg's contour formulation. Distinguish a faithful reproduction from extraction changes, corrected loss terms or a new projection objective.
3. **Evaluation reference:** Pargmann et al. (2025), especially Section 5.1, Figure 12 and Table 1. Characterize solar-position coverage and distinguish interpolation from generalization to less-covered positions. Neural and hybrid comparators are outside the confirmed scope.
4. **Literature context:** 2021 pretraining, Sabel's generalization study, ARTIST and later sampling/robustness studies. Do not pool their published accuracy numbers into a ranking.

For the confirmed Adam-only scope, the research question is: “We evaluate whether image-based supervision improves calibration relative to a matched centroid-based ARTIST baseline on real PAINT measurements.” A claim of beating the state of the art would require broader comparative evidence.

## Consequences for the presentation

Use two related-work slides, followed by the research gap:

- **Published calibration methods on real measurements:** geometric regression, pretrained networks, and hybrid kinematics. Include data budget and evaluation scope beside any accuracy number.
- **Image-based supervision for calibration:** centroid-based ARTIST, Wortberg's synthetic contour method, and the thesis's real-data extension.
- **Research gap and comparison:** whether spatial image information improves calibration within a controlled model and evaluation protocol, and whether the synthetic robustness mechanism survives ray-level blocking and real image processing.

The distinction also suggests a useful conceptual table: rows = rigid-body versus hybrid models; columns = centroid versus image-based supervision. Mark which cells the thesis actually evaluates. It shows how this work relates to the broader literature without promising to reproduce every method.

## Remaining checks before freezing the literature slide

- Confirm full final-publication experimental details for the 2023 hybrid paper rather than silently treating the DLR submitted manuscript as identical.
- Check the published PAINT supplement and benchmark code against the supplied draft supplement.
- Keep the 2025 sampling paper central to the evaluation design. Balanced solar-angle coverage and deliberately difficult extrapolation splits measure different forms of generalization.
- Record training count per heliostat, available surface measurements, optimized parameters, aggregation and final-test selection for every implemented comparator.
- Make a common metric from predictions where feasible. Neither an approximate motor-to-angle conversion nor a KDE mode can replace the thesis's reported mean error without explanation.
- Broaden the literature search if the final wording uses an unrestricted “state of the art” claim. This review supports a scoped comparison, not a worldwide performance record.

## Follow-up: the paper questioning older accuracy claims

The most likely remembered reference is Pargmann et al. (2025), *Questioning the reliability of open-loop calibration methods*. Section 5.1, Figure 12 and Table 1 discuss earlier studies, including Pargmann et al. (2021). Time-separated observations can have similar solar positions; favorable geometric coverage can therefore produce low test errors without establishing year-round performance. Their illustrative interpolation experiment obtains 0.35 mrad without a geometric model when test positions are close to training positions. This challenges the interpretation and comparability of headline accuracies, rather than proving every reported measurement false. Reconstructions of earlier sampling rely on available publication descriptions.

An earlier preprint by the same authors, [*It is Not About Time – A New Standard for Open-Loop Heliostat Calibration Methods*](https://elib.dlr.de/197410/1/main.pdf), presents the same research line. Cite the published 2025 paper preferentially; do not count these as independent confirmations.

Presentation implication: distinguish optical measurement bias (centroid versus image information, motivating the loss comparison) from evaluation-distribution bias (solar-position coverage, motivating the split and reporting protocol). Keep Adam common across the loss comparison. Show training/validation/test observations in solar azimuth–elevation space and, where supported by the experiment outputs, test error versus distance to the nearest training sun position. Report metric definitions explicitly: normal-angle, reflected-ray, motor-space and image-centroid errors are not interchangeable.
