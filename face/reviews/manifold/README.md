# Do neighboring head poses help face verification?

**[Follow-up on separate MS1MV2 labels and different recording days](../motion/README.md).** A signed contrast helped recover image order under some conditions. On the replication panel it did not improve MobileFaceNet verification at either matched false-accept budget.

**Changing pose leaves a repeatable trace in these embeddings. The third graph hop did not earn its extra complexity.** With a fixed number of enrollment photos, adding profiles helped profile verification on CFP. Modeling a curve through the same photos did not consistently beat normalized averaging. Keep the teacher on hold. The unresolved question is whether a change in view supplies **additional** evidence when the mean already leaves the top candidates difficult to separate.

[CFP design](PLAN.md) · [FEI design](FEI_PLAN.md) · [Two-series design](TURN_PLAN.md) · [Mechanism and counterexamples](mechanism.md) · [Prior art](literature.md) · [What would disprove the idea](limits.md) · [Replay](REPRODUCE.md)

![FEI. Mean cosine decreases with view separation across two encoders. On the weaker encoder symmetric H2 beats H3 in all five layouts.](angles.png)

The [plot](plot.py) uses aggregate scores. FEI view numbers specify positions in the sequence. They do not measure degrees of physical yaw. The last two layouts are exploratory and use the known probe side.

## First distinguish detection from recognition

**Detection** finds a region. **Alignment** maps landmarks to a standard crop. **Verification** decides whether two inputs have the same identity. **Identification** ranks candidates. We tested each relevant quantity separately. For example, a perfectly ranked candidate can still fall below a verification cutoff.

- [Pointing’04 detector audit](detection/README.md). Of 390 images at zero nominal tilt, all passed a top-proposal confidence threshold of 0.5. At nominal ±90°, 59/60 predicted centers fell inside the annotated rectangle but only 1/60 predictions achieved box IoU ≥ 0.5, versus 30/30 at 0°. Annotation extent and detector conventions can differ. These are person-present images without negative scenes. This is neither a false-positive study nor a detector AP benchmark.
- [FEI extraction](paths/extraction.json). The same SCRFD detector retained 2,778/2,800 images. All 22 low-confidence cases were in view 14. The ten rotation views all passed. We used the same five-point alignment for MobileFaceNet and our frozen A0. The two extractions produced identical detector scores and orientation proxies. There is no manual landmark ground truth in this experiment.
- CFP comes pre-aligned. It tests recognition only. The original [E3–E5 data](../distance/README.md) did not have verified yaw labels. Filename blocks cannot identify pose. The earlier selection rule retained 7.92% of directed positives on DigiFace and 82.68% on the MS1MV2 pilot. These populations differ in difficulty. The [threshold audit](headroom/README.md) also shows how four apparent extra acceptances can arise with unchanged cosine scores.

## Single-image verification on CFP

Each protocol uses the supplied ten folds of 350 genuine and 350 impostor pairs. For each held fold fit a cosine cutoff on the other nine, once for maximum training accuracy and separately for a 1% training FAR budget. No image flip or feature averaging. Rates below are percentages. FF uses two frontal photos. FP pairs a frontal photo with a profile.

| Frozen model | FF accuracy | FP accuracy | FP TAR at 1% target | Achieved FP FAR |
| --- | ---: | ---: | ---: | ---: |
| E3–E5 A0, seed 43 | 75.90 | 63.43 | 7.31 | 1.03 |
| A0, matched 77-epoch runs | 77.21 | 63.12 | 7.90 | 1.00 |
| A6, matched 77-epoch runs | 77.66 | 63.86 | 7.78 | 1.00 |
| A7, matched 77-epoch runs | 77.45 | 63.39 | 8.52 | 1.03 |
| MobileFaceNet, WebFace600K | 99.71 | 97.51 | 95.71 | 1.03 |

The matched rows average seeds 42–44 from the same training study. The E3 A0 was trained separately. The public [InsightFace buffalo_sc](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) model is a stronger reference with different training data, architecture and unknown identity overlap. It cannot isolate the effect of the training objective.

**A6 deserves a narrow qualification.** FP accuracy improved by 0.51, 0.84 and 0.86 percentage points versus the matched A0 seeds. The mean gain was 0.74 points, positive in nine of ten folds after averaging seeds. At the separate 1% FAR target the mean TAR change was −0.11 points. A7 gained 0.63 points at that target, with one seed losing 1.54 points. [Paired changes](repeats/arms.csv) include descriptive intervals from resampling ten fold averages with their fitted thresholds held fixed. The folds share calibration data. This is an exploratory reuse of existing models.

The [pair table](study/pairs.csv) also reports transferred cutoffs. Applying FF accuracy cutoffs to FP reduced E3 A0 accuracy to 52.93% and MobileFaceNet to 96.40%. In this archive FF includes three positive self-pairs and repeated unordered comparisons. Retaining one instance per non-self pair for evaluation leaves 6,864, giving 76.17% and 99.72% at unchanged cutoffs. FP has 7,000 distinct non-self pairs. [Per-fold results](study/pairs_folds.csv).

## Four photos per enrolled person

This **custom enrollment test** uses supplied genuine links to group photos. It cannot be reported as official CFP verification. There were 6,877 distinct decoded images. No image spanned folds, no known impostor edge was internal to a component, and frontal and profile roles were disjoint. We retained 447 components with at least six frontal and three profile images, consistent with at most ten frontal and four profile views per person under the [CFP protocol](https://github.com/kayamin/DR-GAN/blob/master/cfp-dataset/Readme.txt). Pair labels are privileged information. They do not independently certify all identities.

The gallery has 40–49 identities per fold. We reserve separate frontal and profile probes. FFFF enrolls four frontal images. FFPP replaces two of them with two profiles. We compare normalized means, closest images, distance to the centered affine span, and closest points on the short spherical arc between two group means. The alternate arc mixes one frontal and one profile per endpoint. The score at every point uses the same four enrolled images.

**Profile probes, mean of 20 paired redraws.** Within each draw and method the cutoff is calibrated using other folds of that layout. Frozen FAR reuses the corresponding FFFF cutoff. All rates are percentages.

| Encoder and score | Layout | Rank one | TAR | FAR | Frozen FAR |
| --- | --- | ---: | ---: | ---: | ---: |
| A0 mean | FFFF | 21.47 | 10.72 | 1.04 | 1.04 |
| A0 mean | FFPP | 29.24 | 15.98 | 1.04 | 2.50 |
| A0 affine span | FFPP | 28.74 | 17.06 | 1.03 | 5.26 |
| A0 arc | FFPP | 28.86 | 16.44 | 1.02 | 2.70 |
| MobileFaceNet mean | FFFF | 97.99 | 97.86 | 1.01 | 1.01 |
| MobileFaceNet mean | FFPP | 98.66 | 98.58 | 1.01 | 2.33 |
| MobileFaceNet affine span | FFPP | 98.30 | 98.45 | 1.01 | 11.57 |
| MobileFaceNet arc | FFPP | 98.55 | 98.46 | 1.00 | 3.01 |
| MobileFaceNet mixed-group arc | FFPP | 98.62 | 98.46 | 1.00 | 2.52 |

The mean's profile TAR rose in 20/20 A0 draws and 19/20 MobileFaceNet draws, with one tie. On **frontal** probes A0 lost 15.02 points on average. The changed enrollment distribution affects the operating threshold, even for simple pooling. Twenty redraws share the same 447 people. They measure view sensitivity, not twenty independent replications.

[Primary templates](study/templates.csv) · [Draws](repeats/draws.csv) · [Summary](repeats/summary.csv) · [Unlabeled graph control](study/graph.csv) · [Predicting a change from other people](study/transport.csv)

## Three conclusions for the research direction

1. **Continuity is measurable.** On FEI both encoders gave a shorter measured path than the within-person random-order expectation for all 200 people. The true order also ranked first for mean cosine margin among all 12 paths through four fixed shots up to reversal. The stronger encoder already ranked all 1,200 probes correctly with a plain mean. [FEI path results](mechanism.md).
2. **A third hop has no clear contribution.** On A0, symmetric H2 exceeded symmetric H3 in all five FEI layouts. On MobileFaceNet both saturate. The [bridge analysis](mechanism.md) explains why apparent path order can be determined by endpoint similarities. Gallery composition also moved the [fixed false-accept rate](fei_graph/README.md).
3. **A change in pose carries information, but utility depends on the baseline.** On two photos per template across all 447 CFP candidates, a difference vector alone achieved 47.39% MobileFaceNet rank one. Normalized averaging reached 99.84%. Only nine top-two decisions were close enough for a simple fallback test. [Cross-series tests and the matched comparison](mechanism.md) separate the existence of a signal from its impact on errors.

**Decision.** Stop scaling a generic H3 or diffusion-distance teacher. Before any further training, ask whether an individual's response to a change in pose can resolve confusable lookalikes across sessions beyond a well-calibrated normalized mean and a shared pose transformation. The [next design](limits.md) fixes the comparisons that can reject this hypothesis. Simple pose-aware pooling and view interpolation already have substantial [prior art](literature.md).
