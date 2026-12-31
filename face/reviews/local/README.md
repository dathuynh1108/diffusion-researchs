# What do two enrollment photos tell us beyond their mean?

**Follow-up.** A [new 4,000-label audit](../robust/README.md) replicated the pooled benefit, including the smaller increment from the direction. It also uncovered a large shift in which templates received false accepts. The [within-template analysis](../robust/audit/conditional.csv) separates these effects.

**A small adjustment to the verification score looks promising on a fresh MS1MV2 panel.** With a frozen MobileFaceNet and identical enrollment photos, the full score recovered **63 more genuine probes** at the same false-accept count. A single scalar measuring how similar the enrollment photos are recovered 49 by itself. The extra benefit of knowing the direction between them remains uncertain. In a separate CFP test, adding the direction **hurt profile verification** at the stricter operating point.

[Locked test](AXIS_PLAN.md) · [Counts](axis/decisions.csv) · [Paired intervals](axis/paired.csv) · [Rank one](axis/rank.csv) · [Sampling and fit](axis/metadata.json) · [Reproduce](REPRODUCE.md)

## The result that met the stopping rule

We kept 3,999 of 4,000 fresh nominal labels. Of eight candidates per label, enroll the two valid photos with the smallest and largest **absolute** horizontal nose offset relative to the eyes. Each of eight different photos serves as a separate one-image query, even if landmarks fail. That gives 31,992 genuine and 127,904,016 impostor comparisons. Each method below accepts exactly 12,790 impostors, just under 0.01%. The ROC comparison uses a separate threshold per method estimated on this test panel.

| Score on the same two photos | Genuine accepts | TAR | Fixed / lost vs mean | Net |
| --- | ---: | ---: | ---: | ---: |
| Cosine to normalized mean M | 31,304 | 97.849% | — | — |
| Mean with similarity adjustment M − 0.1 C | 31,353 | 98.003% | 83 / 34 | +49 |
| Mean with squared projection M + D² | 31,329 | 97.928% | 51 / 26 | +25 |
| **Full M + D² − 0.1 C** | **31,367** | **98.046%** | **111 / 48** | **+63** |
| Full with another label's direction | 31,347 | 97.984% | 80 / 37 | +43 |
| Higher endpoint cosine | 31,150 | 97.368% | 90 / 244 | −154 |
| Closest point on the short arc | 31,315 | 97.884% | 76 / 65 | +11 |

![Paired effects on MobileFaceNet at identical false-accept counts](axis_effect.png)

The [prespecified primary comparison](AXIS_PLAN.md) gained **0.197 percentage points** with a paired 95% bootstrap interval of **+0.106 to +0.284**. Misses fell from 688 to 625, a relative decrease of 9.2%. Across the eight probes per label, 88 labels gained more than they lost and 44 lost more than they gained. Rank-one retrieval also improved from 31,315 to 31,372 correct. Where all eight enrollment encodings are affordable, their simple mean still wins with 31,727 accepts (99.172%).

## What can explain the gain?

Let $a,b$ be unit enrollment embeddings and $q$ a unit query. The [scorer](../../studies/axis_model.py) computes

$$
M = q^\top \frac{a+b}{\|a+b\|},\qquad
C = a^\top b,\qquad
D = q^\top \frac{a-b}{\|a-b\|}.
$$

The sum and difference are orthogonal. Swapping the photos flips the sign of $D$ and leaves the score unchanged. The full score rewards a query that lies along either side of the observed difference. No query pose is needed. The difference can also capture light, age, expression, background or misalignment. Two points alone cannot establish a smooth identity manifold.

The normalization in M throws away the length of the average. For two unit vectors, $\|(a+b)/2\|^2=(1+C)/2$. The simple adjustment restores exactly this scalar information. At fixed M the less similar pair gets a higher adjusted score. Equivalently, each enrolled template gets a different effective cosine threshold. This cannot change the order of queries for a single fixed template, but can affect pooled verification and gallery ranking. It needs just one stored vector and one scalar. The full implementation stores a second vector for the direction and uses another dot product. Both require two recognition encodings and landmark screening of eight candidates at enrollment.

- **Similarity alone** gained 0.153 points [0.081, 0.228] over M. The squared projection alone gained 0.078 points [0.019, 0.141].
- **Full versus similarity alone** fixed 45 probes and lost 31. The extra 0.044 points [−0.013, 0.103] leave the directional hypothesis open. The individual gains above cannot be added. Each method changes the threshold and some of the same decisions.
- **Full versus a reassigned direction** gained 20 accepts, or 0.063 points [0.003, 0.122]. The donor came from another label matched approximately on offsets, confidence and C, then projected perpendicular to the recipient's mean. This comparison conditions on one assignment. A bad direction can cost accuracy even when omitting it would work just as well.
- **First two valid photos** in random sample order gave +59 over their own mean [0.091, 0.284 points] and +27 over their similarity adjustment [0.025, 0.141 points]. This sensitivity test reuses the same labels. Its positive direction result warrants caution alongside the primary ablation.
- **DigiFace A0**, the weaker frozen ArcFace control, accepted only 661 genuine probes with M and 757 with the full score. Using the first two valid photos changed the net gain from +96 to −41. This stress test offers little evidence for a universal choice of coefficients.

## What transfers?

**Thresholds from other labels.** The test ROC uses impostor labels to compare at a matched budget. An operational system would need to transfer thresholds. With thresholds set on the second 2,000-label panel, M accepted 31,288 genuine and 11,967 impostor comparisons. The scalar rule accepted 31,348 and 12,317. The full rule accepted 31,363 and 12,446. Thus the last comparison gave 75 more genuine accepts **and 479 more false accepts**. Both measured FARs stayed under 0.01%. The paired interval for the FAR change spans zero. The two operating points differ.

**CFP profile failure.** In the [fixed-coefficient transfer](axis_cfp/README.md), each of 447 eligible components supplied one frontal and one profile enrollment photo. At 19 false accepts per draw, MobileFaceNet profile TAR fell from **88.68% to 86.96%**. The scalar adjustment alone reached 88.65%. Across 20 overlapping draws, the full score lost to the mean 19 times. Frontal TAR rose from 99.04% to 99.30%. At 199 false accepts, profile TAR rose slightly from 94.90% to 95.04%, below the scalar rule's 95.09%. This is a custom enrollment test. It differs from the published CFP pairs protocol.

**Interpretation.** Keep the scalar adjustment as the simplest candidate for replication. Hold off on adapting the encoder or teaching it a personal direction. A useful next comparison would test a fixed score on a new session-disjoint collection against both a mean and a quality-aware score, with frontal and profile errors reported separately. The present experiment addresses verification from already cropped faces. It cannot establish better face detection, a diffusion training gain or a new state of the art.

## Why the earlier signed model did not carry forward

The [earlier study](../motion/README.md) recovered the order of photos when identity was given. We first asked whether either wider pose coverage or a personalized signed correction would actually solve more verification cases. The [first plan](PLAN.md) used a different 4,000-label panel and one probe per label with the largest detected absolute offset. Of 3,999 eligible labels, at 1,598 false accepts the results were as follows.

| MobileFaceNet enrollment or scoring rule | Genuine accepts | Reference | Net |
| --- | ---: | --- | ---: |
| First two valid photos | 3,862 | — | — |
| Lowest and highest signed offset | 3,869 | First two | +7 |
| Shared pose response | 3,870 | Signed endpoints | +1 |
| Shared plus personal response | 3,856 | Signed endpoints | −13 |
| Direct local ridge | 3,856 | Signed endpoints | −13 |
| Gaussian pose weighting | 3,811 | Signed endpoints | −58 |
| Mean of all eight photos | 3,943 | First two | +81 |

![Enrollment and weighting effects on the first holdout](coverage.png)

The span comparison gave +0.175 points [−0.400, 0.725]. It lost nine accepts on first-valid probes and 22 on the most frontal probes. [Twenty enrollment redraws](draws/README.md) gave the same qualitative pattern. The personal correction lost 0.325 points [−0.550, −0.100]. It fixed two decisions and lost 15. The net losses were ten outside the enrollment offset range and three inside. A direct two-photo ridge fit without the shared prior reduced algebraically to reweighting those same embeddings by pose. An independent scorer matched it to within $2.9\times10^{-15}$ in absolute score.

[Decisions](scores/verification.csv) · [Intervals](scores/intervals.csv) · [Subsets](scores/slices.csv) · [Rank one](scores/ranking.csv) · [Equivalence check](scores/audit.csv) · [Support](scores/metadata.json)

Three complementary controls tested the signed model. [Pointing’04](turn/README.md) supplied known angles. Interpolation between adjacent views slightly beat personal slopes on interior margins, and extrapolation hurt. On [MPIIFaceGaze](days/README.md), personal corrections reduced later-day genuine cosine for 11 of 15 participants with MobileFaceNet and 12 with A0. On [CFP](cfp/README.md), the pose regression lost 2.02 points on profiles at 19 false accepts. The new squared projection was separately tested on CFP. The known-angle and day studies concern the earlier model.

## Scope of the evidence

The prior two panels and the signed-model holdout informed exploration. After that exploration, we fixed the new comparison in [the follow-up plan](AXIS_PLAN.md) before scoring the fourth panel. The full coefficients round a logistic fit to all 32 million query-template combinations of the first panel. Dividing by the positive coefficient of M gives 0.91069 for D² and −0.10325 for C. The constant drops out of ranking. The resulting score has no probability calibration. Neither encoder changed.

The final 64,000 photos share no exact decoded RGB matches with the previous 128,000. Nominal labels are disjoint. Near duplicates across labels, incorrect labels, pretraining overlap and acquisition conditions remain unresolved. Landmark offset is a proxy for view, with no physical yaw measurements on MS1MV2. All intervals are pointwise and conditional on the fitted score. The supplementary comparisons have no multiplicity correction.

There is substantial prior work on [nearest feature lines](https://www.dsp.utoronto.ca/juwei/Publication/IEEE_NN.pdf), [pose and quality pooling](https://arxiv.org/abs/1607.01450) and [quality-aware comparison in QMagFace](https://arxiv.org/abs/2111.13475). The enrollment agreement here is measured between normalized photos. QMagFace uses a model trained to carry quality information in embedding magnitude. We did not run QMagFace. The research question is how much predictive information the observed difference retains **after accounting for the enrollment pair's similarity**. See the [related work](../manifold/literature.md) for alternative explanations and controls.
