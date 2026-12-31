# When two enrollment photos disagree

**The pooled gain replicated. The error distribution changed substantially.** Scoring the same two enrollment photos on a fresh MS1MV2 panel recovered 79 genuine probes at the same total false accepts. In the fifth of templates with the least similar photos, it recovered 102 genuine probes while more than doubling false accepts. The other four fifths lost 23 genuine probes in total. This matters whenever an average FAR is being used to describe individual risk.

[Locked plan](PLAN.md) · [Geometry and prior work](GEOMETRY.md) · [Reproduce](REPRODUCE.md) · [Earlier result](../local/README.md)

**[Follow-up on false accepts](budget/README.md).** Holding the baseline error count fixed in each fifth retained 46 of the 79 net extra true accepts. Transferring the five thresholds from a separate calibration roster gained 55 true accepts with 134 additional false accepts. This was designed after observing the group imbalance.

## Does the score hold up on new people?

We used 4,000 new nominal labels, 16 images each, with zero exact decoded-image matches against 192,000 earlier images. The first eight photos supply two enrollment images selected by lowest and highest absolute nose offset. The other eight act as individual probes. The score uses no probe pose. The same frozen MobileFaceNet encodes all images. The [metadata](audit/metadata.json) records the sample, exclusions and digests.

Let M be cosine to the normalized mean of the two unit enrollment embeddings, C the cosine between them, and D the projection of the query onto their normalized difference. The [previous study](../local/AXIS_PLAN.md) fixed the full score at $M-0.1C+D^2$. At 12,796 false accepts among 127,968,000 impostor comparisons (approximately 0.01% FAR), each method faced the same 32,000 genuine probes.

| Score | True accepts | TAR | Fixed / lost vs M | Net |
| --- | ---: | ---: | ---: | ---: |
| Average of the two endpoint cosines | 31,039 | 96.997% | 10 / 191 | −181 |
| Normalized mean M | 31,220 | 97.563% | — | — |
| Z normalization with an independent cohort | 31,227 | 97.584% | 42 / 35 | +7 |
| Spherical discriminant analysis (PSDA) | 31,249 | 97.653% | 38 / 9 | +29 |
| Nearest feature line | 31,267 | 97.709% | 142 / 95 | +47 |
| Spread, M − 0.1 C | 31,273 | 97.728% | 80 / 27 | +53 |
| Z normalization with spread adjustment | 31,275 | 97.734% | 100 / 45 | +55 |
| **Full** | **31,299** | **97.809%** | **112 / 33** | **+79** |

The two predeclared increments passed separately. We used 4,000 paired identity bootstrap draws and two-sided **97.5% intervals** for each comparison, controlling the two-test family at 5% by Bonferroni. Each bootstrap label carries its enrollment and all eight probes. Repeated template comparisons are dependent.

| Primary comparison | Fixed / lost | Net | Change in TAR, percentage points |
| --- | ---: | ---: | ---: |
| Spread versus M | 80 / 27 | +53 | +0.166 [0.088, 0.247] |
| Full versus spread | 47 / 21 | +26 | +0.081 [0.025, 0.159] |

The earlier study's estimate for full versus spread was +0.044 points [−0.013, 0.103] at 95%. The new panel supplies stronger evidence for a small increment in this pooled protocol. Full versus M gave +0.247 points [0.172, 0.347] at 95%, with misses declining from 780 to 701. Rank-one correct increased from 31,269 to 31,340. [Paired results](audit/paired.csv) · [Decisions and sensitivity](audit/decisions.csv)

The [secondary comparisons](prior/README.md) use the same probe and template vectors. Full beat the nearest feature line by 32 and PSDA by 50 accepts. Their exploratory pointwise 95% intervals exclude zero. Spread versus the feature line gained six with an interval spanning zero. We selected these contrasts after inspecting their counts. The line already includes the squared projection and an adjustment for enrollment agreement. The [derivation](GEOMETRY.md) explains why the formula alone makes a weak novelty claim.

## Who benefits and who faces more errors?

![Misses and false accepts by enrollment similarity](risk.png)

Each group has 800 templates, 6,400 genuine probes and 25,593,600 impostor comparisons. The group describes the claimed template's two photos. We keep one threshold per method across all groups.

| Enrollment cosine group | M true accepts | Full true accepts | Net | M false accepts | Full false accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lowest fifth | 6,051 | 6,153 | +102 | 2,223 | 4,649 |
| Second | 6,228 | 6,233 | +5 | 2,929 | 3,345 |
| Middle | 6,295 | 6,293 | −2 | 2,699 | 2,255 |
| Fourth | 6,329 | 6,323 | −6 | 2,597 | 1,631 |
| Highest fifth | 6,317 | 6,297 | −20 | 2,348 | 916 |

In the lowest fifth, the observed false accepts per million rose from 86.9 to 181.6. Spread alone already accounted for 4,553 false accepts in that group. In the highest fifth the rate fell from 91.7 to 35.8 per million. The 40 templates with the most false accepts for each score accounted for 6.56% of M's errors and 7.35% of the full score's errors. This is a redistribution by enrollment similarity. Physical yaw and image quality could both contribute to C. [All group totals](audit/risk.csv)

**A separate threshold for every template.** For a fixed enrollment, C is constant. Adding it cannot change the order of probes. We gave each enrollment exactly three false accepts and recalculated its threshold on evaluation impostors. This produces 12,000 total errors, slightly fewer than the pooled budget due to rounding. Compare rows only within this diagnostic.

| Score | True accepts | Fixed / lost vs M |
| --- | ---: | ---: |
| M | 31,253 | — |
| Spread | 31,253 | 0 / 0 |
| Full | 31,274 | 54 / 33 |

The squared projection retained a +21 estimate, +0.066 percentage points. A [secondary paired bootstrap](audit/within.json) gave a 95% interval of **−0.019 to +0.144**. The evidence for separation within a given enrollment remains inconclusive. Only three tail errors set each local threshold, so this diagnostic is noisy. It uses test labels and serves no operational calibration role. [Conditional decisions](audit/conditional.csv)

## Transfer and failure cases

- **Thresholds transferred from the original 2,000-label calibration panel.** M had 31,207 true and 12,198 false accepts, spread had 31,269 and 12,618, and full had 31,299 and 12,711. All remained below the target FAR. Full gained 92 at the cost of 513 extra false accepts. The pointwise interval for the change in FAR includes zero. Equivalent error rates are unproven.
- **Other operating points.** At 1,279 and 127,968 pooled false accepts, full gained 140 and 50 genuine accepts over M. With the first two valid photos the gain was 56 at the primary budget. Transferred full-score thresholds on that selection exceeded the target, with 13,264 false accepts. On the much weaker DigiFace A0, the selected-pair full score lost 43 accepts relative to M.
- **[CFP profiles](profile/README.md).** In the 20 reused draws, adding D² to spread at its old cutoff increased false accepts from 380 to 720. Restoring 19 false accepts per draw cost 151 genuine accepts relative to spread. All 107 newly admitted impostor comparisons were closer to the profile enrollment image. Excluding any one component retained the loss. [Reducing the direction weight](shape/README.md) mitigated the loss. Neither fixed alternative eliminated it.
- **[Recording days](days/README.md).** All four MobileFaceNet methods accepted every genuine probe at the feasible 0.98% FAR. There were only 15 participants. The A0 result reversed with the selection policy.
- **[Simulated enrollment error](mix/README.md).** On the earlier panel, replacing one of two enrollment photos with a different label's photo led full to accept 91.93% of that donor's held-out probes, versus 73.87% for M. This tests a constructed filing error. We have no estimate of its prevalence in real deployments.

## Research decision

Retain the score as a **two-photo baseline** and report the pooled replication together with the risk shift. The experiment establishes a useful pooled decision rule on one collection. It leaves a larger question open. With the same error allowance per template, can independently observed changes of pose distinguish genuine changes from an impostor matching only one view?

A stronger test needs repeated measured movements across sessions, a second strong encoder, and enough identities to estimate the rare impostor tail. The [three-cosine identity](GEOMETRY.md) limits what can be inferred about motion from the current input. Nominal identity separation and exact RGB screening do not settle pretraining overlap, label errors or near duplicates across labels. Keep encoder training and teacher–student transfer on hold.

## Review priorities

1. Compare the [locked plan](PLAN.md) with [scoring and selection](../../studies/axis_audit.py). The primary family excludes the prior-method, five-group and per-template interval follow-ups.
2. Check that all repeated views stay with their owners in the [pooled bootstrap](../../studies/axis_intervals.py) and [per-template bootstrap](../../studies/axis_within.py). Verify [group boundaries](../../studies/axis_budget.py) use calibration labels only for transferred results. A group describes the enrolled column, not the query.
3. Reconcile the [public evidence](../../tests/test_axis_evidence.py) and [group counts](../../tests/test_axis_budget.py). Check whether a claimed improvement uses the same number of false accepts and whether the thresholds use evaluation labels. The aggregate tables permit arithmetic checks without disclosing any photos or embeddings. Exact replay of the raw scores requires the private inputs in [the reproduction guide](REPRODUCE.md).
