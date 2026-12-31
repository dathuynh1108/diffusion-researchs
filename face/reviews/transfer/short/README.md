# Sixty consecutive updates

**The near-tie gains in gallery scoring did not carry over convincingly to single-image verification.** Across 6,750 genuine pairs, the symmetric three-hop selector accepted four more than the continued ArcFace control at separately calibrated cutoffs. At exactly the same false accept count it matched the weighted centroid and uniform selection. Its gain relative to the unmodified starting checkpoint was one genuine acceptance at the calibrated point.

This is the [planned exploratory restart](../../SHORT_PLAN.md) after the separate 30-epoch A0 run, seed 43. All ten branches and a replay ran 60 consecutive steps at 0.001, for **660 SGD updates** including the replay. The teacher and its 60 sets of choices were frozen at the start. Each step used a fresh 16 × 8 training batch, with two disjoint sets of eight reference views per person for selection. Branches began at the same encoder, classifier, normalization buffers and saved momentum. The auxiliary gradient was set to 10% of the current ArcFace norm before global clipping. Even if a graph ordered the two candidates incorrectly, the label supplied the correct training direction.

## Verification without reference images

The development cohort was divided into 150 calibration and 150 other evaluation identities. Ten photos per person yield 6,750 genuine and 1,117,500 impostor unordered comparisons on each side. The operating threshold for each branch used the calibration side at target FAR 0.1%. The rightmost column uses the evaluation ROC and admits exactly 1,117 impostor pairs for every row. It measures ordering only.

| Training rule | True accepts | False accepts | TAR (%) | FAR (%) | Same-budget TAR (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial, zero updates | 5,091 | 1,120 | 75.422 | 0.10022 | 75.393 |
| A0 | 5,088 | 1,125 | 75.378 | 0.10067 | 75.319 |
| Uniform eligible | 5,089 | 1,112 | 75.393 | 0.09951 | 75.422 |
| Hardest direct | 5,089 | 1,115 | 75.393 | 0.09978 | 75.393 |
| Weighted centroid | 5,090 | 1,117 | 75.407 | 0.09996 | 75.422 |
| Labeled prototype | 5,092 | 1,118 | 75.437 | 0.10004 | 75.437 |
| H2 | 5,091 | 1,131 | 75.422 | 0.10121 | 75.378 |
| H3 | 5,090 | 1,125 | 75.407 | 0.10067 | 75.407 |
| Symmetric H3 | 5,092 | 1,122 | 75.437 | 0.10040 | 75.422 |
| Normalized H4 | 5,087 | 1,113 | 75.363 | 0.09960 | 75.407 |
| Rewired H3 | 5,090 | 1,118 | 75.407 | 0.10004 | 75.407 |
| A0 replay | 5,088 | 1,125 | 75.378 | 0.10067 | 75.319 |

With 2,000 paired identity bootstrap samples and recalibration, symmetric H3 minus A0 was +0.059 percentage points [−0.119, +0.237] and symmetric H3 minus centroid was +0.030 [−0.089, +0.148]. H4, promising on one update from this checkpoint, reached −0.015 [−0.134, +0.222] relative to A0. The A0 replay produced zero maximum absolute difference in development features. Replay agreement checks numerical repeatability. It gives no measure of seed variability.

These intervals are pointwise and conditional on one training stream. The same development people contributed to the one-step study. A small restart on a completed schedule has limited power to detect gains that might emerge under a new full training recipe. The prespecified criteria for escalation were not met.

[Counts and cutoffs](rates.csv) · [Contrasts](contrasts.csv) · [Step diagnostics](updates.csv) · [Selection diagnostics](choices.csv) · [Provenance](metadata.json)
