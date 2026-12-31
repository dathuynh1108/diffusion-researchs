# What changes when the gallery gains eight images of the impostor?

**On 536 held-out near ties without extra photos of the genuine person, replacing a random donor with the impostor reduced three-hop ranking accuracy from 48.69% to 7.44%.** Removing the candidate's explicit weight reduced this penalty from 41.25 to 23.79 percentage points. The effect changed direction for the adjusted score when the gallery already contained photos of the genuine person. Neither score preserved ArcFace verification performance across gallery conditions.

[Frozen replication plan](../REPLICATION_PLAN.md) · [Exploratory panels](discovery.csv) · [Disjoint panels](disjoint/support.csv) · [Primary decisions](disjoint/primary.csv) · [Provenance](disjoint/metadata.json)

## One replacement at a time

We froze ArcFace A0 at epoch 77, seed 43. The exploratory run reused 2,000 DigiFace part 4 subjects. The replication used the remaining 1,000 part 2 subjects after excluding both previous 500-person cohorts. The inventory check covered 8,000 distinct identities and 140,800 distinct decoded images. Both runs use the same encoder and synthetic data source.

Each 100-person panel has 80 endpoint identities with 12 images each and 20 potential donors. For each ordered genuine pair, find the impostor whose cosine to the anchor is closest to the genuine cosine, requiring an absolute gap below 0.005. Sample one such triple uniformly per eligible anchor identity. Discovery retained 1,099 of 1,600 identities across 20 panels. Replication retained 536 of 800 across ten panels. Give each panel equal weight and each tie half credit. This sampling gives one vote per eligible identity within a panel, unlike the [earlier per-positive screen](../../reports/digiface/connectivity/README.md).

Keep the 960 endpoints and 78 background reference identities fixed for each triple. Each gallery contains 640 separate photos, eight per identity. The first open slot holds the genuine identity or a donor. In the second slot, compare a random replacement donor C with the actual impostor. Both replace the same baseline donor B. Recompute all neighbors and weights after each swap. **Harm** is accuracy with C minus accuracy with the impostor, in percentage points. Positive harm means the impostor photos made ranking worse.

## Frozen test with genuine support absent

Raw H3 uses three steps through two reference images. For candidate b, its [factorization](../path_math.md) is H3(a,b) = d(b) B3(a,b), where d(b) sums its 30 strongest reference affinities. B3 (`h3_flat`) divides out this explicit factor on the same graph. The remaining score still depends on which references are present.

| Contrast | Discovery, pp | Replication, pp | Positive replication panels | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| H3 harm | +43.97 | +41.25 | 10/10 | 0.00293 |
| Harm reduction from H3 to B3 | +20.02 | +17.46 | 10/10 | 0.00293 |
| Remaining B3 harm | +23.95 | +23.79 | 10/10 | 0.00293 |

The three planned one-sided exact sign tests assess direction across independent replication panels. Each unadjusted p is 1/1,024. Holm adjustment covers these three tests only. The tests do not quantify uncertainty in the size of the mean change. All other comparisons below are descriptive.

### The reversal with genuine support

| Replication score | Genuine absent, donor → impostor | Harm, pp | Genuine present, donor → impostor | Harm, pp |
| --- | ---: | ---: | ---: | ---: |
| Direct cosine | 52.39% → 52.39% | 0 | 52.39% → 52.39% | 0 |
| H3 | 48.69% → 7.44% | +41.25 | 96.98% → 86.94% | +10.04 |
| B3 | 52.47% → 28.68% | +23.79 | 82.66% → 96.02% | −13.36 |
| Weighted centroid | 54.97% → 36.28% | +18.69 | 79.86% → 97.83% | −17.98 |

With the genuine identity already represented, adding the impostor **helped** B3 and the weighted centroid in all ten panels. Raw H3 still lost accuracy in all ten. The same reversal appeared in discovery for B3 (−14.56 points) and the centroid (−15.43). Replacing reference degrees with reference-only degrees still left +42.73 points of raw harm without genuine support.

An alternative donor targeted the impostor's maximum anchor-to-reference cosine among 17 available identities. The mean absolute mismatch fell from 0.2478 for random C to 0.0712. Raw harm remained +40.37 points and B3 harm +23.15 without genuine support. This imperfect control matches one statistic. The intervention changes identity availability and local geometry together. It cannot identify a specific visual attribute or separate anchor coverage from genuine-candidate coverage.

## Held-out verification under changing coverage

Use **all** directed within-panel comparisons, 105,600 genuine and 9,100,800 impostor pairs per condition. Covered includes every endpoint identity. Half replaces 40 with subjects from the next panel. External replaces all 80. The rotated galleries share people across panels, so these rates have no independent-panel significance claim.

The [part 4 calibration](paths/rates.csv) used the first 12 original panels at target FAR 0.1%. Each cell below gives **TAR / achieved FAR in percent** on part 2, using the corresponding gallery's precomputed cutoff. No part 2 labels set thresholds. The [complete table](disjoint/rates.csv) includes exact cutoffs, counts and the separate fixed-Covered-cutoff stress test.

| Score | Covered cutoff | Covered | Half | External |
| --- | ---: | ---: | ---: | ---: |
| Direct cosine | 0.412707 | 88.16 / 0.1046 | 88.16 / 0.1046 | 88.16 / 0.1046 |
| Weighted centroid | 0.524774 | 95.08 / 0.1003 | 46.88 / 0.1057 | 23.75 / 0.0808 |
| H3 | 0.00193355 | 88.28 / 0.0850 | 32.10 / 0.1023 | 4.83 / 0.0714 |
| Symmetric H3 | 0.000873693 | 95.32 / 0.0925 | 47.86 / 0.0854 | 6.69 / 0.0758 |
| B3 | 2.26896 × 10⁻⁸ | 94.84 / 0.0817 | 9.09 / 0.0948 | 5.71 / 0.0904 |
| Unit-diagonal H4 | 0.177121 | 94.29 / 0.0852 | 52.43 / 0.1117 | 20.59 / 0.0934 |

Keeping the Covered B3 cutoff on External gives an apparently strong 92.33% TAR alongside **18.65% FAR**. The External-specific cutoff of 4.03273 × 10⁻⁷ lowers FAR to 0.0904% with only 5.71% TAR. A score can reduce the matched ranking penalty and still fail verification. Retain direct cosine for single-image verification. These results measure reference-assisted inference with one frozen encoder. Any benefit from transferring such evidence into training requires a separate experiment.

## Reproduce

From the repository root, use the [private E1/E2 cache and inputs](../../CONNECTIVITY.md) and the original DigiFace part 2 archive. Use fresh output paths. The last command reads the part 4 cutoffs written by the second command.

```sh
python -m face.studies.support_swap --device cuda
python -m face.studies.path_audit
python -m face.studies.support_replication --device cuda
```

The scripts write to `runs/face-review-v1/`. The file `support.csv` at that root is published here as `discovery.csv`. The [replication code](../../studies/support_replication.py) verifies the checkpoint, source archive and earlier inventory. The [swap code](../../studies/support_swap.py) implements all eight conditions.
