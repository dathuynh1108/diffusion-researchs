# Can endpoint statistics alone change the ranking?

**Yes.** On the [E1/E2 panels](../reports/digiface/connectivity/README.md), symmetric score normalization raised the fraction of correctly ranked near ties from 51.04% to 72.35% with same-person references. It uses direct cosine and two means and standard deviations. It never compares two reference images or needs their identities.

| Reference gallery | Method | Nearest | Tight bracket | Unfiltered TAR | Actual FAR |
| --- | --- | ---: | ---: | ---: | ---: |
| Either | Direct cosine | 51.04% | 50.00% | 87.31% | 0.10180% |
| Covered | S-norm | 72.35% | 67.27% | 89.73% | 0.10564% |
| Covered | Adaptive S-norm | 64.01% | 41.73% | 91.32% | 0.09734% |
| Covered | Weighted centroid | 91.96% | 86.32% | 94.59% | 0.09977% |
| External | S-norm | 55.39% | 54.94% | 86.79% | 0.09402% |
| External | Adaptive S-norm | 55.28% | 54.00% | 85.46% | 0.10280% |
| External | Weighted centroid | 56.82% | 57.33% | 22.63% | 0.07632% |

Covered adaptive S-norm ranks fewer tight brackets correctly than direct cosine yet accepts more genuine comparisons at a slightly lower measured FAR. With external references, all three context methods rank more near ties correctly than cosine while accepting fewer genuine comparisons at their respective thresholds. A ranking result on this selected slice cannot establish a low-FAR verification gain.

## Design and limits

For a pair with direct score $s$, each endpoint contributes $(s-\mu)/\sigma$ using its own distribution of reference similarities. Average the two contributions. S-norm uses all 640 images and adaptive S-norm uses the largest 30 scores **per endpoint**, with population standard deviation. No coefficient is learned. The Covered cohort contains eight additional images per endpoint identity, so it mixes mated and non-mated scores. Only External supplies a disjoint impostor cohort. See the [prior work review](cohort_prior.md).

This post-hoc control reuses the frozen ArcFace seed 43 and [matching protocol](../CONNECTIVITY.md). Nearest selects 23,944 ordered triples with absolute cosine gap below 0.005. Tight bracket uses 10,050 comparisons with one negative on each side within 0.001, forcing cosine to win half on that subset. Ranking averages 25 panels equally with half credit for ties. Unfiltered verification calibrates each method and gallery independently on panels 1–12 at FAR 0.1% and scores all 137,280 directed genuine and 11,831,040 directed impostor pairs on panels 13–25. Achieved FAR varies. Rates are descriptive and conditional on this synthetic cohort.

Run `python -m face.studies.cohort_check` from the repository root with the private E1/E2 cache. [Aggregate output](cohort.csv) includes all five matching rules, counts, thresholds and rates. The four cosine and centroid rate rows and their 20 panel-mean ranking estimates reproduce the original study exactly.
