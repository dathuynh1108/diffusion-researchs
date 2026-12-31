# Do the same verification decisions survive a gallery swap?

**Removing the evaluated identities' reference images changed 90.92% of genuine decisions for raw symmetric H3 on DigiFace.** Changing only unrelated donors changed 0.23%. Gating reduced these figures to 3.86% and 0.09%. On MS1MV2 the corresponding raw rates were 7.86% and 1.45%. The frozen encoder already missed most genuine pairs there, leaving fewer accepted pairs to lose.

## Intervention

This exploratory check reuses the [synthetic](../PLAN.md) and [real-image](../REAL_PLAN.md) evaluation splits. Each source has ten panels shuffled with seed 5703. Score all 960 endpoints from 80 identities against 640 references using 30 neighbors. Then take **every directed non-self pair among the first 40 identities**, with no cosine filter. Each source contributes 52,800 genuine and 2,246,400 impostor comparisons. Reverse directions share images.

- **Half** includes eight references for each of the first 40 identities and eight for each of the last 40 donors.
- **Opposite** replaces the first 40 identities with the other 40 endpoint identities. It keeps the same donors.
- **Placebo** keeps the first 40 identities and replaces the donors with the first 40 donors.

Each domain keeps its own previously calibrated Covered cutoffs at target FAR 0.1%. Raw decisions use the method on every pair. Gated decisions use it when both endpoints pass the second-nearest reference cosine cutoff (0.52547 on DigiFace and 0.73792 on MS1MV2). Otherwise they fall back to direct cosine. Eligibility is recomputed after each swap. No cutoff is refit.

## Fixed decisions

All rates below are percentages. Arrows show Half → Opposite. Flip rates count every changed decision within its class, including changes that cancel in the net rate. The last two columns compare the same starting gallery with each replacement.

| Source and score | TAR | FAR | Genuine flips, opposite / placebo | Impostor flips, opposite / placebo |
| --- | ---: | ---: | ---: | ---: |
| DigiFace cosine | 87.727 → 87.727 | 0.101 → 0.101 | 0 / 0 | 0 / 0 |
| DigiFace symmetric H3 | 95.019 → 4.110 | 0.107 → 0.065 | 90.924 / 0.227 | 0.162 / 0.008 |
| DigiFace gated symmetric H3 | 91.492 → 87.735 | 0.095 → 0.101 | 3.864 / 0.091 | 0.106 / 0.005 |
| DigiFace distance, t=2, α=1 | 65.962 → 99.019 | 0.238 → 95.321 | 33.686 / 3.341 | 95.099 / 0.141 |
| MS1MV2 cosine | 8.481 → 8.481 | 0.119 → 0.119 | 0 / 0 | 0 / 0 |
| MS1MV2 symmetric H3 | 8.280 → 0.481 | 0.152 → 0.042 | 7.860 / 1.451 | 0.133 / 0.072 |
| MS1MV2 gated symmetric H3 | 8.523 → 8.451 | 0.122 → 0.116 | 0.133 / 0.057 | 0.019 / 0.015 |
| MS1MV2 distance, t=2, α=1 | 8.992 → 9.833 | 0.262 → 1.024 | 10.280 / 5.432 | 1.090 / 0.319 |

For raw symmetric H3, DigiFace lost 48,004 true accepts and gained four. It lost 2,298 false accepts and gained 1,350. The low resulting FAR accompanies near-total rejection of genuine pairs. The α=1 distance exhibits the opposite failure. Its Opposite FAR ranged from 91.63% to 98.90% across the ten synthetic panels. That extreme did not reproduce on MS1MV2.

Both interventions change 40 reference identities. Opposite also changes which **other endpoints** are represented, so its effects include batch-level normalization. The placebo measures sensitivity to this donor swap only. Gated outcomes combine changes to scores and eligibility. These results address fixed operating decisions on one encoder, with one swap of each type per panel.

[Pooled counts](summary.csv) and [panel counts](panels.csv) include all seven scores, both routing policies and both replacements. Each row starts from Half. Lost and gained refer to acceptances, net is gained minus lost, and CSV rates are fractions. Direct decisions were invariant. Full-grid recomputation reproduced Opposite counts for every method and policy on panel one of both sources.

Run `python -m face.studies.distance_decisions --output runs/face-distance-v1/decisions` from the repository root with both verified private caches, frozen calibration artifacts and a fresh output path. [Implementation](../../../studies/distance_decisions.py) · [Tests](../../../tests/test_distance_decisions.py)
