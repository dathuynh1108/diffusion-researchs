# Two copies can pass a two-reference gate

**Duplicating four distinct references made the verifier more confident it had support, while moving graph scores away from their calibration.** With an entirely unrelated gallery, the number of endpoints passing the gate rose from 51 to 173 of 9,600. This increase occurred in all ten panels. It routed 2,982 ordered impostor comparisons through the gallery instead of 168. Routed comparisons are distinct from accepted impostors.

[Aggregate rates](rates.csv) · [Per-panel counts](panels.csv) · [Frozen cutoffs](../../routing/depth/rates.csv) · [Implementation](../../../studies/distance_redundancy.py)

## What changed when the images stayed the same?

The gate requires two reference scores of at least 0.5254714114018662. With every vector duplicated, the runner-up equals the original maximum. We checked this equivalence for every endpoint. The graph also changes because copies take neighbor slots at fixed k = 30.

| Gallery per person | Covered passes | Half passes | External passes | Covered H3 static TAR / FAR | Matched TAR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight distinct | 9,056 | 4,559 | 97 | 92.18 / 0.0682 | 92.42 |
| Four distinct, one per block | 8,346 | 4,182 | 51 | 89.53 / 0.7450 | 88.88 |
| Four repeated twice | 9,152 | 4,652 | 173 | 47.69 / 0.0045 | 91.70 |
| Four with one near copy each | 9,147 | 4,646 | 165 | 48.05 / 0.0045 | 91.69 |
| Four distinct, first two blocks | 8,379 | 4,212 | 54 | 90.36 / 0.4490 | 89.43 |

Rates are percentages. Against four distinct views, repetition reduced static H3 fixed TAR and improved its matched TAR in all ten covered panels. The methods differ sharply in their response to the same duplication.

| Covered score | Four distinct TAR / FAR | Four repeated twice TAR / FAR | Matched TAR, four → repeated |
| --- | ---: | ---: | ---: |
| Cosine | 88.48 / 0.1026 | 88.48 / 0.1026 | 88.48 → 88.48 |
| Weighted centroid | 89.25 / 0.0600 | 91.01 / 0.0588 | 89.36 → 91.67 |
| Symmetric H2 | 89.48 / 0.1075 | 80.72 / 0.0054 | 89.48 → 91.95 |
| Symmetric H3 | 88.75 / 0.0425 | 88.15 / 0.0133 | 89.25 → 92.08 |

**Separating the mechanisms.** With copies only at the gate, covered static H3 reached 94.09% TAR at 1.1833% FAR. With copies only in scoring, it fell to 55.87% TAR at 0.0142% FAR. Both changes in false accepts point away from the original calibration in opposite directions.

**Remedy and limit.** Removing exact duplicates before both steps restored the four-view gate, every score matrix and every decision count exactly across 30 panel and gallery combinations. Four-view static H3 still exceeded the nominal 0.1% FAR more than sevenfold. Calibration should be checked independently for the intended reference count and redundancy. Exact deduplication cannot remove small perturbations.

## Reproduction

Run `python -m face.studies.distance_redundancy --output runs/redundancy` with two BLAS threads. This exploratory replay used the frozen CPU part 5 A0 cache, seed 5703 panels and part 4 eight-view thresholds. Each condition uses 105,600 directed genuine and 9,100,800 directed impostor pairs per gallery regime. The matched ROC diagnostic uses test labels to match cosine's 9,336 false accepts across panels, preserving each panel's budget.

Four views use every other reference, starting with the first. Near copies add independent orthogonal noise to reach cosine 0.999 in embedding space with seed 5704. They simulate redundancy without generating images. Filename blocks do not identify attributes. The two-block comparison fixes one subset and cannot establish a benefit of lower visual diversity.
