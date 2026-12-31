# Reference support intervention on disjoint identities

This plan fixes an internal replication after the exploratory part 4 review and before scoring the remaining part 2 subjects. Its purpose is to test one proposed mechanism in **face verification**. It does not rank new training recipes. No model changes.

## Fixed sample

Use the same A0 seed 43 epoch 77, preprocessing and 20-view sampling rule as [E1/E2](../CONNECTIVITY.md). From subject numbers 2000–3999, exclude both 500-person cohorts assigned by the seed-2027 shuffle in [prepare_eval](../studies/prepare_eval.py). Verify folder membership, prior fingerprints and decoded RGB disjointness against the 7,000-person inventory. This yields 1,000 people outside the documented training, prior verification and discovery sets. Do not use subjects 8000–9999.

Permute these 1,000 sorted subjects with NumPy default_rng(9941). Divide into ten independent panels of 100 identities, each with 80 endpoint identities plus 20 donor identities. In order, draw one Nearest triple uniformly per eligible anchor identity (absolute gap < 0.005, closest impostor per ordered positive). Use this same triple for all scoring rules and all conditions. Count missing identities. No balancing by sign. The outcome is accuracy at selecting the genuine candidate, giving half credit for ties.

## One-slot intervention

The panel's 960 endpoints stay fixed. Use eight disjoint references for each of 78 background endpoint identities, leaving out the genuine and impostor identities of this triple. Fill the other two slots with eight images per person, always giving 640 references.

- Slot 1 holds either the genuine identity or a random donor A.
- Slot 2 holds the impostor identity, a random baseline donor B, another random donor C, or donor M whose maximum reference cosine with the anchor comes closest to the impostor's. Draw A, B and C without replacement. Select M among the remaining 17. Report residual mismatch. The primary sham is random C.
- Score all eight conditions with the unchanged graph. Labels assign interventions only. Recompute neighbors and degrees after each change. Also evaluate a kernel whose reference degrees exclude the endpoints.

## Primary decisions

With the genuine slot **absent**, define harm as accuracy with C minus accuracy with the impostor. For H3, the score is the probability of arriving at each candidate in three steps with reference-only intermediates. The factorization is H3(a,b) = d(b) B3(a,b). The candidate mass d is its sum of top-30 reference affinities. Removing it keeps the graph fixed.

1. Does raw H3 suffer more harm than zero?
2. Does dividing H3 by the candidate mass reduce this harm? Compare harm(H3) minus harm(B3) on the same panels.
3. Does B3 still suffer more harm than zero?

Use equally weighted panel means for each contrast. Apply a one-sided exact sign test on the direction across ten independent panels, excluding exact zero contrasts, then Holm adjustment across the three tests at family level 0.05. This assesses the direction across panels, not a confidence interval on the mean. Report the empirical differences even for a failed test. Comparisons with matched donors, fixed genuine support, centroids, density-only, symmetric or four-step scores and reference-only normalization are descriptive.

## Verification stress test

Freeze all thresholds from the **seed-43 part 4** audit, using the original 12 calibration panels. Apply each method's Covered cutoff to all new reference conditions. Additionally show separately calibrated cutoffs learned on part 4 under the corresponding coverage when available. No part 2 labels set thresholds. Compare pooled TAR and achieved FAR for unfiltered directed endpoint pairs in three conditions. Covered uses all 80 endpoint subjects. Half uses the first 40 and 40 subjects from the next panel. External uses the next panel's 80 subjects. Rotate cyclically within the replication set only. These pooled checks reuse reference subjects and have no independent-panel significance claim.

A decrease in matched-triple harm alone cannot establish a usable solution. A candidate must also preserve the direct cosine verification baseline under missing support at comparable FAR. Even then, transferring a reference-assisted rule into the single-image encoder would require its own experiment.
