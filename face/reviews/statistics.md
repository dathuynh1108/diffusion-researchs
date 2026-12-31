# What the DigiFace comparisons identify

**Keep ArcFace as the single-image reference.** The strongest new evidence concerns how access to other images changes ranking. The data leave the usefulness of a finite walk for encoder training unresolved. In a new negative control, choosing the candidate with *lower average similarity to its 30 nearest references*, without looking at the anchor, wins **80.38%** of Covered near ties. It even beats H3 on the tightest balanced subset. This materially changes how to interpret the 83.52% H3 result.

## 1. Selection explains why a high ranking score needs a stronger control

The [frozen screen](../CONNECTIVITY.md) starts with **ordered genuine pairs**, searches 948 different-person endpoint images per anchor, and retains an impostor close to that positive's cosine. This gives one vote per eligible positive under Nearest. Only 23,944 of 264,000 positives and 9,298 of 24,000 anchors contribute. An anchor can recur with several positives and the same impostor can recur. The primary estimate averages the 25 panel accuracies equally. The target population is an eligible ordered positive inside an 80-person panel. A different number of candidate identities changes eligibility.

Matching two cosines need not match the *candidates*. For example, a difficult genuine view can be isolated in embedding space, whereas a confusing impostor can be close to many images. The matching rule can enrich that asymmetry even when the score gap is tiny or its sign exactly balanced. This is a plausible selection mechanism. The experiment has no independent measure of image quality or the cause of visual similarity.

### New post-hoc check

Let d(x) be mean cosine to x's top 30 references. Rank by −d(candidate) alone. The sign was chosen after viewing the original results. This baseline receives exactly the same references as the graph. Its decision ignores the anchor after the challenge set has been constructed. The original local scaling comparison still contains direct cosine. Here the direct term is removed completely.

| Gallery and subset | Triples | Anchors | Direct | Lower density | H2 | H3 | Weighted centroid | H3 fixes / loses vs lower density |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Covered, Nearest | 23,944 | 9,298 | 51.04% | 80.38% | 83.16% | 83.52% | 91.96% | 4,352 / 3,626 |
| Covered, Tight | 12,727 | 6,054 | 49.57% | 81.43% | 81.46% | 82.27% | 89.58% | 2,132 / 2,054 |
| Covered, Tight bracket | 10,050 | 2,739 | 50.00% | 82.18% | 79.84% | 80.97% | 86.32% | 1,535 / 1,743 |
| External, Nearest | 23,944 | 9,298 | 51.04% | 57.71% | 53.49% | 53.30% | 56.82% | 6,967 / 8,053 |
| External, Tight bracket | 10,050 | 2,739 | 50.00% | 60.26% | 55.34% | 54.54% | 57.33% | 2,614 / 3,269 |

Rates are panel means with half credit for ties. Counts are pooled strict flips. Tight uses an absolute gap below 0.001. Tight bracket takes the closest impostor strictly above and below, both within that gap. The two rows per retained positive are dependent. The number of eligible anchors shrinks with the tighter criteria. Even reversing the original weighted-degree ordering gives 75.24% Covered and 57.05% External on Nearest, exactly one minus each original degree accuracy.

As a second exploratory filter, keep Nearest triples where the two candidate densities differ by less than 0.01. In Covered this leaves 2,262 triples from 1,733 anchors. Lower density falls to 54.52%, H2 scores 89.50%, H3 91.03% and weighted centroid 92.24%. In External the analogous numbers are 4,607 triples, 3,421 anchors, 52.06%, 55.26%, 56.01% and 57.29%. This suggests remaining useful reference evidence on a narrower subset. Each gallery induces its own subset here. Subtracting these two conditional rates would mix coverage and selection. Neither filter causally decomposes the original gain.

## 2. Near ties and the verification threshold

The [verification scorer](../studies/connectivity_rates.py) calibrates on panels 1–12, then scores panels 13–25. Recomputing the direct cutoff gives 0.412707. Among 12,134 Nearest triples in those 13 evaluation panels, **757** put both direct scores within 0.02 of that cutoff. Only **34** put them on opposite sides. Cosine chose the right candidate in 15 of those 34. They cover 33 anchors and only 11 nonempty panels. An accuracy ranking on these 34 would be fragile.

| New evaluation-only subset | Triples | Anchors | Direct | Covered H3 | Covered centroid¹ | External H3 | External centroid¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest and both scores within ±0.02 | 757 | 636 | 52.42% | 83.74% | 94.02% | 48.87% | 51.22% |
| Closest opposite-side impostor within ±0.02 | 1,462 | 1,099 | 59.82% | 85.02% | 94.45% | 53.85% | 56.22% |

¹ Affinity-weighted centroid. All 13 panels contribute to both rows. The second row begins again with all ordered genuine pairs in the window and chooses the closest opposite-side impostor inside the window, dropping the 0.005 near-tie condition. It can change the negative as well as the set of positives. A ranking win still need not change either threshold decision. The [unfiltered rates](../reports/digiface/connectivity/rates.csv) remain the relevant check. Covered H3's 87.65% TAR at 0.08790% achieved FAR and cosine's 87.31% at 0.10180% describe different achieved operating points. External H3's 5.00% TAR illustrates how poorly this standalone score transfers without gallery coverage. No paired uncertainty for those rates was published.

## 3. What survives a statistical audit

- **The frozen H3 contrast is defensible for this screen.** The [graph construction](../studies/connectivity.py) has no identity-mask input or endpoint-to-endpoint links. Reference normalization still uses all endpoint embeddings jointly. Weighted centroids compare normalized neighborhood averages and implicitly use the full reference Gram matrix, so they are a strong relational control without a sparse walk. A win against raw cosine alone cannot establish that reference-to-reference transitions are needed.
- **The sampling unit was handled appropriately for the primary comparison.** Recomputing the 18 contrasts from [panels.csv](../reports/digiface/connectivity/panels.csv) with the same 10,000 paired draws of 25 whole panels gives the published simultaneous radius of 2.511 percentage points. H3 beats cosine on 25/25 Covered panels and 15/25 External. Dropping any one Covered panel leaves H3 minus cosine between +32.31 and +32.63 points, and H3 minus weighted centroid between −8.66 and −8.23. H3 beats H2 in 13/25 Covered panels with a simultaneous interval of [−2.14, +2.88] points. There is no demonstrated incremental benefit of this third step. These approximate bands condition on one encoder, with only 25 independent groups. None covers the new diagnostics in this memo.
- **The crossover measures a joint intervention.** The [swap code](../studies/connectivity_swap.py) keeps 40 donor identities and replaces 40 others. On 12,059 opposite-half triples, H3 followed coverage on 9,977 (82.73% pooled, 82.91% panel mean), opposed it on 51 and was always correct on only 1,472. The centroid followed coverage on 4,978 (41.28% pooled). The intervention changes anchor and genuine coverage together, swaps many bystanders, and uses donors shared with other panels. It shows sensitivity to this whole gallery replacement. It cannot isolate a candidate's membership effect, a particular edge, or an appearance attribute. Treat the post-hoc rotation descriptively.
- **The [77-epoch comparison](../reports/digiface/positive77/README.md) asks a different question.** The trained positive selector uses labels and eight same-person views. At evaluation each encoder supplies a single-image embedding. The connectivity study supplies a frozen A0 with additional references at evaluation. Their effect sizes describe different information budgets. On the reserved panel, Residual gained 32/45,000 genuine accepts and 328/49,950,000 false accepts relative to A0. This is +0.071 percentage points TAR with simultaneous bounds [−0.413, +0.556]. At an equal test false-accept budget its gain is 19/45,000 or +0.042 points. That comparison uses test labels. The [paired resampling](../studies/paired_test.py) recalibrates separately each draw, uses one owner's multiplicity for a genuine pair and both owners' product for an impostor pair. This addresses identity dependence conditional on the models. One training seed, a shared warmup, small AMP skip differences and a previously examined earlier panel leave seed variability and external transfer open. The score-tail shift describes the threshold arithmetic. It does not identify the training mechanism.

## 4. Recommended decisions in order

1. **Make the next screen difficult for candidate-only rules.** Freeze two separate estimands before using fresh identities. Keep all pairs for verification. For the mechanistic challenge, match both cosine and candidate density, balance direct and density ordering, and report eligibility. Include reversed degree, lower density, H2 and weighted centroid. Freeze any calibration or learned combination on development data. Test the increment from H3 over those controls using paired independent panels and report retained denominators.
2. **Isolate gallery coverage.** Within each independent panel keep a common background and add or omit extra references for each of the two identities in a balanced 2×2 design. Replace each omitted identity with a fixed disjoint donor. Use the same triples across the four cells. Separate same-person reference availability from the number of references and avoid donor reuse across panels. Anchor and genuine candidate share an identity, which limits claims even in this design.
3. **Verify transfer before scaling training.** Compare small matched updates from shared snapshots against ArcFace alone and a weighted-centroid selector. Score on disjoint images and separate development identities, with raw cosine and no extra evaluation gallery. If promising, repeat the best candidate and controls across matched training seeds on a new identity-disjoint cohort, including real imagery. Prespecify a practical TAR gain, an achieved FAR tolerance and precision requirements. Report seed results alongside paired identity intervals.

## Reproduction

The [new diagnostic](../studies/density_check.py) reuses the verified private frozen cache from [E1/E2](../CONNECTIVITY.md). It reads neither new archives nor test-time labels during score construction. From the repository root run the following with a fresh output path.

```sh
python -m face.studies.density_check
python -m pytest -q face/tests/test_density_check.py face/tests/test_connectivity.py
```

The default output is `runs/face-connectivity-v1/density.csv`. Compare with [the aggregate rows](density.csv). Counts pool all panels. Panel means exclude empty panels and report the nonempty count explicitly. All checks added here are exploratory and reuse the same data as the original screen.
