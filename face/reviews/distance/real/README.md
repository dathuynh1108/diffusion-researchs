# Does the gallery effect transfer to real images?

**The direction of the two-step distance bias repeated. Its magnitude and the baseline changed sharply.** The frozen DigiFace model reached only 7.86% true accepts at 0.112% false accepts in this real-image pilot. The strongest raw result with full support came from symmetric H2. Its advantage over direct cosine disappeared at half coverage when we matched false accepts.

[Plan fixed before real scoring](../REAL_PLAN.md) · [Sampling audit](metadata.json) · [Calibration](calibration.csv) · [Results](summary.csv) · [Panel counts](panels.csv) · [Swaps](swap.csv) · [Complementary galleries](crossover.csv)

## Which images and encoder?

We used the same A0 seed 43, epoch 77 checkpoint trained on DigiFace throughout. The images come from a private local copy of the MS1MV2 **training** archive. This is an exploratory transfer test on a sampled subset. It supplies no official benchmark number or estimate of ArcFace trained on real faces.

The [reader](../../../studies/distance_real_data.py) verifies the archive digest, index, identity ranges, image keys and labels. Of 85,742 archive labels, 76,229 had at least 20 records. Seed 7301 set the label order and the order of records per label. The first extraction attempt encountered a label without enough distinct decoded images and stopped before scoring. The retry filled exhausted slots in place from the next unused labels in the same permutation. Two labels needed replacement. Within 57 retained labels, 68 repeated images were skipped. All 64,000 decoded 112 × 112 RGB arrays were distinct. We used the original evaluation transform, $(x-127.5)/127.5$, without flips, in evaluation mode and checked unit norms. Exact pixel checks cannot detect near duplicates, shared media or identity aliases.

Calibration and evaluation each had 1,600 disjoint labels in ten groups. Each group used the [same layout as DigiFace](../README.md), with 80 endpoint identities and 80 potential donors. We calibrated score thresholds at 0.1% FAR on represented galleries. Separately, the second-neighbor cutoff 0.737919 allowed 96 of 9,600 endpoints through on unrelated calibration galleries. Both were frozen for evaluation. Only 562 of 9,600 endpoints passed with full coverage and 323 with half. The routed method could modify just 1,380 of 105,600 genuine decisions with full coverage and 674 with half.

## Verification on all pairs

Rates are percentages. Each cell compares full and half coverage on the same 105,600 genuine and 9,100,800 impostor directed comparisons. The first two columns use the fixed raw thresholds. The last two columns give TAR on evaluation ROC curves with 10,192 false accepts, matching each panel's direct count. Routed ROC uses the fallback from the [main study](../README.md) and changes only eligible decisions.

| Score | Full raw TAR / FAR | Half raw TAR / FAR | Raw matched TAR full / half | Routed matched TAR full / half |
| --- | ---: | ---: | ---: | ---: |
| Cosine | 7.86 / 0.112 | 7.86 / 0.112 | 7.86 / 7.86 | 7.86 / 7.86 |
| Centroid | 3.68 / 0.085 | 3.54 / 0.170 | 4.31 / 3.19 | 7.77 / 7.80 |
| Symmetric H2 | 11.56 / 0.105 | 6.30 / 0.069 | 11.74 / 7.63 | 7.93 / 7.90 |
| Symmetric H3, α = 0 | 7.23 / 0.109 | 4.32 / 0.083 | 7.31 / 4.93 | 7.85 / 7.87 |
| D₂, α = 0 | 1.97 / 0.092 | 3.19 / 0.325 | 2.35 / 1.98 | 7.65 / 7.75 |
| D₂, α = 1 | 6.49 / 0.107 | 9.17 / 0.576 | 6.70 / 4.39 | 7.61 / 7.76 |
| Reference-only D₂, α = 1 | 6.67 / 0.111 | 6.14 / 0.212 | 6.94 / 4.63 | 7.64 / 7.77 |

Thirteen of the 36 raw distance rules at times 1, 2, 3, 4, 8 and 16 beat the weak raw centroid at both coverages with matched budgets. **None beat direct cosine at either coverage.** None beat the identically routed centroid at both coverages. The routed H2 advantage over cosine amounts to just 74 additional directed true accepts with full coverage and 40 with half at the ROC budgets. With frozen cutoffs, routed H2 gave 7.82% / 0.093% and 7.83% / 0.104% TAR / FAR. The apparent ROC gain needs independent validation.

## Interventions and domain shift

The 87,311 near ties gave 50.61% cosine accuracy averaged over panels. On one sampled triple per eligible anchor identity, 800 in total, cosine scored 51.38%. D₂ at α = 1 scored **63.63% with only the impostor represented and 42.25% with only the genuine identity represented**. The ordering held on all ten panels. H3 at α = 0 scored 29.06% and 63.00% respectively. Even centroid changed direction relative to DigiFace, scoring 60.13% and 49.38%. See the [decision-level control](../decisions/README.md) for the same verification pairs before and after removing support.

The additional symmetric H2 one-slot control scored 45.69% with only the impostor represented and 66.81% with only the genuine identity represented. The sham-minus-impostor difference fell from 38.76 percentage points on DigiFace to 2.44 here. The directions or magnitudes of all support effects should be checked again with a real-image encoder.

The [direct-score audit](shift.csv) reproduces both cosine baselines without a graph. Median genuine cosine fell from 0.639 on DigiFace to 0.429 on this sample, while median impostor cosine rose from 0.0001 to 0.238. The 99.9th percentile of impostor cosine rose from 0.414 to 0.662. This leaves most genuine comparisons below the real-image cutoff of 0.658.

As an exploratory control, subtract the mean embedding of the 32,000 calibration images, normalize again and recalibrate cosine on those same calibration panels. The norm of the mean vector on the evaluation side fell from 0.492 to 0.024. TAR **fell** to 5.85% at a higher FAR of 0.124%. A common offset alone does not explain the gap. These data cannot separate differences in pose, image quality, training scale, alignment and label quality.

Before drawing conclusions about real-world utility, repeat the frozen comparison with a strong real-image encoder on an independently sourced evaluation set with audited training overlap. Follow the [benchmark plan](../../../BENCHMARK_PLAN.md).

## Reproduction

Use the existing private archive and verified manifest, the pinned A0 checkpoint and the private DigiFace routing cache. Run from the repository root with four BLAS threads and fresh output directories.

```powershell
python -m face.studies.distance_real_data
python -m face.studies.distance_real
python -m face.studies.distance_shift
```

The local extraction and one-slot swaps used CUDA. All full-grid score matrices use CPU float64. The private cache under `runs/face-distance-v1/real_data` contains embeddings. Only aggregate results and provenance are published.
