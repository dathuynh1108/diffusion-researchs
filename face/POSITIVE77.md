# Do finite walks improve verification beyond positive weighting?

[Prior pilot](reports/digiface/residual/README.md) · [Literature review](POSITIVE_LITERATURE.md)

## Decisions fixed before evaluation

This is a new **77-epoch** run, with 150 training batches per epoch. The earlier 30-epoch optimizer had already decayed to zero. A0 starts from scratch with the long cosine schedule. At epoch 2 the other arms fork the same encoder, classifier, optimizer, learning-rate scheduler and AMP state. Seed 43 differs from seed 42 used in the residual pilot. It has appeared in older A0–A7 studies. One seed cannot establish reproducibility across training randomness.

The training pilot is unchanged at 1,400 people and 44,800 images. Each batch contains 16 people with eight distinct views each. A full run attempts 11,550 updates or 1,478,400 image slots, equivalent to 33 passes by image count. Identities are sampled with replacement across batches. Each encoder outputs a single normalized 512-dimensional vector for direct cosine verification.

The central comparison is **Residual minus Degree**. Both use the same kernel, remove the anchor from the destination distribution, subtract the one-hop transition and keep positive gains. The only change is finite versus stationary destinations. A second question is whether replacing a per-anchor reference with a shared positive reference helps. Its direct comparison is **Pooled minus Cosine**.

Use the final checkpoint of every arm, without choosing a winner or stopping at a development peak. Use all five trained arms on both panels. The primary panel uses the reserved part-3 identities. The earlier part-2 panel gives a bridge to the pilot. On each panel separately, use simultaneous 95% bands over all seven TAR contrasts. The bands condition on the fitted models. They do not account for training randomness or the full history of exploratory decisions.

| Claim | Required evidence in the primary panel |
| --- | --- |
| Useful finite paths | Residual beats Degree and Cosine, and also beats A0 |
| Useful pooling | Pooled beats Cosine and A0 |
| Useful generic positive weighting | A direct control beats A0 |
| Robust practical improvement | Repeat with independent training seeds, retain the gain at comparable false accepts and confirm transfer beyond this synthetic setting |

For the first three rows, require the lower end of the simultaneous TAR band to exceed zero for each named comparison. A band crossing zero leaves the claim unresolved. It does not prove equivalence. An equal-budget reversal warrants investigation even if the calibrated difference is positive. The design was specified after seeing the earlier pilot and during the long A0 run, before evaluating the long endpoints. This is an internal decision rule, not an external preregistration.

## One objective, one change per arm

All non-baseline branches use the same auxiliary. For a same-identity pair of distinct images let s be cosine and K = exp(8s). The common kernel factor exp(−8) cancels. T row-normalizes K over the seven other positives, and U is uniform over those seven. All matrices below exclude the diagonal and other identities. All weights are detached.

| Method | Positive weights before truncation | Question |
| --- | --- | --- |
| A0 | None | How well does full-class ArcFace perform? |
| Cosine | U − T | Does direct relative hardness suffice? |
| Residual | mean over t = 2, 3, 4 of row-normalized off-diagonal Tᵗ, minus T | Do short paths add a useful signal? |
| Degree | Row-normalized destination degrees excluding the anchor, minus T | Can a stationary target replace the finite walk? |
| Pooled | (1 − K / mean(K over all positive edges in this batch)) / 7 | Does a common positive reference help? |

Set entries ≤ 1e−7 to zero. The single auxiliary is the weighted mean of (1 − s) over the batch. Add it to ArcFace with the same β ramp over epochs 3–4 to 0.4. A0 skips the auxiliary. No arm stacks two selectors, uses a second encoder, reads filename groups during training or needs a graph at inference. Equal nominal β does not guarantee equal gradient norms.

### Why Degree is a diagnostic

For a symmetric kernel each destination j has degree dⱼ equal to the sum of incident affinities. The stationary probability is proportional to dⱼ by detailed balance. Each eight-view graph has positive off-diagonal entries, is connected and contains triangles. Consequently, Tᵗ converges to identical rows within the identity. Removing self-returns and renormalizing at the limit gives dⱼ / (sum(d) − dᵢ) for j ≠ i. The implementation computes degrees before excluding the anchor and uses no powers. A test compares this result with a 4,096-step walk.

### Why Pooled is a diagnostic

Adding a constant to every off-diagonal cosine of **one person** multiplies all of their affinities by the same factor. Row normalization cancels it. Cosine, Residual and Degree keep exactly the same selector weights despite a change in that person's verification risk. This invariance applies to the selector alone. The distances and encoder Jacobians can change.

For example, give each of two identities two groups of four views. Their respective within/across cosines are 0.90/0.65 and 0.55/0.30. These are valid Gram matrices. At an illustrative threshold of 0.41, the first identity has no misses and the second has 16 of 28. The three relative rules assign equal total mass to the two identities. Pooled gives the second identity 75.76%. Even then, only 47.40% of total mass goes to the actual misses. Allocating more weight to difficult identities is different from selecting their missed pairs.

Pooled changes only the reference. Its cutoff in cosine units is log(mean(exp(8s))) / 8 over positive edges. This remains invariant to shifting the entire batch, ignores impostors and depends on batch composition. A high-scoring outlier raises the cutoff. Very low scores saturate. The rule cannot guarantee a particular FAR.

## Panels and statistics

- **Development** uses the original 300 identities for trajectories and the disjoint-view diagnostic. The training path never sees either test panel.
- **Prior** uses 500 calibration and 500 evaluation identities from DigiFace part 2. Earlier results influenced research decisions.
- **Reserved** uses 1,000 calibration and 1,000 evaluation identities from part 3. The deterministic seed-2028 split uses ten images per person. Before scoring, we verified source subject folders and decoded RGB hashes across 80,800 images of 5,000 identities, including the original pilot test and both prior cohorts. This check cannot detect visually similar people.

Each arm sets its own threshold at 0.1% calibration FAR. Reject all ties at the first excluded impostor. Score test TAR and achieved FAR at this fixed threshold. Also report EER, within- and cross-block TAR, and TAR at an identical false-accept budget on the test ROC. That last operating point uses test labels and has descriptive status only.

The seven signed contrasts are Residual−Degree, Pooled−Cosine, Residual−Cosine and each of the four non-baseline methods minus A0. For each of 1,000 paired draws (seed 101), independently resample calibration and test identities, preserving the draws across models. Recalibrate the threshold each time. A genuine pair receives its owner's multiplicity and an impostor pair gets the product of its two owners' counts. The simultaneous half-width uses the upper empirical 95th percentile of the largest absolute centered TAR difference across these seven contrasts. Other intervals are pointwise.

## Disjoint-view check

Use the six historical final A0 checkpoints at epochs 30 and 77, seeds 42–44. For each development person, withhold every possible pair of two images and compute weights from the other eight only. Recombine people into 16-identity batches, with four balanced appearances for each withheld pair. Assess the share of selected weight on visible misses, and separately the share of **identity** weight on people whose withheld pair is missed. The selector never sees either withheld view. The reference threshold is computed on the entire development split for descriptive labeling. These dependent repetitions do not increase the number of independent people.

Uniform weighting reproduces the whole panel's miss rate. Centered is a diagnostic that subtracts each person's mean off-diagonal cosine before pooling the selector scores. It keeps dispersion differences and leaves the measured cosines unchanged. It is never added to a training loss. High visible-miss mass is partly mechanical for low-score weighting. High withheld-miss mass indicates an association between views and still does not imply that training on those examples is beneficial.

## Reproduce

Use the [DigiFace pilot](README.md#digiface-pilot), [prior study files](studies/README.md) and the original part-3 ZIP in the private archive directory. The preparation command creates a new directory. Skip preparation if the verified panel already exists. The first training command below only prints the plans.

```sh
python -m face.studies.prepare_confirm
python -m face.positive_study --seed 43 --arms A0 Cosine Residual Degree Pooled
python -m face.positive_study --seed 43 --arms A0 Cosine Residual --device cuda --output runs/face-positive77-v1
python -m face.positive_study --seed 43 --arms Degree Pooled --device cuda --continue-study --output runs/face-positive77-v1
python -m face.studies.positive_coverage --device cpu --output runs/face-positive77-v1/coverage.csv
python -m face.studies.positive_eval --panel confirm --seed 43 --device cuda --output runs/face-positive77-v1/confirm
python -m face.studies.positive_eval --panel prior --seed 43 --device cuda --output runs/face-positive77-v1/prior
```

Use a single writer per arm. After a verified prefix exists, `--continue-study` accepts an existing complete endpoint or resumes an interrupted arm from its last complete training snapshot. If the prefix itself was interrupted before publication, start a fresh output directory. The coverage diagnostic requires the six archived baselines. It does not require any newly fitted checkpoint.
