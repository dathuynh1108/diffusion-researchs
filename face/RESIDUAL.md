# Does diffusion find useful hard positives?

After observing [within-person differences between render blocks](reports/digiface/ATTRIBUTION.md#does-the-embedding-retain-within-person-block-structure), we tested an auxiliary term that attracts same-identity pairs whose relative weight increases after a short walk. The loss has no access to filenames, block labels, attributes or validation data.

## Three matched runs

- **A0** uses the unmodified full ArcFace classifier.
- **Cosine** pulls together positives whose direct probability is below a uniform target. It uses no matrix powers.
- **Residual** replaces that uniform target with the average of the two-, three- and four-step identity-conditioned walks. The primary mechanism comparison is Residual minus Cosine. Residual minus A0 measures the practical effect of the entire intervention.

Each seed shares one checkpoint after two ArcFace epochs. All branches inherit the encoder, classifier, SGD state, LR schedule and AMP scaler. The same seed also gives the same order of sampled images and random flips per epoch. The screen uses the original 1,400-identity DigiFace pilot, iResNet-18, 512-dimensional outputs, P=16, K=8, 150 batches per epoch and a 30-epoch cosine LR schedule. The initial run uses seed 42. Each arm has 4,500 attempted updates including the shared prefix, equivalent to 12.86 passes over the image count. The number of distinct images seen can be smaller.

## Objective

Let T be the row softmax of 8 × cosine over **other** positives of the anchor. All nonpositive entries and the diagonal are zero. U is uniform over those same positives. For each walk, remove its diagonal before renormalizing rows. The resulting transition targets and directed weights are detached.

```text
D = mean(row_normalize(offdiag(T^t)) for t in [2, 3, 4])
Residual weights = max(D − T, 0)
Cosine weights   = max(U − T, 0)
auxiliary        = sum(w_ij × (1 − cosine_ij)) / max(sum(w_ij), 1e−12)
training loss    = ArcFace + β × auxiliary
```

The ratio uses a single normalization over the batch. We discard weights at or below 1e−7 to avoid amplifying floating-point noise on tied rows. Anchors with fewer than two other positives have zero weight. A batch without any positive weight has zero auxiliary gradient. ArcFace still handles all classifier negatives. Both variants use the same nominal β, starting at zero and ramping over epochs 3 and 4 to 0.4. This initial value uses 0.05 × (2 / 0.25) to account for the cosine logit scale in earlier objectives. The two losses have different normalizations, so this is a heuristic and does not equalize gradient norms.

The training log records the mean unnormalized weight mass per anchor (`positive_gain`), the number of nonzero directed pairs (`weighted_pairs`) and the effective pair count, (Σw)² / Σw². The ratio normalization means that shrinking weight mass alone does not anneal this loss. Inference still uses a normalized embedding and a single cosine.

## Run and score

Use the [DigiFace pilot](README.md#digiface-pilot) and the [previous evaluation cohorts](studies/README.md). Run from the repository root. Use new output paths. The first invocation previews the plans without training.

```sh
python -m face.residual_study --seed 42
python -m face.residual_study --seed 42 --device cuda --output runs/face-residual-v1
python -m face.studies.residual_eval --root runs/face-residual-v1 --seed 42 --device cuda --output runs/face-residual-v1/validation
python -m face.studies.residual_benchmark --root runs/face-residual-v1 --seed 42 --device cuda --output runs/face-residual-v1/benchmark
```

Both scorers require the final epoch-30 snapshots, verify the prefix digest and reject mismatched configurations. The original 300 development identities serve as diagnostics. For the primary verification comparison, calibrate each threshold at FAR 0.1% on 500 identities and apply it unchanged to the 500 separate evaluation identities. Report TAR, achieved FAR, cross-block TAR and EER. The test ROC at an equal false-accept budget is a secondary diagnostic. The cohort has been used in previous work and the experiment is exploratory.

All intervals are pointwise percentiles from 1,000 paired identity resamples with threshold recalibration. The two-cohort analysis resamples calibration and evaluation identities separately. The single-cohort development analysis uses the same identities for both roles. The intervals condition on a single training seed. The filename-index blocks are proxies for render conditions. A smaller gap alone is ambiguous if performance also drops on within-block pairs.

## Which pairs do the rules favor?

As a diagnostic, apply both weighting rules to **the same frozen embeddings** of the 300 development identities. Enumerate all 45 eight-image subsets per person. Combine each pair's two directed weights because cosine distance is symmetric. Pool all subset occurrences and normalize each rule to unit mass across the panel. The reported shares measure how much weight goes to pairs in different filename blocks. Uniform weighting would put 37/45, or 82.22%, on those pairs.

The total variation distance between the two pooled weight distributions is half their absolute difference summed over all pair occurrences. Zero means the rules give identical normalized weights. The audit uses the final embeddings and has no access to the sequence of training batches. It cannot attribute a verification gain to a particular rendering factor.
