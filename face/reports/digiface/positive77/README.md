# Positive weighting at 77 epochs

**Retain ArcFace as the reference.** None of the four interventions met the [advance criteria](../../../POSITIVE77.md) on the reserved DigiFace panel. Residual had the highest calibrated true accept rate, 87.182% versus 87.111% for A0. It accepted 32 more genuine pairs out of 45,000, and 328 more impostor pairs. At an identical false-accept budget, its advantage fell to 19 genuine pairs. All seven simultaneous TAR intervals include zero on this panel.

[Protocol frozen before scoring](https://github.com/dathuynh1108/diffusion-researchs/blob/64b24125b95889e2c246aeaa2291194731048b46/face/POSITIVE77.md) · [Literature review](../../../POSITIVE_LITERATURE.md) · [30-epoch pilot](../residual/README.md)

## What limited the gain?

The auxiliary successfully pulled genuine pairs closer. **The most similar impostors also moved closer.** In the post-hoc diagnostic below, the 10th percentile of genuine cosine increased less than the test impostor boundary at FAR 0.1% for every intervention. The impostor mean remained near 0.003. Averages alone would conceal the shift in the upper tail.

![Changes in genuine and impostor cosine scores and counts after calibration](score_shift.png)

| Model | Mean genuine cosine | Genuine p10 | Mean impostor cosine | Test impostor boundary | Calibration threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 0.59935 | 0.38066 | 0.00339 | 0.41278 | 0.41343 |
| Cosine | 0.60551 | 0.38324 | 0.00340 | 0.42093 | 0.42158 |
| Residual | 0.60754 | 0.38699 | 0.00328 | 0.42051 | 0.42087 |
| Degree | 0.60703 | 0.38811 | 0.00366 | 0.42150 | 0.42287 |
| Pooled | 0.60674 | 0.38729 | 0.00336 | 0.42073 | 0.42046 |

Three ways of counting the same decisions help separate changes of scale from changes in ranking.

1. **Reuse the numerical A0 threshold as a diagnostic.** At 0.41343, Residual would accept 39,537 genuine pairs and 59,106 impostors. A0 accepts 39,200 and 49,184. The apparent gain of 337 genuine accepts comes with 9,922 more false accepts. Scores from different encoders are not interchangeable.
2. **Calibrate separately on other identities.** The Residual cutoff rises to 0.42087. The gain falls by 305 pairs to 32. This is the primary deployment-style comparison.
3. **Match the test false-accept count.** At 49,950 impostor accepts per encoder, Residual has a net gain of 19 genuine accepts and Pooled loses 46. This uses test labels for a descriptive ROC comparison only.

The score shifts explain the arithmetic of the apparent gain. They cannot establish why training moved the impostor tail. The p10 diagnostic was chosen after seeing results. Other quantiles can behave differently. For example, on the earlier panel Residual's genuine p10 improved by 0.01167 and the test boundary rose by 0.00837. That panel showed a larger advantage. The primary result remains the reserved comparison at the specified operating point.

[Reserved score shifts](confirm_score_shift.csv) · [Prior score shifts](prior_score_shift.csv)

## The matched endpoints

All five methods use the same two-epoch prefix, seed 43, 1,400 training identities, iResNet-18, 512-dimensional embeddings, 16 × 8 batches and the full 77-epoch cosine schedule. Each branch keeps ArcFace classification and at most one auxiliary. **Cosine** uses per-anchor positive weighting, **Residual** uses the positive gain after 2–4 steps, **Degree** uses the stationary limit, and **Pooled** replaces Cosine's per-anchor reference with a shared positive reference. Inference is a single cosine. There is no test-time graph.

The reserved panel contains 1,000 calibration and 1,000 other test identities from DigiFace part 3. The threshold for each encoder targets FAR 0.1% on calibration data. Test FAR is measured separately on 49,950,000 impostor pairs. The test has 8,000 same-block and 37,000 cross-block genuine pairs. Blocks are filename-index groups, a proxy for rendering conditions without verified attribute labels.

| Model | Test TAR ↑ | Actual FAR | EER ↓ | Same-block TAR | Cross-block TAR | TAR at equal false accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 87.111% | 0.09847% | **3.224%** | **96.413%** | 85.100% | 87.182% |
| Cosine | 86.731% | 0.09842% | 3.313% | 95.838% | 84.762% | 86.802% |
| Residual | **87.182%** | 0.09912% | 3.336% | 95.925% | **85.292%** | **87.224%** |
| Degree | 86.924% | 0.09673% | 3.296% | 96.000% | 84.962% | 87.020% |
| Pooled | 87.118% | 0.10060% | 3.256% | 96.088% | 85.178% | 87.080% |

![Paired simultaneous TAR intervals on the reserved panel and the previous panel](comparison.png)

| Contrast | Reserved Δ TAR [simultaneous 95% band], pp | Prior Δ TAR, pp | Reserved Δ at equal budget, pp |
| --- | ---: | ---: | ---: |
| Residual − Degree | +0.258 [−0.227, +0.742] | +0.653 | +0.204 |
| Pooled − Cosine | +0.387 [−0.098, +0.871] | +0.351 | +0.278 |
| Residual − Cosine | +0.451 [−0.033, +0.936] | +0.716 | +0.422 |
| Cosine − A0 | −0.380 [−0.864, +0.104] | −0.284 | −0.380 |
| Residual − A0 | +0.071 [−0.413, +0.556] | +0.431 | +0.042 |
| Degree − A0 | −0.187 [−0.671, +0.298] | −0.222 | −0.162 |
| Pooled − A0 | +0.007 [−0.478, +0.491] | +0.067 | −0.102 |

We resampled identities 1,000 times, pairing all models and recalibrating thresholds in each draw. The maximum centered deviation across seven TAR contrasts determines a simultaneous band separately for each panel. This covers identity sampling conditional on **one trained seed**. It cannot quantify run-to-run variability. An interval containing zero leaves both benefit and harm plausible.

- **Finite paths.** Residual beats Degree in point estimates on both panels. The reserved interval cannot distinguish the two reliably. The larger gain over Cosine partly reflects Cosine trailing A0. On the prior panel alone, Residual minus Cosine clears the simultaneous band, +0.716 [+0.013, +1.418] pp.
- **Shared positive reference.** Pooled minus Cosine is positive on both panels. Its reserved pointwise interval is [+0.024, +0.749] pp, but the simultaneous interval crosses zero. It almost exactly ties A0 at the calibrated threshold.
- **Risk of choosing the most favorable metric.** Pooled had the lowest development EER but A0 had the lowest reserved EER. Residual's reserved EER was 0.111 pp higher than A0, with a pointwise interval of [+0.002, +0.250]. EER describes a different operating region. It is secondary, without multiplicity adjustment.

[Reserved metrics](confirm_metrics.csv) · [Reserved contrasts](confirm_contrasts.csv) · [Prior metrics](prior_metrics.csv) · [Prior contrasts](prior_contrasts.csv)

## Did the same people benefit?

The independent scorer recomputed the threshold, counts, block rates, EER and equal-budget TAR for every model on both panels. The following changes are against A0 at each model's own calibrated threshold. Each test identity contributes 45 genuine pairs.

| Model | Fixed A0 misses | Lost A0 hits | Net within / across | People better / tied / worse | Net false accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cosine | 1,296 | 1,467 | −46 / −125 | 314 / 371 / 315 | −23 |
| Residual | 1,396 | 1,364 | −39 / +71 | 299 / 406 / 295 | +328 |
| Degree | 1,300 | 1,384 | −33 / −51 | 293 / 416 / 291 | −869 |
| Pooled | 1,377 | 1,374 | −26 / +29 | 297 / 414 / 289 | +1,064 |

Residual changed the decision on 2,760 genuine pairs. Its 71 net additional cross-block accepts correspond to +0.192 pp with a pointwise 95% interval of [−0.243, +0.584]. The 39 within-block losses correspond to −0.488 pp [−0.850, −0.075]. The positive side remains uncertain. A smaller within-versus-across gap alone would obscure the within-block regression.

[Reserved paired errors](confirm_paired_errors.json) · [Prior paired errors](prior_paired_errors.json)

## Did changing the reference actually help locate difficult people?

For each historical A0 checkpoint, we hid two of ten development images per identity. We computed each selector from the other eight and assigned the resulting identity mass to the withheld pair. This diagnostic uses the same people across methods, never the reserved test data. A higher number means more weight lands on people whose withheld pair was missed. It is a **selection diagnostic**. It is not an increase in TAR.

| Selector | Withheld miss mass at 30 | Withheld miss mass at 77 | Visible miss mass at 77 | Effective identities of 16 at 77 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 24.51% | 13.90% | 13.90% | 16.00 |
| Cosine | 27.68% | 17.06% | 35.02% | 14.46 |
| Residual | 27.96% | 17.04% | 23.96% | 14.20 |
| Degree | 28.76% | 17.69% | 28.87% | 13.16 |
| Pooled | **30.40%** | **19.65%** | **35.23%** | 12.15 |
| Centered | 24.94% | 14.44% | 29.93% | 15.87 |

Pooled exceeds Cosine on all six historical checkpoints. Centering each identity's visible scores before pooling reduces this association. These results support the hypothesis that per-person score levels carry information about difficulty. Pooled concentrates on fewer identities, which changes the weighting budget. Better targeting alone was insufficient to improve reserved verification. Centered was assessed on frozen embeddings only.

[All six checkpoints](coverage.csv) · [Sampling and controls](../../../POSITIVE77.md#disjoint-view-check)

## What happened during training?

![Development TAR differences across the 77 epochs](development.png)

| Model | Mean Δ TAR, epochs 3–10 | Mean Δ TAR, 61–77 | Final development TAR | Final development EER | Skipped steps | Training loop, min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | Reference | Reference | 87.348% | 3.674% | 4 | 21.23 |
| Cosine | +0.193 pp | −0.580 pp | 86.970% | 3.393% | 4 | 21.37 |
| Residual | −0.260 pp | −0.086 pp | 87.267% | 3.489% | 3 | 21.63 |
| Degree | +0.033 pp | −0.584 pp | 86.763% | 3.452% | 4 | 21.66 |
| Pooled | −0.084 pp | −0.038 pp | 87.304% | 3.304% | 5 | 21.37 |

Early trajectories are volatile. At epoch 13 the Degree development cutoff jumped from 0.4491 to 0.5705, then fell to 0.4571 at epoch 14. Its TAR went from 33.83% to 17.52% and back to 45.37%. Pooled also dipped at epoch 13. Neither had a skipped step at that epoch and both classification losses decreased. The logs do not identify the cause of the transient change. This is another reason to avoid selecting a favorable early epoch.

Loop times count the shared prefix per method and exclude checkpoint and evaluation I/O. The five runs used one local RTX 5070. We verified the prefix digest, full schedule and split fingerprints. All 385 epoch records were finite. The attempted 11,550 steps per branch include two shared skips in the first epoch. AMP skip timing varied later. Reported training did not reproduce the short pilot's early Residual advantage, but the seed and LR schedule also changed. This experiment cannot settle when to switch diffusion off.

[Training logs in aggregate](trajectory.csv) · [Reserved provenance](confirm_metadata.json) · [Prior provenance](prior_metadata.json)

## What to test next

**Focus on a single mechanism.** Does a short positive walk help select an update that improves a difficult genuine pair *relative to its confusing impostors*? First test on development snapshots whether proposed pair updates improve that separation compared with direct pair selection. Freeze the encoder, use a separate training-only gallery to estimate the impostor tail, and measure a small virtual update on disjoint views. Stop if the walk provides no additional ranking signal. A threshold alone has substantial [prior art](../../../POSITIVE_LITERATURE.md#4-where-a-positive-only-rule-can-fail). No new loss combination or paid scale-up is justified by this run.

These results apply to a synthetic pilot. The reserved panel has now been evaluated. Use new identities for future confirmatory claims, match training seeds and budgets, and test real-image transfer before generalizing beyond DigiFace.

## Reproduction and checks

Follow the [training and scoring instructions](../../../POSITIVE77.md#reproduce). To reproduce the additional audits, run the commands below from the repository root. Replace `confirm` with `prior` for the smaller historical panel. The script that checks counts shares the frozen models and image loader but scores the upper triangle independently. It validates point estimates, not the bootstrap bands.

```sh
python -m face.studies.residual_check --positive-panel confirm --root runs/face-positive77-v1 --seed 43 --output runs/face-positive77-v1/confirm/paired_errors.json
python -m face.studies.positive_shift --panel confirm --root runs/face-positive77-v1 --seed 43 --output runs/face-positive77-v1/confirm/score_shift.csv
python face/reports/digiface/positive77/plot.py
```

The plot script uses the committed aggregate CSV files. Pass `--run runs/face-positive77-v1` to rebuild the trajectory from private epoch logs. No images, pair indices, per-image embeddings or checkpoint files are in this report.
