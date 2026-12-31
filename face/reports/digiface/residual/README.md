# Does multi-hop weighting find more useful positive pairs?

**Both weighting rules improved test verification over the matched ArcFace baseline at seed 42. The simpler cosine rule had the highest TAR.** Residual gained 0.609 percentage points over ArcFace and trailed Cosine by 0.098 points. The paired 95% interval for the latter difference extends from −0.480 to +0.342 points. This pilot supports further testing of positive weighting. It leaves the contribution of finite walks unresolved.

[Experiment and commands](../../../RESIDUAL.md) · [Logic audit and A0–A7 evidence](AUDIT.md) · [Training trajectory](trajectory.csv)

![Development TAR differences from ArcFace by epoch and test differences with paired intervals](comparison.png)

## Fixed epoch-30 benchmark

We used one local RTX 5070 and one seed. All three branches shared the first two ArcFace epochs. Each used 1,400 DigiFace identities with 32 images per person, an iResNet-18 encoder, 512-dimensional outputs, full ArcFace classification and 150 batches of 16 × 8 per epoch. A scheduled epoch covers 19,200 image slots. The 30-epoch horizon amounts to 12.86 passes by image count. The experiment uses no graph at inference.

Each final model calibrated its threshold for a false accept rate (FAR) of 0.1% on 500 identities. The next 500 identities provided 22,500 genuine and 12,475,000 impostor pairs. TAR is the true accept rate at the calibrated threshold. EER is the equal error rate from the test ROC. Lower EER is better. The last column uses test labels to set an identical budget of 12,475 false accepts per model and serves only as a ranking diagnostic.

| Method | Test TAR | Actual FAR | EER | Within-block TAR | Cross-block TAR | TAR at equal budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 · ArcFace | 77.164% | 0.09664% | 5.152% | 90.850% | 74.205% | 77.329% |
| Cosine · direct weighting | **77.871%** | 0.09631% | 5.183% | 91.150% | **75.000%** | **78.111%** |
| Residual · multi-hop weighting | 77.773% | 0.09949% | **5.094%** | **91.525%** | 74.800% | 77.804% |

| Contrast | Δ TAR [95% interval], pp | Δ cross-block TAR [95% interval], pp | Δ TAR at equal budget, pp |
| --- | ---: | ---: | ---: |
| Residual − A0 | +0.609 [+0.267, +1.058] | +0.595 [+0.238, +1.087] | +0.476 |
| Cosine − A0 | +0.707 [+0.320, +1.138] | +0.795 [+0.373, +1.292] | +0.782 |
| Residual − Cosine | −0.098 [−0.480, +0.342] | −0.200 [−0.622, +0.281] | −0.307 |

Residual recorded 12,411 false accepts, compared with 12,056 for A0 and 12,015 for Cosine. Some of its observed gain over A0 depends on the operating point. Its lead over A0 persists at equal false accepts. All paired EER intervals include zero. Residual's lower EER alone cannot establish better separation.

Intervals are pointwise percentiles from 1,000 paired identity bootstrap draws with independent resampling of calibration and evaluation identities and threshold recalibration in each draw. They describe uncertainty for these fitted models. They exclude training-seed variation, multiple comparisons and adaptation to past results on these cohorts. The test identities are unseen by the optimizer but have been used in previous studies. This is exploratory evidence.

[Benchmark rates](benchmark_metrics.csv) · [Paired contrasts](benchmark_contrasts.csv)

## Which mistakes changed?

An independent scoring implementation re-extracted the embeddings and reproduced the calibration cutoffs, true and false accept counts, block rates, EER and equal-budget rates. The table uses the calibrated thresholds. A fix is a genuine pair recovered relative to the control. A loss is a genuine pair the control accepted and the other model missed. The identity counts compare the number of accepted genuine pairs out of 45 per person.

| Contrast | Fixes | Losses | Net genuine | Net within / across | Identities better / tied / worse | Net false accepts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual − A0 | 550 | 413 | +137 | +27 / +110 | 194 / 171 / 135 | +355 |
| Cosine − A0 | 544 | 385 | +159 | +12 / +147 | 187 / 182 / 131 | −41 |
| Residual − Cosine | 468 | 490 | −22 | +15 / −37 | 164 / 174 / 162 | +396 |

The difference between Residual and Cosine spans 958 changed genuine decisions. Nearly equal net rates can hide many different decisions. There are 4,000 within-block and 18,500 cross-block pairs. The larger cross-block count makes absolute fixes a poor measure of preferential improvement. The rate contrasts above account for the different denominators.

[Paired error counts for both threshold rules](paired_errors.json)

## Training dynamics

These are mean **development** TAR differences in percentage points at equal scheduled epochs, with thresholds set on the same 300 development identities each epoch. We scored the final checkpoints regardless of which epoch had the lowest EER.

| Window | Residual − A0 | Cosine − A0 | Residual − Cosine |
| --- | ---: | ---: | ---: |
| 3–10 | +1.138 | +1.548 | −0.410 |
| 11–20 | +0.196 | +0.442 | −0.246 |
| 21–30 | −0.039 | +0.377 | −0.416 |
| 30 alone | +0.185 | +0.481 | −0.296 |

Residual moved from −4.27 points at epoch 14 to +3.67 at epoch 15 against A0. Selecting a single favorable snapshot would substantially exaggerate the early advantage. At epoch 30 the development TARs were 76.489% for A0, 76.970% for Cosine and 76.674% for Residual. Each difference from A0 had a development interval spanning zero.

Training-loop time reconstructed from throughput was 508 s for A0, 502 s for Cosine and 522 s for Residual, counting the shared prefix in each. These measurements exclude validation and checkpoint I/O. Each branch had two AMP skips and 4,498 clipped updates. The second skip occurred at different times. See the [data, learning-rate and update audit](AUDIT.md#data-and-update-checks) for limitations.

## Did the embeddings become less sensitive to render blocks?

The block proxy is the within-person filename index divided into groups of 18. A block can capture several visual factors. The following quantities use the original development images and do not require a verification threshold. The nearest-neighbor search uses only the nine other views of that person. Its random baseline is 17.78%. The adjusted R² is the fraction of within-person embedding variance explained by block means after subtracting the chance contribution and rescaling.

| Model | Within cosine | Across cosine | Gap | Same-block nearest | Adjusted R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 0.62781 | 0.52429 | 0.10352 | 49.20% | 0.17320 |
| Cosine | 0.63169 | 0.53021 | 0.10147 | 49.07% | 0.17224 |
| Residual | 0.62913 | 0.52702 | 0.10211 | 49.03% | 0.17186 |

The cosine gap decreased by 0.00141 for Residual and 0.00205 for Cosine relative to A0. The small changes in adjusted R² and nearest-neighbor rate have intervals spanning zero. A strong block signal remains in every model. The findings do not isolate accessories, pose or lighting.

Applying both rules to the same frozen A0 features on all 45 eight-view subsets per identity assigns 93.62% of Residual mass and 92.71% of Cosine mass to cross-block pairs, compared with 82.22% under uniform weighting. The two distributions have total variation distance 0.341. Both emphasize cross-block positives even though they differ substantially in which pair occurrences receive weight.

[Development measurements](validation_metrics.csv) · [Development contrasts](validation_contrasts.csv)

## What the gradients reveal

We compared all objectives on the very same forward pass in each of 16 additional training batches per checkpoint. The probe recomputed the two implemented losses with separate 8 × 8 matrices and checked agreement against the full batch implementation. No optimizer steps were taken. The tables show means across probe batches at nominal β = 0.4. At the shared epoch-2 snapshot, actual training had used β = 0.

| Frozen model | Rule | Weighted positive cosine | Effective pairs of 448 | Across-block weight | Weight on hardest 4 of 16 identities |
| --- | --- | ---: | ---: | ---: | ---: |
| Shared epoch 2 | Uniform | 0.0465 | 448 | 77.67% | 25.00% |
| Shared epoch 2 | Cosine | −0.3023 | 312 | 78.58% | 26.42% |
| Shared epoch 2 | Residual | +0.1991 | 132 | 79.06% | 22.94% |
| A0 epoch 30 | Uniform | 0.5729 | 448 | 77.67% | 25.00% |
| A0 epoch 30 | Cosine | 0.4557 | 240 | 88.41% | 31.31% |
| A0 epoch 30 | Residual | 0.5124 | 188 | 89.86% | 31.74% |

Hardest identities here have the lowest mean pairwise cosine in the batch. Pair counts combine the two directions. **Early Residual selects easier pairs on average than both uniform sampling and Cosine.** A positive change in walk probability does not imply low original cosine. The rules also produce different concentrations, so setting the same β does not guarantee the same gradient strength.

| Frozen model | Cosine vs. Residual gradient cosine | Degree vs. Residual gradient cosine | Identity-matched Cosine vs. Residual gradient cosine | Change to clipped ArcFace gradient from Residual |
| --- | ---: | ---: | ---: | ---: |
| Shared epoch 2 | 0.271 | 0.221 | 0.332 | 0.931% |
| A0 epoch 30 | 0.872 | 0.988 | 0.891 | 0.828% |
| Cosine epoch 30 | 0.871 | 0.989 | 0.891 | 0.829% |
| Residual epoch 30 | 0.871 | 0.988 | 0.890 | 0.823% |

The first three columns compare auxiliary parameter gradients. The last measures the relative difference after clipping the full ArcFace gradient with and without the auxiliary. The reference includes the classifier. Early on the walk direction differs substantially even after matching identity mass. By epoch 30 a simple target proportional to incident affinity approximates its direction closely without any powers. On the Residual endpoint, switching from the walk to Degree changes the clipped total gradient by just 0.147% of the clipped ArcFace norm. These are local gradient measurements. Repeated small differences can accumulate. No trained Degree result is available.

[All 64 batch summaries](frozen.csv) · [Counterexample and interpretation](AUDIT.md)

## Decision

Replicate A0, Cosine and Residual at the same horizon on additional paired seeds before increasing the training budget. Keep the simpler rule as the main control. If the objective is a claim about multi-hop structure, add the no-power Degree control and explicitly separate identity weighting from pair choice. For a timing claim, fork a common intermediate checkpoint and compare continuing the auxiliary with switching it off. Use untouched identities for confirmation. This study has no result for scheduled diffusion or real-image transfer.

## Reproduction

Follow the [run and audit commands](../../../RESIDUAL.md). The CSV rates use fractions. Rebuild the figure from the committed summaries with `python face/reports/digiface/residual/plot.py`. Pass `--run runs/face-residual-v1` to regenerate the training trajectory from the local epoch logs. The repository contains aggregate measurements only. Images, model checkpoints and per-image features stay local.
