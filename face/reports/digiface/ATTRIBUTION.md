# What can we attribute to diffusion?

**Evidence is strongest for how the teacher weights positives.** At a fixed 30-epoch endpoint A7 improved over uniform SupCon and A5 improved over a uniform walk teacher. The simpler multi-hop mass loss A3 fell slightly behind one-hop A2 on each seed. A no-walk approximation to A7 produced almost the same final projection gradient late in training. A claim that finite multi-hop paths improve on ArcFace still needs a matched long-run comparison.

![Short-schedule attribution contrasts with simultaneous uncertainty](attribution.png)

## A fixed endpoint for all eight objectives

We scored the 24 final checkpoints from the original short schedule. All used the same 500 calibration and 500 evaluation identities used in the [previous 30 vs 77 comparison](README.md). This post-hoc analysis adds A1, A2, A4 and A5 to that short panel. It uses no new training or independent confirmation cohort. All 12 overlapping checkpoints reproduced their previous true and false acceptance counts at both operating points. The earlier 300-ID test selected checkpoints by development EER and answers a different question.

| Contrast at 30 | What changes | Δ TAR, pp | Simultaneous 95% band, pp | Seeds above control | Δ TAR at equal false accepts, pp |
| --- | --- | ---: | ---: | ---: | ---: |
| A3 − A2 | Add walk lengths 2–4 | −0.058 | [−0.385, +0.270] | 0/3 | −0.169 |
| A5 − A3 | Add conditional KL | +0.256 | [−0.071, +0.584] | 2/3 | +0.305 |
| A5 − A4 | Use an affinity-weighted teacher | +0.367 | [+0.040, +0.695] | 3/3 | +0.422 |
| A6 − A5 | Allow weak cross-ID edges | +0.116 | [−0.212, +0.443] | 2/3 | +0.090 |
| A7 − A1 | Reweight the seven positives | +0.470 | [+0.142, +0.797] | 3/3 | +0.436 |
| A5 − A0 | Hard teacher vs ArcFace | +0.098 | [−0.230, +0.425] | 1/3 | +0.127 |
| A6 − A0 | Soft teacher vs ArcFace | +0.213 | [−0.114, +0.541] | 3/3 | +0.218 |
| A7 − A0 | Direct student vs ArcFace | +0.182 | [−0.145, +0.510] | 2/3 | +0.133 |

Each model sets its own threshold at 0.1% calibration FAR. The rightmost column compares points on the test ROC using the same budget of 12,475 false accepts. It is descriptive and uses test labels. We resampled calibration and evaluation identities independently in 1,000 draws, shared the draws across models and recalibrated each threshold. Each interval conditions on seeds 42, 43 and 44. Simultaneous bands use the 95th percentile of the maximum absolute centered change across 12 contrasts in each draw, separately at each FAR. They do not cover other endpoints, research choices or training randomness. At the stricter 0.01% FAR all 12 pointwise intervals include zero.

- **Hop count.** A3 minus A2 was −0.062, −0.067 and −0.044 pp. On the earlier selected 300-ID panel the mean difference was −0.072 pp. This fails to show a gain from extending mass supervision across steps. Neither result proves that longer walks hurt.
- **Teacher information.** A5 and A4 both use walks. The comparison changes the within-class teacher weights. A5 beats a weak uniform teacher, while its own margin over A0 is just +0.098 pp. A7 versus A1 tests a nonuniform positive target on the same direct predictor. A1 trails A0 by 0.287 pp, so the +0.470 pp advantage over A1 translates to +0.182 pp over A0.
- **Cross-identity edges.** A6 gains 0.213 pp over A0, with positive signs on three seeds, nearly identical achieved FAR and +0.218 pp at equal false accepts. Its advantage over A5 remains uncertain. At 77 epochs A6 gains only 0.079 pp against A0 and 0.004 pp at equal false accepts. This makes A6 worth retaining as a control.

[All rates by seed](attribution_rates.csv) · [All contrasts at both FARs](attribution_short.csv)

## How much of the gradient requires paths?

We reused the same 16 fixed training batches per checkpoint as the earlier projection probe. These are 16 × 8 batches with flips and training batch statistics. Each comparison uses the same features and the gradient with respect to the final encoder linear projection. We used FP64 graph arithmetic, FP32 encoder gradients and nominal β = 0.05. The shared epoch-2 checkpoint actually trained with β = 0. No parameters changed.

### Multi-hop mass versus rescaled one-hop mass

Let mᵢ be one-step same-ID probability, sᵢₜ the probability of staying in the identity through step t, and eᵢₜ the probability of ending in it. For steps 1–4 with equal weights and inactive numerical floors, the exact identity is

```text
L3 = 2.5 L2 + mean(log(mᵢᵗ / sᵢₜ)) + mean(log(sᵢₜ / eᵢₜ)).
```

The first correction measures variation of retention along paths. The second is a nonpositive discount for walks that leave and return. With constant retention within each identity and no returns, only the 2.5 multiplier remains. At the A3 endpoint the three loss terms averaged 0.10088, −0.00219 and −0.00049. We also reconstructed gradients from all three terms. The mean relative error was below 0.000003 at the prefix and endpoint.

For each batch we fit the scalar c minimizing ‖g₃ − c g₂‖. This gives an optimistic estimate of how much a rescaled one-hop gradient can explain. It uses the multi-hop gradient itself, so it is a diagnostic rather than a deployable schedule.

| Checkpoint | Best c, mean | Cosine of g₃ and g₂ | Unexplained norm / ‖g₃‖ | β × unexplained norm / ‖gArc + βg₃‖ |
| --- | ---: | ---: | ---: | ---: |
| Prefix at 2 | 0.290 | 0.720 | 68.86% | 0.108% |
| A3 at 77 | 2.350 | 0.993 | 11.67% | 0.055% |

At 77 the change in the combined projection gradient from replacing A3 with A5v2 on A5v2 features was 0.0186%. At the prefix it was 1.07%. These local measurements precede clipping and momentum. They cannot quantify accumulated accuracy gains or gradients in the entire network.

### A7 versus a target without matrix powers

Let D be the average of the three teacher powers after zeroing the diagonal and renormalizing each row separately. With detached targets, A7 has the same student gradient as positive-weighted cross entropy with target D. On each logit its gradient before batch averaging is Pᵢⱼ − Dᵢⱼ. SupCon replaces D by uniform positive weights. All negative logits therefore receive identical row derivatives given the same features.

For the symmetric within-ID affinity K, define dⱼ = ∑ₖ Kⱼₖ over other images of that identity. The teacher is reversible with stationary weights proportional to d. A cheap control weights each other positive by dⱼ normalized over the remaining positives, with no matrix powers. It is the long-walk limit after removing the query image. Finite walks need not have reached it.

| Checkpoint | A7 target TV to uniform | TV to degree weights | Projection cosine, A7 vs degree | Relative change in combined gradient |
| --- | ---: | ---: | ---: | ---: |
| Prefix at 2 | 0.4403 | 0.3289 | 0.6654 | 0.554% |
| A7 at 77 | 0.0646 | 0.00735 | 0.9994 | 0.033% |

The no-walk control closely approximates late A7 but misses much of its early behavior. No degree-weighted model has been trained. Comparing its final accuracy with A7 is the most direct next test of the finite-path contribution. [Projection data](attribution_projection.csv)

## Are the gains early, lasting or faster?

On the original 300 development identities during epochs 3–10 of the short schedule, A1 gained 1.123 pp over A0 and A7 gained 1.018 pp. A2 gained 0.189 pp and A3 gained 0.121 pp. Early gains are also available without a walk. On the long schedule A5v2 gained 2.371 pp over A0 and 1.801 pp over A3 in the same window. That larger conditional weight changes both the direction and size of the gradient. The long study did not include A1, A2, A4 or the original A5.

| 77-epoch schedule, A5v2 minus A0 | Same epochs | Same elapsed training time, interpolated | Same time, latest completed epoch |
| --- | ---: | ---: | ---: |
| Epochs 3–10 | +2.371 pp | −0.710 pp | −2.172 pp |
| Epochs 11–30 | +0.604 pp | −5.600 pp | −7.329 pp |
| Epochs 68–77 | −0.061 pp | −0.550 pp | −0.580 pp |

The common clock uses each seed's A0 epoch completion times within the range observed for all methods. Times include data loading and training only. Interpolation is descriptive, while the completed-epoch version uses the last available model. The sign of the initial A5v2 effect reversed in all three seeds under the interpolated clock. GPU assignment and contention confound throughput, particularly in the short study. A5v2 averaged 17.98 training minutes against 15.17 for A0 in the long schedule. The evidence supports neither a measured speedup nor a causal claim that turning off the graph later helps. [Development and timing data](attribution_time.csv)

### EER is a different operating point

On the same 500 test identities at epoch 77, every graph objective reduced EER versus A0 in each seed. A3 fell from the A0 level of 3.584% to 3.471%, a −0.113 pp change with a **pointwise** 95% interval of [−0.225, −0.010]. A5v2 minus A3 was +0.007 pp [−0.093, +0.118]. The interval for every 30-epoch EER comparison includes zero. A3 is interesting for broader class separation, although its primary TAR difference versus A0 at 77 was −0.095 pp. At 77 we lack a trained A2 comparison.

We used 1,000 paired resamples of test identities with fixed trained seeds and interpolated the equal-error crossing in each draw, grouping ties together. EER uses the ROC itself and has no calibration step. These are secondary, unadjusted comparisons. All 18 available per-seed EER differences for overlapping models matched the earlier exhaustive scorer to floating-point precision. [EER estimates](attribution_eer.csv)

## What the image groups mean

Both images always belong to the **same identity**. A block is the numeric filename index divided by 18 and rounded down, giving 0–17, 18–35, 36–53 and 54–71. The [preparer](../../prepare_digiface.py) keeps the source filenames. The 10 development images per person are split 3, 3, 2 and 2 in shuffled block order. This gives 8 within-block and 37 cross-block genuine pairs per person, hence 2,400 and 11,100 across 300 identities. All comparisons use each model's overall development threshold at FAR 0.1%.

To control for nearby file numbers, we matched the identity and absolute difference in file indices. For example, 14 vs 16 and 16 vs 18 have the same gap of two. Only groups containing both pair types contribute. Each of the 569 matched identity-gap combinations from 246 people gets equal weight. The subset has 665 within-block and 683 cross-block pairs. We reused the original development images and kept the same operating threshold.

| Model | Within | Across | Matched within | Matched across |
| --- | ---: | ---: | ---: | ---: |
| A0 | 95.74% | 84.04% | 97.14% | 86.53% |
| A5v2 | 95.56% | 84.06% | 96.99% | 86.02% |
| A7 | 95.53% | 84.00% | 97.08% | 85.96% |

A gap remains even at equal filename distances. The matched subset changes the population and weighting, so its rates should be compared within the subset. [Microsoft](https://github.com/microsoft/DigiFace1M) documents four accessory sets with 18 renders per set but does not specify that every contiguous range corresponds to one set. These numbers cannot establish a specific accessory, pose or lighting effect. [All block statistics](attribution_blocks.csv)

### Does the embedding retain within-person block structure?

We re-encoded all 3,000 original development images for the 15 epoch-77 checkpoints. For each query we considered **only the nine other views of the same identity**. The first two measures below use unit vectors directly, with no verification threshold. The cosine gap averages over queries, giving each query equal weight regardless of how many views it has in its block. The nearest-neighbor column measures how often the most similar of the nine views shares the query's filename block. Under random block assignment with counts 3, 3, 2 and 2, its exact expectation is 16/90 = 17.78%.

| Encoder | Within minus across cosine | Nearest view in same block | Adjusted within-person R² |
| --- | ---: | ---: | ---: |
| A0 | 0.08786 | 46.56% | 0.16081 |
| A3 | 0.08761 | 45.74% | 0.16068 |
| A5v2 | 0.08754 | 46.57% | 0.16105 |
| A6 | 0.08823 | 45.89% | 0.16175 |
| A7 | 0.08816 | 46.41% | 0.16035 |

For the final column we subtracted the person's mean embedding and computed the fraction of residual squared distance explained by four block means. Even random grouping has expected R² of (4 − 1)/(10 − 1) = 1/3. We report (R² − 1/3)/(1 − 1/3), computed separately per identity. A0's raw value was 0.44054. Its adjusted value was 0.16081 with a pointwise 95% interval of [0.14779, 0.17397]. The A7 minus A0 adjusted difference was −0.00047 [−0.00304, +0.00211]. All four contrasts with A0 include zero on each of the three measures. We averaged the three seeds per identity, then drew 5,000 paired bootstrap samples of identities. These descriptive intervals condition on the seeds and development panel.

**Teacher weighting and the resulting vectors differ.** On frozen A7 features we evaluated every choice of eight views from ten per person. The one-hop positive-only kernel assigned 27.59% of its mass to same-block positives. The A7 target averaged over depths 2–4 assigned 19.12%, compared with 18.41% for degree weighting and 17.78% for uniform positives. The teacher thus redistributed mass toward cross-block images relative to one hop. The resulting embeddings still showed essentially the same block structure as A0. This is a reconstruction on development features, not a measurement of training updates.

The filename proxy cannot identify the visual factor responsible. To test sensitivity to an accessory, change only that accessory while holding identity, head pose, expression, lighting and camera fixed. Measure both genuine similarity and impostor errors. Reducing within-person variation alone could also reduce separation between people.

[All aggregate values and paired intervals](appearance.csv)

## Decision and reproduction

First compare A0, A1, degree-weighted SupCon and A7 under the same 77-epoch protocol. The key contrast is A7 minus degree weighting, with A7 minus A0 measuring practical value. For the mass objective, pair A2 and A3 with a training-only scale control and compare them at the same horizon. Keep the sampler fixed. Test scheduling separately using the [existing dynamic controls](../../DYNAMIC.md). Define a minimum useful effect and use an independent confirmation cohort before claiming a contribution.

The following commands assume the [private study layout](../../TRANSFER.md), CUDA and a new output directory. They write aggregate scalars only. No new training runs are started. The plot uses the checked-in short contrasts and requires Matplotlib.

```sh
python -m face.studies.short_attribution --output runs/recheck/short
python -m face.studies.eer_attribution --output runs/recheck/eer.csv
python -m face.studies.attribution --output runs/recheck/projection.csv
python -m face.studies.attribution_time --output runs/recheck/learning.csv
python -m face.studies.index_blocks --output runs/recheck/blocks.csv
python -m face.studies.appearance --output runs/recheck/appearance.csv
python face/reports/digiface/plot_attribution.py
```
