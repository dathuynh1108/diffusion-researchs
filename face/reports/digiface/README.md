# Does graph supervision add information beyond ArcFace?

[**Face research status**](../../DIRECTIONS.md) · Open questions, baselines and closed experiments

**[Predicting within-person change from convolutional channels](transfer/README.md)** · [Reproduction](transfer/REPRODUCE.md) · [Matched error counts](transfer/tail/README.md)

A one-pass 512-D residual model gained 1.80 percentage points in log-TAR on MUCT over WCCN with identical training images, including a 1.53-point gain when holding out cameras. On FEI the main difference was −0.48 points. The prespecified two-dataset criterion failed. MUCT false match rates still exceeded the 0.1% calibration target.

**[Which changes in a face embedding predict mistakes across cameras?](pose/README.md)** · [A7 and pose](pose/TEACHER.md) · [Reproduction](pose/REPRODUCE.md)

With each MUCT camera held out in turn, a 512-D metric fit on original and mirrored training images gained 3.27 percentage points in log-TAR over within-class covariance normalization on original images. A matched crop augmentation came within 0.37 points. At the transferred threshold, mean FMR rose from 0.128% to 0.144%. The adapted metric lost to raw ArcFace on DigiFace. These results concern camera adaptation with 69 labeled people and one encoder pass at inference.

[Flip agreement at inference](quality/README.md) · [Hard-pair loss, exposure and ensemble controls](quality/EVIDENCE.md)

**[When does a compact graph help face verification?](camera/README.md)** · [Research gap](camera/PRIOR.md) · [Reproduction](camera/REPRODUCE.md)

On two DigiFace panels with equal image frequencies, the 128-D graph improved log-TAR over WCCN by 0.486 and 0.470 percentage points overall. It lost on same-block pairs. Against validation-selected uniform averaging over 15 neighbors it gained 0.165 points on part 5. A real-camera test on MUCT found no verification gain. This closes the multi-step teacher and direct transfer trials.

**[Compact one-image verification](metric/README.md).** A 128-D projection learned from within-person local averages gained 0.344 percentage points in log-TAR over ArcFace on 400 reserved identities. The effect relative to WCCN changed sign between same-block and cross-block pairs. [Export and replay](metric/REPRODUCE.md).

**[Risk and benefit of conditional KL](risk/README.md).** This study holds both verification photos out of the graph and checks the added value of pre-switch KL over within-identity similarity and walk statistics.

**[Activating graph supervision after 30 epochs of ArcFace](activation/README.md).** The four-seed test includes a new five-view panel. [Matched changes to photos of the same identities](activation/PHOTOS.md) isolate how the images in each batch affect agreement with the teacher.

**[Full training and matched late switches](image/README.md).** The new four-seed study separates conditional KL from same-identity mass after 30 shared epochs. [Epoch probes and embedding geometry](image/MECHANISM.md) distinguish the fading training signal from representation collapse. [Compact projections](image/COMPACT.md) test transfer to CNNs.

**Density and coverage.** [E3–E5](../../reviews/distance/README.md) compare full diffusion distances, a fixed reference chain and arrival scores. [Counterfactual verification](../../reviews/distance/decisions/README.md) changes gallery membership while preserving the evaluated images and thresholds.

**Mechanism review.** [The combined audit](../../reviews/README.md) checks the math, training logs and reference dependence. [Paired encoder updates](../../reviews/transfer/README.md) test training transfer. [Conditional gallery use](../../reviews/routing/README.md) measures a separate inference setting.

**Matched cosine study.** [E1 and E2](connectivity/README.md) compare indirect paths with observed cosine on the same triples. A weighted centroid beat the three-hop score in all 25 panels with additional views of both people. A separate crossover exposed sensitivity to which person had reference images.

**Long positive weighting study.** [The 77-epoch comparison](positive77/README.md) includes a stationary control and a shared positive reference. On 1,000 reserved test identities, the extra genuine similarity came with a higher impostor cutoff. No method cleared the planned criterion against ArcFace.

**Residual weighting pilot.** In [three matched 30-epoch runs](residual/README.md), both weighting rules improved test TAR over the local ArcFace baseline. The finite walk did not establish an advantage over the cosine-only control at this seed. The [audit](residual/AUDIT.md) covers the prior A0–A7 evidence, data integrity and alternative explanations.

**Attribution study.** [All eight methods at the same 30-epoch endpoint](ATTRIBUTION.md) compares target weighting and hop count, controls for multiple comparisons and measures how closely simple alternatives reproduce the projection gradients.

**Follow-up.** [Paired errors and frozen graph interventions](DEEP_INSPECTION.md) test whether the teacher fixes the same pairs across seeds, whether walks leave and return, and how harder class neighborhoods change the gradients.

**The current hard teacher loses its distinct training signal as same-identity groups become easy to separate.** The evidence supports testing an early regularizer. It does not establish that later training with diffusion hurts verification. The [dynamic comparison](../../DYNAMIC.md) is implemented and remains untrained on DigiFace.

![Conditional signal during training and fixed-panel generalization gap](teacher_signal.png)

## What changed on held-out identities?

The matched 77-epoch comparison used iResNet-18 and 512-dimensional embeddings. Each trial drew 150 batches of 16 identities × 8 images per scheduled epoch. The 44,800 training images cover 1,400 identities. All methods started from the same two-epoch ArcFace prefix within each seed and used normalized cosine for verification. Results below average seeds 42, 43 and 44.

| Objective | 30 epochs TAR | 77 epochs TAR | Actual FAR at 77 | EER at 77 ↓ | Δ TAR vs A0 at 77, pp | Paired 95% interval, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 · ArcFace | 76.684% | 86.216% | 0.09415% | 3.584% | — | — |
| A3 · Multi-hop mass | 76.526% | 86.121% | 0.09598% | 3.471% | −0.095 | [−0.373, +0.169] |
| A5v2 · Hard teacher with 10× conditional KL | — | 86.276% | 0.09397% | 3.478% | +0.059 | [−0.276, +0.324] |
| A6 · Soft teacher | 76.898% | 86.295% | 0.09591% | 3.492% | +0.079 | [−0.246, +0.363] |
| A7 · Direct student | 76.867% | 86.268% | 0.09728% | 3.487% | +0.052 | [−0.273, +0.310] |

The final checkpoints were calibrated at 0.1% FAR on 500 new identities and scored on 500 different test identities. Each split contains 22,500 genuine and 12,475,000 impostor pairs. Intervals use 1,000 paired bootstrap samples of identities with independent recalibration in each draw. They condition on the three training seeds and are pointwise. The 30- and 77-epoch runs used different cosine decay schedules. A0 gained 9.532 pp [8.662, 10.399]. No graph objective had a clearly positive interval against 77-epoch A0. At a common test budget of 12,475 false accepts, A0, A5v2, A6 and A7 scored 86.477%, 86.553%, 86.481% and 86.379% TAR. These last values are descriptive ROC points derived from the test labels.

A5v2 exceeded A3 by 0.154 pp [−0.138, +0.413]. A3 improved EER over A0 on all three seeds. A7 improved primary TAR in seeds 42 and 44 and lost in seed 43. There is no direct matched A5v2 trial at 30 epochs. A5 in the earlier eight-method experiment used a conditional multiplier of one.

## When does A0 catch up?

These are descriptive averages on the original 300 development identities across the same training epochs. The apparent lead at early epochs starts from very low absolute TAR.

| Epochs | A0 TAR | A3 Δ pp | A5v2 Δ pp | A6 Δ pp | A7 Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3–10 | 5.828% | +0.570 | +2.371 | +0.817 | +1.250 |
| 11–30 | 60.634% | +0.463 | +0.604 | +0.690 | +0.132 |
| 31–50 | 81.715% | −0.099 | +0.090 | −0.078 | −0.216 |
| 51–67 | 85.179% | +0.014 | +0.092 | −0.086 | −0.094 |
| 68–77 | 86.084% | −0.066 | −0.061 | −0.242 | −0.109 |

A0 took 7.40 training minutes on average to complete three consecutive development epochs at or above 80% TAR. A5v2, A6 and A7 took 8.67, 8.63 and 8.68 minutes. The measurements exclude validation, checkpointing and transfers. The milestone was chosen after seeing the curves. It gives no evidence that the early TAR lead saved time.

## Frozen vectors and difficult pairs

We extracted raw vectors from 30 snapshots on two fixed panels of 300 identities × 10 unaugmented images each. One panel samples training identities. The other contains all original development identities. Each network is in evaluation mode. We used the shared prefix at epoch 2 and the separate 30- and 77-epoch endpoints. The 30-epoch checkpoints cannot stand in for epoch 30 of the longer schedule. No fresh test identities were used for this diagnostic.

| Encoder at 77 | Effective rank | CKA to A0 | Genuine cosine p05 | Genuine median | Impostor p99.9 | Positive beats hardest negative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 76.54 | 1.000 | 0.2711 | 0.6219 | 0.4128 | 82.09% |
| A3 | 76.28 | 0.811 | 0.2709 | 0.6232 | 0.4133 | 81.93% |
| A5v2 | 75.92 | 0.812 | 0.2719 | 0.6265 | 0.4143 | 81.99% |
| A6 | 76.30 | 0.813 | 0.2700 | 0.6228 | 0.4138 | 81.80% |
| A7 | 76.47 | 0.810 | 0.2700 | 0.6205 | 0.4129 | 81.81% |

All values in this table use the development panel. Effective rank is the exponential entropy of the centered covariance spectrum of normalized embeddings. The shared prefix had a mean rank of 5.43. The endpoint ranks provide little evidence of a collapse specific to the graph losses. Linear centered kernel alignment (CKA) compares the same images against the same-seed, same-schedule A0 under arbitrary orthogonal changes of coordinates. CKA measures similarity of representations, not improvement. The final column is the share of ordered positive pairs with cosine above the anchor's closest other-identity image in the panel.

A5v2 raised the median positive cosine a little, while its difficult positive tail and extreme negative tail moved by similar amounts. On its training panel 99.998% of positives beat the nearest impostor. On development this fell to 81.99%. A0 had almost the same gap. Improving already easy batches has limited value if difficult pairs on new identities remain unresolved.

## Why the hard teacher becomes redundant

Let P be the one-step student. Let pᵢ be the total row probability assigned to the anchor's identity. With the current hard teacher, α = 0 and no lazy step, the within-identity block is Pcc = diag(pᵢ) Tcc. T is the detached teacher. At one step the normalized student block equals T exactly. At longer steps, if pᵢ is nearly constant within a class and few walks leave and return, the block of Pᵗ is approximately pᵗ Tccᵗ. Conditioning on the original identity removes that scale. Both distributions can therefore agree even if the within-class geometry is unhelpful.

In the actual A5v2 training logs, the weighted conditional term as a fraction of the auxiliary loss fell from 59.70% at epoch 3 to 11.02% at 10, 1.01% at 30 and 0.00639% at 77. This is a ratio of seed means calculated before the outer beta. The one-hop term is zero by construction. The scalar share alone cannot quantify gradient influence.

We checked the approximation on frozen features using 18 disjoint 16×8 panels per split, the same panel seed and ε = 0.25. The within-ID RMS is the root mean square of deviations in pᵢ from its class mean, averaged over panels.

| A5v2 at 77 | One-step retention | Within-ID RMS | Outside ID at step 4 | Left and returned by step 4 | Conditional KL at step 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 95.04% | 0.0107 | 17.83% | 0.175% | 0.00000107 |
| Development | 81.08% | 0.1142 | 45.81% | 1.442% | 0.001866 |

A0 also showed 17.86% train and 46.15% development leakage. That similarity points to the separation already induced by ArcFace. Recomputing A5v2's frozen train graph with ε = 0.125, 0.25 and 0.5 gave four-step leakage of 0.14%, 17.83% and 86.52%. This sensitivity warrants controlling bandwidth and batch difficulty. The sweep did not retrain the model.

## Gradient and implementation checks

Each measurement uses 16 fixed P×K training batches per seed, current batch normalization statistics and the same encoder features for all objectives. We used a nominal beta of 0.05 including at the prefix for a counterfactual comparison. The actual prefix trained with beta zero. The teacher is detached. A7 detaches diagnostic student powers and uses the live one-hop transition for the loss.

- **A5v2 vs A3.** At the shared prefix, the cosine between auxiliary gradients at the embedding was 0.509. At the A5v2 endpoint it was 0.99925. The extra conditional gradient fell from 1.443% to 0.0201% of the ArcFace gradient. At the final encoder projection we also measured ‖∇(Arc + β A5v2) − ∇(Arc + β A3)‖ / ‖∇(Arc + β A3)‖. The ratio fell from 1.071% to 0.0186% in FP32 and from 1.072% to 0.0357% with autocast.
- **A6 vs A3.** On A6 features the endpoint embedding gradients had cosine 0.99999. Substituting A6 for A3 changed the full projection gradient by 0.0116% in FP32.
- **A7 vs SupCon.** A7's one-hop prediction sees the weighted mean of the normalized off-diagonal teacher powers. At its endpoint this target had 6.90 effective neighbors out of seven positives, with total variation 0.0646 from uniform. The embedding gradient cosine with temperature-matched A1 was 0.839. The full projection gradient differed by 0.405% in FP32. A7 retains a distinct direction, so test it separately against A1 and a shuffled teacher with the same row entropy.

These probes are local sensitivities before clipping, weight decay and momentum. The autocast probe uses a fixed loss scale of 1,024. Rounding contributes to tiny differences. There was no optimizer step or model update. The data do not prove that a different schedule would improve accuracy.

## Reproduce or inspect

- [Verification means](verification.csv) and [per-seed rates](verification_by_seed.csv) cover the original development-selected 300-ID test and fresh final 500-ID panels at three FAR targets. These are two cohorts from DigiFace. Use the fresh panels for matched schedule comparisons.
- [Development windows](development.csv), [teacher signal by epoch](teacher_signal.csv), [geometry metrics](geometry_metrics.csv) and [gradient metrics](gradient_metrics.csv) contain aggregate scalars only. CSV rates and differences are fractions. For the shared prefix the CKA reference is the final 77-epoch A0. The bandwidth suffix identifies the graph used for that measurement.
- [Frozen scoring protocol](../../studies/README.md) · [Dynamic study and reproduction commands](../../DYNAMIC.md) · [Private transfer](../../TRANSFER.md). The chart can be rebuilt from the two aggregate CSVs with `python face/reports/digiface/plot.py` and Matplotlib.
