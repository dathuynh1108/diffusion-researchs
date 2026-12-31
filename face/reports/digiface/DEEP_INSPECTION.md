# What limits the current diffusion objective?

**Prioritize the pairs in the batch before increasing the teacher weight.** On the frozen A5v2 encoder, mining neighboring classifier centers raised coverage of the closest impostor's identity from 0.85% to 54.33%. Even then, the gradients of A5v2 and its mass-only control A3 had cosine 0.9991. The alternative direct student A7 merits a separate comparison against SupCon with the same sampler.

These are diagnostics on the original training and development splits. We ran no new DigiFace training and opened neither test split nor the fresh calibration cohort. The [original benchmark](README.md) remains the evidence for final accuracy. Its paired 95% interval for A5v2 against ArcFace includes zero.

![Training walk statistics and a paired comparison of two samplers](walks.png)

## Which verification errors changed?

We re-encoded all 3,000 original development images with 15 final checkpoints. Each model used its own cosine threshold at FAR 0.1%, accepting 4,485 of 4,485,000 impostor pairs. A fix is a genuine pair that A0 rejected and the comparator accepted. A regression is the reverse. The table gives means across matched seeds 42–44 on 13,500 genuine pairs. The last column counts the exact same pairs that changed in the same direction in all three seeds.

| Model | TAR | Same block | Different blocks | Fixes / seed | Regressions / seed | Consistent fixes / regressions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | 86.116% | 95.736% | 84.036% | — | — | — |
| A3 | 86.002% | 95.542% | 83.940% | 375.0 | 390.3 | 11 / 11 |
| A5v2 | 86.101% | 95.556% | 84.057% | 387.0 | 389.0 | 11 / 11 |
| A6 | 85.914% | 95.500% | 83.841% | 366.7 | 394.0 | 14 / 16 |
| A7 | 86.047% | 95.528% | 83.997% | 378.7 | 388.0 | 9 / 9 |

- A0 missed 1,268 genuine pairs and falsely accepted 848 impostor pairs in **every** seed. A5v2 fixed 11 of those persistent genuine misses consistently. The 776 genuine decision changes per seed are comparable to 830.7 between different A0 seeds. A5v2 and same-seed A0 shared 38.22% of false accepts, compared with 32.73% between different A0 seeds. A5v2–A0 linear CKA was 0.812 vs 0.771 across A0 seeds. Same-seed runs share two training epochs, so the latter comparison supplies context only.
- The 11.70 percentage point A0 gap between 2,400 within-block and 11,100 cross-block pairs is larger than any change of objective. Cross-block pairs account for 82.22% of genuine pairs and 94.54% of A0 misses. A5v2 changed their TAR by just +0.021 points. Blocks are defined as the numeric image filename divided by 18, rounded down. [Microsoft's dataset description](https://github.com/microsoft/DigiFace1M) documents four accessory sets with 18 renders each. The mapping from filenames to accessory sets is unverified. Treat the blocks as an index-based proxy. Pose, lighting and other factors may co-vary.
- These development thresholds use the same cohort as the reported decisions. Two local passes agreed. Re-extraction on the local RTX 5070 differed from the original [epoch-77 records](development.csv) by at most six genuine decisions per encoder (0.0444 points). The runtime and hardware differed. We did not isolate the cause. Use paired counts from the same pass and keep the original benchmark intact.

[Pair changes by seed](development_errors.csv) · [Intersection across seeds](development_consistency.csv)

## What does the multi-hop teacher correct?

For student transition P and same-identity mask M, define Q = P ⊙ M without renormalizing rows. The row mass of (P⁴ ⊙ M) counts all paths ending in the right identity. The row mass of Q⁴ counts paths that stayed in it throughout. Their difference counts exits followed by returns. Returning to the starting **image** is a separate event and can occur with or without leaving the identity.

We divided the logged A5v2 return mass by the same-ID endpoint mass, using ratios of seed means from [the training logs](teacher_signal.csv). The conditional share uses the 10× multiplier before the outer β.

| Epoch | Left and returned / same-ID endpoints | Starting image / same-ID endpoints | Conditional share of auxiliary loss |
| --- | ---: | ---: | ---: |
| 3 | 99.15% | 28.73% | 59.70% |
| 10 | 33.45% | 18.32% | 11.02% |
| 30 | 1.29% | 13.81% | 1.01% |
| 77 | 0.123% | 12.68% | 0.00639% |

To isolate the mechanism, we recomputed KL from the detached teacher T⁴ to the row-normalized same-ID student endpoints, then replaced those endpoints with row-normalized Q⁴. We also grouped endpoints into the starting image versus all other positives. By the KL chain rule this binary KL is an exact component of the total. The path intervention and the binary split overlap and cannot be added.

| Frozen training features, random IDs | Conditional KL at 4 | KL after excluding paths with exits | Binary KL for the starting image |
| --- | ---: | ---: | ---: |
| Shared prefix, epoch 2 | 0.4392 | 0.2384 | 0.2158 |
| A5v2, epoch 77 | 1.15 × 10⁻⁶ | 1.00 × 10⁻⁶ | 1.72 × 10⁻⁷ |

At the prefix, about 49% of conditional KL concerns how much probability returns to the query image. Removing exit paths reduces KL substantially but leaves a sizeable residual. The cosine between gradients of the original and exit-free conditional terms is only 0.019 at the prefix and 0.994 at the end. Early on, the loss reacts strongly to paths passing through other classes. That observation alone cannot tell us whether those paths caused the early TAR lead.

The late agreement follows from the design. With a shared detached teacher and the current kernel, Q equals the teacher T scaled by each row's same-ID retention. As retention becomes nearly constant inside a class and excursions become rare, conditioning on the identity cancels most of that scaling. The [previous probe](README.md#why-the-hard-teacher-becomes-redundant) measured a within-class retention RMS of 0.0107 on the final training panel. The current frozen comparison tests how much changing the negative classes can disrupt that agreement.

## What changes when we select harder neighbors?

We extracted 16 fixed unaugmented views per training identity from 12 checkpoints, covering the shared epoch-2 prefix and the final A0, A5v2 and A7 encoders for all seeds. Eight views form the graph pool and eight form a separate gallery of 11,200 images. Both pools contain training images. For each of 128 fixed focal identities we kept its eight images unchanged and added either 15 random identities or the 15 nearest ArcFace classifier weights by cosine. No gallery image participates in mining. This gives 3,072 graphs, with images reused across graphs and networks.

**Coverage** asks whether each query's closest different-ID gallery image belongs to a class in the graph. The image itself is always outside the graph. Under uniform selection, the theoretical chance is 15/1,399 = 1.07%. This restriction applies to the auxiliary graph. The ArcFace head already uses all 1,400 class weights.

| A5v2 at 77, mean over seeds | Random | Nearest centers |
| --- | ---: | ---: |
| Closest impostor's identity covered | 0.85% | 54.33% |
| Mean largest in-batch impostor cosine | 0.273 | 0.408 |
| Same-ID mass at one step | 95.04% | 78.15% |
| Same-ID mass at four steps | 82.16% | 39.68% |
| Conditional KL at four steps | 1.15 × 10⁻⁶ | 2.13 × 10⁻⁵ |
| Conditional gradient norm / A3 norm, including 10× | 3.01% | 3.69% |
| Gradient cosine, A5v2 vs A3 | 0.99942 | 0.99911 |
| Gradient cosine, A3 vs one-hop A2 | 0.99478 | 0.99385 |
| Gradient norm ratio, A3 / A2 | 2.40 | 2.31 |

There is a simple scale check. If the probability of staying within an identity is approximately p at each step and returns are negligible, the mass at depth t is about pᵗ. The mean negative log mass over steps 1–4 then approaches 2.5 × (−log p). The observed late norm ratio is close to that scale. The approximation concerns loss values. The gradient comparisons in the table are measured separately.

Nearest-center coverage reached 55.57%, 54.88% and 52.54% in seeds 42, 43 and 44. It also reached 54.30% on A0 and 56.64% on A7. At epoch 2 it was only 1.40% vs 1.27% random. That argues for measuring when the centers become usable before enabling mining. The two available snapshots do not identify the switch epoch.

### Does the gradient point in a useful direction?

For each focal image, take the lowest same-ID cosine and the highest other-ID cosine in the fixed gallery. The local margin loss is the latter minus the former, averaged over the eight images. Compute gradients of each full-batch objective with respect to the eight raw focal embeddings. Compare their flattened gradients with that of the margin loss. Positive cosine predicts a first-order decrease of this loss under a small auxiliary descent step on those embeddings alone. Each entry below averages per-identity cosines, then seeds.

| Features and sampler | A1 SupCon | A2 one hop | A3 multi-hop | A5v2 | A7 direct | A7 reassigned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefix, random | 0.419 | 0.086 | 0.082 | 0.053 | 0.165 | 0.357 |
| A0 at 77, random | 0.255 | 0.320 | 0.317 | 0.316 | 0.269 | 0.228 |
| A5v2 at 77, random | 0.255 | 0.321 | 0.318 | 0.318 | 0.269 | 0.228 |
| A5v2 at 77, nearest | 0.383 | 0.386 | 0.378 | 0.377 | 0.390 | 0.365 |
| A7 at 77, nearest | 0.384 | 0.386 | 0.379 | 0.378 | 0.392 | 0.366 |

- **Batch difficulty.** At the A5v2 endpoint the A3 gradient aligned better with reducing the largest impostor score (0.025 → 0.135), and slightly worse with raising the lowest genuine score (0.496 → 0.452). The sampling change improves the combined proxy for every listed objective. A2 slightly exceeds A3 in both settings. Equal β gives A3 more than twice the late gradient norm of A2, yet only 0.36 times the norm at the prefix. A scale control matters.
- **Independent teacher.** We replaced the teacher at depths 2–4 with a fully trained A0 from the next seed (42 → 43 → 44 → 42), retaining A3 and the 10× conditional weight. We also cyclically reassigned views within each identity on both matrix axes, preserving mean row entropy, and tried powers of a uniform off-diagonal same-ID transition. On random batches at the prefix the combined gradient scored 0.282 with the peer, 0.283 reassigned and 0.285 uniform. The peer has access to later training and serves only as a diagnostic. At the A5v2 endpoint its conditional norm jumped from 0.030 to 3.13 times A3, while the combined cosine fell from 0.318 to 0.137. Simply increasing signal magnitude is a poor selection rule.
- **A7.** At the prefix A7 assigned just 2.21% to the least similar of seven in-batch positives, compared with 14.29% under A1. Reassigning the target helped the proxy early. At the A7 endpoint the true target beat its reassigned control with nearest centers (0.392 vs 0.366), but was only 0.007 ahead of A1. A late A7 test is more informative than assuming every diffusion method should turn off early.

These are local probes in evaluation mode, with FP32 inference and FP64 graph arithmetic. They omit the encoder Jacobian, the ArcFace gradient, batch-statistic changes, clipping, momentum and optimizer updates. The gallery is disjoint within the probe only. Differences are descriptive and cannot establish final accuracy, significance or causal harm from late regularization. [Raw aggregate metrics](walk_probe.csv) include the separate positive and negative directions, ratios of norms and exit-free controls. The [training-batch projection study](README.md#gradient-and-implementation-checks) measures a different quantity.

## Proposed experiments in order

1. **Isolate sampling.** Use a shared uniform prefix, then compare A0, A2 and A3 under uniform and mixed sampling. A concrete first mixed policy uses one focal identity, seven nearest classifier neighbors and eight uniformly drawn remaining identities. Keep K = 8 and rotate focal identities. Measure coverage, class frequency, batch normalization and throughput. Freeze a common training-only mining schedule across arms within a seed so the loss comparison sees the same images. Include a gradient-scale-matched A2 control before claiming a gain from path length. [Graph Sampling, CVPR 2022](https://arxiv.org/abs/2104.01546) motivates neighboring classes for person re-identification. [AdaptiveFace, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_AdaptiveFace_Adaptive_Margin_and_Sampling_for_Face_Recognition_CVPR_2019_paper.pdf) uses prototype mining for face recognition. The proposed sampler mixes random and mined identities and still uses a full classifier.
2. **Test timing separately.** Run the [dynamic plan](../../DYNAMIC.md#optional-learning-rate-control) on the original sampler with `--match-lr`. Compare A5v2-early to A3-early, fixed and reduced-weight controls. The weak control matches total β but gets only 52% of the early arm's scheduled LR × β. The new seventh arm matches that second quantity. Report wall time and final performance. [Li et al., 2026 preprint](https://arxiv.org/abs/2604.15451) already explore distillation confined to early training with a frozen weaker teacher. A time schedule alone is a limited novelty claim.
3. **Test whether geometry adds anything.** If mining helps, compare A1, A7 and reassigned A7 from the same mature prefix with the same sampler. Separately compare A3 to a survival objective based on Q and keep a uniform-target control. [CCLP, ICML 2018](https://proceedings.mlr.press/v80/kamnitsas18a/kamnitsas18a.pdf) already uses label agreement along a walk. [OBD-SD, 2024](https://link.springer.com/article/10.1007/s44267-024-00051-0) already matches direct student similarities to diffused minibatch relations from an earlier teacher. Our same-step identity mask and finite walks differ, but neither diffusion nor self-distillation alone establishes novelty.
4. **Tie the next design to verification.** Consider weighting only pairs near a training-only operating threshold, with a matched one-hop control and a separate check of cross-block positives. [Evaluation-Oriented Knowledge Distillation, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf) motivates focusing on relations that change decisions at selected false-positive rates. Fix the policy and primary comparisons before an untouched confirmation cohort. Report actual FAR, paired identity intervals, per-seed TAR and wall time. A sampler-only benefit should be reported separately from any teacher contribution.

## Reproduction

Use the [private run layout](../../TRANSFER.md) and a new output path. The probes export aggregate CSVs only. They do not initiate training. For the figure, place the new walk CSV beside the existing `teacher_signal.csv` in this report directory or use the checked-in aggregates.

```sh
python -m face.studies.verification_errors --device cuda --output runs/inspection/errors
python -m face.studies.walk_probe --device cuda --count 128 --output runs/inspection/walk_probe.csv
python -m face.dynamic_study --seeds 42 --match-lr
python face/reports/digiface/plot_walks.py
```

Both probes accept `--device cpu`. The first checks the original pilot validation fingerprint. The second checks the training fingerprint. Unit tests compare objective gradients against the production losses, exercise the path intervention, check gallery separation, compare decision ties with the verification code and validate the learning-rate control with the PyTorch scheduler.
