# When do extra views improve face verification?

**[Graph supervision with one photo per side](teacher_study/SINGLE.md).** An intervention on return probabilities isolates when a training graph favors same-photo information. [Paired results](teacher_study/results/compact/contrasts.csv) · [Standalone inference](teacher_study/analysis/compact_head.py)

**[Teacher signal and gallery coverage](teacher_study/README.md).** New CFP probes test what a student can learn from additional views. When only one person in a pair has references, both endpoints can still pass the support gate. [Matched thresholds](teacher_study/AGREEMENT.md) · [Earlier controls](teacher_study/GALLERY.md) · [Related work](teacher_study/SOURCES.md)

**[Independent audit of two-photo scoring](robust/README.md).** On 32,000 fresh probes the gain repeated at a fixed pooled budget. False accepts more than doubled in the fifth with the least similar enrollment photos. At a fixed allowance per template, the scalar term had no effect and the remaining +21 was uncertain. [Geometry](robust/GEOMETRY.md) · [Profile failures](robust/profile/README.md) · [Reproduce](robust/REPRODUCE.md)

**[Two-photo verification](local/README.md).** On 31,992 fresh MS1MV2 probes, the full score recovered 63 genuine accepts at the same 12,790 false accepts as the mean. Using just the similarity between enrollment photos recovered 49. The extra gain from the direction remained uncertain, and [CFP profile verification](local/axis_cfp/README.md) regressed at the strict operating point.

**[Personal changes of view](motion/README.md).** On a second MS1MV2 panel, a same-person reference helped recover the order of two unseen photos. Its advantage over a larger shared model was uncertain. Adding the signed difference to the mean preserved all six MobileFaceNet verification misses. [Switching reference sides](motion/SIDES.md) explains why one direction can be a poor description of an entire turn.

**[Pose and multi-view geometry](manifold/README.md).** The original synthetic filename blocks have no verified pose labels. We therefore tested real viewpoints on CFP, FEI and Pointing’04. Neighboring views trace a shorter path than random order. Adding two profile photos to a four-photo template improved profile verification on CFP. The tested curves did not consistently outperform a normalized mean. [Path decomposition](manifold/mechanism.md) and the [detector check](manifold/detection/README.md) separate graph behavior, box agreement and recognition.

**Keep local ArcFace for single-image verification.** The new evidence favors a narrower problem in face recognition. Can a verifier recognize when a mixed gallery has enough evidence for **both** faces to justify changing a cosine decision? The same gallery can help substantially when a person is represented and severely mislead when only an impostor is represented.

**The strongest result is at inference.** On 1,600 separate DigiFace identities, consult the gallery only if each endpoint has at least two sufficiently similar references. Otherwise use cosine. At exactly 9,336 false accepts, symmetric H3 with this fallback reached **92.32% TAR** with full coverage and **90.38%** with half coverage. The same fallback with weighted centroid gave 91.53% and 89.76%. Direct ArcFace gave 88.48% in both conditions. The four planned contrasts were positive on all ten panels. These are ROC comparisons. The [report](routing/README.md) also gives the actual fixed-threshold decisions.

**Evidence for a third hop is weaker.** A post-hoc two-hop control with the same normalization already reached 92.20% and 90.33%. The main lead is selective use of shared reference evidence. A specific multi-hop contribution still needs testing against that control.

**[E3–E5](distance/README.md) keep the teacher on hold.** None of 54 distance rules beat the routed centroid at both coverage levels on the reused DigiFace panels. A [paired verification test](distance/decisions/README.md) changed the roster at fixed thresholds. Losing support flipped 90.92% of genuine decisions for ungated symmetric H3, versus 0.23% after changing unrelated donors. The [real-image pilot](distance/real/README.md) also found a reversal in two-step distance rankings, with much weaker direct recognition from this synthetic-trained encoder.

[Conditional gallery use](routing/README.md) · [Single-image training trials](transfer/README.md) · [One-slot intervention](intervention/README.md) · [All previous benchmarks](../reports/digiface/README.md)

![The same reference intervention can help or harm ranking. Without a fallback, performance collapses as reference coverage declines.](support.png)

Panel A changes one slot in an auxiliary gallery and holds the three candidate images fixed. Panel B uses all verification pairs, each method calibrated separately for the respective coverage. Neither panel uses the fallback rule. The [plot script](plot.py) uses only public aggregate counts.

## Three questions with different answers

| Question | Strongest evidence | Decision |
| --- | --- | --- |
| Does a training graph improve the final cosine verifier? | In [three 77-epoch runs](../reports/digiface/README.md), A6 minus A0 was +0.079 percentage points of TAR with a paired interval [−0.246, +0.363]. In the [new continuation](transfer/short/README.md) symmetric H3 and uniform selection achieved the same TAR at equal false accepts. | Pause longer runs of this selector. A small benefit remains possible. |
| Does gallery evidence contain information beyond direct cosine? | On 23,944 near ties, a simple weighted centroid achieved 91.96% versus **measured** 51.04% for direct cosine. With only unrelated references, the centroid fell to 56.82%. [Two other encoders](replication/README.md) reproduce the coverage dependence. | Yes under the observed coverage. The effect cannot be attributed to pose or accessories. |
| Does connectivity matter beyond the amount of support? | [Rewiring](topology.md) while preserving binary degrees and reference strengths reduced normalized H4 ranking from 93.46% to 80.91% on Covered. The [one-slot trial](intervention/README.md) found a 41.25-point raw H3 penalty when adding only the impostor's views, and 23.79 points after removing its explicit candidate weight. | Weighted edge arrangement matters for this score. Compare with a centroid using identical references, a common fallback and the same false accept count. |

## Audit of the training premise

1. [Pipeline and data](pipeline.md) checked 47 historical trajectories and 2,350 epoch records. The schedule, labels, encoder and shared prefixes matched within studies. The local P×K ArcFace control differs from the original training recipe. Every successful update through epoch 55 in the last five long runs hit the clipping limit. Clipping can change which gradient directions matter. Its frequency alone cannot explain a failed treatment.
2. [Training mathematics](training_math.md) checked 12 objectives and their feature gradients against independent FP64 formulas. At one hop the hard teacher is the student conditioned on the identity. Matching that conditional distribution adds exactly zero to the positive mass loss. At greater depths the conditional part can contribute, but even its 10× version had only a [0.00639% loss share at epoch 77](../reports/digiface/README.md). A logging floor understated the effective number of tiny residual weights. The [fix](../tests/test_residual_ess.py) leaves training and prior scores unchanged.
3. [A7 detailed balance](reversibility.md) failed in all 2,000 reconstructed eight-view graphs. The best reversible approximation cost only 0.00000270 nats per row. It preserved the unordered target totals that drive the symmetric student gradient. That violation alone offers little explanation for the null result.
4. [Controlled teacher selection](transfer/README.md) compared ten branches from identical optimizer states. A plain ranking update on uniformly selected hard examples already helped early. At the last checkpoint, several gallery teachers solved all eligible training orderings and still provided little evidence that their choice of examples improved a new person's margin. A short continuation gave the same practical conclusion.

## What the frozen graph measures

The gallery study has **no label-masked teacher**. It scores paths from an endpoint through reference photos to another endpoint. The training studies use identities to define supervision. The two settings place different information at the model's disposal.

- [Selection audit](statistics.md) found 80.38% accuracy on Covered using only the lower density of the two candidates. That control ignores the anchor after matching. Only 34 of 12,134 evaluation triples straddled the direct acceptance threshold. A near-tie win is weak evidence about verification. [Cohort normalization](cohort.md) and the [Gaussian simulation](null.md) further separate density and repeated views from visual nuisance factors.
- [Path algebra](path_math.md) gives $H_3(a,b)=d_b B_3(a,b)$ with symmetric $B_3$. The candidate multiplier is the sum of its top-30 reference affinities. On 12,059 crossovers, removing it reduced switches toward the represented candidate from 9,977 to 3,507. Switches away rose from 51 to 1,893. The gallery still changes both the links and the remaining kernel.
- [Direct imitation](graph_prior.md) has a simple limit. With equal weight for both gallery conditions, a deterministic gallery-free student can agree with H3 on at most 58.42% of those paired choices. The correct identity never changes. Its recognition accuracy can exceed this agreement limit. The bound does not apply to the distinct A7 target.
- [Geometry](intervention/paths/geometry.csv) shows entries above one after diagonal normalization of $B_3$ in all 75 panel/gallery combinations. Such a matrix cannot be a cosine Gram matrix. Normalized H4 is a Gram matrix by construction. This addresses exact score representation only. A ranking loss need not reproduce every entry.

### Ranking and verification can disagree

These are exploratory part 4 results for seed 43. Rank averages the 25 panel accuracies at absolute cosine gap below 0.005. TAR and actual FAR use unfiltered pairs on 13 evaluation panels after calibration on 12 separate panels for each method and gallery. All values are percentages. No fallback is applied here.

| Rule | Covered rank | Covered TAR / FAR | Half TAR / FAR | External TAR / FAR |
| --- | ---: | ---: | ---: | ---: |
| Direct cosine | 51.04 | 87.31 / 0.1018 | 87.31 / 0.1018 | 87.31 / 0.1018 |
| Weighted centroid | 91.96 | 94.59 / 0.0998 | 46.63 / 0.1172 | 22.63 / 0.0763 |
| H3 | 83.52 | 87.65 / 0.0879 | 32.11 / 0.1049 | 5.00 / 0.0816 |
| Symmetric H3 | 92.80 | 95.15 / 0.0896 | 47.61 / 0.0906 | 6.91 / 0.0939 |
| H3 divided by candidate mass | 93.89 | 94.15 / 0.0782 | 8.71 / 0.0902 | 6.14 / 0.1052 |
| Normalized H4 | 93.46 | 93.13 / 0.0941 | 51.61 / 0.1098 | 20.16 / 0.0882 |

[Full table](intervention/paths/summary.csv) · [Cutoffs](intervention/paths/rates.csv) · [Rankings](intervention/paths/rankings.csv) · [Crossovers](intervention/paths/crossover.csv) · [Half-coverage strata](intervention/paths/strata.csv)

## Research gap and novelty risks

[Graph and retrieval studies](graph_prior.md), [face distillation](face_distillation.md) and [cohort and enrollment work](cohort_prior.md) cover the closest precedents. These memos record the design stage. The new experiments address a subset of their proposed controls.

- [Mining on Manifolds](https://arxiv.org/abs/1803.11095) and [online batch diffusion and self-distillation](https://link.springer.com/article/10.1007/s44267-024-00051-0) already connect neighborhood geometry to metric learning. [Adaptive angular distillation](https://cdn.aaai.org/ojs/20249/20249-13-24262-1-2-20220628.pdf#page=2) and [EKD](https://openaccess.thecvf.com/content/CVPR2022/papers/Huang_Evaluation-Oriented_Knowledge_Distillation_for_Deep_Face_Recognition_CVPR_2022_paper.pdf) cover multiple-view supervision and verification-oriented teaching in face recognition.
- [Radenović et al.](https://openaccess.thecvf.com/content_cvpr_2018/papers/Radenovic_Revisiting_Oxford_and_CVPR_2018_paper.pdf#page=7) observed that diffusion can hurt retrieval when few relevant images exist. [Subramaniam et al.](https://openaccess.thecvf.com/content_ICCVW_2019/papers/DFW/Subramaniam_Feature_Ensemble_Networks_with_Re-Ranking_for_Recognizing_Disguised_Faces_in_ICCVW_2019_paper.pdf) applied re-ranking to disguised faces. [Bhatta et al.](https://arxiv.org/abs/2508.06357) use multiple gallery views to infer enrollment. A generic graph, re-ranking step or enrollment heuristic faces strong prior art.
- A narrower question is **how much changing auxiliary identity support alters a fixed face-verification decision at low FAR, and whether explicit fallback can control the harm**. Isolating a single identity replacement, separating gallery coverage from candidate weighting, and testing a walk against the same fallback with a centroid gives a falsifiable comparison. The literature search cannot establish priority.

## What would justify a paper

Replicate on licensed real multi-view identities with enrollment and probe media separated. Use at least two encoders. Freeze thresholds on different people and report actual FAR under changing gallery size, number of views, duplicates and difficult distractors. Include the direct verifier, cohort normalization, weighted expansion, a reciprocal-neighbor baseline and reference-only graph normalization. Compare unfiltered pairs and fixed-pair interventions, including subgroup errors. A claim about pose, accessories or other nuisance features needs verified attributes or controlled image changes. A method that requires an auxiliary gallery has different deployment assumptions from ordinary pairwise ArcFace.

The current evidence is synthetic and conditional on a small number of training runs. Each report identifies the reused identities and the scope of its uncertainty. Reproduction commands live alongside the corresponding results. Public files contain only code and aggregate diagnostics. Images, private embeddings and checkpoints stay in ignored directories.
