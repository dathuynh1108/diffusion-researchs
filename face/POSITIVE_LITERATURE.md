# Literature review for the 77-epoch positive weighting study

[Experimental plan](POSITIVE77.md) · [Prior evidence from A0–A7](reports/digiface/residual/AUDIT.md)

## Research question

Do finite within-identity walks identify positive pairs that a simpler weight cannot recover? Two mechanisms can produce superficially similar improvements. Short paths can redistribute mass toward particular views of a person. A shared reference can shift supervision toward people whose views are consistently difficult. A model can change both at once. The five-arm experiment separates the finite-walk comparison from the choice of reference.

This is a targeted review of primary papers and preprints. Searches covered graph diffusion and self-distillation, positive mining and pair weighting, query-specific versus global ranking, low-FAR training, image quality, and synthetic face variation. The criterion for relevance was overlap in the **selection rule**, **teacher**, **operating point** or **evaluation design**. Similar names alone carry little weight. This is not an exhaustive priority search. Preprint claims below should be checked against the published versions before submission.

## 1. Prior art closest to the proposed contribution

| Precedent | What it already establishes | Consequence for this experiment |
| --- | --- | --- |
| [Mining on Manifolds, CVPR 2018, §3.3](https://arxiv.org/pdf/1803.11095#page=4) | Uses differences between manifold neighbors and direct Euclidean neighbors to discover positives, with the converse providing negatives. | The broad idea of mining through disagreement is established. Residual uses a continuous positive gain inside labeled identity groups instead of discrete unsupervised neighbor sets. This difference alone does not establish a contribution. |
| [Online batch diffusion and self-distillation, 2024](https://link.springer.com/article/10.1007/s44267-024-00051-0) | Diffuses batch relationships from a previous-epoch teacher and transfers relational supervision to a student. | A graph teacher and direct student have precedent. Our simultaneous detached graph, identity mask and finite depths require ablations. |
| [ICD-Face, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Yu_ICD-Face_Intra-class_Compactness_Distillation_for_Face_Recognition_ICCV_2023_paper.pdf#page=4) | Uses feature banks to obtain same-person pair distributions for teacher and student. | Positive similarity distillation is established in face recognition. Restricting the graph to seven other images provides a different information budget. |
| [Global Average Precision for Representation Learning, preprint](https://arxiv.org/abs/2610.09863) | Motivates a global ranking across queries when downstream decisions use a shared threshold. Its surrogate compares positives and negatives jointly. | The rationale for cross-query comparability has close prior art. Pooled uses only a shared positive-affinity reference. It cannot optimize global AP or an impostor quantile directly. |
| [UniTSFace](https://arxiv.org/abs/2311.02523) | Expresses verification through an explicit unified threshold for positive and negative comparisons. | A shared decision criterion is already an active face-recognition objective. The batch mean in Pooled is a positive mining reference with no direct deployment interpretation. |

The narrowest potentially useful result would identify when a finite walk adds information beyond its stationary distribution **and** improves low-FAR verification at fixed training and inference budgets. A null result would redirect attention to the statistics discarded by the selector. Either outcome needs replication.

## 2. Why compare finite and stationary targets?

[Learning by Association](https://arxiv.org/abs/1706.00909) uses cycles through unlabeled examples to encourage returning to the correct class. [Compact Latent Space Clustering, ICML 2018](https://proceedings.mlr.press/v80/kamnitsas18a/kamnitsas18a.pdf) uses multistep Markov transitions with label consistency along the chain. These distinctions matter for A3, where endpoint mass can include trajectories that left an identity and returned. The present graph is restricted to same-person positives, removing escape as an explanation.

For an undirected weighted graph, detailed balance makes stationary mass proportional to node strength. This is a standard random-walk result covered by [Masuda, Porter and Lambiotte](https://arxiv.org/abs/1612.03281). Here the transition is Tᵢⱼ = Kᵢⱼ / dᵢ, so dᵢTᵢⱼ = Kᵢⱼ = dⱼTⱼᵢ. The dense eight-view graph contains cycles of lengths two and three. The self-excluded long-run destination distribution follows immediately. Degree is therefore a mechanistic control with no learned parameters.

[Locality Preserving Markovian Transition, ICML 2025](https://proceedings.mlr.press/v267/luo25n.html) addresses loss of local information in diffusion-based retrieval. Its setting includes re-ranking. In this study the graph is training-only, so local information must survive the encoder update and improve the raw cosine ranking. The prior pilot found high gradient alignment with Degree late in training. Similar gradients at a checkpoint do not prove identical training trajectories.

**Falsification.** A gain over A0 but none over Degree is insufficient evidence for finite paths. A gain over Degree but none over Cosine leaves a simpler direct rule competitive. Compare all three and report the achieved false-accept rate.

## 3. What does the positive selector learn?

[ArcFace](https://arxiv.org/abs/1801.07698) learns angular separation against class proxies. [Supervised Contrastive Learning, NeurIPS 2020, §3](https://papers.nips.cc/paper_files/paper/2020/file/d89a66c7c80a29b1bdbab0f2a1a94af8-Paper.pdf) analyzes gradients from multiple positives. In our implementation, the row derivative of A1 with respect to cosine logits is proportional to P − U. For A2 it is P − T, where P is the full student and T conditions it on same-identity positives. Subtracting leaves T − U. Cosine keeps the attractive part, detaches it and normalizes over the batch. A similar comparison between A7 and A2 yields T − D, with D the finite teacher endpoint distribution. These are relations between logit derivatives before truncation and scaling, not identities between final objectives.

[SINCERE](https://arxiv.org/abs/2309.14277) highlights that SupCon may repel some same-class examples and changes the denominator to handle the issue. [Multi-Similarity Loss, CVPR 2019](https://arxiv.org/abs/1904.06627) explicitly treats mining and relative pair weights as design choices. [Circle Loss, CVPR 2020](https://arxiv.org/abs/2002.10857) assigns different emphasis according to deviation from target similarities for positive and negative pairs. [Easy Positive Triplet Mining](https://arxiv.org/abs/1904.04370) gives an important counterexample to always pursuing the hardest positives. Retrieval can benefit from preserving multiple modes. In verification, every genuine pair can be queried, even when its two views have no close bridge.

[CurricularFace](https://arxiv.org/abs/2004.00288) changes emphasis on hard negatives as training progresses. [AdaFace](https://arxiv.org/abs/2204.00964) makes the margin depend on a quality proxy. Neither supports inferring an optimal switch-off epoch from an early TAR peak. An actual timing claim would require a shared intermediate checkpoint and matched remaining learning rates.

**Falsification.** A selector can emphasize currently missed positive pairs by construction. Hide both images of a pair and ask whether the identity receives weight from its other views. Compare with uniform, per-anchor, and identity-centered selectors. Even a positive association on withheld views cannot establish the benefit of a gradient update.

## 4. Where a positive-only rule can fail

[Histogram Loss](https://arxiv.org/abs/1611.00822) models the chance that an impostor outranks a genuine. [Distribution Distillation Loss](https://arxiv.org/abs/2002.03662) uses easy and hard face similarity distributions. Both motivate examining distributions rather than one mean cosine. Overall ordering and the operating point at FAR 0.1% can disagree.

[AnchorFace, AAAI 2022](https://cdn.aaai.org/ojs/20063/20063-13-24076-1-2-20220628.pdf#page=3) estimates an operating threshold using a maintained set of features and trains with softened acceptance criteria. [Evaluation-oriented Knowledge Distillation, CVPR 2022](https://arxiv.org/abs/2206.02325) identifies teacher–student differences relevant to false and true positive rates. These are direct precedents for threshold-aware supervision.

Our 16 × 8 batch contains 448 unordered genuine pairs and 7,680 unordered impostor pairs. At FAR 0.1%, only about eight impostors inform the empirical tail. At 0.01% the budget is below one. A batch estimate is noisy, and averaging batch quantiles need not recover a pooled quantile. Hard-negative mining would further change the reference distribution. We therefore leave an impostor-bank approach out of the five arms. It would change the data history, operating objective and information budget simultaneously.

**Falsification.** Report achieved FAR at the independently calibrated threshold and compare TAR again at a common test false-accept budget. The second comparison uses test labels. If the ranking reverses, inspect calibration and the impostor tail before claiming a general gain.

## 5. Appearance and synthetic data

[DigiFace-1M, §3](https://arxiv.org/pdf/2210.02579#page=4) describes four accessory sets with 18 images per set for the 72-view subset. Other factors vary as well. This does not establish a one-to-one correspondence between contiguous filename ranges and controlled interventions. [Attributes Shape the Embedding Space of Face Recognition Models](https://arxiv.org/abs/2507.11372) reports geometric structure related to facial and image attributes despite identity-only labels. [Goldilocks Test Sets for Face Verification](https://arxiv.org/abs/2405.15965) motivates testing both genuine pairs with large appearance changes and impostors with similar appearance. Our filename analysis addresses only a proxy on the first side.

[Digi2Real](https://publications.idiap.ch/attachments/papers/2025/George_WACV2025_2025.pdf) studies the realism gap of synthetic training data. [Investigation of Accuracy and Bias in Face Recognition Trained with Synthetic Data](https://arxiv.org/abs/2507.20782) evaluates the role of within-class variation and generalization to real benchmarks. [IDperturb, preprint](https://arxiv.org/abs/2602.18831) changes the synthetic generation process to increase variation. The present comparison holds both generated images and sampled batches fixed. Its strongest possible conclusion is about held-out DigiFace verification for this training recipe.

## Decision after the screen

- If finite walks have an advantage, replicate across seeds and compare with a control that preserves identity weight but changes partner choice.
- If pooling improves transfer to withheld views and verification, isolate identity-level offsets from changes in pair concentration. An identity-centered control is the next experiment.
- If neither comparison survives, retain the direct baseline and inspect remaining errors. A sampler-only experiment could draw two images per filename block and compare against equally sized randomly assigned blocks. That would test diversity without adding a new training loss.
- If the impostor tail explains the ranking, benchmark an explicit operating-point method against established threshold-aware baselines with an independent calibration set.

These are alternative research directions. None is silently combined with the five trained objectives.
