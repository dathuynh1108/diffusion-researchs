# What the residual experiment can establish

[Results and decision](README.md) · [Protocol](../../../RESIDUAL.md) · [Earlier attribution study](../ATTRIBUTION.md)

## Findings

### High priority · The treatment changes which identities receive weight

[Normalizing positive weights over the whole batch](../../../losses.py#L178-L189) mixes two choices. For the eight images of identity b, let W(b) be the nonnegative weights, symmetrized because cosine distance is symmetric. Write M(b) = sum(W(b)) / sum(W) and P(b) = W(b) / sum(W(b)) when that identity has positive mass. Its contribution to the auxiliary is M(b) times the mean distance under P(b). Substituting a walk for a uniform target changes both M and P. A gap against Cosine alone cannot tell which change matters.

A [numerical counterexample](../../../tests/test_residual_probe.py#L13) uses the actual K, temperature, walk lengths, diagonal rule and cutoff. Each of 16 identities has two clusters of four images. Within-cluster cosine is 0.90. Across-cluster cosine is 0.10 for eight identities and 0.65 for the rest. All Gram matrices are positive definite. Both objectives give uniform conditional weight to exactly the same cross-cluster pairs and zero to all other pairs.

| Rule | Share given to the eight harder identities | Conditional pair choices |
| --- | ---: | --- |
| Cosine | 57.63% | Uniform across clusters |
| Residual | 2.69% | Uniform across clusters |

Weakly connected clusters exchange very little probability even after four steps. The residual can therefore give **less** weight to the people with the largest appearance changes. A dense kernel does not ensure useful mass reaches every hard positive. This construction demonstrates a possible failure mode. Its prevalence in the data requires a separate measurement.

The [frozen probe](../../../studies/residual_probe.py#L19) includes an identity-matched control with Residual's M and Cosine's P. When Cosine has zero mass for an identity, it falls back to Residual on that group and counts the fallback. A second control uses each positive's total incident affinity, excludes the anchor, and normalizes before subtracting the same one-step distribution. It needs no powers. Both are diagnostics on saved models. Neither control has been trained.

### High priority · Distinguish early learning from a lasting benefit

With the 30-epoch cosine LR schedule, epochs 3–10 receive 50.13% of scheduled Σ(LR × β), epochs 11–20 receive 41.93%, and epochs 21–30 receive 7.94%. The last five receive just 1.19%. These fractions describe scheduled coefficients. Actual updates also depend on clipping, momentum, skipped steps and gradient direction. A smaller late advantage could reflect baseline catch-up or little opportunity to change either model.

A test of late regularization should branch the same intermediate state, including momentum and scaler, with the same remaining LR schedule. Continue with β unchanged on one branch and set β to zero on the other. Compare with the unmodified A0 trajectory. Comparing the endpoints of independent 30- and 77-epoch cosine schedules changes the entire optimization path.

### High priority · Baselines and repeated evaluation

The initial 30-epoch A0 at seed 42 reached 76.778% development TAR. The new A0 reached 76.489%. Residual at 76.674% falls between them. At epoch 11, the old and new A0 values were 28.533% and 37.570%. Software, hardware and checkpoint states differ. There is no attribution to an individual source of drift. Use the A0 loaded from the same prefix for every contrast in this run.

The 500 calibration and 500 test identities are disjoint from training. Earlier results on these same cohorts informed this research. Confidence intervals conditional on one seed do not account for trying multiple ideas, selecting a design or random training variation. Keep this report exploratory. For a confirmatory study, define one primary endpoint and a practically useful gain before training. Lock a separate validation protocol and reserve previously unused identities for the final comparison.

### Medium priority · The filename groups are proxies

The group is integer image index divided by 18, rounded down within a person. Each training identity contributes eight images to each of four groups. Development, calibration and test use ten images per person, with group counts 3, 3, 2 and 2 in varying order. Neither training objective receives a group label. A smaller gap can result from damage to easier pairs, so inspect absolute within- and across-group rates alongside false accepts. To isolate a specific visual cause, vary it at fixed identity, pose, lighting, expression and camera.

## Data and update checks

- Recomputed the five local fingerprints and compared all decoded RGB hashes and source folder identities in a shared inventory, including the unused original 300-identity test split. All 60,800 images and all 3,000 source identities were unique. This check detects exact duplicates. It cannot exclude visually similar identities or synthetic rendering artifacts.
- Pilot development labels and calibration labels both start at 1400. These are local indices. Source folders are distinct and the scoring code never joins those two panels by integer label.
- Replayed the [sampler](../../../data.py#L203) from seed 42 for 4,500 batches. Every attempted batch had 16 identities and 128 distinct images. Each identity was drawn 28 to 78 times. Across 576,000 image slots, 44,799 of 44,800 training images appeared. The first ten epochs covered 44,142. These counts include attempts skipped by AMP.
- Of 67,200 identity draws in epochs 3–30, 48,838 spanned four blocks, 17,841 spanned three and 521 spanned two. Cross-block pairs accounted for 77.40% of these positive pairs. The uniform reference on the 10-view development panel is 82.22%. Compare weights to the reference for the same panel.
- [Prefix checks](../../../studies/residual_eval.py#L31) verify the saved warmup hash, branch configurations, data fingerprints and runtime consistency. The first two epoch logs match exactly and all 90 learning rates match the intended schedule within 1e−12. A synthetic test compares each fork to uninterrupted training. Per-batch flip and skip indices were not logged. The original run cannot prove bitwise equality of every stochastic operation.
- All three arms completed 4,498 of 4,500 attempted updates. Mixed precision skipped one shared attempt in epoch 1. The other skip occurred in epoch 15 for A0 and Residual, and epoch 28 for Cosine. A scheduled batch may therefore have updated one branch and been skipped by another. The logged skip rates, clipping rates and loss values are finite. Neither auxiliary encountered an empty-weight batch.
- The [trainer](../../../train.py#L47-L90) computes the ArcFace loss over every training class. The graph uses the local 16 × 8 batch. Clipping acts on the combined parameter gradient. The [gradient probe](../../../studies/residual_probe.py#L68) uses one forward pass per batch for all objectives and measures the change after global norm clipping. It excludes momentum and weight decay. This is a counterfactual gradient measurement, not a replay of optimizer updates.

## Review of prior experiments

All entries below are mean **test TAR differences from the corresponding A0**, in percentage points, at calibration FAR 0.1% on the same 500+500 panel. The prior experiments use three seeds. The 30-epoch bands are simultaneous over 12 contrasts at this FAR. The 77-epoch intervals are pointwise. The earlier selected-checkpoint test on 300 identities used a different protocol and is excluded.

| Method | 30 epochs [95% band] | 77 epochs [95% interval] | Interpretation |
| --- | ---: | ---: | --- |
| A0 | Reference | Reference | Matched ArcFace |
| A1 | −0.287 [−0.615, +0.040] | — | Pairwise supervision can help early and trail later |
| A2 | −0.101 [−0.428, +0.227] | — | Missing one-hop control for long training |
| A3 | −0.159 [−0.486, +0.169] | −0.095 [−0.373, +0.169] | Longer walks did not beat A2 at 30 |
| A4 | −0.270 [−0.597, +0.058] | — | Uniform teacher is a weak control |
| A5 | +0.098 [−0.230, +0.425] | — | A5 and A4 both use walks |
| A5v2 | — | +0.059 [−0.276, +0.324] | Conditional KL was multiplied by ten |
| A6 | +0.213 [−0.114, +0.541] | +0.079 [−0.246, +0.363] | Small positive means, uncertain effect |
| A7 | +0.182 [−0.145, +0.510] | +0.052 [−0.273, +0.310] | Degree weighting closely approximates its late projection gradient |

[30-epoch contrasts](../attribution_short.csv) · [77-epoch metrics](../verification.csv) · [Timing controls](../ATTRIBUTION.md)

Two differences survived the simultaneous short-schedule bands. A5 beat A4 by 0.367 points and A7 beat A1 by 0.470. Both comparisons support better positive weighting against their respective controls. Neither isolates the necessity of finite paths. A3 minus A2 was −0.058 points with negative differences for all three seeds. The early 3–10 epoch average on development was +1.123 points for A1 and +1.018 for A7 versus A0. The long A5v2 average was +2.371 at equal epochs but −0.710 at equal interpolated training time. Neither timing comparison establishes a causal speed advantage.

**Open question.** Does the finite walk change which pairs should be pulled together enough to improve fixed-threshold verification over both a matched non-walk control and ArcFace? Timing, pair selection and identity weighting need separate experiments.
