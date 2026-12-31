# Can an indirect path break a near tie in face verification?

## Question and scope

E1 asks whether a fixed path score ranks hard genuine pairs above similar impostors more often than the **observed** direct cosine ranking. E2 asks whether it beats simpler uses of the same references. This protocol fixes both tests before scoring new identities. No encoder updates, feature selection on outcomes, test-time label masks or tuning on the fresh panels are planned.

A match on cosine does not balance the sign of the score gap. For example, a positive at 0.420 and a negative at 0.417 always give a correct direct decision even though the gap is only 0.003. We compute the direct score on exactly the same triples as each challenger.

## Model, cohorts and pairing

- Freeze ArcFace A0, seed 43, last epoch 77 of the positive weighting study. Use the normalized 512-D embeddings without test-time augmentation. Checkpoint SHA-256 is `902de0b95323b537b2e7b664baa90013ed661f538319b30b2deb166b7a6bde94`.
- Use DigiFace subjects 6000–7999. Each contributes 12 endpoint images and 8 separate reference images (3 + 2 per consecutive block of 18 image numbers). Shuffle within each subject with seed string `2029:{subject}`. Use disjoint RGB checks. Blocks balance the draw and carry no attribute labels.
- Independently shuffle the sorted 2,000 subjects and then 2,000 reference-only subjects 4000–5999, using successive NumPy default_rng(2030) permutations. Split each into 25 panels of 80 people. Panels share no people. The external subjects come from the earlier study and supply eight images each from its existing panel. Archive 8000–9999 stays unused.
- In each panel all 960 endpoint images serve as anchors and potential candidates. **Covered** uses the 640 separate images of these same 80 people. **External** replaces all 640 with images of 80 other people. The endpoint triples stay identical. The gallery change also changes the subject pool and archive. It is a stress test of dependence on additional views.
- All selection uses float64 cosine between stored unit embeddings. For each ordered genuine pair (a,p) and every different-person n let d = s(a,p) − s(a,n). No camera, block, identity or correctness information is available to the graph. Labels are used by the evaluator for matching, pairing cohorts and scoring only.

| Set | Rule | Reason |
| --- | --- | --- |
| Nearest (primary) | Keep one n minimizing absolute d per ordered positive if the gap is strictly below 0.005. Break exact distance ties by first endpoint index. | Natural direction, at most one vote per eligible positive in a panel. |
| All | Use all n with absolute d below 0.005. | Expose weighting by the number of plausible impostors. |
| Tight | Repeat Nearest with 0.001. | Check sensitivity to residual differences. |
| Bracket | Keep only positives with a strict negative on each side within 0.005. Take the closest on each side, giving one vote to each. | Balance direction by construction. Only here is the direct score necessarily 50%. |
| Tight bracket | Repeat Bracket with 0.001. | Check the effect of unequal absolute gaps within brackets. |

Report coverage, both gap directions, ties, median gap on each side and the fraction ranked correctly. Ties receive half credit. E1b measures correction when d < 0. E1c measures preservation when d > 0. Report wins and losses against cosine as well as balanced accuracy. No assumption of 50% on the naturally selected triples enters a test.

## Scores fixed in advance

All endpoint-to-endpoint edges are absent, including both directions of both candidate links. Every endpoint Q attaches to its 30 closest references R. References are linked by the undirected union of their 30-nearest-reference lists excluding self. Each edge is reciprocal and has weight exp(cosine / 0.07). Let P be the row-normalized matrix of the full undirected graph.

```text
H2 = P_QR P_RQ
H3 = P_QR P_RR P_RQ
H4 = P_QR P_RR P_RR P_RQ
```

Intermediate nodes must be references. H3 is primary because it is the first score to use a reference-to-reference edge in the path. All scores are directed from anchor to candidate. The comparison concerns ranked candidates, so no per-row rescaling is required.

Controls are direct cosine, candidate weighted degree, local scaling (twice direct cosine minus each endpoint's mean top-30 similarity), count of shared references, Jaccard, cosine between unweighted reference centroids, cosine between affinity-weighted reference centroids and H2. Jaccard is rank-equivalent to shared count here. For a topology control keep all endpoint links, randomize only the reference graph via double-edge swaps preserving the unweighted degree of every reference and the multiset of edge weights, then row-normalize again. Attempt ten swaps per undirected reference edge with a deterministic seed. Record accepted swaps. H4 is exploratory.

## Decision rule and checks

1. Use unweighted means of the 25 panel accuracies. Resample whole panels in pairs across methods (10,000 draws, seed 2031) to keep repeated anchors, negatives and references together. Report pointwise percentile intervals and simultaneous 95% bands using the 95th percentile of the maximum absolute centered bootstrap difference. The primary family includes H3 minus every listed control including rewired H3, on Nearest in both gallery conditions. Interpret uncertainty conditional on one encoder, sampling protocol and 25 panels.
2. Require the lower simultaneous bound against observed cosine to exceed zero for evidence of a conditional ranking gain in that gallery. Require positive lower bounds against all controls there for a distinct H3 advantage. Check the direction on tighter matches, brackets and all eligible negatives. Report any reversals. A positive result restricted to Covered would motivate investigating the role of same-person references.
3. As a secondary check, pool **all** directed within-panel endpoint pairs without cosine filtering. Use panels 1–12 to set a separate threshold per method and gallery at FAR 0.1%, rejecting ties at the first excluded score. Report achieved FAR and TAR on panels 13–25, including ties and zeros. Compare cosine, the two centroid methods, shared count and H2–H4. This is a transductive gallery diagnostic with its own protocol. Do not compare these rates directly with the earlier verification benchmark.
4. A win in this screen does not estimate conditional mutual information, identify an appearance cause, prove generalization to real images or demonstrate that encoder training can transfer the signal. Verify a promising signal by a separate gradient intervention before a new training run.
