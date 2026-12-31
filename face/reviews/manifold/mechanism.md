# What changes when a face turns?

[Main results](README.md) · [Pose literature](literature.md) · [Proposed controls](limits.md)

## A curve in embedding space

Let $z_i(\theta)$ denote a unit embedding of person $i$ at physical yaw $\theta$, with other conditions fixed in the idealized model. For small changes, a differentiable curve satisfies $z_i(\theta+h)\approx z_i(\theta)+h v_i(\theta)$ with $z_i^\top v_i=0$. Its tangent is local. Self-occlusion, cropping, illumination and expression can change this relation. Even when a smooth curve exists, a long path on it connects photos of the same person. Treating its length as a penalty can work against pose invariance.

On the [FEI sequences](FEI_PLAN.md) we measured the sum of angular distances between consecutive **embedding** vectors. Under a uniform permutation each unordered pair is adjacent with probability $2/n$. This gives an exact random-order reference without a Monte Carlo estimate.

| Model | Mean ordered length, radians | Random-order expectation | Relative reduction | People below expectation |
| --- | ---: | ---: | ---: | ---: |
| [MobileFaceNet](paths/geometry.json) | 3.922 | 5.705 | 31.26% | 200/200 |
| [A0](paths_local/geometry.json) | 4.384 | 6.096 | 28.08% | 200/200 |

The check supports local continuity. The mean endpoint angles were only 0.803 and 0.843 radians. The observed path bends or fluctuates substantially relative to a single great-circle segment. The cumulative lengths can include noise. In both [MobileFaceNet](paths/distances.csv) and [A0](paths_local/distances.csv), mean cosine increases slightly at gap nine relative to gap eight. A global one-to-one yaw metric would need stronger evidence.

**Interpolation.** Enroll views 1, 4, 7 and 10. Hold out the other six. Compare 200 candidates for rank one. Evaluate verification separately within five groups of 40 with thresholds from the other four. For each identity score the closest point on any of three short spherical arcs through its four enrollment vectors. Test all 12 orderings up to reversal. `path_147X` is the observed order with X denoting view ten. The [implementation](../../studies/pose_templates.py) projects the probe onto the endpoints' plane. If the projection lies outside the positive cone, the better endpoint wins. This maximizes cosine exactly. Normalized linear interpolation describes the same set of directions.

The actual order had the largest mean margin to the top impostor for [MobileFaceNet](paths/summary.csv) and [A0](paths_local/summary.csv). Its gain versus the average of the eleven alternatives was 0.00768 [0.00709, 0.00824] and 0.00528 [0.00464, 0.00595] respectively. Intervals resample people 10,000 times with the gallery fixed. The gain over maximum cosine to any observed view was 0.01263 and 0.00503. Rank-one changes versus the mean were zero and one additional correct decision out of 1,200. The smaller [MobileFaceNet](paths/paired.csv) and [A0](paths_local/paired.csv) changes in rank constrain claims of practical benefit. Affine scores use a different scale, so their absolute margins are not comparable to cosine.

## Did the third hop follow the physical rotation?

Keep both profile endpoints and near-frontal view 11 in every graph. All 40 people in each panel contribute two references. Every method sees the same endpoints and reference photos. The first three gallery pairs use one fixed roster for both probes. The last two condition the layout on probe side. These controls use an extra pose label. Each cutoff is fitted in the other four folds at a 1% target. The table shows actual TAR / FAR in percent for 400 genuine and 15,600 impostor comparisons with A0.

| Two reference views per person | Symmetric H2 | Symmetric H3 | Mean H3 fraction through two correct-identity references |
| --- | ---: | ---: | ---: |
| Near front, 5 and 6 | 92.25 / 1.038 | 88.75 / 1.006 | 96.01% |
| Intermediate, 3 and 8 | 95.00 / 1.000 | 86.00 / 1.026 | 89.64% |
| Both sides near profile, 2 and 9 | 96.50 / 0.987 | 83.25 / 1.006 | 86.06% |
| Same side, 2 and 4 or 9 and 7 | 95.75 / 1.013 | 95.00 / 1.026 | 96.04% |
| Opposite side, 9 and 7 or 2 and 4 | 90.75 / 1.000 | 86.50 / 1.006 | 92.06% |

[Trace results](bridge/summary.csv) · [Fold counts](bridge/folds.csv) · [Full A0 comparison](fei_graph_local/summary.csv) · [MobileFaceNet](fei_graph/README.md)

H2 can use the same reference to connect the two endpoints. H3 needs two distinct references because the reference graph has no self-loops. With only two references per identity, a path entirely inside the genuine identity has two possible orders. We summed those contributions inside the existing score without masking or renormalizing the graph. Identity labels enter this audit only. The joint drop in within-person share and TAR is descriptive. Changing the layout also changes degrees and competing neighbors.

**A directional test has a hidden limitation.** For probe $a$, target $b$, outer reference $o$ and inner reference $i$, compare $a\to o\to i\to b$ with $a\to i\to o\to b$. When both paths exist and affinities are symmetric on the reference edge,

$$
\frac{p_{o,i}}{p_{i,o}}
=\frac{W_{ao}G_{oi}W_{bi}}{W_{ai}G_{io}W_{bo}}
=\exp\left(\frac{s(a,o)-s(a,i)+s(b,i)-s(b,o)}{\tau}\right).
$$

Both reference degrees cancel. The symmetric endpoint factor cancels too. We [verified the equality](../../studies/pose_bridge.py) numerically on each active pair of paths. This argument concerns the two orders of one edge. It does not remove the edge from the full score.

On the same side, A0 favored the outer-first path on 394/400 comparisons. Both paths existed in 399. With **opposite-side** references, outer-first still won 380/400. The frontal target preferred the inner reference 378/400 times in both cases. The apparent direction can arise from the endpoint cosines alone. This is weak evidence for a learned physical trajectory.

## Does a person's change of view repeat?

[Pointing’04](detection/README.md) has two series for each of 15 people. We reverse enrollment and probe series, always using separate pictures. A short spherical arc gives a model for interpolating embeddings, without requiring actual camera rotation to follow a geodesic. Enrollment uses −60°, 0° and +60°. Inside-range probes are ±15°, ±30° and ±45°. Outside-range probes are ±75° and ±90°.

| A0 rule | Inside, correct of 180 | Outside, correct of 120 |
| --- | ---: | ---: |
| Frontal only | 145 | 81 |
| Normalized mean | **159** | **106** |
| Best individual photo | 151 | 96 |
| Ordered arcs | 156 | 100 |
| Known pose interpolation, clipped at endpoints | 154 | 93 |

MobileFaceNet ranked every probe correctly with every rule. The [full results](turn/recognition.csv) include both other orderings. The 300 decisions reuse 15 participants. They are unsuitable for low-FAR conclusions.

For unit frontal $x$ and turned $y$ we used $v=\log_x(y)=\theta(y-x\cos\theta)/\sin\theta$ where $\theta=\arccos(x^\top y)$. We transported each tangent to a common pole $p$, the normalized mean of all frontal embeddings, using $v' = v-(v^\top p)(x+p)/(1+x^\top p)$. This transductive coordinate choice uses frontal embeddings from both series. We compared unit directions across series. At ±45° MobileFaceNet gave a mean direction cosine of 0.656 for the same person and sign versus 0.085 for other people. For a reversed sign these fell to 0.384 and 0.061. A0 showed weaker separation. [Angle breakdown](turn/directions.csv).

A post-hoc control removes the frontal reference entirely. Match normalized differences $z(+\theta)-z(-\theta)$ across series. At equal absolute pan MobileFaceNet scored 180/180, also achieved by the ordinary paired mean. A0 scored 117/180 with the difference and 170/180 with the mean. Skin texture, alignment, capture conditions or other stable asymmetries can survive subtraction.

## What survives on harder photos?

For two unit inputs $a,b$, put $m=(a+b)/2$ and $v=(b-a)/2$. Define $n,w$ analogously for $c,d$. The aligned and reversed template scores are exactly

$$
\frac{a^\top c+b^\top d}{2}=m^\top n+v^\top w,\qquad
\frac{a^\top d+b^\top c}{2}=m^\top n-v^\top w.
$$

This tests an explicit contrast without adding a fitted weight. Include cosine between unit means separately, since their norms contain information. [All cross-view controls](contrast/summary.csv) include the best of the two assignments, the unnormalized mean dot product and the difference alone.

On FEI, differences between views 1 and 10 matched the same person's differences between views 3 and 8 in 98.25% of directed MobileFaceNet comparisons versus 100% for the mean. On CFP, independently draw two frontal and two profile photos per person. Construct two disjoint frontal/profile templates. Search all 447 candidates in both directions for 20 draws. Profile side and precise yaw are unknown. This is a separate identification task from the [single-probe test](README.md).

| Rank one over 17,880 repeated queries | Mean cosine | Difference cosine | Aligned | Swapped |
| --- | ---: | ---: | ---: | ---: |
| A0 | 18.26% | 4.17% | 16.68% | 5.02% |
| MobileFaceNet | 99.84% | 47.39% | 99.64% | 97.93% |

**Two near-tie questions.** The [paired comparison](contrast/ties.csv) first takes the closest impostor to each genuine score within a strict 0.005 gap in mean cosine. A0 had 13,038 such triples. The actual mean baseline was 51.85% and difference cosine scored 61.85%. MobileFaceNet had only 13 such triples from six people, with the mean correct on six. This selection requires the true answer.

A separate decision rule takes the top two mean candidates without labels. Switch to difference cosine only if their gap is below 0.005. A0 triggered on 3,041 queries. It fixed 132 and broke 103, for a gain of 0.16 percentage points across all queries. MobileFaceNet triggered nine times across six people and gained one correct decision. This post-hoc rule is unvalidated. Repeated draws do not create additional independent identities.

**Transfer to a single frontal template is harder.** For the [CFP displacement check](study/transport.csv) we estimate the average change from frontal to profile using only the other nine folds, or borrow changes from eight nearby frontal templates. Predictors and probes are separate from the two shift measurements. The [implementation](../../studies/pose_transport.py) includes a shuffled donor control and a single radial-shrinkage coefficient. On MobileFaceNet, radial shrinkage matched residual directions at 86.58% rank one yet reduced actual profile identification from 95.75% to 92.39%. The neighbor rule reached 95.30% versus 95.53% with shuffled changes. A predictable residual can encode identity or regression to the mean. Fitting it well does not guarantee better decisions.
