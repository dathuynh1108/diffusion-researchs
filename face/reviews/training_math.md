# What the training graph can teach

**Audit target** [d45bade](https://github.com/dathuynh1108/diffusion-researchs/tree/d45bade/face), original teacher–student specification §§3–6 and the narrowed ArcFace experiments. This memo concerns training. The [gallery paths](path_math.md) use a separate scoring graph.

**Verdict.** The tested pilot losses have the intended signs, masks and gradient paths. The main limitation is what the supervision can distinguish. A3 rewards returning to the query, A5 can reproduce the student's own within-identity preferences, and Residual places no direct penalty on confusing impostors. The one confirmed implementation defect below is a diagnostic undercount for tiny weights. It does not change any optimizer update.

## What actually reaches the encoder

[Sampling](../data.py#L202-L211) draws 16 IDs × 8 distinct images each without replacement within a batch. Each rank constructs a separate graph. The features for the student affinity are label-free, although the batch was selected by identity. Each query sees seven positive and 120 negative images, covering only 15 of 1,399 other training identities. In uniform sampling the chance of including a specified other identity is 1.07%. The [ArcFace classifier](../models.py#L76-L119) uses all 1,400 eligible class weights, angular margin 0.5 and scale 64.

The [trainer](../train.py#L29-L88) computes $L_{\rm Arc}+\beta L_{\rm aux}$ and bypasses the graph when $\beta=0$. [Pilot settings](../configs/pilot.json) and [schedule](../experiments.py#L225-L245) give two ArcFace-only epochs and a linear ramp through epoch 4. Peak $\beta$ is 0.05 for the original auxiliaries and 0.4 for the [positive-only family](../residual_study.py#L21-L36). The latter rescales by the cosine logit factor 8. Different normalizations still give different gradient norms. AMP unscaling precedes joint clipping at norm 5. An auxiliary changes the encoder directly and can also affect the classifier update through clipping. [Export](../artifacts.py#L33-L61) retains only the normalized encoder.

For unit features let $s_{ij}=z_i^\top z_j$, $M_{ij}=[y_i=y_j]$, $K_{ij}=[i\ne j]\exp(8(s_{ij}-1))$, and $P=\mathrm{rowNorm}(K)$. The factor 8 follows from squared chordal distance and $\epsilon=0.25$. Define $T=\mathrm{rowNorm}(K\odot M)$ and $U=(M-I)/7$. Teacher transitions and targets are detached and recomputed every step. The [graph implementation](../graph.py#L11-L82) uses log-space masking, no self-loop, no lazy step and $\alpha=0$ in the pilot. Optional degree correction recomputes degrees after masking. The source degree factor cancels on row normalization. The [arm resolver](../experiments.py#L181-L222) and [loss](../losses.py#L73-L151) use the following row objectives, averaged over valid queries. Here $m_{it}=\sum_j M_{ij}(P^t)_{ij}$.

| Arm | Auxiliary per query | What changes |
| --- | --- | --- |
| A0 | Zero | ArcFace alone |
| A1 | Cross-entropy of $U_i$ against $P_i$ | Uniform positive target with all other images in the denominator |
| A2 | $-\log m_{i1}$ | One-step positive mass |
| A3 | Mean of $-\log m_{it}$ | Steps 1–4 including returns |
| A4 | Mean KL from $(U^t)_i$ to $(P^t)_i$ | Uniform edges, still a multi-step teacher |
| A5 | Mean KL from $(T^t)_i$ to $(P^t)_i$ | Affinity-weighted hard teacher |
| A5v2 | A3 + 10 × (A5 − A3) | Amplifies conditional matching alone |
| A6 | Same prediction as A5, teacher built with multiplier 0.02 on different-ID edges | Soft target retains paths across identities |
| A7 | Mean KL from each self-excluded, renormalized $(T^t)_i$ to $P_i$ | Steps 2–4 in the teacher only |

The [long recipe](../long_study.py#L17-L42) uses four equal weights, including step 3 in addition to the specification's suggested 1, 2 and 4. A7 renormalizes the remaining weights. The student powers in A7 are detached diagnostics. Its one-step prediction remains live. A2/A3 optimize log mass, distinct from the specification's linear leakage penalty. With a detached teacher, a finite-difference test must hold the target fixed.

## Mass, geometry and sign checks

Let $p=m_{i1}$. At one step $T_i$ is the conditional student on the same identity. Hence $\mathrm{KL}(T_i\Vert P_i)=-\log p$ and the logit gradient is $P_i-T_i$, exactly A2. For a soft mask $\gamma$ the one-step gradient becomes

$$
\frac{p(1-\gamma)}{p+\gamma(1-p)}(P_i-T_i).
$$

This rescales individual rows before averaging. It need not give a single scalar multiple of the full embedding gradient. The factor tends to zero at $\gamma=1$. The A6 recipe requires strictly intermediate $\gamma$, while the graph tests check the endpoint directly. These identities require inactive numerical floors and the default normalization. With the optional lazy walk and no original self-loops, the hard one-step KL is $-\tfrac12\log p$, while the lazy mass objective is $-\log((1+p)/2)$. The [A5v2 shortcut](../losses.py#L130-L143) correctly excludes lazy walks.

At longer depths the hard KL is exactly the sum of mass NLL and conditional KL. Write $q_{it}=\sum_j[(P\odot M)^t]_{ij}$. Then $m_{it}-q_{it}$ measures exits followed by returns. If retention is roughly constant within each identity and returns are rare, $m_{it}\approx p^t$ and the mass objective tends toward $2.5(-\log p)$. Conditional agreement can then hold for highly fragmented identities. The [fragmentation test](../tests/test_graph.py#L164-L175) constructs a case with step-4 self-mass above 0.999. Excluding the step-1 diagonal still allows even-step returns and two-image cliques.

A useful null uses a uniform off-diagonal $P=(\mathbf1\mathbf1^\top-I)/127$. Here $q_{i4}=(7/127)^4$ and $m_{i4}=1/16+(15/16)(-1/127)^4$. Even without class structure, **99.985%** of correct endpoints have left and returned. The [logged A5v2 ratio](../reports/digiface/teacher_signal.csv) of 99.15% at epoch 3 alone cannot demonstrate meaningful indirect geometry. The [attribution study](../reports/digiface/ATTRIBUTION.md) separates retention and return effects and reports the trained one-hop controls.

## A7 has an irreducible loss component

Define $R_t=\mathrm{rowNorm}(\mathrm{offdiag}(T^t))$ and $D=(R_2+R_3+R_4)/3$. Averaging KLs differs from $\mathrm{KL}(D_i\Vert P_i)$ by the mean KL of the $R_t$ rows to $D_i$, constant for this backward pass. A7 therefore has the gradient of cross-entropy with detached $D$. The row derivative with respect to a directed student logit is $P_{ij}-D_{ij}$. Negative entries have precisely the same derivative as A1. A positive with $P_{ij}>D_{ij}$ has a repulsive directed coefficient, even with correct labels. A cosine is shared between both directions, so the two coefficients add before differentiating the features.

Each $R_t$ is reversible with weights proportional to $d_i[1-(T^t)_{ii}]$, where $d_i=\sum_j M_{ij}K_{ij}$. These measures can differ across depths. The mixture $D$ can therefore fail detailed balance. For eight unit-circle points at angles (0, 10, 15, 48, 50, 51, 108, 112) degrees, the product around the zero-indexed cycle 0 → 7 → 5 → 0 divided by the reverse product is **1.16809**, whereas reversibility requires 1.

This mismatch has a specific limit. For symmetric logits $\ell_{ij}=\ell_{ji}$ and row partition functions $Z_i$, the unaveraged cross-entropy is

$$
\sum_i\log Z_i-\sum_{i<j}(D_{ij}+D_{ji})\ell_{ij}.
$$

Only undirected target totals enter the gradient. For $B=D+D^\top$, choose positive $\pi$ so that $R_{ij}=B_{ij}\pi_j/(\pi_i+\pi_j)$ sums to one in each row within the class. Then $R$ is reversible and $R+R^\top=B$. It achieves the minimum within-ID KL over unrestricted symmetric logits because the convex cross-entropy has zero derivative there. Its gradient against any shared symmetric student equals that of $D$, even with student negatives present. For the toy, iterating $\pi_i\gets\pi_i\sum_jR_{ij}$ with normalization reached row error below $10^{-13}$ and mean $\mathrm{KL}(D_i\Vert R_i)=1.50\times10^{-5}$ nats. The [regression test](../tests/test_teacher_gradients.py) checks the cycle and raw embedding gradients.

This is a lower bound on conditional KL. A cosine model also faces bounded logits, a shared Gram matrix and full-batch normalization. The cycle mismatch adds a loss offset without introducing another gradient direction. The [separate reversibility audit](reversibility.md) recomputed the A7 target on eight gallery views per identity for 2,000 identities using a frozen A0 encoder (epoch 77, seed 43). The minimum reversible KL averaged about $2.70\times10^{-6}$ nats per row, versus 0.1344 for the actual conditional one-step distribution. Nonreversibility explains little of this discrepancy. These are gallery features from A0, outside the A7 training trajectory.

## Residual changes the learning problem

[Residual and its controls](../losses.py#L154-L211) use only same-ID off-diagonal scores to select pairs. Write $[x]_+$ for retaining values above $10^{-7}$ and setting the rest to zero. The detached coefficient matrix is $W=[D-T]_+$ for Residual and $W=[U-T]_+$ for Cosine. In contrast to A7, these objectives do not train a student transition distribution. The loss and raw-feature derivative for $z_i=x_i/\|x_i\|$ are

$$
L=\frac{\sum_{ij} W_{ij}(1-s_{ij})}{\sum_{ij} W_{ij}},
\qquad
\nabla_{x_i}L=-\frac{(I-z_i z_i^\top)\sum_j(W_{ij}+W_{ji})z_j}
{\|x_i\|\sum_{ab} W_{ab}}.
$$

This formula assumes nonzero norm and positive total weight. An empty batch produces differentiable zero. The sign pulls selected pairs closer in score space. The auxiliary assigns **zero direct coefficients to impostors**. The shared encoder can still change impostor scores, as seen in the [77-epoch measured tail shift](../reports/digiface/positive77/README.md).

For the pilot, before averaging over queries, the directed cosine derivative of A7 minus A2 is $8(T-D)$ and that of A1 minus A2 is $8(T-U)$. The two positive-only objectives retain just the attractive part of these respective differences, then globally normalize its mass. They also discard the repulsive coefficients. Small gains therefore need not yield a small gradient. Prior to thresholding, the row sum of positive gains is the total variation between the two row distributions. This is also an implicit query weight.

- **Degree** replaces $D$ with $d_j/\sum_{k\ne i,\,y_k=y_i}d_k$ for other positives. This is the self-excluded stationary limit for the dense, aperiodic within-class graph. It controls for centrality without needing matrix powers.
- **Pooled** weights all eligible positives relative to $a=\log(\mathrm{mean}_{+}\exp(8s))/8$. With seven positives per query the coefficient before thresholding is $(1-\exp(8(s-a)))/7$. This compares score levels across identities. Shifting all positives together leaves it unchanged.
- **Identifiability.** Adding one constant to all within-ID off-diagonal scores of one identity preserves $T$, $D$ and the normalized degree preferences of that identity. Two valid eight-view Gram matrices, each with two groups of four, have within/across cosines (0.90, 0.65) and (0.55, 0.30). Their eigenvalues are $1-a_w$ and $1+3a_w\pm4a_b$ for within/across values $a_w,a_b$, all positive. Residual and Cosine select the same weights in both. At a hypothetical threshold of 0.41 one has zero misses and the other has 16 of 28. The distances and embedding Jacobians still differ.
- **Selection versus mass.** The [previous counterexample](../reports/digiface/residual/AUDIT.md) gives harder identities 2.69% of Residual mass vs 57.63% of Cosine mass while conditional pair choices coincide. Given undirected weights, isolate partner choice by fixing each identity's total weight to the Residual value and replacing only the conditional pair distribution with Cosine's. Report fallbacks when either distribution is empty. A tie here would weaken the finite-path explanation.

## Edge cases, tests and verdicts

| Observation | Scope and consequence |
| --- | --- |
| **Diagnostic bug at d45bade.** The effective directed pair count divided by $\max(\sum w^2,10^{-12})$. | Two equal gains of approximately $2\times10^{-7}$ yielded 0.16 instead of 2. Four [near-tie cases](../tests/test_residual_ess.py) reproduced undercounts. The follow-up uses the dtype's smallest normal denominator instead. This changes logging only. The [archived 77-epoch means](../reports/digiface/positive77/trajectory.csv) are all above 264 for active epochs. Those means cannot exclude rare affected batches. |
| **A7 scale caveat.** With $K=2$, no loops or laziness, every even-depth teacher returns to self. | The resolver rejects purely even schedules. With steps (2,3,4), the two inactive scales contribute zero while their nominal weights remain in the denominator. On eight orthogonal nodes grouped in pairs, the mixed loss and gradient norm equal one third of the depth-3 values. The $K=8$ pilot avoids this degeneracy. |
| **Numerical stress.** A dense transition can still fall below the KL floor after multiplication. | Take the first two vectors to be $(\sqrt{.995},\pm\sqrt{.005})$, all other 126 vectors $(-1,0)$, with consecutive groups of eight. At $\epsilon=.25$, $(P^2)_{01}=1.44\times10^{-14}$. A4 puts $6/49$ on this endpoint for query 0. The student log clamp blocks that entry's derivative. This is a constructed risk, not a measured pilot failure. |
| **Precision and support in the runs.** | All 1,260 populated short-run and 2,475 long-run epoch/depth means of clamped teacher mass were zero in the archived trajectories. Recorded invalid-anchor and no-valid-batch means were also zero. Hard one-hop conditional KL reached $-4.46\times10^{-9}$ from FP32 subtraction. This is consistent with rounding. For tiny differences, recompute conditional KL directly in FP64 before interpreting sign. |
| **Empty graphs and scale.** | P×K sampling excludes undersized classes. Residual needs at least three views per identity. The [epoch guard](../train.py#L83-L87) aborts if every batch has no eligible auxiliary anchors. A future risk gate should distinguish valid saturation from malformed sampling. In distributed runs each rank divides by its own mass. Averaging those gradients need not equal pooling pairs across ranks. |

An independent CPU check used FP64, PyTorch 2.16.0.dev20261011, seed 2027, $16\times8$ rows of dimension 512, with each row drawn as a standard normal vector plus its identity's shared independent standard normal vector. Dense references used explicit cosine softmax, matrix powers, detached targets and summation over supported endpoints. Across A1–A7, A5v2, Residual, Degree, Cosine and Pooled, the largest absolute objective difference was $1.56\times10^{-15}$ or less and maximum relative raw-feature gradient error was below $2.72\times10^{-15}$. These checks do not cover all numerical regimes or the entire encoder.

The focused CPU suite passed 119 tests, including the [graph controls](../tests/test_graph.py), [conditional multiplier](../tests/test_conditional_loss.py), [analytical Residual gradient](../tests/test_residual.py), [stationary limit](../tests/test_degree.py) and [pooled reference](../tests/test_positive_study.py). From the repository root run

```sh
python -m pytest -q face/tests/test_graph.py face/tests/test_models.py face/tests/test_conditional_loss.py face/tests/test_residual.py face/tests/test_degree.py face/tests/test_walk_probe.py face/tests/test_positive_study.py face/tests/test_dynamic.py face/tests/test_teacher_gradients.py face/tests/test_residual_ess.py
```
