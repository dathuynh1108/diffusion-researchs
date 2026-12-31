# What full-state diffusion distance measures

**A path score asks how likely a walk from one image is to arrive at another. Diffusion distance compares the entire distributions reached from both images.** The latter is symmetric, but its value can still depend on whose images are in the gallery.

## One reversible walk per density correction

Use the finite-graph construction of [Coifman and Lafon, *Diffusion maps*, §§2–3](https://www.math.wustl.edu/~victor/classes/pmf/Lafon06.pdf). Let $Q$ denote all endpoints and $R$ all references. Start with nonnegative affinities, symmetric $G$ and strictly positive raw degrees $q$.

$$
K=\begin{pmatrix}0&W\\ W^\top&G\end{pmatrix},\quad
q=K\mathbf1,\quad F=\operatorname{diag}(q^{-\alpha}),\quad K_\alpha=FKF.
$$

The choices $\alpha=0,1/2,1$ leave each edge unchanged or divide it by $\sqrt{q_i q_j}$ or $q_i q_j$, respectively. **Recompute** $d=K_\alpha\mathbf1$, $V=\sum_i d_i$, $P=\operatorname{diag}(d)^{-1}K_\alpha$ and $\pi=d/V$. This gives $\pi_iP_{ij}=\pi_jP_{ji}$ even on disconnected graphs. The source-side factor cancels in $P_{ij}=K_{ij}q_j^{-\alpha}/\sum_k K_{ik}q_k^{-\alpha}$, but both factors enter $\pi$. These are discrete reweightings. The graph construction and repeated views do not establish a manifold sampling model or guarantee that $\alpha=1$ removes identity coverage effects.

## Exact even-hop identity

With $\Pi=\operatorname{diag}(\pi)$, the [full-state implementation](../../studies/diffusion_distance.py) scores pairs by $-D_t^2$, where

$$
D_t^2(a,b)=\sum_{x\in Q\cup R}\frac{(P^t_{ax}-P^t_{bx})^2}{\pi_x}
=M_t(a,a)+M_t(b,b)-2M_t(a,b).
$$

Detailed balance gives $\Pi^{-1}(P^t)^\top=P^t\Pi^{-1}$, hence the weighted Gram matrix is

$$
M_t=P^t\Pi^{-1}(P^t)^\top=P^{2t}\Pi^{-1}.
$$

In particular, $M_t(a,b)=P^{2t}_{ab}/\pi_b$. The two self-terms matter. A candidate with a large cross-term can still be distant if its distribution is very concentrated.

$D_t$ is Euclidean distance between rows of $P^t\Pi^{-1/2}$, hence a pseudometric. It is a metric on a chosen set exactly when the corresponding rows are distinct. For integer $t\ge1$, $P$ is similar to a symmetric matrix, so its powers have the same left nullspace. Two rows of $P^t$ coincide exactly when their one-step rows coincide. Thus distinct endpoints have zero distance exactly when their rows of $W$ are proportional. Squaring the distance generally loses the triangle inequality.

## Relation to the original path controls

Write $P=\begin{pmatrix}0&A\\ B&C\end{pmatrix}$ and $D_Q=\operatorname{diag}(d_Q)$. Using the [reference-interior paths](../path_math.md) on this same graph, $H_m=AC^{m-2}B$. At $\alpha=0$ these are the original paths.

| Time | Endpoint block of $M_t/V$ | Interpretation |
| --- | --- | --- |
| 1 | $H_2 D_Q^{-1}$ | Exactly the two-hop kernel with destination degree removed, before conversion to distances. |
| 2 | $(H_4+H_2^2)D_Q^{-1}$ | Paths through references only **plus** returns through any endpoint at step two. |
| 3 | $(P^6)_{QQ}D_Q^{-1}$ | Includes every six-step path, including repeated endpoint visits. |

Here $H_2^2$ denotes matrix multiplication. The earlier `h4_unit` normalizes $H_4D_Q^{-1}$ to unit diagonal and omits those endpoint returns. At step three the **walk rows** are $[H_3,\ H_2A+AC^2]$. Comparing only $H_3$ omits the reference block. Even the symmetric arrival score $\sqrt{H_3(a,b)H_3(b,a)}$ need not be a positive semidefinite Gram matrix.

The [reference-only extension](../../studies/distance_static.py) instead forms a chain $L$ and stationary law $\pi_R^*$ from $G$ alone, using raw $q^*=G\mathbf1>0$ for the correction. Each query enters by a row of $E=\operatorname{rowNorm}(W\operatorname{diag}((q^*)^{-\alpha}))$. At time $t$ compare rows of $EL^{t-1}$ with weights $1/\pi_R^*$. Other endpoints cannot change this score. Full-state distances can change because all endpoint links enter reference degrees and the walk can return to endpoints.

## A fixed-query counterexample

Take orthonormal endpoints $a,p,n$, choose one neighbor per node, and set the two references to $-n$ and $-(a+p)/\sqrt2$. All retained cosines are zero, giving unit weights. Both $a,p$ attach to the first reference and $n$ to the second, with a single edge between references. At $\alpha=0$, $V=8$ and the reference degrees are 3 and 2. Then

$$
D_1^2(a,p)=0,\qquad D_1^2(a,n)=8/3+8/2=20/3,
\qquad H_3(a,p)=0,\quad H_3(a,n)=1/6.
$$

Exchanging $p,n$ in the **reference construction only** reverses both rankings at fixed endpoint cosine. The diffusion-distance reversal persists for all three corrections because reweighting cannot create a missing neighbor. Additional same-person images can similarly change which neighbors two endpoints share. Measuring the frequency requires a separate empirical test.

**Numerical check.** On 17 queries and 23 references drawn in order as normalized nine-dimensional standard Gaussian vectors with NumPy seed 8417 and $k=5$, explicit even powers agreed with all nine full-distance score matrices to within $2\times10^{-13}$ in float64.
