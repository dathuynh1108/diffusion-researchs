# What a three-hop score measures

Mathematical audit of [E1/E2](../CONNECTIVITY.md) and the [scoring code](../studies/connectivity.py). The predictions below concern the fixed encoder and graph. They do not assume that an indirect score can improve training.

## The candidate has an explicit multiplier

Write $W$ for endpoint-to-reference affinities and $G=G^\top$ for the reference graph. Let $d=W\mathbf1$, $D_Q=\mathrm{diag}(d)$, $\delta=G\mathbf1+W^\top\mathbf1$, $D=\mathrm{diag}(\delta)$, and $A=D_Q^{-1}W$. Every endpoint has a distribution over its selected references in the corresponding row of $A$. The reference transition $D^{-1}G$ is substochastic because some probability goes to endpoints.

For $m\ge2$ hops with only references in the interior, substitution and a symmetric change of coordinates give

$$
\begin{aligned}
H_m &= A(D^{-1}G)^{m-2}D^{-1}W^\top \\
    &= B_m D_Q, \qquad
B_m=AD^{-1/2}(D^{-1/2}GD^{-1/2})^{m-2}D^{-1/2}A^\top.
\end{aligned}
$$

Each $B_m$ is symmetric. Thus $d_a H_m(a,b)=d_b H_m(b,a)$, even though paths that revisit an endpoint early are excluded. In particular,

$$
H_3(a,b)=d_b A_a D^{-1}G D^{-1}A_b^\top.
$$

For a fixed anchor, ranking by $H_3(a,b)/d_b$ is exactly ranking by the reverse score $H_3(b,a)$. On positive scores, the log margin for $p$ over $n$ splits into $\log(d_p/d_n)+\log(B_3(a,p)/B_3(a,n))$. Use the original products for zeros. Row normalization cannot remove the first term. Dividing out $d_b$ leaves $D$ dependent on every endpoint, including $b$. It is a diagnostic of the explicit multiplier with the graph held fixed. It does not simulate changing gallery membership.

**Prediction.** If that multiplier drives the preference for represented candidates, switching to $B_3$ should reduce coverage-following flips on the same crossover triples. Report both directions of decision changes, ties and accuracy in each coverage stratum. A persistent preference implicates the reference selections, weights or normalization as well.

## Other endpoints can change a decision

Hold the references fixed and append unscored endpoints. Write $u$ for their column sums in $W$. Every old three-hop path through $r,s$ receives a multiplier

$$
\frac{\delta_r}{\delta_r+u_r}\frac{\delta_s}{\delta_s+u_s}\le1.
$$

Neither $H_3$ nor $B_3$ can increase on any original pair. The reductions can be unequal. A centroid computed separately for each endpoint stays fixed. This gives an exact check for sensitivity to the query batch, separate from changing the gallery.

**Counterexample.** Use three orthogonal references $u,v,w$ in that order and $k=1$. Stable ties make a unit-weight star centered at $u$. Attach $a,p,n$ once each to $u,v,w$ with unit affinity. Normalized vectors proportional to $-v-w,-u-w,-u-v$ realize these links and equal direct cosines. Both candidate scores are $1/6$. Add one unrelated endpoint attached only to $w$ with weight one. Now $p$ wins $1/6$ to $1/9$. Append two endpoints attached only to $v$ with weight one. Now $n$ wins $1/9$ to $1/12$. Distinct added vectors can use components orthogonal to all three references. All original endpoint degrees remain one.

## What the centroid comparison controls

Let $R$ contain reference vectors and $K=RR^\top$. The weighted centroid computes one aggregation $Z=AR$, followed by row normalization. With $L_{aa}=\|Z_a\|$ and $L$ diagonal, its cosine matrix is

$$
C=L^{-1}AKA^\top L^{-1}.
$$

Equivalently, it compares endpoint distributions through a dense Gram matrix. The numerator contains weighted overlap from the unit diagonal plus interactions between distinct references, including negative cosine values. It can exploit reference geometry without constructing a transition matrix. The comparison is fair for choosing between complete scoring rules given the same vectors. It simultaneously changes candidate scaling, endpoint-batch dependence, reference kernel, self-links and output normalization. It cannot isolate the value of a reference-to-reference step.

**Counterexample.** With two orthogonal references and $k=1$, connect $a,p$ to the first and $n$ to the second. The centroid gives $1$ and $0$. Three hops give zero to $p$ and positive mass to $n$ because $G$ forbids self-links. The $a,n$ principal submatrix of $B_3$ has zero diagonal and positive off-diagonal entries, so $B_3$ is indefinite here. Dividing by its diagonal as if it were a Gram matrix can be undefined.

## Controls that separate the mechanisms

1. Compare $H_3$ with $B_3$ on the same graph. Repeat $B_3$ using only $\mathrm{diag}(G\mathbf1)$ in place of $D$ to remove dependence on other endpoints. The latter is a reference-only normalization experiment with different reference weights.
2. Hold $A$ fixed. Compare $AMA^\top$ for $M=I,K,K-\mathrm{diag}(\mathrm{diag}(K)),G,D^{-1}GD^{-1}$. The first three isolate shared references and off-diagonal geometry. To separate sparsity from the affinity function, also evaluate off-diagonal cosine restricted to the support of $G$. Compare raw $AKA^\top$ with $C$ separately.
3. Evaluate topology randomization with the original $D$ frozen alongside recomputed $D$. Edge swaps preserve neighbor counts but can change weighted reference degrees. A frozen-denominator score is an algebraic control only. For path depth, fix $X=AD^{-1/2}$ and compare $B_2=XX^\top$ with $B_3=X(D^{-1/2}GD^{-1/2})X^\top$.

**Numerical check.** On Covered panel 1 in float64, the maximum absolute error reconstructing $H_2,H_3,H_4$ from $B_m D_Q$ was below $3\times10^{-16}$. Reconstructing the centroid through $K$ agreed within $3\times10^{-15}$. Appending the second half of the endpoints yielded no increase among the original three-hop scores. These checks verify the identities on one panel. The size of any ranking effect remains an empirical question.
