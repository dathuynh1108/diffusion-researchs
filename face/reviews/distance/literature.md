# What a diffusion distance can tell us

**The useful test is whether comparing entire walk distributions reduces sensitivity to missing references at a fixed verification threshold.** Diffusion coordinates, density correction and face recognition with diffusion maps all have precedents. The [E3–E5 plan](PLAN.md) compares their behavior under controlled changes in support.

## A destination versus a distribution

[Coifman and Lafon, Diffusion Maps, §2.4](https://www.math.ucdavis.edu/~strohmer/courses/270/diffusion_maps.pdf#page=5) compare two transition distributions with reciprocal stationary weights. Let $P$ be a row-stochastic walk on a symmetric affinity graph with positive degrees, and $\pi$ its normalized degrees. A destination score reads one entry $P^t_{ij}$. The squared distance compares every destination $r$ reachable from either endpoint.

$$
D_t^2(i,j)=\sum_r\frac{(P^t_{ir}-P^t_{jr})^2}{\pi_r}
=\frac{P^{2t}_{ii}}{\pi_i}+\frac{P^{2t}_{jj}}{\pi_j}-2\frac{P^{2t}_{ij}}{\pi_j}.
$$

The second equality follows by detailed balance. It gives an independent numerical check and exposes the candidate's self-return term. At $t=1$, even a degree-corrected two-hop path omits that term. At $t=2$, the full walk also reaches other endpoints. Comparing with the [reference-only chain](inductive.md) changes allowed paths and stationary weights together. That chain counts entry as step one.

## Density correction changes both the walk and its metric

[Coifman and Lafon, §§3.1–3.4](https://www.math.ucdavis.edu/~strohmer/courses/270/diffusion_maps.pdf#page=10) start with affinity $K$ and raw degrees $q=K\mathbf{1}$. Use $K'_{ij}=K_{ij}/(q_iq_j)^\alpha$, then recompute degrees, row-normalize and derive $\pi$ from the **new** degrees. The uncorrected walk uses $\alpha=0$. Under their smooth sampling and small-bandwidth assumptions, $\alpha=1/2$ relates to Fokker–Planck diffusion and $\alpha=1$ recovers the Laplace–Beltrami generator. A finite two-population graph with fixed top-30 links, absent endpoint edges and missing people has no such guarantee. Correcting density cannot supply an absent view.

## Closest face precedents

- [Barkan et al., ICCV 2013, §§6–7](https://openaccess.thecvf.com/content_iccv_2013/papers/Barkan_Fast_High_Dimensional_2013_ICCV_paper.pdf#page=5) discuss transition-row distances, use diffusion maps for face descriptors on LFW, remove spectral weighting in a variant and extend to unseen images through training neighbors. Their spectral compression and learned comparison differ from our direct weighted row distances on frozen ArcFace features.
- [Boutros et al., AdaDistill, ECCV 2024, §§3.2–3.3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07206.pdf#page=8) distinguish fixed teacher classifier weights from class centers updated by an exponential moving average of teacher embeddings. Momentum depends on clipped student–teacher similarity, with a hardness-aware variant in Eq. 8. Their student trains with margin softmax. This momentum is unrelated to graph density correction. A future prototype trial should match teacher access, class labels and update budget, with a simple identity mean as control. A gallery score alone provides no evidence of successful distillation.

## Reproduction checks

Use [the full walk](../../studies/diffusion_distance.py) and [the fixed reference scorer](../../studies/distance_static.py) on identical affinities. Verify row sums, detailed balance and the even-step identity above on the full chain. Rank by **negative squared distance**. Report every time and normalization, observed cosine, weighted centroid, fixed-threshold TAR and achieved FAR under each coverage condition. Keep fallback and raw results separate. Reused synthetic panels support an exploratory comparison only.
