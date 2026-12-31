# Reference-only diffusion distance

This control asks how much information remains when the verifier sees a fixed reference gallery and two endpoint images. Each endpoint enters the gallery once. All later steps stay among references.

Let $G$ be the symmetric reference affinity matrix, $W$ the endpoint links and $q=G\mathbf 1$. For $\alpha\in\{0,0.5,1\}$, form $U=\mathrm{diag}(q^{-\alpha})$, $K=UGU$ and $d=K\mathbf 1$. The transition on references is $R=\mathrm{diag}(d)^{-1}K$. The distribution $\pi=d/\sum_r d_r$ is stationary because $\pi_r R_{rs}=K_{rs}/\sum_k d_k$ is symmetric.

The first-hop distribution $A$ is $WU$ normalized by row. A scalar endpoint-degree correction would cancel in this normalization. For $t=1,2,3$ total hops the score is

$$
p_i^{(t)}=A_i R^{t-1}, \qquad
s_t(i,j)=-\sum_r \frac{(p_{ir}^{(t)}-p_{jr}^{(t)})^2}{\pi_r}.
$$

Higher values indicate closer distributions. The largest possible score is zero. At one hop no reference edge is traversed, though reference degrees can still affect both $A$ and $\pi$. The second and third scores add one and two transitions respectively. No lazy step is added.

The reference chain and its stationary weights can be cached. Changing any other endpoint leaves the pair score unchanged. A full chain can visit other endpoints and includes their links in the degrees. Comparing the two changes both the allowed paths and the metric's weights. This control tests the availability of a useful signal under fixed-gallery inference. It cannot separate those mechanisms by itself. The gallery is still needed, so a gain does not establish transfer into the encoder.

[Scoring implementation](../../studies/distance_static.py) · [Synthetic tests](../../tests/test_distance_static.py)
