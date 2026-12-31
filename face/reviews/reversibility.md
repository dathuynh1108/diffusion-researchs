# How much does the A7 teacher's cycle imbalance matter?

**Every tested A7 mixture violated detailed balance, yet the best reversible approximation cost only 0.00000270 nats per row.** This projection preserves the gradient on every symmetric student logit exactly. Other reversible replacements can change the update if they change the unordered edge totals.

## What was measured

This post-hoc audit applies the [A7 training rule](../losses.py) to frozen **A0** embeddings, seed 43, epoch 77. From the verified [E1/E2 cache](../CONNECTIVITY.md), take the eight reference views of each of 2,000 subjects (6000–7999). The 16,000 rows have equal weight. The labels define 2,000 separate eight-node graphs. This differs from the [feature-only H3 diagnostic](../reports/digiface/connectivity/README.md), which linked endpoints through mixed-identity references. The audit neither replays batches from A7 training nor evaluates verification.

The [resolved recipe](../experiments.py) uses the pilot's $\epsilon=0.25$, no self-links, no laziness, no degree correction and a hard identity mask. Within each identity let $T$ be the row-normalized matrix of off-diagonal affinities $\exp(8(s_{ij}-1))$. For $t=2,3,4$, remove the diagonal from $T^t$ and normalize each row to obtain $D_t$. The effective detached teacher is $D=(D_2+D_3+D_4)/3$. All reported loss values precede the auxiliary coefficient.

## Separating a structural violation from a loss gap

For each identity measure the maximum absolute log ratio of the forward and reverse probability products around its 56 triangles. Individual $D_t$ matrices had a maximum below $2\times10^{-15}$ across all identities. The same held after averaging the three powers **before** conditioning away their diagonals. A7 conditions each power separately. Its mixture exceeded $10^{-8}$ for all 2,000 identities, with median 0.00710, 95th percentile 0.07456 and maximum 0.39562.

Allow the conditional student to use any symmetric off-diagonal logits followed by a row softmax. That family includes every strictly positive reversible transition on these edges. It relaxes the shared encoder, bounded cosine and Gram-matrix constraints. Its best loss is therefore a lower bound for a cosine student with the same frozen target.

Write $B=D+D^\top$. Find positive stationary weights $\pi$ so that

$$
R_{ij}=B_{ij}\frac{\pi_j}{\pi_i+\pi_j}, \qquad \sum_jR_{ij}=1.
$$

Then $R$ is reversible and $R+R^\top=B$. The gradient of cross-entropy at any symmetric-logit student $S$ on edge $\{i,j\}$ is proportional to $S_{ij}+S_{ji}-B_{ij}$. Thus $R$ is stationary and globally optimal by convexity in logits. It gives the same gradient as $D$ when used as a detached target, even when a full student includes other identities. This follows from the same unordered sums and the unchanged total target mass. The result assumes the log probabilities are unclamped. All allowed conditional probabilities in this audit exceeded 0.00015.

The [solver](../studies/reversibility.py) uses damped Newton steps on log stationary weights, fixing the additive constant through the constant-mode projector. Maximum errors in row sums, unordered edge sums and detailed balance were $4.45\times10^{-16}$, $1.12\times10^{-16}$ and $2.09\times10^{-17}$ or smaller.

For anchor $i$, let $m_i$ be the total student mass on other views of the same identity and $S_i$ the conditional distribution over those views. The mean per-row loss is

$$
\mathbb E[-\log m_i] + \frac13\sum_t \mathbb E[\mathrm{KL}(D_{t,i}\Vert D_i)]
+ \mathbb E[\mathrm{KL}(D_i\Vert S_i)].
$$

The middle term is **0.00916407** nats. It measures disagreement between depths and is independent of the student for fixed targets. The final term at $S=T$ is **0.134428** nats. Its minimum at $S=R$ is **0.000002703** nats, or 0.00201% of that direct value. Per-identity mean minimum KL has median $1.76\times10^{-7}$, 95th percentile $1.33\times10^{-5}$ and maximum $1.83\times10^{-4}$. The first term depends on batch composition and is excluded from this within-identity audit.

## Which simple controls approximate the conditional gradient?

For each replacement target $C$ compute $G_C=(T-C)+(T-C)^\top$. Each row contains the seven incident unordered-edge gradients and a zero diagonal. Report cosine against the corresponding $G_D$ row, and the global relative Frobenius error $\|G_C-G_D\|_F/\|G_D\|_F$. KL and total variation (TV) compare $D$ to $C$ and average over rows. Degree uses the original affinity degrees as destination weights, excluding the anchor and normalizing again.

| Replacement | KL (nats) | TV | Relative error | Mean gradient cosine | 5th percentile |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct $T$ | 0.134428 | 0.18298 | 100% | Undefined | Undefined |
| Uniform | 0.104628 | 0.17562 | 58.41% | 0.79248 | 0.44603 |
| Degree | 0.006465 | 0.02363 | 16.54% | 0.99563 | 0.97975 |
| 2 steps | 0.017137 | 0.04178 | 23.89% | 0.99516 | 0.98481 |
| 3 steps | 0.012176 | 0.04157 | 32.57% | 0.99249 | 0.97518 |
| 4 steps | 0.006825 | 0.01479 | 13.82% | 0.99894 | 0.99463 |
| Mix before conditioning | 0.001040 | 0.00395 | 10.22% | 0.99976 | 0.99971 |
| Reversible optimum $R$ | 0.00000270 | 0.00042 | Below $10^{-12}$% | 1 | 1 |

The direct target produces zero conditional gradient. Degree is close in direction but still changes the gradient magnitude and distribution across edges. These are logit-level comparisons at one frozen encoder. They cannot establish which differences survive backpropagation, improve unseen identities, or persist earlier in training. A prospective comparison should include a degree target with matched update size before attributing an effect to finite paths.

## Reproduce

Use the existing verified E1/E2 cache. Run these commands from the repository root in the face environment on CPU. The [tests](../tests/test_reversibility.py) compare the loss decomposition to the actual A7 auxiliary, including other-identity mass, and check the optimization identities.

~~~bash
python -m face.studies.reversibility
python -m pytest -q face/tests/test_reversibility.py
~~~
