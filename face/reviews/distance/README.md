# Does diffusion distance remove gallery bias?

**Keep the encoder frozen.** No single distance rule beat the weighted centroid on both full and half coverage at the same false-accept budget on DigiFace. Longer walks recovered much of the lost discrimination. They also made a fixed verification threshold extremely sensitive to missing people. Changing the density correction sometimes reversed which candidate benefited from having references.

[Original decision rule](PLAN.md) · [Real-image pilot](real/README.md) · [Paired decision changes](decisions/README.md) · [Mathematical derivation](math.md) · [Prior work](literature.md)

## E3 and E4 on the same graph

The frozen model is DigiFace ArcFace A0, seed 43, epoch 77. For each endpoint we keep its top 30 reference links. The reference graph uses the union of the directed neighbor lists. We exponentiate cosine similarities at temperature 0.07. There are no direct endpoint edges, self-loops or lazy steps. Identity labels determine the intervention and the evaluation, never the edge weights.

- **E3** divides each affinity by $(q_i q_j)^\alpha$ for raw degrees $q$ and $\alpha\in\{0,0.5,1\}$. We recompute the degrees $d$, transition $P$ and stationary weights $\pi=d/\sum_i d_i$. H3 reads the endpoint entry of $P^3$. Symmetric H3 uses the geometric mean of the two directions.
- **E4** ranks by $-D_t^2(a,b)=-\sum_k (P^t_{ak}-P^t_{bk})^2/\pi_k$. The sum includes all endpoints and references, including returns. The separate [reference-only control](inductive.md) enters a fixed gallery once and stays there. It can score two endpoints without access to the rest of the query batch.
- **Centroid** is the cosine between two weighted averages of neighboring reference vectors. It has no class labels or known identity centers. It differs from a supervised class prototype.
- The [initial grid](grid/summary.csv) tests times 1, 2 and 3. The exploratory [component study](mechanism/summary.csv) adds 4, 8 and 16. The [longer walks](horizon/summary.csv) add 32, 64 and 128. Two constructions, three alphas and nine times give 54 distinct distance rules. The later searches used the same panels. Their maxima are descriptive.

## E5 at a frozen threshold

We calibrated each raw score on 12 fully represented DigiFace part 4 panels at a target FAR of 0.1%. The other 13 panels supply the separate [part 4 check](grid/calibration.csv). For part 5 we reused the [earlier ten panels](../ROUTING_REPLICATION.md) of 160 people each. In each panel there are 80 endpoint identities with 12 images each and 80 potential replacement identities. Each gallery contains 80 people with eight separate images per person. Each row below uses 105,600 directed genuine and 9,100,800 directed impostor comparisons. Pairs share images and identities. They are dependent observations.

**Raw verification, TAR / achieved FAR in percent.** Each method keeps its own calibration cutoff as the roster changes. There is no fallback in this table.

| Method | All 80 represented | 40 represented |
| --- | ---: | ---: |
| Direct cosine | 88.48 / 0.103 | 88.48 / 0.103 |
| Weighted centroid | 95.28 / 0.101 | 82.71 / 1.391 |
| H3, α = 0 | 88.43 / 0.084 | 45.07 / 0.814 |
| Symmetric H3, α = 0 | 95.50 / 0.091 | 50.51 / 0.244 |
| H3, α = 1 | 91.79 / 0.102 | 48.65 / 0.333 |
| Full D₂, α = 0 | 71.60 / 0.046 | 71.80 / 9.432 |
| Full D₂, α = 1 | 71.06 / 0.093 | 82.53 / 26.736 |
| Reference-only D₂, α = 0 | 73.89 / 0.051 | 72.12 / 6.404 |
| Full D₃₂, α = 0 | 94.33 / 0.092 | 93.70 / 14.976 |

![True and false accepts at the same threshold as coverage drops. Longer distances retain high true accepts by admitting many impostors.](coverage.png)

At half coverage D₃₂ accepts 93.70% of genuine pairs but also almost 15% of impostors. At the **same number of false accepts as cosine**, raw D₃₂ reaches only 57.88% TAR on that gallery. Its 94.73% at full coverage also trails the centroid's 95.18%. The [plot](plot.py) uses only the public summaries.

## Is the signal useful with a cosine fallback?

Use the auxiliary score only when **each** endpoint has a second reference cosine of at least 0.5254714114018662. Otherwise keep the original cosine decision. The first two columns apply the frozen thresholds. The last two columns perform a separate panel-wise ROC comparison, matching cosine's false accepts **inside the routed subset**. The unchanged pairs keep their original decisions. Each displayed matched result has 9,336 false accepts overall. These ROC cutoffs use evaluation labels and cannot be deployed.

| Method | Full TAR / FAR (%) | Half TAR / FAR (%) | Full matched TAR (%) | Half matched TAR (%) |
| --- | ---: | ---: | ---: | ---: |
| Cosine | 88.48 / 0.103 | 88.48 / 0.103 | 88.48 | 88.48 |
| Centroid | 91.16 / 0.066 | 89.78 / 0.099 | 91.53 | 89.76 |
| Symmetric H2 | 91.87 / 0.065 | 90.19 / 0.097 | 92.20 | 90.33 |
| Symmetric H3, α = 0 | 92.16 / 0.081 | 90.37 / 0.103 | 92.32 | 90.38 |
| Symmetric H3, α = 0.5 | 91.79 / 0.051 | 89.94 / 0.091 | 92.25 | 90.30 |
| H3, α = 1 | 88.65 / 0.031 | 83.52 / 0.077 | 90.88 | 89.68 |
| D₂, α = 0 | 72.43 / 0.021 | 82.33 / 0.554 | 73.31 | 81.40 |
| D₃₂, α = 0 | 91.08 / 0.073 | 90.05 / 0.110 | 91.39 | 90.01 |
| D₆₄, α = 0 | 91.09 / 0.100 | 90.23 / 0.123 | 91.43 | 89.62 |
| Overlap alone at t = 2, α = 0 | 90.96 / 0.023 | 85.84 / 0.079 | 92.73 | 90.60 |
| Angular overlap at t = 2, α = 1 | 88.73 / 0.029 | 88.56 / 0.089 | 90.84 | 89.24 |

D₃₂ beats the routed centroid on eight of ten Half panels and three of ten Covered panels. On the complementary half gallery it falls slightly behind, 89.97% versus 90.09%. Symmetric H3 gains only 0.12 and 0.05 percentage points over symmetric H2 on the two original conditions. Overlap alone ranks well, but its fixed-threshold Half TAR falls below cosine and the swap below shows a larger support penalty than centroid.

## What causes the reversal?

By detailed balance, $M_t=P^{2t}\operatorname{diag}(\pi)^{-1}$ is the weighted Gram matrix of the transition rows. For a fixed anchor $a$, the ranking depends on **two competing terms**.

$$
-D_t^2(a,b)=2M_t(a,b)-M_t(b,b)-M_t(a,a).
$$

The last term is constant across candidates. A candidate with concentrated transition mass relative to stationarity can have a high self-term $M_t(b,b)$. Distance penalizes that concentration even when overlap with the anchor grows. The [component checks](../../tests/test_distance_mechanism.py) compare this identity with direct matrix powers. The angular control divides the overlap by the geometric mean of the two self-terms.

We selected one near tie per eligible anchor identity, 542 of 800, before looking at gallery scores. Keep the same three photos and 78 other identities. Two replaceable slots allow genuine and impostor support to vary independently. The sham replaces an unrelated donor with another random donor while the genuine identity remains absent. The final column subtracts the impostor-only accuracy from sham accuracy. **A large negative number also signals dependence.** Values are mean panel ranking accuracy (%) or differences in percentage points.

| Score | Sham | Impostor only | Genuine only | Both | Sham − impostor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct cosine | 51.50 | 51.50 | 51.50 | 51.50 | 0.00 |
| Centroid | 57.14 | 33.05 | 82.41 | 97.39 | +24.09 |
| Symmetric H2 | 52.16 | 13.39 | 91.61 | 97.13 | +38.76 |
| H3, α = 0 | 53.51 | 4.43 | 98.15 | 88.16 | +49.08 |
| H3, α = 1 | 59.10 | 36.90 | 79.68 | 97.23 | +22.21 |
| Symmetric H3, α = 0 | 56.38 | 11.02 | 96.15 | 98.36 | +45.35 |
| D₂, α = 0 | 52.50 | 73.99 | 43.10 | 67.62 | −21.49 |
| D₂, α = 1 | 54.87 | 90.69 | 35.65 | 79.61 | −35.82 |
| Negative candidate self-term alone, α = 1 | 51.04 | 98.72 | 3.68 | 60.66 | −47.68 |
| Overlap alone, α = 0 | 57.72 | 26.95 | 83.24 | 97.44 | +30.77 |
| Angular overlap, α = 1 | 57.25 | 48.73 | 65.74 | 96.50 | +8.52 |

**The same score must pass both tests.** Seven scores beat the identically routed centroid at matched false accepts on both DigiFace galleries. They were symmetric H2, all three symmetric H3 variants, H3 at α = 0.5 and the two overlap scores at α = 0 and 0.5. All seven had a larger raw one-slot penalty than centroid, ranging from 27.05 to 45.35 points versus 24.09. The H2 one-slot check was added after seeing the other results. H2 is useful as an inference control and also inherits support bias.

D₂ favored the impostor-only condition over the genuine-only condition on **all ten panels** at α = 0 and α = 1. H3 favored the genuine-only condition on all ten. At α = 1, the overlap term alone scores 25.12% versus 81.35%, the opposite direction to the self-term. This explains a failure of the proposed distance on these graphs. It does not establish that concentration always encodes coverage.

The [one-slot results](swap.csv) include a second sham chosen by closest maximum anchor cosine among remaining donors. The [complementary halves](grid/crossover.csv) provide a different change of roster on the same panels. Of 4,237 near ties with opposite candidate coverage, H3 at α = 0 flipped toward the represented candidate 3,557 times and away 20 times. D₂ at α = 1 flipped toward it 33 times and away 3,100 times. This second intervention changes 40 identities together.

## Scope and next decision

- **Near ties** use a strict absolute cosine gap below 0.005 and one nearest impostor per ordered genuine pair. Cosine actually ranked 51.04% correctly on [23,944 part 4 triples](grid/screen.csv), 52.25% on 8,361 part 5 triples and 51.50% in the one-slot sample. Ranking rates average the panel fractions, with half credit for ties. Verification rates pool all directed pairs.
- **[Stability](stability/README.md)** under repeated removal of two reference photos identifies some D₂ errors. It also preserves many wrong H3 decisions when the impostor alone is represented.
- **[Redundancy](redundancy/README.md)** matters even with fallback. Duplicating each of four unrelated views increased the number of endpoints passing the two-reference test from 51 to 173 out of 9,600. Exact deduplication restored four-view results. Calibration still depended on the reference count.
- **[Actual decisions](decisions/README.md)** compare the same genuine and impostor pairs before and after a roster intervention with a donor-only replacement as a control. The [real-image pilot](real/README.md) changes the image source and repeats calibration on separate labels.
- **No E6 or E7.** No tested teacher satisfies the [joint criteria](PLAN.md). The evidence supports studying when a verifier can rely on its references. It does not show that a student can recover missing evidence from a single image. Any prototype study should include a simple labeled mean and a control accounting for [AdaDistill](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07206.pdf#page=8) under comparable access to teacher embeddings, labels and training updates.

## Reproduction

Start at the repository root with the [original private caches](../routing/README.md) and fresh output directories. The study reuses part 4 and the **CPU** part 5 cache. It leaves the other 400 part 5 identities unused. No encoder optimization or network access is needed.

```powershell
$env:OPENBLAS_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
python -m face.studies.distance_study
python -m face.studies.distance_mechanism
python -m face.studies.distance_horizon
python -m face.studies.distance_swap --decompose
python -m pytest face/tests -q
```

The three score runs write aggregate CSVs and metadata under `runs/face-distance-v1`. The swap run writes `swap_components.csv`, published as [swap.csv](swap.csv). Each `summary.csv` gives raw, matched, gated and gated matched rates as fractions. Each `panels.csv` gives the underlying counts. For ROC diagnostics we exclude boundary ties as a group, so heavily tied controls can underspend the budget. Direct decisions always retain the original cutoff. Follow the linked substudies for their commands. The public [aggregate tests](../../tests/test_distance_evidence.py) verify totals, budgets, overlap between implementations and exact reproduction of earlier controls.
