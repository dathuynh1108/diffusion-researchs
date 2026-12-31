# Does routing need the other query images?

**The Covered gain survives without them on these discovery panels.** At 12,044 false accepts, symmetric H3 using just a fixed gallery and the two query images accepted 126,284 genuine comparisons. The batch-dependent version accepted 126,286. The difference widened to 342 directed comparisons with Half coverage. This post-hoc comparison reuses DigiFace part 4. It does not establish equivalence.

## What a verifier can observe

An online verifier may see only two faces and a fixed reference gallery. With $W$ the endpoint links, $G$ the fixed symmetric reference graph, $d_i=\sum_r W_{ir}$ and $a_i=W_{i:}/d_i$, both H3 scores use

$$
s(i,j)=\sqrt{d_i d_j}\,a_i D^{-1}G D^{-1}a_j^\top .
$$

- **Batch H3** uses $D=\mathrm{diag}(G\mathbf1+W^\top\mathbf1)$. All 960 endpoints affect the denominators, even those rejected by the gate. Adding an unrelated query can change an existing pair's score.
- **Static H3** uses $D=\mathrm{diag}(G\mathbf1)$. The reference operator can be prepared once. Each endpoint's links, strength and gate depend only on that endpoint and the gallery. The resulting pair score is invariant to the query batch. This is a reference-normalized similarity. It is no longer the same full-graph transition probability.

Changing the degree convention also changes relative reference weights. This comparison tests whether a batch-independent rule can work. It does not isolate the causal value of the other queries. Both rules still require the gallery at inference.

## Part 4 results

Every cell shows **fixed TAR / fixed FAR / matched TAR**, in percent. Each gallery uses the same 137,280 genuine and 11,831,040 impostor directed comparisons. Reversing a symmetric pair counts again. At the matched operating point every row has the same 0.10180% FAR.

| Score | Covered | Half | External |
| --- | ---: | ---: | ---: |
| Direct cosine | 87.309 / 0.10180 / 87.309 | 87.309 / 0.10180 / 87.309 | 87.309 / 0.10180 / 87.309 |
| Gated weighted centroid | 90.546 / 0.06674 / 91.093 | 88.801 / 0.09242 / 89.139 | 87.309 / 0.10180 / 87.309 |
| Gated batch H3 | 91.785 / 0.07942 / 91.992 | 89.360 / 0.09514 / 89.478 | 87.309 / 0.10180 / 87.309 |
| Gated static H3 | 91.565 / 0.06885 / 91.990 | 89.187 / 0.09304 / 89.229 | 87.296 / 0.10178 / 87.309 |

At matched FAR, static H3 improved on the weighted centroid by 0.897 percentage points on Covered (13 panels better) and 0.090 on Half (seven better, five worse, one tied). Half panels share donor subjects through rotation. These are descriptive counts. External routed just 72 genuine and 164 impostor comparisons. At fixed thresholds static H3 lost 18 genuine accepts and avoided two false accepts relative to cosine. Most External decisions used cosine.

## Calibration and checks

1. Recreate the [part 4 panels](../../CONNECTIVITY.md). On panels 1–12, set each score's cutoff independently at target FAR 0.1% using **all** directed Covered impostors before gating. The static H3 cutoff was 0.011502695219492636. Compute the gate from second-highest reference cosines on External calibration endpoints. The cutoff 0.5254714114018662 admitted 115 of 11,520.
2. Freeze all cutoffs for panels 13–25 in all galleries. Both endpoints must pass the gate to use a gallery score. Otherwise use direct cosine. Every fixed count for cosine, weighted centroid and batch H3 reproduced [discovery.csv](discovery.csv). Gating changes the score mixture, so the final FAR may differ from the calibration target.
3. Separately match each panel's routed false accepts to the direct cosine budget, keeping fallback decisions fixed. This uses evaluation labels and cannot set a deployment cutoff. Boundary ties are rejected. With no routed impostors the matched diagnostic keeps direct decisions. See [static.csv](static.csv) for per-panel and pooled counts.

Reproduce with `python -m face.studies.routing_static --output runs/face-review-v1/static.csv` from the repository root using the private part 4 cache and a fresh output path. [Implementation](../../studies/routing_static.py) · [Tests](../../tests/test_routing_static.py)
