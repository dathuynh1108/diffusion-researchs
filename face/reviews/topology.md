# Does preserving reference strength rescue a rewired graph?

**No on these Covered panels.** In all 25 panels the original graph ranked more matched triples correctly than its strength-matched rewire for each of the four path rules. The endpoints, their links to references, the number of neighbors of each reference and every reference's total affinity were held fixed. The result implicates the arrangement of weighted edges beyond these marginals. It does not establish that a walk improves training or that binary topology alone causes the difference.

## Paired comparisons

This post-hoc check reuses the [E1/E2 protocol](../CONNECTIVITY.md), ArcFace embeddings and 23,944 Nearest triples. Each cell reports **mean panel ranking accuracy / unfiltered TAR / achieved FAR**, all in percent. Each rule and graph condition got its own threshold targeting FAR 0.1% on panels 1–12. The last two numbers use all 137,280 genuine and 11,831,040 impostor directed comparisons in panels 13–25. FAR varies, so small TAR differences need caution.

| Path rule | Original | Raw rewire | Strength-matched rewire |
| --- | ---: | ---: | ---: |
| H3 | 83.52 / 87.651 / 0.08790 | 32.77 / 0.092 / 0.09556 | 29.65 / 0.087 / 0.09857 |
| Symmetric H3 | 92.80 / 95.152 / 0.08958 | 41.77 / 0.135 / 0.09888 | 36.71 / 0.121 / 0.09950 |
| Unit H4 | 93.46 / 93.134 / 0.09411 | 79.99 / 75.503 / 0.09894 | 80.91 / 75.318 / 0.08630 |
| Reference-only unit H4 | 93.40 / 92.973 / 0.09080 | 81.54 / 77.448 / 0.09012 | 79.37 / 73.827 / 0.08515 |

Three controls are invariant by construction. The graph intervention leaves the endpoint and reference vectors and link matrix $W$ unchanged. Link cosine compares the rows of $W$ directly. The weighted centroid uses the [dense reference Gram matrix](path_math.md).

| Control | Rank (%) | TAR (%) | FAR (%) |
| --- | ---: | ---: | ---: |
| Direct cosine | 51.04 | 87.309 | 0.10180 |
| Link cosine | 89.56 | 88.537 | 0.09188 |
| Weighted centroid | 91.96 | 94.592 | 0.09977 |

The four-hop scores retain substantial information after scrambling. They compare two endpoint distributions after applying the same reference transform to both. Their middle factor $S^2$ has diagonal $(S^2)_{ii}=\sum_j S_{ij}^2>0$, preserving a contribution from shared references. H3 uses $S$ with zero diagonal. Here $S=D^{-1/2}G D^{-1/2}$ with the appropriate full or reference-only degree matrix. This structural difference offers a possible explanation for the smaller H4 losses. A raw rewire is not a chance baseline, especially on triples selected by direct cosine.

## What changed

- Each panel uses one original E1 seed, $10000+2i$ for zero-based panel $i$. Ten double-edge swaps were **attempted** per undirected edge. Of 2,811,110 attempts, 2,497,396 succeeded. Across panels 16,392 of 281,111 original edges were present after rewiring (5.83%). The raw rewire preserves each unweighted degree and the edge-weight multiset, but can change strength.
- Let $J$ be this rewire and $t=G\mathbf1$ the original strengths. Starting at $x=\mathbf1$, iterate $x\gets x\odot\sqrt{t/(x\odot Jx)}$ elementwise. The balanced graph is $\mathrm{diag}(x)J\mathrm{diag}(x)$. All panels converged in 321–631 steps with maximum relative strength error below $10^{-10}$. Support stayed fixed. The path calculation uses original strengths in the balanced denominators, making both $D$ and the endpoint contribution to it exactly fixed. The script stops on failure.
- Scaling changed 137,654 weights (48.97%) by a factor of ten or more in either direction. Raw and balanced rewires share support. Their differences combine rescaling with restored normalization. Both destroy most original connections. A single deterministic rewire per panel measures sensitivity to this intervention and supplies no randomization distribution. These panels have already informed method design.

## Reproduction

Run `python -m face.studies.topology_check --output runs/face-review-v1/topology.csv` from the repository root with the existing private connectivity cache and a fresh output path. [Committed aggregate CSV](topology.csv) contains one row per method and panel with repeated panel-level swap diagnostics. Count the diagnostics once per panel. Rows marked `all` give unweighted averages of panel accuracies and pooled verification counts. [Implementation](../studies/topology_check.py) · [Tests](../tests/test_topology_check.py)
