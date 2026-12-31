# Independent check of conditional gallery use

This separate protocol follows the [exploratory routing study](ROUTING_PLAN.md). It uses the next archive for the first time. E1 and the one-slot replication are closed. In part 4, a symmetric three-hop rule with direct fallback attained 89.36% TAR at 0.09514% FAR on Half. The routed centroid gave 88.80% at 0.09242%. A comparison at the same number of false accepts is necessary.

## Data and frozen decisions

Use the same 77-epoch A0 seed 43 model on the first 1,600 identities of DigiFace part 5, subject numbers 8000–9599. Do not use the remaining 400. Use the [original view sampler](../studies/connectivity_data.py) and default_rng(5703) to permute these 1,600 rows into ten independent panels of 160. In each panel, the first 80 provide 12 endpoints each. Use eight disjoint views per reference identity. Covered uses all 80 endpoint identities. Half uses the first 40 and 40 donors from rows 120–159. External uses the last 80. The graph and support check receive no identity labels.

Use the [same rule](ROUTING_PLAN.md), fixed support cutoff 0.5254714114018662 and [part 4 Covered thresholds](intervention/paths/rates.csv) without fitting anything. Evaluate all endpoint pairs excluding self-comparisons. Report TAR, achieved FAR and counts for each branch at these deployed cutoffs, including any regressions. Hold direct decisions fixed whenever either endpoint fails the support check. Compare all six scores from the discovery study.

## Primary discrimination check

On each panel and gallery, count direct cosine false accepts among the **routed impostor pairs only**. Use this budget to measure each competing rule's ROC on the same routed subset. Reject all ties at the first excluded score. Add the unchanged fallback decisions before computing TAR. This is a diagnostic using labeled evaluation impostors. The resulting cutoffs cannot be deployed. Report achieved counts and any underuse of the budget.

Test four directional contrasts of paired panel TAR at this matched budget. Compare routed symmetric H3 with direct cosine and routed weighted centroid separately on Covered and Half. Use the exact one-sided sign test, excluding ties, with Holm correction over all four tests at family level 0.05. This tests directions across panels conditional on the fixed training run. All absolute gains and other comparisons are descriptive. In particular report drift in External, where fallback should preserve cosine. A matched-budget improvement alone cannot certify the fixed thresholds or gallery-free training. Even a consistent internal result requires independent real-face validation.
