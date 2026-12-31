# When do reference images resolve a near tie?

**E1 found a strong ranking signal when both people have other photos in the gallery. E2 found no distinct advantage for three hops.** On 23,944 near ties, a 3-hop path ranked the genuine candidate first 83.52% of the time, versus 51.04% for direct cosine. A weighted average of neighboring embeddings reached 91.96% and beat the 3-hop score in all 25 panels. The 3-hop result fell to 53.30% with unrelated references.

[Protocol frozen before scoring](https://github.com/dathuynh1108/diffusion-researchs/blob/12700daa786504105cb7838c79e0b9b829ab3ef4/face/CONNECTIVITY.md) · [Aggregate metrics](metrics.csv) · [Paired contrasts](contrasts.csv) · [Provenance](metadata.json)

![Ranking accuracy under full, absent and asymmetric reference coverage](ranking.png)

## E1 · What was measured?

Freeze the [ArcFace reference](../positive77/README.md) at epoch 77, seed 43. Use 2,000 new DigiFace identities, with 12 endpoints and eight other reference images each. Each of 25 independent panels contains 80 people, 960 endpoints and 640 references. Covered includes both candidates' identities in the reference set. External uses the same triples with eight views each of 80 different people. All graph edges come from embeddings. No endpoint can link directly to another endpoint, and all paths have reference images as their internal nodes. The scoring functions never receive identity labels.

For each ordered genuine pair choose the single closest impostor in **absolute cosine gap** from that same anchor, requiring a gap below 0.005. This retained 23,944 of 264,000 ordered positives (9.07%) and 9,298 of 24,000 anchors (38.74%). It selects a difficult slice of the distribution.

**The baseline was measured on each selected set.** Cosine won 12,218 times and lost 11,726 times, with no ties. Pooling triples gives 51.027%. Giving each panel equal weight, as specified in advance, gives 51.043%. All percentages below use that panel mean for ranking. Ties score half. The mean of the 25 panel median absolute gaps was 0.000947 when cosine won and 0.000842 when it lost.

| Matching rule | Triples | Cosine | Covered H3 | Covered weighted centroid | External H3 | External weighted centroid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest, gap < 0.005 | 23,944 | 51.04% | 83.52% | 91.96% | 53.30% | 56.82% |
| All negatives, gap < 0.005 | 160,442 | 50.91% | 80.59% | 86.63% | 53.92% | 56.89% |
| Nearest, gap < 0.001 | 12,727 | 49.57% | 82.27% | 89.58% | 53.33% | 57.18% |
| Both sides, gap < 0.005 | 27,070 | 50.00% | 82.24% | 89.70% | 54.21% | 57.31% |
| Both sides, gap < 0.001 | 10,050 | 50.00% | 80.97% | 86.32% | 54.54% | 57.33% |

The last two rows take one negative strictly above and one strictly below each retained positive. This forces cosine to win exactly half. Tightening the gap and balancing the sign leave the main comparison intact. [Per-panel coverage and gaps](coverage.csv)

### E1b and E1c · Corrections and preservation

| Gallery and rule | Corrected cosine errors | Lost cosine wins | Correction | Preservation |
| --- | ---: | ---: | ---: | ---: |
| Covered H3 | 9,714 | 1,955 | 83.00% | 84.01% |
| Covered weighted centroid | 10,740 | 963 | 91.78% | 92.15% |
| External H3 | 6,207 | 5,677 | 53.13% | 53.50% |
| External weighted centroid | 6,627 | 5,242 | 56.56% | 57.09% |

Counts are pooled strict flips. These are candidate-ranking decisions under one frozen encoder. The earlier count of 1,396 corrections was for binary threshold decisions across two trained models, a different experiment.

## E2 · Are three steps necessary?

| Method | Covered | External |
| --- | ---: | ---: |
| Direct cosine | 51.04% | 51.04% |
| Candidate weighted degree | 24.76% | 42.95% |
| Local scaling | 80.32% | 57.97% |
| Common references or Jaccard | 68.40% | 56.16% |
| Unweighted centroid | 69.23% | **58.12%** |
| Weighted centroid | **91.96%** | 56.82% |
| H2 | 83.16% | 53.49% |
| H3, primary | 83.52% | 53.30% |
| H4 | 81.79% | 52.79% |
| H3 with rewired reference graph | 32.77% | 46.03% |

For each endpoint q, the weighted centroid normalizes the sum of its 30 closest reference vectors weighted by exp(cosine / 0.07). Compare those two normalized sums by cosine. It requires no random walk. Algebraically, its unnormalized numerator is **w(a)ᵀ (R Rᵀ) w(b)**, where R contains the reference vectors. This uses dense reference similarities, including self-similarity. Its advantage establishes a strong alternative to a sparse Markov walk. It does not rule out useful relationships among references.

H2 already measures weighted overlap. H3 adds a reference-to-reference transition. Rewiring those links preserves unweighted degrees and the multiset of weights while changing local weighted degrees. Its low score is a topology check, with no assumed chance level. [Swap counts](swaps.csv)

| Primary contrast | Covered difference in pp [simultaneous 95%] | External difference in pp [simultaneous 95%] |
| --- | ---: | ---: |
| H3 minus observed cosine | +32.48 [+29.97, +34.99] | +2.26 [−0.25, +4.77] |
| H3 minus H2 | +0.37 [−2.14, +2.88] | −0.19 [−2.70, +2.32] |
| H3 minus weighted centroid | −8.44 [−10.95, −5.93] | −3.52 [−6.03, −1.01] |
| H3 minus unweighted centroid | +14.30 [+11.79, +16.81] | −4.81 [−7.32, −2.30] |

Ten thousand paired draws resampled whole panels to preserve shared anchors, candidates and reference pools. The simultaneous band covers 18 primary contrasts. The external H3 gain over cosine has a positive pointwise interval but misses the specified simultaneous criterion. H3 beat H2 in 13 of 25 covered panels. Results are conditional on one training seed and these synthetic cohorts. [Panel results](panels.csv)

## Follow-up · Does the decision follow gallery membership?

**Exploratory, designed after E1/E2.** First, replace every panel's references with the next panel's reference images from the same archive, rotating separately inside calibration and evaluation. H3 dropped to 52.65% and the weighted centroid to 56.63%. The change of archive in External therefore appears insufficient to explain the drop.

Next, keep 40 donor identities fixed and fill the other 40 gallery slots with either the first or second half of the panel's randomly ordered subjects. Every gallery still contains 640 images. For 12,059 triples the genuine and impostor identities are in opposite halves. Each of these triples can be scored twice, once for each coverage condition.

| Score | Only genuine identity represented | Only impostor identity represented | Chose the represented person both times |
| --- | ---: | ---: | ---: |
| Direct cosine | 51.22% | 51.22% | 0 |
| H2 | 91.91% | 16.28% | 9,199 |
| H3 | 95.02% | 12.52% | 9,977 |
| Weighted centroid | 76.39% | 42.51% | 4,978 |

For **82.73%** of these triples, H3 switched to whichever candidate had additional images. It always chose the correct candidate for 1,472 triples, always chose the wrong one for 559 and switched away from the represented person for 51. No H3 ties occurred. Reference coverage is a major vulnerability for this score. The swap also changes the anchor's coverage and other gallery members. It cannot isolate the contribution of a single edge or prove a specific appearance cause. Rotated panels share subjects, so the follow-up is descriptive.

[Paired decisions](crossover.csv) · [Half-coverage breakdown](swap_rankings.csv) · [Additional verification checks](swap_rates.csv)

## What happens outside near ties?

A separate verification check uses all directed within-panel pairs. Calibrate each score on panels 1–12 at FAR 0.1%, rejecting ties at the first excluded score. Evaluate once on panels 13–25 with 137,280 genuine and 11,831,040 impostor comparisons. The graph uses unlabeled endpoint features jointly, so its rates describe a transductive gallery setting.

| Score | Covered TAR | Actual FAR | External TAR | Actual FAR |
| --- | ---: | ---: | ---: | ---: |
| Direct cosine | 87.31% | 0.10180% | 87.31% | 0.10180% |
| Weighted centroid | 94.59% | 0.09977% | 22.63% | 0.07632% |
| H2 | 87.63% | 0.09041% | 9.35% | 0.09010% |
| H3 | 87.65% | 0.08790% | 5.00% | 0.08165% |

H3 can rank near ties well with extra views while adding little at a global threshold. With unrelated references, H3 and centroid features alone lose much of the verification ability of the original embeddings. The 94.59% covered TAR uses eight additional gallery images per person and the same ArcFace checkpoint. It is not a training gain. [Counts, thresholds and ties](rates.csv)

## Decision and reproduction

Keep ArcFace for single-image verification. The next question is whether neighborhood evidence can predict a useful training update on disjoint views better than the weighted centroid control under matched reference coverage. Avoid inferring appearance causes from filename groups. An attribute-specific claim would require verified labels or controlled image changes.

Use the [77-epoch checkpoint and prior cohorts](../../../POSITIVE77.md), the local part 4 ZIP and the [face dependencies](../../../requirements.txt). Run from the repository root with a fresh output directory. The last command additionally requires Matplotlib and uses only the committed aggregate CSVs.

```sh
python -m face.studies.connectivity_data --device cuda
python -m face.studies.connectivity_eval
python -m face.studies.connectivity_swap
python face/reports/digiface/connectivity/plot.py
```

Inference used one local RTX 5070, batch size 128, float32 inputs and outputs with cuDNN TF32 permitted. Matched scoring used float64 on CPU. The private cache lives under `runs/face-connectivity-v1`. Preparation checked 120,800 distinct decoded images and 7,000 source identities across the inventories. Subjects 8000–9999 were unused in E1/E2. A [later verification experiment](../../../reviews/ROUTING_REPLICATION.md) reserved subjects 8000–9599 for a separate fixed protocol.

A second run reproduced the six primary CSVs byte for byte. An independent dense-matrix implementation reproduced the nearest and bracket results for cosine, common neighbors and H2–H4, plus the nearest weighted-centroid score. Independent scoring reproduced the unfiltered acceptance counts for direct cosine, H3 and the weighted centroid in both galleries. These checks test implementation consistency. Replication on another encoder and real imagery remains open.
