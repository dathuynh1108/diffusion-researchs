# How the reference views change verification on FEI

**Direct cosine already ranks all 400 probes first and accepts all 400 genuine pairs at 1.013% achieved FAR.** Changing the two extra views per identity exposes threshold sensitivity even when rank one stays perfect. With a cutoff learned using near-frontal references, symmetric H3 accepts 162 impostor pairs in that setting and 481 with near-profile references. The probes, enrollment images and identities stay fixed.

[Aggregate results](summary.csv) · [Fold thresholds and counts](folds.csv) · [Scoring code](../../../studies/pose_fei_graph.py)

## Fixed endpoints and three reference sets

This exploratory screen uses the [FEI original images](https://fei.edu.br/~cet/facedatabase.html) and the frozen MobileFaceNet encoder in InsightFace buffalo_sc. [Extraction](../../../studies/pose_fei.py) succeeded for all 200 subjects on views 1–13. View 14 is unused. The cache reader checks the raw array digest, accepted counts and unit norms. Training overlap with this encoder is unknown.

Permute the subjects with NumPy seed 8723 and split into five groups of 40. In each group, take views 1 and 10 as profile probes and view 11 as near-frontal enrollment. Compare each probe with all 40 candidates. Use two additional images per person from one of three one-based view pairs. We measured horizontal nose displacement from the eye midpoint in units of inter-eye distance before alignment. The per-view medians are −0.099 and +0.082 for views 5 and 6, −0.312 and +0.312 for 3 and 8, and −0.506 and +0.444 for 2 and 9. These are ordinal pose proxies. Signed yaw angles and isolated interventions on pose are unavailable.

All 120 endpoints share the same 80 unlabeled reference vectors within a group. The graph uses 30 neighbors and temperature 0.07. Both symmetric path scores and stationary-weighted two-step diffusion distance (DD2, α = 0) depend on the other endpoints in the batch. The weighted centroid is the normalized affinity-weighted average of each endpoint's neighbors. The direct baseline uses only the two images being compared.

## Calibration matched to each gallery

Cells give **TAR / achieved FAR in percent**. The other four groups supply 12,480 impostor comparisons per threshold. Permit at most 124 accepts, rejecting all ties at the first excluded score. Each test group contributes 80 genuine and 3,120 impostor comparisons. Totals per condition are 400 and 15,600. Rank one gives fractional credit for tied maxima.

| Unlabeled scoring | Near front, 5 + 6 | Intermediate, 3 + 8 | Near profile, 2 + 9 |
| --- | ---: | ---: | ---: |
| Direct cosine | 100 / 1.013 | 100 / 1.013 | 100 / 1.013 |
| Weighted centroid | 100 / 1.019 | 100 / 1.006 | 100 / 1.026 |
| Symmetric H2 | 100 / 1.019 | 100 / 1.083 | 100 / 1.006 |
| Symmetric H3 | 100 / 1.038 | 100 / 1.006 | 100 / 1.058 |
| DD2 | 100 / 1.006 | 99 / 1.026 | 93 / 1.237 |

Rank one is 100% throughout except for DD2 with near-profile references (99.5%). DD2 misses 28 genuine comparisons there, even after condition-specific calibration.

### Labeled enrollment controls

These scores use identity labels to group reference photos. Compare each probe directly with the normalized mean of either the two extra views alone or both plus view 11. Both achieve 100% rank one throughout.

| Template | Near front | Intermediate | Near profile |
| --- | ---: | ---: | ---: |
| Two extra images | 100 / 1.013 | 100 / 1.006 | 100 / 1.038 |
| Two extra images and view 11 | 100 / 1.019 | 100 / 1.013 | 100 / 1.045 |

## Threshold transfer

Hold the near-front calibration cutoff fixed for each method and fold. Symmetric H3 FAR rises from 1.038% to 2.737% with intermediate views and 3.083% with near-profile views. Symmetric H2 reaches 2.558% and the weighted centroid reaches 1.615% with near-profile views. DD2 instead loses eight TAR points there, down to 92% at 0.603% FAR. Transferring in reverse, from near profile to near front, yields 0.397% FAR for symmetric H3 and 2.788% for DD2. The CSVs include all nine ordered calibration and evaluation combinations. Each uses only the four other groups to fit its threshold.

This dataset leaves no observable room for a gain over direct cosine at the chosen operating point. Full identity coverage alone does not guarantee stable calibration. The five groups share calibration data and multiple probes per subject. Treat these rates as descriptive and avoid using them to infer an optimal angle or an encoder training benefit.

## Reproduction

Use the local inputs described in [pose_fei.py](../../../studies/pose_fei.py). Skip extraction if the private cache already exists. Choose a fresh output directory.

```sh
python -m face.studies.pose_fei
python -m face.studies.pose_fei_graph --output runs/face-manifold-v1/fei_graph
python -m pytest -q face/tests/test_pose_fei_graph.py
```
