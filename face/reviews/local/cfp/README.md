# CFP transfer to a single unseen probe

**Keep the normalized two-photo mean for this test.** With one frontal and one profile reference, the MobileFaceNet mean accepted 94.90% of profile probes at 199 false accepts per draw. A local pose regression reached 94.27%. Across 20 redraws it corrected 38 genuine decisions and lost 94. At 19 false accepts, the mean's advantage widened to 2.02 percentage points.

[Summary](summary.csv) · [Draws, cutoffs and counts](draws.csv) · [Detection coverage](coverage.csv) · [Code](../../../studies/local_cfp.py)

## Same enrollment, different rules

This exploratory test reuses the [CFP components and private cache](../../../studies/pose_data.py) from the [signed-difference study](../../motion/placebo/README.md). Each of 447 eligible components contributes a held-out frontal and a held-out profile probe, scored separately. Enrollment uses **one other frontal F and one other profile P**. All rules use the same 20 draws (seeds 8724–8743). Each probe competes with all 447 enrollments. This custom labeled task differs from the original CFP pair protocol. Pretraining overlap is unknown.

| MobileFaceNet, profile probe | Rank 1 | TAR at 199 FA | TAR at 19 FA |
| --- | ---: | ---: | ---: |
| Single F, direct cosine | 91.74% | 90.69% | 81.23% |
| Single P, same-role cosine | 85.53% | 84.40% | 67.82% |
| Normalized mean of F and P | **95.46%** | **94.90%** | **88.68%** |
| Local ridge, signed and absolute offsets | 94.56% | 94.27% | 86.66% |
| Absolute offset only | 94.85% | 94.42% | 86.90% |
| Reverse the fitted correction | 94.24% | 94.04% | 85.98% |
| Detector confidence only | 95.22% | 94.83% | 88.06% |
| Known role, 60% on P | 94.62% | 94.18% | 86.67% |
| Known role, fitted correction size toward P | 94.07% | 93.49% | 84.66% |
| Mean of all remaining photos, 10.14 on average | 97.80% | 97.16% | 95.13% |

The last row uses extra images and excludes **both** probes. The known-role controls have privileged pose information. For a frontal probe they favor F. On frontal probes at 199 false accepts, the mean reaches 99.57% and ridge 99.61% (nine gains, six losses). At 19 false accepts these become 99.04% and 98.98%.

The frozen DigiFace A0 stress test gives 3.77% → 3.94% on profiles and 9.09% → 13.04% on frontal probes at 199 false accepts. Direct cosine to a single frontal already reaches 13.86% on the latter. The small gains on this weaker encoder do not establish a transferable benefit.

## Does reference variety help?

After the initial comparison we added **two equal-cost controls**. Replace one reference with another held-out enrollment photo of the same role as the retained one. Keep the probe, candidate set and all other conditions fixed. Each cell shows TAR percentages at 199 / 19 false accepts per draw.

| Probe | Two frontal | One of each | Two profile |
| --- | ---: | ---: | ---: |
| MobileFaceNet profile | 94.12 / 88.36 | 94.90 / 88.68 | 92.63 / 84.56 |
| MobileFaceNet frontal | 99.84 / 99.61 | 99.57 / 99.04 | 96.58 / 92.34 |
| A0 profile | 2.18 / 0.60 | 3.77 / 1.28 | 5.30 / 1.98 |
| A0 frontal | 19.06 / 8.57 | 9.09 / 2.81 | 2.63 / 0.48 |

For MobileFaceNet profiles, mixed enrollment beats two frontals in 16 draws and loses two at 199 false accepts, with two ties. At 19 false accepts the tally is 10 wins, nine losses and one tie. The preferred pair depends on the probe and encoder. F and P specify protocol roles and give no evidence that the two references straddle zero yaw.

## Thresholds, support and scope

- **Equal false accepts.** For each method, probe type and draw, use the full test ROC. There are 447 genuine and 199,362 impostor comparisons. Flooring 0.1% and 0.01% gives 199 and 19 false accepts (0.09982% and 0.00953%). Reject ties at the first excluded score and verify the exact budget. These descriptive cutoffs require test labels.
- **Calibration transfer.** Split the original folds 1–5 and 6–10 into 215 and 232 people. For each draw, method and probe type, fit on the first group's impostors, apply to the second group, then reverse. Each person is tested once with a threshold learned on disjoint people. The combined test has 99,602 impostor comparisons per draw. At a 0.1% target the MobileFaceNet profile mean achieves 94.92% TAR at 0.1008% FAR. Ridge reaches 94.25% at 0.1015%. At 0.01%, the rates are 88.96% at 0.0106% and 86.90% at 0.0106%. The smaller target permits only four or five false accepts in a calibration group.
- **Local prediction.** Use horizontal nose displacement in inter-eye units, divide by 0.30 and clip to ±7/3 to obtain p. Center the two reference descriptors h = (p, |p|) and embeddings within each enrollment. Fit the centered ridge response with penalty 4 × 2 = 8. With Δ = h(P) − h(F), the prediction before normalization is (F + P)/2 + t(P − F)/2, where t = (h(probe) − mean(h)) · Δ / (8 + ‖Δ‖²/2). The confidence control replaces h with (confidence − 0.8)/0.1 clipped to the same range. Missing detection on any of the three images falls back to the mean. Across 8,940 repeated genuine trials per role, 8,293 profile and 8,581 frontal triples have complete detection.
- **Sensitivity.** An initial calculation rounded the cap to 2.333. Using the [main plan's](../PLAN.md) exact 7/3 left every matched-budget ridge count unchanged. It reduced the total transferred MobileFaceNet profile false accepts by one at the 0.1% target. Changes to secondary controls were at most one decision per condition.

The 20 redraws share people and images. Their wins, losses and repeated decisions describe sensitivity to photos, with no claim of 20 independent replications. The use of earlier CFP labels makes this a secondary transfer check.

## Reproduce

With the verified CFP feature and detector caches available, run from the repository root and choose a fresh output directory.

```sh
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m face.studies.local_cfp --output runs/face-local-v1/cfp
python -m pytest -q face/tests/test_local_cfp.py
```
