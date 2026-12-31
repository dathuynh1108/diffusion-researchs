# Can detector confidence stand in for a change of view?

**On these CFP pairs, lower detector confidence already identifies the profile in 95.00% of usable comparisons.** Ordering the same photos by confidence preserves much of the difference-only rank-one performance. This control cannot cleanly separate pose from detection difficulty. On MobileFaceNet, the mean of two photos already ranks first in 99.838% of searches. Adding the role-ordered change fixes four decisions and loses five.

[Results](summary.csv) · [Per-draw counts](draws.csv) · [Detector agreement](ordering.csv) · [Scoring code](../../../studies/motion_placebo.py)

## Identical frames, different ordering

Use the [original CFP template draws](../../../studies/pose_contrast.py) for 447 eligible components constructed from labeled genuine pairs. For each of 20 redraws, each person contributes two disjoint templates, each containing one frontal and one profile (FP). In a separate all-frontal control (FF), retain the same first frontal on each side and replace the two profiles with two other frontals. All 447 templates compete in each direction. The resulting 17,880 decisions per row reuse 447 components. These are descriptive identification results, separate from the CFP verification protocol.

For a pair of unit embeddings x and y, use m = unit(x + y) and d = unit(y − x). The combined score is the mean-vector cosine plus 0.1 times the difference-vector cosine. The coefficient is fixed. Ordering reverses d while preserving m. Random signs are independent per person and side, shared across models, and generated with NumPy seed 8723 + 1000 + draw. Confidence orders high to low. Nose orders smaller to larger absolute horizontal nose displacement in inter-eye units. The last two use [SCRFD measurements](../../../studies/motion_proxy.py) on the original crops. A tie or unavailable detection on either photo falls back to the same random sign.

Of 17,880 FP template sides, 682 lack a usable measurement at detector threshold 0.5. Among 17,198 measured sides, lower confidence selects the profile 16,338 times and larger nose displacement selects it 17,198 times. There were no measured ties. Of 8,293 person-draws with measurements on both sides, confidence reverses exactly one template in 741 (8.94%). Consequently, random fallback accounts for all deviations between nose order and role order here. Neither proxy measures ground-truth signed yaw.

## Rank one and difference-vector alignment

Rank-one rates are percentages. Dot products average over the same component or the other 446 components. Counts show strict gains and losses of the combined score against the mean alone. MBF is frozen MobileFaceNet. A0 is the frozen DigiFace ArcFace checkpoint.

| Encoder | Frames | Order | Difference rank 1 | Same / other dot | Mean rank 1 | Combined rank 1 | Gains / losses |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MBF | FP | Frontal → profile | 47.39 | .199 / .010 | 99.838 | 99.832 | 4 / 5 |
| MBF | FP | Confidence | 42.64 | .156 / .007 | 99.838 | 99.838 | 4 / 4 |
| MBF | FP | Nose | 45.79 | .185 / .009 | 99.838 | 99.832 | 5 / 6 |
| MBF | FP | Random | 24.78 | .000 / .000 | 99.838 | 99.843 | 4 / 3 |
| MBF | FF | Confidence | 11.19 | .017 / .000 | 99.994 | 99.994 | 0 / 0 |
| MBF | FF | Nose | 10.29 | .009 / .000 | 99.994 | 99.994 | 0 / 0 |
| MBF | FF | Random | 9.26 | −.001 / .000 | 99.994 | 99.994 | 0 / 0 |
| A0 | FP | Frontal → profile | 4.17 | .205 / .111 | 18.255 | 19.077 | 433 / 286 |
| A0 | FP | Confidence | 3.98 | .165 / .088 | 18.255 | 18.585 | 453 / 394 |
| A0 | FP | Nose | 4.13 | .194 / .104 | 18.255 | 18.954 | 433 / 308 |
| A0 | FP | Random | 2.94 | .000 / .000 | 18.255 | 16.767 | 522 / 788 |
| A0 | FF | Confidence | 2.00 | .016 / .004 | 47.170 | 45.548 | 587 / 877 |
| A0 | FF | Nose | 2.09 | .006 / .000 | 47.170 | 45.039 | 556 / 937 |
| A0 | FF | Random | 1.71 | −.001 / .000 | 47.170 | 44.614 | 567 / 1,024 |

Random signs preserve absolute dot products. They can leave strong same-person matches in the positive tail even while mean alignment approaches zero. Within-role differences also identify people above the uniform guessing rate of 1/447. The FP advantage could involve view, crop quality, expression, capture history or other factors. Confidence measures detector response and lacks independent validation as a quality annotation. The all-frontal control changes the photos themselves. These results leave a pose-specific mechanism unresolved, and the gain on A0 did not transfer to the stronger encoder.

## Reproduce

With the [private CFP cache](../../../studies/pose_data.py) and buffalo_sc archive present, use a new output folder. The detector helper constructs the private geometry cache if needed. The three public CSVs contain only aggregates.

```sh
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m face.studies.motion_placebo --output runs/face-motion-v1/cfp_placebo
python -m pytest -q face/tests/test_motion_placebo.py
```
