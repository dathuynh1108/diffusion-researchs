# Can two enrollment views predict a third?

**A person's own signed displacement predicted FEI's interior views well. The advantage over averaging did not carry over to A0 on Pointing’04 across series.** Both encoders predicted held-out embeddings better with the correct displacement than with another person's displacement on average. A mismatched direction can actively hurt a good template. The mean and the corresponding endpoint are the more useful baselines for deciding whether interpolation helps recognition.

## Design

We froze the DigiFace ArcFace baseline A0 (seed 43, epoch 77) and WebFace600K MobileFaceNet (MBF). MBF training overlap with these people is unknown. This exploratory follow-up reuses the [earlier pose audit](../../manifold/README.md). Only two views per person enter enrollment. A known signed position applies to every candidate in the gallery. No query identity or query embedding enters template construction.

| Dataset | Enrollment L, R | Interior probes | Outer probes |
| --- | --- | --- | --- |
| Pointing’04, 15 people, zero nominal tilt | −60°, +60° in one series | ±30°, ±45° in the other | ±75°, ±90° in the other |
| FEI, 200 people | Views 2 and 9 | Views 3 and 8 | Views 1 and 10 |

Pointing’04 uses both A to B and B to A, giving 60 decisions per absolute pan. These are repeated acquisitions under similar conditions. FEI uses one-based indices in the same ordered sweep. We assume neither measured angles nor separate sessions on FEI.

For unit endpoints, let `c = (L + R)/2`, `d = (R − L)/2` and `u` denote unit normalization. Clip `t` to [−1, 1] after dividing pan by 60 on Pointing’04 or computing `(view − 5.5)/3.5` on FEI. The interior magnitudes are 1/2 and 3/4 on Pointing’04, 5/7 on FEI.

- **Own** predicts `u(c + t d)`. This is exactly `u((1 − t)L + (1 + t)R)`, an ordinary normalized weighted average. It follows the short arc with nonuniform angular speed. At either clipped limit it equals the corresponding **endpoint** exactly. Outer probes therefore test endpoint choice only. No extrapolation was attempted.
- **Mean** uses `u(c)`. **Best** takes the larger of the two endpoint similarities per candidate. **Reversed** flips the sign of t.
- **Shared** replaces d with the mean of the other gallery members' displacements, separately excluding each candidate. This may shrink toward zero. **Shared matched** also projects that direction onto the tangent plane at `u(c)` and rescales it to the candidate's displacement norm.
- **Wrong** applies the same projection and norm matching to a different person's signed displacement. Since `c · d = 0`, this preserves angular distance from the candidate's center. Each candidate receives every other donor once via cyclic shifts of a seeded ordering. We rank each complete assignment first and then average outcomes. Fractional correct counts reflect these assignments. A donor may also appear as a competing identity in the same gallery.

## Closed-set identification

Cells give rank-one correct counts and mean cosine margin to the strongest impostor. Rank ties split credit evenly. Pointing’04 rows pool the two signs and both acquisition directions.

| A0 probes | Decisions | Own | Mean | Endpoint | Shared | Shared matched | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pointing 30° | 60 | 47 / .085 | 47 / .094 | 42 / .064 | 49 / .094 | 49 / .093 | 45.1 / .086 |
| Pointing 45° | 60 | 48 / .103 | 51 / .104 | 48 / .096 | 51 / .103 | 51 / .096 | 46.3 / .085 |
| Pointing 75° | 60 | 49 / .110 | 54 / .114 | 49 / .110 | 54 / .110 | 48 / .097 | 47.4 / .081 |
| Pointing 90° | 60 | 44 / .060 | 49 / .077 | 44 / .060 | 49 / .076 | 47 / .065 | 41.6 / .048 |
| FEI 3 and 8 | 400 | 400 / .235 | 400 / .212 | 400 / .234 | 400 / .212 | 400 / .205 | 399.9 / .197 |
| FEI 1 and 10 | 400 | 383 / .144 | 383 / .133 | 383 / .144 | 383 / .132 | 379 / .124 | 368.3 / .109 |

On Pointing’04 interior views, A0 own scored 95/120, mean 98, endpoint 90, best 91, shared 100 and reversed 84. The difference from the mean came from A to B (47 vs 50, with 48 vs 48 in B to A). Compared with the mean, own improved rank one for 4 people, hurt 3 and tied 8. The average change was −2.50 percentage points [−10.83, +4.17]. Compared with endpoint, 4 improved and 11 tied, +4.17 points [+0.83, +8.33]. Compared with wrong, the average gain of 3.04 points varied from −0.83 to +5.83 across the 14 donor assignments.

At the outer Pointing’04 angles, using the endpoint instead of the mean cost 10 correct decisions out of 120, −8.33 points [−16.67, −1.67]. [Detector box agreement](../../manifold/detection/README.md) also deteriorated with pan. Only 1/60 boxes reached IoU 0.5 at 90°. These results cannot isolate pose from localization or appearance. On FEI's outer views, 7 people gained and 7 lost with the endpoint versus the mean. Best scored 385/400.

MBF had perfect rank one under every control. Its interior margins for own, mean and endpoint were .540, .537 and .521 on Pointing’04 and .640, .617 and .636 on FEI. This ceiling precludes measuring a rank improvement.

## Does the prediction itself improve?

The table reports own minus control on interior views. Genuine cosine isolates agreement with the held-out embedding. Margin also reflects changes to competing templates. Counts in parentheses give people with higher and lower average genuine cosine. Brackets are pointwise 95% paired bootstrap intervals.

| Dataset and encoder | Control | Genuine cosine (higher / lower) | Margin difference |
| --- | --- | ---: | ---: |
| Pointing A0 | Mean | −.0028 [−.0076, +.0020] (7 / 8) | −.0054 |
| Pointing A0 | Endpoint | +.0254 [+.0227, +.0279] (15 / 0) | +.0138 |
| Pointing A0 | Shared | −.0087 [−.0142, −.0031] (4 / 11) | −.0050 |
| Pointing A0 | Wrong | +.0161 [+.0107, +.0214] (14 / 1) | +.0079 |
| Pointing MBF | Mean | +.0040 [−.0003, +.0083] (11 / 4) | +.003 |
| Pointing MBF | Endpoint | +.0202 [+.0177, +.0233] (15 / 0) | +.019 |
| FEI A0 | Mean | +.0197 [+.0181, +.0213] (192 / 8) | +.0224 |
| FEI A0 | Endpoint | +.0077 [+.0071, +.0083] (198 / 2) | +.0008 |
| FEI A0 | Shared | +.0165 [+.0150, +.0181] (191 / 9) | +.0228 |
| FEI A0 | Wrong | +.0423 [+.0403, +.0443] (200 / 0) | +.0377 |
| FEI MBF | Mean | +.0230 [+.0216, +.0244] (198 / 2) | +.023 |
| FEI MBF | Endpoint | +.0068 [+.0064, +.0074] (200 / 0) | +.0044 |

On FEI, A0's genuine cosine gain over endpoint mostly disappeared in the margin, +.0008 [−.0001, +.0018], with 114 people better and 86 worse. A closer prediction can also bring impostors closer. The evidence supports view-dependent weighting in this sweep. It does not establish a transferable person-specific pose law, a gain at low false acceptance rates or any role for diffusion.

We averaged paired differences within each person, then resampled people 10,000 times with replacement (seed 8742). The gallery and donor assignments stay fixed. The intervals describe probe variation conditional on those rosters, with no correction across comparisons. Probe counts exceed the number of independent participants. The two encoders and all methods reuse the same images.

## Replay and audit

Use the [local inputs and environment](../../manifold/REPRODUCE.md), including the two FEI caches, Pointing’04 source archive and frozen weights. Run from the repository root into a fresh directory.

```powershell
python -m face.studies.motion_predict --output runs/face-motion-v1/predict-replay
python -m pytest face/tests/test_motion_predict.py -q
```

The [scorer](../../../studies/motion_predict.py) verifies the cached inputs and records [digests and versions](metadata.json). [Synthetic tests](../../../tests/test_motion_predict.py) cover the geometry, donor coverage, enrollment separation and pairing. [Scores](scores.csv) give all rules by angle and pooled range, [views](views.csv) separate capture directions and signs, and [paired differences](paired.csv) include all per-person win, loss and tie counts plus the donor ranges. Only aggregates are published.
