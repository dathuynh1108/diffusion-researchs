# Why the squared projection hurts CFP profile verification

**At 19 false accepts per draw, adding D² corrected 45 genuine decisions and lost 196.** The score raised many genuine similarities, but some impostors close to the decision boundary gained even more. Keeping the false-accept budget raised the average cutoff by 0.01781, about three times the median genuine bonus of 0.00574. The loss persisted after removing any single component.

This post-hoc audit replays the [same MobileFaceNet profile draws](../../local/axis_cfp/README.md). Each probe q has a separate frontal and profile enrollment pair F, P. For unit embeddings, let M = q · unit(F + P), C = F · P and D = q · unit(F − P). Compare B = M − 0.1 C with B + D² to isolate the squared term. The tables use `mean_c` or `spread` for B and `full` for B + D². No coefficients changed.

## What happens when the threshold moves?

Each of 20 draws compares 447 genuine and 199,362 impostor pairs. The [draw-level counts](draws.csv) below use all comparisons for a descriptive ROC. Each cell gives true accepts / false accepts summed across draws. The third column of scores holds B's cutoff fixed while adding D². The last column restores the original false-accept budget.

| Budget per draw | M | B | Full at B cutoff | Full at own cutoff |
| --- | ---: | ---: | ---: | ---: |
| 199 | 8,484 / 3,980 | 8,501 / 3,980 | 8,559 / 5,768 | 8,497 / 3,980 |
| 19 | 7,928 / 380 | 7,925 / 380 | 8,057 / 720 | 7,774 / 380 |

At the strict cutoff, adding D² alone admits 132 more genuine and 340 more impostor comparisons. Moving the mean cutoff from 0.29974 to 0.31755 then removes 283 genuine accepts. The final TAR is 86.96%, down from 88.65% for B and 88.68% for M. At 199 false accepts the mean cutoff rises by 0.01109 and the net difference against B shrinks to four fewer true accepts.

## Which comparisons gain?

The bonus equals (q · F − q · P)² / (2 − 2 C). A strong match to just one endpoint can therefore compensate for a weak mean. Across all comparisons the mean bonus is larger for genuine pairs (0.01480) than impostors (0.00430). Near the strict cutoff this ordering reverses.

To inspect the boundary before selecting on D², fit B's cutoff on one group of components and select comparisons within ±0.01 of that cutoff in the other group. Reverse the groups and pool the [local counts](bands.csv). The last column counts draws in which the impostor mean bonus exceeds the genuine mean.

| FAR target | Genuine count | Impostor count | Mean genuine D² | Mean impostor D² | Draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1% | 111 | 1,451 | 0.01175 | 0.00874 | 7 / 20 |
| 0.01% | 292 | 176 | 0.00977 | 0.01409 | 14 / 20 |

At 19 false accepts the [matched-budget turnover](events.csv) replaces 107 of 380 impostor events. All 107 entrants were closer to the profile reference. Their median D² was 0.04836, versus 0.00157 for the displaced impostors. Genuine fixes and losses had median bonuses of 0.05072 and 0.00175. Selecting changes by the full decision favors large bonuses among entrants by construction. The direction of the endpoint preference is descriptive and cannot distinguish pose from other image properties.

The calibration groups contain 215 and 232 components from the first and last five folds. With a 0.01% target, the transferred cutoffs yield **88.69% TAR at 0.01175% FAR** for B and **86.98% at 0.01200%** for full. Applying B's transferred cutoff to full gives 90.10% at 0.01973%. Only four or five false accepts set each calibration budget. The achieved rates differ across methods.

## How concentrated is the loss?

- The [380 full false accepts](concentration.csv) involve 142 probe components, 135 enrollment components and 198 ordered component pairs. The ten most frequent pairs account for 56 events. The 107 new events involve 75 ordered pairs. Counts include redraws of the same components.
- The full method misses 1,166 genuine probes across 229 components. Its 196 newly lost genuine comparisons involve 127 components. The top ten account for 39 of those losses.
- In [447 single-component deletions](deletion.csv), removing both the corresponding probes and templates and recalculating each cutoff leaves full behind B by 136 to 155 true accepts. Removing the ten components most often involved in full false accepts reduces the deficit to 80 over 8,740 genuine comparisons. Full still loses 18 of 20 draws. Removing the ten with the most lost genuine comparisons leaves a deficit of 107.

All deletion checks keep 19 false accepts per draw, so achieved FAR increases slightly as the roster shrinks. The targeted removals use observed outcomes, with ties resolved by roster order. They measure sensitivity. These draws share photos and label-derived components, and the small exploratory band and tail counts limit generalization. This custom replay cannot establish how an unseen population or a different encoder will behave.

## Reproduce

Use the [private CFP embedding cache](../../../studies/pose_data.py) and a fresh output folder. The [audit](../../../studies/axis_profile.py) exports aggregate tables only.

```sh
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m face.studies.axis_profile --output runs/face-local-v1/axis_profile
python -m pytest -q face/tests/test_axis_profile.py face/tests/test_axis_cfp.py
```
