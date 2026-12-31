# Five enrollment views across two Pointing’04 series

**Nearby photos explained the interior benefit.** Predicting a person’s own response to pan improved the mean cosine margin over a shared response inside the enrollment range. Simply averaging the two neighbors gave slightly higher margins on both encoders. Extending the personal response beyond ±60° hurt both models, especially at ±90°.

## Cross-series check

We reused the [zero-tilt crops](../../manifold/detection/README.md) and frozen encoders from the [two-view experiment](../../motion/predict/README.md). Each of 15 people contributed −60°, −30°, 0°, +30° and +60° from one series. The opposite series supplied queries at ±15° and ±45° inside that range and ±75° and ±90° outside it. We reversed the series and repeated the evaluation. The nominal query angle was given to every candidate in the gallery. This is privileged pose information.

Each cell is **rank-one correct / accepted genuine / mean margin**. Each range has 120 genuine decisions and 1,680 impostor scores. Every method and reassignment spent exactly 16 false accepts per range. We selected a separate cutoff from the evaluation impostors in each range, rejecting ties at the first excluded score. These are descriptive ROC comparisons. They cannot estimate performance at an independently calibrated threshold. The margin is the genuine cosine minus the hardest impostor cosine.

| Score | MBF inside | MBF outside | A0 inside | A0 outside |
| --- | ---: | ---: | ---: | ---: |
| Five-view mean | 120 / 120 / .614 | 120 / 120 / .493 | 108 / 88 / .134 | 106 / 62 / .094 |
| Two nearest bracketing views | 120 / 120 / .637 | 120 / 120 / .511 | 108 / 96 / .149 | 93 / 65 / .085 |
| Wide endpoints only | 120 / 120 / .530 | 120 / 120 / .511 | 91 / 58 / .092 | 93 / 65 / .085 |
| Shared response | 120 / 120 / .605 | 120 / 120 / .455 | 107 / 88 / .130 | 101 / 42 / .084 |
| Personal response | 120 / 120 / .636 | 120 / 120 / .461 | 110 / 94 / .145 | 86 / 49 / .067 |
| Personal, clipped | 120 / 120 / .636 | 120 / 120 / .511 | 110 / 94 / .145 | 96 / 63 / .086 |
| Reversed query pan | 120 / 120 / .583 | 120 / 120 / .338 | 104 / 72 / .118 | 73 / 39 / .031 |
| Wrong-person residual | 120 / 120 / .557 | 119.3 / 116.9 / .268 | 100.4 / 76 / .106 | 59.4 / 24.9 / −.010 |
| Same-angle placebo | 120 / 120 / .565 | 115 / 110.5 / .305 | 101 / 79.5 / .110 | 58.5 / 24 / −.011 |

For interior queries the personal prediction raised genuine cosine over the mean from .7835 to .8123 on MBF and .7453 to .7629 on A0. The corresponding local interpolation scores were .8138 and .7626. MBF reached the decision ceiling even with the mean. Outside the range, personal extrapolation at ±90° produced mean margins of .410 on MBF and .032 on A0. The simple mean gave .472 and .084. See [full scores](summary.csv), including separate directions, absolute angles and signed-only and magnitude-only deviations. Each subset has its own budget of floor(1% of its impostors), so subset acceptance counts need not add up to the pooled counts.

## What the personal response estimates

For scaled nominal pan $x=\mathrm{pan}/60$, regress the five enrollment embeddings on an intercept, $x$ and $|x|-0.6$. Both predictors have zero mean. Each candidate keeps its own intercept, the unnormalized mean embedding. Its shared slopes are the average of the other 14 people's slopes from the enrollment series only. The personal residual is the difference between its own and shared predictions. Adding the entire residual returns its ordinary least-squares prediction. Normalize the resulting vector before scoring.

This gives exactly a pose-weighted sum of photos, with weight

$$
w_k(x)=0.2+x x_k/2.5 + (|x|-0.6)(|x_k|-0.6)/0.7.
$$

These weights depend only on angles and can be negative. The [tests](../../../tests/test_local_turn.py) verify the identity. A gain over shared slopes alone cannot distinguish a personal geometric mechanism from pose weighting. Local interpolation uses the adjacent views and nonnegative linear weights. Wide interpolation uses just −60° and +60°. Both clamp to the corresponding endpoint outside the range.

For reassignment controls we retained the component of each residual parallel to the shared prediction and the norm of its perpendicular component. We replaced only the perpendicular direction. Each person received all 14 other donors once through cyclic permutations. Each donor was centered against the other people excluding donor and recipient, up to a positive factor removed by normalization. The separate same-angle placebo used the difference of the two frontal shots in both directions. It alone had extra access to the opposite series’ frontal shot, never a query. We scored complete rosters before averaging, giving fractional counts. These controls can harm otherwise good templates.

## Uncertainty and scope

We averaged paired changes over repeated observations of each person and resampled the 15 probe people 10,000 times with seed 9281. [Pointwise 95% percentile intervals](paired.csv) condition on the observed gallery, donor rosters and matched cutoffs. Inside the range, personal minus local margin was −.0015 [−.0041, +.0014] on MBF and −.0032 [−.0060, −.0007] on A0. Outside, personal minus mean was −.0321 [−.0566, −.0099] and −.0272 [−.0472, −.0060]. These exploratory intervals omit gallery and model uncertainty. Two series from the same small cohort do not establish repeatability across independent sessions.

N. Gourier, D. Hall and J. L. Crowley describe the dataset in [Estimating Face Orientation from Robust Detection of Salient Facial Features](http://crowley-coutaz.fr/jlc/papers/Pointing04-Gourier.pdf), Pointing 2004. The earlier box audit documents source integrity and localization limits.

Reproduce with `python -m face.studies.local_turn --output runs/face-local-v1/turn_check` using the existing private data and a fresh output directory. [Implementation](../../../studies/local_turn.py)
