# Does one direction describe both halves of a head turn?

**The same person’s reference often predicts the wrong order when we move it across the frontal view.** This exploratory test arose from a subgroup finding on MS1MV2. When the endpoint farther from frontal switched sides between the reference and the query, personal order recovery was 60.38% on the second panel versus 61.11% for the original shared fit. The 954 labels in that subgroup may differ systematically from the remaining labels. The test below changes the reference within a person while keeping the queries identical.

## A within-person comparison

For each eight-image half choose three usable images independently. F has the smallest absolute nose offset, at most .075. L and R must have opposite signs, each at least .10 away from zero. Among candidates choose the pair with the most similar absolute offsets. On the second panel the median absolute mismatch was .025 and median absolute F offset was .013. Left and right here are image coordinates. The images need not come from a continuous recording.

- **Same side.** Use the known ordering L→F in the first half A to order L and F in B. Repeat for F→R.
- **Crossed.** Give each B query the other reference from A. Both references still point toward increasing horizontal offset. One moves toward frontal while the other moves away.
- **Full span.** Use L→R in A to order L and R in B. This changes the query as well as the reference.
- **Other people.** Keep the same ordered roles and average over every other available A reference.

Normalize each difference and predict order by the sign of the dot product. Average the two local decisions within each label. The interval resamples these paired per-label differences 5,000 times. We used the same two panels that motivated the test. Neither panel provides independent confirmation of this secondary design.

| MobileFaceNet | Labels | Same | Crossed | Same − crossed, points [95%] | Full span | Other people, same / crossed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First test, .10 | 414 | 65.58% | 43.96% | +21.62 [14.86, 28.02] | 72.22% | 50.29% / 49.92% |
| Second test, .10 | 737 | 67.50% | 43.42% | +24.08 [19.20, 28.83] | 70.96% | 50.41% / 49.85% |
| Second test, .15 | 337 | 74.63% | 38.43% | +36.20 [29.53, 42.73] | 78.04% | 50.43% / 49.76% |
| Second test, .20 | 145 | 80.34% | 33.10% | +47.24 [37.93, 56.55] | 78.62% | 50.56% / 49.42% |

The last two thresholds change which people and images qualify. They do not measure the effect of increasing angle on a fixed cohort. A0 on the second panel at .10 reached 61.60% versus 41.18%. [Both encoders and all thresholds](sides.csv) · [Scorer](../../studies/motion_sides.py)

## Does this also happen with known angles?

On Pointing’04, take one series as A and the other as B. Use 0° as F and nominal ±15°, 30°, 45°, 60°, 75° and 90° for the two sides, with sign oriented to image coordinates. We also evaluated the shared predictor fitted on the first 500 MS1MV2 labels. This is a transfer check, with different cameras, annotation conventions and pose coverage. [All 36 angle combinations](transfer.csv) · [Code](../../studies/motion_transfer.py)

| MobileFaceNet | Local same | Local crossed | Other people, same / crossed | Full span, own | Full span, other-person mean | Full span, MS1MV2 fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched magnitude | 100.00% | 5.56% | 81.67% / 25.95% | 100.00% | 92.22% | 80.00% |
| Different magnitude | 98.00% | 3.89% | 71.67% / 31.63% | 93.56% | 74.67% | 80.00% |

These 15 people reappear in every cell. The large same-side advantage even with **other people's** references is evidence of a shared effect. The controlled study and MS1MV2 differ in this respect. With A0, the full span at different magnitudes gave 81.56% for own versus 90.67% for the pooled others. None of these tests measures biometric verification.

## What can create the effect?

Write $u=\mathrm{unit}(F-L)$ and $v=\mathrm{unit}(R-F)$ for the two local directions. Let $b=(u-v)/2$. An exact identity for the **mean cosine difference**, before any sign decisions, is

$$
\frac{u_A^\top u_B+v_A^\top v_B}{2}
-\frac{u_A^\top v_B+v_A^\top u_B}{2}
=2b_A^\top b_B.
$$

At the .10 threshold on the second panel, the left side is .07860 − (−.03044) = .10904. A globally constant direction would give $u=v$ and make this difference zero. With unnormalized steps the analogous contrast is $F-(L+R)/2$. The frontal image enters with the same sign when comparing matching halves and the opposite sign when crossing. Independent images on A and B prevent reuse of an identical frontal crop, but similarity between frontal photos, systematic image quality, occlusion, alignment, and view-symmetric responses can all contribute.

This measures a change in **embedding direction**. It is not an estimate of intrinsic curvature. In particular two similar profiles and a distinct frontal template can produce opposite steps even with no individual-specific 3D law. [View-symmetric representations in humans and artificial networks](https://www.sciencedirect.com/science/article/pii/S0028393224002768) and earlier [multiview identity and view modeling](https://proceedings.neurips.cc/paper_files/paper/2014/hash/39945d578f616735572174bf5e8f155d-Abstract.html) make the broad concept prior art.

**Next falsifier.** In repeated sessions with measured yaw, compare L→F and F→R using matched absolute yaw, image quality and camera. Fit a population response to signed yaw and distance from frontal on other people. Predict the held-out direction with and without one personal reference from the corresponding side. Include shuffled people, same-view changes, a pooled mean over all available photos and a separate rig. A gain confined to predicting the order of known same-person images would still leave verification open.
