# Can subtracting a poor prediction increase identification?

**Yes for MobileFaceNet on this sample.** Rank one rose from 19.90% for measured differences to 34.35% after subtracting the ridge prediction. Reassigning the training targets to different people gave 34.14% on average. Even independent random directions became easier to match after subtraction. The increase in residual identification is therefore insufficient evidence for an individual response to pose.

## Prediction and identification measure different quantities

We reused the [signed-offset protocol](../PLAN.md), both frozen encoders and the same private MS1MV2 cache. All 500 fitting and 1,000 test labels passed the selection rule. We skipped the 500 calibration labels. Each side independently selects two photos from its eight views by the signed nose offset. For their normalized embeddings $x,y$, the input center is $m=\mathrm{unit}(x+y)$ and the observed direction is $d=\mathrm{unit}(y-x)$. The [ridge map](../../../studies/motion_templates.py) predicts $p$ from the center, the two offsets, the two detector confidences and the endpoint distance. Its penalty remains 1. This estimates a direction from the same template. It does not predict a future image.

On the 2,000 held-out sides, error is the mean of $\|d-p\|^2$ before normalizing the prediction. Zero predicts a vector of zeros and has error 1 by construction. Constant predicts the fitting set's mean direction. Cosine compares $d$ with $\mathrm{unit}(p)$ on each side. Prediction rank matches predictions across sides. Residual rank matches $\mathrm{unit}(d-p)$ across sides. Both ranks average the two search directions over 1,000 candidates and give reciprocal credit for ties.

| Encoder | Predictor | Error | Cosine to observed direction | Prediction rank one | Residual rank one |
| --- | --- | ---: | ---: | ---: | ---: |
| MobileFaceNet | Zero | 1.0000 | undefined | undefined | 19.90% |
| MobileFaceNet | Constant | 1.0005 | 0.0134 | 0.10% | 19.75% |
| MobileFaceNet | Ridge | 1.1753 | 0.0051 | 98.40% | 34.35% |
| MobileFaceNet | Shuffled ridge | 1.1763 | 0.0013 | 98.48% | 34.14% |
| DigiFace A0 | Zero | 1.0000 | undefined | undefined | 3.55% |
| DigiFace A0 | Constant | 0.9972 | 0.0546 | 0.10% | 3.55% |
| DigiFace A0 | Ridge | 1.0408 | 0.0772 | 11.60% | 3.55% |
| DigiFace A0 | Shuffled ridge | 1.0684 | 0.0137 | 11.23% | 3.75% |

For each of 20 draws we reassigned the two fitting targets together to a different fitting label, preserving both predictors' inputs and the marginal target distribution. The observed MobileFaceNet residual rank with shuffled targets ranged from 33.00% to 35.25%. These draws vary the assignment on one fixed cohort. Their range is descriptive. A0 shows some predictive alignment relative to shuffled targets, but the unscaled ridge output still incurs greater squared error than the constant.

## Break the connection between test directions

Each row below uses the same nominal test identities and candidate roster. The last two columns use the same shuffled training targets. The last column additionally replaces side B's center with another person's center, leaving all five original covariates and the evaluated directions fixed. This deliberately breaks the consistency between the center and the covariates to test the input channel.

| Encoder | Test directions | Direction rank one | Residual rank one | Residual rank one after replacing center B |
| --- | --- | ---: | ---: | ---: |
| MobileFaceNet | Observed | 19.900% | 34.143% | 15.983% |
| MobileFaceNet | Unrelated donors | 0.065% | 4.425% | 0.065% |
| MobileFaceNet | Independent tangent noise | 0.133% | 13.378% | 0.085% |
| DigiFace A0 | Observed | 3.550% | 3.748% | 2.948% |
| DigiFace A0 | Unrelated donors | 0.118% | 0.188% | 0.115% |
| DigiFace A0 | Independent tangent noise | 0.120% | 0.338% | 0.105% |

- **Unrelated donors.** Each side takes an observed direction from a different test person. The two direction donors, the center donor and the original person are all distinct in each row. Each permutation uses all people once. A donor's corresponding direction can occur at an off-diagonal position.
- **Independent tangent noise.** Draw independent Gaussian vectors, project each perpendicular to its original center and normalize. Real unit-vector differences satisfy $(y-x)^\top(x+y)=0$ identically. This control retains that constraint with no common direction drawn for a person. The planes themselves depend on the centers.

Before residual normalization the numerator is

$$
(d_A-p_A)^\top(d_B-p_B)
=d_A^\top d_B-d_A^\top p_B-p_A^\top d_B+p_A^\top p_B.
$$

The final term rewards similar predictions on the two sides even if they predict the observed directions poorly. A common fitted map can carry identity information from the static centers. This mechanism uses held-out inputs without sharing test labels with the fit. The controls leave open how much real pose information the measured directions contain. They do not establish improved verification, independent sessions or physically measured yaw.

[Summary](summary.csv) · [All draws](draws.csv) · [Code](../../../studies/motion_null.py) · [Tests](../../../tests/test_motion_null.py)

## Replay

Use the original private cache from the repository root. The output path must have no existing result CSVs. Each draw seeds NumPy with the pair (62731, draw index), starting at 1.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
python -m face.studies.motion_null --output runs/face-motion-v1/null_control
~~~
