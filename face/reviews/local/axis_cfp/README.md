# CFP transfer of a fixed two-view axis score

**The full score lost 1.72 percentage points of profile TAR on MobileFaceNet at 19 false accepts per draw.** It corrected 76 genuine decisions and lost 230 against the normalized mean. At 199 false accepts it gained 0.15 points over the mean, but the simpler adjustment using only the two enrollment images' similarity did slightly better.

[Summary](summary.csv) · [Per-draw decisions and cutoffs](draws.csv) · [Implementation](../../../studies/axis_cfp.py) · [Earlier CFP protocol](../cfp/README.md)

## Scores and equal false-accept budgets

The two unit reference embeddings a and b come from one frontal photo and one profile. For a separate single-image probe q define M = q · unit(a + b), D = q · unit(a − b) and C = a · b. The coefficients came from the first MS1MV2 exploration and were held fixed for CFP. Squaring D makes the score invariant to swapping the reference order. The full rule discards the direction of the view change.

Each cell gives **TAR in percent at 199 / 19 false accepts per draw**. All methods received identical images. The last two controls score the closer endpoint and the closest point on the short spherical arc between endpoints.

| Score | MobileFaceNet profile | MobileFaceNet frontal | A0 profile | A0 frontal |
| --- | ---: | ---: | ---: | ---: |
| M | 94.90 / 88.68 | 99.57 / 99.04 | 3.77 / 1.28 | 9.09 / 2.81 |
| M + D² | 94.96 / 87.63 | 99.65 / 99.23 | 4.34 / 1.69 | 14.35 / 5.78 |
| M − 0.1 C | 95.09 / 88.65 | 99.65 / 99.18 | 3.80 / 1.31 | 9.59 / 2.81 |
| M + D² − 0.1 C | 95.04 / 86.96 | 99.74 / 99.30 | 4.22 / 1.66 | 13.49 / 5.36 |
| Best endpoint | 92.30 / 81.33 | 99.56 / 98.77 | 3.89 / 1.54 | 13.89 / 5.79 |
| Arc projection | 94.43 / 86.12 | 99.68 / 99.26 | 4.35 / 1.64 | 14.49 / 5.89 |

### What did adding the squared projection change?

| MobileFaceNet profiles | False accepts | Fixed | Lost | Draw wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| Full vs M | 199 | 56 | 43 | 13 / 2 / 5 |
| Full vs M − 0.1 C | 199 | 24 | 28 | 6 / 9 / 5 |
| Full vs M | 19 | 76 | 230 | 1 / 0 / 19 |
| Full vs M − 0.1 C | 19 | 45 | 196 | 0 / 1 / 19 |

At the tighter budget, removing the enrollment similarity adjustment still leaves M + D² below M on profiles. On frontal probes the full rule improves by 0.26 points over M and 0.11 over M − 0.1 C. The different pattern on the weaker DigiFace-trained A0 encoder limits generalization. MobileFaceNet profile rank one is 95.46% for M, 95.51% for M − 0.1 C and 94.98% for the full score.

## Checks and limits

- The [same 20 draws](../../../studies/local_cfp.py) reuse 447 eligible CFP components. Hold out a frontal and a profile photo before selecting references. Each probe type has 447 genuine and 199,362 impostor comparisons per draw. Exact test ROC budgets correspond to FAR 0.09982% and 0.00953%. These cutoffs use evaluation labels and serve as descriptive comparisons. Every draw met its exact budget.
- Separately fit cutoffs on the first five original folds (215 people) and test on the remaining five (232 people), then reverse. At the 0.01% target, MobileFaceNet profile TAR / achieved FAR are 88.96% / 0.0106% for M, 88.69% / 0.0117% for M − 0.1 C and 86.98% / 0.0120% for the full score. The smaller calibration groups allow only four or five false accepts. At 0.1% those results are 94.92% / 0.1008%, 95.04% / 0.1012% and 94.99% / 0.1029%.
- In both CSVs `full_vs_mean_c` reuses the full predictions and changes the comparator for paired counts. All other counts use M. These draws share people and photos. The task is an exploratory transfer check on an earlier custom panel, with unknown pretraining overlap. It cannot establish a reproducible gain across encoders.

Use the [private CFP embedding cache](../../../studies/pose_data.py) and a fresh output folder.

```sh
OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m face.studies.axis_cfp --output runs/face-local-v1/axis_cfp
python -m pytest -q face/tests/test_axis_cfp.py face/tests/test_local_cfp.py
```
