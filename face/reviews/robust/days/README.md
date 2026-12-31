# Two-view transfer across webcam days

**The full score did not reliably improve transfer.** MobileFaceNet (MBF) reached the ceiling with all four scores. On the weaker A0 encoder, the full score lost 20 genuine accepts against the mean when selecting near and far views. It gained 7.42 per draw on average with random enrollment photos from distinct early days. This reversal makes enrollment choice central to interpreting the result.

## What transferred

We applied the [frozen scoring rule](../../local/AXIS_PLAN.md) to [MPIIFaceGaze from Zhang et al., CVPRW 2017](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/its-written-all-over-your-face-full-face-appearance-based-gaze-estimation), a separate source from the score-development data. This study reuses the [earlier webcam panel](../../motion/days/README.md). Its webcam head angles are estimates. There is no controlled yaw rig, and cameras or lighting may recur across days.

For each of 15 people, use only earlier days to choose the smallest absolute angle, then the largest absolute angle on a different earlier day. Median magnitudes were 4.24° and 29.73°. Score the two selected endpoints on each of 207 later days as **414 separate probes**. The probe score takes no pose input. For unit enrollment vectors a and b and probe q, define M = q · unit(a + b), D = q · unit(a − b) and C = a · b.

All methods admitted 57 of 5,796 impostors, an observed FAR of 0.9834%. Accept strictly above the 58th highest impostor score separately for each method. This uses evaluation labels and describes the test ROC. The panel is too small for an informative 0.01% FAR estimate. TAR weights images equally. Rank-1 and the genuine score minus its strongest rival average probes within person first. Margins across different scoring rules depend on score scale.

| Score | MBF accepts | MBF margin | A0 accepts | A0 TAR | A0 rank-1 | A0 margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M | 414 | 0.55848 | 242 | 58.45% | 84.87% | 0.10271 |
| M − 0.1 C | 414 | 0.55923 | 245 | 59.18% | 85.56% | 0.10378 |
| M + D² | 414 | 0.56411 | 237 | 57.25% | 84.73% | 0.09844 |
| M + D² − 0.1 C | 414 | 0.56491 | 222 | 53.62% | 83.73% | 0.09787 |

MBF rank-1 was 100% throughout. Its full-minus-mean margin difference was +0.00644 [−0.00124, +0.01401]. A0 rank-1 changed by −1.15 percentage points [−4.76, +2.65] and margin by −0.00485 [−0.01434, +0.00402].

### Paired changes in A0 verification

| Against M | Genuine gains / losses | People up / tied / down | TAR change in points [95% interval] |
| --- | ---: | ---: | ---: |
| Scalar | 8 / 5 | 5 / 7 / 3 | +0.72 [−4.08, +5.00] |
| Squared projection | 9 / 14 | 5 / 4 / 6 | −1.21 [−10.05, +2.45] |
| Full | 7 / 27 | 3 / 5 / 7 | −4.83 [−12.38, +2.29] |

Full versus scalar gained 3 and lost 26, a difference of −5.56 points [−12.01, +1.02]. We used 2,000 paired percentile bootstrap draws of participants. TAR resamples each person's probes and template together, excludes self-copies from impostors, and refits each cutoff at the 1% budget per draw. Multiplicities can force rejection of boundary ties. Rank and margin intervals resample participant averages conditional on this fixed gallery. Fifteen participants limit precision.

### Why a shift can change pooled TAR

For one fixed template, C is constant. Subtracting 0.1 C from every probe score preserves all probe rankings and ties. We verified the ordering in every column of the fixed panel. A0 mean per-template AUC was 0.94743 for both M and M − 0.1 C, and 0.93892 for both M + D² and full. Different templates have different offsets. A single pooled cutoff therefore implies different effective cutoffs per template, and a probe may rank gallery entries differently.

### Sensitivity to enrollment

Repeat 100 times using two uniformly sampled distinct earlier days per person and a random endpoint on each day. Keep probes and the false-accept budget fixed. On A0, average TAR was 66.91% for M, 67.90% for scalar, 68.34% for squared projection and 68.70% for full. Full beat M in 68 draws, tied in 3 and lost in 29. Against scalar the counts were 60, 4 and 36. MBF full and M tied on genuine count in every draw. Reusing the same people and probes means these draws measure sensitivity to selection. They provide no independent replication.

[Aggregates and paired intervals](results.json) · [Implementation](../../../studies/axis_days.py) · [Synthetic checks](../../../tests/test_axis_days.py)

With the original private inputs from the [day study](../../local/days/README.md), run python -m face.studies.axis_days. Limit OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. The pinned MBF runs on CPU and A0 seed 43 epoch 77 runs on local CUDA. The script exports aggregate results only.
