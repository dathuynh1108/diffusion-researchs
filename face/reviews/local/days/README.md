# Can personalized yaw predict a face on a later day?

**Keep the mean.** On 414 individual probes, fitting a personal correction reduced genuine cosine for 11 of 15 participants with MobileFaceNet (MBF) and 12 of 15 with frozen ArcFace A0. A0 gained 0.48 percentage points of rank-1 accuracy, all from one participant. Substituting another person's correction scored slightly higher. This experiment gives little reason to train an encoder on these corrections.

## Individual photo results

Each probe uses the same estimated angle and detector confidence for every candidate. Cosine compares the observed embedding with the candidate's predicted embedding. Margin subtracts the strongest of the other 14 cosine scores. Rank-1 gives fractional credit for a tie. All metrics average probes within each person, then average the 15 people equally. MBF achieved 100% rank-1 throughout.

| Method | MBF cosine | MBF margin | A0 cosine | A0 margin | A0 rank-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early mean and validation winner | 0.79988 | 0.61252 | 0.70557 | 0.16501 | 94.94% |
| Gaussian yaw pooling, 10° | 0.79562 | 0.61026 | 0.69675 | 0.16041 | 93.16% |
| Shared response | 0.79755 | 0.61031 | 0.70307 | 0.16602 | 94.94% |
| Shared + personal | 0.79775 | 0.61129 | 0.70252 | 0.16548 | 95.41% |
| Matched donor | 0.79516 | 0.60858 | 0.70026 | 0.16543 | 95.78% |
| Random within-day reversals | 0.79632 | 0.60919 | 0.70168 | 0.16671 | 95.52% |
| Same pose features within day | 0.79770 | 0.61068 | 0.70359 | 0.16737 | 95.23% |
| Personal confidence only | 0.79783 | 0.61048 | 0.70382 | 0.16696 | 94.94% |

Personal minus validation winner, with conditional 95% intervals from 10,000 paired participant resamples, was −0.00213 [−0.00361, −0.00065] for MBF cosine and −0.00304 [−0.00469, −0.00131] for A0. Margin differences were −0.00123 [−0.00298, +0.00088] and +0.00047 [−0.00254, +0.00402]. These intervals hold fits and gallery fixed. Shared references and the small panel limit inference.

MBF beat the donor and shuffled pose controls on cosine. Yet replacing the personal pose features by their within-day averages changed its advantage to just +0.00005, with 7 wins and 8 losses. A0 personal lost 0.00106 against the same control. The apparent gains over mismatched corrections can arise because the mismatches add error.

## Single-day and pooled probes

For a supplied probe template, separately average and renormalize the observed embeddings and each candidate's predicted embeddings. No test template enters any fit. Entries show genuine cosine and rank-1.

| Probe | MBF mean | MBF personal | A0 mean | A0 personal |
| --- | ---: | ---: | ---: | ---: |
| First later day, two images | 0.86130 / 100% | 0.85982 / 100% | 0.81081 / 100% | 0.80819 / 100% |
| Each later day separately | 0.84537 / 100% | 0.84492 / 100% | 0.77268 / 97.78% | 0.77278 / 100% |
| All later days pooled | 0.93686 / 100% | 0.93636 / 100% | 0.91605 / 100% | 0.91572 / 100% |

One participant explains the A0 daily rank-1 difference. The 10° kernel, donor and same-pose control also scored 100% there. This near-ceiling gallery cannot support claims about low false-accept rates.

## Protocol and controls

We reused the [day split and alignment](../../motion/days/README.md) of [MPIIFaceGaze](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/its-written-all-over-your-face-full-face-appearance-based-gaze-estimation). Zhang et al., CVPRW 2017, provide estimated camera-relative head rotations. We used two images per person-day, 207 earlier days and 207 later days. Each person supplied 3–28 earlier days. This exploratory analysis reuses the earlier evaluation cohort. The days differ, but camera, environment and systematic pose errors may persist.

- Center features and unit embeddings separately within each candidate's earlier images. Features are signed angle divided by 20°, absolute angle divided by 20°, and detector confidence scaled by 0.1. Fit a shared multivariate ridge slope to the other 14 people's earlier images with equal total weight per person and penalty 0.25. The intercept is the candidate's own early mean. Add the candidate's personal ridge slope on the remaining residuals using a fixed penalty of 16 for the unaveraged sum of squared errors. Normalize predictions before scoring.
- The donor assignment minimizes total squared distance in log support, mean turn and turn standard deviation, with angles scaled by 20°. Each donor is used once and must differ from the candidate. Refit the donor deviation around the same shared slope. Additional controls keep the shared fit fixed and change only personal fitting. One seeded draw reverses pose labels independently by day. A second control assigns both images their day-average signed and absolute pose features, retaining confidence. This removes within-day pose variation without obtaining new same-view shots. A third fits confidence alone.
- Choose Gaussian pooling widths on the other 14 people's early data, holding out the last third of each early block, rounded down with a minimum of one day. Maximize mean genuine cosine over yaw widths of 5°, 10°, 20°, 40° or infinity and confidence widths of 0.05 or infinity. All 30 candidate and encoder combinations selected infinite widths. Later labels enter metrics and template grouping only.

## Reproduction

Run python -m face.studies.local_days with the [original private inputs](../../motion/days/README.md), SciPy and the pinned A0 seed 43 epoch 77 checkpoint. MBF uses CPU and A0 uses local CUDA. The [script](../../../studies/local_days.py) writes aggregates under runs/face-local-days. The [results](results.json) include paired differences, support, checksums and versions. No per-person scores, images or embeddings are included.
