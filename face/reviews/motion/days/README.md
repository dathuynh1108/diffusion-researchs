# Can an earlier head turn predict a later one?

A person's pooled changes correctly ordered later photos on **56.81%** of days, averaged equally over 15 people. Individual references from the other 14 people averaged **49.69%**. The normalized mean of those 14 references scored **46.54%**. The person's own reference beat this shared one for 8 people, tied for 3 and lost for 4. This is weak evidence of repeatable direction. The plain mean already identified everyone.

## What was measured

[Zhang et al., MPIIFaceGaze, CVPRW 2017](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/its-written-all-over-your-face-full-face-appearance-based-gaze-estimation) provides original webcam images and estimated head rotations. For each day with at least ten frames, take the second lowest and second highest horizontal angles and require a gap of at least 10°. Use rotation fields 16–18 as an OpenCV Rodrigues vector. Define turn as minus atan2 of the x and z components of the third rotation column. A global reversal leaves the comparisons unchanged. This is a camera-relative estimate distinct from gaze.

- Of 37,667 annotations in 519 person-days, 492 days met the frame count and 424 met the pose rule. One raw estimate exceeded 90° in magnitude. Selected endpoints stayed within ±42.80°, far from wraparound. The 10th, 50th and 90th percentiles of the gap were 12.41°, 27.92° and 51.87°.
- All 848 selected frames had distinct decoded pixels, SCRFD confidence at least 0.5 and both eye locations within 0.4 interocular distances of annotated eye centers. Nose displacement agreed with estimated turn order on only 326/424 days (76.9%). Keep disagreements.
- Sort eligible days numerically within person. Drop the middle day for odd counts, yielding 207 earlier and 207 later days. For aligned unit MobileFaceNet vectors in increasing turn order, normalize the sum and the high-minus-low difference separately. Average each representation across days in its block and normalize again.
- For the orientation test above, take the sign of the dot product between a reference from the earlier block and each later day's normalized difference. Positive earns one, zero earns half. Average days within each person first. Other-person scores average over the 14 separate comparisons. The shared reference weights the other 14 people equally.

## Closed-set identification

Rank-1 searches in both directions use the same photos for every method. Shares reflect 30 dependent searches against 15 candidates. Tied winners divide credit.

| Score | Pooled blocks | First vs last eligible day | One random day per block |
| --- | ---: | ---: | ---: |
| Mean M | 100% | 100% | 100% |
| Signed change D | 43.33% | 13.33% | 19.97% |
| Higher detector confidence first | 36.67% | 6.67% | 17.94% |
| Independent random reversal per day | 17.13% | 10.83% | 16.82% |
| M + 0.1 D | 100% | 100% | 100% |

The last column averages 512 draws. Random reversals also use 512 draws for each fixed design. These preserve the image pairs and any information retained in the direction up to sign. Taking the absolute value of the final pooled D score gave **46.67%**. That comparison still uses daily pose ordering before pooling. The 5th–95th percentile range of signed rank-1 across single-day draws was 6.67–36.67%. Repeated draws describe day sensitivity and do not increase the participant count.

**Limit.** The same camera, background, lighting habits or systematic pose errors can recur across days for one person. Two images from a day need not describe a continuous movement. This small exploratory test cannot establish incremental verification value, separate camera from identity, or estimate a low false-accept rate.

## Reproduction

For noncommercial scientific use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), place the [original archive](https://datasets.d2.mpi-inf.mpg.de/MPIIGaze/MPIIFaceGaze.zip) and the existing research-only buffalo_sc.zip in data/face-pose. Run python -m face.studies.motion_days from the repository root with PyTorch, NumPy, OpenCV and ONNX Runtime on CPU. See [the script](../../../studies/motion_days.py) for seed and checksums, and [aggregate results](results.json) for versions and metrics. Images, labels and individual features stay private.
