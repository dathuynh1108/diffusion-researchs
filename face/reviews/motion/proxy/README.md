# Does signed nose displacement order aligned face crops?

**The proxy orders controlled turns well, including after alignment.** On Pointing’04, it put 357 of 360 adjacent steps in the expected order. The sign of the proxy follows image coordinates, which run opposite to the dataset’s nominal pan. CFP provided an important failure check. All 75 missing estimates came from profile images.

## Controlled turns

| Sequence | Usable images | Mean within-series Spearman ρ | Median ρ | Correct side | Correct adjacent order |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pointing’04, series 1 | 195 / 195 | −0.9993 | −1.00 | 179 / 180 | 178 / 180 |
| Pointing’04, series 2 | 195 / 195 | −0.9989 | −1.00 | 180 / 180 | 179 / 180 |
| FEI, views 1–10 | 2,000 / 2,000 | +0.9986 | +1.00 | 1,987 / 2,000 | 1,777 / 1,800 |

Each correlation uses a single person’s accepted images from one series with tied values assigned midranks. Pointing’04 contributes two series from each of 15 people at nominal zero tilt and 13 pan angles. We compared the raw proxy with signed pan for ρ. For side and adjacent-step counts, we oriented the sign after inspecting the sequence. The sign check excludes the zero-pan views. Median absolute displacement at −30° and +30° was 0.235 and 0.210, compared with 0.028 at zero. Individual ranges overlap.

FEI contributes one ten-image sequence from each of 200 people. For the side comparison we used views 1–5 versus 6–10, with a midpoint of 5.5. This ordering was informed by earlier landmark analysis, so agreement here measures consistency after cropping. FEI indices do not provide calibrated yaw angles. See [series results](series.csv) and [per-view distributions](detection.csv).

## CFP frontal versus profile roles

The [CFP protocol](../../manifold/PLAN.md) identifies broad roles. Each unique crop contributes once across both pair files. The first endpoint of frontal-profile pairs and both endpoints of frontal-frontal pairs form the frontal group. The second endpoint of frontal-profile pairs forms the profile group. These roles do not specify a signed angle.

| Role | Usable | Median absolute offset | 10th–90th percentile | Absolute offset ≥ 0.20 |
| --- | ---: | ---: | ---: | ---: |
| Frontal | 4,916 / 4,916 | 0.027 | 0.005–0.067 | 0 / 4,916 |
| Profile | 1,886 / 1,961 | 0.698 | 0.426–1.331 | 1,882 / 1,886 |

Among usable images, the chance that a profile had larger absolute displacement than a frontal crop was 0.999964, counting ties as half. Including missing estimates as missed profiles reduces the fraction detected at 0.20 to 1,882 / 1,961 (95.97%). [Threshold comparisons](separation.csv) are descriptive. Excellent separation between these two broad roles cannot validate intermediate angles or generalization to uncontrolled photos.

**The 0.05 margin in the [motion plan](../PLAN.md) supports a side-ordering check.** Requiring that magnitude leaves 352 of 360 nonfrontal Pointing’04 views and 1,880 of 2,000 FEI rotation views. Every retained sign agrees with the oriented sequence. However, 1,089 of 4,916 CFP frontal crops also pass (22.15%). Two images on opposite sides of that margin can both be near-frontal.

## Measurement and limits

The [motion pipeline](../../../studies/motion_data.py) centers the exact 112×112 RGB crop on a black 160×160 canvas. SCRFD 500M returns landmarks for its highest-scoring detection. We require confidence ≥0.5, finite landmarks and eye separation ≥1 pixel. The proxy is horizontal nose displacement from the eye midpoint divided by Euclidean eye separation. Positive values point toward image right. Failed detections have no measured displacement. A small estimated eye separation can inflate the ratio in profiles.

Pointing’04 and FEI use the same detector during initial five-point alignment and crop measurement. Systematic alignment errors can carry through both steps. The [original box audit](../../manifold/detection/README.md) documents poorer overlap at large pans. The [FEI replay](../../manifold/FEI_PLAN.md) checked the original scores against the frozen extraction. CFP used the existing aligned crops without new alignment. These observations support ordinal selection. They cannot establish landmark accuracy, infer physical angles in a new dataset or demonstrate an improvement in identity verification.

The Pointing’04 source is N. Gourier, D. Hall and J. L. Crowley, [Estimating Face Orientation from Robust Detection of Salient Facial Features](http://crowley-coutaz.fr/jlc/papers/Pointing04-Gourier.pdf), Pointing 2004. The [FEI Face Database](https://fei.edu.br/~cet/facedatabase.html) is used for research.

Run `python -m face.studies.motion_proxy --output runs/face-motion-v1/proxy_check` with the previous private inputs and a fresh output path. The [analysis](../../../studies/motion_proxy.py) uses two CPU workers, verifies crop order and keeps per-image CFP scores in the ignored local run directory. [Synthetic tests](../../../tests/test_motion_proxy.py)
