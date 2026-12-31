# How much can an unchanged cosine gain from the E5 ROC rule?

**Changing the cosine threshold alone matches the four extra directed true accepts reported for gated symmetric H2 and H3 with unrelated DigiFace references.** Its effect on the larger full-coverage results is small. The comparison below uses exactly the same cosine scores twice.

## Paired replay

We recomputed cosine in float64 from the original frozen A0 caches. For every panel we kept the original endpoint order, gallery, second-reference gate and domain-specific cosine cutoff. The direct counts, number of passing images and eligible pair counts agreed with the archived [DigiFace panels](../../distance/grid/panels.csv) and [MS1MV2 panels](../../distance/real/panels.csv) for all 160 panel and gallery combinations.

E5 keeps the calibrated threshold for direct cosine. For an alternative method, its [matched ROC calculation](../../../studies/distance_study.py#L98-L132) accepts scores strictly above the first excluded impostor score for that panel. The two cutoffs can differ even when the alternative is an exact copy of cosine. Genuine scores in the gap can change from rejected to accepted while every impostor decision stays the same. In gated mode only pairs passing the gate at both ends enter this calculation. All other decisions keep the direct cutoff. With no eligible impostors the original decisions stand.

Each entry gives **extra directed true accepts / TAR gain in percentage points** relative to the original direct cutoff. Every row uses 105,600 genuine and 9,100,800 impostor comparisons. The unchanged false-accept totals are 9,336 for DigiFace and 10,192 for MS1MV2. The raw result repeats because the gallery affects only routing in this control.

| Source | Gallery | Raw cosine copy | Gated cosine copy |
| --- | --- | ---: | ---: |
| DigiFace | Covered | 6 / 0.0057 | 6 / 0.0057 |
| DigiFace | Half | 6 / 0.0057 | 24 / 0.0227 |
| DigiFace | Opposite | 6 / 0.0057 | 18 / 0.0170 |
| DigiFace | External | 6 / 0.0057 | 4 / 0.0038 |
| MS1MV2 | Covered | 4 / 0.0038 | 0 / 0 |
| MS1MV2 | Half | 4 / 0.0038 | 2 / 0.0019 |
| MS1MV2 | Opposite | 4 / 0.0038 | 0 / 0 |
| MS1MV2 | External | 4 / 0.0038 | 0 / 0 |

## Interpreting small differences

- Against the gated cosine copy, symmetric H2 gains **3,918 and 1,928** directed true accepts on DigiFace Covered and Half. The [original comparison](../../distance/grid/summary.csv) against fixed cosine gave 3,924 and 1,952. On External, H2 and symmetric H3 each tie the copy in aggregate. Equal counts can hide different decisions.
- On [MS1MV2](../../distance/real/summary.csv), the gated H2 gains of 74 and 40 become **74 and 38**. Only 1,380 and 674 genuine comparisons were eligible. With the frozen cutoffs H2 instead lost 40 and 32 directed true accepts while also accepting fewer impostors.
- Pairwise differences between two alternatives evaluated under the same ROC convention remain unchanged. For example, symmetric H3 minus symmetric H2 remains +122 and +52 on DigiFace Covered and Half, and −80 and −30 on MS1MV2. These counts alone cannot attribute a gain to pose.

This control measures empirical threshold headroom using evaluation labels. It gives no deployable cutoff or uncertainty bound. Both directions of each symmetric pair contribute, and many pairs share an image or person. Keep fixed-cutoff results separate from matched ROC comparisons.

[Panel counts](panels.csv) · [All galleries](summary.csv) · [Implementation](../../../studies/pose_headroom.py) · [Tests](../../../tests/test_pose_headroom.py)

To reproduce from the repository root with both private caches, run `python -m face.studies.pose_headroom --output runs/pose-headroom-replay` with a fresh output path. Only aggregate counts and rates are written.
