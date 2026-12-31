# Replay with two historical ArcFace encoders

**The dependence on gallery coverage persists.** For the same triple, switching which person's images are available reverses raw H3 in favor of the represented identity in 81.79% of crossovers for seed 42 and 81.71% for seed 44. These are pooled strict flips among 12,981 and 13,944 crossover triples. The original seed-43 value was 82.73%.

[Seed 42](seed42.csv) · [Seed 44](seed44.csv) · [Provenance](provenance.json) · [Original protocol](../../CONNECTIVITY.md)

| Seed | Score | Covered rank | Covered TAR / FAR | Half TAR / FAR | External TAR / FAR |
| --- | --- | ---: | ---: | ---: | ---: |
| 42 | Direct cosine | 51.16 | 86.35 / 0.1038 | 86.35 / 0.1038 | 86.35 / 0.1038 |
| 42 | Weighted centroid | 91.62 | 93.61 / 0.0891 | 46.63 / 0.1154 | 22.06 / 0.0790 |
| 42 | H3 | 83.36 | 86.23 / 0.0889 | 31.59 / 0.1060 | 5.17 / 0.0841 |
| 42 | Symmetric H3 | 93.01 | 94.28 / 0.0769 | 47.31 / 0.0858 | 6.97 / 0.0924 |
| 42 | Unit-diagonal H4 | 93.83 | 92.18 / 0.0853 | 51.24 / 0.1093 | 19.62 / 0.0900 |
| 44 | Direct cosine | 51.37 | 85.56 / 0.1059 | 85.56 / 0.1059 | 85.56 / 0.1059 |
| 44 | Weighted centroid | 91.88 | 93.76 / 0.0962 | 45.75 / 0.1116 | 23.79 / 0.0966 |
| 44 | H3 | 82.96 | 85.59 / 0.0908 | 31.40 / 0.1061 | 5.49 / 0.0922 |
| 44 | Symmetric H3 | 92.96 | 94.10 / 0.0883 | 47.28 / 0.0911 | 7.54 / 0.1092 |
| 44 | Unit-diagonal H4 | 93.90 | 92.24 / 0.0951 | 50.75 / 0.1107 | 20.09 / 0.1026 |

All entries are percentages. Each encoder selected its own near ties at absolute cosine gap below 0.005, yielding 25,716 and 27,478 triples respectively. Rank is the mean accuracy across 25 panels. TAR and achieved FAR use all ordered off-diagonal comparisons in the last 13 panels, with a separate cutoff for each score and gallery calibrated to 0.1% FAR on the first 12. The CSV `triples` column counts only crossovers. `centroid` in these files means the weighted centroid.

Unit-diagonal H4 beats the weighted centroid on covered ranking but trails it on covered TAR for both encoders. Symmetric H3 has the highest covered TAR among these five scores. Every reference-dependent option tested in the CSV loses substantial TAR with half or external coverage, even after recalibration.

## Scope and reproduction

This is a post-hoc check on the same 2,000 part 4 identities and part 3 donors. Ordered RGB digests match [the original extraction](../../reports/digiface/connectivity/metadata.json). Both 77-epoch A0 models were trained earlier on RTX 4090 with PyTorch 2.8. The original seed 43 came from the RTX 5070 positive-weighting study. Varying seed and training runtime together prevents estimating a seed effect. The same subjects recur across encoders and the close matches change, so these rows do not provide independent population replications or paired gains on identical triples.

From the repository root, with the original checkpoints and private data present, use a fresh output directory. The command keeps embeddings in memory and emits aggregate CSVs plus provenance. Published CSV digests use LF line endings.

```powershell
$env:OPENBLAS_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
$env:BLIS_NUM_THREADS = "2"
python -m face.studies.path_replication --output runs/face-review-v1/replay
```
