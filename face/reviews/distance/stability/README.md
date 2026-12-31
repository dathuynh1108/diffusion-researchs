# Does a stable gallery ranking predict a correct match?

**Stability identified many diffusion-distance mistakes when both people had references. It also preserved systematic errors when coverage was asymmetric.** With all identities represented, uncorrected two-step diffusion distance made 17 errors among 334 stable decisions. Selecting the same number by absolute margin made 138 errors. Stability beat margin in each of ten panels. Even so, the simple weighted centroid made only 11 errors on **all 542 triples** in that gallery.

The sharpest failure occurred when the impostor alone had reference photos. Symmetric H3 kept the same ordering in 218 of 271 cases and still chose the impostor in **184 of those 218**. Removing views leaves each person's presence unchanged. A preference for whichever person is represented can persist through every removal.

## What changed and what stayed fixed

This exploratory study reuses the [part-5 CPU embeddings and panel protocol](../../../studies/routing_replication.py) of frozen ArcFace A0, seed 43, epoch 77. The ten panels have disjoint people. NumPy seed 5703 permutes the 1,600 people into ten groups of 160. In each panel the first 80 people contribute 12 endpoints each. The last 80 supply alternative gallery identities. Image order follows [the original four filename blocks](../../../studies/connectivity_data.py).

For each ordered genuine pair we take the nearest impostor by absolute cosine gap, requiring a gap below 0.005. We then sample one such triple uniformly for each eligible anchor identity using seed 5704. There were 542 eligible identities out of 800. Every method, gallery and deletion uses those same triples. Direct cosine chose the wrong candidate in 254/542 cases (46.9%). It remained unchanged under every deletion.

Each full gallery has 80 people and eight separate reference photos per person. **Covered** uses all 80 endpoint identities. **Half** keeps the first 40 and replaces the last 40 by their paired donors. **Complement** reverses these choices. **External** uses all 80 donors. The four leave-out runs each omit one different two-photo block from every gallery person, leaving 480 references. The retained views overlap between runs. Each run rebuilds the 30-neighbor graph with temperature 0.07 using all 960 endpoints.

We score the [weighted reference centroid](../../../studies/connectivity.py), geometric symmetrization of H3 and the [negative squared two-step diffusion distance](../../../studies/diffusion_distance.py) over **all** endpoint and reference states. The latter uses the recomputed stationary measure after density correction with exponent α equal to 0 or 1. Higher scores win.

- **Stable** keeps a strict ranking only if all four deletions preserve the full-gallery winner. **Margin** keeps the largest absolute full-gallery score gaps, matching the stable count separately for each panel, gallery and method. Equal margins break by sample order. Exchanging candidate roles leaves both selections unchanged.
- Error is the full-gallery ranking loss, counting a tie as half. There were no full-gallery ties. Each table pools counts across panels. Retention and error are percentages. Retention differs between methods, so compare selectors within each row.

## Stability versus confidence from a single margin

| Gallery | Score | All error | Retained | Stable error | Rejected error | Margin error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All four | Direct cosine | 46.9 | 100.0 | 46.9 | — | 46.9 |
| Covered | Centroid | 2.0 | 94.1 | 0.8 | 21.9 | 0.6 |
| Covered | Symmetric H3 | 2.8 | 93.0 | 1.2 | 23.7 | 1.0 |
| Covered | Distance α=0 | 34.7 | 61.6 | 5.1 | 82.2 | 41.3 |
| Covered | Distance α=1 | 19.6 | 75.6 | 4.9 | 65.2 | 12.9 |
| Half | Centroid | 34.5 | 78.0 | 27.7 | 58.8 | 29.3 |
| Half | Symmetric H3 | 35.8 | 82.8 | 31.6 | 55.9 | 33.6 |
| Half | Distance α=0 | 43.4 | 58.5 | 24.9 | 69.3 | 43.5 |
| Half | Distance α=1 | 34.3 | 70.1 | 25.0 | 56.2 | 30.8 |
| Complement | Centroid | 30.1 | 75.5 | 23.0 | 51.9 | 23.5 |
| Complement | Symmetric H3 | 34.9 | 82.7 | 30.8 | 54.3 | 32.6 |
| Complement | Distance α=0 | 41.3 | 60.3 | 23.9 | 67.9 | 41.6 |
| Complement | Distance α=1 | 32.3 | 69.9 | 20.8 | 58.9 | 27.7 |
| External | Centroid | 41.5 | 75.1 | 40.0 | 45.9 | 40.3 |
| External | Symmetric H3 | 50.2 | 60.5 | 45.1 | 57.9 | 48.5 |
| External | Distance α=0 | 45.8 | 57.2 | 40.6 | 52.6 | 41.3 |
| External | Distance α=1 | 45.0 | 55.7 | 39.1 | 52.5 | 44.7 |

## Which person has support?

We grouped the two complementary half-gallery results by true coverage **after** selection. Each cell gives errors / stable decisions, out of 271 original comparisons per column. The genuine-only and impostor-only columns use the same triples in opposite gallery conditions. Other people's support changes too. The two columns therefore describe a joint gallery change. Margin and stability budgets are matched before subgrouping and can differ inside a column.

| Score | Both | Genuine only | Impostor only | Neither |
| --- | ---: | ---: | ---: | ---: |
| Direct cosine | 127 / 271 | 127 / 271 | 127 / 271 | 127 / 271 |
| Centroid | 2 / 258 | 15 / 205 | 114 / 184 | 80 / 185 |
| Symmetric H3 | 3 / 258 | 5 / 247 | 184 / 218 | 88 / 174 |
| Distance α=0 | 8 / 159 | 40 / 152 | 41 / 176 | 68 / 157 |
| Distance α=1 | 17 / 196 | 90 / 169 | 2 / 254 | 65 / 140 |

The α=1 distance shows the opposite asymmetry to H3. Stable decisions were wrong 0.8% of the time with impostor-only support but 53.3% with genuine-only support. For α=0 the corresponding rates were 23.3% and 26.3%. These results motivate varying **who is present** before using stability to select a teacher. Training gains, calibrated confidence and low-FAR verification all remain untested here. The same sampled triples recur across galleries, so the ten panels are the natural replication units.

## Reproduce

[Scorer](../../../studies/distance_stability.py) · [Synthetic tests](../../../tests/test_distance_stability.py) · [Pooled counts and rates](summary.csv) · [Panel counts](panels.csv)

From the repository root with the private CPU cache and a fresh output directory, run the following in PowerShell.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m face.studies.distance_stability --output runs/face-review-v1/stability-replay
```

The loader verifies the frozen features and the existing calibration file. This ranking study uses no thresholds from the file. CSV rates are fractions and blank rates have zero denominator. Only counts and rates are saved. A separate check on panel 1 reproduced the signs of every full-gallery margin in all four conditions using dense scores.
