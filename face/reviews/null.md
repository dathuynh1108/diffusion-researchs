# Can repeated views alone create the coverage effect?

**Yes, in this simulation.** Three-hop accuracy rose from 50.23% to 96.44% when the reference gallery switched from unrelated identities to additional samples from each endpoint identity. The simulator contains no pose, glasses, lighting, camera, appearance groups or structured nuisance variables. This counterexample limits what the [DigiFace result](../reports/digiface/connectivity/README.md) can establish about appearance.

## Design

Use independent standard Gaussian vectors in 64 dimensions, with one prototype per identity and independent noise per view. Normalize each generated vector to unit length.

```text
z[i,j] = normalize(sqrt(rho) * prototype[i] + sqrt(1-rho) * noise[i,j])
```

Before normalization, two views of the same identity have coordinate correlation ρ. At ρ = 0 the assigned identity has no information. At ρ = 0.45 the prototype is the only source of dependence. This is a synthetic example with deliberately overlapping score distributions. Its parameters were chosen for illustration and were never fitted to DigiFace.

Apply the [E1/E2 protocol](../CONNECTIVITY.md) to 25 independent panels per setting. Each panel has 80 identities with 12 query and eight reference views each, plus 80 external identities. Seeds 7103–7127 reuse the same underlying Gaussian draws across settings. Use the same Nearest rule, graph weights, 30 neighbors, tie handling and panel means as the original study. The two half galleries exchange 40 covered identities while sharing the same 40 external donors. For the crossover, keep only triples where the genuine and impostor identities belong to opposite halves. This also switches the anchor's coverage.

## Matched ranking and crossover

Nearest retained 261,550 of 264,000 ordered positives under pure noise and 48,035 with identity signal. Crossover retained 132,261 and 24,425 triples respectively. All columns are percentages. Follow counts strict choices of the represented candidate under both gallery assignments, pooled across crossover triples.

| ρ | Score | Covered | External | Genuine only | Impostor only | Follow |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Cosine | 50.062 | 50.062 | 50.169 | 50.169 | 0.000 |
| 0 | Weighted centroid | 50.062 | 50.245 | 50.135 | 50.113 | 17.789 |
| 0 | H2 | 49.869 | 50.227 | 49.911 | 49.990 | 12.936 |
| 0 | H3 | 50.170 | 50.221 | 50.123 | 50.102 | 19.155 |
| 0 | H3 transpose | 50.194 | 50.125 | 49.989 | 50.018 | 19.551 |
| 0.45 | Cosine | 52.085 | 52.085 | 51.951 | 51.951 | 0.000 |
| 0.45 | Weighted centroid | 99.446 | 49.771 | 98.633 | 45.723 | 53.507 |
| 0.45 | H2 | 96.638 | 50.028 | 99.289 | 19.750 | 79.521 |
| 0.45 | H3 | 96.436 | 50.226 | 99.675 | 14.132 | 85.544 |
| 0.45 | H3 transpose | 99.617 | 50.277 | 99.122 | 51.171 | 48.389 |

Three observations matter for interpretation.

- **Selection.** Even with a cosine gap below 0.005, direct cosine won 52.085% with identity signal. Use its measured value. Nearest selected a different fraction of samples in each setting, so compare methods within a setting.
- **Coverage.** Pure noise produced an H3 covered-minus-external difference of −0.05 percentage points (paired panel standard error 0.12). With identity alone this difference was +46.21 points (SE 0.29). Simple averaging also produced a large gain. There is no need to posit a specific appearance factor to produce these effects.
- **Direction.** Detailed balance makes the transposed score equivalent for ranking to dividing H3 by candidate weighted degree. This raised impostor-only accuracy from 14.13% to 51.17% with identity signal. A large genuine-only advantage remained. Degree normalization can reduce the preference for covered impostors while leaving dependence on extra views intact. A nonzero Follow rate occurs even under pure noise because changing references can flip a decision in either direction.

## Unfiltered verification

Use the first 12 panels for separate threshold calibration at FAR 0.1% and the last 13 panels for evaluation. The table shows TAR and actual FAR as percentages for ρ = 0.45. With pure noise all reported TARs lay between 0.0918% and 0.1049%.

| Score | Covered TAR | Covered FAR | External TAR | External FAR |
| --- | ---: | ---: | ---: | ---: |
| Cosine | 75.8392 | 0.1030 | 75.8392 | 0.1030 |
| Weighted centroid | 99.4391 | 0.1069 | 9.1273 | 0.1010 |
| H2 | 92.1875 | 0.1101 | 4.4923 | 0.0983 |
| H3 | 90.2309 | 0.1134 | 1.4095 | 0.0969 |

External H3 and cosine were within two points on matched ranking, yet their unfiltered TARs differed by over 74 points. Matching selects a difficult subset and asks for an ordering. Verification also depends on where genuine scores fall relative to the global impostor tail. This example reproduces coverage dependence and a separation between metrics. It does **not** reproduce a strong external ranking advantage or explain the cause of real embedding errors.

## Reproduction

Run from the repository root in the face environment. The [script](../studies/connectivity_null.py) uses NumPy and existing evaluation code on CPU, with no images or checkpoints. The reported run used NumPy 2.5.3.

```bash
python -m face.studies.connectivity_null
python -m pytest -q face/tests/test_connectivity_null.py
```
