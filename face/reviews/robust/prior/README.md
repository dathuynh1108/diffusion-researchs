# Two established scoring rules on the same two photographs

**Secondary comparison.** These controls were added outside the [primary audit plan](../PLAN.md). No threshold or score parameter was chosen by searching the audit results. All methods use the same frozen MobileFaceNet embeddings, two enrollment photographs and eight separate single-image probes per nominal MS1MV2 label. The primary replication and its multiplicity rule remain separate.

## Verification

Across 4,000 nominal labels, each method faced 32,000 genuine probes and 127,968,000 impostor comparisons. The matched budget was 12,796 false accepts.

| Score | Matched true accepts | Matched TAR | Change vs mean | Transferred true accepts | Transferred false accepts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean | 31,220 | 97.563% | 0 | 31,207 | 12,198 |
| PSDA | 31,249 | 97.653% | +29 | 31,243 | 12,411 |
| Nearest feature line | 31,267 | 97.709% | +47 | 31,267 | 12,752 |
| Spread | 31,273 | 97.728% | +53 | 31,269 | 12,618 |
| Full | 31,299 | 97.809% | +79 | 31,299 | 12,711 |

**Both established rules improved the point estimate over the mean.** At the matched budget, the full score accepted 32 more genuine probes than the feature line and 50 more than PSDA. The line corrected 142 mean failures but introduced 95 new ones. Spread corrected 80 and introduced 27. Similar totals can conceal different mistakes. With transferred thresholds the full score accepted 92 more genuine probes than the mean while allowing 513 more false accepts.

TAR denotes the fraction of genuine probes accepted. The matched columns use the same pooled budget at FAR 0.0001, accepting strictly above the first excluded impostor for each score. The transfer columns use thresholds set on the original second panel of 2,000 labels. Counts there reflect differences in both TAR and achieved FAR. [Detailed counts and thresholds](decisions.csv) include fixes and regressions against mean pooling under each rule.

## Exploratory paired differences

We chose these three comparisons **after seeing the counts above**. Positive changes favor the first method. Intervals are pointwise 95% percentile intervals without adjustment for selection or multiple comparisons. Values are percentage points of TAR.

| Comparison | Matched fixes / regressions | Matched change [95% interval] | Transferred change [95% interval] |
| --- | ---: | ---: | ---: |
| Full minus line | 72 / 40 | +0.100 [0.034, 0.181] | +0.100 [0.022, 0.197] |
| Full minus PSDA | 76 / 26 | +0.156 [0.0875, 0.234] | +0.175 [0.097, 0.256] |
| Spread minus line | 70 / 64 | +0.019 [−0.059, 0.097] | +0.006 [−0.078, 0.116] |

Both matched full-score intervals lie above zero on this draw. Spread and line remain unresolved. All three transferred FAR differences have intervals containing zero, which does not establish equivalent FAR. The [paired output](paired.csv) reports differences in fractions. We resampled labels 2,000 times with seed 317, keeping a label's enrollment and all eight probes together across methods. Each draw resampled calibration and audit independently and recomputed cutoffs on the corresponding sample. The first-panel concentration remained fixed.

## Geometry and assumptions

Within the first eight photos, enroll the minimum and maximum absolute nose offset among valid detections, requiring two distinct magnitudes. Include every probe in the second eight regardless of landmarks. For unit enrollment features $a,b$ and probe $q$, let $C=a^\top b$, $M=q^\top\mathrm{unit}(a+b)$, $D=q^\top\mathrm{unit}(a-b)$ and $R=\sqrt{(1+C)/2}$. The [three existing rules](../GEOMETRY.md) use $M$, $M-0.1C$ and $M-0.1C+D^2$.

[Li and Lu (1999)](https://www.dsp.utoronto.ca/juwei/Publication/IEEE_NN.pdf) score face classes by distance to feature lines. With two photos the nearest feature line is just the affine line through the endpoints. We use the negative squared distance $2RM+D^2-R^2-1$, allowing the closest point beyond either endpoint. This applies the geometric rule to modern frozen embeddings.

[Brümmer et al. (2022), equations 3, 5 and 14](https://www.fit.vut.cz/research/group/speech/public/publi/2022/brummer_interspeech2022_probabilistic.pdf#page=3) derived probabilistic spherical discriminant analysis (PSDA) for speaker embeddings. We use the uniform latent direction variant with one fixed within-person concentration $\kappa$. If observations are conditionally independent von Mises–Fisher draws, $\mathrm{E}[C]=(I_{\nu+1}(\kappa)/I_\nu(\kappa))^2$, with $\nu=255$ for dimension 512. Matching the first 2,000 labels' mean enrollment cosine 0.463428 gives $\kappa=648.77656$. The deliberately selected endpoints may violate the common-distribution assumption. This is a moment estimate for one simplified PSDA model, with no EM training.

Define $F(x)=\log C_\nu(0)-\log C_\nu(x)$ using the paper's normalizer. The same-person log likelihood ratio is

$$
F(\kappa\sqrt{1+4R^2+4RM})-F(2\kappa R)-F(\kappa).
$$

PSDA only needs the mean direction and the scalar C. Its ranking within a fixed enrollment template is monotone in M. The line and full scores also use the direction contrasting the photographs. A higher pooled TAR can reflect reallocating errors among templates.

## Reproduction

The [CPU scorer](../../../studies/axis_prior.py) evaluates the log normalizer and derivative via a positive series, then interpolates with cubic Hermite polynomials spaced 0.5 apart. The maximum absolute error against the series at 513 checkpoints was $6.68 \times 10^{-12}$. [Tests](../../../tests/test_axis_prior.py) compare the interpolant to SciPy's scaled Bessel function and the line score to direct Euclidean projection. [Metadata](metadata.json) records cache hashes, concentration and counts. SciPy is needed only for the independent reference test.

With the original fit, calibration and audit caches available, run from the repository root into a new directory.

~~~powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m face.studies.axis_prior --output runs/face-local-v1/prior-replay
python -m pytest face/tests/test_axis_prior.py -q
~~~
