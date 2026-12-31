# Does the choice of random enrollment pair matter?

**The answer depends on the probe.** When the probe had the largest absolute detected offset, selecting the widest available enrollment span gave MobileFaceNet a mean of 8.4 extra true accepts per 3,999 labels over 20 random pairs per label. The difference was −8.3 with the first valid probe and −22.3 with the most frontal probe. These probes can overlap.

## Matched test budgets

At nominal FAR 0.01%, every rule accepted exactly 1,598 of 15,988,002 impostor comparisons. Each entry below compares the widest available span in A against a control. A gain fixes a control miss. A harm loses a control hit. Counts are means over draws, except for the single fixed first pair. The final column counts positive, tied and negative net outcomes in that order.

| Encoder and probe | Enrollment control | Gains | Harms | Net | Net range | + / = / − |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MobileFaceNet, most turned | First two | 66 | 59 | +7 | +7 | 1 / 0 / 0 |
| MobileFaceNet, most turned | Random two | 68.35 | 59.95 | +8.40 | −5 to +18 | 17 / 0 / 3 |
| MobileFaceNet, most turned | Span from four | 48.10 | 43.95 | +4.15 | −9 to +19 | 12 / 1 / 7 |
| MobileFaceNet, most turned | Confidence-matched pair | 49.05 | 45.50 | +3.55 | −5 to +14 | 13 / 1 / 6 |
| MobileFaceNet, first valid | Random two | 40.95 | 49.25 | −8.30 | −22 to +3 | 2 / 0 / 18 |
| MobileFaceNet, most frontal | Random two | 37.80 | 60.10 | −22.30 | −39 to −8 | 0 / 0 / 20 |
| DigiFace A0, most turned | Random two | 80.55 | 48.60 | +31.95 | +19 to +45 | 20 / 0 / 0 |

For turned probes at the looser 0.1% budget of 15,988 false accepts, the full span beat random enrollment in 20 of 20 draws for both encoders. Mean net gains were 10.6 for MobileFaceNet and 27.65 for A0. For the first and most frontal probes on MobileFaceNet the means were −0.3 and −2.2. The A0 result at the stricter budget starts from only 77.05 mean true accepts versus 109 with the full span. Its gain need not transfer to a stronger model.

For MobileFaceNet rank one, the full span gained an average 2.15 hits over random enrollment for turned probes and lost 4.55 and 13.45 for the first and most frontal probes. [All draws](draws.csv) include raw counts and each first excluded impostor score. [Summary](summary.csv) groups the comparisons by model, probe, control and FAR.

## Procedure and limits

- Use the [fixed test panel and eligibility rules](../PLAN.md). One of 4,000 labels failed eligibility. Enrollment uses offsets from the first eight candidates only. Probe selection uses the other eight independently. The names refer to the signed nose-offset proxy.
- For each of 20 draws, independently permute each label's valid A images. Take the first two without replacement for a uniform random pair. This is also the span after thinning to two. Take the minimum and maximum offsets among the first four valid candidates, or all available if fewer, for the four-view control. Ties use distinct photos. Share the draws across encoders and probes. Each template averages two unit vectors and normalizes again.
- As an exploratory control, uniformly draw an unordered pair with the same two detector confidence bins as the full span. Bins have width 0.05, with 1 included in the last bin. The original pair remains eligible. This repeats the full-span pair for 20.6% of labels on average. Mean offset spans were 0.451 for the full span, 0.309 for four candidates, 0.249 for confidence matching and 0.167 for random enrollment. Confidence is an imperfect quality proxy, and matching partially selects for span. [Enrollment diagnostics](enrollment.csv) give the overlap and means.
- Each rule sets its own threshold from test impostors. This describes an ROC comparison. The same people are reused across all draws, so the range quantifies sensitivity to enrollment sampling only. It cannot replace a paired identity interval, a frozen-threshold comparison or an independent replication.

The [script](../../../studies/local_draws.py) used seed 16841 and float64 scoring on a local RTX 5070. From the repository root with the verified holdout cache, run the following into a new output directory.

~~~bash
python -m face.studies.local_draws --device cuda
python -m pytest -q face/tests/test_local_draws.py
~~~
