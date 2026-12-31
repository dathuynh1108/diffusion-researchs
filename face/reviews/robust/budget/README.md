# Can we gain true accepts without doubling false accepts in the lowest fifth?

**Yes on this sample at group-matched thresholds.** The full rule recovered 46 genuine probes in the lowest fifth at exactly 2,223 false accepts, compared with the original +102 at 4,649 false accepts. Using a separate calibration set to choose thresholds substantially reduced the excess false accepts but did not eliminate them.

This analysis was designed **after** seeing the [pooled risk shift](../README.md). It uses the same audit images and frozen coefficients. The equal-budget results are diagnostics. All intervals in this follow-up are exploratory.

## Which term moves the errors?

The lowest fifth is defined by similarity C between the two enrollment photos. Its 800 templates supply 6,400 genuine and 25,593,600 impostor comparisons. Every score gets 12,796 false accepts in total. The first two numeric columns allow one pooled threshold per method. The last two keep each of five groups at the mean baseline's original error count.

| Score | Lowest fifth TP, pooled | Lowest fifth FP, pooled | Lowest fifth TP at 2,223 FP | Total TP, group matched |
| --- | ---: | ---: | ---: | ---: |
| M | 6,051 | 2,223 | 6,051 | 31,220 |
| M − 0.1 C | 6,129 | 4,553 | 6,074 | 31,240 |
| M + D² | 6,093 | 2,342 | 6,090 | 31,258 |
| M − 0.1 C + D² | 6,153 | 4,649 | 6,097 | 31,266 |

The 20% in this diagnosis is the share of templates. Under the pooled threshold, true positives in that fifth increased by **1.69% relative** (TAR 94.55% to 96.14%). False positives increased by **109.13% relative** (86.9 to 181.6 per million impostor comparisons). The denominators differ. Counts from this all-pairs test cannot be directly translated into a deployment cost ratio without the frequency of genuine and impostor attempts.

The scalar adjustment alone reproduces most of the excess in that group. Direction alone gives +42 TP and +119 FP there. It is still vulnerable on [CFP profiles](../profile/README.md). The four scores need separate thresholds, so these comparisons do not give an additive attribution.

## Same false accepts as the baseline in every fifth

Keep M's pooled cutoff. For each of the other scores set the threshold separately in each fifth to preserve M's observed false accepts there. This constrains allocation across groups. Redistribution can still occur **inside** each group.

| Fifth by C | Common FP | Full TP fixed / lost vs M | Net |
| --- | ---: | ---: | ---: |
| Lowest | 2,223 | 59 / 13 | +46 |
| Second | 2,929 | 3 / 6 | −3 |
| Middle | 2,699 | 5 / 2 | +3 |
| Fourth | 2,597 | 2 / 1 | +1 |
| Highest | 2,348 | 1 / 2 | −1 |
| All | 12,796 | 70 / 24 | +46 |

The full score gained **0.144 percentage points** [0.078, 0.216] overall, and **0.719** [0.410, 1.039] within the lowest fifth. Direction alone gained 0.119 [0.059, 0.188] overall. The intervals are paired pointwise 95% percentiles. The bootstrap resamples whole labels 2,000 times with seed 801 and keeps the empirical C groups fixed. Each draw re-estimates M's pooled cutoff, the resulting group budgets and the competing cutoffs. Weighted ties are excluded at the boundary. Group zero in [intervals.csv](intervals.csv) means all five groups together.

## Freeze both boundaries and cutoffs on earlier data

The transfer replay estimated the four C boundaries and the score cutoffs on the original 2,000-label calibration roster only. Its lowest group therefore contains **863** audit templates, a different population from the 800 above. Compare rows within this table.

| Rule | Lowest group TP / FP | All TP / FP |
| --- | ---: | ---: |
| M, pooled | 6,543 / 2,303 | 31,207 / 12,198 |
| Full, pooled | 6,649 / 4,896 | 31,299 / 12,711 |
| Full, five cutoffs | 6,591 / 2,366 | 31,262 / 12,332 |

Five transferred cutoffs reduced the lowest group's excess to **+63 FP** (+2.74%) for +48 TP. The full roster gained 55 TP and 134 FP. The baseline and candidate have different observed error rates. This follow-up still needs a new test roster to confirm the choice of five bands. The [per-template check](../audit/within.json) is stricter, has a smaller total budget, and its interval includes zero.

[All counts, exposures and thresholds](groups.csv) · [Implementation](../../../studies/axis_budget.py) · [Checks](../../../tests/test_axis_budget.py)

Run `python -m face.studies.axis_budget --device cuda --output runs/face-local-v1/budget` with the private audit and calibration caches. The four modes combine test ROC or threshold transfer with pooled or separate group thresholds.
