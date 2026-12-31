# Audit of the two-photo score

We have seen the [previous panel](../local/README.md). Its gain over the normalized mean could reflect reallocation of false accepts across templates. We also saw a loss on strict CFP profile verification. Lock the following before scoring a new MS1MV2 draw.

## Primary replication

- Take positions [16960, 20960) plus reserves [20960, 21440) of the same permutation, screening exact RGB against all 192,000 earlier photos. This is a fresh roster within one source. Identity labels and pretraining independence are unverified. Enrollment uses the previous minimum and maximum absolute valid offset in the first eight photos. Score every one of the other eight photos separately. Keep both encoders frozen. Use MobileFaceNet for inference about the method.
- Reuse the [previous definitions](../local/AXIS_PLAN.md) of M, C and D and the same coefficients. Test **spread (M − 0.1 C) versus M** and **full (M − 0.1 C + D²) versus spread**. Both use the exact same pooled impostor count at FAR 0.0001, with strict acceptance above the first excluded impostor. Use paired percentile intervals from 4,000 joint identity bootstrap draws with seed 317, resampling the calibration and test sets independently. Use two-sided 97.5% intervals for the two primary comparisons (Bonferroni family error 5%). Require the lower limit above zero to claim replication of each increment. Report full versus M separately. This rule concerns the new draw only.
- Freeze thresholds from the original second panel. Check the thresholds against the previous publication. Report achieved FAR, TAR and paired differences. A matched ROC gain and a deployable operating point are different findings. Show matched sensitivity at target FAR 0.001 and 0.00001, plus the original first-two-valid control at 0.0001. No coefficient search.

## Mechanism and safety checks

1. At the same pooled budget, report where the errors move by enrollment similarity quintile. Count errors per enrolled template, including the top one percent's share of all false accepts. Quantify the cost to the least similar pairs. Use a common budget per enrolled template as an oracle diagnostic. The scalar adjustment is constant within a column, so its within-template ordering must remain identical. Check if D² helps here.
2. Compare M, spread and full to enrollment-specific Z normalization using the first 2,000 labels as a separate impostor cohort. Center each template's M by the cohort mean and divide by its standard deviation. Test the scalar adjustment on the same scale using the pooled cohort standard deviation. Include simple unnormalized averaging of endpoint scores. No query identity or roster scores enter the cohort statistics.
3. Use prior data only for enrollment contamination, CFP profile failure analysis and the day-disjoint webcam check. These are exploratory stress tests. Check robustness on the weaker DigiFace A0 separately. Do not update an encoder or fit a new rule on the audit roster.

An increase confined to global thresholding can still help verification in that protocol. It cannot establish that identity geometry was learned, or that a single threshold protects every enrollment equally.
