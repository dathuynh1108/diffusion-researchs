# Reproducing the verification audit

The [protocol](PLAN.md) specifies the two primary comparisons. Use the same [environment and frozen inputs](../local/REPRODUCE.md) as the preceding two-photo study. Use a new local output folder for each replay. Keep private images, caches and model files in ignored storage. Only aggregate results, code and tests belong in the public report.

## Replay the new panel

In PowerShell from the repository root, after building or verifying the earlier caches, run the commands below. The extractor needs the private MS1MV2 archive, its verified manifest, the MobileFaceNet, SCRFD and A0 weights, and local CUDA. It verifies decoded fingerprints of the earlier panels and reconstructs the complete set of excluded photos. If the audit cache already exists, skip the extraction line. Each reader checks cache provenance and array digests.

~~~powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python -m face.studies.axis_panel
python -m face.studies.axis_audit --device cuda --output runs/face-local-v1/audit_scores
python -m face.studies.axis_within --device cuda --output runs/face-local-v1/within.json
python -m face.studies.axis_budget --device cuda --output runs/face-local-v1/budget
python -m face.studies.axis_prior --output runs/face-local-v1/audit_prior
~~~

The [main scorer](../../studies/axis_audit.py) supports CPU scoring as well. The [second implementation](../../studies/axis_prior.py) runs NumPy on CPU. They share the enrollment loader and tail routines. The [reconciliation tests](../../tests/test_axis_evidence.py) verify the agreement of common decisions, model and panel checksums, pooled versus stratified totals, and the scalar invariance under template-specific thresholds.

## Reading the files

- The previous first panel supplies 16,000 individual impostor cohort photos from 2,000 labels for Z normalization. Compute the mean and population standard deviation of their M scores for each enrollment. Multiply each standardized score by a common standard deviation measured once across all first-panel probes and second-panel enrollments. This returns it to the original units before subtracting 0.1 C. The scale is recorded in [metadata](audit/metadata.json). The endpoint-average control uses the mean of two individual cosine scores, equivalent to scoring an unnormalized average of two unit features.
- [Decisions](audit/decisions.csv) and [risk by enrollment similarity](audit/risk.csv) use the same selection's M as the reference. The risk groups sort by C and partition into five groups of equal size. Every probe is tested against all eligible templates. Impostor risk is attributed to the **claimed template**, independently of the query's own enrollment group. The top 1% counts sort false accepts separately for each score.
- In [paired comparisons](audit/paired.csv), the reference column identifies the baseline. A paired identity bootstrap carries all eight queries and the enrollment together. It weights impostors by the product of both label multiplicities, excluding all same-label comparisons. Calibration and test labels are redrawn independently. The fitted score, cohort moments and enrollment selection remain fixed. Each draw recalculates test ROC thresholds and calibration thresholds from the corresponding weighted impostors. Test observations at the original transferred thresholds appear in the cal rows of the decisions file. Intervals describe variability across repeated label draws, including recalibration for the transferred comparisons.
- Each ROC threshold is the first excluded impostor score at the specified integer budget. Acceptance is strict. [Conditional](audit/conditional.csv) uses a separate evaluation threshold per enrollment with the same integer budget within each column. This is a diagnostic using test labels. Its aggregate budget is slightly smaller because the count is rounded down separately in every column. The per-column cutoffs cannot be used to claim operational performance.
- The [within-template bootstrap](../../studies/axis_within.py) is a post hoc precision check. It reconstructs each column's threshold in 4,000 joint identity draws with seed 1443. All copies of a label are excluded from its own impostor pool. Sixty-four leading impostor scores per template suffice for this run. The scorer checks coverage on each draw and skips recalculation for columns where every genuine exceeds the maximum impostor. In resampled data, tied copies are rejected together at the boundary.
- Rates in CSVs are fractions. A gain in percentage points multiplies a difference of two rates by 100. Fixes and losses compare the individual genuine decisions and always reconcile to the net change. The secondary tests use descriptive counts or pointwise intervals. The primary family consists of exactly two contrasts with 97.5% intervals.

## Other sources and public checks

The [misfiled photo test](mix/README.md) uses the preceding MS1MV2 replication cache. The [profile audit](profile/README.md) needs the CFP cache. The [shape controls](shape/README.md) need both. The [day study](days/README.md) uses the same private MPIIFaceGaze inputs as the preceding study. It regenerates the tracked aggregate JSON with local library versions.

~~~powershell
python -m face.studies.axis_mix --output runs/face-local-v1/mix_check
python -m face.studies.axis_profile --output runs/face-local-v1/profile_check
python -m face.studies.axis_shape --output runs/face-local-v1/shape_check
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m face.studies.axis_days
~~~

With only public files and installed dependencies, run the following.

~~~powershell
python -m pytest face/tests -q
python -m face.reviews.robust.plot
~~~
