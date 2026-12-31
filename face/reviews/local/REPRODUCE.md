# Reproduce the two-photo verification studies

[Results](README.md) · [Signed model plan](PLAN.md) · [Order-invariant score plan](AXIS_PLAN.md)

## Public checks

From the repository root with the face test dependencies and Matplotlib, run the following commands. The plots use only aggregate CSVs. The [evidence tests](../../tests/test_local_evidence.py) reconcile the two result bundles, exact false-accept counts, paired changes and the independent implementation of the first-two control.

~~~powershell
python -m pytest face/tests -q
python -m face.reviews.local.plot
python -m face.reviews.local.axis_plot
~~~

## Private inputs and replay

Use the [previous setup](../motion/REPRODUCE.md) for the verified MS1MV2 archive and manifest, frozen A0 epoch 77 seed 43, the MobileFaceNet and SCRFD models from InsightFace buffalo_sc, and the Python environment. See [the pose setup](../manifold/REPRODUCE.md) for the CFP and Pointing’04 caches and [the recording-day setup](../motion/days/README.md) for MPIIFaceGaze. Follow each data and model provider's terms. The public repository contains no per-photo templates, source images or checkpoint files.

The run used local CUDA for A0 extraction and matrix scoring, and CPU ONNX Runtime for MobileFaceNet. The score commands also accept `--device cpu`. Rebuilding private inputs can require substantial RAM and archive reads. Source digests, package versions and support are in the [holdout metadata](scores/metadata.json) and [replication metadata](axis/metadata.json). JPEG decoding, inference kernels and package changes can affect exact reproduction. Use new output paths for scores. Skip completed extraction commands when the verified caches are available.

~~~powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'

# Prior fit and calibration caches in runs/face-motion-v1
python -m face.studies.motion_data
python -m face.studies.motion_data --replica

# Signed-model holdout and enrollment redraws
python -m face.studies.local_panel
python -m face.studies.local_study --device cuda --output runs/face-local-v1/results
python -m face.studies.local_draws --device cuda --output runs/face-local-v1/draws

# Separate replication with eight individual probes per label
python -m face.studies.local_replication
python -m face.studies.axis_study --device cuda --output runs/face-local-v1/axis

# Independent controls, each requiring its own source collection
python -m face.studies.local_turn --output runs/face-local-v1/turn
python -m face.studies.local_days
python -m face.studies.local_cfp --output runs/face-local-v1/cfp
python -m face.studies.axis_cfp --output runs/face-local-v1/axis_cfp
~~~

The signed-model tables correspond to [scores](scores/verification.csv). The day script writes `runs/face-local-days/results.json`. The other commands above use an output directory named for the corresponding report. The two extraction commands populate `runs/face-local-v1/holdout` and `runs/face-local-v1/replication` and refuse to overwrite them. The study outputs under this review are aggregate snapshots.

## How the counts are formed

1. [The extractor](../../studies/local_panel.py) reads the deterministic label permutation, reconstructs prior samples and checks their ordered decoded RGB digests. Sixteen distinct photos per nominal label fill two halves of eight. The fourth panel [rebuilds the exclusion set](../../studies/local_replication.py) for all three earlier panels. Within-label screening drops flat images and 16 × 16 grayscale correlations above 0.95. Exact RGB screening also spans panels. Reserve labels replace incomplete rows.
2. [The signed study](../../studies/local_study.py) uses at least two distinct valid signed offsets among the first eight and one valid probe among the last eight. [The follow-up](../../studies/axis_study.py) requires two different valid absolute offsets among the first eight. The enrollment mask alone fixes eligibility for the latter. All eight probe images are scored separately. Detection confidence of 0.5 or higher counts as valid. The more expensive eight-image mean includes all enrollment images, even those where landmarks failed.
3. Each matrix row is a query and each column an enrollment. The diagonal gives genuine comparisons. Use a strict greater-than decision at the first impostor score excluded by the integer budget. In `roc` rows, the boundary is estimated on the test roster. In `cal` rows the boundary for each method comes from the second panel and remains fixed when measuring test errors. Rank one ignores the threshold.
4. [The paired bootstrap](../../studies/axis_intervals.py) draws whole nominal labels with replacement, independently for calibration and test, with the same draws across methods. Weight genuine trials by the label multiplicity and impostor trials by the product of the two different labels' multiplicities. Copies of one label never become impostors. All probes stay with their enrollment. Re-estimate the appropriate thresholds in each of 2,000 draws with seed 317. The stored upper tail must cover every cutoff or the program fails. The 2.5th and 97.5th percentiles provide the reported paired limits.
5. CSV rates and changes use fractions. Multiply differences by 100 for percentage points. In [paired.csv](axis/paired.csv), `roc_low/high` refer to TAR change at matched test budgets. The `tar` and `far` interval columns describe transferred thresholds. The reference for `fix` and `broken` is the row's explicit reference in the paired file and the same selection's mean in [decisions.csv](axis/decisions.csv).
