# Reproduce the view-change study

The public files contain aggregate metrics, tests and the plotting code. The images, model weights and per-template representations stay in ignored local storage. No encoder or classifier head is updated. The shared order models and regression controls are small CPU fits on cached embeddings.

## Inputs

Follow the [pose environment and extraction notes](../manifold/REPRODUCE.md) for the frozen A0 checkpoint, InsightFace `buffalo_sc.zip`, the CFP cache, FEI caches and Pointing’04. The two MS1MV2 draws need only the first two models plus the verified private `data/ms1mv2/faces_emore.zip` and `manifest.json` from the [prior real-image study](../distance/real/README.md). The [cross-day replay](days/README.md) needs the original MPIIFaceGaze archive separately. Observe the sources' research-use terms. The [Pointing’04 archive notes](../manifold/detection/README.md) describe the lack of an authenticated upstream digest.

We ran on Windows with Python 3.14. The first and second panel metadata record source and feature digests, package versions, the number of skipped samples and support. GPU inference, ONNX Runtime and JPEG decoder changes can affect byte-level reproducibility. A0 inference in this extractor uses CUDA. Recognition scores and regression use CPU float64.

## Commands

Run at the repository root. Use fresh output paths for the private caches and scores. The replica extraction checks the first sample's decoded-image digest before counting overlap. It reads the archive again.

~~~powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m face.studies.motion_data
python -m face.studies.motion_study
python -m face.studies.motion_order
python -m face.studies.motion_null --output runs/face-motion-v1/null_control
python -m face.studies.motion_data --replica
python -m face.studies.motion_replica
python -m face.studies.motion_sides
python -m face.studies.motion_transfer
python -m face.studies.motion_proxy --output runs/face-motion-v1/proxy
python -m face.studies.motion_placebo --output runs/face-motion-v1/placebo
python -m face.studies.motion_predict --output runs/face-motion-v1/predict
python -m face.studies.motion_days
~~~

Default scores for the first MS1MV2 panel are in `runs/face-motion-v1/scores` and `runs/face-motion-v1/order.csv`. The second panel writes `runs/face-motion-v1/replica_scores`. The day study writes `runs/face-motion-days/results.json`. For public-only checks run `python -m pytest face/tests -q` and `python -m face.reviews.motion.plot` with Matplotlib.

## Scoring conventions

1. [Sampling](../../studies/motion_data.py) starts with a fixed permutation of the 76,229 MS1MV2 labels that have at least 20 images. It screens decoded RGB duplicates across accepted photos in one panel and rejects within-label normalized correlation above 0.95 on 16×16 grayscale thumbnails. Each row tries all available images in a fixed random order until 16 pass. A reserved label replaces an incomplete row. This leaves near duplicates, session, pretraining overlap and label quality unresolved.
2. [Templates](../../studies/motion_templates.py) use independent halves of eight crops in draw order. The two selected embeddings per side come from the smallest and largest accepted signed landmark offset in that half. All-eight pooling uses every original crop, including any failed landmark estimates. Selecting among eight with a detector and encoding all eight differ in cost. The eight-photo result is an acquisition-budget check.
3. [Verification](../../studies/motion_study.py) counts A-to-B once. A diagonal entry is genuine. All off-diagonal entries are impostors. At a target fraction f sort impostor scores high to low, take the boundary at zero-based index floor(f × count) and accept strictly above it. The calibrated rows transfer separate cutoffs. The ROC rows compute each boundary on the evaluation roster for a descriptive comparison at a common false-accept budget. Ties can reduce the accepted count. The near-tie gate reranks only the two leading mean-score candidates and leaves other queries unchanged. Identification also searches B-to-A.
4. [Uncertainty](../../studies/motion_bootstrap.py) uses 2,000 paired resamples of labels, resampling calibration and test independently and recalibrating each score in each draw. With multiplicities w, a genuine observation counts wᵢ times and an impostor edge counts wᵢwⱼ times. Identical IDs in repeated copies never become impostors. Intervals condition on learned parameters and selected coefficients. For [order recovery](../../studies/motion_order.py) there is one query per label, with a paired bootstrap over these decisions. Donor comparisons drawing from the test roster are descriptive only. Secondary intervals have no multiplicity correction.
5. The [replication script](../../studies/motion_replica.py) checks the ranges, source digests, first-panel fingerprint, exact RGB overlap and order calibration weights. It uses the original 500 calibration labels even for the stricter FAR target. That target permits only 24 calibration false accepts and is exploratory. Order results compare to the original 500-label shared predictor unless the control column says otherwise.

Rates and deltas in CSVs are fractions. Multiply by 100 for percent and percentage points. In the verification files, fixed and broken refer to genuine decisions. Added and removed false accepts refer to impostors. In order tables the gain and loss counts use the shared predictor as baseline. Absolute displacement orders two preselected endpoints by nose distance from center. Order-free scoring instead takes the absolute value of the dot product of their normalized differences.
