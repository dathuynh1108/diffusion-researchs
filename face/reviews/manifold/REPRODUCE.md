# Replay the pose audit

Run from the repository root. The aggregate tests and plot can be replayed without face data. The extraction commands need the private inputs and fresh output paths. No step trains a model.

## Private inputs and software

- Use the original A0 at `runs/face-positive77-v1/A0/seed-43/last.pt` plus the [matched A0, A6 and A7 endpoints](../../studies/README.md) and sibling run metadata under `runs/face-long/results`. Verify the model digests in [metadata](study/metadata.json). A0_frozen denotes the E3 model, separate from A0_43.
- The local `data/ms1mv2/faces_emore.zip` contains `cfp_ff.bin` and `cfp_fp.bin`. The reader verifies both member digests and parses fixed JPEG and label opcodes without unpickling. It keeps the original fold and pair order. The MS1MV2 training records do not enter the CFP study.
- [FEI](https://fei.edu.br/~cet/facedatabase.html) provides the four original image archives for research. Keep `originalimages_part1.zip` through `originalimages_part4.zip` in `data/face-pose/fei`. Do not redistribute them. See the [Pointing’04 provenance and archive checks](detection/README.md) for the second capture study.
- The public [InsightFace Model Zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) makes these weights available for non-commercial research. Use `data/face-pose/buffalo_sc.zip` from the [v0.7 release](https://github.com/deepinsight/insightface/releases/tag/v0.7). The pinned archive supplies SCRFD 500M and WebFace600K MobileFaceNet. The [reader](../../studies/pose_fei.py) checks hashes. Existing training overlap with the evaluation sets is unknown.
- We used Python 3.14, PyTorch with CUDA for local checkpoints, CPU ONNX Runtime 1.32.0, OpenCV 5.1.0 and NumPy 2.5.3. For extraction add `onnxruntime` and `opencv-python-headless` to the project environment. The on-disk cache holds embeddings and indices under ignored `runs/face-manifold-v1`. It is private. GPU and image library changes can alter last digits and byte-level checks. Review any mismatch before reuse.

## Commands

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m face.studies.pose_data
python -m face.studies.pose_study
python -m face.studies.pose_repeat
python -m face.studies.pose_fei
python -m face.studies.pose_fei_local
python -m face.studies.pose_path
python -m face.studies.pose_path --folder runs/face-manifold-v1/fei_local --output runs/face-manifold-v1/paths_local
python -m face.studies.pose_fei_graph --output runs/face-manifold-v1/fei_graph
python -m face.studies.pose_fei_graph --root runs/face-manifold-v1/fei_local --output runs/face-manifold-v1/fei_graph_local
python -m face.studies.pose_bridge
python -m face.studies.pose_detection --output runs/face-manifold-v1/angles.csv
python -m face.studies.pose_turn
python -m face.studies.pose_contrast
python -m face.studies.pose_ties
```

The optional [previous E5 audit](headroom/README.md) uses the original separate DigiFace and MS1MV2 embedding caches. Run `python -m face.studies.pose_headroom --output runs/face-manifold-v1/headroom`. For the public-only checks run `python -m pytest face/tests -q` and `python -m face.reviews.manifold.plot`. Plotting requires Matplotlib.

## Reading the tables

Rates are fractions. Thresholds use training folds only. `study` contains original pair evaluation and the primary custom draw. `repeats` changes the selected images twenty times. Its baseline for each mean row is the four-frontal mean. Other methods are compared with the mean of their own roster. In `study/templates.csv` and `study/graph.csv`, gains and losses compare with the same method using all frontal references. In `contrast` they compare with cosine of normalized two-image means. `turn` uses nominal physical angles. `paths` and `paths_local` use ordinal view indices. `bridge` contains the post-hoc side controls and conditional path shares. The two last layouts change the gallery by probe side. The [numerical test](../../tests/test_pose_evidence.py) reconciles the first three layouts against both full graph replays.
