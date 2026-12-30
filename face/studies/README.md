# Reproduce the fixed DigiFace comparison

This package evaluates the same 27 final checkpoints on a common calibration cohort and a separate test cohort. The [study plan](../BENCHMARK_PLAN.md) defines the comparisons. The schedule, training seeds, archive digests, five split fingerprints and FAR targets are fixed. Keep any future study with different settings in a separate protocol.

| Schedule | Original training methods | Report labels | Training seeds |
| --- | --- | --- | --- |
| 77 epochs | A0, A3, A5v2, A6, A7 | A0, A3, A5v2, A6, A7 | 42, 43, 44 |
| 30 epochs | A0, A3, A6, A7 | S0, S3, S6, S7 | 42, 43, 44 |

A5v2 uses the conditional KL multiplier of 10. It has no 30-epoch counterpart. The 30-epoch comparison uses the final epoch of its own cosine schedule. Both schedules use 150 batches per epoch and start from their own shared two-epoch ArcFace prefix for each seed.

## Prepare the two cohorts

Run the commands from the repository root with Python 3.11 or later and the [face dependencies](../requirements.txt) installed. Obtain the two DigiFace-1M archives under the applicable research agreement. The commands read local files only.

```text
data/digiface1m/archives/subjects_0-1999_72_imgs.zip
data/digiface1m/archives/subjects_2000-3999_72_imgs.zip
```

Skip the first command if the original pilot already exists. Both preparers require a new output directory.

```sh
python -m face.prepare_digiface --source data/digiface1m --output data/face-pilot-v1 --seed 2026
python -m face.studies.prepare_eval --source data/digiface1m --pilot data/face-pilot-v1 --output data/face-long-eval-v1
```

The second command verifies the entire pilot inventory of 2,000 identities and 50,800 images. It shuffles subject numbers 2000–3999 with seed 2027 and uses the first 500 for calibration (`val`) and the next 500 for test. Each subject contributes ten images sampled across four blocks. The command checks identity names, decoded RGB duplicates and split fingerprints before publishing `manifest.json` and the image directories. Keep these cohorts outside training.

## Locate the training outputs

For a new reproduction, follow the [30-epoch matched training](../README.md#matched-comparison) and [77-epoch training](../README.md#longer-arcface-comparison) instructions with the original pilot. Existing complete training directories can be copied to a different machine. Preserve the checkpoint metadata and epoch files exactly, including the two shared warmup logs.

The scorer accepts a directory with `warmup/` and method folders directly inside it, or a study directory containing them under `results/`. The paths below match the training examples.

```text
runs/face-long/results/warmup/seed-42/
runs/face-long/results/A5v2/seed-42/
runs/matched/warmup/seed-42/
runs/matched/A3/seed-42/
```

Each seed directory needs `run.json`, `last.pt` and all `epoch-NNNN.json` logs through the final epoch. Warmup directories need their two logs, `run.json`, `last.pt` and `ready.json`. The public code and aggregate reports contain no checkpoints.

## Score once after all trials finish

```sh
python -u -m face.studies.score --root runs/face-long --short-root runs/matched --data data/face-long-eval-v1 --device cuda
```

With the archived layout `runs/face-long/results/` and `runs/face-full/results/`, omit `--short-root`. The default is a sibling of `--root` named `face-full`. Use `--device cpu` for CPU inference. The scorer checks both training panels before loading the fresh images, verifies each final `last.pt` and refuses to replace an existing report. The default output is `runs/face-long/evaluation.json`. Use `--output` to choose another file. Embeddings stay in memory.

## Read the report

- Each fresh split contains 22,500 genuine and 12,475,000 impostor pairs. Each model sets its cosine thresholds on calibration at FAR 0.1%, 0.01% and 0.001%. The first is primary. Read `runs[].operating_points[].test.tar` with `test.far` and `test.false_accepts` at the frozen threshold.
- `runs[].test.eer` uses the full test ROC. `balanced_accuracy` uses a separate threshold maximizing calibration balanced accuracy. `test_ranking` describes the test ROC at common false-accept budgets and uses test labels. It cannot supply deployment thresholds.
- `paired.comparisons` contains the nine prespecified contrasts. Each estimate is the first method minus its control, averaged over the same three seeds. The 1,000 identity bootstrap draws use seed 101, independently resample calibration and test, recalibrate each threshold and share the draws across methods and training seeds. The intervals are pointwise and conditional on these trained models.
- `paired.schedule_interactions` subtracts the ArcFace change from each matched method's change. For A3 this is `(A3 − S3) − (A0 − S0)`. This captures the joint change in training duration and learning-rate schedule.
- In the generic `summary`, `mean_delta_vs_A0` always refers to the 77-epoch A0. For short-only comparisons subtract S0 from each corresponding S-series run within a seed. The report provides no direct paired interval for those short-only contrasts. All rates and differences are fractions.

## Test without study data

```sh
python -m pytest -q face/tests/test_study_scoring.py
```

The CPU tests use synthetic vectors and temporary files. They check tied scores, independent exhaustive recalibration, paired intervals, checkpoint and prefix validation, and both directory layouts.
