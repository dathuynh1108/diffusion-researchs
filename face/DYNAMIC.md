# Dynamic Diffusion Regularization

**Research question.** Can a temporary graph loss help ArcFace learn good neighborhoods earlier while letting the classifier refine difficult pairs later? The [DigiFace diagnostics](reports/digiface/README.md) motivate this experiment. They do not show a causal benefit from switching off diffusion. The first implementation uses a predetermined time schedule. There is no feedback from validation or test labels into the loss.

## Reproduce the diagnosis

Use the [environment setup](README.md#setup). The commands below assume the original private run layout, as described in [moving local studies](TRANSFER.md). The aggregate tables and chart are already available in Git. Only regenerating them requires the corresponding private artifacts.

```sh
python -m face.geometry --root runs/face-long/results --short-root runs/face-full/results --data data/face-pilot-v1 --output runs/diagnosis/geometry_metrics.csv
python -m face.gradient_probe --root runs/face-long/results --data data/face-pilot-v1 --batches 16 --output runs/diagnosis/gradient_metrics.csv
python -m face.studies.teacher_signal --root runs/face-long/results --output runs/diagnosis/teacher_signal.csv
```

Use a new output path each time. Omit `--short-root` to inspect only the 77-epoch study and its shared prefixes. The probes use a CUDA device when available and also accept `--device cpu`. CPU runs exclude the autocast comparison. The encoder projection probe assumes the architecture used in this repository. No raw embeddings are saved. The test split is never opened by these commands.

## Proposed matched trial

Preview all arms and coefficient sums from a fresh clone without data or a GPU.

```sh
python -m face.dynamic_study --seeds 42
```

The recipe uses 77 scheduled epochs × 150 batches × 128 examples. Each seed shares an A0 prefix through epoch 2, including the optimizer, classifier, AMP scaler and full learning-rate schedule. Training starts from scratch. ArcFace remains active throughout. For early arms, the outer graph coefficient ramps over batches in epochs 3–4, remains at 0.05 through epoch 10, follows cosine decay in epochs 11–30 and is exactly zero in epochs 31–77. These cutoffs were chosen after reviewing the original development curves and training diagnostics. They remain hypotheses.

| Arm | Peak beta | Sum across attempted steps | Question |
| --- | ---: | ---: | --- |
| A0 | 0 | 0 | Matched baseline |
| A3 | 0.05 | 555.025 | Does mass supervision help throughout? |
| A3-early | 0.05 | 127.525 | Does timing alone help mass supervision? |
| A5v2 | 0.05 | 555.025 | Does the conditional term help throughout? |
| A5v2-early | 0.05 | 127.525 | Does the early teacher help? |
| A5v2-weak | 0.01148822 | 127.525 | Does lowering overall weight explain the early schedule? |

The weak arm uses the same warmup with a smaller constant coefficient afterward. Matching the sum of coefficients does not match gradient magnitudes, optimizer momentum, clipping or learning-rate-weighted influence. A zero training coefficient skips the graph entirely. Every branch still logs a fixed, separate development probe under `validation.geometry` each epoch. This tracks the conditional discrepancy and effective rank even after the training term is disabled.

**To train**, supply a fresh output path. This command runs six arms per seed sequentially on one device. It does not rent infrastructure. It expects the [prepared DigiFace pilot](README.md#digiface-pilot).

```sh
python -m face.dynamic_study --data-root data/face-pilot-v1 --seeds 42 43 44 --device cuda --output runs/dynamic-v1
```

For only one scheduled method with the standard CLI, use an independent output folder. The standard CLI preserves the A5 experiment name when setting a conditional multiplier of 10. Keep different configurations in separate reports. The matched driver assigns distinct arm names.

```sh
python -m face train --config face/configs/pilot.json --experiments A5 --seeds 42 --device cuda --output runs/early-only --set data.root=data/face-pilot-v1 --set data.cache_rgb=true --set train.workers=0 --set train.batches_per_epoch=150 --set train.epochs=77 --set graph.conditional_multiplier=10 --set graph.decay_start_epoch=10 --set graph.decay_end_epoch=30
```

The configuration uses zero-based epoch indices. Let s and d be the start and end indices and f the optional `graph.decay_floor_ratio` (default 0). For s ≤ e < d, the multiplier is `f + (1 − f) × (1 + cos(π × (e − s + 1) / (d − s + 1))) / 2`. From index d it is exactly f. Omitting both decay keys keeps the legacy schedule. The coefficient is stateless across epoch-boundary resumes.

## Optional learning-rate control

Run `python -m face.dynamic_study --seeds 42 --match-lr` to preview a seventh arm, **A5v2-lr-matched**. Add the same flag to the training command to include it. The flag adds `lr_beta_sum` to each row, summing LR × β over attempted batches. The cosine scheduler advances after each epoch, so zero-based epoch e uses `0.05 × (1 + cos(πe/77)) / 2`.

The early and weak arms both sum to 127.525 in β, yet their LR-weighted sums are 5.94683 and 3.10233. The new arm keeps the original ramp and then holds β at 0.02202167 to match the early arm's 5.94683. This planned exposure excludes changing gradient directions and norms, momentum, clipping and skipped AMP updates.

## Decision rule

Compare fixed final checkpoints on the same identities and report actual FAR. On development, inspect the early arm against A0, full A5v2, weak A5v2 and A3-early. Check all seeds, the low tail of genuine similarities, impostor extremes and wall time. An advantage over full A5v2 alone cannot distinguish timing from a smaller total weight. An advantage over A0 without an advantage over A3-early cannot establish a contribution from teacher geometry.

The existing 500-identity test cohort has already informed the research direction. Reserve a new independent calibration and confirmation cohort before a publication claim. Freeze the primary comparison, threshold procedure, seed policy and a practically useful effect size before that evaluation. The [fixed panel scorer](studies/README.md) deliberately checks the original study. Do not use it for unregistered arms. The generic `face evaluate` command can compare the new arms on the original development split using their `last.pt` files.

If the scheduled and weak arms tie, a simpler loss weight may suffice. If the graph is already saturated, a second experiment could sample harder identity neighborhoods or vary the kernel bandwidth. Keep the sampler and bandwidth changes separate from the timing experiment. For A7, start with a separate A1 comparison, identical temperature and a within-identity target permutation control.
