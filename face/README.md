# ArcFace with graph diffusion

Can an encoder learn from relationships among images in a training batch and improve cosine verification for **identities unseen during training**?

Here, diffusion means a Markov walk on a graph of image embeddings. The teacher graph uses the current embeddings with gradients detached, plus the training identity labels. It requires no separate teacher network.

**Status** — A0–A7 are implemented. Tests, training, and benchmarks have yet to run. The commands below are for the experimental phase. The default settings are starting points.

## Experiments

All eight experiments use the same encoder, ArcFace head, P×K sampler, and verification protocol. The total loss is `ArcFace + beta × auxiliary`. For A0 and whenever `beta=0`, the trainer skips graph construction entirely.

| ID | Auxiliary loss | What the comparison tests |
| --- | --- | --- |
| A0 | None | ArcFace baseline |
| A1 | Cosine SupCon at temperature ε/2 | Does pulling each positive closer improve verification? |
| A2 | Soft Nearest Neighbor, −log m₁ | Does maximizing the total one-step probability of reaching the same identity help? |
| A3 | Weighted mean of −log mₜ | A3 vs. A2 isolates the effect of longer walks. |
| A4 | KL(Uᵗ ‖ Pₓᵗ), where U samples uniformly within an identity | A4 vs. A5 tests whether embedding-based teacher weights matter. |
| A5 | KL(Pᵧᵗ ‖ Pₓᵗ), γ = 0 | A5 vs. A3 tests the value of matching the distribution within each identity. |
| A6 | KL(Pᵧᵗ ‖ Pₓᵗ), 0 < γ < 1 | A6 vs. A5 tests whether retaining edges between identities helps. |
| A7 | KL(normalize(offdiag(Pᵧᵗ)) ‖ Pₓ), γ = 0 | Can a one-step student learn multi-hop relationships and improve direct cosine scores? |

### How the graphs work

For normalized embeddings, the edge weight is `exp(-(2 - 2*cosine)/epsilon)`. The student graph Pₓ uses features alone. The teacher graph Pᵧ scales cross-identity edges by γ before recomputing degrees and normalizing each row. Both graphs use the same diagonal policy. By default, α = 0, self-loops are excluded, and the lazy walk is disabled. Training uses FP32 for graph operations. Reference tests and the validation probe use FP64.

At step t, mₜ is the probability that the student walk ends at an image of the starting identity, including a return to the starting image. With a hard teacher, KL decomposes into −log mₜ plus the conditional KL within that identity. The first term measures whether the walk reaches the right person. The second measures how the probability is distributed across that person's images. At t = 1 with the default settings, the second term is zero.

A3–A6 average steps 1, 2, 3, and 4 by default. A7 drops t = 1 and renormalizes the remaining weights. At each step, A7 removes the teacher diagonal, renormalizes each row, and counts and skips rows with negligible probability left. To compare A5 and A7 at identical walk lengths, set `--set 'graph.steps=[2,3,4]'` for both. With K = 2, no self-loops, and no lazy walk, the hard teacher always returns to the starting image at even steps. A7 therefore rejects that configuration if only even steps carry weight.

## Setup

Run the PowerShell commands from the repository root. Use Python 3.11 or later and a PyTorch build compatible with your device. The code does not automatically download datasets or weights.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r face/requirements.txt
python -m face list
python -m pytest -q face/tests
```

### Check the pipeline with synthetic data

[synthetic.json](configs/synthetic.json) uses a small backbone and generates a distinct color pattern for each identity with noise added to each image. Use these results only to check the pipeline.

```powershell
python -m face train --config face/configs/synthetic.json --experiments all --seeds 42 --device cpu --output runs/synthetic
$models = (Get-ChildItem runs/synthetic -Recurse -Filter best.pt).FullName
python -m face evaluate @models --test --device cpu --output runs/synthetic/check.json
```

### Prepare aligned face images

Use only data you are authorized to process. Give each person a unique identity directory across the entire dataset. Store aligned 112×112 RGB images in this layout.

```text
data/face/
  train/
    person_0001/001.jpg
    person_0001/002.jpg
    ...
  val/
    person_1001/001.jpg
    ...
  test/
    person_2001/001.jpg
    ...
```

- **Split integrity.** Each person must appear in only one split. The loader checks identity directory names and hashes decoded RGB pixels. Audit aliases, near duplicates, and recompressed images separately.
- **Preprocessing.** The loader converts each image to CHW format and scales pixels with `(pixel - 127.5) / 127.5`. Only training supports random horizontal flips. Setting `data.resize=true` resizes images without detecting or aligning faces.
- **Batch composition.** [pilot.json](configs/pilot.json) samples P = 16 identities and K = 8 distinct images per identity on each rank. Training requires at least 16 identities with 8 or more images each. Both the sampler and classifier exclude identities with fewer than K images. The trainer records the counts in `run.json`. Reduce P or K for smaller datasets. Each evaluation split needs both genuine and impostor pairs.
- **Split access.** Training reads only `train` and `val`. Evaluation with `--test` checks all three splits. Keep the dataset path and the contents of `train` and `val` unchanged when resuming or evaluating.

## Train and resume

```powershell
python -m face train --config face/configs/pilot.json --experiments all --seeds 42 43 44 --output runs/pilot
python -m face train --config face/configs/pilot.json --experiments A5 A7 --seeds 42 --set 'graph.steps=[2,3,4]' --set graph.epsilon=0.1 --output runs/matched
python -m face train --config face/configs/pilot.json --experiments A6 --set graph.gamma=0.1 --set graph.beta=0.05 --set 'data.root=D:\datasets\aligned' --output runs/soft
```

Each experiment and seed combination gets its own directory. The trainer refuses to overwrite an existing run. To resume an interrupted run, use its own `last.pt`.

```powershell
python -m face resume runs/pilot/A5/seed-42/last.pt
```

For multi-GPU training, launch with `torchrun`. Keep the same number of ranks when resuming.

```powershell
torchrun --standalone --nproc-per-node=2 -m face train --config face/configs/pilot.json --experiments A0 A5 --output runs/ddp
```

### Pilot settings

The pilot uses a preactivation iResNet-18 encoder with 512-dimensional embeddings, an ArcFace head over all eligible classes, and SGD with cosine annealing. The trainer clips the gradient norm at 5. The full classifier uses memory proportional to the number of identities. PartialFC is outside the scope of this pilot.

Automatic mixed precision (AMP) is available on CUDA. Distributed data parallel (DDP) synchronizes gradients. Each rank builds its own P×K graph and computes local BatchNorm statistics. Ranks may sample overlapping identities if fewer than P × world_size identities qualify. Match the number of ranks, seeds, and data settings across experiments.

With `graph.start_epoch=2`, the first two epochs use ArcFace alone. Starting in the third epoch, beta increases linearly over `warmup_epochs` epochs. A0 keeps beta at zero throughout training. All experiments use the same checkpoint selection window, beginning in the third epoch of the pilot. The trainer resets seeds by epoch and rank to reproduce batch order and augmentation on resume. GPU operations may still vary at the bit level.

| File in `runs/pilot/A5/seed-42/` | Contents |
| --- | --- |
| `run.json` | Resolved configuration, software versions, device, split fingerprints, and eligible identity counts |
| `epoch-0001.json` | Loss, gradient norm, AMP skip rate, throughput, rank 0 CUDA memory usage, graph diagnostics, and validation results |
| `last.pt` | Encoder, head, optimizer, scheduler, scaler, and completed epoch count for resuming training |
| `best.pt` | Encoder and metadata from the eligible epoch with the lowest validation equal error rate (EER) |

## Compare models and evaluate the final selection

Choose settings on the validation split. Add `--test` only after you have finalized the configuration and checkpoint list.

```powershell
$models = (Get-ChildItem runs/pilot -Recurse -Filter best.pt).FullName
python -m face evaluate @models --output runs/pilot/validation.json
python -m face evaluate @models --test --bootstrap 500 --output runs/pilot/final.json
```

### Interpreting the report

- **Verification.** The evaluator scores every distinct image pair within each split using cosine similarity. It selects each threshold on validation to stay at or below the target false accept rate (FAR), then applies that threshold unchanged to the test split. Reports include pair counts, false accepts, true accept rate (TAR), observed FAR, EER, a compact ROC curve, and cosine quantiles. The test split never uses a graph.
- **Low FAR.** By default, the evaluator skips an operating point if `target_far × impostor_pair_count < 10` in any evaluated split. The default cap of five million pairs per split rules out FAR 10⁻⁶. If you raise `eval.max_pairs`, budget O(N²) memory for the cosine matrix and sorting arrays. Pairs that share identities can remain statistically dependent even in large datasets.
- **Uncertainty.** `--bootstrap` resamples identities, recalibrates thresholds on each validation draw, and reports 95% percentile intervals for each model. Use the same bootstrap seed across methods. These intervals do not estimate uncertainty in differences between models.
- **Paired comparisons.** `summary` reports means and standard deviations across seeds. For matching seed sets, A5's `mean_delta_vs_A3` averages A5 minus A3 within each seed. `stdev_delta_vs_A3` gives the standard deviation of those differences. The report compares each variant with A0 and includes A2 vs. A1, A3 vs. A2, A5 vs. A1/A3/A4, A6 vs. A5, and A7 vs. A5. Higher TAR and lower EER indicate improvement. Read TAR alongside the observed FAR.
- **Graph diagnostics.** `val_probe` uses the same validation sample and ε = 0.25 across methods. Inspect `self_mass`, `nonself_positive`, `positive_coverage_1pct`, `first_exit`, `leak`, and `effective_rank`. Low KL with a return probability near 1 can indicate that images of one person have fragmented into small clusters. These diagnostics do not affect verification scores.

## Export the encoder

```powershell
python -m face export runs/pilot/A5/seed-42/best.pt --output runs/pilot/A5-encoder.pt
```

Load the exported model with `torch.jit.load`. It takes normalized RGB float tensors of shape `[N,3,112,112]` and returns L2-normalized vectors of shape `[N,512]` by default. The export excludes the classifier, labels, and graph. Keep this research model separate from production checkpoints and avoid mixing embeddings from different encoders.

## Source code and references

- [Experiment registry and configuration](experiments.py) · [Data](data.py) · [Encoder and ArcFace](models.py) · [Training](train.py)
- [Graphs](graph.py) · [Losses](losses.py) · [Validation probe](probe.py) · [Evaluation](evaluate.py) · [Metrics](metrics.py) · [Model export](artifacts.py)
- Related work includes [ArcFace](https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html), [Soft Nearest Neighbor](https://proceedings.mlr.press/v97/frosst19a.html), [SupCon](https://arxiv.org/abs/2004.11362), [CCLP](https://proceedings.mlr.press/v80/kamnitsas18a.html), and [OBD-SD](https://doi.org/10.1007/s44267-024-00051-0). A3–A7 follow the definitions in the experiment table above.
