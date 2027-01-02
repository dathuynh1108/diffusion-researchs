# ArcFace with graph diffusion

[**Face research status**](DIRECTIONS.md) · Open questions, baselines and closed experiments

**[Where should a face encoder adapt with few labeled identities?](reports/digiface/transfer/budget/README.md)** · [Study design](BUDGET_PLAN.md) · [Reproduction and models](reports/digiface/transfer/budget/REPRODUCE.md)

Moving within-person regression from the 512-D output to the last spatial map gained 2.10, 1.83 and 1.49 log-TAR points on MUCT, FEI and Pgu-Face with separate target supervision. With 16 training identities, the paired intervals remained positive on MUCT and FEI. Joint ArcFace fine-tuning achieved higher mean scores on those two datasets with its longer schedule.

**[Adapting the final spatial readout](reports/digiface/transfer/readout/README.md)** · [Locked evaluation](READOUT_PLAN.md) · [Reproduction and export](reports/digiface/transfer/readout/REPRODUCE.md)

With labeled adaptation on each dataset, a single-pass 512-D head gained 2.02 points of log-TAR on MUCT and 2.27 on FEI over WCCN after L2 normalization. Both gains held against WCCN before L2. Direct transfer to Pgu-Face failed to beat WCCN. The threshold calibrated for 0.1% FMR on MUCT gave 38.44% FMR on Pgu-Face.

**[Testing diffusion-informed angular margins](reports/digiface/margin/README.md)** · [Locked comparisons](MARGIN_PLAN.md) · [Reproduction](reports/digiface/margin/REPRODUCE.md)

Reducing the margin for rivals with high two-step transition probability gained 0.141 and 0.097 log-TAR points on two earlier DigiFace panels. On a fresh draw with 2,000 calibration and 2,000 test identities, the change was −0.004 points versus a fixed 0.5 margin and −0.054 versus a hard-pair loss. This head-only experiment failed the criteria for scaling up.

**[Predicting within-person change from convolutional channels](reports/digiface/transfer/README.md)** · [Reproduction](reports/digiface/transfer/REPRODUCE.md) · [Matched error counts](reports/digiface/transfer/tail/README.md)

A one-pass 512-D residual model gained 1.80 percentage points in log-TAR on MUCT over WCCN with identical training images, including a 1.53-point gain when holding out cameras. On FEI the main difference was −0.48 points. The prespecified two-dataset criterion failed. MUCT false match rates still exceeded the 0.1% calibration target.

**[Which changes in a face embedding predict mistakes across cameras?](reports/digiface/pose/README.md)** · [A7 and pose](reports/digiface/pose/TEACHER.md) · [Reproduction](reports/digiface/pose/REPRODUCE.md)

With each MUCT camera held out in turn, a 512-D metric fit on original and mirrored training images gained 3.27 percentage points in log-TAR over within-class covariance normalization on original images. A matched crop augmentation came within 0.37 points. At the transferred threshold, mean FMR rose from 0.128% to 0.144%. The adapted metric lost to raw ArcFace on DigiFace. These results concern camera adaptation with 69 labeled people and one encoder pass at inference.

[Flip agreement at inference](reports/digiface/quality/README.md) · [Hard-pair loss, exposure and ensemble controls](reports/digiface/quality/EVIDENCE.md)

**[When does a compact graph help face verification?](reports/digiface/camera/README.md)** · [Research gap](reports/digiface/camera/PRIOR.md) · [Reproduction](reports/digiface/camera/REPRODUCE.md)

On two DigiFace panels with equal image frequencies, the 128-D graph improved log-TAR over WCCN by 0.486 and 0.470 percentage points overall. It lost on same-block pairs. Against validation-selected uniform averaging over 15 neighbors it gained 0.165 points on part 5. A real-camera test on MUCT found no verification gain. This closes the multi-step teacher and direct transfer trials.

**[When do same-person neighborhoods help compression?](reports/digiface/metric/README.md)** · [Study design](METRIC_PLAN.md) · [Reproduction](reports/digiface/metric/REPRODUCE.md)

The 128-D head improved low-FMR verification over the original 512-D ArcFace on four synthetic panels. WCCN remained stronger on both five-view panels. A real-feature transfer check illustrates the limits of the projection.

**[Testing the value of conditional KL](reports/digiface/risk/README.md)** · [Previous work](reports/digiface/risk/PRIOR.md) · [Reproduce](reports/digiface/risk/REPRODUCE.md)

Across three DigiFace panels, pre-switch KL was associated with false rejections. It added little predictive value beyond simple controls and did not reliably identify pairs that benefited from the KL term. A fixed-teacher intervention reduced conditional KL while lowering the probability of ending on the correct identity.

**[Late activation from an ArcFace checkpoint](reports/digiface/activation/README.md)** · [Matched photo replacements](reports/digiface/activation/PHOTOS.md) · [Reproduce](reports/digiface/activation/REPRODUCE.md)

Across three panels, activating A5v2 at epoch 31 fell short of the planned 0.30 percentage point improvement in TAR. Keeping the anchor fixed and changing its seven same-identity peers increased mean conditional KL at step four by a factor of 32.95 on a separate cohort of training identities.

**[Full image results](reports/digiface/image/README.md)** · [Teacher signal by epoch](reports/digiface/image/MECHANISM.md) · [Plan](IMAGE_PLAN.md) · [Reproduce](IMAGE_STATUS.md)

Four seeds, 77 epochs and two disjoint DigiFace panels. The conditional term fell below 1% of the auxiliary loss from epoch 32 in the pooled probes. Keeping it after epoch 30 raised TAR by 0.163 and 0.020 percentage points at a target FMR of 0.1%. The practical margin was sensitive to resampling on the primary panel. Moving the return mass did not outperform uniform positive targets.

**[Training-only graph for single-image verification](reviews/teacher_study/SINGLE.md)** — A two-step walk can return to the same photo even without self-loops. Reassigning that mass raised mean TAR across FMR 0.01–0.1% by 2.77 percentage points for a 128-dimensional ViT projection. The CNN did not show this gain. Uniform positive targets remained competitive. Only a fixed projection and cosine are needed after the encoder. [Inference](reviews/teacher_study/analysis/compact_head.py) · [Reproduce](reviews/teacher_study/REPRODUCE.md#compact)

**[Earlier teacher and gallery study](reviews/teacher_study/README.md)** — By epoch 77 the conditional term accounts for 0.00639% of the auxiliary loss. On a custom LFW protocol with half the identities represented, a verifier frozen on CFP reduced false matches by 72–73% versus cross scoring at separately fixed thresholds. Both accepted the same genuine pairs. Static reference codes remained competitive. [Transfer results and limitations](reviews/teacher_study/STATE.md) · [Frozen heads](reviews/teacher_study/results/state/heads.json) · [Training probes](reviews/teacher_study/PILOT.md) · [Coverage experiment](reviews/teacher_study/AGREEMENT.md) · [Reproduce](reviews/teacher_study/REPRODUCE.md)

Can an encoder learn from relationships among images in a training batch and improve cosine verification for **identities unseen during training**?

Here, diffusion means a Markov walk on a graph of image embeddings. The teacher graph uses the current embeddings with gradients detached, plus the training identity labels. It requires no separate teacher network.

**Status** — Keep ArcFace for single-image verification. The training studies and short update trials found no reliable advantage from selecting examples with diffusion. A separate gallery study tests when additional views can improve verification and when to fall back to cosine.

- [Where two-photo scores move false accepts](reviews/robust/README.md) · [What three cosines can explain](reviews/robust/GEOMETRY.md) · [Prior methods](reviews/robust/prior/README.md)
- [Two-photo verification with a frozen encoder](reviews/local/README.md) · [When the score fails on profiles](reviews/local/axis_cfp/README.md) · [Reproduce](reviews/local/REPRODUCE.md)
- [Does a change of view reveal identity?](reviews/motion/README.md) · [Which part of a turn repeats?](reviews/motion/SIDES.md) · [Cross-day check](reviews/motion/days/README.md)
- [Multi-view geometry on CFP, FEI and Pointing’04](reviews/manifold/README.md) · [What the third hop measures](reviews/manifold/mechanism.md) · [Pose literature](reviews/manifold/literature.md)
- [E3–E5 on density, diffusion distance and coverage](reviews/distance/README.md) · [Counterfactual verification](reviews/distance/decisions/README.md) · [Real-image transfer pilot](reviews/distance/real/README.md)
- [Review, literature and research direction](reviews/README.md) · [Gallery coverage experiment](reviews/intervention/README.md) · [Conditional use of reference views](reviews/routing/README.md)
- [Paired updates and short training trials](reviews/transfer/README.md)
- [E1 and E2 on frozen embeddings](reports/digiface/connectivity/README.md) · [Matched cosine protocol](CONNECTIVITY.md)
- [77-epoch results and score analysis](reports/digiface/positive77/README.md) · [Protocol](POSITIVE77.md) · [Literature review](POSITIVE_LITERATURE.md)
- [Compare residual diffusion with a cosine-only control](reports/digiface/residual/README.md) · [Reproduce the experiment](RESIDUAL.md)
- [Inspect the results and vector diagnostics](reports/digiface/README.md)
- [Preview or run Dynamic Diffusion Regularization](DYNAMIC.md)
- [Reproduce the fixed 30- and 77-epoch evaluation](studies/README.md)
- [Move private data and checkpoints to another machine](TRANSFER.md)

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
- **Split access.** Training reads only `train` and `val`. Evaluation with `--test` checks all three splits. Keep the dataset path unchanged for resume. When evaluating downloaded checkpoints, use `--data-root data/face-pilot-v1` to point to the matching local copy. Evaluation verifies the training and validation fingerprints.

### DigiFace pilot

Obtain the first 72-image-per-identity archive from [Microsoft DigiFace-1M](https://github.com/microsoft/DigiFace1M) under its research agreement. Place `subjects_0-1999_72_imgs.zip` in `data/digiface1m/archives/`. The following preparation command checks the archive against the local pilot digest, checks for duplicate RGB images, and writes a split manifest. Run it only once per output directory.

```powershell
python -m face.prepare_digiface --seed 2026
python -m face train --config face/configs/pilot.json --experiments A0 A5 --seeds 42 --device cuda --set data.root=data/face-pilot-v1 --set data.cache_rgb=true --set train.workers=0 --set train.batches_per_epoch=150 --set train.epochs=12 --output runs/first-shot
python -m face evaluate runs/first-shot/A0/seed-42/best.pt runs/first-shot/A5/seed-42/best.pt --device cuda --output runs/first-shot/validation.json
```

The pilot samples 32 images for each of 1,400 training identities and 10 images for each of 300 validation and 300 test identities. Sampling is balanced across four consecutive blocks of 18 source indices. Each model draws 230,400 training examples with replacement across batches. Select checkpoints by validation EER from epoch 3 onward. Leave the test identities unused for model selection.

`data.cache_rgb=true` retains the original decoded pixels in host memory, about 1.68 GiB per worker process for the pilot training and validation images. Flips still happen at sampling time. Use zero loader workers on Windows to avoid copying the cache to spawned processes. Caching is disabled by default.

### Matched comparison

The full comparison uses 30 epochs of 150 batches, the same split for every method, and training seeds 42, 43 and 44. Each trial covers 576,000 sample draws including the two shared ArcFace epochs. Every batch still contains 16 identities with 8 images each. The model starts from scratch. A0 is the unmodified ArcFace objective with the same encoder, sampler, augmentation, optimizer and learning-rate schedule used in the other seven trials.

On an eight-GPU Linux host, start one independent process per method from the repository root. Prepare the DigiFace split first. Use a new output directory for every comparison.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p runs/matched/logs
for i in {0..7}; do
  CUDA_VISIBLE_DEVICES=$i python -u -m face.matched \
    --worker "A$i" --seeds 42 43 44 --config face/configs/pilot.json \
    --set data.root=data/face-pilot-v1 --set data.cache_rgb=true --set train.workers=0 \
    --set train.batches_per_epoch=150 --set train.epochs=30 --output runs/matched \
    > "runs/matched/logs/A$i.log" 2>&1 &
done
wait
```

The first three workers each train one seed through epoch 2 with the full 30-epoch cosine schedule. Every worker verifies that seed's checkpoint digest and restores the same encoder, classifier, momentum, AMP scaler and scheduler before epoch 3. Each trial records the shared digest in `run.json` and includes the two original warmup logs. This matches the initial state while allowing GPU computations after the branch to differ. The remaining 28 epochs run independently. Validation EER selects from epochs 3–30, with ties going to the earliest eligible epoch. Final-epoch validation metrics provide a separate check of learning progress.

The primary comparison is test TAR at thresholds selected on validation for FAR 0.1%. Report the measured test FAR alongside it. Secondary operating points use FAR 0.01% and 0.001%. Compare changes within each seed. The A7 versus A5 comparison also changes the walk lengths, so isolate that factor in a separate matched-steps run before making a causal claim about transfer to one hop.

### Longer ArcFace comparison

The [benchmark plan](BENCHMARK_PLAN.md) separates the synthetic study, transfer to real evaluation sets and a reproduction of the original ArcFace setup.

The long study runs A0, A3, A5v2, A6 and A7 for seeds 42, 43 and 44. It uses the same pilot training data, initialization procedure, batch shape and starting learning rate. Every trial starts from a fresh two-epoch ArcFace prefix for that seed, using the full 77-epoch cosine schedule from step one. The earlier 30-epoch schedule has already reached zero learning rate.

Each path has 77 × 150 batches × 128 images, equal to 33 times the size of the 44,800-image training set. This approximates the image exposure of the CASIA experiment in [ArcFace, Table 1 and training details](https://openaccess.thecvf.com/content_CVPR_2019/papers/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.pdf#page=5). Sampling repeats images across batches. The dataset, model, optimizer steps and learning-rate schedule differ from those in the paper.

For hard teacher T and student S at each step, let M be the negative log of S's mass on the anchor's identity. A5v2 uses M + 10 × (KL(T ‖ S) − M). This keeps the A3 mass coefficient intact and upweights the conditional KL. The outer weight still ramps to 0.05. Compare A5v2 against A3 to measure the additional geometry term. A5v2 belongs to this separate study, so the original A0–A7 panel is unchanged.

Launch from the repository root on a host with a shared output filesystem. Each worker claims ready trials using exclusive file creation. Use a new directory for each study and set the worker count to the available GPUs.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
workers=8
mkdir -p runs/face-long/logs
for ((i=0; i<workers; i++)); do
  CUDA_VISIBLE_DEVICES=$i python -u -m face.long_study \
    --worker "$i" --workers "$workers" --data-root data/face-pilot-v1 \
    --output runs/face-long/results > "runs/face-long/logs/worker$i.log" 2>&1 &
done
wait
```

Compare the exact final `last.pt` snapshots at epochs 77 and 30 on the same untouched evaluation identities. Keep the original per-epoch validation curves separate from final calibration and testing. Report the measured test FAR alongside TAR and compare each candidate with the matching 77-epoch A0. Use the existing `face resume` command for an interrupted branch with a complete `last.pt` and unchanged configuration. Resume does not recreate an external archive or change the training horizon.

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
