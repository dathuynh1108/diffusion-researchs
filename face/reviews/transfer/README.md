# Does the choice of training triples improve an ArcFace update?

The [one-step plan](../TRANSFER_PLAN.md) asks whether gallery evidence can select useful updates for a verifier that will have no gallery at inference. The [short continuation](../SHORT_PLAN.md) tests accumulation. Both use seed 43 and development identities only for readout. The effect of a training selector and the effect of using extra views to score a pair are different quantities.

## 540 paired updates

There are 18 episodes at each of three checkpoints, with ten branches per episode. Across episodes, 288 training and 288 development identities contribute, with no repeats within each split at a given stage. The same episodes recur across stages. Epochs 2 and 77 are from the long study and epoch 30 is the final checkpoint of a separate shorter schedule. The 30-epoch checkpoint is **not** an intermediate checkpoint from the long run.

All branches use the same 128 endpoints and the same saved model, normalization buffers and SGD state. For each anchor, mine the worst genuine and closest impostor by cosine. Restrict to the four smallest margins per identity. An auxiliary branch picks two of these four. Reference rules prefer the largest lower margin across two draws of additional views. A labeled class mean is a privileged control. The training label always determines the correct ordering. The graph selects examples and has no gradient. One softplus ranking term supplies 10% of the ArcFace gradient norm before clipping. The baseline has no auxiliary. All updates use LR 0.01 for the probe even if the saved schedule has ended.

**Mean development margin change vs the ArcFace update, in millionths of cosine.** Each number is the paired change in the hardest genuine score minus the nearest impostor score, using indices fixed before the step. Larger is better. Each cell averages 18 episode differences. A value of 800 is a change of 0.000800. This endpoint does not measure verification TAR.

| Selector | Epoch 2 | Epoch 30 | Epoch 77 |
| --- | ---: | ---: | ---: |
| Uniform within the eligible four | +910.3 | +36.9 | +5.0 |
| Hardest direct pairs | +794.3 | +24.5 | −0.9 |
| Weighted centroid | +794.0 | +24.6 | +1.9 |
| Labeled class mean | +834.7 | +40.1 | +6.3 |
| H2 | +827.0 | +45.7 | +5.4 |
| H3 | +799.3 | +38.0 | +4.2 |
| Symmetric H3 | +803.3 | +17.4 | +0.6 |
| Normalized H4 | +783.7 | +51.6 | −1.3 |
| Rewired H3 | +802.5 | +40.0 | +4.0 |

- At the early checkpoint, H3 beat ArcFace in all 18 episodes. Uniform selection did too. H3 minus centroid was +5.2 with a paired 95% interval of [−151.3, +136.4]. In this early model **none** of the 1,152 eligible triples had the correct H3 ordering on both reference draws. Labels still made the auxiliary direction valid.
- At epoch 30, H4 beat direct hard selection by +27.1 [+2.8, +51.0] and centroid by +26.9 [+13.8, +39.7]. These are exploratory pointwise intervals. Neither advantage persisted across the other snapshots.
- At epoch 77, centroid, H2, H3, symmetric H3 and H4 correctly ordered all 1,152 eligible triples on both draws. H3 and centroid selected only 49.3% of the same triples. Yet the H3 advantage over centroid was +2.4 [−11.4, +16.2]. H3 moved margins on the original endpoints by +1,513.2 relative to A0, on separate views of those people by +181.1 and on development people by +4.2 [−13.2, +23.8]. High teacher accuracy leaves the downstream utility of the selected example uncertain.
- The H3 minus rewired changes were −3.2, −1.9 and +0.2 across these checkpoints. Rewiring made recognition much harder for the selector, yet the training update already knew the correct direction from the label. The rewired control selected examples using a different criterion and retained the full label signal.

Every within-episode starting ArcFace loss and gradient norm matched across branches. The rewired graph preserved binary degrees and matched reference strengths to relative error below 1e−10. Bootstrap intervals resample **episodes** 5,000 times. They describe sampling under one frozen checkpoint and a single update scale, with no multiplicity adjustment. The observed change after re-mining is included in the detailed table. The training gate requiring consistent benefit over A0, direct hardness and weighted centroid did not pass.

[All updates](updates.csv) · [Teacher agreement and overlap](choices.csv) · [Paired contrasts](transfer.csv) · [Checkpoint and runtime provenance](metadata.json)

## Accumulation and reproduction

[Sixty consecutive updates](short/README.md) also failed the escalation criterion. Symmetric H3 and weighted centroid each gave 75.422% TAR at the same 1,117 false accepts. The two runs were defined before scoring their respective outcomes. They share development people.

From the repository root, with the private pilot splits and checkpoints from the original runs, use a fresh output path for each study.

```sh
python -m face.studies.transfer_trial --device cuda
python -m face.studies.transfer_short --device cuda
```

The [one-step driver](../../studies/transfer_trial.py) pins the three checkpoints and the input fingerprints. The [selection code](../../studies/transfer_select.py) and [step implementation](../../studies/transfer_step.py) are shared with the [continuation](../../studies/transfer_short.py). All comparisons ran locally in FP32 with TF32 disabled. No new model was selected or exported.
