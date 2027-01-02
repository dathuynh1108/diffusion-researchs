# Diffusion research

[**Face research status**](face/DIRECTIONS.md) · Open questions, baselines and closed experiments

**[Predicting within-person change from convolutional channels](face/reports/digiface/transfer/README.md)** · [Reproduction](face/reports/digiface/transfer/REPRODUCE.md) · [Matched error counts](face/reports/digiface/transfer/tail/README.md)

A one-pass 512-D residual model gained 1.80 percentage points in log-TAR on MUCT over WCCN with identical training images, including a 1.53-point gain when holding out cameras. On FEI the main difference was −0.48 points. The prespecified two-dataset criterion failed. MUCT false match rates still exceeded the 0.1% calibration target.

**[Which changes in a face embedding predict mistakes across cameras?](face/reports/digiface/pose/README.md)** · [A7 and pose](face/reports/digiface/pose/TEACHER.md) · [Reproduction](face/reports/digiface/pose/REPRODUCE.md)

With each MUCT camera held out in turn, a 512-D metric fit on original and mirrored training images gained 3.27 percentage points in log-TAR over within-class covariance normalization on original images. A matched crop augmentation came within 0.37 points. At the transferred threshold, mean FMR rose from 0.128% to 0.144%. The adapted metric lost to raw ArcFace on DigiFace. These results concern camera adaptation with 69 labeled people and one encoder pass at inference.

[Flip agreement at inference](face/reports/digiface/quality/README.md) · [Hard-pair loss, exposure and ensemble controls](face/reports/digiface/quality/EVIDENCE.md)

**[When does a compact graph help face verification?](face/reports/digiface/camera/README.md)** · [Research gap](face/reports/digiface/camera/PRIOR.md) · [Reproduction](face/reports/digiface/camera/REPRODUCE.md)

On two DigiFace panels with equal image frequencies, the 128-D graph improved log-TAR over WCCN by 0.486 and 0.470 percentage points overall. It lost on same-block pairs. Against validation-selected uniform averaging over 15 neighbors it gained 0.165 points on part 5. A real-camera test on MUCT found no verification gain. This closes the multi-step teacher and direct transfer trials.

[**Compact face verification with a train-only graph**](face/reports/digiface/metric/README.md) · [Locked design](face/METRIC_PLAN.md) · [Export and replay](face/reports/digiface/metric/REPRODUCE.md)

On 400 reserved DigiFace identities the 128-D head gained 0.344 percentage points in log-TAR over 512-D ArcFace. Its advantage over WCCN reversed between cross-block and same-block pairs. The compressed model lost accuracy on real CFP features.

[**Does conditional KL predict who benefits from graph supervision?**](face/reports/digiface/risk/README.md) · [Evidence and related work](face/reports/digiface/risk/PRIOR.md)

[**Late graph supervision on three DigiFace panels**](face/reports/digiface/activation/README.md) · [Replacing photos while keeping identities fixed](face/reports/digiface/activation/PHOTOS.md) · [Reproduction](face/reports/digiface/activation/REPRODUCE.md)

[**Earlier DigiFace study with 28 trained encoders**](face/reports/digiface/image/README.md) · [Teacher gradients by epoch](face/reports/digiface/image/MECHANISM.md) · [Reproduction](face/IMAGE_STATUS.md)

Keeping the conditional graph loss after epoch 30 raised verification TAR by 0.163 percentage points on one panel and 0.020 on another. The full schedule did not improve on ArcFace. A one-image encoder and cosine suffice for evaluation.

[**Single-image face verification with a training-only graph**](face/reviews/teacher_study/SINGLE.md) · [Locked experiment](face/reviews/teacher_study/SINGLE_PLAN.md) · [Reproduce](face/reviews/teacher_study/REPRODUCE.md#compact)

[Teacher signal, partial gallery coverage and new CFP experiments](face/reviews/teacher_study/README.md) · [Matched error counts](face/reviews/teacher_study/AGREEMENT.md) · [Literature and open questions](face/reviews/teacher_study/SOURCES.md)

| Project | Research question | Status |
| --- | --- | --- |
| [Face verification](face/README.md) | Can multi-hop graph diffusion improve cosine verification for identities unseen during training? | ArcFace A0–A7 implemented with a [DigiFace pilot](face/README.md#digiface-pilot) and a [matched three-seed comparison](face/README.md#matched-comparison). |

The face project includes [DigiFace results and vector diagnostics](face/reports/digiface/README.md), a [dynamic regularization experiment](face/DYNAMIC.md) and [instructions for another machine](face/TRANSFER.md).

Keep face images, embeddings, weights and private run directories out of Git. The published report contains aggregate statistics and a chart.
