# Benchmark plan for identity-guided face verification

The main question is whether the graph objective improves a normalized cosine verifier on unseen identities at a fixed false accept rate. A second question is whether longer training by itself explains the result. Each comparison needs an ArcFace run with the same data and training budget.

## Which evidence supports which claim?

| Claim | Controlled experiment | Limits |
| --- | --- | --- |
| The objective helps in the current synthetic setting | Train A0 and every candidate on the same DigiFace training identities. Evaluate them on the same untouched synthetic identities. | A single synthetic split measures performance under one identity and image distribution. |
| Synthetic training transfers to real faces | Keep the trained encoders frozen. Evaluate A0 and the candidate on the same permitted, real-image verification benchmarks. | Test performance alone says little about training with real images. |
| The objective also helps when trained on real images | Train a new A0 and the selected candidate on the same authorized MS1MV2 release or another documented real dataset. Match preprocessing, sampling, updates and evaluation. | Report the dataset, backbone and recipe actually used. |
| The method improves on the published ArcFace setup | Reproduce the relevant original baseline closely, then add the intervention. Document every deviation and include the original published row separately. | Quoted historical results and reimplemented results belong in distinct rows. |

The original paper's 99.83% is verification accuracy for the ResNet-100 model trained on MS1MV2 and evaluated on LFW. It is a reference for that protocol. Comparing it directly with a synthetic low-FAR TAR would conflate metrics, models and datasets. See [Deng et al., CVPR 2019, training details and Table 4](https://openaccess.thecvf.com/content_CVPR_2019/papers/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.pdf#page=6).

## Current long study

1. Keep the training split at 1,400 identities × 32 images, with 300 × 10 development images from other identities for the training curves. Use seeds 42, 43 and 44. Train A0, A3, A5v2, A6 and A7 from a shared two-epoch ArcFace prefix per seed. Hold the random horizontal flip policy, P = 16, K = 8, iResNet-18, 512-dimensional embedding, ArcFace margin 0.5, scale 64 and optimizer fixed.
2. Use the final checkpoint of each 77-epoch schedule. Also measure the corresponding final 30-epoch checkpoints for A0, A3, A6 and A7. The shorter schedules decay faster, so the difference measures the combined effect of duration and learning-rate schedule. A5v2 has no matched short run. The hard teacher in the earlier panel assigned a different weight to the conditional term.
3. Reserve a fresh calibration cohort and a separate fresh test cohort, each with 500 identities × 10 images from DigiFace subjects 2000–3999. Shuffle identities once with split seed 2027 and check for identifier and decoded-image overlap with all previous pilot images. Keep both cohorts outside the training loop.
4. Use all 22,500 genuine and 12,475,000 impostor pairs per fresh split. Set the primary cosine threshold on calibration at FAR 0.1%. Freeze it for test. Report test TAR with measured FAR, plus secondary targets 0.01% and 0.001%. Report EER and a secondary balanced accuracy at a separate threshold maximizing calibration balanced accuracy. These cutoffs address different operating costs.
5. Compare each candidate with the same-seed 77-epoch A0. For A3, A6 and A7, subtract the 30-to-77 change of A0 from each method's 30-to-77 change. For A5v2, compare with A3 to isolate the extra conditional term. Report individual seed results and 1,000 paired bootstrap draws with independent calibration and test identity samples. Recalibrate for every draw. The intervals condition on the trained seeds and are pointwise.
6. Freeze the endpoint before testing. A diagnostic test ROC at a common impostor count can help interpret threshold drift. Never reuse its thresholds for deployment. Any future tuning informed by this panel needs an independent confirmation set.

## Next study if evidence warrants scaling

Start with A0, the most promising variant and the closest mechanism control. Use a predeclared primary outcome and a practically meaningful gain based on the application. Check paired uncertainty, direction across seeds, actual false accepts, evaluation cost and ranking at comparable false accept counts. Treat gains dependent on one seed, one threshold or a more permissive cutoff as exploratory.

### Isolate sampling and teacher effects

| Comparison | Change only | Question |
| --- | --- | --- |
| Standard ArcFace vs A0 with P×K | Image sampler | Does identity-balanced batching explain part of the improvement? |
| A0 with P×K vs selected objective | Auxiliary loss | Is there added value beyond matched ArcFace? |
| A2 vs A3 | Walk lengths | Do longer walks improve on one hop? |
| A3 vs A5 vs A5v2 | Conditional coefficient 0, 1, 10 | Does geometry add value with the mass term fixed? |
| A5 vs A6 | Cross-identity edge weight | Does a soft teacher help? |
| Matched multi-hop vs direct student | Prediction depth | Use the same steps 2–4, teacher, diagonal policy and row normalization. A7 vs standard A5 alone changes multiple factors. |

For every matched comparison, keep the backbone, input size, alignment, training release, image filtering, augmentation, classifier, sampled identities, optimizer, global batch, update count and inference protocol identical. Give baselines a comparable tuning budget. Report time, peak GPU memory, throughput on comparable hardware and measured optimizer updates. Retain component gradient norms, clipping frequency, graph leakage and effective neighbor counts. Test with the graph removed at inference, using the same cosine scorer.

### MS1MV2 data audit and sampler controls

The local `faces_emore.zip` archive matched the Google Drive SHA-256 digest and passed ZIP CRC checks. Its 112 × 112 RecordIO training index has a metadata row at key 0 and 85,742 contiguous identity ranges covering 5,822,653 images. Identity sizes range from 2 to 602. The following counts come from those ranges, before any additional exclusions for overlap or bad images. The per-identity counts describe this archive only. They do not measure label quality.

| Distinct images required per identity | Eligible identities | Eligible images | Excluded identities | Excluded images |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 85,742 | 5,822,653 | 0 | 0 |
| 4 | 85,402 | 5,821,758 | 340 | 895 |
| 8 | 83,757 | 5,812,591 | 1,985 | 10,062 |
| 16 | 78,944 | 5,756,223 | 6,798 | 66,430 |

The current sampler skips identities with fewer than K distinct images. For K = 8, compare the graph method with A0 on exactly the same eligible classes and use the same class remapping. To isolate sampler effects, include ordinary image-sampled ArcFace on that filtered set. Keep an additional full-release ArcFace reference separate. A K = 2 design retains every identity, but gives each anchor only one distinct positive, so it offers little scope for one-hop teacher geometry. Report how any later filtering changes these totals.

The archive is staged for research. A RecordIO reader or a verified conversion is still needed for the current folder loader. Record channel order, index handling, label mapping and split checks. Keep the raw data and the local manifest under ignored `data/ms1mv2/`.

### External evaluation

- **Synthetic-to-real transfer.** Follow the official pair lists and fold definitions for permitted LFW, CFP-FP, CPLFW, AgeDB-30 and CALFW datasets. Report per-benchmark verification accuracy with the prescribed validation procedure. These benchmarks cover different pose and age distributions. See [Bae et al., WACV 2023, evaluation protocol](https://openaccess.thecvf.com/content/WACV2023/papers/Bae_DigiFace-1M_1_Million_Digital_Face_Images_for_Face_Recognition_WACV_2023_paper.pdf#page=5).
- **Strict verification.** Where authorized, include IJB-B or IJB-C 1:1 template verification. Use the official template and pair metadata and document alignment, pooling, and any quality weighting. Report TAR at predetermined FAR targets only where pair counts support them. A single high LFW accuracy would leave the low-FAR hypothesis unresolved.
- **Real-data training.** Confirm that the chosen dataset, training use and intended publication are permitted. Audit train/evaluation identity overlap, record image preprocessing and report any unavailable overlap information. Check the [InsightFace dataset listing](https://github.com/deepinsight/insightface/tree/master/recognition/_datasets_#ms1m-arcface-85k-ids58m-images-57) and [license terms](https://github.com/deepinsight/insightface#license). MS1MV2 is a derivative of MS-Celeb-1M. Microsoft [retired the original database in 2019](https://www.judiciary.senate.gov/imo/media/doc/2023-09-12_pm_-_qfr_responses_-_smith.pdf#page=1). Public file access alone does not establish rights for every use.
- **Replication budget.** For the original MS1MV2 setting, target ResNet-100, batch 512, 180,000 iterations with drops at 100,000 and 160,000. This is about 92 million training examples. A smaller backbone can first test the mechanism at lower cost. Evaluate both the matched baseline and the candidate on the exact same test inputs and keep literature rows labeled as reported.

## Publication checklist

Archive the split metadata, hashes, seeds, model configuration, training and evaluation code revisions, checkpoint rule, paired intervals and failure cases. Include negative findings. State which comparisons were selected after inspecting earlier experiments. Keep identities, images, face embeddings, checkpoints and restricted benchmark files out of the public repository.

Keep an immutable local snapshot under `runs/benchmarks/` for each completed comparison. Record the training and evaluation datasets separately. The original 300-identity DigiFace test and the new 500-identity test are two cohorts from one dataset. Use the second cohort alone for the 30-versus-77 comparison. When adding other datasets, follow their own protocols and give each dataset its own result column. Keep calibration targets, achieved FAR and paired differences available alongside the summary.
