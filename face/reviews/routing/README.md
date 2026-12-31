# Should a face verifier consult its gallery for this pair?

## One decision before scoring

An auxiliary gallery can support the wrong person. The [one-slot intervention](../intervention/README.md) changed matched accuracy even though the candidate images were unchanged. We tested a simple response. Take the second-largest cosine of each endpoint to the reference images. Use a gallery rule only when **both** exceed the strict boundary estimated on unrelated references. Otherwise keep the ArcFace decision.

The [discovery plan](../ROUTING_PLAN.md) fixed a 1% upper limit on endpoint passes in the External calibration gallery. The resulting cutoff 0.5254714114018662 admitted 115 of 11,520 calibration endpoints. This is a proxy for having at least two useful views. It can admit lookalikes and near duplicates. It uses no reference labels during scoring.

Each gallery rule has its own [part 4 Covered threshold](../intervention/paths/rates.csv), calibrated at target FAR 0.1% before gating. The fallback uses the original direct cutoff 0.41270699725789. These same thresholds apply to every gallery. Selection can change the achieved FAR even when both component scores have been calibrated.

**Discovery on part 4.** With half the endpoint identities represented, [routed symmetric H3](discovery.csv) reached 89.36% TAR at 0.09514% FAR. Direct cosine gave 87.31% at 0.10180% FAR. The identically routed weighted centroid gave 88.80% at 0.09242% FAR. The gap between the two reference scores warranted checking equal false accepts on different people.

## Frozen replication on 1,600 different people

The [plan committed before scoring](../ROUTING_REPLICATION.md) assigned ten separate groups of 160 DigiFace identities each. Every group supplied 80 endpoint identities and 80 potential donors. A person never crosses panels. Within a panel the 960 endpoints, genuine pairs and impostor pairs stay fixed. The 640 extra images cover all 80 identities, 40 plus 40 donors, or 80 donors only. The model was the same seed 43, epoch 77 ArcFace A0. The inventory checks covered 9,600 distinct identities and 172,800 distinct decoded images. The last 400 subjects remain unused.

Each condition has 105,600 genuine and 9,100,800 impostor **directed** comparisons. Reversing a symmetric pair counts twice. A panel is the unit of the sign test. Overlapping pairs do not provide independent evidence.

### Fixed decisions and matched ROC

Each entry gives **fixed TAR / fixed FAR / matched TAR**, all in percent. The first two values use the part 4 thresholds unchanged. For the third, freeze the fallback decisions and allow the gallery method the same number of routed false accepts as direct cosine within that panel. Reject all boundary ties. This last column uses evaluation labels and is never a deployment cutoff.

| Rule | Covered | Half | External |
| --- | ---: | ---: | ---: |
| Direct cosine | 88.485 / 0.10258 / 88.485 | 88.485 / 0.10258 / 88.485 | 88.485 / 0.10258 / 88.485 |
| Weighted centroid | 91.157 / 0.06646 / 91.528 | 89.782 / 0.09949 / 89.763 | 88.481 / 0.10261 / 88.489 |
| H3 | 87.903 / 0.03866 / 90.613 | 88.144 / 0.08777 / 89.390 | 88.486 / 0.10261 / 88.489 |
| Symmetric H3 | 92.159 / 0.08103 / 92.316 | 90.366 / 0.10283 / 90.383 | 88.489 / 0.10261 / 88.489 |
| H3 divided by candidate mass | 90.301 / 0.02077 / 92.438 | 89.358 / 0.08410 / 90.392 | 88.489 / 0.10272 / 88.489 |
| Normalized H4 | 90.312 / 0.02121 / 91.769 | 89.311 / 0.08525 / 89.994 | 88.489 / 0.10261 / 88.485 |

At the fixed thresholds symmetric H3 used the gallery for 94,352 genuine comparisons in Covered, 46,998 in Half and only 290 in External. Relative to cosine it recovered 3,952 genuine comparisons and lost 72 in Covered. In Half it recovered 2,016 and lost 30, at a cost of 22 additional false accepts. In External it gained four genuine accepts and made two additional false accepts. Fallback limits damage here without guaranteeing it will always do so. All matched comparisons used exactly 9,336 false accepts.

### What the planned tests say

The directional one-sided sign tests compare symmetric H3 against the named control at the **matched** budget, with Holm adjustment across four comparisons. Effects are mean panel differences in percentage points. The p-values describe the direction of effects. They do not give uncertainty intervals on magnitude.

| Gallery | Control | Difference (pp) | Positive / tied / negative | Adjusted p |
| --- | --- | ---: | ---: | ---: |
| Covered | Direct cosine | +3.831 | 10 / 0 / 0 | 0.00391 |
| Covered | Routed centroid | +0.788 | 10 / 0 / 0 | 0.00391 |
| Half | Direct cosine | +1.898 | 10 / 0 / 0 | 0.00391 |
| Half | Routed centroid | +0.619 | 10 / 0 / 0 | 0.00391 |

The preselected symmetric score beat both controls. The degree-removed score was slightly higher at the matched budget and weaker at the frozen cutoff. This difference illustrates the risk of choosing a rule by ranking alone.

### How much does the third hop add?

A [post-hoc depth check](depth/rates.csv) reused the same panels after the main tests. It held endpoint links, gate, degree scaling and calibration protocol fixed. With the [path notation](../path_math.md), multiply either the two-hop or three-hop symmetric core by the geometric mean of endpoint masses. H2 uses overlap between endpoint neighborhoods. Only H3 traverses a reference-to-reference edge. Both scores depend on reference degrees. The static version removes all query contributions to reference degrees.

| At 9,336 false accepts | Covered TAR | Half TAR | External TAR |
| --- | ---: | ---: | ---: |
| Weighted centroid | 91.528% | 89.763% | 88.489% |
| Symmetric H2 | 92.201% | 90.333% | 88.489% |
| Symmetric H3 | 92.316% | 90.383% | 88.489% |
| Static H2 | 92.167% | 90.278% | 88.489% |
| Static H3 | 92.424% | 90.424% | 88.489% |

**Most of the gain over centroid was available at two hops.** The third hop added 0.116 points on Covered (nine panels up, one tie) and 0.049 on Half (six up, one tie, three down). The static increment was 0.258 and 0.146 points. At the original fixed cutoffs, static H3 lost 0.155 points relative to cosine on External, despite a small reduction in false accepts. A batch-independent rule is feasible but still needs calibration checks. These exploratory rows have no planned significance claim. [Panel counts](depth/panels.csv) · [Depth scorer](../../studies/routing_depth.py)

### Checks and scope

- The [CPU primary run](cpu/rates.csv) and [CUDA replay](cuda/rates.csv) use the same image digest and checkpoint. CPU used channels-last FP32 and CUDA used the discovery settings with cuDNN TF32 allowed. The maximum absolute embedding coordinate difference was 0.00717. CUDA matched 9,334 false accepts and reproduced the direction in every panel for all four contrasts. Its symmetric H3 advantage over centroid was 0.792 points on Covered and 0.619 on Half. This is a numerical robustness check on the same people.
- The full H3 reference degrees depend on all endpoints in the current batch. This is a transductive score. A [separate batch-independent check](static.md) on the earlier part 4 panels gave nearly identical matched TAR with full coverage, but the advantage over centroid shrank to 0.09 points with half coverage. The part 5 static comparison above was added after seeing the primary results.
- The test fixes the number of extra views, gallery size and data source. Eight views of every represented identity are a strong assumption. A mixed unlabeled gallery setting also differs from a labeled template system. The detector and covered cutoff may fail as the number of candidates, quality or acquisition conditions change.

[CPU panels](cpu/panels.csv) · [Primary tests](cpu/primary.csv) · [CPU provenance](cpu/metadata.json) · [CUDA panels](cuda/panels.csv) · [Replay tests](cuda/primary.csv) · [CUDA provenance](cuda/metadata.json)

## Reproduce

Use fresh output directories with the original private pilot data, the [E1/E2 cache](../../CONNECTIVITY.md), five DigiFace archives and the fixed A0 checkpoint. Start at the repository root. Use two BLAS threads for score computation. The CPU extraction sets its own five PyTorch threads.

```sh
python -m face.studies.routing --cutoffs face/reviews/intervention/paths/rates.csv
python -m face.studies.routing_static --output runs/face-review-v1/static.csv
python -m face.studies.routing_data
python -m face.studies.routing_replication
python -m face.studies.routing_depth
python -m face.studies.routing_data --device cuda --output runs/face-review-v1/replay_data
python -m face.studies.routing_replication --root runs/face-review-v1/replay_data --output runs/face-review-v1/routing_replay
```

The last two commands are the optional backend check. Publish aggregate CSVs and metadata only. The arrays stay private.
