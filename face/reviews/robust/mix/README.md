# When one enrollment photo belongs to another person

**The full score accepted all eight held-out photos from both labels on 2,034 of 3,999 mixed templates.** The same count was zero with the original enrollment. The owner’s high acceptance rate can be misleading here. When a record contains one image from each person, an order-invariant score has no information about which photo belongs in the record.

## Paired enrollment error

This exploratory stress test reuses the [previous two-photo panel](../../local/AXIS_PLAN.md) and frozen MobileFaceNet. The new audit roster was untouched. Of 4,000 nominal MS1MV2 labels, 3,999 qualified for the earlier extent rule. From the first eight photos, the rule takes the two usable images with the smallest and largest absolute nose offsets. All eight remaining photos are separate single-image probes.

We kept the clean record and created one paired mixed record for each label. A fair coin chose one of each record’s two selected photos to release. A random permutation with no fixed points reassigned those photos to the vacant slots, with no duplication, dropping or similarity matching. Seed 1949 fixed this assignment. The **owner** is the record label, the **donor** is the other label contributing a photo, and the **unrelated** group contains the 3,997 remaining labels. The clean comparison uses the same donor and unrelated groups. Mixing occurs after selection.

We used the published [calibration cutoffs](../../local/axis/decisions.csv) without adjustment. Each score must strictly exceed its own cutoff. M is cosine to the normalized mean, C is the two enrollment images’ cosine, and D is the dot product with their unit difference. Spread uses M − 0.1 C. Full adds D². The clean run reproduced all three published genuine and false acceptance counts exactly.

## Conditional acceptance

Arrows show clean → mixed on identical probes. The last two columns give false accepts per million comparisons within their indicated populations. The all-impostor population includes the accidental donor.

| Rule | Owner (%) | Donor (%) | Unrelated per million | All impostors per million |
| --- | ---: | ---: | ---: | ---: |
| M | 97.80 → 73.08 | 0.016 → 73.87 | 93.55 → 27.30 | 93.56 → 212.07 |
| Spread | 97.99 → 84.16 | 0.013 → 84.46 | 96.29 → 263.26 | 96.30 → 474.44 |
| Full | 98.03 → 91.60 | 0.009 → 91.93 | 97.31 → 319.17 | 97.31 → 549.03 |

Both owner and donor have 31,992 comparisons. For Full, the mixed records admitted 29,305 owner probes and 29,410 donor probes. The number of false accepts among the 127,872,024 unrelated comparisons rose from 12,443 to 40,813. The effect extends beyond the mislabeled pair.

| Mixed templates accepting probes from both labels | M | Spread | Full |
| --- | ---: | ---: | ---: |
| At least one per label | 3,715 | 3,905 | 3,965 |
| At least four per label | 2,698 | 3,332 | 3,688 |
| All eight per label | 467 | 1,106 | 2,034 |

The [joint counts](joint.csv) require both labels to pass on the same template. Across [20 assignments](assignments.csv), Full accepted 91.54–92.18% of donor probes. Those repetitions checked only owner and donor rates. [Paired changes](summary.csv) include gains, losses and pointwise 95% intervals from 2,000 paired bootstrap draws of receiving templates, keeping their eight probes together. These intervals condition on the observed probe pool, assignment and fixed cutoffs. They omit uncertainty from shared donors, new probes and calibration.

## Illustrative 1% mixture

Suppose 1% of templates contain this error, each template receives equal traffic and each wrong-label comparison draws uniformly from the other 3,998 labels. The expected aggregate false accepts per million are **94.75 for M, 100.08 for Spread and 101.82 for Full**. For Full this adds 4.52 per million over clean enrollment. Just 2.30 of the 101.82 expected events come from accidental donors of mixed templates, since those comparisons occur with probability 0.01 / 3,998 under this traffic model.

The [projection](prevalence.csv) averages the observed clean and mixed rates with the specified weights. Neither the prevalence nor the traffic distribution was measured. All labels are nominal, pretraining overlap is unknown, and the simulation represents a single type of filing error. It motivates evaluating enrollment integrity separately from pooled verification performance.

Run `python -m face.studies.axis_mix --output runs/face-local-v1/mix_check` with the private replication cache and a fresh output directory. [Implementation](../../../studies/axis_mix.py) · [Synthetic tests](../../../tests/test_axis_mix.py)
