# Replication criteria for the hidden-order test

We chose the secondary task after viewing the first verification results. Before computing any replication scores we fixed a second panel of 2,000 MS1MV2 labels at positions [5,760, 7,760) in the same permutation, with the next 240 as replacements. Preserve both the first draw and its split. Both panels come from one source. A different nominal label does not guarantee a different person.

## Primary effect

For MobileFaceNet, estimate the difference in the fraction of correctly ordered B pairs using the previous **same-person A contrast** versus a **shared order predictor**. Use the original first 500 labels for fitting, no retuning. The shared predictor uses a ridge model with kernel

$$
K((m,d),(n,e))=(1+m^\top n)\,d^\top e,\qquad \alpha=(K+I)^{-1}\mathbf{1}.
$$

Each training contrast has positive order by convention. A reversal negates both features and target. At evaluation a positive inner product with the reference, or a positive model score, supports the true order. Count ties at half. This is equivalent to hiding order with a fair coin because every tested score changes sign on reversal. No confidence, landmarks or pose metadata for B enter its order score after endpoints have been selected. Each person contributes one A-to-B decision. Report both counts and a 95% paired person bootstrap interval for their difference, with fit held fixed. A positive lower endpoint supports a repeatable within-label ordering advantage for these models.

## Controls and limits

- Include directions from the nearest different label by independent static images and an alternate label matched by A-side geometry and embedding span. Include the global average, combined score with the original calibration coefficient, A0 and the original prespecified support slices from the discovery order test. The original selection rule and subgroups remain unchanged.
- Give the shared model a stronger second chance by fitting on all 2,000 initial labels. Include an even stricter B-only orientation benchmark with the same ridge kernel extended to a quadratic dependence on the midpoint, replacing the midpoint factor by its square. These comparisons are secondary.
- Include same-person verification at the original 0.1% calibration target and a stricter 0.01% exploratory target. Use the first panel's 500 calibration labels and frozen .1 coefficient. Compare at the same test impostor budget separately. Report the unsorted pair control using the absolute direction dot at the same weight. Order recovery with identity supplied does not by itself imply verification utility.
- Complement same-person order accuracy as a sign check for a reversed A. A persistent effect cannot isolate anatomy, camera, alignment, interval coverage or stable appearance. No new backbone training or multiple independent population claims.
