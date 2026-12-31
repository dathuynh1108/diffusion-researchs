# What does a change of view reveal about identity?

**An earlier pair of the same person helps order two unseen photos. Adding that direction to the mean did not improve verification on the second MobileFaceNet panel.** The most useful next experiment is to separate changes toward and away from frontal in independent recording sessions. Keep the encoder frozen.

[First protocol](PLAN.md) · [Replication criteria](REPLICATION.md) · [Change the reference side](SIDES.md) · [Cross-day test](days/README.md) · [Reproduce](REPRODUCE.md)

**Follow-up.** [Two-photo verification](../local/README.md) tests personal pose corrections and an order-invariant score on two further MS1MV2 panels. [Known angles](../local/turn/README.md) and [new recording days](../local/days/README.md) test where the signed model fails.

## Recovering a hidden order

Take two disjoint pairs A and B with the same nominal identity. Reveal which A photo has the larger horizontal landmark offset. Hide B's order. For each pair, define $m=\mathrm{unit}(x_1+x_2)$ and $d=\mathrm{unit}(x_2-x_1)$ using frozen recognition embeddings. A positive $d_A^\top d_B$ predicts the two pairs run in the same direction. Reversing a pair negates its difference while preserving its mean. This checks whether the direction **repeats when identity is given**. It does not select a person from a gallery.

The shared predictor sees B's mean and difference. It learns a linear and a mean-dependent bilinear term on separate labels. The combined rule adds the same-person dot product to that predictor with multiplier 4 for MobileFaceNet and .25 for A0, selected on the first calibration set. The wrong-person control chooses the nearest different label by cosine of six unused images per side. A second control reassigns A directions among labels matched approximately by offsets, detector scores and endpoint separation. Neither control uses B's hidden order.

| Order accuracy | MobileFaceNet first | MobileFaceNet second | A0 first | A0 second |
| --- | ---: | ---: | ---: | ---: |
| Evaluated labels | 1,000 | 1,999 | 1,000 | 1,999 |
| Nearest other person | 49.00% | 51.58% | 51.80% | 51.88% |
| Other person matched by geometry | 50.70% | 52.98% | 50.70% | 50.08% |
| Shared model, 500 fitting labels | 59.90% | 60.08% | 78.80% | 77.64% |
| Shared model, 2,000 fitting labels | — | 64.48% | — | 87.84% |
| Own A direction | 70.90% | 66.33% | 59.40% | 59.03% |
| Shared 500 plus own A | 73.30% | 69.43% | 79.40% | 78.19% |

The first order analysis was exploratory. We fixed the [primary replication](REPLICATION.md) before scoring new labels. MobileFaceNet's own reference beat the original shared model by **6.25 percentage points** on that panel, with 524 gains and 399 losses and a 95% paired interval of [+3.45, +9.25]. The larger shared fit narrowed this to **+1.85 points [−0.90, +4.85]**. A quadratic dependence on the mean gave the same total hits with different paired changes. A0 favored the shared model. A personal reference is useful against some controls. Its advantage over a stronger population model remains unresolved.

[First order results](scores/order.csv) · [Second order results](replica/order.csv) · [Paired comparisons](replica/comparisons.csv)

### Which part of the turn repeats?

An exploratory [three-view test](SIDES.md) holds the query fixed and changes the reference. Among 737 labels on the second panel with two sets of left, near-center and right images, MobileFaceNet recovered **67.50%** of orders using the corresponding half of the turn and **43.42%** using the other half. Both references pointed in the same horizontal direction. Across other people the values were 50.41% and 49.85%. On Pointing’04 even different people showed a substantial side effect. These results argue against representing the entire turn by one fixed direction.

The [MPIIFaceGaze check](days/README.md) used independent day blocks. Earlier references ordered later observations correctly 56.81% of the time using the same person versus 49.69% for other people, averaged over 15 participants. The same person can reuse a camera, and pose estimates disagree with the landmark ordering on 98 of 424 days. This limited cross-day evidence deserves more weight than another random image split when deciding what to test next.

## Does the signal fix actual mistakes?

For different templates, compare $M=m_A^\top m_B$ with $M+\lambda D$, where $D=d_A^\top d_B$. Verification tests a claimed match. Identification ranks the full gallery and searches both ways. These are separate from order recovery. Neither task supplies the query's identity at scoring time.

![First MS1MV2 panel. Change alone ranks the genuine template first 19.9 percent of the time with MobileFaceNet. Verification gains over averaging are uncertain.](evidence.png)

The [fit grid](scores/fit.csv) selected zero for MobileFaceNet. At the 0.1% impostor budget it accepted 497/500 genuine pairs for every weight through .2. We kept the smallest weight in a tie. A0 selected .05, yielding 107/1,000 genuine accepts versus 102 for the mean and 778 false accepts versus 773 at transferred cutoffs. Its paired TAR change interval was [−0.30, +2.00] points. The fixed .1 score below is a diagnostic carried over to the second panel.

| MobileFaceNet | First mean | First M + .1 D | Second mean | Second M + .1 D |
| --- | ---: | ---: | ---: | ---: |
| Genuine accepts, calibration target 0.1% FAR | 994 / 1,000 | 996 / 1,000 | 1,993 / 1,999 | 1,993 / 1,999 |
| False accepts at those cutoffs | 846 | 820 | 3,410 | 3,339 |
| Genuine accepts at the same test FA budget | 995 | 996 | 1,993 | 1,993 |
| Rank-one hits | 1,991 / 2,000 | 1,991 / 2,000 | 3,980 / 3,998 | 3,980 / 3,998 |

- **Small initial gain.** The fixed weight corrected two genuine decisions on the first panel. The TAR change interval spanned −0.10 to +0.50 points. On the second panel, all six genuine misses remained. Of 3,994,002 impostor comparisons, 362 false accepts were removed and 291 added. The paired change in FAR spanned −0.0096 to +0.0082 percentage points. The equal-budget comparison allowed 999 and 3,994 false accepts respectively.
- **Stricter target.** At a 0.01% calibration FAR target on panel two, genuine accepts changed from 1,985 to 1,984 and false accepts from 362 to 361. At exactly 399 false accepts, both scores recovered 1,985 genuine pairs. A0's equal-budget gains with .1 were nine genuine accepts at 3,994 false accepts and twenty at 399. The order-free control $M+.1|D|$ gained eighteen and seventeen on A0. There is no consistent case for requiring the sign.
- **Close calls.** Just six of 3,998 MobileFaceNet searches on panel two had a top-two mean gap below .005. The mean was right on two. Reranking those two candidates with the fixed sum corrected zero and broke zero. For A0 the mean got 46 of 767 close calls right. The fixed sum fixed 22 and lost 16 within that shortlist. Ground truth often lies outside the top two. A small gap does not imply a 50% baseline.
- **Use the available images.** Selecting the extremes examines eight crops to encode two. Encoding and averaging all eight on each side recovered 1,999/1,999 genuine pairs at the same test FA budget on panel two. It also ranked 3,997/3,998 probes first. This costs more inference and is a stronger practical reference when the photos are already available.

[First verification](scores/verification.csv) · [Matched budgets](scores/roc.csv) · [Identification](scores/identification.csv) · [Intervals](scores/uncertainty.csv) · [Support](scores/support.csv) · [Second verification](replica/verification.csv) · [Identification](replica/identification.csv) · [Intervals](replica/uncertainty.csv)

## Checks that changed the interpretation

- [Subtraction can reintroduce static identity](null_control/README.md). Subtracting a ridge prediction raised MobileFaceNet direction rank one from 19.90% to 34.35%. Shuffled training targets gave 34.14%. The prediction itself ranked almost perfectly while predicting the actual direction worse in squared error than zero. Avoid claiming personalized geometry from residual identification.
- [Confidence is confounded with view in CFP](placebo/README.md). On usable frontal/profile pairs, lower detector confidence picked the profile 95.00% of the time. With random order, differences of two frontal photos alone still identified 9.26% among 447 candidates. Many stable attributes can survive subtraction.
- [Predicting unseen photos](predict/README.md). Interpolation improved genuine cosine for interior FEI views. MobileFaceNet already identified all probes. A0 across Pointing’04 series ranked 95/120 interior queries correctly versus 98 with the mean and 100 with a shared displacement. Beating a harmful wrong-person displacement is a weak success criterion.

## Scope and decision

The [first panel](scores/panel.json) and [second panel](replica/panel.json) contain 64,000 distinct decoded images. Each label supplies 16 photos. Each half independently picks two extremes by [signed nose displacement](proxy/README.md). All 2,000 first-panel labels qualified for the 500/500/1,000 split. One second-panel label lacked two distinct usable endpoints in both halves. Of the remaining 1,999, only 156 had both endpoints at least .20 from center on opposite sides in both halves. This is a proxy without measured yaw or session metadata. These are nominal MS1MV2 training labels used for a custom study. Identity overlap with MobileFaceNet pretraining, label errors and shared captures remain possible. The local A0 was trained on synthetic DigiFace.

**Decision.** Do not start teacher–student training on this evidence. A useful new target is the additional value of a person's **side-specific** response after controlling for general changes in distance from frontal. The [proposed test](SIDES.md) requires a new session and camera, a stronger shared mapping, and decisions at matched false acceptance. If only order recovery improves, report a finding about representations and keep verification claims separate.
