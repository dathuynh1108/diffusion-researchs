# Does the squared projection reward off-center probes too strongly?

**Weakening the projection reduced the CFP profile loss but left a deficit.**
Both controls kept the small gain on the earlier MS1MV2 panel. This exploratory
replay uses frozen MobileFaceNet features and previously scored rosters only.

## Two fixed controls

For unit enrollment features a and b, define C = a · b, m = unit(a + b) and
d = unit(a − b). A unit probe q gives M = q · m and D = q · d. Spread is
S = M − 0.1 C. No coefficients were fitted or searched here.

- **Half** uses S + 0.5 D². In the plane of m and d, set M = cos θ and D = sin θ.
  At fixed C the variable part is M + β(1 − M²). For β > 0.5 it peaks at
  M = 1/(2β). The full rule (β = 1) rewards a probe 60° from the center
  by 0.25 more than the center itself, even for nearly identical references.
  Half is the largest coefficient that keeps the peak at the center.
- **Variance** adds (q · a − q · b)²/4 = (1 − C)D²/2 to S. This population
  variance of the two endpoint scores vanishes as C approaches one. Its
  coefficient can still exceed 0.5 when C is negative.

## Results at matched false accepts

Cells give TAR (%) and net true accepts relative to S. Each method accepts
only scores strictly above its first excluded impostor at a target FAR of 0.01%.

| Score | MS1MV2 extent | CFP frontal | CFP profile |
| --- | ---: | ---: | ---: |
| Normalized mean M | 97.85 (−49) | 99.04 (−13) | 88.68 (+3) |
| Spread S | 98.00 (0) | 99.18 (0) | 88.65 (0) |
| Full | 98.05 (+14) | 99.30 (+10) | 86.96 (−151) |
| Half | 98.06 (+17) | 99.26 (+7) | 87.63 (−91) |
| Variance | 98.05 (+14) | 99.25 (+6) | 88.06 (−52) |

[MS1MV2](../../local/AXIS_PLAN.md) pools eight **separate** probes per label
under one cutoff, with 12,790 false accepts in 127,904,016 impostor trials and
31,992 genuine trials. [CFP](../../local/axis_cfp/README.md) uses the same
20 draws of 447 components with one frontal and one profile reference. Each
probe role and draw gets 19 false accepts in 199,362 impostor trials. Draws
reuse people and photos. All three original rules reproduced the prior counts,
including paired gains and losses against M.

On profiles, the average cutoff rose from 0.2997 for spread to 0.3176 for
full, 0.3095 for half and 0.3062 for variance. Variance fixed 20 genuine
decisions and lost 72 against spread, losing in 15 draws and winning in two.
The mean C of false accepts was 0.281 for full and 0.296 for spread, below
the gallery average of 0.382. These averages do not establish that nearly
coincident endpoints caused the failure. The plane argument describes a
possible preference. Real probes also have components outside that plane.
The losses persist even after removing the off-center maximum with half.

These are descriptive ROC comparisons on seen data. They establish neither
a transferable threshold nor a reason to choose a new coefficient.

[Summary](summary.csv) · [Draws and cutoffs](draws.csv) · [Code](../../../studies/axis_shape.py)

To reproduce from the repository root with the existing private caches, set
OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 2. Run
`python -m face.studies.axis_shape --output runs/face-local-v1/shape-replay` with a new output directory.
