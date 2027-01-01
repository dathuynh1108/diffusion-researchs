# Can a controlled drop in pixel intensity explain the residual benefit?

Exploratory follow-up after [the locked test](CHANNEL_TRANSFER.md). On MUCT, the gain on same-camera pairs across two lighting slots exceeded the gain on cross-camera pairs within a slot. The latter baseline already had 97% log-TAR. On FEI the main gain was negative, while the new 13–14 captures had lower mean intensity (58 versus 108 on the first ten) and a positive but uncertain gain in the complete-case subset. These comparisons confound several differences.

## Fixed intervention

Keep both trained heads and clean cutoffs unchanged on each dataset. Use all test owners from the main test, the same 25 view pairs, original first five views, and apply one deterministic change to the last five **after alignment**. Multiply RGB by 0.55 and round to nearest integer. This approximates the ratio of the observed means, not a physical lighting model. Use area downsampling to 32 × 32 followed by bilinear resizing as an unrelated degradation control. Also darken both sides as a check for a shared shift. Do not tune the severity to recognition scores. Score all three against the original.

For each panel compare the change in log-TAR gain of channel versus matched WCCN between one-sided darkening and the original. Report both directions even if effects differ across panels. Measure uncertainty using 2,000 paired draws, with people and seed pairing unchanged. Also report transferred FMR/TAR. A positive interaction would support robustness to this particular perturbation. A similar increase under blur would weaken a brightness-specific explanation. No claim of a new independent set of people.
