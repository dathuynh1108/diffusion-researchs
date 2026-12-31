# Do two independent reference draws select a useful update?

This is a small intervention on the training algorithm. It follows the gallery audits. The endpoint is ordinary single-image cosine. Only the original training and development splits may enter. The study has no test-set endpoint, early stopping or new checkpoint selection.

## Fixed contrasts

Use local seed 43 A0 after the two-epoch prefix and at epoch 77, plus the separate seed 43 short A0 endpoint after 30 epochs. These are snapshots of two schedules and runtimes, not a single trajectory. Probe each snapshot in 18 paired episodes with disjoint 16-person training groups and disjoint 16-person **development** groups per episode. Use NumPy default_rng(7513), one permutation of 1,400 training subjects followed by one of 300 development subjects. Within each episode shuffle 32 images per training subject and ten per development subject.

- Training views 1–8 are endpoints, 9–16 and 17–24 are separate mixed reference sets, 25–32 score transfer to the same people. They have all potentially been seen in earlier training. Eight development views per person score transfer to people absent from training.
- Extract frozen teacher features before each intervention. For each anchor use the least similar genuine view and the most similar impostor in the 128 endpoint images. Keep the four smallest direct margins per person. Choose two per person, 32 total, without using either transfer group.
- Compare A0 alone, uniform sampling, hardest direct margin, privileged class means, weighted centroid, H2, H3, symmetric H3, normalized H4 and rewired H3. Choose the two largest worst-draw margins for reference teachers. Use equal k, temperature and reference access. Rewire reference links while preserving both counts and node strengths. This tests the usefulness of a teacher as a selector. The label determines the update direction.
- Reset encoder, head, batch-normalization state and saved SGD momentum before each method. Apply one FP32 update with common LR 0.01, weight decay and momentum from the snapshot. The standardized nonzero step size probes final checkpoints whose original schedule has ended. Add only one softplus ranking loss on the selected triples, temperature 0.125. Rescale its full gradient to 10% of the ArcFace gradient norm before joint clipping at 5. A0 uses the identical optimizer step with no auxiliary. Evaluate in inference mode without support images.
- Primary diagnostic is the paired change against A0 in mean **development** margin for the fixed pre-update hardest genuine vs nearest impostor per anchor. Report the same change on separate training views, movement on the common hard endpoint set, and the margin after re-mining. No inference about low-FAR verification from these small panels. Analyze all arms even if a control wins.

## Decision

A path selector has to improve the mean development margin relative to A0, direct hard selection and weighted centroid consistently across the snapshots. Inspect episode signs and uncertainty. A win confined to selected training examples or one stage cannot justify long training. A null response at one step is specific to the chosen update budget and teacher. A short consecutive-update check may test accumulation, with a separate exploratory label and no tuning on test IDs.
