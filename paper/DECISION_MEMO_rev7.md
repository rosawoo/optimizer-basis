# Decision memo, seventh revision

**Strongest conclusion that survived.** In a tied, linear-hidden toy model, the orbit (rotational) part of Adam's
step is what puts features on neuron axes. This holds during ordinary, uninterrupted training as well as after an
artificial rotation:
- **Ordinary training (P1).** Removing the orbit part from one third of training onward leaves features much less
  localized. The Adam-minus-removal contrast is C2 0.77 [0.69, 0.84], C6 0.27 and C1 0.03. Protocol v7 froze this
  primary before the final runs, and it is supported in all three configurations.
- **Removal from step 0.** Localization stays at chance, with similar loss.
- **Neuron-level readout (P2).** At a fixed function, the orientation changes what an analyst finds. Activation
  patching needs 1.3 neurons per feature for Adam and 8.7 for its aligned replay (C2). This primary is supported in
  C2 and C6.

**Strongest contrary results.**
1. **Prediction disagreement.** During ordinary training in C2, removal ends 8.9% of the output norm from Adam,
   against 6.5% for another batch stream. In this setting the edit is not "cheaper" for the function than resampling.
2. **C1, four features per neuron.** Every effect there is small, and P2 is below its practical threshold.
3. **Untied model.** The localization effect transfers, but the prediction ordering does not.
4. **Specificity.** Aligned neurons are not specific: zeroing one removes a paired feature for 93% of C2 features.

**Unresolved confounds.**
- The edits are closed-loop, so the total effect mixes direct rotation with every downstream change in gradients
  and moments.
- The replays are offline.
- The readout uses synthetic features with known identities, with one probe design and one threshold.
- Width is at most 80, and localization stalls at width 80.
- What sets the rotation's direction is mostly smooth geometry, plus a small curvature contribution.

**Confirmatory vs exploratory.**
- Confirmatory:
  - P1 and P2 of v7;
  - the v4/v4.1 removal contrasts and the v4.1 functional contrast;
  - v6b (localization primary supported, functional primary not supported);
  - v6 and v6c.
- Exploratory: the untied denominators, the late-drift starts, the conjugation replay, and the width-80 runs.
- None of the protocols was externally registered.

**If only one more experiment were possible:** the patching readout and fork design on a small attention model.
Rotate W_V/W_O jointly, use a controlled retrieval task with known features, and take models as the unit. This
tests whether the neuron-level consequence transfers beyond toy models.
