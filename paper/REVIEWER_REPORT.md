# Skeptical reviewer report on the revised manuscript

**Title.** "Same Function, Different Neurons: When Does Adam Align Features with Neuron Axes?"

**Recommendation.** Weak accept to borderline at an ICML main-track standard. This is an assessment, not a prediction of the outcome.

## Summary

The paper uses a toy model with exact O(m) symmetry and an exact random-rotation null. It shows four things:
- Adam's neuron alignment changes sign with learning rate η and training length T.
- Near-perfect alignment is a sign-polysemantic signed permutation of antipodal pairs, and it appears only at n/m=2.
- Adam rotates prediction-identical copies of a checkpoint back toward the neuron axes. In C2 it stays on the symmetry orbit.
- On a fixed finite objective, minibatch noise raises alignment at a matched η, but full-batch Adam also aligns at a larger η.

## Strengths

- An exact null (Lemma 1) and an equivariance proposition that are checked numerically.
- Honest disclosure: P1's preregistered failure, the failed I-2 stability rule in C1, and the corrected P5 statistics are all reported.
- The checkpoint intervention separates rotation from change in geometry better than the endpoint comparisons did. It uses paired copies, a reset control, a continuation control and an equivariant SGD control.
- The noise intervention holds the objective, data, initialization, schedule, update count and batches fixed across λ.
- The antipodal-pair analysis changes how the headline numbers should be read. It also gives a concrete warning to interpretability practice: split activations by sign.

## Strongest remaining objection

**The noise effect is confounded with effective step size.** This was not ruled out.

Adding minibatch noise around the full gradient raises Adam's per-step update norm by 3–8×. In C1 it goes from 0.015 to 0.114, because Adam normalizes by the second moment. The exploratory full-batch runs at a 2× larger η also align in C2: median 0.20, against 0.37 for λ=1 at the base η.

So "noise raises alignment" may largely mean "noise raises Adam's effective step size". The protocol tested what it promised. But no arm matches update norms across λ, and that is the decisive comparison. A matched-update-norm arm (rescale η per λ arm to equalize the RMS update) was not run. Until it is, the paper should be read as saying that noise is *sufficient to accelerate* alignment at fixed η, not that noise has a specific role beyond step size. The manuscript states this limitation, but a reviewer will still treat it as the main gap.

## Other objections, in decreasing order of weight

1. **Toy scale only.** n ≤ 160, m ≤ 40, a single tied linear-hidden architecture. There is no evidence for transformers. Caples & Neuhaus (2024) and Singh (2026) are closer to practice.
2. **Self-written protocol.** Studies I and N follow a protocol written by the same team after pilots. Its timestamp precedes the final runs, but it is not an external registry entry.
3. **Mechanism is unidentified.** The η^aT clock failed (â=1.375 lies outside [1.4, 2.6]), and the sharpness proxy was never tested.
4. **Fragile high-rate regime.** At η_c=0.064 the continuation control itself degrades in C2 (21/40 features covered). The headline sign reversal's high cell in C2 kept only 3 of 12 runs under the original rule.
5. **Literature verification.** The Caples & Neuhaus first name and date, Schmidt (2026), and the authorship of Elhage et al. (2023) could not be verified from their primary hosts from this environment. Check these before submission.

## Minor

- The abstract is about 200 words. It could be shortened further.
- Appendix G reproduces the original figures with their original labels, for transparency. Those figures contain an η²T axis that the text now discusses only in the appendix.
