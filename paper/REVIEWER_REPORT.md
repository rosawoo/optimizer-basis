# Skeptical reviewer report on the revised manuscript (second revision, 2026-12-20)

**Title.** "Same Function, Different Neurons: When Does Adam Align Features with Neuron Axes?"

**Recommendation.** Borderline to weak accept at an ICML main-track standard. This is my assessment, not a prediction of the outcome. The second revision answers the step-size objection with a dedicated protocol (v3.1). It also adds an exact decomposition of Adam's steps into a rotational part and a remainder, which is a partial mechanism, and a ceiling on how much alignment each learned geometry allows. Generality is still the weakest point.

## Summary

The paper uses a toy model with exact O(m) symmetry and an analytically characterized random-rotation baseline. It shows:
- **Checkpoint intervention.** Adam rotates prediction-identical Haar copies of a checkpoint back toward the neuron axes. A Procrustes rotation of the starting weights accounts for 99–99.9% of the gain at η_c=0.016.
- **Mechanism.** About 1% of each Adam step lies along the symmetry orbit, and that part drives the alignment. The non-rotational remainder of the update pulls the measure back toward chance. Early anti-alignment depends on initialization scale and reverses at 4× initialization.
- **Sign change.** Alignment changes sign with η and T, including under one shared schedule (exploratory phase diagram).
- **Geometry ceiling.** It explains most of the difference between ratios. Adam nearly saturates it when the geometry is regular: n/m=1, or n/m=2 with antipodal pairs. At n/m=1.5 the ceiling is 0.99 but Adam reaches only half of it.
- **Noise.** Minibatch noise raises alignment at a fixed η, but mostly by enlarging Adam's steps. Step size accounts for all of the effect in C1 and 87% in C2. The C2 residual, +0.049, is significant but below the practical threshold. Isotropic noise of the same size does not align.

## Strengths

- Exact symmetry. The analytically characterized baseline and the equivariance proposition are checked numerically.
- Honest disclosure. P1's preregistered failure, the failed C1 stability rule, the corrected P5 statistics and the plug-in bias are all reported.
- The checkpoint intervention, together with the exact Procrustes decomposition, is the cleanest evidence that Adam picks among functionally equivalent representations.
- The step-matched noise study was committed before its final seeds and answers the main earlier objection directly. Its result narrows the earlier claim instead of propping it up.
- Localization versus selectivity has a concrete interpretability consequence: split neurons by sign.

## Strongest remaining objection

**Generality.** Every result comes from one tied toy model with m ≤ 80, and the clean effects are at m ≤ 20. Alignment, and the share of the ceiling Adam reaches, fall with width at a fixed ratio: 98%, 87%, 62% at m=10, 20, 40 for n/m=2. At m=80 alignment arrives only late in training. No second architecture with an exact symmetry was tested (for example query–key rotations in attention), and there are no transformer results.

A reviewer can fairly ask whether the phenomenon matters at realistic widths. The paper says this plainly. It is still the main reason a reviewer could reject it.

## Other objections, in decreasing order of weight

1. **The mechanism is described, not derived.** The decomposition is exact and the initialization-scale result is clean. But there is no derivation of why the rotational component favors the axes late in training. The η^aT clock failed (â=1.375), and the sharpness proxy was not tested.
2. **Several new analyses are exploratory.** The mechanism runs, phase diagram, ceiling and ratio sweep use 8 seeds each and were run after reading an external review. Their analyses were logged before their results were seen, but they are not confirmatory.
3. **The ceiling is a lower bound.** It comes from 32 restarts of gradient ascent on a smoothed surrogate, so "share of ceiling" values are upper bounds.
4. **Self-written protocols.** Protocols v3 and v3.1 were written by the same team after pilots. They are timestamped in git before the final runs but are not external registry entries.
5. **Fragile high-rate regime.** A constant η=0.064 destabilizes C2. At η_c=0.064 the checkpoint continuation reorganizes the geometry rather than rotating it (rotation share 37% in C2).
6. **Bibliography.** Caples & Neuhaus (second author's first name and date) and the Elhage, Lasenby & Olah (2023) author list could not be checked from this environment. Schmidt (2026) could not be found and was removed.

## Minor

- Appendix G reproduces the original figures with their original labels. They use "Study 1/2" names and an η²T axis.
- The main text uses all 8 pages. Any addition requires a cut.
