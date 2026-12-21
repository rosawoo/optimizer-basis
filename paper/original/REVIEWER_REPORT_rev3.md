# Skeptical review of the third revision (one page)

*Written by the coauthor who ran the revision. It is not an independent review. The previous report is at `paper/original/REVIEWER_REPORT_rev2.md`.*

**What the paper now establishes.** In a tied toy model with exact O(m) symmetry, Adam moves Haar-rotated, exactly equivalent copies of a checkpoint toward the neuron axes. A frozen protocol (v4) removed the orbit-tangent component of every Adam step at matched step length. That abolished the gain in all three configurations tested: 64 of 64 copies in each, with the strongest verdict in each. Prediction drift and Gram drift were unchanged within ±0.001. The finite-step Procrustes control and scalar-second-moment Adam agree. This is the claim I would defend at a review.

**Strongest remaining objection: the causal test is close to definitional.** The endpoint decomposition already showed that a rotation of the starting weights reproduces the gain (99.9% in C2). It is unsurprising that removing the rotational part of the step removes a gain that is a rotation. Three things make the test more than a tautology:

- The remainder H, which carries 97–99% of each step, could have rotated the representation over many finite steps. It did not.
- The tangent's removal leaves functional drift unchanged. So the tangent is not a channel through which the function moves, although the function does move.
- The scalar-second-moment arms and Lemma 2 locate the source in the coordinatewise normalizer.

What the test does not explain is **why** Adam's tangent points toward the axes once fitting is done. The sign-step argument covers only the early anti-aligning phase, and only in aggregate. Per-column prediction is barely above the majority baseline at the default initialization (69% vs 65%). The late-drift sampling shows *that* the drift favors axes from every C2 start, with 4 seeds and exploratory status. It does not show *why*. A reviewer who wants a mechanism will not get one.

**Second objection: "same function" remains overstated if read loosely.** Continued training changes predictions by 2–3% (C2, C6) and 9% (C1) under every optimizer. C2 bias drift is 0.75–0.94 relative to a small starting bias. The paper now separates three things: exact equivalence at the start; endpoint reproducibility by a rotation; and trajectory drift comparable to SGD-m. Any sentence that merges them should be cut. In C1 the v3 stability condition failed, and per-copy rotation shares range from 0.73 to 2.09.

**Third objection: generality.** Everything is small (n ≤ 160, m ≤ 80). The untied encoder–decoder transfer is exploratory:
- The alignment transfers (encoder +0.20, decoder +0.09).
- The functional stability does not: the product DE changes by 0.93, against 0.04 under SGD-m.

There is no attention model and no transformer. At width 80 the trajectory is still being characterized (App. F). The geometry bounds at four features per neuron are loose: Adam reaches somewhere between 24% and 58% of the attainable alignment. The paper cannot split the gap between ratios more precisely than "at least 0.30 of 0.75–0.79 is geometric".

**Statistical hygiene.**
- The primary p-values are one-sided t-tests. The exact sign test gives 2⁻¹⁶, the floor with 16 seeds.
- Copies are averaged within checkpoints, and seeds are the bootstrap unit.
- The v4 protocol was written after a 4-checkpoint pilot and committed before the final runs. It was not registered externally.
- Smaller analyses are exploratory, with 4–16 seeds: direction, late drift, untied model, ratio, width, phase diagram and from-scratch decomposition.
- Two table cells were mis-transcribed (+0.003 → +0.002, +0.429 → +0.430). They are now regenerated from logs and tested.
- The earlier claim that isotropic noise leaves C1 "near zero" was wrong. It is +0.053 above full batch.
- The anisotropy explanation for the isotropic arm is untested.

**Failed or void tests kept visible.** P1 (the reversal) failed under its void-cell rule. The η^aT clock failed. The v3 C1 stability condition failed. P2 and P3 were void.

**Verdict.** The descriptive claims and the causal-intervention claim are well supported within this toy model. The paper should not claim to know why Adam's late tangent favors the axes, nor that the phenomenon holds in larger or non-symmetric models. Acceptance is not assured: a main-track reviewer could fairly ask for one exactly symmetric non-toy architecture.
