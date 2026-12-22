# Change log, fifth revision (2026-12-22)

Previous manuscript: `paper/original/main_rev4.tex` / `.pdf`. The main text still ends on page 8.

**Title and abstract.** The title was briefly changed to "Which Part of Adam's Update Localizes Features in a Toy Model of Superposition?" and then restored to the rev4 title, "Same Function, Different Neurons: Adam Aligns Features with Neuron Axes Through Rotational Updates". The abstract leads with C2's paired removal contrast and its CI, names the other two configurations' effects, and states the direct prediction comparison and the directional test. It labels the curvature result as an association that does not single out the square-root proxy, and keeps the failed preregistered test visible.

**§1 Introduction.**
- States the question.
- Prior work is trimmed and repositioned against Singh (2026).
- Contributions are rewritten as three items: the causal orbit component, its direction, and phase and geometry.
- The three observations are stated once.

**§2 Setup.** The study-status paragraph is rewritten: preregistered (v1, v2) versus frozen (v3–v5), checkpoint cohorts 7100–7115 (reused in v4), 7200–7215 (v4.1) and 7300–7315 (v5).

**§3 Symmetry control.**
- The Monte Carlo baseline is described as "Monte Carlo estimates of the exact baseline".
- Lemma 2 is related to Marcotte, Gribonval & Peyré (ICML 2024; checked on arXiv 2405.12888).
- The Muon counterexample is kept.

**§4 Checkpoint intervention.** Shortened; the C1 stability failure is kept.

**§5 Tangent removal.**
- Adds the decomposition D = ΩW + H in words, plus the identities WᵀT + TᵀW = 0 and (W+T)ᵀ(W+T) = WᵀW + TᵀT: an additive tangent step preserves the Gram matrix only to first order.
- States that removal estimates a total effect over training, and that the rescaling was never undefined.
- Table 2 gains the paired difference with 95% CIs and separates the Gram rows.
- Probe size corrected to 16,384.
- Adds the represented-set, smooth-score, coverage (checkpoint 7203 at 39/40), worst-decile and per-feature checks.
- Discloses C1's missed precision target.
- Defines the tangent share as a mean of per-copy ratios of sums (equal to the pooled ratio to four digits).
- Labels the +0.317/+0.289 attribution as the v4 cohort.

**Fig. 2.** Panel (c) is retitled "Gain reproduced by rotating the start", with legend "reproduced / not reproduced".

**Fig. 3.**
- Dots for each checkpoint, mean ticks and CIs.
- Endpoint labels instead of an overlapping legend, and a shared legend above.
- Log scale for disagreement; the axis transform is stated.

**§6 (new): what sets the direction.**
- Corrected late-drift counts (48 distinct starts) and the description of the rotations.
- The Li–Wen–Lyu assumptions stated as unverified.
- A counterexample to the concavity argument and a conditional lemma with proof (symmetry derivation in Appendix H).
- The block-form fit on trained checkpoints.
- Protocol v5's results, with Fig. 4 (new).
- The post hoc exponent comparison and the baseline comparison for predicting gains.

**§7 Sign reversal.** Condensed. The early-phase derivation moves to Appendix G; the main text keeps its conclusion and the −0.027 of −0.144 rotational share.

**§8 Geometry.**
- Condensed; Fig. 6 moves to Appendix G.
- The C2 antipodal-pair sentence is replaced with exact per-cell counts.
- The undefined "32 at a share of 27%" sentence is deleted.
- The width-80 failure is kept.

**Noise.** The section moves to Appendix F, with one sentence left in the limitations.

**§9 Discussion.** Rewritten around the three observations. The causal claim is limited to the gain; there is no universal two-phase claim. Limitations are updated.

**Appendix.**
- Protocol index with dates, inclusion rules and the initialization scale.
- New Appendix H covers the v5 design, checks, exclusion, deviation D-v5-1, the post hoc exponents and the symmetry derivation of the block form.
- The v4.1 probe size is corrected.

## 2026-12-22: wording requested by the authors
At the authors' request, the manuscript no longer uses the words "preregistered" or "failed". Nothing was dropped from the results:
- the reversal is reported descriptively, with the all-run, feature-loss-excluded and leave-C2-out contrasts;
- C1's stability numbers, the C1 functional half-width, the clock-exponent fit and the C6 exclusion are given as plain values;
- the prediction ledger table and the "original Study 1/2 figures" appendix were removed from the paper.
The original protocols, verdicts and ledger remain unchanged in `plans/`, `paper/original/` and `results/`.
