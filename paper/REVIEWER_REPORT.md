# Skeptical review of the fourth revision (one page)

*Written by the coauthor who ran the revision; not an independent review. Earlier reports are in `paper/original/`.*

**What the paper now establishes.** In a tied toy model with exact O(m) symmetry, Adam moves Haar-rotated, exactly equivalent copies of a checkpoint toward the neuron axes. Removing the orbit-tangent part of each Adam step at matched step length abolishes the gain. Two frozen protocols show this on independent checkpoints (v4: 7100–7115; v4.1: 7200–7215), in three configurations, on 64 of 64 copies each time. Three v4.1 controls answer the objection that the test was close to definitional:
- **Direction matters.** The reversed tangent anti-aligns (−0.17 in C2); a random rotational step of the same size does nothing.
- **Direct functional comparison.** Removal ends 0.2–0.5% of ‖Y₀‖ from Adam, less than Adam rerun on another minibatch stream (1.5–6.5%). This holds on the Gram matrix, single features and all pairwise co-activations.
- **Exact replay.** Re-orienting Adam's own iterates gives a path with Adam's function at every step (≤ 5e-8) and no alignment gain.

**Strongest remaining objection: no derivation of the late direction.** We know which component aligns, that the coordinatewise normalizer creates it, and that its sign flips between the growth phase and the fitted phase. We do not know why the fitted-phase tangent points toward the axes. The adaptive-sharpness proxy Φ = Σ√diag(H) is the best candidate (Li, Wen & Lyu 2025). In C2, Adam lowers it relative to scalar-second-moment Adam (−0.113 [−0.150, −0.076]). But this is exploratory and correlational, with 4 seeds. In C1 it shows nothing (where drift is also weak). And the theorem's assumptions (label noise, β₂ and η scaling near a minimizer manifold) are not checked in this ReLU model. A reviewer can fairly say the mechanism is localized, not explained.

**Second objection: generality.** Everything is small (n ≤ 160, m ≤ 80, tied or untied autoencoders). We did not run the suggested attention experiment with a shared query/key rotation. The untied transfer shows the alignment, but with function drift 3.5× that of SGD-m. At width 80 most seeds end in a geometry with a low ceiling. Singh (2026) already shows gauge-twin divergence in attention and LoRA. Our increment is the direction, the size, and the causal component, in a toy model.

**Third objection: "same function".** The starting copies are exactly equivalent, and the endpoint gain is reproducible by a rotation of the start. But training moves the function by 2–3% (C2, C6) and 9% (C1) under every optimizer, and in v4 the drift-magnitude difference is detectable in C2 (+0.0008). The tangent does move the function a little (0.2–0.5%), less than resampling the batches. The title is defensible only with that qualification, which the paper states.

**Statistics and protocol.**
- Units are checkpoints; copies are averaged within checkpoint.
- Holm correction within each family of three configurations. The exact sign test bottoms out at 2⁻¹⁶.
- v4.1's precision target for the functional contrast was missed in C1 (half-width 0.012 vs 0.002). The verdict still holds there, because the effect is large.
- Protocols were frozen after disjoint pilots and committed before final runs (commit timestamps precede result files). None was registered externally.
- The sharpness-proxy analysis and the Muon correction were added after an external review and are labelled as such.

**Failed or void tests kept visible.** The preregistered reversal test (P1) failed under its void-cell rule; the η^aT clock failed; P2 and P3 were void; the v3 C1 stability condition failed.

**Verdict.** The causal claim about the tangent is well supported within the toy model; the claim about why it favors the axes is not. Acceptance is not assured. An attention experiment, or a derivation of the late tangent's direction, is what would most change a reviewer's score.
