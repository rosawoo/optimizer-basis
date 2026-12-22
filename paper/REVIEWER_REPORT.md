# Skeptical review of the fifth revision (2026-12-22)

*Written by the authors' assistant as an internal adversarial review. Previous versions: `paper/original/REVIEWER_REPORT_rev4.md` and earlier.*

**Paper:** "Same Function, Different Neurons: Adam Aligns Features with Neuron Axes Through Rotational Updates"

## What the paper now establishes
1. **Causal component (strong).** Removing the orbit-tangent part of Adam's proposed step, at matched step length and with each arm's own moments, removes the alignment gain from functionally identical rotated starts. The paired effect is +0.302 [0.292, 0.312] in C2 on 16 fresh checkpoints, positive in all 64 copies, and replicated across C1, C6 and an earlier cohort. Reversing the tangent anti-aligns, and randomizing it does nothing. Removal moves predictions less than resampling minibatches does. Robust to holding the represented set fixed and to a smooth concentration score.
2. **Direction (moderate, associational).** In a protocol frozen before evaluation, Adam's net rotation over 250 steps has cosine 0.39–0.75 with the descent direction of Φ = Σ√diag(Hessian blocks). It retains 0.29–0.56 after projecting out the localization-ascent direction, against a random-direction s.d. of 0.07–0.15.
3. **Theory repaired.** The earlier "concavity ⇒ signed permutation" argument is withdrawn after an explicit counterexample, and replaced by a conditional lemma with its sufficient symmetry conditions.

## Strongest remaining objection
**The directional result does not identify a mechanism, and it may be close to tautological.** Adam's preconditioner is diag(v)^{-1/2}, where v is a running mean of squared gradients. Near a fitted state, E[g²] is closely related to the Gauss–Newton diagonal, so a coordinatewise optimizer may follow *some* concave functional of the curvature diagonal for generic reasons. The post hoc comparison supports this reading: log d, d^{1/4}, d^{1/2} and d^{3/4} all fit equally well (C2: 0.587–0.609), and convex functionals give the mirror image. So the paper shows that Adam's rotation concentrates the curvature diagonal, not that it follows the Li–Wen–Lyu functional, and it does not show why concentrated curvature should coincide with localized features. The paper's own counterexample shows that the two can come apart. Three further points:
- In C2, the proxy predicts future localization gains no better than the starting localization does (Spearman 0.79 vs 0.80).
- No experiment changes curvature, so no causal statement about curvature is warranted. The paper makes none.
- The lemma's block form misses 28–39% of each trained C2 block, and 47–76% of the orientation dependence of Φ.

## Other unresolved issues
- **Generality.** One tied linear-hidden autoencoder, m ≤ 80. The untied model aligns, but tangent removal was not run there. There is no attention or transformer experiment. At width 80 and n/m = 2, Adam reaches 0.33 against a best-found 0.99, so the effect weakens with width.
- **Window choice.** The 250-step window was chosen after the first pilot pass, though before the protocol was frozen. Other windows were not tested.
- **C1.** The functional contrast missed its precision target; the v3 stability condition failed; the late drift is inconsistent (31/48 starts).
- **Old failures stand.** The preregistered sign-reversal test failed on a void cell; the η^aT clock failed.
- **Unchecked references.** Caples & Neuhaus (2024; second author's given name and post date) and the Elhage, Lasenby & Olah (2023) author list could not be checked from this environment. Their sites are blocked.

## Failed predictions (kept visible)
| Prediction | Verdict |
|---|---|
| Preregistered sign reversal (v2, P1) | FAILED: C2 high cell void under the loss rule |
| η^aT training clock (v2) | FAILED |
| C1 stability condition (v3) | FAILED as written |
| C1 functional-contrast precision (v4.1) | target missed (half-width 0.013 vs 0.002) |
| General concavity argument (rev4 text) | withdrawn: counterexample |
| Proxy predicts C2 future gains better than starting FL (v5, exploratory baseline) | not supported (0.79 vs 0.80) |

## Experiments not run
- Tangent removal with the joint projection U = [E, Dᵀ] in the untied model.
- An attention model with a query/key rotation symmetry.
- Any intervention on curvature, e.g. a reweighted data distribution that changes Hessian anisotropy at fixed function.
- A window-length sensitivity analysis for v5.

## Verdict
The intervention result is clean and is the paper's contribution. The directional evidence is honest about its limits. A reviewer who wants a mechanism will still find one missing. My estimate is borderline: accept if the venue values careful causal decomposition in a toy model, reject if it requires transfer beyond toy models. Acceptance is not assured.
