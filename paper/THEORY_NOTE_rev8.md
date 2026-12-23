# Theory note, revision 8: direction, scope, and basis-free readouts

Every number in this note is produced by a script in `analysis/theory/` (float64, numpy/scipy, torch only for autodiff cross-checks), and `tests/test_theory_rev8.py` (60 tests, about 4 s) checks the formal identities. Commands are listed in §8. The status labels mean the following.
- **Proved**: a formal statement with a proof here and a numerical check.
- **Computed**: an exact expectation under a stated discrete law at a frozen W, with no sampling error.
- **MC**: a Monte Carlo estimate with its standard error.
- **Illustration**: a single run that is not a protocol result.

Setting and notation (shared by all sections). Tied model: h = Wx, y = ReLU(WᵀWx + b), L = mean over the batch of Σᵢ Iᵢ(yᵢ − xᵢ)². The loss is invariant under W → QW for Q ∈ O(m). For a proposal D, the Frobenius orbit-tangent part is T = ΩW, where Ω is the skew solution of ΩS + SΩ = DWᵀ − WDᵀ with S = WWᵀ. We write H = D − T and P_T D = T. Localization is F(W) = |I|⁻¹ Σ_{i∈I} Σ_j W_ji⁴/‖W_:,i‖⁴. J = [[0,−1],[1,0]].

## 0. Summary of corrections to the brief

| Item in brief | Status |
|---|---|
| (1a) G_:,i = g W_:,i with g = 4a²(r²−1) | **Correct.** The ReLU convention at 0 is irrelevant because outputs with preactivation 0 also have residual 0. |
| (1b) ω = (η c s/4)[A(c) − A(s)], A(u) = g/(\|g\| r u + ε) | **Correct** for all four active columns, and identical to the Sylvester projection (S = 2r²I). |
| (5) "Σ is diagonal / isotropic, so the Σ-projection equals the Frobenius one" | **Wrong.** The uncentred second moment is Σ = (p/3 − p²/4) I + (p²/4) 11ᵀ with p = 1 − S. It is not isotropic, so the Σ-projection differs from the Frobenius projection unless W1 = 0. The **centred** covariance (p/3 − p²/4) I is isotropic. See §5. |
| (5) β₁ = 0 ⇒ ⟨D, ΩW⟩_M = 0 | **Correct** (exact, checked to 1e−16). With β₁ > 0 an exact residual identity holds; it is small in practice (§5.3). |

Additional caveats that the brief did not anticipate are listed below.
- Adam's normaliser amplifies float roundoff. Gradient entries that are nominally zero (about 1e−17) become steps of about η·10⁻⁹ at ε = 1e−8. This is the only source of the 4e−5 relative error in the autodiff column of the error table (§1.5).
- Any discrete amplitude law has exact preactivation ties of positive probability at symmetric frames. Floating-point rounding then resolves ReLU′(0) arbitrarily and breaks the symmetry; at one symmetric frame E[G] was off by up to 2e−2. All exact computations therefore snap |preactivation| ≤ 1e−12 to 0, which implements ReLU′(0) = 0 deterministically (`rev8_common._snap`).

---

## 1. Sign lemma (m = 2, n = 4, single input, first Adam step)

**Setting.**
- Weights: W = r Q_θ [I₂, −I₂] with r > 0 and θ ∈ (0, π/4). Write c = cos θ and s = sin θ.
- Data and loss: b = 0, equal importance, and one input x = a e_i with a > 0.
- Optimizer: a fresh bias-corrected Adam step, so m̂ = G, v̂ = G², and D = −η G/(|G| + ε).

### 1.1 Gradient (Proved; autodiff check)
Write h = a w_i. Preactivations are p_k = a w_kᵀ w_i, which equals a r² for k = i, −a r² for the antipode, and 0 for the two orthogonal columns. Only output i has a nonzero residual: y_i − x_i = a(r² − 1). The other outputs have y = x = 0, so their residual is 0 whatever value ReLU′ takes at 0. With δ = 2(y − x) ⊙ ReLU′(p) = 2a(r² − 1) e_i, the two factors of WᵀW give

G = h δᵀ + W δ xᵀ = 2a δ_i w_i e_iᵀ, so G_:,i = 4a²(r² − 1) w_i and g = 4a²(r² − 1).

The brief's constant is correct. Against torch autodiff, the maximum relative error over 600 configurations is 1.7e−10. The residual comes from r ≈ 1 cancellation inside autodiff.

### 1.2 Rotation rate (Proved)
For m = 2 the tangent space is one-dimensional, {ωJW}, and S = WWᵀ = 2r²I. The Sylvester equation therefore gives Ω = (DWᵀ − WDᵀ)/(4r²), which equals the projection ω = ⟨D, JW⟩/‖JW‖² with ‖JW‖² = 4r².

Take column 1 as the active one, w₁ = r(c, s). Then D_:,1 = −ηr(c A(c), s A(s)) and Jw₁ = r(−s, c), so ⟨D, JW⟩ = ηr²cs[A(c) − A(s)]. Columns 2, 3 and 4 give the same value; all four are checked.

Hence ω = (ηcs/4)[A(c) − A(s)] and T = ωJW, as stated in the brief. Numerically, using the closed-form G, the Sylvester solution, the direct inner product and the formula agree to a relative error of at most 3.4e−8. That residual is float cancellation in A(c) − A(s) when |g| r u ≪ ε.

**Sign.** Because A′(u) = −g|g|r/(|g|ru + ε)² has sign −sign(g) for every ε > 0, sign ω = −sign(g) whenever 0 < θ < π/4 and g ≠ 0.

**Magnitude.** In the limit ε ≪ |g| r s, ω → −η sign(g)(c − s)/(4r). This rate does not depend on |g| or on a: the first Adam step rotates at the full sign-like rate however close r is to 1, until |g| r s ≲ ε.

### 1.3 Direction of localization (Proved)
F is the same for every column, F = c⁴ + s⁴ = 1 − sin²(2θ)/2, so dF/dθ = −sin 4θ. Rotating every column by ω gives dF = −sin(4θ) ω.

| Case | g | ω | dF along T |
|---|---|---|---|
| shrinking, r > 1 | > 0 | < 0 | **> 0** (toward the axes) |
| growing, r < 1 | < 0 | > 0 | **< 0** (toward θ = π/4) |
| exact fit, r = 1 | 0 | 0 | 0 |
| axis, θ = 0 | any | 0 | 0 |
| equal coordinates, θ = π/4 | any | 0 (A(c) = A(s)) | 0 |
| scalar normaliser D = −ηG/(√mean G² + ε) | any | 0 | 0, because G_:,i ∥ w_i and ⟨w_i, Jw_i⟩ = 0 |

The table holds for every active column and for ε ∈ {1e−8, 1e−1} (`rev8_sign_table.csv`, roundoff floor 1e−15). Under a ~ U(0,1), all 2000 draws keep the sign (r = 1.2: dF ∈ [3.0e−5, 1.3e−4]; r = 0.8: dF ∈ [−1.9e−4, −1.4e−4]). The sign of g does not depend on a, so the sign also holds for any amplitude law.

**Scope.** The lemma gives zero drift at exact fit because G = 0 there. On its own it cannot explain alignment that occurs late in training, near fit.

**Proposition 1.3′ (H is first-order inert on frames).** Suppose every column has the same norm and the column angles are congruent mod π/2. Then ⟨∇F, H⟩ = 0 for every D.

*Proof.* ⟨∇F, X⟩ = |I|⁻¹ Σ_k F′(φ_k) dφ_k(X), with dφ_k(X) = ⟨X_:,k, Jw_k⟩/‖w_k‖². Here F′(φ_k) = −sin 4θ for every k, so ⟨∇F, X⟩ = −(sin 4θ/4) ⟨X, JW⟩/r². This vanishes for X = H because H ⊥ JW. ∎

Numerically |⟨∇F, H⟩| ≤ 1e−17 (`rev8_finite_step.csv`). On such frames the tangent carries all of the first-order change in localization. This does not hold for general W.

### 1.4 Finite steps (Proved for ε → 0; checked in `rev8_finite_step.csv`)

**Pure rotation.** exp(ωJ)W = r Q_{θ+ω}[I, −I].
- Shrinking: F increases if and only if −2θ < ω < 0. With |ω| = η(c − s)/(4r), this means no overshoot if and only if η(c − s) < 8rθ. Near the axis every fixed η overshoots: for r = 1.2, θ = 0.01 and η = 0.1, ΔF_rot = −2.6e−5 although the derivative is +8.2e−4.
- Growing: F decreases if and only if 0 < ω < π/2 − 2θ. Since c − s ≤ √2(π/4 − θ), this is guaranteed when η < 4√2 r.

**Full step W + D.** Only column i moves, by −η sign(g) sign(w_i) entrywise. Shrinking increases F if and only if η < 2rsc/(s + c); the case rs < η is included. In the growing case F always decreases, with no overshoot. This prediction matches the sign of the observed ΔF in 30 of 30 grid cells.

**Derivative versus total change.** The first-order contribution of H is exactly 0 (Prop. 1.3′). The finite-step contribution of H is second order and pushes toward lower F near the axis. Example: r = 1.2, θ = 0.002, η = 0.01. Here ⟨∇F, T⟩ = +1.7e−5 and the rotation alone gives ΔF = +8.0e−6, but the full step gives ΔF = −1.8e−5 because the small coordinate crosses zero.

### 1.5 Error table (`rev8_sign_lemma.py` → `rev8_sign_lemma_errors.csv`)

Sweep: ε ∈ {1e−8, 1e−6, 1e−4, 1e−2, 1e−1}; r ∈ {0.9, 0.999, 1 ± 1e−6, 1.001, 1.1}; θ ∈ {1e−4, 1e−2, 0.3, π/4 − 1e−2, π/4 − 1e−4}; all four columns; 600 configurations in total.

| Check | Max relative error |
|---|---|
| autodiff G versus 4a²(r²−1)w_i | 1.7e−10 |
| ω: Sylvester (from closed-form G) versus formula | 3.4e−8 |
| ω: Sylvester (from autodiff G) versus formula | 4.4e−5 (ε = 1e−8, θ = π/4 − 1e−4); ≤ 7.5e−7 for ε ≥ 1e−6 |
| ⟨∇F, T⟩ versus −sin(4θ) ω | 4.4e−5 (same cause) |
| central difference in θ versus −sin 4θ | 4.5e−4 (θ = 1e−4, step 1e−9) |
| sign(dF) = sign(r − 1) | 600 / 600 |

The 4.4e−5 entries come from roundoff of about 4e−17 in nominally zero gradient columns, which Adam turns into steps of about η·4e−9. Here the true ω is only 3.5e−8, so the relative error is large.

---

## 2. Generalizations

### 2.1 EMA moments with isolated inputs (Proved; `rev8_ema_memory.py`)

**Proposition 2.1.** Freeze W at a frame with per-column norms, W = Q_θ[r₁e₁, r₂e₂, −r₃e₁, −r₄e₂]. Feed minibatches whose inputs each have exactly one active feature, so that G_t[:,k] = g_{k,t} W[:,k]. Bias-corrected EMA weights sum to 1, so m̂_jk = W_jk ḡ₁ₖ and v̂_jk = W_jk² ḡ₂ₖ, where ḡ₁ₖ = Σ_s w¹_s g_{k,s} and ḡ₂ₖ = Σ_s w²_s g_{k,s}². Therefore

D_jk = −η W_jk ḡ₁ₖ/(|W_jk| √ḡ₂ₖ + ε),

which is the lemma with g replaced by ḡ₁ₖ and |g| by √ḡ₂ₖ. The rotation rate is ω = ηcs Σ_k r_k²[A_k(c) − A_k(s)]/Σ_k r_k², with A_k(u) = ḡ₁ₖ/(√ḡ₂ₖ r_k u + ε). Each term has sign −sign(ḡ₁ₖ).

- **Condition for the lemma's sign.** All columns have the same sign of the EMA mean ḡ₁ₖ: net shrinking (> 0) aligns, net growing (< 0) anti-aligns. The sign of the latest gradient does not matter. A shared √ḡ₂ₖ factor preserves the ordering of the denominators |W_jk|√ḡ₂ₖ. With mixed signs the result is a weighted sum and the sign is not determined.
- **Magnitude.** The factor |ḡ₁|/√ḡ₂ ≤ 1 is the signal-to-noise ratio of g, so the drift shrinks continuously as the net g goes to 0.
- **Check.** D matches the formula to 2.8e−9; the residual is again roundoff in zero columns divided by ε. ω matches to 3.8e−9 over 300 frozen-W trials. The lemma's sign holds in all 119 trials where ḡ₁ has a uniform sign, including 6 in which the last 8 gradients had the opposite sign.

**Moving W (exact, non-asymptotic bound).** At the current W, decompose each past gradient as G_s = g_s ⊙col W + E_s, where g_{s,k} is the projection coefficient of G_s[:,k] on W[:,k]. Define e₁ = Σ_s w¹_s|E_s| and e₂ = (Σ_s w²_s E_s²)^{1/2}, both entrywise. Minkowski's inequality gives |√v̂ − |W|√ḡ₂| ≤ e₂ and |m̂ − Wḡ₁| ≤ e₁. With den₀ = |W|√ḡ₂ + ε > e₂,

|D − D₀| ≤ η[e₁/(den₀ − e₂) + |Wḡ₁| e₂/(den₀(den₀ − e₂))] (entrywise),

and |ω − ω₀| ≤ Σ|D − D₀||JW|/‖JW‖².

Check: actual Adam training on isolated inputs from r₀ ∈ {1.3, 0.7} and θ₀ = 0.3, 3000 steps, η = 1e−3.
- The bound holds at all 250 checked steps.
- The sign is certified at 23% of them (early, before the fit). Without certification, realized and frozen signs agree at 95% (r₀ = 1.3) and 90% (r₀ = 0.7) of steps; the disagreements occur only after step 1200, near fit, where |ω₀| ≤ 1.6e−9.
- The two runs start from the same orientation (F = 0.841) and differ only in initial scale. They end at F = 0.945 (r₀ = 1.3, shrinking) and F = 0.668 (r₀ = 0.7, growing), and the drift dies out as r → 1.

So in this toy, **the approach direction of the norm (history) alone decides whether Adam localizes or delocalizes**. This is a direct counterexample to "Adam always aligns".

### 2.2 Near fit with interference (Computed + MC; `rev8_interference.py`)

**Law.** Each feature is active with probability p, independently except in scenario S4. Active amplitudes are uniform on K midpoints of (0,1): K = 8 for m = 2 and K = 4 for m = 3. Ties are snapped as described in §0. Weights are W = (column scales) × R_θ[I_m, −I_m].
- "Fit" means the per-column scales that minimize the expected loss with directions fixed, started from the common-scale root. For the symmetric scenarios this root is an exact critical point: max|E[G]| < 1e−16 (tested).
- r_rel multiplies all scales relative to the fit.

**Idealizations of Adam at frozen W** (per coordinate; Ḡ is the mean of a B = 8 minibatch):
- (I) Expected moments: D = −η E[Ḡ]/(√E[Ḡ²] + ε).
- (I′) The same plus the leading m–v correlation term of stationary Adam (derived below).
- (II) Sign-mean, β₁ = β₂ = 0 and B = 1: D = −η E[G/(|G| + ε)].
- (III) Actual Adam(0.9, 0.999) at frozen W: 32 independent chains, 8·10⁴ steps, 5·10³ burn-in. The SE is taken across chains.

**Derivation of (I′).** Let f(v) = (√v + ε)⁻¹. Since m_t = (1−β₁)Σβ₁^k Ḡ_{t−k} and v_t = (1−β₂)Σβ₂^k Ḡ²_{t−k} with i.i.d. Ḡ,

E[m f(v)] ≈ μ f(v̄) + f′(v̄) c_β Cov(Ḡ, Ḡ²) + ½ μ f″(v̄) Var(v),

with c_β = (1−β₁)(1−β₂)/(1−β₁β₂) ≈ 9.9e−4, Var(v) = (1−β₂)/(1+β₂) Var(Ḡ²), and Cov(Ḡ, Ḡ²) = 2μσ²/B + κ₃/B². **At a critical point (μ = 0) the drift is −η f′(v̄) c_β κ₃/B², a skewness term of order (1−β₂).**

**Result 1: ordering criterion off fit (Proved for symmetric frames; checked 180/180).** At the symmetric frame, E[G]_:,k = γ w_k exactly (verified to 2e−16). The covariance of each column's gradient is diag(σ_rad², σ_tan²) in that column's own frame. Under (I) the denominators keep the lemma's ordering, so the sign is unchanged, if and only if

γ² r² B > σ_tan² − σ_rad².

In S0, σ_rad² > σ_tan² at every point tested (p = 0.3, r_rel ∈ [0.9, 1.1], B ∈ {1, 8, 512}), so S0 shows no reversal. The criterion shows how a law with dominant tangential noise could reverse the sign off fit.

**Result 2: the drift at fit is positive in the symmetric scenarios, but small and fragile.** At r_rel = 1, θ = 0.3, p = 0.3:

| Scenario | (I) | (I′) | (III) actual Adam ± SE | (II) sign-mean |
|---|---|---|---|---|
| S0 symmetric, m = 2 | 0 (exact) | +4.05e−7 | +3.81e−7 ± 2.9e−8 | +5.9e−5 |
| S1 importance 0.9^i | +7.6e−9 | +3.69e−7 | +3.49e−7 ± 3.3e−8 | +6.3e−5 |
| S2a bias −0.05 | 0 | +3.62e−7 | +3.55e−7 ± 3.6e−8 | +2.5e−5 |
| S2b bias +0.05 | 0 | +2.38e−7 | +2.11e−7 ± 2.6e−8 | +4.8e−5 |
| S4 correlated orthogonal pair | +4.3e−6 | +4.6e−6 | +4.71e−6 ± 6.0e−8 | +5.2e−5 |
| S4b correlated antipodes | ≈0 | +2.6e−7 | +2.84e−7 ± 4.0e−8 | +5.5e−5 |
| S5 m = 3, plane embedded | 0 | +2.9e−7 | not run | +3.8e−5 |
| **S3 nonorthogonal, δ = 0.15** | **−1.40e−5** | **−1.40e−5** | **−1.40e−5 ± 1.2e−7** | **−3.5e−5** |

Off fit (r_rel = 0.95 / 1.05), the drift in S0 is −8.9e−5 / +9.6e−5, so the drift at fit is about 0.4% of the drift at a 5% scale error. Across the 23 MC cells with β₂ = 0.999, (I′) agrees with MC to within |z| ≤ 3.2, and (I) is rejected wherever the drift at fit is nonzero (z up to 13). The β₂ dependence follows (1 − β₂): MC values at the S0 fit are 2.1e−5, 3.6e−6 and 4.0e−7 for β₂ = 0.9, 0.99 and 0.999 (β₁ = 0). The second-order formula is accurate only at β₂ = 0.999, where z = −0.35.

**Interpretation.** Under the expected-moment model, interference produces no drift at a critical point, because the drift is proportional to E[G] = 0. Real Adam does drift at fit, through the skewness of coordinate gradients combined with the correlation between m and v. That drift is positive (aligning) in the symmetric scenarios and of order (1 − β₂)·η.

**Counterexamples: the drift reverses or is overwhelmed.**
1. **Positive fixed bias with sparse inputs.** S2b at p = 0.05 is a symmetric critical point, yet (I′) is negative at all three θ. MC confirms this at θ = 0.3 (−4.88e−7 ± 1.5e−8; (I′) gives −4.12e−7) and at θ = 0.6 (−1.73e−7 ± 9.9e−9; (I′) gives −1.44e−7). At p = 0.3 the same bias gives a positive drift.
2. **Nonorthogonal frames.** Tilting one antipodal pair by δ makes E[G] ≠ 0 at the per-column fit, and the first-moment term dominates the drift. The sign at fit as a function of δ (θ = 0.3, p = 0.3; `rev8_interference_delta.csv`) is:

   | δ | 0 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 | 0.15 | 0.25 |
   |---|---|---|---|---|---|---|---|---|
   | sign | + | + | − | − | − | − | − | + |

   A tilt of 0.6° (δ = 0.01) already reverses the sign. At δ = 0.15 the shrink/grow association of the lemma also reverses: r_rel = 0.95 gives +1.35e−5 and 1.05 gives −8.84e−5 (MC).
3. **The sign-mean idealization (II) is not a substitute for Adam.** (II) is negative in S2a at p = 0.05 and in S2b at p = 0.3, θ = 0.6, while (I′) and MC are positive in other cells. (II) is also 100× larger than real Adam's drift at fit.

Unequal importance (S1) and correlated activity (S4, S4b) did not reverse the sign in the cells we computed. In S4 the drift at fit is ten times larger, because the critical point no longer coincides with the symmetric frame.

**Answer to the brief's question.** Yes: under real Adam, interference (through gradient skewness) produces a positive drift toward the axes at fit for symmetric antipodal frames. The effect is (1 − β₂)-small, about 1e−3 of the off-fit drift per unit of relative scale error. It reverses for a positive bias under sparse inputs and for nonorthogonality of about 0.01 rad. **All of this is at frozen W.** It neither predicts nor tests the drift integrated along a trajectory, and it does not by itself explain the late alignment seen in the paper.

---

## 3. A usable sign certificate (Proved; `rev8_certificate.py`)

**Bound.** For any D₀ at the same W, since P_T is a self-adjoint projection,

|⟨∇F, P_T D⟩ − ⟨∇F, P_T D₀⟩| = |⟨P_T∇F, P_T(D − D₀)⟩| ≤ ‖P_T∇F‖ ‖P_T(D − D₀)‖.

The sign of ⟨∇F, P_T D⟩ is therefore certified whenever ‖P_T(D − D₀)‖ < |⟨∇F, P_T D₀⟩|/‖P_T∇F‖. When D is the realized update this is an **after-the-fact** certificate.

**Predictive version.** Given the state (m, v, t) at a frozen W, D = D(G) is a function of the fresh batch G. Estimate D₀ = E_G[D] from N = 200 independent batches. With X = ⟨∇F, P_T D(G)⟩, Chebyshev's inequality gives P(sign X ≠ sign E X) ≤ Var X/(E X)². The window version applies the same bound to Σ_{k<100} X_k, with the Adam state evolving at frozen W, estimated from 12 replicates and validated on 12 held-out replicates.

**Illustration.** Paper model C1: n = 40, m = 10, S = 0.99, importance 0.97^i, B = 512. Adam with lr 3e−3 and a 200-step warmup; this is not a paper protocol.

| Step | F | Single-step Chebyshev bound | Held-out sign agreement | Vector certificate held | 100-step Chebyshev bound | Held-out window agreement |
|---|---|---|---|---|---|---|
| 20 | 0.226 | 0.13 | 100% | 0% | 0.012 | 100% |
| 100 | 0.204 | 0.002 | 100% | 100% | 0.002 | 100% |
| 300 | 0.168 | 0.064 | 100% | 11% | 0.17 | 100% |
| 1000 | 0.186 | 1 (no information) | 79% | 0% | 0.97 | 92% |
| 3000 | 0.212 | 1 | 56% | 0% | 0.81 | 92% |
| 6000 | 0.212 | 0.71 | 88% | 0% | 0.16 | 100% |

The bound was violated in 0 of 1400 draws.

Early in training the drift has a predictable negative sign (anti-alignment), consistent with the paper's observation. Later, single steps are dominated by noise, and only windows carry a usable sign. The vector (Cauchy–Schwarz) certificate is much more conservative than the scalar Chebyshev bound.

---

## 4. Basis-free patching (Proved; `rev8_patching.py`)

**Proposition 4.1 (rank-one patch).** Let h = Wx with w_i = W_:,i ≠ 0, u_i = w_i/‖w_i‖, and x_s = x_b + a e_i. Then h_s − h_b = a w_i, so

h_patch = h_b + u_i u_iᵀ(h_s − h_b) = h_b + a w_i = h_s

exactly, and any deterministic downstream map gives f(h_patch) = f(h_s), that is, recovery R = 1.

- *Change of basis.* For h′ = Qh and W′ = QW with the projector transported (Qu_i), the patched state is Qh_s.
- *Untied linear encoder.* The same holds with u = E_:,i/‖E_:,i‖.
- *Exceptions.* If w_i = 0 or a = 0, then h_s = h_b; u is undefined, and R is 0/0.
- *Not covered.* A nonlinear encoder breaks the identity. With h = ReLU(Ex + c), a rank-one patch along E_:,i is inexact in 95% of random cases, with median relative error 0.65.

Checks: maximum relative error 4.8e−16 (tied), 1.3e−15 (rotated), 5.4e−16 (untied) over 500 random cases.

Interpretation: a feature's causal effect is always exactly one-dimensional in h. Neuron-set sparsity measures only how that one direction lies relative to the coordinate axes.

**Proposition 4.2 (the paper's Proposition 1).** Let W = Q[I_m, −I_m], b = 0, x_s = a e_i and x_b = 0. Then R(S) = Σ_{j∈S} W_ji² for every S.

*Proof.* Let v = w_i (a unit vector), P = P_S the coordinate projector, and R₀ = vᵀPv. Outputs are y_src = a e_i and y_base = 0, so the denominator is a². The patched preactivation of column k is a w_kᵀPv.
- Column i contributes a R₀; its antipode is negative and clipped to 0.
- For each orthogonal direction q_l, the pair ±q_l contributes ReLU(t)² + ReLU(−t)² = t² with t = a q_lᵀPv.

The numerator is therefore a²[(1 − R₀)² + Σ_{l≠i}(q_lᵀPv)²] = a²[(1 − R₀)² + ‖Pv‖² − R₀²] = a²(1 − R₀). Hence R = R₀. ∎

Checked for m ∈ {2, 3, 5}, Haar Q, all i and all S (7680 cases): maximum error 8.9e−16.

**Where it fails** (one coordinate in S; numbers are the maximum |R − ΣW²| over 60 cases):

| Condition | Max error |
|---|---|
| bias −0.1 | 0.105 |
| baseline contains the antipode (0.3 e_{i+m}) | 0.53 |
| baseline contains both members of an orthogonal pair | 0.12 |
| no antipodes (W = Q) | 0.25 |
| baseline a_l e_l, l ⊥ i, a_l = 0.6 | exact (5.6e−16) |
| same with a_l = 0.05 | 0.054 |

The single-orthogonal-feature extension is exact when a_l ≥ a|q_lᵀPv|. A sufficient condition is a_l ≥ a/2, because |uᵀPv| ≤ ½ for orthonormal u and v. The paper's patching protocol draws baseline and source amplitudes from U[0.2, 1] on trained, non-ideal W, so Proposition 4.2 is a reference value for that protocol, not an identity for it.

---

## 5. Metric dependence of the tangent (Proved; `rev8_sigma_metric.py`)

### 5.1 The Σ-projection
With ‖D‖²_Σ = tr(DΣDᵀ) and Σ ≻ 0, minimize tr((D − ΩW)Σ(D − ΩW)ᵀ) over skew Ω. Setting the skew part of the gradient to zero gives (D − ΩW)ΣWᵀ − WΣ(D − ΩW)ᵀ = 0, which is

ΩS_Σ + S_ΣΩ = DΣWᵀ − WΣDᵀ, with S_Σ = WΣWᵀ.

We solve it in the eigenbasis of S_Σ.

Checks over 200 random cases: agreement with direct Σ-weighted least squares over a skew basis to 9e−14; Σ-orthogonality of D − T to every ΩW to 1e−15; Σ = I and Σ = cI reproduce the Frobenius projection to 1e−14.

### 5.2 Σ for the data law (correction)
With x_i = z_i a_i, P(z_i = 1) = p = 1 − S and a_i ~ U(0, 1) independently:

E[x_i²] = p/3 and E[x_i x_j] = p²/4 for i ≠ j, so **Σ = (p/3 − p²/4) I + (p²/4) 11ᵀ**.

Σ is not isotropic. The centred covariance is (p/3 − p²/4) I, which is isotropic and gives exactly the Frobenius projection (difference 1e−15 on stored weights).

Because S_Σ = αWWᵀ + β(W1)(W1)ᵀ and the right-hand side is α(DWᵀ − WDᵀ) + β[(D1)(W1)ᵀ − (W1)(D1)ᵀ], **the Σ- and Frobenius projections coincide exactly when W1 = 0**. Antipodal frames satisfy this (difference 1.5e−15).

Monte Carlo with 4·10⁵ draws matches the formula to 5e−4.

Correlated law: if pairs (2k, 2k+1) share activity with mixture weight c, then E[x_{2k}x_{2k+1}] = (cp + (1 − c)p²)/4. At n = 6, S = 0.7, c = 0.6 this is 0.054, against 0.0225 for other pairs. The Σ- and Frobenius projections then differ by 78% of ‖T‖ for a random W and by 29% even on an antipodal frame.

**Stored C2 weights** (results/v7_final/C2__Dbase__s7800–7803, arm 0; read only):

| Proposal | ‖T_Σ − T_F‖/‖T_F‖ | Note |
|---|---|---|
| random D, last snapshot (t = 18000) | 0.18%–0.95% | ‖W1‖/‖W‖ = 0.04–0.20 |
| Adam's own proposal −m̂/(√v̂ + ε), stored step-12000 state | 2.2%–3.5% | ⟨∇F, T⟩ changes by ≤ 1.7%, never in sign |
| minibatch gradient | T_F = 0 exactly (invariance) | the Σ-tangent is 0.10%–0.63% of ‖G‖ |

So in the function-space metric even plain gradient steps have a small tangent component. In practice "the tangent" is metric dependent at the percent level.

### 5.3 Adam's own metric
Let M = diag(√v̂ + ε), a positive diagonal operator on vec W. With β₁ = 0, D = −ηM⁻¹G and

⟨D, ΩW⟩_M = −η⟨G, ΩW⟩_F = 0, because d/dτ L(e^{τΩ}W) = 0.

So **with β₁ = 0, Adam's step has no tangent component in Adam's own metric**. The Frobenius tangent exists only because M is not a multiple of I. Checked along a 300-step run: the relative M-inner product is at most 8.5e−17.

With β₁ > 0 the exact identity is

⟨D_t, ΩW_t⟩_{M_t} = −η Σ_s w_s ⟨G_s, Ω(W_t − W_s)⟩, bounded by η‖Ω‖₂ Σ_s w_s‖G_s‖_F‖W_t − W_s‖_F.

The identity is verified to 8e−17, and the realized value is at most 0.067 of the bound. Relative to η‖m̂‖‖ΩW‖ it has median 4e−4 and maximum 1.7e−3. Momentum therefore makes the step only slightly non-orthogonal in M.

---

## 6. What this does and does not establish

**Established.**
1. Exact sign rules on antipodal frames, for one step and for EMA moments at frozen W: the drift sign is −sign of the EMA mean radial gradient, and the per-step magnitude is up to η(c − s)/(4r).
2. On such frames the tangent carries all first-order localization change.
3. A demonstration that the history of the norm alone can drive F up (0.84 → 0.95) or down (0.84 → 0.67) from the same orientation.
4. A validated second-order formula for real Adam's drift at a critical point, positive in symmetric cases, together with explicit reversals.
5. Exact basis-free patching.
6. A correction of the Σ claim.
7. The M-orthogonality reinterpretation of the tangent.

**Not established.**
- No result integrates the drift along a trajectory with moving W beyond the toy in §2.1.
- No result is about m > 3 or n/m > 2 geometries with superposition of more than antipodal pairs.
- The drift at fit is 1e−3 of the off-fit drift and is reversed by small nonorthogonality, so **it cannot alone carry the late-alignment claim**.
- None of the computations touches a transformer.
- The certificate run in §3 is an illustration.

## 7. Files
- `analysis/theory/rev8_common.py`: model, gradients, F and ∇F, Sylvester and least-squares projections, Adam, discrete laws.
- `analysis/theory/rev8_sign_lemma.py` → `rev8_sign_lemma_errors.csv`, `rev8_sign_table.csv`, `rev8_finite_step.csv`
- `analysis/theory/rev8_ema_memory.py` → `rev8_ema_frozen.csv`, `rev8_ema_moving_r1.3.csv`, `rev8_ema_moving_r0.7.csv`
- `analysis/theory/rev8_interference.py` (modes `exact`, `ordering`, `mc`, `mc2`, `delta`) → `rev8_interference.csv`, `rev8_interference_ordering.csv`, `rev8_interference_mc.csv`, `rev8_interference_mc2.csv`, `rev8_interference_delta.csv`
- `analysis/theory/rev8_certificate.py` → `rev8_certificate.csv`
- `analysis/theory/rev8_patching.py` → `rev8_patching.csv`
- `analysis/theory/rev8_sigma_metric.py` → `rev8_sigma_metric.csv`, `rev8_sigma_stored.csv`
- `tests/test_theory_rev8.py`

## 8. Commands (single-threaded; times measured on the shared 4-CPU machine)
```
cd analysis/theory
OMP_NUM_THREADS=1 python rev8_sign_lemma.py          # ~5 s
OMP_NUM_THREADS=1 python rev8_ema_memory.py          # ~3 s
OMP_NUM_THREADS=1 python rev8_interference.py exact  # ~6 s
OMP_NUM_THREADS=1 python rev8_interference.py ordering
OMP_NUM_THREADS=1 python rev8_interference.py delta
OMP_NUM_THREADS=1 python rev8_interference.py mc     # ~5 min
OMP_NUM_THREADS=1 python rev8_interference.py mc2    # ~2 min
OMP_NUM_THREADS=1 python rev8_certificate.py         # ~15 s
OMP_NUM_THREADS=1 python rev8_patching.py
OMP_NUM_THREADS=1 python rev8_sigma_metric.py
cd ../.. && OMP_NUM_THREADS=1 python -m pytest -q tests/test_theory_rev8.py   # 60 tests, ~4 s
```
