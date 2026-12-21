# Protocol v4: tangent-removal continuation study

**Date written:** 2026-12-21. Written after the C2 pilot (seeds 7000–7003) and before any final-seed run. It is committed and pushed before the final runs start. This file is a dated, versioned protocol in this repository. It is **not** an external preregistration.

Earlier protocols are unchanged:
- `plans/PLAN.md`
- `plans/CONFIRMATORY.md`
- `plans/PROTOCOL_v3.md`
- `plans/PROTOCOL_v3.1.md`

## Question

When training resumes from a randomly rotated but functionally identical checkpoint, does the tangential (symmetry-orbit) component of Adam's update cause the increase in feature localization while the represented function stays approximately stable?

## Setting (identical to the Section 4 checkpoint intervention, `src/intervene.py`)

- **Model and configurations.** Tied L-TMS, x̂ = ReLU(WᵀWx + b).
  - C2: n=40, m=20, S=0.99, importance 0.97^i. This is the primary configuration.
  - C1: n=40, m=10, S=0.99, importance 0.97^i. Replication.
  - C6: n=40, m=20, S=0.95, uniform importance. Replication.
- **Checkpoints.** For seed s: Adam(0.064), 6000 steps, warmup 200, cosine to 0.1. Initialization from Generator(s); fresh batches with B=512 from Generator(s+333,333). The bias learning rate equals η. This is the Section 4 setting, not the 0.3η of the η–T sweep and the mechanism runs.
- **Continuation.**
  - Peak η_c = 0.016, 12,000 steps, warmup 200, cosine to 0.1.
  - Optimizer state is reset to zero in every arm.
  - Batches come from Generator(s+444,444), and every slot of a checkpoint sees the same batches.
  - Starts are Q_k W*: Q_0 = I and Q_1..4 = haar(4, m, Generator(s+666,666)). These are the same four Haar starts as in Section 4.
  - Every copy computes exactly the checkpoint's function at step 0.
- **Arms** (`src/continuation.py`). Each arm updates its moments from its own gradients in the fixed laboratory frame. The bias rule is unchanged: Adam on b, or SGD-m on b in the SGD-m arm. D is the proposed Adam increment for W. Ω is the skew-symmetric minimizer of ‖D − ΩW‖_F, found by the Sylvester solve ΩS + SΩ = DWᵀ − WDᵀ with S = WWᵀ in its eigenbasis; denominators are floored at 10⁻¹² · max eig(S).
  - `adam`: ordinary Adam. Starts Q_0..Q_4.
  - `sgdm`: SGD with heavy-ball momentum 0.9, lr 1.6. Starts Q_0..Q_4.
  - `tanrm`: apply H = D − ΩW.
  - `tanrm_n`: apply H·‖D‖_F/‖H‖_F. If ‖H‖ ≤ 10⁻⁸‖D‖, apply H unscaled. Starts Q_0..Q_4.
  - `proc`: finite-step control. Y = W + D; apply RY, where R = argmin over orthogonal R of ‖RY − W‖_F. RY has the same Gram matrix and outputs as Y for the same proposed bias (unit test). Moments are not rotated.
  - `proc_m`: as `proc`, and also M_W ← R·M_W. This tests sensitivity to the state convention.
  - `scalv`: the coordinatewise second moment of W is replaced by one scalar (the running mean of g² over W). The first moment is unchanged and the bias keeps coordinatewise Adam. This optimizer is rotation-equivariant.
  - `scalv_n`: the `scalv` direction rescaled to the norm of the coordinatewise Adam step. That step is built from the same first moment and a shadow coordinatewise second moment of this arm's own gradients.
  - `b1zero`: Adam with β₁ = 0.
  - Arms without a listed start use Q_1..Q_4.
- **Logging.**
  - Snapshots at t ∈ {0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 300, 500, 1k, 1.5k, 2k, 3k, 4k, 6k, 8k, 10k, 12k}.
  - Per step (float64), split of the applied W step:
    - Forward attribution: rot = FL(e^Ω W) − FL(W).
    - Reversed attribution, using e^{−Ω}(W + dW) as the intermediate state.
    - Absolute disagreement between the two attributions.
    - Steps on which the represented set changes, or any represented feature's maximizing neuron changes.
    - Path length Σ‖dW‖ and Σ‖dW‖².
    - Applied and proposed tangent energy.
  - The same quantities over the windows [1, 200], [201, 2000] and [2001, 12000], and per step for t ≤ 50.

## Seeds

- **Pilot:** C2, checkpoints 7000–7003. Used for timing and paired variability only. Reported separately and not pooled.
- **Final:** checkpoints 7100–7115 (16) for each of C2, C1 and C6. These are the original Section 4 checkpoints, regenerated deterministically. C6 checkpoints are new.

**Sample size.** The pilot SD of the per-checkpoint paired difference in C2 was 0.026, with a mean of 0.31. With n = 16 the expected 95% CI half-width is about 0.014, below the C2 precision target of 0.02. We keep n = 16 as in Section 4. C1 has no pilot: its Section 4 rise was 0.034 (SD of seed means ≈ 0.008), so n = 16 is expected to give a half-width ≤ 0.005.

## Primary endpoint and decision rule

For each checkpoint, the primary statistic is P = mean over the 4 Haar copies k of [ΔÃ_k(adam) − ΔÃ_k(tanrm_n)].
- ΔÃ = Ã(12k) − Ã(0).
- Ã = (FL − f(m))/(1 − f(m)), with the exact f(m) and the represented set re-evaluated at each snapshot.
- Copies are paired by rotation. The checkpoint seed is the independent unit.

Test: one-sided paired t-test of P > 0 in each configuration, with Holm correction over {C2, C1, C6}. Also reported: the exact sign-flip test, and a seed bootstrap (10,000 resamples) giving 95% and 90% CIs.

Smallest effect of interest (SESOI): 0.05 (C2, C6) and 0.01 (C1). These match the protocol v3 values for C2 and C1.

Verdicts per configuration:
- **"Tangent removal reduces localization by more than the SESOI":** Holm p < 0.05 and the 95% CI lower bound is above the SESOI.
- **"Reduction detected, below or overlapping the SESOI":** Holm p < 0.05 and the 95% CI lower bound is above 0, but not above the SESOI.
- **"No detected reduction":** otherwise. This verdict is not evidence of no effect.

**Stability.** We test the stability of the represented function, not only the loss.

- Primary stability margin: the per-checkpoint difference in relative prediction drift, pred(tanrm_n) − pred(adam), has a 90% CI inside ±0.02 (TOST).
- The same rule is applied to Gram drift.
- Prediction drift is measured on 16,384 samples from Generator(424242) as ‖ŷ_t − ŷ_0‖_F/‖ŷ_0‖_F.
- Reported, without an equivalence decision:
  - the maximum sampled absolute drift
  - bias drift and Procrustes residual
  - test loss and per-feature errors (worst feature)
  - functional coverage (x̂_i(e_i) ≥ 0.5)
  - the SGD-m reference
- If stability fails, the causal claim is restricted to "localization change", and the functional change is reported.

We will not infer equivalence from a non-significant difference.

**Failure rules.** No exclusions. A checkpoint or slot with non-finite weights is reported as a failure and dropped from that contrast only.

## Secondary analyses (reported separately; no multiplicity claims)

- **Tangent removal without norm rescaling:** adam − tanrm.
- **Finite-step control:** adam − proc, and the state-convention sensitivity proc vs proc_m.
- **Source of the tangent:**
  - scalv and scalv_n against adam.
  - b1zero against adam.
  - A tangent that vanishes under scalv identifies the coordinatewise second moment as its source.
  - Note (unit test `test_momentum_tangent_conservation`): with a zero initial state, heavy ball and scalar-v Adam take exactly horizontal steps, because skew(m_t W_tᵀ) obeys L_{t+1} = βL_t. A tangent from momentum alone requires state that carries angular momentum.
- **Unrotated controls:** adam, sgdm and tanrm_n from Q_0.
- **Endpoint Procrustes decomposition:** rotation part Ã(Q*W_0) − Ã(W_0) and the remainder, per copy.
- **Finite-step attribution sensitivity:** cumulative forward vs reversed attribution, absolute disagreement, and the fraction of steps that change the represented set or the maximizing neuron. Cumulative rotational contributions can exceed the net change because the non-rotational part can be negative.
- **Fixed-feature-set sensitivity:** Ã on the represented set at step 0.
- **Dense early window:** t ≤ 50 and [1, 200].

## Exploratory parts (not confirmatory; held-out seeds)

- **A. Direction, early phase** (`scripts/run_direction.py early`, seeds 9700–9707).
  - Test whether the ±sign(w) approximation predicts the sign of the per-column change in φ = w_k²/‖w‖² on Adam's early steps.
  - Initialization scales ×1 and ×4.
  - Measure the tangent contribution separately from the total column change.
- **B. Direction, late phase** (`scripts/run_direction.py late`, seeds 9710–9713).
  - Rotations exp(sA) of fitted checkpoints span a range of starting Ã, plus Haar starts. State is reset.
  - Compare Adam with scalar-v Adam, η = 0.016 constant after warmup, 1200 steps.
  - Measure one-step and window changes against the starting Ã, during and after warmup.
- **C. Transfer** (`src/untied.py`, seeds 9800–9815). Untied linear encoder/decoder with output ReLU, symmetric under (QE, DQᵀ) with an extra GL(m) scaling freedom. Same intervention with adam, scalv and sgdm. Report:
  - encoder-column and decoder-row Ã
  - norms
  - product drift
  - prediction drift
- **D. Geometry certificate** (`analysis/review/fl_upper.py`). Not a run.
- **E. Width-80 long schedules** (`scripts/run_long80.py`, seeds 9500–9507). 48k and 96k cosine schedules.

## Compute budget

- Final continuation: 48 checkpoints × about 330 s ≈ 4.4 CPU-h.
- Cap: 6 CPU-h. If the cap is reached, complete C2, then C1, then C6, in seed order, and report the shortfall.
- Exploratory parts: ≤ 3 CPU-h in total.
