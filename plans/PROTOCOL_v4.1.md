# Protocol v4.1: fresh-checkpoint replication, direct functional comparison, exact replay

**Date written:** 2026-12-21. Written after a C2 pilot on checkpoints 7000–7003, which are the v4 pilot checkpoints and are disjoint from every final seed. Committed and pushed **before any final run**. This is a dated, versioned protocol in this repository, **not** an external preregistration.

Protocols v4 and earlier are unchanged. This protocol responds to an external review. That review asked for four things: direct between-arm prediction comparisons instead of equal drift magnitudes; an exact function-preserving replay of the Adam trajectory; reversed-tangent and randomized-tangent controls; and an independent confirmation on fresh checkpoints.

## Setting

Identical to protocol v4 (`src/continuation.py`) except for the arms:
- Configurations C2 (primary), C1 and C6.
- Base: Adam(0.064) for 6000 steps, bias rate η.
- Continuation: η_c = 0.016 for 12,000 steps, warmup 200, cosine to 0.1; optimizer state reset.
- 4 Haar starts per checkpoint from Generator(s+666,666).
- Shared batches from Generator(s+444,444).

Implementation: `src/continuation2.py` and `scripts/run_v41.py`. Tests: `tests/test_continuation2.py`.

## Arms

All arms use the four Haar starts. D is the proposed Adam increment, T = ΩW its orbit-tangent part, and H = D − T.

| Arm | Update | Notes |
|---|---|---|
| `adam` | Ordinary Adam | The reference arm. |
| `adam_alt` | Ordinary Adam | Independent batch stream from Generator(s+555,555). This is the resampling reference for functional disagreement. |
| `tanrm_n` | H rescaled to ‖D‖ | As in v4. |
| `tanrev_n` | H − T rescaled to ‖D‖ | Tangent reversed. |
| `tanrand_n` | H + T′ rescaled to ‖D‖ | T′ = Ω′W, with Ω′ a fresh random skew matrix each step and ‖T′‖ = ‖T‖. |
| `sgdm` | Heavy-ball momentum 0.9, lr 1.6 | |

**Replay (not fed back into the optimizer).** For the `adam` arm: Z₀ = W₀; R_t = argmin over orthogonal R of ‖R W_t − Z_{t−1}‖_F; Z_t = R_t W_t. Then Z_tᵀZ_t = W_tᵀW_t at every step, so Z computes the adam arm's function at every step.

## Seeds

- **Pilot:** C2, checkpoints 7000–7003. Reported separately in `results/v41_pilot/` and not pooled.
- **Final:** fresh checkpoints 7200–7215 for each of C2, C1 and C6. These were never used in any earlier study, so the final runs replicate v4 independently of its checkpoints.

**Sample size.** In the pilot, the per-checkpoint SD was 0.027 for the primary difference and 0.0006 for the functional difference. Their means were 0.31 and −0.0097. With n = 16, the expected 95% CI half-widths are about 0.014 and 0.0003, well inside the precision targets of 0.02 and 0.002.

## Primary analyses

Each analysis is a family of three configurations, Holm-corrected within the family. The checkpoint seed is the unit, and the four copies are averaged within a checkpoint.

1. **Replication of v4.** P = mean over copies of ΔÃ(adam) − ΔÃ(tanrm_n). Test: one-sided paired t-test, P > 0. SESOI and verdict wording are as in v4: 0.05 for C2 and C6, 0.01 for C1.
2. **Direct functional comparison.**
   - Disagreement: pair(arm) = ‖Y_arm − Y_adam‖_F / ‖Y_0‖_F, measured at 12k steps on the v4 probe (16,384 samples, default_rng(424242)).
   - Statistic: F = pair(tanrm_n) − pair(adam_alt).
   - Test: one-sided paired t-test, F < 0.
   - Verdict "removal changes predictions less than resampling the minibatch stream" requires Holm p < 0.05 and a 95% CI upper bound below 0. Otherwise the verdict is "not shown". No equivalence is inferred from a non-significant result.

## Secondary analyses

All are reported with 95% and 90% CIs; none has a decision rule.

- **Gram disagreement:** ‖G_arm − G_adam‖ / ‖G_0‖.
- **Cosine of the displacement vectors:** (Y_arm − Y_0) against (Y_adam − Y_0).
- **Per-feature reconstruction:** maximum over features i of |ŷ_arm(e_i)_i − ŷ_adam(e_i)_i|.
- **Co-activation inputs:** disagreement on all 780 inputs e_i + e_j.
- **Loss and coverage.**
- **Directional specificity:**
  - ΔÃ(tanrev_n), with the prediction that it is < 0;
  - ΔÃ(tanrand_n) − ΔÃ(tanrm_n), with the prediction that it is ≈ 0.
- **Replay:**
  - ΔÃ of Z against ΔÃ of W;
  - the maximum prediction disagreement between Z and W, expected at float32 precision.
- **Resampling reference:** ΔÃ(adam_alt) − ΔÃ(adam).

## Exclusions and compute

- **Exclusions:** none. Any non-finite run is reported as such.
- **Compute cap:** 3 CPU-h. Expected about 2.0 CPU-h, at about 150 s per checkpoint.
