# PROTOCOL v3.1: does the noise effect survive matching Adam's update size?

- **Version:** 3.1. **Date:** 2026-12-20 (UTC). Written after two pilots (below) and committed and pushed **before any run on the final seeds**. Later changes go to `plans/DEVIATIONS.md` with a timestamp.
- **Status.** This is an addendum to `plans/PROTOCOL_v3.md`. It does not change v3 or its results, including Study N (seeds 8100–8115). As with v3, this is a dated protocol in this repository, written by the same team after pilots. It is **not** an external preregistration.
- **Why.** In Study N, minibatch noise raised Adam's final alignment Ã at a fixed nominal learning rate. It also raised Adam's per-step update norm 3–8×. This study asks whether noise raises alignment beyond what that change in update size produces.

## 0. What was already seen

- All Study N results (`results/noise_final/`) and the exploratory full-batch follow-up (`results/noise_followup/`).
- Pilot 1, seeds 8300–8303: arms lam0, lam1, lam0_mag1, lam1_mag0 (`results/noise_matched_pilot/`).
- Pilot 2, seeds 8304–8307: the same arms plus iso1 (`results/noise_matched_pilot2/`).
- Pilot results (4 seeds each), used only to fix the design and sample size. R is defined in §3.

  | Pilot | R_C1 | R_C2 | SD of R, C1 / C2 |
  |---|---|---|---|
  | 1 | −0.016 | +0.052 | 0.030 / 0.125 |
  | 2 | +0.009 | +0.063 | — |

  In pilot 2, iso1 gave Ã ≈ 0.003 (C1) and 0.001 (C2), against 0.08 and 0.37 for lam1.
- Pilot seeds are never pooled with final seeds.

## 1. Design

Settings follow Study N exactly:
- C1 (n=40, m=10) and C2 (n=40, m=20); S=0.99; Iᵢ = 0.97^(i−1).
- Finite dataset of N=2048 per seed; minibatch B=512 drawn uniformly without replacement.
- Adam β=(0.9, 0.999), ε=1e-8; η=0.064; T=6000; warmup 200, then cosine decay to 0.1.
- Common test set of 32,768 samples.

Arms are per seed. All arms share the initialization, the dataset and the sequence of minibatch indices. Code: `src/noise.py`, `scripts/run_noise_matched.py final`.

| Arm | Gradient fed to Adam | Applied update |
|---|---|---|
| lam0 | g_full | Adam step |
| lam1 | g_full + (g_batch − g_full) | Adam step |
| lam0_mag1 | g_full | Adam step rescaled, per step and per tensor, to the Frobenius norm of lam1's step |
| lam1_mag0 | as lam1 | Adam step rescaled to the norm of lam0's step |
| iso1 | g_full + ξ, with ξ an isotropic Gaussian direction of norm ‖g_batch − g_full‖ (per tensor, per step) | Adam step |

Rescaling the applied update leaves Adam's moment estimates untouched. The final seeds are **8310–8341 (32 seeds)**.

## 2. Seed count

The pilot SD of R in C2 is 0.125. With 32 seeds, the 90% CI half-width is about 0.038, against a SESOI of 0.10, so an equivalence conclusion is attainable. With 16 seeds it would be 0.055. In C1, SD 0.030 gives a half-width of 0.009, against a SESOI of 0.03.

## 3. Primary analysis

The SESOIs are the same as in Study N: 0.03 (C1) and 0.10 (C2).

**R_c = Ã(lam1) − Ã(lam0_mag1)** in configuration c. This is the noise effect remaining at matched update size.
- Ã is computed on the final weights with the exact Haar null.
- The unit is the seed; the contrast is paired.
- Holm correction across {R_C1, R_C2}, using one-sided paired t p-values (H1: R > 0).

Decision rule, per configuration:
1. **Noise effect beyond update size.** Holm-adjusted p < 0.05 **and** the bootstrap 95% CI lower bound > 0. It is called practically relevant if that lower bound exceeds the SESOI.
2. **Update size accounts for the noise effect within the SESOI.** Otherwise, if the bootstrap 90% CI of R lies inside (−SESOI, +SESOI). This is TOST at α = 0.05.
3. **Inconclusive.** Otherwise.

The bootstrap uses 10,000 resamples of seeds. As a robustness check we also report the exact paired sign-flip permutation p-value; with 32 seeds its minimum is 2⁻³².

## 4. Secondary analyses (no decision rule; all reported)

- D = Ã(lam1) − Ã(lam0). A replication of Study N on new seeds.
- M = Ã(lam0_mag1) − Ã(lam0). The effect of update size without noise.
- Fraction of D explained by update size, M/D, with a bootstrap CI.
- Ã(lam1_mag0) − Ã(lam0). The noise effect at the small, full-batch update size.
- iso1 − lam1 and iso1 − lam0. Whether the structure of the noise matters, not only its size.
- Ã against cumulative displacement D_T = Σ‖ΔW_t‖_F and V_T = Σ‖ΔW_t‖²_F. Per configuration.
- Test loss, functional coverage and antipodal pairs per arm.

## 5. Exclusions

None. Runs with non-finite loss or weights are reported and kept as failures; none occurred in the pilots.

## 6. Compute

Estimated at about 0.9 CPU-h; cap 1.5 CPU-h. If the cap is reached, analyse the completed seeds in order (8310 upward) and report the shortfall.
