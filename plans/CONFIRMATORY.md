# CONFIRMATORY STUDY (Paper A): pre-registration

Status: **binding**. Written and committed **before** any confirmatory run. Any change after the
first confirmatory job starts goes in `plans/DEVIATIONS.md` with a timestamp.

## 0. Why this study exists

The Paper A headline in `results/RESULTS.md` (lr × time controls the sign of Adam's privileged
basis) is **post hoc**. It came from exploratory runs E1–E6, and the pre-registered direction
(A-P1) was refuted. This document turns that story into one falsifiable hypothesis and tests it
on fresh seeds and new configurations.

## 1. Attack checks: can we kill the exploratory finding cheaply?

These checks are exploratory. They use scratch seeds 5000–5007 (data_seed 77, fixed-batch seed
78), which are disjoint from every prior seed set and from the confirmatory seeds below.
- Code: `analysis/attack/`.
- Raw output: `results/attack/`.
- Setup unless noted: L-TMS, n=40, m=10, S=0.99, imp=0.97, B=512, T=6000, cosine schedule,
  8 seeds.

| Attack | Check | Result | Verdict |
|---|---|---|---|
| Metric artefact: feature selection by the "represented" threshold | Ã over all features weighted by ‖W_i‖², no threshold (`At_wall`); fixed top-m importance set (`At_topm`) | All 40 features are represented in every non-diverged run, so the threshold is inert. `At_wall` equals Ã to within 0.005 at every lr (−0.103 / −0.062 / +0.080 / +0.183 at lr 0.002 / 0.016 / 0.064 / 0.128). `At_topm` has the same sign and a larger magnitude. | survives |
| Metric artefact: weight scale or neuron-norm imbalance (FL rises if a few rows are large; the Haar null mixes row norms) | Ã on row-normalised W (`At_rownorm`); row-norm CV | `At_rownorm` equals Ã to within 0.003. Row-norm CV is ≤0.03. FL is a per-column ratio, so it is invariant to global scale. | survives |
| Metric artefact: Ã-specific | Basis-free 4th-moment statistic: kurtosis of W entries divided by its Haar-rotation mean | Tracks Ã exactly: 0.81 / 0.89 / 1.17 / 1.40 at m=10; **4.6** at m=20, lr 0.064 (Ã=+0.64). SGD-m gives 1.003. | survives |
| A few features dominate | Median feature FL vs null FL0 | Median moves with the mean: 0.30 → 0.46 vs FL0=0.38 | survives |
| lr ↔ loss confound | Final probe loss across lr | 0.006–0.007 from lr 0.002 to 0.064, while Ã goes from −0.10 to +0.08. Only lr 0.128 is degraded (0.024). | survives (lr 0.128 is excluded from the confirmatory grid) |
| Numerics | float64 vs float32 at lr 0.004 and 0.064 | −0.089 vs −0.081; +0.080 vs +0.079 | survives |
| "lr × time" is the wrong clock | Collapse on prior logs (eval, tune and x_long; every 250-step checkpoint) | Variance unexplained by a 1-D curve: **t: 73%, ηt: 8.4%, η²t: 1.8%**. Fitted exponent of η in the clock η^a·T (final values, seed bootstrap): **â = 1.75 [1.54, 2.06]**. | finding **refined**: the clock is ≈η²t, not ηt |
| — | Fresh scratch seeds, η²T-matched pairs | (0.064, 3k) vs (0.032, 12k): +0.050 vs +0.048. (0.032, 3k) vs (0.064, 750): −0.029 vs −0.028. (0.016, 3k) vs (0.008, 12k): −0.079 vs −0.053, so the match is worst at small η²T, where a fast ηt transient still matters. | supports η²t at moderate and large η²T |
| Noise needed? | Fixed batch of 2048 samples reused every step (deterministic GD on a finite set) vs fresh B=2048 batches; 6 seeds | lr 0.064: **fixed −0.029 vs fresh +0.059**. lr 0.004: −0.059 vs −0.069. | positive drift **requires gradient noise**; the anti-aligned transient does not |
| Mechanism | Adam's adaptive sharpness proxy Φ(W)=Σ_ij √E_x[g_ij²] (the sum of Adam's own denominators), in the neuron frame vs 64 Haar frames; z-score | Adam z = +2.6 (lr 0.002), +1.7 (0.016), −2.2 (0.064), −3.9 (0.128). SGD-m −0.2. Signum +1.6. Init +0.1. | consistent with slow-SDE theory: the aligned phase is where Φ falls below the orbit average |

Caveats from the attacks:
- At very small batch (B=64), small-lr Adam is *more* anti-aligned (−0.117 vs −0.069 at
  B=2048). So noise strengthens the early dense transient too.
- The fixed-batch arm overfits slightly (probe loss 0.008 vs 0.006).
- Neither caveat kills the finding. Both are reasons batch size is only secondary below.

## 2. Hypothesis H\* (one sentence)

> In a model whose loss is exactly invariant to hidden rotations, Adam's privileged basis is the
> sum of two processes on different clocks:
> 1. a **fast sign-descent transient** (clock ≈ ηt) that pushes the Haar-isotropic init to a
>    dense, *anti-aligned* code;
> 2. a **slow, gradient-noise-driven drift along the O(m) symmetry orbit** (clock ≈ η²t)
>    that lowers Adam's adaptive sharpness Φ and whose low-Φ orientations are
>    *feature-aligned*.
>
> So the sign of Adam's basis is not an equilibrium property of Adam. It is a monotone function
> of η²t, and it vanishes in the noiseless limit.

**Theory sketch.**
1. Near the minimizer manifold Γ, which here contains the orbit {QW : Q ∈ O(m)}, the
   slow-SDE / Katzenberger analysis of adaptive methods applies:
   - Li, Wen & Lyu 2025, arXiv 2511.02773, "Adam Reduces a Unique Form of Sharpness";
   - the fine-grained follow-up, arXiv 2612.00236, which covers practical β₂ scaling.
2. In that analysis, the projected dynamics move along Γ on a timescale of O(η⁻²) steps, with a
   drift that is a semi-gradient of a preconditioned sharpness. Under label-noise-like noise
   this sharpness is tr(Diag(H)^{1/2}), in contrast to tr(H) for SGD.
3. tr(H) is invariant under hidden rotations, so SGD-m has no drift along the orbit. That is
   our proven Haar null.
4. tr(Diag(H)^{1/2}), and its noise-covariance analogue Φ, are *not* rotation-invariant
   because Diag is taken in the parameter coordinates. So Adam drifts along the orbit towards
   low-Φ frames.
5. For a sparse-feature autoencoder, per-coordinate curvature and noise are concentrated when
   each hidden unit serves few features. √· is concave, so Σ√diag is minimised by
   concentrating each feature's mass on few coordinates, which means alignment.
6. Prediction: Ã = F(η²t), with F increasing, plus an O(ηt) early transient.
7. With no gradient noise the O(η⁻²) drift term disappears (it is driven by the noise
   covariance), leaving only the transient.

This explains the existing pattern:
- higher lr and longer training help, and η²t collapses the data;
- smaller batch helps at high lr;
- large ε turns Adam into SGD with a rescaled lr, so the regularizer becomes rotation-invariant;
- Signum is shifted (no √v rescaling, so the clock constant differs);
- the frame is tracked exactly (the regularizer is defined in the optimizer's frame);
- the ReLU gap closes at high lr (the same slow drift towards aligned, monosemantic frames).

Novelty relative to prior work:
- Elhage et al. 2023 ("Privileged Bases in the Transformer Residual Stream") attribute outlier
  bases to Adam only by elimination.
- Li et al. 2025 give the regularizer but never connect it to privileged bases or
  superposition.
- We would be the first to show that the *direction* of the Adam basis (dense vs monosemantic)
  is set by the η²t clock of this regularizer, with an exact rotation-symmetric null.

## 3. Design

**Seeds.** All seeds are fresh.
- Model seeds **3000–3011** (12 per cell). The rotH Haar seed is seed+7,777,777.
- data_seed **31**.
- Ã null seed 4242. Probe seed 999. Φ-probe seed 9999 (8192 samples).
- All of these are disjoint from: tuning seeds 0–7, eval seeds 100–131, exploratory seeds
  200–215, scratch seeds 5000–5007, and data seeds 1, 2, 3, 77 and 78.

**Fixed settings (as in Paper A).**
- Adam: β=(0.9, 0.999), ε=1e-8.
- B=512. Warmup 200 steps, then cosine decay to 0.1.
- Code: `src/` at the commit of this file.

**L-TMS configs** (generalisation axes):

| id | n | m | S | importance |
|---|---|---|---|---|
| C1 | 40 | 10 | 0.99 | 0.97^i (original) |
| C2 | 40 | 20 | 0.99 | 0.97^i |
| C3 | 80 | 20 | 0.99 | 0.97^i |
| C4 | 40 | 10 | 0.95 | 0.97^i |
| C5 | 40 | 10 | 0.99 | uniform (imp=1.0) |
| C6 | 40 | 20 | 0.95 | uniform (imp=1.0) |

The configs cover 3 (n, m) pairs, 2 sparsities, and importance-weighted vs uniform.

**Grid per config (Adam, neuron frame).** η ∈ {0.004, 0.016, 0.064} × T ∈ {1500, 6000, 24000},
which gives 9 cells. The grid contains two built-in matched pairs of each kind:
- η²T-matched (ηT differs 4×):
  - (0.004, 24k) ≡ (0.016, 1.5k), η²T = 0.384;
  - (0.016, 24k) ≡ (0.064, 1.5k), η²T = 6.14.
- ηT-matched (η²T differs 4×):
  - (0.004, 24k) ≡ (0.016, 6k), ηT = 96;
  - (0.016, 24k) ≡ (0.064, 6k), ηT = 384.

**Controls.**
- Adam-rotH at (0.064, 24k) in C1, C2 and C3. Record Ã in the neuron frame and Ã_R in Adam's
  own frame.
- SGD-m at lr 3.2, T=6000 in C1.

**Noiseless arm (C1 only).** η=0.064, T=6000, B=2048: fixed batch (seed 32) vs fresh batches.

**ReLU AE (R-AE, n=40, m=10, S=0.99, imp=0.97).**
- Arms: Adam and Adam-rotH.
- Grid: η ∈ {0.001, 0.004, 0.016} × T ∈ {1500, 6000, 24000}, 12 seeds.
- Readout: MS at the final step. The matched-loss readout is reported as secondary.

**Measurements at the final step.**
- Ã: the Paper A definition, 64 Haar rotations.
- z_Φ: (Φ(own frame) − mean Haar Φ) / sd Haar Φ, over 64 rotations, 8192-sample probe, using
  the per-sample gradient formula in `analysis/attack/phi.py`.
- Probe loss and nrep.

**Exclusions (fixed now).** A run is excluded if:
- its loss is non-finite; or
- its final probe loss exceeds 3× the median of the η=0.004 cells of the same config and T.

If more than 25% of a cell's runs are excluded, the cell is NA. Any test that needs an NA cell
counts as **failed**.

**Compute estimate.** Single thread, measured ≈0.38 ms per step per model at n=40, m=10.
- L-TMS Adam grid: 94.5k steps × 12 seeds per config ≈ 7.2 min, scaled by ≈1/1/2/1/1/1.2
  across C1–C6: ≈ 52 min.
- rotH and SGD controls: ≈ 7 min.
- Noiseless arm: ≈ 4 min.
- R-AE (2 arms): ≈ 15 min.
- Total ≈ **1.3 CPU-h**, at most 4 single-thread workers. Hard cap 1.5 CPU-h: if it is
  exceeded, the C6 grid is dropped, and that is logged.

## 4. Pre-registered predictions

Statistics:
- 95% CIs are percentile bootstraps over seeds (10k resamples).
- Differences between cells are unpaired, because different T means different trajectories,
  even though the seeds are shared.
- The p-value for each primary test is a one-sided bootstrap p.
- **Holm–Bonferroni across the 5 primary tests, α = 0.05.**

### Sanity gates (not in the Holm family)

If a gate fails, the study is invalid and is reported as such.
- G1: Adam-rotH neuron-frame |Ã| ≤ 0.02 in C1–C3, and SGD-m |Ã| ≤ 0.02.
- G2 (frame tracking): |Ã_R(rotH) − Ã(Adam)| ≤ 0.03 at (0.064, 24k) in C1–C3.

### Primary tests

**P1 (sign reversal along the clock).** Statistic: the mean over C1–C6 of
Ã(0.064, 24k) − Ã(0.004, 1.5k). Prediction: ≥ +0.10, and the CI lower bound > 0.
Generalisation criterion: in ≥5 of the 6 configs, both of these hold:
- Ã(0.064, 24k) ≥ +0.05, with the CI excluding 0;
- Ã(0.004, 1.5k) ≤ −0.03, with the CI excluding 0.

**P2 (the clock is η², not η).**
- Model: fit Ã = poly₃,c(a·ln η + ln T) with a separate cubic per config and a common exponent
  a (grid 0.5–3.5, step 0.025), on final values of all 54 cells × seeds.
- Prediction: â ∈ [1.4, 2.6], and the seed-bootstrap (1k) 95% CI lower bound **> 1.25**. This
  rejects the ηt clock (a=1).
- The p-value is the bootstrap fraction with â ≤ 1.
- Secondary:
  - the per-config â lies in [1.25, 3] in ≥5 of 6 configs;
  - mean |ΔÃ| over the 12 ηT-matched pairs exceeds mean |ΔÃ| over the 12 η²T-matched pairs
    (2 pairs × 6 configs each), with the CI of the difference > 0.

**P3 (mechanism: the adaptive-sharpness proxy falls as alignment rises).** Two parts:
- Within each config, Spearman(ln η²T, mean z_Φ over cells) ≤ −0.6 in ≥5 of 6 configs.
- Pooled over runs: mean z_Φ at (0.064, 24k) < 0, with the CI excluding 0 when averaged over
  configs.

The p-value is the bootstrap p of the pooled z_Φ at (0.064, 24k) being < 0.

**P4 (noise is required for the aligned drift).** In C1 at η=0.064, T=6000, B=2048:
- Ã(fixed batch) − Ã(fresh batch) ≤ −0.04, with the CI upper bound < 0;
- and Ã(fixed) ≤ +0.01.

**P5 (ReLU AE: the frame cost closes along the same clock).** Define
gap = MS(Adam) − MS(Adam-rotH) per cell.
- Prediction:
  - gap(0.001, 1.5k) ≤ −0.02, with the CI excluding 0;
  - gap(0.016, 24k) ≥ −0.01;
  - Spearman(ln η²T, gap) over the 9 cells ≥ +0.7.
- The p-value is the bootstrap p of gap(0.016, 24k) − gap(0.001, 1.5k) > 0.

### Secondary (no multiplicity correction; reported as exploratory)

- S1: Ã(0.064, 24k) in C2 (m=20) ≥ +0.3. This replicates the +0.56 result.
- S2: Spearman(Ã, −z_Φ) across all L-TMS runs ≥ 0.5.
- S3: the uniform-importance configs (C5, C6) show the same sign pattern as C1/C2.
- S4: R-AE η²T-matched pair (0.004, 24k) vs (0.016, 1.5k): |Δgap| ≤ 0.015.

## 5. Kill criteria (decided now)

- **P2 fails** (the CI lower bound ≤ 1.25, or â is outside [1.4, 2.6]): drop the η²t /
  slow-SDE claim. Report the clock as "lr × time" (empirical) only.
- **P1 fails, or its generalisation criterion fails in ≥2 configs**: drop "long-η²t Adam is
  aligned" as a general claim. The paper becomes "Adam creates a basis whose sign is
  configuration-dependent".
- **P3 fails**: drop all mechanism language that ties the result to Li et al.'s regularizer.
- **P4 fails**: drop "noise-driven".
- **P1 and P2 both fail**: the Paper A headline is abandoned. Only the pre-registered results
  (Haar null, Signum anti-alignment, ε dose-response, ReLU frame cost at low lr) are kept.
- Every outcome is reported in RESULTS.md under "Confirmatory", whatever the result.
