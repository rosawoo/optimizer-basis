# PROTOCOL v3: checkpoint-rotation intervention and matched-objective noise intervention

- **Version:** 3.0. **Date:** 2026-12-20 (UTC). Written and committed **after** the pilots listed
  below and **before** any run on the final seeds. Any later change goes into
  `plans/DEVIATIONS.md` with a timestamp.
- **Status of earlier studies.** Unchanged. Study 1 (`plans/PLAN.md`) and Study 2
  (`plans/CONFIRMATORY.md`) keep their original verdicts, including the failure of P1 under the
  void-cell rule. Nothing here re-scores them.
- **Is this preregistered?** It is a protocol fixed before the final runs and committed to this
  repository with a timestamp. It is **not** registered with an external registry, and it was
  written by the same team after looking at pilots *and* at the existing Study 2 data. The paper
  calls it a "protocol written before the final runs", not a preregistration.

## 0. What was already seen

- All Study 1 and Study 2 data, including the audit in `results/audit/` (antipodal-pair geometry
  of the n=40, m=20 configurations; P1 sensitivity; P5 statistics).
- Pilot A (noise): seeds 8000–8003, C1 and C2, the exact design below. `results/noise_pilot/`.
- Pilot B (intervention): seeds 7000–7003, C1 and C2, continuation rates 0.004/0.016/0.064.
  `results/intervene_pilot/`, geometry in `results/intervene_pilot/geometry.csv`.
- Pilot results (used only to fix the design and sample size): see §5.

Pilot seeds are never pooled with final seeds.

## 1. Questions

Q1 (intervention). Starting from a converged Adam checkpoint, do Haar-rotated copies (identical
predictions) move back toward the neuron axes under Adam, while their Gram matrix and predictions
stay as stable as under an equivariant optimizer? Equivalently: is Adam's alignment an attractor
along the symmetry orbit, reachable by orbit motion alone?

Q2 (noise). With the empirical objective, data, initialization, schedule and update count held
fixed, does minibatch-gradient noise change Adam's final alignment?

## 2. Shared settings

- Model: tied L-TMS, x̂ = ReLU(WᵀWx + b). Loss Σᵢ Iᵢ(xᵢ − x̂ᵢ)², averaged over samples.
- C1: n=40, m=10, S=0.99, Iᵢ=0.97^(i−1). C2: n=40, m=20, S=0.99, Iᵢ=0.97^(i−1).
- Adam β=(0.9, 0.999), ε=1e-8, bias correction; SGD-m momentum 0.9. Schedule: linear warmup over
  200 steps, cosine decay to 0.1 of the peak at the last step.
- Common independent test set: 32,768 samples from Generator(424242), shared by every model of a
  configuration. Offline geometry uses a separate 16,384-sample set (numpy seed 31337).
- Ã: feature localization normalized by its Haar mean. Online logs use 64 rotations; **all
  reported final values are recomputed offline with 256 rotations** (`analysis/audit/geometry.py`).
- Represented feature (norm rule, as before): ‖W_:,i‖ > 0.5 maxₖ‖W_:,k‖. Functional coverage:
  ReLU((WᵀW)ᵢᵢ + bᵢ) ≥ 0.5 (unit input, c = 1).

## 3. Study I: Haar-rotated checkpoint intervention

Code: `src/intervene.py`, `scripts/run_intervene.py final`, `analysis/analyze_intervene.py final`.

- Final seeds: **7100–7115 (16)**.
- Base: Adam η_b = 0.064, T_b = 6000, B = 512, fresh samples, per seed.
- Continuation: T_c = 12,000 steps, B = 512, η_c ∈ {0.004, 0.016, 0.064} for Adam and 1.6 for SGD-m.
  Same minibatches for every copy of a seed.
- Copies per seed: `cont` (Adam, state kept), `reset_I` (Adam, state reset), `reset_H1..H4`
  (Adam, Q_k W*, state reset), `sgd_I`, `sgd_H1` (SGD-m, state reset). Copies are paired
  measurements of one checkpoint; the unit of analysis is the seed.

**Primary rate.** η_c = 0.016 in both configurations. Rule fixed from the pilot: the largest η_c at
which the pilot's excess Procrustes residual (Haar copies minus `sgd_H1`) was ≤ 0.01 in every
pilot seed of both configurations. (0.064 fails it in both.) 0.004 and 0.064 are secondary.

**Primary outcomes (per seed, at t = T_c, paired):**
- I-1 (rise): ΔR = mean_k[Ã(H_k, T) − Ã(H_k, 0)] − [Ã(sgd_H1, T) − Ã(sgd_H1, 0)].
  Prediction: ΔR > 0. Practical effect size (SESOI): 0.01 in C1, 0.05 in C2.
- I-2 (stability, interpretive condition, not a hypothesis test): excess Procrustes residual
  E_P = mean_k proc(H_k) − proc(sgd_H1), where proc = min_Q ‖W_T − Q W_0‖_F / ‖W_0‖_F. Orbit
  motion is claimed only if the 95% CI upper bound of E_P ≤ 0.02 **and** the mean relative
  prediction change of the Haar copies is ≤ 0.05. Otherwise the claim is narrowed to "alignment
  changes together with geometry" and the magnitude is reported.

**Secondary:** closure fraction 1 − [Ã(I,T) − mean_k Ã(H_k,T)] / [Ã(I,0) − mean_k Ã(H_k,0)];
restart effect Ã(reset_I) − Ã(cont); Gram change, bias change, raw weight change, test loss and
functional coverage trajectories; all three η_c; cross-copy prediction/Gram differences.

## 4. Study N: matched-objective noise intervention

Code: `src/noise.py`, `scripts/run_noise.py final`, `analysis/analyze_noise.py final`.

- Final seeds: **8100–8115 (16)**. Each seed has its own init, its own finite dataset of N = 2048
  samples and its own index stream; all arms of a seed share all three.
- Update: Adam on g = g_full + λ(g_batch − g_full); g_full is the exact gradient of the empirical
  objective (mean over the 2048 samples); g_batch the gradient over B = 512 indices drawn uniformly
  without replacement each step (identical indices across λ). T = 6000 updates in every arm.
- Arms per seed and η ∈ {0.004, 0.064}: λ ∈ {0, 0.5, 1}; branch arms that run λ = 1 to step 3000
  and λ ∈ {0, 0.5} afterwards (a common checkpoint); and an `online` reference (fresh samples,
  infinite data).
- Logged: train loss on the finite set, test loss on the common set, Ã, coverage, RMS of the
  injected noise λ‖g_batch − g_full‖, RMS of ‖g_full‖, mean per-step ‖ΔW‖.

**Primary outcomes (paired by seed, final step, η = 0.064):**
- N-1 (C1): D = Ã(λ=1) − Ã(λ=0). Prediction D > 0. SESOI 0.03.
- N-2 (C2): same. SESOI 0.10.

**Secondary:** λ = 0.5 (dose); η = 0.004 (low rate; no prediction of direction); late change from
the common checkpoint Ã(T) − Ã(3000) for branch arms vs λ = 1; online vs λ = 1; noise and update
norms; train/test loss and coverage; Spearman(Ã, update norm) within arms (descriptive).

## 5. Statistics, sample size, multiplicity

- Primary family: I-1 (C1), I-1 (C2), N-1, N-2. One-sided paired t-test across 16 seeds; Holm
  over the 4 tests at α = 0.05. Estimates are reported with 95% paired bootstrap CIs over seeds
  (10,000 resamples) and paired t CIs.
- A test is "supported" if Holm-adjusted p < 0.05; its effect is "practically relevant" if the 95%
  CI lower bound exceeds the SESOI. Both statements are reported separately.
- Sample size. Pilot SDs of the paired primary differences (n = 4): N-1 0.064, N-2 0.106,
  I-1 C1 0.009, I-1 C2 0.024. With n = 16 the SEs are about 0.016, 0.027, 0.002 and 0.006. The
  design has power near 1 for effects of the pilot size and about 0.4 (N-1) to 0.9 (I-1) for
  effects exactly at the SESOI. We chose 16 seeds because the compute budget allows it, not by
  a formal power target.
- Exclusions: a run is excluded only if its final test loss is non-finite. All other runs are
  reported. Feature loss is reported, not used to exclude.

## 6. Secondary exploratory study W (width versus compression ratio)

Not part of the primary family. Code `scripts/run_width.py`.
- Uniform importance, S = 0.99, Adam B = 512, fresh samples, standard schedule.
- (n, m) ∈ {(20,10), (40,20), (80,40)} (n/m = 2) and {(40,10), (80,20), (160,40)} (n/m = 4).
- Cells (η, T) ∈ {(0.004, 1500), (0.064, 24000)}; seeds 9100–9107 (8); data seed 31.
- Reported: Ã (256 rotations), antipodal pairs, coverage, common-probe loss for every run.

## 7. Compute budget

Measured in pilots: Study I ≈ 0.04 CPU-h per seed and Study N ≈ 0.07 CPU-h per seed.
Final: ≈ 0.7 + 1.1 CPU-h; Study W ≈ 1.5 CPU-h (estimate). Cap: 4 CPU-h in total. If the cap
would be exceeded, Study W is cut to the n/m=2 and n/m=4 configurations at m=20 only, and
this is logged.

## 8. Decision rules for the paper

- If N-1 and N-2 show D ≤ 0 or D below its SESOI: remove "noise is needed" language.
- If λ = 0 (deterministic) aligns (Ã at η = 0.064 at least half the λ = 1 value in either
  configuration): remove necessity language and report a rate/magnitude effect only.
- If I-1 holds and I-2 holds: claim that Adam moves rotated copies of a fixed function toward
  the axes by orbit motion, at the tested rate.
- If I-1 holds and I-2 fails: claim only that alignment rises, together with a quantified change
  in geometry.
- Report every arm, rate, configuration and seed.
