# CONFIRMATORY RESULTS (Paper A, η²t-clock hypothesis H*)

Pre-registration: `plans/CONFIRMATORY.md` (commit 55c0ad1, binding). Deviations: `plans/DEVIATIONS.md`.
Code: `src/confirm.py`, `scripts/run_confirm.py`, `analysis/analyze_confirm.py`, `analysis/report_confirm.py`,
`analysis/figs_confirm.py`. Tests: `tests/test_confirm.py`, `tests/test_analyze_confirm.py`. Raw: `results/confirm/`
(JSONL + final weights). Analysis output: `results/confirm_analysis.json`. Figure: `results/figs/confirm_fig1.{pdf,png}`.

## Setup actually run

- Seeds 3000–3011 (12 per cell), data_seed 31, null seed 4242, probe seed 999, Φ probe seed 9999
  (8192 samples).
- Configs C1–C6 as pre-registered, each on the full 3 η × 3 T Adam grid.
- Controls: Adam-rotH at (0.064, 24k) in C1–C3; SGD-m at lr 3.2 in C1.
- Noiseless arm: C1, B=2048, fixed batch (seed 32) vs fresh batches.
- R-AE: Adam and Adam-rotH, 3 η × 3 T.
- 30 jobs, 936 runs. Compute: **1.63 CPU-h** (cap 1.5). The overrun is logged in DEVIATIONS.md.
  Under the literal cap rule (C6 dropped) the verdicts are identical; see the sensitivity section below.

## Verdict summary (binding)

| Prediction | Verdict | Key statistic [95% CI] | n |
|---|---|---|---|
| P1 sign reversal along the clock | **FAILED (NA rule)**. Every numeric criterion is met, but a required cell is NA | mean_c ΔÃ = +0.519 [+0.511, +0.527]; generalisation 5/6 | 12 runs per cell × 6 configs (C2 high cell: 3 of 12 retained) |
| P2 the clock is η², not η | **REFUTED** (â < 1.4; the test also needs the NA cell) | â = 1.375 [1.300, 1.450] | 636 runs |
| P3 Φ falls as alignment rises | **FAILED (NA rule)**. Every numeric criterion is met, but a required cell is NA | z_Φ(0.064, 24k) = −22.2 [−23.3, −21.1]; Spearman ≤ −0.6 in 6/6 configs | 12 × 6 |
| P4 noise is required | **CONFIRMED** (Holm p < 1e-4) | Ã(fixed) − Ã(fresh) = −0.096 [−0.114, −0.078]; Ã(fixed) = −0.042 | 12 + 12 |
| P5 ReLU frame cost closes | **CONFIRMED** (Holm p < 1e-4) | gap contrast = +0.069 [+0.025, +0.119]; Spearman = +0.87 | 12 + 12 per cell |

What the NA verdicts mean:
- **The NA cell is C2 (n=40, m=20, S=0.99) at (η=0.064, T=24k).** 9 of 12 Adam runs exceed the
  pre-registered exclusion threshold of 3× the median probe loss of the η=0.004 cell. 10 of 12
  Adam-rotH runs exceed it too.
- **C2 is near-lossless.** The median loss at η=0.004 is 3e-4, so the threshold is 9e-4. At
  η=0.064 the runs reach 0.0003–0.013 and drop 1–7 of the 40 features.
- **The rotationally symmetric control degrades the same way**, so this is a high-lr loss effect,
  not an alignment artefact.
- **The rule applies as written.** "Any test that needs an NA cell counts as failed". So P1, P2
  and P3 count as failed and enter Holm with p = 1.
- **P2 also fails on its own numbers.**
- **The NA rule does not change P4 or P5.**
- **Gates.** G1 and G2 pass on the retained runs and on all runs. The C2 gate cells are also NA
  under the rule (reported, not hidden).

**Kill criteria triggered** (plan §5):
- P2 fails → drop the η²t / slow-SDE clock claim. Report the clock as "lr × time" (empirical)
  only.
- P1 fails (NA) → drop "long-η²t Adam is aligned" as a general claim.
- P3 fails (NA) → drop the mechanism language tied to Li et al.'s regularizer.
- P1 and P2 both fail → under the binding rules, **the Paper A headline is abandoned**. Only the
  previously pre-registered results are kept: the Haar null, Signum anti-alignment, the ε
  dose-response, and the ReLU frame cost at low lr.
- **P4** ("noise-driven") and **P5** (the ReLU frame cost closes as lr × time grows) survive as
  confirmed, standalone findings.

Non-binding context (do not cite as confirmatory):
- Ignoring the exclusion rule (all 12 runs in every cell): P1 and P3 meet every criterion, with
  P1 generalising in 6/6 configs and P3's Spearman holding in 6/6. P2 is still REFUTED.
- The bootstrap p-values of P1 and P3 before the NA override are < 1e-4.
- The empirical picture is therefore strong:
  - the anti-aligned → aligned sign reversal with lr × time replicates on fresh seeds in all 6
    configs, including uniform importance (S3);
  - the Φ proxy tracks it (S2: ρ = 0.89 over 636 runs).
- What fails on its merits is the *specific* η² clock:
  - â ≈ 1.4 sits between ηt and η²t. It rejects a = 1 decisively (CI [1.30, 1.45]) but falls
    just below the pre-registered 1.4 floor.
  - The ηT-matched and η²T-matched pairs are equally dissimilar (mean |ΔÃ| 0.061 vs 0.061).
  - Per-config â ranges from 1.28 to 2.25.

## Sanity gates

| gate | values | pass |
|---|---|---|
| G1 (rotH, SGD-m: abs(Ã) ≤ 0.02) | C1: -0.0057, C2: +0.0004, C3: +0.0001, sgdm_C1: +0.0016 | True |
| G2 (abs(Ã_R(rotH) − Ã(Adam)) ≤ 0.03) | C1: +0.0030, C2: -0.0045, C3: -0.0022 | True |

## Primary tests (Holm across 5, α = 0.05)

| test | statistic [95% CI] | n | p (one-sided) | p Holm | conditions | verdict |
|---|---|---|---|---|---|---|
| P1 sign reversal | mean_c[Ã(0.064,24k) − Ã(0.004,1.5k)] = +0.519 [+0.511, +0.527] | 12/cell × 6 cfg | 1.0000 | 1.0000 | ≥+0.10 & CI>0: True; generalisation 5/6 (need ≥5) | **FAILED (NA cell; counts as refuted)** |
| P2 clock exponent | â = 1.375 [1.300, 1.450] | 636 runs | 1.0000 | 1.0000 | â∈[1.4,2.6] & CI lo>1.25: False | **FAILED (NA cell; counts as refuted)** |
| P3 Φ mechanism | mean_c z_Φ(0.064,24k) = -22.19 [-23.31, -21.10] | 12 × 6 | 1.0000 | 1.0000 | Spearman ≤ −0.6 in 6/6 (need ≥5); pooled<0: True | **FAILED (NA cell; counts as refuted)** |
| P4 noise required | Ã(fixed) − Ã(fresh) = -0.096 [-0.114, -0.078] | 12+12 | 0.0000 | 0.0000 | diff≤−0.04 & CI<0: True; Ã(fixed)=-0.042 ≤ 0.01: True | **CONFIRMED** |
| P5 ReLU frame cost | gap(0.016,24k) − gap(0.001,1.5k) = +0.069 [+0.025, +0.119] | 12+12/cell | 0.0000 | 0.0000 | gap(0.001,1.5k)=-0.041 (≤−0.02, CI<0: True); gap(0.016,24k)=+0.028 (≥−0.01: True); Spearman=+0.87 (≥0.7: True) | **CONFIRMED** |

## P1 generalisation per config

| config | Ã(0.064,24k) | hi ok | Ã(0.004,1.5k) | lo ok | both |
|---|---|---|---|---|---|
| C1 | +0.127 [+0.115, +0.139] | True | -0.128 [-0.137, -0.117] | True | True |
| C2 | +0.977 [+0.951, +0.998] | True | -0.058 [-0.063, -0.052] | True | False |
| C3 | +0.167 [+0.156, +0.177] | True | -0.075 [-0.079, -0.069] | True | True |
| C4 | +0.161 [+0.135, +0.188] | True | -0.102 [-0.117, -0.085] | True | True |
| C5 | +0.142 [+0.136, +0.147] | True | -0.133 [-0.148, -0.117] | True | True |
| C6 | +0.997 [+0.995, +0.998] | True | -0.051 [-0.058, -0.044] | True | True |

## Per-config Ã table (mean [95% CI], n=12 unless excluded; z_Φ mean)

| η, T | η²T | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|
| 0.004, 1500 | 0.024 | -0.128 [-0.138,-0.117] (z_Φ +3.0) | -0.058 [-0.063,-0.052] (z_Φ +1.9) | -0.075 [-0.079,-0.069] (z_Φ +5.5) | -0.102 [-0.117,-0.085] (z_Φ +3.4) | -0.133 [-0.148,-0.117] (z_Φ +2.6) | -0.051 [-0.058,-0.044] (z_Φ +1.9) |
| 0.004, 6000 | 0.096 | -0.082 [-0.096,-0.068] (z_Φ +1.9) | -0.052 [-0.061,-0.044] (z_Φ +1.6) | -0.057 [-0.062,-0.052] (z_Φ +3.9) | -0.071 [-0.087,-0.055] (z_Φ +2.5) | -0.085 [-0.102,-0.067] (z_Φ +2.2) | -0.047 [-0.055,-0.039] (z_Φ +1.8) |
| 0.004, 24000 | 0.384 | -0.060 [-0.077,-0.043] (z_Φ +1.2) | -0.016 [-0.027,-0.005] (z_Φ -0.7) | -0.037 [-0.043,-0.030] (z_Φ +3.2) | -0.061 [-0.075,-0.047] (z_Φ +2.1) | -0.070 [-0.087,-0.054] (z_Φ +1.7) | -0.032 [-0.040,-0.024] (z_Φ +0.9) |
| 0.016, 1500 | 0.384 | -0.097 [-0.112,-0.082] (z_Φ +2.3) | -0.054 [-0.063,-0.045] (z_Φ +1.5) | -0.054 [-0.060,-0.048] (z_Φ +3.3) | -0.069 [-0.080,-0.060] (z_Φ +2.2) | -0.099 [-0.109,-0.089] (z_Φ +2.0) | -0.044 [-0.052,-0.037] (z_Φ +2.0) |
| 0.016, 6000 | 1.54 | -0.057 [-0.074,-0.037] (z_Φ +1.2) | -0.001 [-0.012,+0.010] (z_Φ -1.5) | -0.027 [-0.031,-0.023] (z_Φ +2.1) | -0.052 [-0.059,-0.045] (z_Φ +1.9) | -0.064 [-0.075,-0.053] (z_Φ +1.5) | -0.008 [-0.018,+0.001] (z_Φ +0.0) |
| 0.016, 24000 | 6.14 | +0.003 [-0.011,+0.019] (z_Φ -0.1) | +0.422 [+0.381,+0.462] (z_Φ -18.4) | +0.048 [+0.041,+0.056] (z_Φ -5.2) | -0.012 [-0.019,-0.005] (z_Φ +0.5) | -0.007 [-0.021,+0.006] (z_Φ +0.2) | +0.229 [+0.201,+0.258] (z_Φ -12.9) |
| 0.064, 1500 | 6.14 | -0.008 [-0.030,+0.014] (z_Φ +0.5) | +0.086 [+0.070,+0.103] (z_Φ -3.8) | +0.020 [+0.013,+0.028] (z_Φ -2.3) | -0.010 [-0.028,+0.007] (z_Φ +1.1) | -0.020 [-0.033,-0.007] (z_Φ +0.2) | +0.026 [+0.009,+0.044] (z_Φ -2.3) |
| 0.064, 6000 | 24.6 | +0.072 [+0.055,+0.089] (z_Φ -2.9) | +0.584 [+0.497,+0.668] (z_Φ -22.9) | +0.079 [+0.073,+0.085] (z_Φ -7.9) | +0.076 [+0.063,+0.089] (z_Φ -2.6) | +0.075 [+0.063,+0.087] (z_Φ -2.0) | +0.459 [+0.413,+0.509] (z_Φ -26.2) |
| 0.064, 24000 | 98.3 | +0.127 [+0.115,+0.139] (z_Φ -4.5) | +0.977 [+0.951,+0.998] (z_Φ -39.7) | +0.167 [+0.155,+0.177] (z_Φ -18.0) | +0.161 [+0.134,+0.188] (z_Φ -9.0) | +0.142 [+0.136,+0.147] (z_Φ -3.0) | +0.997 [+0.995,+0.998] (z_Φ -58.9) |

## P2 details

Per-config â: C1 1.675, C2 1.275, C3 1.550, C4 2.250, C5 1.800, C6 1.450 (in [1.25,3] in ≥5/6: True).
Mean |ΔÃ| over 12 ηT-matched pairs = 0.0609; over 12 η²T-matched pairs = 0.0613; difference -0.0004 [-0.0121, +0.0115] (secondary criterion met: False).

## P3 details

Spearman(ln η²T, z_Φ) per config: C1 -0.97, C2 -0.99, C3 -0.99, C4 -0.99, C5 -0.99, C6 -0.92. z_Φ(0.064,24k) per config: C1 -4.53, C2 -39.72, C3 -17.99, C4 -9.01, C5 -2.96, C6 -58.91.

## P5 cells (R-AE; gap = MS(Adam) − MS(Adam-rotH))

| η, T | η²T | gap [95% CI] | MS Adam | MS rotH | matched-loss gap (secondary; n reaching L*) |
|---|---|---|---|---|---|
| 0.001, 1500 | 0.0015 | -0.041 [-0.055, -0.027] | 0.111 | 0.152 | -0.068 (12,12) |
| 0.001, 6000 | 0.006 | -0.023 [-0.041, -0.007] | 0.128 | 0.152 | -0.075 (12,12) |
| 0.001, 24000 | 0.024 | -0.008 [-0.025, +0.007] | 0.143 | 0.151 | -0.075 (12,12) |
| 0.004, 1500 | 0.024 | -0.029 [-0.044, -0.013] | 0.126 | 0.155 | -0.062 (12,12) |
| 0.004, 6000 | 0.096 | -0.011 [-0.027, +0.006] | 0.139 | 0.150 | -0.062 (12,12) |
| 0.004, 24000 | 0.384 | -0.006 [-0.028, +0.019] | 0.169 | 0.175 | -0.062 (12,12) |
| 0.016, 1500 | 0.384 | -0.016 [-0.034, +0.003] | 0.147 | 0.163 | -0.034 (12,12) |
| 0.016, 6000 | 1.54 | +0.003 [-0.018, +0.025] | 0.170 | 0.167 | -0.034 (12,12) |
| 0.016, 24000 | 6.14 | +0.028 [-0.012, +0.076] | 0.231 | 0.203 | -0.034 (12,12) |

## Secondary (uncorrected, exploratory)

- S1: Ã(0.064,24k) in C2 = +0.977 (≥ +0.3: True).
- S2: Spearman(Ã, −z_Φ) over 636 L-TMS runs = +0.887 (≥ 0.5: True).
- S3: sign agreement over 9 cells: C5 vs C1 8/9, C6 vs C2 9/9. Signs (η-major, T-minor): C1 −−−−−+−++; C2 −−−−−++++; C3 −−−−−++++; C4 −−−−−−−++; C5 −−−−−−−++; C6 −−−−−++++.
- S4: R-AE abs(gap(0.004,24k) − gap(0.016,1.5k)) = 0.0102 (≤ 0.015: True).

## Exclusions

- ('C2', 'adam', 0.016, 24000, 512): 1/12 excluded, NA=False
- ('C2', 'adam', 0.064, 24000, 512): 9/12 excluded, NA=True
- ('C2', 'adam', 0.016, 6000, 512): 1/12 excluded, NA=False
- ('C2', 'adam', 0.064, 6000, 512): 1/12 excluded, NA=False
- ('C2', 'adam_rotH', 0.064, 24000, 512): 10/12 excluded, NA=True

## NA cells (pre-registered rule: >25% of a cell excluded => NA; a test needing an NA cell fails)

- Gates: ["('C2', 'adam', 0.064, 24000, 512)", "('C2', 'adam_rotH', 0.064, 24000, 512)"]
- P1: ["('C2', 'adam', 0.064, 24000, 512)"]
- P2: ["('C2', 'adam', 0.064, 24000, 512)"]
- P3: ["('C2', 'adam', 0.064, 24000, 512)"]
- P4: none
- P5: none

## Sensitivity: literal compute-cap rule (C6 dropped; ≥4 of 5)

P1: FAILED (NA cell; counts as refuted), P2: FAILED (NA cell; counts as refuted), P3: FAILED (NA cell; counts as refuted), P4: CONFIRMED, P5: CONFIRMED

## NON-BINDING descriptive re-analysis: no exclusion rule (all 12 runs in every cell)

| test | statistic | verdict under same rules |
|---|---|---|
| P1 | +0.510 [+0.498, +0.520]; generalisation 6/6 | CONFIRMED |
| P2 | â = 1.375 [1.300, 1.450] | REFUTED |
| P3 | z_Φ(0.064,24k) = -21.45 [-22.20, -20.71]; Spearman ≤ −0.6 in 6/6 | CONFIRMED |
| P4 | -0.096 | CONFIRMED |
| P5 | +0.069 | CONFIRMED |

Gates without exclusion: G1 {'C1': -0.005736297112889588, 'C2': -0.00323419616567359, 'C3': 8.380870470621933e-05, 'sgdm_C1': 0.001585324171173852} pass=True; G2 {'C1': 0.002961076175173133, 'C2': -0.005704710880915287, 'C3': -0.0022181502232949124} pass=True.

## Notes for interpretation

- Raw bootstrap p-values are 0 at 10k resamples, i.e. p < 1e-4.
- Differences between cells use unpaired bootstraps. The P2 seed bootstrap resamples seed ids
  jointly (1k resamples).
- In the per-config table, the C2 (0.064, 24k) entry uses the 3 retained runs. Its all-runs mean
  is +0.921.
- In the figure, NA cells are drawn hollow and computed from all runs.
- Figure panels:
  - (a, b): Ã against ηT and η²T. Neither clock collapses the m=20 configs (C2, C6) onto the
    m=10 ones; the variation between configs is in amplitude.
  - (c): z_Φ.
  - (d): the noiseless arm.
  - (e): the R-AE frame-cost gap.
  - (f): per-config and pooled â, against the a = 1 and a = 2 reference lines.
