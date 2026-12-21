# Claim-to-evidence ledger (third revision, 2026-12-21)

The previous ledger is at `paper/original/CLAIMS_EVIDENCE_rev2.md`.

**Status key**
- **confirmatory-old**: a prediction preregistered in `plans/PLAN.md` or `plans/CONFIRMATORY.md`, with its verdict as originally recorded.
- **protocol v3 / v3.1 / v4**: a primary test in `plans/PROTOCOL_v3.md`, `plans/PROTOCOL_v3.1.md` or `plans/PROTOCOL_v4.md`. We wrote each protocol after its pilots and committed it before any final-seed run. None of them is an external preregistration.
- **post hoc**: a new analysis of existing data.
- **exploratory**: new runs that no protocol specified.

All intervals are 95% seed-bootstrap intervals (10,000 resamples, seed as the unit) unless stated otherwise. Ã is normalized localization measured against the exact Haar mean f(m).

## The three observations kept apart

| # | Claim | Evidence (file) | Numbers | Status |
|---|---|---|---|---|
| O1 | The rotated starting copies are exactly equivalent. | `tests/test_revision.py::test_rotated_copies_identical_predictions_and_sgd_equivariance`; Fig. 1c | Reconstructions agree to 4e-7 (float32). The Gram matrix is identical by construction. | identity + numerical check |
| O2 | At η_c=0.016, a rotation of the starting weights reproduces the endpoint gain. | `results/audit_v4/per_copy_intervention.csv`; `results/continuation_final/copies.csv` (`rotpart`) | **C2:** 99.9% [99.85, 99.97] of the mean gain; 0.993–1.005 for each of the 64 copies. **C6** (v4 cohort): 0.987–1.007 per copy. **C1:** 99% [95, 104] of the mean, but 0.73–2.09 per copy (49/64 copies ≥ 0.9). **At η_c=0.064:** 37% (C2) and 89% (C1). | post hoc |
| O3 | The trajectory changes geometry and predictions, by about as much as SGD-m does. | `results/continuation_final/drift_tost.txt`, `seeds.csv` | **Prediction drift, Adam vs SGD-m:** C2 0.021 vs 0.019; C6 0.027 vs 0.026; C1 0.086 vs 0.076. **Gram drift:** C2 0.035 vs 0.034; C1 0.131 vs 0.100. **C2 bias drift:** 0.75 (Adam) and 0.94 (SGD-m). | protocol v4 secondary |

## Causal test (protocol v4, committed in cae34a9 before the final runs)

| # | Claim | Evidence | Numbers | Status |
|---|---|---|---|---|
| C1 | Removing the orbit-tangent part of every Adam step, at matched step length, abolishes the localization gain. | `results/continuation_final/analysis.json` (`primary`) | **Adam minus tangent removal:** C2 +0.307 [0.297, 0.319]; C1 +0.033 [0.032, 0.035]; C6 +0.181 [0.173, 0.188]. 16/16 checkpoints and 64/64 copies are positive in each configuration. Holm one-sided t-test p ≤ 1.5e-15; exact sign test p = 2⁻¹⁶. | v4 primary: strongest verdict in all three configurations |
| C2 | Removing the tangent leaves functional drift unchanged. | `analysis.json`, `drift_tost.txt` | **Prediction-drift difference, 90% CI:** C2 [+0.0006, +0.0011]; C1 [−0.0006, +0.0010]; C6 [+0.0002, +0.0003]. All lie within the ±0.02 margin. **Gram difference:** 90% limits within ±0.0043. | v4 stability: pass |
| C3 | The result does not depend on the first-order projection or on the state convention. | `analysis.json` (`arms`) | The finite-step Procrustes arm, with or without the momentum rotated, ends within 0.001 of tangent removal in every configuration. | v4 secondary |
| C4 | The coordinatewise normalizer creates the tangent; momentum does not. | same; Lemma 2; `tests/test_continuation.py::test_momentum_tangent_conservation` | **Scalar second moment** (± rescaling): ΔÃ 0.000–0.001, tangent energy exactly 0. **β₁=0:** +0.50 (C2), +0.41 (C6), +0.047 (C1), with a path 4.5× longer. | v4 secondary + lemma |
| C5 | The tangent is small, and the attribution is robust to the order of the finite step. | `copies.csv` | **Tangent share of the proposed squared step:** C2 3.0%, C6 1.0%, C1 0.7%; 8% in the first 10 steps (C2). **Cumulative rotational part (C2):** forward 0.317, reversed 0.301, summed absolute per-step disagreement 0.020. The represented set never changed. The argmax neuron changed on 4–10% of steps. The rotational part exceeds the net gain because the remainder pulls back (−0.028). | v4 secondary |
| C6 | The v4 run reproduces the Section 4 cohort. | `copies.csv` vs `results/intervene_final` | Adam rise in C2: 0.2887 (v4, float64) vs 0.2884 (v3, float32). The starting checkpoints are identical. | check |

## Checkpoint intervention (protocol v3)

| # | Claim | Evidence | Numbers | Status |
|---|---|---|---|---|
| I1 | Adam moves Haar copies toward the axes. | `results/intervene_final/analysis.json` | **Rise relative to rotated SGD-m:** C2 +0.288 [0.279, 0.299]; C1 +0.034 [0.030, 0.038]. All 64 copies rise in both. | v3 primary: pass |
| I2 | Stability holds in C2 but not in C1. | same | **C2:** excess Procrustes residual 0.0011 [0.0008, 0.0015]: pass. **C1:** 0.022 [0.003, 0.046] against a bound of 0.02: **fail**. C1 prediction drift is 0.085, against a mis-calibrated bound of 0.05. | v3: C2 pass, C1 **fail** (kept) |
| I3 | Only the continuation control keeps its optimizer state. | `src/intervene.py` | Reset minus kept: +0.001 [−0.001, 0.003] (C2) | caption corrected |

## Sign reversal and direction

| # | Claim | Evidence | Numbers | Status |
|---|---|---|---|---|
| R1 | Short low-rate runs end below chance and long high-rate runs above, in all six configurations. | `results/audit/confirm_runs.csv`; `paper/tab_cells_rows.tex` (from `analysis/audit/table_cells.py`) | Low cell −0.051 to −0.133; high cell +0.127 to +0.997. Contrast: all runs +0.510 [0.501, 0.519]; retained runs +0.519 [0.509, 0.529]. | P1 **failed** its preregistered rule (void C2 cell). The estimates above are post hoc. |
| R2 | C6 is a clean reversal; C2's high cell loses features. | same | C6 goes from −0.051 to +0.997 with 40/40 features covered in every run. In the C2 high cell, 9/12 runs lose 1–7 features. All runs are plotted. | post hoc |
| R3 | The ordering survives a shared schedule. | `results/phase/runs.csv` | The crossing comes earlier as η grows. There is no crossing within 24k steps at η ≤ 0.008 (C1) or 0.004 (C2). | exploratory |
| R4 | A sign-like step that grows a column cannot raise its localization; one that shrinks it cannot lower it, as long as no coordinate changes sign. | derivation in §6 | dφ = ±(2a\|w_k\|/‖w‖²)(1 − \|w_k\|‖w‖₁/‖w‖²), and the bracket is ≤ 0. | elementary result |
| R5 | The sign approximation predicts the aggregate early direction, not individual columns. | `results/direction/early_summary.json` | First 300 steps. **Default init:** Ã falls (−0.144 C1, −0.059 C2); cos(d, sign w) is +0.44 / +0.25; per-column sign agreement 69% / 65%, against a majority baseline of 65% / 60%. **Init ×4:** Ã rises (+0.150, +0.104); cos −0.74 / −0.73; agreement 94% / 98%. The tangent accounts for −0.027 of the −0.144 change in C1. | exploratory (8 seeds) |
| R6 | Late drift favors the axes from any starting orientation. | `results/direction/late_runs.csv`, `late_summary.json` | **C2,** 1,000 post-warmup steps at constant η=0.016: Adam +0.083 on average, positive from all 52 starts (min +0.043), slope −0.026; scalar second moment +0.000. **C1:** +0.004, 33 of 52 starts positive. **One step:** \|ΔÃ\| < 1e-4. | exploratory (4 seeds) |
| R7 | From-scratch decomposition, a separate cohort (η=0.064, bias rate 0.3η, 24k steps). | `results/mechanism/summary.json` | Rotational vs the rest: C1 +0.28 / −0.17; C2 +3.6 / −2.6. | exploratory. In the appendix and not combined with v4. |

## Geometry

| # | Claim | Evidence | Numbers | Status |
|---|---|---|---|---|
| G1 | Upper certificate: FL_max ≤ μ + (1−μ)·min(m,r)/r. | App. F proof; `analysis/review/fl_upper.py`; `tests/test_geometry_bounds.py` | Exhaustive 2-D check on 30 instances; the certificate dominates the ascent in m = 3, 5, 10. | theorem + tests |
| G2 | At four features per neuron, Adam reaches 24–58% of the attainable alignment. The bounds cannot narrow this further. | `results/review/fl_bounds_summary.json`, `fl_bounds.csv` | C1, C3, C4 and C5, high cell: best rotation found 0.25–0.33; certificate 0.48–0.70; Adam 0.13–0.17. | post hoc |
| G3 | At two features per neuron the certificate is trivial (μ≈1), but the lower bound alone shows Adam reaches at least 92% (C2) and 99.7% (C6). | same | — | post hoc |
| G4 | Geometry accounts for at least 0.30 of the 0.75–0.79 gap between the two ratios. | same | 1 − largest certificate (0.70) | post hoc |
| G5 | Width 80: longer schedules do not continue the rise, so slow convergence and a limit cannot be told apart. | `results/long80/summary.json`, `summary.csv` | At 24k (ratio sweep): 0.331, best found 0.99. At 48k: 0.157 [0.007, 0.369]; 2 of 8 seeds reach 0.57–0.64, 6 stay at ≤0.01. At 96k: 0.009 [0.008, 0.011]. The low runs learned a geometry with best found 0.39–0.42 and a certificate of 0.77–0.88. The earlier claim that it "arrives late rather than being capped" is withdrawn. | exploratory |
| G6 | The antipodal count is a matching, so no feature is counted twice. | `results/audit_v4/audit.json` | The edge count equals the maximum matching in all 720 runs. | post hoc |
| G7 | Localization is not the same as selectivity. | `results/protocol_v3_summary.json` (`labelling_example`) | **C6:** normalized localization 0.997; unsigned NS 0.43; signed NS 0.998. **Labelling:** 20/40 features (unsigned), 40/40 (signed), 32 after a random rotation. | post hoc |
| G8 | The two normalized scores rank models alike. | `results/audit_v4/audit.json` | r = 0.9947 over the 648 grid runs and 0.9945 over all 720; 0.957–1.000 within each configuration. | post hoc |

## Noise (secondary)

| # | Claim | Evidence | Numbers | Status |
|---|---|---|---|---|
| N1 | At η=0.064, noise raises Ã on a fixed objective. | `results/noise_final/runs.csv` | C1 +0.129 [0.114, 0.145] (90% [0.116, 0.142]); C2 +0.377 [0.327, 0.421] (90% [0.336, 0.414]). | v3 primary: pass |
| N2 | Step size accounts for most of the noise effect. | `results/noise_matched_final/contrasts_90_95.txt` | **Noisy minus step-matched full batch.** C1: −0.019, 95% [−0.030, −0.007], 90% [−0.028, −0.009]; equivalent within ±0.03. C2: +0.049, 95% [0.007, 0.090], 90% [0.013, 0.083], Holm p=0.03; detected, but below the 0.10 threshold. | v3.1 primary |
| N3 | Isotropic noise aligns much less. | same | **Versus full batch:** C1 +0.053 [0.037, 0.068]; C2 −0.004 [−0.015, 0.008]. The earlier "near zero" for C1 is corrected. Second-moment anisotropy was **not measured**, so the homogenization explanation is stated as a hypothesis. | v3.1 secondary |
| N4 | Noise is not necessary for alignment. | `results/noise_followup/runs.csv` | Full batch at η=0.128 in C2: median Ã 0.20. | exploratory |

## Transfer

| # | Claim | Evidence | Numbers | Status |
|---|---|---|---|---|
| T1 | Alignment transfers to an untied encoder–decoder. | `results/untied/summary.json`, `copies.csv` | **Adam minus scalar-v:** encoder +0.204 [0.194, 0.214] (16/16 seeds positive); decoder +0.091 [0.064, 0.116] (14/16). Loss is matched (0.028). | exploratory |
| T2 | The transfer is not near-orbit motion. | same | **Prediction drift:** Adam 0.038, scalar-v 0.054, SGD-m 0.011. **Relative change in the product DE:** 0.93, 0.51 and 0.04. | exploratory |

## Corrections made in this revision

| Item | Before | After | Where |
|---|---|---|---|
| Table of all nine cells, C2 (0.016, 6k) | +0.003 | +0.002 (logged +0.0016) | `tests/test_audit_counts.py`, `plans/DEVIATIONS.md` |
| Same table, C2 (0.016, 24k) | +0.429 | +0.430 (logged +0.4296) | same |
| Plug-in bias of Ã | −0.00014 (not reproducible) | +0.00004 (SE 0.00015) over the 648 grid runs | `results/audit_v4/audit.json` |
| Sample for the localization–selectivity correlation | "720 runs" | 648 grid runs. The 720 add 72 controls: 12 fresh B2048, 12 fixed B2048, 36 rotated-frame, 12 SGD-m. | same |
| "Every copy" (C1) | implied for every copy | holds for the sign of the rise; the rotation share varies from 0.73 to 2.09 per copy | `per_copy_intervention.csv` |
| Fig. 2 caption | "state reset in every copy" | the continuation control keeps its state | `paper/main.tex` |
| The 99.9% and 1.6% figures | presented together as one mechanism | two cohorts: continuation at 0.016 with bias rate η, and training from scratch at 0.064 with bias rate 0.3η | `paper/main.tex` §5, App. F |
| Isotropic noise in C1 | "near zero" | +0.053 above full batch | §8 |
| Fraction of the ceiling at four features per neuron | 50–58% (lower bound only) | 24–58% (both bounds) | §7 |
