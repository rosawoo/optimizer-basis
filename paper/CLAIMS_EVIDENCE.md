# Claim-to-evidence ledger (fifth revision, 2026-12-22)

Previous ledgers: `paper/original/CLAIMS_EVIDENCE_rev4.md`, `_rev3.md`, `_rev2.md`. The tables below the
abstract table are carried over from the fourth revision, with the corrections listed in `plans/DEVIATIONS.md`
(2026-12-22).

**Status key**
- **confirmatory-old**: preregistered in `plans/PLAN.md` or `plans/CONFIRMATORY.md`, verdict as originally recorded.
- **protocol v3 / v3.1 / v4 / v4.1 / v5**: a prespecified test in `plans/PROTOCOL_v*.md`. Each protocol was written
  after a pilot on disjoint seeds and committed before any evaluation run ("frozen"); none was externally registered.
- **post hoc**: a new analysis of data already seen. **exploratory**: runs that no protocol specified.

Unit of inference everywhere: the checkpoint (or seed). Copies of a checkpoint are averaged before inference.

## Abstract claims

| # | Abstract claim | Figure / table | Script (output) | Independent n | Status | Main limitation |
|---|---|---|---|---|---|---|
| A1 | Rotated copies of a checkpoint compute the same function. | Fig. 1c | `tests/test_revision.py` | identity | exact + numerical | float32 round-off 4e-7 |
| A2 | Adam moves rotated copies toward the neuron axes. | Fig. 2 | `scripts/run_intervention.py` (`results/intervention_final/`) | 16 seeds per config | protocol v3 | C1 stability condition failed as written |
| A3 | Removing the orbit part lowers the C2 gain by 0.302 [0.292, 0.312] (Adam +0.283); C1 0.036, C6 0.187. | Table 2, Fig. 3b | `scripts/run_v41.py`, `analysis/analyze_v41.py`, `analysis/review/audit_v5.py` (`results/v41_final/`, `results/v5_audit/table2.csv`) | 16 fresh checkpoints per config (64 copies, 4 per checkpoint) | protocol v4.1 (replicates v4 on checkpoints 7100–7115) | total effect over training, not per step; toy model only |
| A4 | Reversing the orbit part anti-aligns; a random orbit step does nothing. | Table 2, Fig. 3b | same | 16 per config | protocol v4.1 secondary | — |
| A5 | Removal moves predictions 0.2–0.5% from Adam's, less than other minibatches (1.5–6.5%). | Table 2, Fig. 3c | same (16,384-input probe) | 16 per config | protocol v4.1 primary 2 | C1 missed its precision target (half-width 0.013 vs 0.002) |
| A6 | Adam's net rotation points down concave diagonal-curvature functionals (cos 0.39–0.75) more than up localization. | Fig. 4a | `scripts/run_v5.py`, `analysis/analyze_v5.py` (`results/v5_final/summary.json`) | 16 (C2, C1), 15 (C6; one excluded by the prespecified check) | protocol v5 | association, not intervention; window of 250 steps |
| A7 | ... not specific to the square-root proxy. | Fig. 4b | `scripts/run_v5_explore.py` (`results/v5_explore_q/`) | same checkpoints | post hoc | — |
| A8 | Early runs end less aligned than chance; the preregistered reversal test failed. | Fig. 5a, Table 5 | `analysis/audit/*` (`results/audit/`) | 12 seeds per cell | confirmatory-old (FAILED) | sensitivity analyses do not replace the verdict |

## Directional test (protocol v5) in detail

| Quantity | C2 | C6 (n=15) | C1 |
|---|---|---|---|
| cos(T_win, P_GN), primary | 0.602 [0.591, 0.615] | 0.748 [0.739, 0.755] | 0.393 [0.368, 0.418] |
| cos(T_win, r_GN), P minus its part along L | 0.489 [0.480, 0.498] | 0.558 [0.546, 0.571] | 0.288 [0.266, 0.309] |
| cos(T_win, P) − cos(T_win, L) | 0.248 [0.240, 0.256] | 0.246 [0.233, 0.259] | 0.125 [0.107, 0.143] |
| exact blocks (clipped) | 0.551 | 0.748 | 0.344 |
| smooth score: cos(T_win, r4) | 0.295 | 0.212 | 0.182 |
| single step cos(T, P) | 0.065 | 0.053 | 0.007 |
| ΔΦ under exp(ΣΩ) vs reversed | −0.088 vs +0.093 (16/16) | −0.049 vs +0.049 | −0.004 vs +0.004 |
| clipped diagonal entries (of 800 / 400) | 14.4 | 0 | 1.7 |
| Spearman(window gain, start FL) vs (window gain, FL rate along P) | 0.80 vs 0.79 | 0.39 vs 0.55 | −0.11 vs 0.42 |

Random-direction s.d. of the cosine: 0.073 (m=20), 0.149 (m=10). Holm-adjusted p < 1e-13 for all six tests.

## Curvature lemma and counterexample

| Claim | Evidence | Status |
|---|---|---|
| Concavity of √ does not imply that lower Φ means more localized columns. | `analysis/review/check_adam_sharpness.py`; `tests/test_direction_v5.py::test_counterexample_and_symmetrized_reversal` | exact computation |
| Lemma 3: in an ideal antipodal frame with blocks aI+(b−a)e eᵀ, Φ is minimized exactly at signed permutations. | proof in §6; `tests/test_direction_v5.py::test_conditional_lemma_signed_permutation_minimises_proxy` | proof + numerical check |
| The block form holds only roughly in trained checkpoints. | `analysis/review/block_fit_v5.py` (`results/v5_blockfit/summary.json`), 8 checkpoints per config | exploratory |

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
| C2 | Removing the tangent leaves the *magnitude* of functional drift nearly unchanged. (Wording narrowed in rev. 4: the C2 difference is detectable, and equal magnitudes do not imply the same function; see V3.) | `analysis.json`, `drift_tost.txt` | **Prediction-drift difference, 90% CI:** C2 [+0.0006, +0.0011]; C1 [−0.0006, +0.0010]; C6 [+0.0002, +0.0003]. All lie within the ±0.02 margin. **Gram difference:** 90% limits within ±0.0043. | v4 stability: pass |
| C3 | The result does not depend on the first-order projection or on the state convention. | `analysis.json` (`arms`) | The finite-step Procrustes arm, with or without the momentum rotated, ends within 0.001 of tangent removal in every configuration. | v4 secondary |
| C4 | The coordinatewise normalizer creates the tangent; momentum does not. | same; Lemma 2; `tests/test_continuation.py::test_momentum_tangent_conservation` | **Scalar second moment** (± rescaling): ΔÃ 0.000–0.001, tangent energy exactly 0. **β₁=0:** +0.50 (C2), +0.41 (C6), +0.047 (C1), with a path 4.5× longer. | v4 secondary + lemma |
| C5 | The tangent is small, and the attribution is robust to the order of the finite step. | `copies.csv` | **Tangent share of the proposed squared step:** C2 3.0%, C6 1.0%, C1 0.7%; 8% in the first 10 steps (C2). **Cumulative rotational part (C2):** forward 0.317, reversed 0.301, summed absolute per-step disagreement 0.020. The represented set never changed. The argmax neuron changed on 4–10% of steps. The rotational part exceeds the net gain because the remainder pulls back (−0.028). | v4 secondary |
| C6 | The v4 run reproduces the Section 4 cohort. | `copies.csv` vs `results/intervene_final` | Adam rise in C2: 0.2887 (v4, float64) vs 0.2884 (v3, float32). The starting checkpoints are identical. | check |

## Fresh-checkpoint replication and direct comparisons (protocol v4.1, committed in 5bee40e before the final runs)

All on new checkpoints 7200–7215 (16 per configuration, 4 Haar copies each). Source: `results/v41_final/analysis.json`, `seeds.csv`, `copies.csv`.

| # | Claim | Numbers | Status |
|---|---|---|---|
| V1 | The tangent-removal effect replicates on fresh checkpoints. | Adam − removal: C2 +0.302 [0.292, 0.312]; C1 +0.036 [0.034, 0.038]; C6 +0.187 [0.182, 0.192]. 64/64 copies positive in each. Holm p ≤ 2.1e-15. | v4.1 primary 1: strongest verdict ×3 |
| V2 | Removal changes predictions less than rerunning Adam on another minibatch stream. | Disagreement with Adam (% of ‖Y₀‖): removed 0.47 / 0.20 / 0.28 (C2/C1/C6); other batches 1.53 / 6.45 / 1.84; SGD-m 1.06 / 2.85 / 0.84. F = removed − other: −0.011 [−0.012, −0.009], −0.063 [−0.076, −0.051], −0.016 [−0.016, −0.015]; 16/16 negative. Holm p ≤ 4.1e-8. Precision target (half-width ≤ 0.002) **missed in C1** (0.012). | v4.1 primary 2: verdict reached ×3 |
| V3 | The same ordering holds for the Gram matrix, single features, co-activations and displacement direction. | Gram 0.011/0.031 (C2), 0.003/0.110 (C1), 0.004/0.023 (C6) removed/other. Unit inputs C2 0.011 vs 0.033; 780 pair inputs C2 0.006 vs 0.017. Displacement cosine with Adam: 0.977/0.998/0.995 vs 0.76/0.71/0.77. | v4.1 secondary |
| V4 | The direction of the tangent matters. | Reversed tangent: −0.171, −0.026, −0.120 (16/16 negative in each). Random tangent of equal norm minus removed: +0.001 [−0.000, 0.003], +0.000 [−0.001, 0.002], −0.000 [−0.001, 0.001]. | v4.1 secondary |
| V5 | An exactly function-preserving re-orientation of Adam's own path does not align. | Replay ΔÃ −0.023, −0.000, −0.011 vs Adam +0.283, +0.035, +0.178. Max prediction disagreement with Adam over all snapshots 4.8e-8; max Gram 4.2e-8. Not fed back to the optimizer: a geometric statement, not causal on its own. `tests/test_continuation2.py::test_replay_preserves_function_at_every_snapshot` | v4.1 secondary |
| V6 | Resampling batches does not change Adam's alignment. | Other batches − Adam ΔÃ: −0.000, +0.000, −0.000. | v4.1 secondary |

## Theory corrections (rev. 4)

| # | Statement | Evidence | Status |
|---|---|---|---|
| T1 | Lemma 2 (zero tangent from reset state) holds for heavy-ball momentum and any step that is a scalar multiple of the momentum (incl. scalar-second-moment Adam), **not** for every equivariant optimizer. | Counterexample: W = diag(1,2), B = [[2,1],[1,2]], polar (Muon) step P has PWᵀ − WPᵀ = (3/√37)[[0,−1],[1,0]]. `tests/test_continuation2.py::test_equivariant_polar_step_can_have_a_tangent` | corrected (raised by external review) |
| T2 | The untied model's change in DE does not come from the GL(m) scaling freedom, which preserves DE exactly. | Text corrected; scalar-v Adam also changes DE by 0.51. Where the change goes is not isolated. | corrected |

## Late-drift direction: adaptive-sharpness proxy (exploratory, added after review)

| # | Claim | Numbers | Status |
|---|---|---|---|
| S1 | Across rotations of a fixed checkpoint, tr H is invariant and Φ = Σ√diag(H) falls as Ã rises. | tr H relative s.d. ≤ 2e-4; corr(Ã, Φ) per seed C2 −0.977 to −0.983, C1 −0.48 to −0.97. `results/sharpness/summary.json` | exploratory, 4 seeds |
| S2 | After warmup, Adam lowers Φ relative to scalar-v Adam in C2, not in C1. | Paired relative ΔΦ (Adam − scalv): C2 −0.113 [−0.150, −0.076], 96% of 48 starts < 0; C1 −0.004 [−0.039, 0.037]. `results/sharpness/paired.txt` | exploratory; correlational; theory's assumptions (Li, Wen & Lyu 2025) not verified |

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
| R6 | Late drift raises alignment from all tested C2 orientations. | `results/direction/late_runs.csv`; recount `results/v5_audit/late_starts.txt` | **C2,** 1,000 post-warmup steps at constant η=0.016: Adam +0.085 on average, positive from all 48 distinct starts (min +0.043); scalar second moment +0.0004. **C1:** +0.004, 31 of 48 starts positive. (Corrected 2026-12-22: the earlier count of 52 double-counted the unrotated start.) **One step:** \|ΔÃ\| < 1e-4. | exploratory (4 seeds) |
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
