# Revision-6 audit and discrepancy log (2026-12-22)

Code state audited: branch `claude/wonderful-gauss-32xlyw`, starting commit `41bb7be` (the draft "main (12).pdf").
Environment: Python 3.13.18, torch 2.16.0 (CPU), numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2
(`results/rev6_audit/env.txt`). All numbers below were recomputed from saved per-run / per-seed records,
never from figures. Scripts: `analysis/review/audit_rev6.py`, `analysis/review/curvature_math_rev6.py`,
`analysis/review/bound_slack_rev6.py`.

## D1. Exclusion rule of the eta-T sweep (Table 3, Appendix C) — text was wrong; result unchanged
- Draft said: excluded if "final loss above 3x the cell median". Impossible as written: at most 6 of 12 nonnegative
  losses can exceed 3x their own median, yet 9 of 12 C2 high-cell runs were excluded.
- Plan (`plans/CONFIRMATORY.md` l.144-149, committed before the sweep): excluded if the final probe loss exceeds 3x the
  median of the eta = 0.004 cells of the same config and T. One pass, not iterative. A cell with more than 25% excluded
  is "NA" under the plan.
- Implementation reproduced exactly (`results/rev6_audit/exclusion_all.csv`): reference = median final logged loss of the
  Adam eta = 0.004 cell, same configuration and T, B = 512; threshold 3x that median. It reproduces all 12 decisions
  in the C2 high cell (threshold 9.0e-4, the cell's own median 3.1e-3) and every other logged exclusion.
- The 9 excluded C2 high-cell runs are exactly the 9 runs with functional coverage < 40 (33-39 features). The 3
  retained runs cover 40. So "excluded" and "lost coverage" coincide in that cell.
- Three further C2 Adam runs are excluded in other cells ((0.016, 24k) s3008; (0.016, 6k) s3008; (0.064, 6k) s3005).
  Their selection losses (9.4e-4 - 1.0e-3) sit just above the threshold while their common-probe losses are
  3.2e-4 - 4.2e-4 and coverage is 40: the per-run selection probe is noisy. Rotated-frame Adam control: 10 of 12
  excluded at (0.064, 24k) in C2.
- Under the plan the C2 high cell is NA (75% excluded). The paper now says so and reports the all-run contrast as
  primary: +0.5100 [0.5008, 0.5201] (seed-paired bootstrap, 5,000 resamples); retained runs +0.5193 [0.5090, 0.5305];
  leave C2 out +0.4163 [0.4062, 0.4270]. Common-probe alignment gives the same to 4e-4. Rounded Table 4 entries
  give 0.51033, consistent.
- 720 vs 648: 648 = 6 configs x 9 cells x 12 seeds (Adam, B = 512). The other 72 runs: Adam B = 2048 at C1 (0.064, 6k)
  (12), fixed-batch Adam at C1 (0.064, 6k) (12), rotated-frame Adam at (0.064, 24k) in C1, C2, C3 (36), SGD-m at C1
  (12). The localization-selectivity correlation (0.995) and the null-correction (+0.00004) use the 648 grid runs.

## D2. Table 2 (v4.1) — values reproduce; rounding note added
Unrounded means over 16 checkpoints (each the mean of 4 Haar copies), from `results/v41_final/seeds.csv`:

| | Adam | removed | reversed | random | other stream | Adam - removed (paired) |
|---|---|---|---|---|---|---|
| C2 | +0.28268 | -0.01966 | -0.17124 | -0.01828 | +0.28264 | +0.30234 [0.292, 0.312] |
| C1 | +0.03531 | -0.00032 | -0.02632 | +0.00018 | +0.03578 | +0.03563 [0.034, 0.038] |
| C6 | +0.17786 | -0.00924 | -0.11995 | -0.00956 | +0.17759 | +0.18710 [0.182, 0.192] |

+0.283 - (-0.020) = 0.303 from rounded entries; 0.30234 from unrounded ones. A note in the caption says so.
Prediction disagreement with Adam (% of ||Y0||, 16,384 probe inputs): removed 0.475 / 0.196 / 0.275; other stream
1.532 / 6.451 / 1.841. Each rescaled arm uses its own current proposal norm ||D_t||. Realized cumulative path
lengths sum_t ||Delta W_t||_F: C2 Adam 484.2, removed 485.5, reversed 480.3, random 486.1 (C1 443.3/443.2; C6
527.8/523.9). Per-step rescaling factors were not logged in v4.1; the applied and proposed tangent shares agree to
3e-16, and the untied study (v6b) logs the factors (Section D7). Unscaled and finite-step controls (v4, C2):
removed with rescaling -0.0187, without -0.0186, finite-step Procrustes -0.0185.
- C1 functional half-width: 95% CI [-0.0758, -0.0515]; half the width is 0.012; the distance from the mean to the lower
  end is 0.013. The paper uses half the width (0.012) everywhere.
- "all 780 pairs": a pooled Frobenius norm over all 780 two-feature inputs, not a per-pair ordering. Reworded.
- Squared-step share 0.7-3%: per copy, sum_t ||T_t||^2 / sum_t ||D_t||^2 over 12k steps, then mean over copies
  (v4.1 cohort). The ratio of pooled sums agrees to four digits.
- +0.317 (rotational part) vs +0.289 (net): v4 cohort (checkpoints 7100-7115), step-level attribution in the
  tangent-removal engine. Kept separate from v4.1's +0.283. The +3.6 cumulative from-scratch number belongs to a
  third cohort (training from scratch at eta = 0.064, bias rate 0.3 eta, seeds 9300-9307).
- Every copy positive (Adam - removed): 64/64 in each configuration in v4.1, minimum 0.214 (C2), 0.013 (C1), 0.129 (C6),
  from `results/v41_final/copies.csv`.
- Represented set never changes in any copy of any arm; checkpoint 7203 starts and stays at 39/40 covered features.
  Fixed-initial-set and fourth-power recomputations: `results/v5_audit/` (unchanged from revision 5).

## D3. Late-drift design (Section 6, Appendix F) — Appendix F was wrong
Code (`scripts/run_direction.py`, `late_job`): per checkpoint, starts Q = expm(s A) with a fresh random skew A
(||A||_F = 1) drawn for every strength s in {0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2, 3} from Generator(seed+555555),
plus 2 Haar rotations: 12 rotated slots, all run with both coordinatewise and scalar-second-moment Adam (s = 0 is the
unrotated start for the scalar arm). Coordinatewise Adam additionally has the unrotated reference slot. So 4
checkpoints give 52 coordinatewise starts and 48 paired (coordinatewise, scalar) starts; the s = 0 slot duplicates the
unrotated start. Section 6 ("fresh skew per strength") was right; Appendix F ("one fixed skew per seed") and its grid
"0, 0.05, ..., 3" were wrong and are corrected. Comparisons with the scalar arm use the 48 paired starts.

## D4. Rotation baselines
Studies 1-2 logged alignment with a 64-rotation estimate of f(m); protocol v3 planned 256 rotations and was replaced
before any final result by Monte Carlo estimates of the exact baseline (4e7 samples), logged as a deviation.

## D5. Directional sign and derivative conventions (Appendix H)
skew(X) = (X - X^T)/2; left action W -> exp(t Omega) W; d Phi = <G, Omega>_F with G = skew(sum_i S_i B_i). The
steepest-ascent tangent in the Frobenius metric on W solves Omega* S + S Omega* = 2G; descent is -Omega* W. Verified by
signed finite differences (+-1e-5 plane rotations) on the exact direction used for each cosine
(`results/rev6_audit/curvature_math.json`, `tests/test_rev6_math.py`). Clipped exact-Hessian entries: value
sqrt(max(d, floor)), derivative 0 on entries at or below the floor. Gauss-Newton is primary (PSD, no clipping).
Positive-floor sensitivity (floor 1e-3 max d): see v6 results (Pexf).

## D6. Geometry wording
"geometry accounts for at least 0.30 of the gap" replaced by a statement about attainable localization: the best
alignment found (lower bound on the ceiling) and the coherence certificate (upper bound), and for positive alignment
the ratio to the lower bound is an upper bound on the attained fraction; >= 92% (C2) and >= 99.7% (C6) follow from the
universal ceiling 1. Rotating a fixed matrix preserves its pairs; independent runs with the same pair count need not
share pair identities.

## D7. Protocol deviation in revision 6
Anchored-curvature final (PROTOCOL_v6c): the first attempt ran with kappa = 1.0 instead of the registered 0.3 on nine
C2 checkpoints. Stopped, kept in `results/anchored_final_kappa1_deviation/`, rerun at 0.3. See `plans/DEVIATIONS.md`.
