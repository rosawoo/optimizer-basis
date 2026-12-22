# Protocol v6: does curvature add directional information beyond geometry and recent motion?

Written 2026-12-22, after an exploratory reanalysis of the v5 checkpoints (7300-7315) and before any run on the
checkpoints named below. Status: frozen at the commit that adds this file; not externally registered.

## Background (exploratory, already seen)
On the v5 checkpoints, Adam's net orbit motion over 250 updates (T_win) has cosine 0.602 / 0.747 / 0.393 (C2 / C6 / C1)
with the Gauss-Newton proxy descent direction P, and 0.526 / 0.719 / 0.351 with the unweighted fourth-power localization
ascent L4. In leave-one-checkpoint-out linear prediction, adding P to geometry-only predictors (L, L4, SM1) plus recent
rotational velocity V raised the held-out cosine by 0.023 (sd 0.009), 0.002 (sd 0.001), 0.029 (sd 0.019).
The smooth-max temperature tau = 1 was chosen on pilot checkpoints 7290-7291 (grid 1, 3, 10, 30, 100; tau = 1 is the
grid's lower end, where the smooth max approaches the fourth-power score).

## Design (fixed now)
- Checkpoints 7400-7415 (never used), configurations C2, C6, C1; recipe identical to v5 / rev6 recording
  (`src/direction_rev6.py`, `scripts/run_rev6_direction.py confirm`): base Adam(0.064, 6k), 2 Haar starts,
  continuation eta 0.016, snapshots 500, 1000, 2000, 4000, 6000, window 250 updates.
- Predictors and target exactly as in `analysis/review/direction_rev6.py` at this commit.
- Models: geoV = {L, L4, SM1, V}; geoV+P = geoV plus P. Coefficients are fitted by least squares on **all v5-checkpoint
  windows** (training) and never refitted on the new checkpoints.

## Primary outcome (one per configuration)
D_c = mean over the checkpoint's 10 windows of cos(prediction_geoV+P, T_win) - cos(prediction_geoV, T_win).
Unit: checkpoint (n = 16). Test: one-sided t-test of D > 0, Holm over the three configurations.
Smallest meaningful difference: 0.01 in cosine.
- "curvature adds meaningful information" if Holm p < 0.05 and the 95% bootstrap lower bound exceeds 0.01;
- "detectable but below 0.01" if Holm p < 0.05 and the 95% upper bound is below 0.01;
- otherwise "not established" (no equivalence is claimed from a non-significant result).
Expected precision from the exploratory sd: 95% half-width about 0.005 (C2), 0.0006 (C6), 0.010 (C1).

## Secondary (reported, no decision)
cos(T_win, P) - cos(T_win, L4) per checkpoint; cosines of every predictor; finite-rotation agreement (ordered product,
Procrustes composition); norm fraction of P left after projecting off span{L, L4, SM1} and span{L, L4, SM1, V}.

## Exclusions, stopping, compute
No exclusions; all 48 checkpoints are analysed. One run, no extension. Compute cap 0.5 CPU-h (expected about 0.15).
