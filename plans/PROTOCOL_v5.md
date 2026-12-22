# Protocol v5: does the adaptive-sharpness proxy predict the direction of Adam's orbit motion?

**Status.** Exploratory but prospectively specified. Written and committed on 2026-12-22 (UTC) after a pilot on
checkpoints 7290-7291 and BEFORE any evaluation run on checkpoints 7300-7315. Not externally registered. Earlier
preregistrations (v1, v2) and frozen protocols (v3, v3.1, v4, v4.1) keep their own status; nothing here changes them.

## Question
At a fixed training state reached by continuing Adam from a Haar-rotated, function-preserving checkpoint, does
Adam's net orbit motion point in the steepest-descent direction of the proxy Phi(W) = sum_i sum_j sqrt((B_i)_jj)
(per-column weight-Hessian blocks B_i on an independent probe, bias frozen)? Does the proxy carry information
about that direction beyond the steepest-ascent direction of feature localization itself?
This is a directional association at fixed states. It is not an intervention on curvature and cannot establish
that curvature causes the motion.

## Design (code: src/direction_v5.py at the commit that adds this file; driver scripts/run_v5.py final)
- Settings: C2 (n=40, m=20, S=0.99, imp=0.97), C6 (40, 20, 0.95, uniform), C1 (40, 10, 0.99, 0.97).
- Evaluation checkpoints: seeds 7300-7315 (16 per setting), never used by any earlier study. Pilot seeds 7290-7291
  are excluded from every evaluation analysis.
- Base: Adam(0.064), 6000 steps, as v4.1. Continuation (v4.1 moderate recipe): eta_c = 0.016, warmup 200, cosine
  to 0.1 over a 12k schedule, reset optimizer state, batches Generator(s+444_444), identical across starts.
  Starts: the first two Haar rotations of haar(4, m, Generator(s+666_666)) for Adam; one scalar-second-moment Adam
  start (zero-tangent check).
- Snapshots (all after warmup): t = 500, 1000, 2000, 4000, 6000. Probe: 4096 inputs, numpy default_rng(515151).
- At each snapshot: GN blocks (primary) and exact blocks (sensitivity, negative diagonals clipped at zero, count
  and mass reported); P = steepest-descent orbit tangent of Phi; L = steepest-ascent orbit tangent of FL (fixed
  represented set), L4 the same for s4; r = P minus its projection on L. Windowed motion
  T_win = (sum of Adam's Omega_t over the next 250 updates) W_snap. All directions use the Frobenius metric on W.
- Checks run at the first snapshot of every start: finite-difference relative error of each orbit derivative under
  +-1e-5 plane rotations; Phi(R B R^T) versus blocks recomputed at RW for three random R. A check fails if any
  error exceeds 1e-5; the run is then reported but excluded from inference (none failed in the pilot; max 7e-8).

## Outcomes and analysis
Unit: checkpoint. Each outcome is averaged over 2 starts x 5 snapshots within a checkpoint before inference.
Degenerate directions (norm < 1e-12) give NaN and are skipped and counted.
- **Primary (per setting):** mean cos(T_win, P_GN). H1: > 0. One-sided t-test across 16 checkpoints, Holm over the
  three settings; bootstrap 95% CI (10,000 resamples of checkpoints); exact sign test as a check.
  Smallest effect of interest: 0.10 (the SD of the cosine of a fixed direction with a random tangent direction is
  1/sqrt(dim): 0.073 for m=20, 0.15 for m=10). Directional support is claimed for a setting only if the Holm-adjusted
  p < 0.05 AND the lower 95% bound exceeds 0.10.
- **Key secondary (incremental information):** mean cos(T_win, r_GN), same test and threshold; plus the paired
  difference cos(T_win, P_GN) - cos(T_win, L) with a 95% CI. Report the frequency of near-collinearity
  |cos(P, L)| > 0.95 and the mean ||r|| / ||P||. If cos(T_win, r) does not clear the threshold, the proxy is
  reported as not distinguishable from localization ascent.
- **Secondary, finite step:** change in Phi under exp(sum Omega_t) at frozen bias versus the reversed rotation.
- **Sensitivity:** the same with exact (clipped) blocks; cos(T_win, L4) and cos(T_win, r4) for the smooth score;
  single-step cos(T_t, P) (expected near zero: one step is dominated by batch noise).
- **Baseline for any claim about future gains (exploratory):** across checkpoints, Spearman correlation of the
  window gain dFL_win with (a) starting FL and (b) the FL rate along the unit proxy-descent direction,
  cos(P, L) * ||L||. A predictive claim requires (b) to beat (a).
- **Zero-tangent check:** scalar-second-moment Adam must have ||T_win|| < 1e-6.
- All 48 checkpoints are reported; there are no other exclusions.

## Pilot (seeds 7290-7291; not used in inference)
Checkpoint means of cos(T_win, P_GN): C2 0.567, 0.626; C6 0.760, 0.724; C1 0.386, 0.405. cos(T_win, r_GN): C2
0.483, 0.491; C6 0.592, 0.509; C1 0.302, 0.235. A between-checkpoint SD of about 0.04 gives a 95% CI half-width of
about 0.02 at n = 16, well inside the 0.10 threshold, so n = 16 (the brief's minimum) is used. Single-step cosines
were 0.01-0.08, which is why the windowed motion is the primary target. The window was added after the first
pilot pass; the pilot was then rerun with the frozen code.

## Known limitations, stated in advance
- Any concave function of the diagonal blocks (e.g. sum log diag) would make similar directional predictions; this
  test separates the proxy from localization ascent, not from other concave diagonal functionals.
- Directional agreement at fixed states is an association, not a causal effect of curvature.
- Li, Wen & Lyu's analysis assumes a minimizer manifold, label-noise-like gradient noise and small-step scaling
  limits; none is verified in this model.

## Compute cap
48 checkpoint jobs at about 25 s each on 4 CPUs (pilot timing): under 0.5 CPU-hour; hard cap 3 CPU-hours.
