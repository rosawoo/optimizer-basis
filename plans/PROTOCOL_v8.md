# Protocol v8: the finite (exactly Gram-preserving) edit during ordinary training, and optimizer controls

Written 2026-12-23 (UTC) after the pilot below and committed before any final run. Internal, time-stamped protocol in
this repository; not an external registration. Protocols v4-v7 and their results are unchanged.

## Question
Protocol v7 removed the Frobenius orbit-tangent part T of Adam's proposed step D additively (apply H = D - T rescaled to
||D||). An additive tangent edit cancels the Gram change of T only to first order. Does the localization effect survive
an edit that keeps the proposal's Gram matrix exactly, during ordinary uninterrupted training, and what does that edit
cost in function?

## Finite edit (arm `proc`, src/ordinary.py)
For the slot's own proposal B = W + D: W+ = R* B with R* = argmin_{R in O(m)} ||R B - W||_F = U V^T, W B^T = U S V^T.
W+^T W+ = B^T B, so with the same (ordinary Adam) bias update the outputs equal those of the unedited proposal from
that slot's current state at that step (both logged every step; tests/test_v8.py). The step is generally shorter
than ||D|| and is not rescaled. Moments stay in the fixed parameter frame and are updated from the slot's own
gradients (as in v4-v7). This is a total effect of feeding the edited orientation back into training; the online run
does not compute the same function as the Adam run after its first step.

## Pilot (planning only)
C2, v7 pilot lineages 7790-7791 (their stored v7 state at step 6000), 6k fork to 18k. Results in results/v8_pilot.
Used only to check code paths and the size and spread of the effects. Pilot facts: the adam arm reproduces the stored
v7 run bit for bit (after fixing an operation-order change that had broken bit-exactness; tests/test_v8.py); the
finite edit's largest one-step relative Gram and output discrepancies are at float64 rounding (< 1e-12);
adam minus proc 0.67 (both lineages), adam minus rm 0.75; d_proc - d_alt = -0.033 (both negative); scalv and b1zero
change the function a lot (coverage 25-35 of 40 at the end), sgdm keeps it. Lineage SD of the primary contrast is
small (< 0.05), so 16 lineages give a 95% half-width well below 0.05; 16 also matches v7.

## Design
Fresh lineages 7900-7915 (16 per configuration; never used before), configurations C2 (40 features, 20 neurons, 1%
active, importance 0.97^i), C6 (40/20, 5% active, equal importance), C1 (40/10, 1% active, 0.97^i).
Per lineage: the v7 uninterrupted Adam run (18k steps, peak 0.064, warmup 200, cosine to 0.1, B = 512) with full state
saved at step 6000, plus v7's removal-from-step-1 run (job Dbase, code identical to v7). Fork jobs at tf = 6000 and
tf = 0 (initialization, zero moments) continue the SAME schedule on the SAME future batches to step 18k with arms
adam, adam_alt (independent stream), rm (norm-matched additive removal), rm_u (unscaled), rev (reversal), proc
(finite edit), scalv (scalar second moment; at a fork its scalar starts at the mean of the saved coordinatewise
moment), b1zero (beta1 = 0), sgdm (momentum SGD at 25x Adam's rate, zero buffer at the fork). The adam arm of each
6000 fork must reproduce the uninterrupted run bit for bit (checked on every lineage; see tests/test_v8.py).

## Primary outcomes (lineage = independent unit)
* **Q1 (localization).** Change in normalized localization (exact f(m), adaptive represented set, v7 probe) from
  step 6000 to 18000, adam minus proc. Smallest effect of interest 0.05 (C2, C6), 0.01 (C1), as in v4/v7.
  One-sided paired t-test, Holm over the three configurations; supported if Holm p < 0.05 and the 95% bootstrap lower
  bound (10,000 lineage resamples) exceeds the smallest effect of interest. Exact sign test reported alongside.
* **Q2 (functional cost).** At step 18000, d_proc - d_alt, where d_x = ||Y_x - Y_adam||_F / ||Y_6000||_F on the v7
  probe (16,384 inputs). "No larger than resampling, within 1 percentage point" is supported if the one-sided test of
  H0: d_proc - d_alt >= 0.01 rejects at Holm-adjusted 0.05 over the three configurations (equivalently the 90%
  bootstrap upper bound is below 0.01 is reported alongside). A nonsignificant result is reported as inconclusive,
  never as equivalence.

## Secondary (reported in full, no decisions)
All other arms at both forks; dA_fix (represented set frozen at the fork), fourth-power score, coverage at both ends,
loss, drift, path length, tangent share sum||T||^2/sum||step||^2 and its square root; one-step Gram/output
discrepancies of `proc`; adam minus rm, rm_u, rev, scalv, b1zero, sgdm; the tf = 0 forks. Phase `v7rep`: the same
6000-fork arms adam, proc, scalv, b1zero, sgdm on the stored v7 lineages 7800-7815 (lineages already analysed in v7;
labelled a replication on reused lineages, not fresh confirmation).

## Exclusions and failure rules
No exclusions. Crashed jobs rerun once with the same seeds; non-finite outcomes reported. A failed bit-for-bit check
is reported per lineage. scalv, b1zero and sgdm change the optimizer and can change the function substantially; their
localization contrasts are reported with coverage and loss and are not interpreted as tangent effects.

## Compute
Pilot about 0.1 CPU-h. Final cap 8 CPU-h (fresh) + 1.5 CPU-h (v7rep) on 2 workers.

## Part F: forecasting the direction of rotational drift (predictors fixed here, nothing fitted)
Origins: the saved full states (weights, bias, both moments, counter, data-generator state) at steps 1500, 3000, 6000
and 12000 of the v7 uninterrupted runs (lineages 7800-7815; exploratory, lineages reused) and at 6000 of the fresh v8
runs (7900-7915). From each origin plain Adam continues its own schedule on its own future batches for 250 steps.
Targets at horizons h = 1, 10, 50, 250: the rotational change of the smooth score F (mean fourth power of unit
represented columns, set fixed at the origin), R_h = sum_{t<=h} [F(exp(Omega_t) W_t) - F(W_t)] with Omega_t the
Frobenius orbit generator of the realized step, and the total change F(W_h) - F(W_0). Targets with |R_h| < 1e-7 are
"near zero", counted and excluded from sign scoring (the threshold is fixed here).
Predictors, all computed at the origin before any of the next batches is drawn:
  state    <grad F, P_T D_s>, D_s = Adam's step from the stored moments with no new gradient
  expect   same with the moments updated by the expected gradient (mean and mean square over 16,384 fresh probe
           inputs from an independent generator), i.e. the predictive version of the sign argument
  sign     <grad F, P_T(-sign(g_probe))>, the isolated-feature sign-step direction
  prev     <grad F, A W_0>, A = (R - R^T)/2 the first-order generator of the Procrustes rotation R that carried
           W_{origin-500} to W_origin (direction of previous motion)
  geom     ||P_T grad F||^2 (always >= 0, i.e. "always toward the axes"; equals the majority guess when drift is mostly
           positive)
Scores: sign accuracy against the majority sign, Spearman correlation with R_h, per phase (origin step) and
configuration; lineage-clustered bootstrap intervals. No predictor is tuned; there is no fitted model.
