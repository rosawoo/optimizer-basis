# Protocol v6c: anchored-curvature intervention

Written 2026-12-22 after a four-checkpoint pilot (C2, seeds 7700-7703, `results/anchored_pilot`) and before any run on the
checkpoints below. Status: frozen at the commit that adds this file; not externally registered.

## Question
At a fixed state (weights, bias, predictions, optimizer moments, step index, first gradient), change only the local
curvature by a penalty that keeps the exact hidden-rotation symmetry. Does Adam's orbit motion over the next 250 updates
turn in the direction that the Gauss-Newton proxy Phi predicts for the changed curvature?

## Design (fixed now; code `src/anchored.py`, `scripts/run_anchored.py final`)
- Configurations C2 and C6 (both m = 20); checkpoints 7710-7725 (never used); per checkpoint two Haar copies
  (Generator(seed+666666)) x two start times t0 in {1000, 4000} of the v5 continuation recipe = 4 starts.
- Penalty (lam/2) <A, W^T W - G0>^2 added to every minibatch loss, G0 = W0^T W0; Hessian at W0 = 4 lam vec(W0 A) vec(W0 A)^T.
  Bank of 32 Gaussian symmetric A (Generator default_rng(seed+888888)) normalized to ||W0 A||_F = 1; lam = kappa tr(H_GN)/4 with
  kappa = 0.3 (pilot: kappa = 1 moved predictions by 8-11%; kappa = 0.3 by about 3%). Selection from the start only:
  A1, A2 = the bank pair with the smallest cosine between predicted proxy-descent directions; Ar = a random other member.
- Arms share the cloned state and the next 250 batches: none, A1, A2, Ar (coordinatewise Adam); none, A1, A2 with a scalar
  second moment transported from the clone (mean of the coordinatewise second moment). Fixed original schedule.

## Primary outcome (one per configuration; Holm over C2, C6)
c = cos(T_A1 - T_A2, u_A1 - u_A2), T = (sum_t Omega_t) W0 over the 250 updates, u = predicted unit proxy-descent tangent.
Unit: checkpoint (mean over its 4 starts), n = 16. One-sided t-test c > 0. Smallest effect of interest 0.10 (about 1.4 s.d.
of the cosine of two random tangent directions at m = 20). Supported if Holm p < 0.05 and the 95% bootstrap lower bound > 0.10.
Pilot (kappa 0.3, n = 4): mean 0.597, s.d. 0.037.

## Secondary (reported, no decision)
cos(T_Ar - T_none, u_Ar - u_none); the same differential against other diagonal functionals (sum log d, sum d^0.25,
convex sum d^2); scalar-arm differential norm and cosine; unpenalized loss, prediction change vs. the none arm,
Gram drift, step lengths, second-moment anisotropy; separation of the selected pair; first-update identity.

## Interpretation fixed in advance
A positive result supports a response of Adam's orbit motion to this controlled change of local curvature. It does not
establish the square-root law, or that curvature mediates the unmodified trajectory. A null is informative only if the
pair separated (selected-pair cosine reported) and the precision target (95% half-width <= 0.05) is met.

## Exclusions, stopping, compute
No exclusions. One run. Cap 1 CPU-h.
