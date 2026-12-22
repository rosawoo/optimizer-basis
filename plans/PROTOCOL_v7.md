# Protocol v7: rotational updates during ordinary training, and what a neuron-level analyst would conclude

Written 2026-12-22 (UTC) after the pilot below, and committed before any final run. Internal, time-stamped
protocol in this repository; it is not an external registration.

## Questions
1. Does the orbit-tangent part of Adam's step shape feature localization during ordinary, uninterrupted training,
   or mainly restore it after a rotation and an optimizer reset?
2. For models that compute exactly the same function, how differently would an analyst who reads or patches single
   neurons judge them?

## Pilot (planning only; not part of any final estimate)
C2, lineages 7790-7793 (`results/v7_pilot`, `results/v7_pilot2`, `results/v7_pilot_readout`). Used to choose the
primary fork, horizons and the seed count, and to check the code paths. The independent companion script's seeds
408211 and 408212 are excluded from all confirmatory work. Pilot facts used here: the uninterrupted run reaches
normalized localization 0.20, 0.26, 0.52 and 0.88 at steps 1.5k, 3k, 6k and 12k of 18k; at the 6k fork the lineage
SD of the primary contrast was 0.086 (n = 4); removal at the 3k fork lost 2-5 features, at 6k at most 2.

## Design (code: `src/ordinary.py`, `scripts/run_v7.py`, tests `tests/test_v7.py`)
Configurations C2 (40 features, 20 neurons, 1% active, decaying importance), C6 (same width, 5% active, equal
importance), C1 (40 features, 10 neurons). Final lineages 7800-7815 (16 per configuration; never used before).
Every lineage has its own initialization (Generator(s)) and data streams.

* Conditions A-C (restart, as v4.1): base Adam(0.064, 6k, own cosine schedule) then a 12k-step restart at 0.016
  (warmup 200, cosine to 0.1). A: Haar copies 1 and 2 (v4.1's construction), state reset. B: native weights, state
  reset. C: native weights, moments and step counter retained.
* Condition D (ordinary training): one uninterrupted Adam run from initialization, peak 0.064, warmup 200, cosine to
  0.1 over 18k steps. Full state (weights, bias, both moments, counter, data-generator state) is saved at 1.5k, 3k, 6k
  and 12k. Each fork continues the SAME schedule on the SAME future batches to 18k. The unedited `adam` fork must
  reproduce the uninterrupted run bit for bit (unit test; checked again on every final lineage). A run with the
  tangent removed from step 1 is part of the base job.
* Restarted branch R of each D fork: Adam, removal and reversal with retained state and a 12k restart at 0.016,
  to separate a schedule restart from training history.
* Arms (all conditions): adam; adam on an independent stream; removal at Adam's step length (rm); unscaled removal
  (rm_u); reversal; random tangent of equal norm; H + T/2 and H - T/2 (signed dose), all rescaled to Adam's own
  proposed step norm; fallback to the unscaled vector if its norm is below 1e-8 of Adam's (counted).
* Offline replays of every Adam slot (never fed back): aligned, each step's Procrustes rotation undone; reversed,
  each step's rotation inverted. Both keep Adam's Gram matrix (hence function) at every step; the reversed replay
  also keeps every step length exactly (logged).

## Primary outcomes (each configuration; lineage = independent unit)
* **P1, ordinary training.** At the 6k fork (one third of training, chosen on the pilot because localization has
  headroom there, 0.52 -> 0.92, and removal kept coverage), the change in normalized localization from the fork to
  step 18k under Adam minus under removal. Smallest effect of interest 0.05 (C2, C6) and 0.01 (C1), as in v4.
  One-sided paired t-test, Holm over the three configurations; supported if Holm p < 0.05 and the 95% bootstrap
  lower bound exceeds the smallest effect of interest. Exact one-sided sign test and bootstrap reported alongside.
* **P2, neuron-level causal readout.** At step 18k of the uninterrupted run, K90 of the aligned replay from step 0
  minus K90 of Adam (the two have identical predictions at every step). K90 is the number of hidden coordinates,
  ordered by greedy forward selection on 512 calibration patching pairs per feature, needed to recover 90% of the
  output change on 512 held-out pairs (definition in `analysis/readout_v7.py`), averaged over represented features.
  Smallest effect of interest 1 coordinate. Same test, correction and decision rule as P1.

Pilot-based precision: with lineage SD 0.09 (P1) and 0.3-1.7 (P2), 16 lineages give 95% half-widths of about 0.05 and
0.15-0.9; both are below the pilot effects (0.69 and 7.6).

## Secondary (reported in full, not used for the primary decisions)
Per-arm changes, reversal and random-tangent contrasts, dose arms, unscaled removal, fixed-set and fourth-power
localization, coverage, probe loss, Gram drift, tangent share, path lengths and fallbacks; direct prediction
disagreement of removal with Adam against Adam on another stream; all four forks and the 1.5k-step common horizon;
conditions A-C, interactions A-B and B-C, and R vs D; the run with removal from step 1. Readout on the same models:
single-coordinate signed/unsigned detectors chosen on calibration data, a ridge probe (rotation-invariant penalty)
and prevalence, average precision overall and in single/co-active strata, ablation effect and collateral,
single-neuron patching recovery, weight-ranked K90, label stability across Haar copies, Haar and signed-permutation
controls, the reversed replay, and closed-loop removal/reversal. The same readout on the stored protocol v4.1
endpoints (rotated starts) is a secondary, pre-specified analysis of existing runs.

## Exclusions and failure rules
No exclusions. A crashed job is rerun once with the same seeds; non-finite outcomes are reported as such. If the
bit-for-bit fork check fails on a lineage, that lineage is reported separately and the failure disclosed.

## Compute
Pilot about 1.5 CPU-h. Final cap 16 CPU-h on 4 single-thread workers.
