# Mock reviewer response and skeptical review (sixth revision, 2026-12-22)

Previous reports: `paper/original/REVIEWER_REPORT_rev5.md` and earlier. Nothing here forecasts acceptance.

## Response to the five objections raised for this revision

**1. The exclusion rule.** The draft described the rule incorrectly ("3x the cell median"), which cannot exclude 9 of
12 runs. The committed plan's rule (3x the median of the eta = 0.004 cell with the same configuration and T, one pass)
was reimplemented from the logs and reproduces every logged decision (`results/rev6_audit/exclusion_all.csv`,
`tests/test_rev6_audit.py`). In C2's high cell the excluded runs are exactly those that lost 1-7 features, and under
the plan the cell is not analysable. The paper now leads with the all-run contrast (+0.510 [0.501, 0.520]) and gives
retained-run and leave-C2-out values as sensitivity analyses. *Executed.*

**2. A hard maximum is a weak comparator.** Agreed, and it changed the claim. On fresh checkpoints (protocol v6) the
fourth-power and soft-maximum ascent directions predict Adam's 250-step rotation nearly as well as the curvature
proxy (C2: 0.539 vs 0.609); the two predictions have mean cosine 0.79-0.94. The registered held-out gain from adding
curvature to geometry plus past motion is small: +0.023 (C2), +0.036 (C1), +0.002 (C6, below the 0.01 threshold).
The paper now says that smooth localization predicts most of the direction and curvature adds a little. *Executed.*

**3. Metric dependence.** The split is in the Frobenius metric on W, chosen because the question concerns neuron
coordinates. In Adam's own diagonal metric (beta1 = 0) the step has no orbit component at all; the tangent measures
the mismatch between Adam's metric and the neuron-reading metric. Stated in §3 and proved in Appendix I. Results
under other metrics were not computed. *Partly addressed (stated, not re-run).*

**4. Finite rotations.** The sum of per-step generators, their time-ordered exponential product and composed per-step
Procrustes alignments agree (cosine >= 0.999, generator error <= 1.9%, largest angle 0.087 rad) and never change a
predictor ordering. Orientation-only changes of the proxy (always negative) are reported separately from its change
along the actual trajectory (positive in C2 and C1, negative in C6). *Executed.*

**5. Scope of transfer.** In an untied encoder-decoder with the joint orthogonal action, removing the joint tangent
lowers encoder-column localization by 0.240 [0.225, 0.257] (registered primary supported), but removal does not keep
predictions closer to Adam's than other minibatches do (+0.7 [-1.2, 2.7] percentage points; registered primary not
supported, although the pilot suggested otherwise). No attention or language model was run. *Executed; the
functional claim is restricted to the tied model.*

## New tests run in this revision (all reported)
- v6 incremental prediction (fresh checkpoints 7400-7415): C2, C1 meaningful; C6 detectable but below threshold.
- v6b untied removal (9910-9925): localization supported; functional ordering not supported.
- v6c anchored curvature (7710-7725): supported in C2 (0.592 [0.581, 0.602]) and C6 (0.621 [0.608, 0.634]). One
  deviation: the first attempt used kappa = 1.0; 11 C2 checkpoints at kappa = 1.0 are kept separately (0.502).
- Exploratory: fixed-conjugation replay (7600-7607): Adam's own generators reproduce the gain on the frozen start
  (+0.295 in C2); a fixed random conjugation with equal length and persistence gives +0.007.

## Strongest remaining objection
The anchored intervention shows that Adam's rotation responds to a controlled change in local curvature, but the
response is predicted equally well by any concave function of the curvature diagonal and is mediated by Adam's
preconditioning of the penalty gradient. Nothing derives *why* the unmodified late rotation points toward the axes,
and in unperturbed training a smooth localization score predicts the direction almost as well as curvature. A
reviewer can fairly say the mechanism is "Adam's diagonal metric differs from the Frobenius metric, and the
difference points toward concentrated coordinates", which is close to a restatement. The causal result that
survives every check is narrower: the orbit part of Adam's step, in this tied model at this schedule, controls the
localization gain from equivalent starts while moving predictions less than batch resampling.

## Other open issues
- One architecture family with exact symmetry (tied linear-hidden TMS, plus an untied variant where the functional
  claim fails); m <= 80; no attention model.
- Drift from the start over 12k steps is 2-9%, about as large as SGD-m's; "same function throughout" is not claimed.
- C1: functional contrast imprecise (half-width 0.012 vs target 0.002) and excess Procrustes residual positive.
- Width 80: localization stalls; slow convergence vs limit unresolved.
- Two citations (Elhage, Lasenby & Olah 2023 author list; Caples & Neuhaus) could not be opened from this environment.
- Protocols were frozen in the repository but not externally registered.

## Proposed but not executed
- Attention model with a common orthogonal Q/K rotation and synthetic known features.
- An intervention that changes Adam's metric (e.g. replacing its diagonal by a rotated diagonal) to test the metric
  explanation directly.
- Repeating the directional test at other window lengths and continuation rates.
