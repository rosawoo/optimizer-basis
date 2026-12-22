# Sixth revision (2026-12-22)

**Audit** (`results/rev6_audit/AUDIT.md`). The eta-T sweep's exclusion rule was misdescribed in the draft; the committed
plan's rule (3x the median of the eta = 0.004 cell, same config and T) reproduces every logged decision. In C2's high
cell the 9 excluded runs are exactly the 9 that lost features; under the plan the cell is not analysable. All-run
reversal contrast +0.510 [0.501, 0.520] (primary here); retained +0.519 [0.509, 0.531]; leave C2 out +0.416
[0.406, 0.427]. 720 = 648 grid + 72 control runs. Table 1 reproduces from unrounded values (+0.30234 etc.).

**Protocol v6, incremental prediction (checkpoints 7400-7415).** Held-out cosine gain from adding the curvature
direction to geometry + past motion: C2 +0.0225 [0.0191, 0.0261], C1 +0.0360 [0.0300, 0.0418] (meaningful),
C6 +0.0019 [0.0012, 0.0026] (detectable, below 0.01). Smooth localization alone: cos 0.539 / 0.333 / 0.715
vs curvature 0.609 / 0.382 / 0.744.

**Protocol v6b, untied removal (9910-9925).** Encoder localization contrast 0.240 [0.225, 0.257]: supported.
Functional contrast F = +0.007 [-0.012, 0.027]: not supported (removal 4.3%, other batches 3.6%).

**Protocol v6c, anchored curvature (7710-7725, kappa 0.3).** c = 0.592 [0.581, 0.602] (C2), 0.621 [0.608, 0.634]
(C6): both supported. Deviation: a first attempt at kappa = 1.0 (11 C2 checkpoints, 0.502) kept separately.

**Exploratory conjugation replay (7600-7607).** Adam's own generators on the frozen start: C2 +0.295; fixed random
conjugation +0.007; fresh conjugation +0.009 (equal path length).

# Fifth revision (2026-12-22)

**Audit (`results/v5_audit/`).** Table 2 is regenerated from unrounded records and every value matches the paper. Adam minus removed, 95% CI, checkpoint as the unit (n = 16):
- C2: +0.3023 [0.2922, 0.3124]
- C1: +0.0356 [0.0335, 0.0378]
- C6: +0.1871 [0.1822, 0.1918]

All 64 copies are positive in each configuration (minimum +0.214, +0.013, +0.129). Other checks:
- **Represented set:** it changed in 0 copies.
- **Smooth score s4:** +0.228, +0.024, +0.127, with 16/16 checkpoints positive in each configuration.
- **Coverage:** checkpoint 7203 is at 39/40 in every arm.
- **Step-length fallbacks:** 0 activations.
- **Tangent share:** the mean of per-copy ratios equals the pooled ratio (0.0305, 0.0067, 0.0099).

**Protocol v5, directional test (`results/v5_final/summary.json`).** cos(T_win, P_GN):
- C2: 0.602 [0.591, 0.615]
- C6: 0.748 [0.739, 0.755], n = 15
- C1: 0.393 [0.368, 0.418]

Every checkpoint is positive. With the localization-ascent part removed (r) the cosine is 0.489, 0.558 and 0.288. P beats L by 0.248, 0.246 and 0.125. All six tests clear their thresholds. One C6 checkpoint was excluded by the prespecified derivative-check rule.

**Post hoc (`results/v5_explore_q/`).** Concave diagonal functionals all fit equally well (C2: 0.587–0.609). Convex ones point the opposite way (−0.45 to −0.51).

**Block fit (`results/v5_blockfit/`).**
- Median relative block residual: 0.28–0.39 (C2), 0.30–0.32 (C6).
- Median anisotropy b/a: 14–20 (C2), 5–7 (C6).
- Held-out relative error of the predicted ΔΦ under rotation: 0.69–0.76 (C2), 0.47–0.56 (C6).

**Counterexample (`analysis/review/check_adam_sharpness.py`).**
- FL falls from 1 to 0.64.
- Φ falls from 8.377709 to 7.904694.
- The Hessian trace is 9.6 in both frames.
- The symmetrized probe reverses the order (8.637 < 8.754).

# Fourth revision results (2026-12-21)

Nothing earlier was changed; the third-revision manuscript, ledger and review are in `paper/original/*_rev3.*`. The new protocol is `plans/PROTOCOL_v4.1.md`, committed in 5bee40e at 05:05 UTC; the final result files are dated 05:08–05:48 UTC. It is not an external preregistration.

## What was run

| Item | Status | Seeds | Compute | Output |
|---|---|---|---|---|
| v4.1 pilot (C2) | pilot, not pooled | 7000–7003 | 0.17 CPU-h | `results/v41_pilot/` |
| **v4.1 final**: C2, C1, C6 × 16 fresh checkpoints × 6 arms × 4 Haar copies, plus exact replay | v4.1 primaries + secondaries | 7200–7215 | 2.83 CPU-h (cap 3) | `results/v41_final/` |
| Adaptive-sharpness proxy on the late-drift runs | exploratory, post hoc | 9710–9713 | not timed | `results/sharpness/` |

## Outcomes

- **Primary 1 (replication).** Adam − tangent removal: C2 +0.302 [0.292, 0.312]; C1 +0.036 [0.034, 0.038]; C6 +0.187 [0.182, 0.192]. 64/64 copies positive in each configuration; strongest verdict in all three.
- **Primary 2 (direct function).** Removal ends 0.47 / 0.20 / 0.28 % of ‖Y₀‖ from Adam; Adam on another minibatch stream ends 1.53 / 6.45 / 1.84 %. Removed − other batches: −0.011 [−0.012, −0.009], −0.063 [−0.076, −0.051], −0.016 [−0.016, −0.015]; 16/16 negative. Verdict "removal changes predictions less than resampling the minibatch stream" in all three. The precision target was missed in C1 (half-width 0.012 vs 0.002).
- **Secondaries.**
  - Reversed tangent: −0.171, −0.026, −0.120.
  - Random tangent of equal norm: indistinguishable from removal.
  - Exact replay: −0.023, −0.000, −0.011, with function error ≤ 4.8e-8.
  - Other batches: same alignment as Adam.
  - Gram, unit-input, co-activation and displacement-cosine comparisons all order the arms the same way.
- **Sharpness proxy (exploratory).** Adam lowers Σ√diag(H) relative to scalar-v Adam by 0.113 [0.076, 0.150] in C2 (96% of starts), not in C1.

## Text corrections prompted by the external review

- Lemma 2's scope: not every equivariant optimizer has a zero tangent (Muon counterexample, unit-tested).
- The section heading "The function is unaffected by removal" is replaced by a direct comparison.
- The untied explanation is corrected: the GL(m) scaling freedom preserves DE.
- Seed reuse is stated (v4 reuses the 7100–7115 checkpoints of §4).
- Gap closure formula given; late-drift heading narrowed; monotonicity exception stated; selectivity normalization defined; "bounds on max. alignment" label.
- The noise section is condensed to a paragraph, with details in the appendix. The v4 figure moves to the appendix and the v4.1 figure and table go in the main text.
- New title: "Same Function, Different Neurons: Adam Aligns Features with Neuron Axes Through Rotational Updates".

## Not done

- Attention model with a shared query/key rotation.
- A derivation of the late tangent's direction.
- The reviewer's linked files (agent prompt, independent script and CSV) were not accessible from this environment; the replay control was reimplemented independently.

# Third revision results (2026-12-21)

Nothing earlier was changed. Earlier versions of the manuscript, ledger and review are preserved in `paper/original/`. `plans/DEVIATIONS.md` was only appended to. The new protocol is `plans/PROTOCOL_v4.md`, committed in cae34a9 before any final run; it is not an external preregistration.

## What was run in this revision

| Item | Status | Seeds | Compute | Output |
|---|---|---|---|---|
| Audit: 648 vs 720 runs, uniqueness, plug-in bias, selectivity correlations, antipodal matching, per-copy shares, regenerated cell table | post hoc | existing runs | <0.1 CPU-h | `results/audit_v4/`, `paper/tab_cells_rows.tex`, `tests/test_audit_counts.py` |
| Two-sided geometry bounds (upper certificate) | post hoc + tests | existing runs | <0.1 | `results/review/fl_bounds*.{csv,json}` |
| Tangent-removal pilot (C2) | pilot, not pooled | 7000–7003 | 0.36 | `results/continuation_pilot/` |
| **Tangent-removal study (protocol v4)**: C2, C1, C6 × 16 checkpoints × 9 arms | v4 primary + secondaries | 7100–7115 | 3.62 | `results/continuation_final/` |
| Early direction: sign-step test | exploratory | 9700–9707 | ~0.2 | `results/direction/early_summary.json` |
| Late direction: rotation ladder of fitted checkpoints | exploratory | 9710–9713 | ~0.5 | `results/direction/late_*.{csv,json}` |
| Untied encoder–decoder transfer | exploratory | 9800–9815 | ~0.6 | `results/untied/` |
| Width 80, 48k and 96k schedules | exploratory | 9500–9507 | ~1.2 | `results/long80/` |

## Outcomes

- **v4 primary.** Adam minus tangent removal at matched step length:
  - C2: +0.307 [0.297, 0.319]
  - C1: +0.033 [0.032, 0.035]
  - C6: +0.181 [0.173, 0.188]

  The result is positive on 64/64 copies in every configuration, and every configuration earns the strongest verdict.
- **Stability.** The prediction-drift difference is within ±0.02 at 90% in all three configurations; the largest absolute 90% limit is 0.0011. Gram drift passes too.
- **Secondary arms.**
  - The finite-step Procrustes arms match tangent removal to within 0.001.
  - Scalar-second-moment arms give 0.000–0.001.
  - β₁ = 0 aligns more (+0.50 in C2) over a 4.5× longer path.
- **Not supported.** "Same function throughout" is not supported, because predictions drift 2–9% under every optimizer. Nor is a mechanism for why the late tangent favors the axes.
- **Corrections.**
  - Two table cells.
  - The plug-in bias.
  - The correlation sample.
  - The C1 per-copy share.
  - The isotropic-noise statement (C1 +0.053, not "near zero").
  - The ratio-4 fraction of the ceiling (24–58%, not 50–58%).
  - The Fig. 2 caption.

---

# Revision results (2026-12-20)

This revision changed none of the original manuscript, protocols, logs or results. Originals:
- `paper/original/`: the v1 manuscript, its figures and its bib.
- `plans/PLAN.md`, `plans/CONFIRMATORY.md`
- `results/confirm*`, `results/A*`, `results/B*`

`plans/DEVIATIONS.md` was appended to only. New protocols:
- `plans/PROTOCOL_v3.md`, pushed at 18:54 UTC, before any final-seed run.
- `plans/PROTOCOL_v3.1.md` (step-matched noise), commit 73a2718, pushed at 20:05 UTC, before its final seeds ran.

## What was run

| Item | Status | Seeds | Compute (CPU-h) | Output |
|---|---|---|---|---|
| Reproduce `analyze_confirm.py` | byte-identical | — | — | `results/confirm_analysis.json` |
| Audit of Study 2: common probe set, config table, P1 variants, C2 exclusions, P5 statistics, ε | post hoc | existing 720 runs | <0.1 | `results/audit/` |
| Haar null, exact vs 64 rotations | done | — | <0.01 | `results/audit/haar_null.json` |
| ε step-size check | exploratory | 9000–9003 | <0.05 | `results/audit/eps_check.json` |
| Pilots for I and N | pilot (not analysed for claims) | 7000–7003, 8000–8003 | 0.46 | `results/*_pilot/` |
| Study I: checkpoint rotation | confirmatory under protocol v3 | 7100–7115 | 0.85 | `results/intervene_final/` |
| Study N: matched-objective noise | confirmatory under protocol v3 | 8100–8115 | 1.70 | `results/noise_final/` |
| Noise follow-up at larger η | exploratory (added after N results were seen) | 8200–8207 | 0.23 (with other follow-ups) | `results/noise_followup/` |
| Study W: width vs ratio | exploratory | 9100–9107 | 0.24 | `results/width/` |
| Step-matched noise | confirmatory under protocol v3.1 | 8310–8341 (pilots 8300–8307) | 1.41 (+0.17 pilots), cap 1.5 | `results/noise_matched_final/` |
| Geometry ceiling (best rotation, 32 restarts) | exploratory (review response) | existing weights | ~0.3 | `results/review/flmax_*.csv` |
| Procrustes decomposition of the intervention | exploratory (review response) | existing weights | <0.05 | `results/review/procrustes_*` |
| Mechanism: rotational vs non-rotational parts of each step | exploratory (review response) | 9300–9307 | 0.1 | `results/mechanism/` |
| Phase diagram on one schedule, cosine and constant η | exploratory (review response) | 9400–9407 | 0.48 | `results/phase/` |
| Ratio sweep n/m ∈ {1,…,8}, plus (160,80) | exploratory (review response) | 9500–9507 | 0.51 | `results/ratio/` |
| Statistics fixes: sign-flip and Wilcoxon tests, paired bootstrap, run counts, plug-in bias | post hoc | — | <0.05 | `results/review/stats_fixes.json` |

No final run was excluded. All seeds are reported. The summary of the primary family is in `results/protocol_v3_summary.json`.

## Primary family (protocol v3, Holm over four tests)

The I-1 and N primaries are one-sided tests that the mean exceeds 0.

| Test | Estimate [95% CI] | SESOI | Holm p | Verdict |
|---|---|---|---|---|
| I-1 C1: rise in Ã of Haar copies (η_c=0.016) | 0.034 [0.030, 0.038] | 0.01 | 7e-11 | pass |
| I-1 C2: same test | 0.288 [0.279, 0.299] | 0.05 | 3e-18 | pass |
| N-1 C1: Ã(λ=1) − Ã(λ=0), η=0.064 | 0.129 [0.114, 0.145] | 0.03 | 1e-10 | pass |
| N-2 C2: same test | 0.377 [0.327, 0.421] | 0.10 | 1e-10 | pass |

The I-2 stability condition is a secondary decision rule. It requires the 95% upper bound of E_P to be ≤ 0.02 and the prediction change to be ≤ 0.05.
- C2: passes. E_P is 0.0011 [0.0008, 0.0015] and the prediction change is 0.021.
- C1: **fails**. E_P is 0.022 [0.003, 0.046] and the prediction change is 0.085.

## Key secondary and exploratory findings

- **Low rate, η=0.004.** Noise does not raise Ã: C1 −0.015 [−0.036, 0.008], C2 −0.016 [−0.025, −0.007].
- **Update norm, λ=0 vs λ=1.** C1 0.015 vs 0.114; C2 0.020 vs 0.065. This is the main confound.
- **Full batch at η=0.128 (exploratory).** C2 median Ã is 0.196 with loss 4e-4, so noise is not necessary for alignment.
- **Width vs ratio.** n/m=2 gives 0.98 / 0.87 / 0.61 at m=10 / 20 / 40; n/m=4 gives 0.14 / 0.12 / 0.02.

## Step-matched noise (protocol v3.1, 32 seeds, no exclusions)

Primary contrast R = Ã(noisy) − Ã(full batch whose steps are rescaled to the noisy arm's norms), with Holm correction over C1 and C2.

| | Estimate [95% CI] | 90% CI | SESOI | Holm p | Verdict |
|---|---|---|---|---|---|
| C1 | −0.019 [−0.030, −0.007] | [−0.028, −0.009] | 0.03 | — | step size accounts for it (90% CI within ±SESOI) |
| C2 | +0.049 [0.007, 0.090] | — | 0.10 | 0.029 | a residual beyond update size, below the SESOI |

- **Arm means, C1 / C2.** Full batch −0.045 / 0.001; noisy 0.073 / 0.372; full batch with large steps 0.092 / 0.323; noisy with small steps −0.063 / 0.005; isotropic noise 0.008 / −0.003.
- **Share of the noise effect that step size accounts for.** C1 116% [106, 127]; C2 87% [78, 98].

## Review-response analyses (exploratory)

- **Procrustes decomposition.** A rotation of W₀ accounts for 99% (C1) and 99.9% (C2) of the Haar copies' gain at η_c=0.016. At η_c=0.064 the shares are 89% and 37%.
- **Mechanism.** The rotational part of each step carries 0.7% / 1.6% of its squared norm but drives alignment: cumulative +0.28 / +3.62. The remainder contributes −0.17 / −2.65.
  - Early anti-alignment deepens at 0.25× initialization and reverses at 4×.
  - SGD has zero rotational component.
- **Ceiling.**
  - Study 2's high cell: 0.25–0.33 at n/m=4 and 0.997–0.999 at n/m=2. Adam reaches 50–58% and 92–100% of it.
  - Width sweep, n/m=2: 98% / 87% / 62% at m=10 / 20 / 40.
- **Ratio sweep (m=20).** Ã: 0.975 (n/m=1), 0.47 (1.5, with a ceiling of 0.99), 0.864 (2), then 0.30 to 0.05 for n/m from 2.5 to 8. At (160,80), Ã is 0.331 and was still rising at the end of training.
- **Phase diagram (one 24k cosine schedule).** C1 crosses zero between η=0.016 and 0.032; C2 between 0.004 and 0.008. A constant η=0.064 destabilizes C2.

## Remaining uncertainties and blockers

- **Generality.** One toy architecture, m ≤ 80. No second exactly symmetric architecture was run, and no transformer (see `paper/REVIEWER_REPORT.md`).
- **No derivation of the late drift.** The decomposition describes it but does not derive it.
- **Blocked literature hosts.** transformer-circuits.pub and lesswrong.com are blocked by this environment's network policy. Two bibliography details are flagged as unverified in `paper/refs.bib`. Schmidt (2026) could not be found and was removed.
- **Not an external preregistration.** Protocols v3 and v3.1 are dated, versioned file in this repository, not an external registry entry.
- **Not submitted.** Nothing was submitted or published.
