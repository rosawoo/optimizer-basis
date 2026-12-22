# Source-to-result ledger (sixth revision, 2026-12-22)

Previous ledgers: `paper/original/CLAIMS_EVIDENCE_rev5.md` and earlier. Discrepancy log for this revision:
`results/rev6_audit/AUDIT.md`. Deviations: `plans/DEVIATIONS.md`.

**Status key.** *committed plan*: `plans/CONFIRMATORY.md` (studies v1-v2), verdicts as originally recorded in that
file. *protocol vX*: `plans/PROTOCOL_vX.md`, written after a pilot on disjoint seeds and committed before any
evaluation run ("frozen"); none externally registered. *post hoc*: new analysis of data already seen.
*exploratory*: runs no protocol specified. The independent unit is the checkpoint (or seed) everywhere; copies,
rotations, windows and inputs are averaged within it first. Intervals: 95% percentile bootstrap over checkpoints.

## Abstract and headline claims

| # | Claim (manuscript location) | Exact output | Script -> data | Unit, n | Inclusion | Status | Limitation |
|---|---|---|---|---|---|---|---|
| H1 | Rotated copies compute the same function (Fig. 1c) | max diff 4e-7 on 16,384 inputs | `tests/test_revision.py`; `analysis/figs_revised.py` | identity | all | exact | float32 round-off |
| H2 | Adam raises Ã from rotated starts, C2 +0.288 [0.279, 0.299] vs rotated SGD-m (§4, App. Fig. 8) | `results/intervene_final/` | `scripts/run_intervene.py` -> `results/intervene_final/` | 16 seeds/config | all | protocol v3 | C1 drift 8.5% (SGD-m 7.5%); excess Procrustes residual 0.022 [0.003, 0.046] |
| H3 | Rotation of start reproduces 99.9% [99.85, 99.97] of C2 gain at eta_c 0.016; 37% at 0.064 (§4, §7) | `results/intervene_final/` | `analysis/review/procrustes_decomp.py` | 16 seeds | all | post hoc | ratio of means |
| H4 | Adam minus removed: C2 +0.302 [0.292, 0.312], C1 +0.036 [0.034, 0.038], C6 +0.187 [0.182, 0.192] (abstract, Table 1) | +0.30234 / +0.03563 / +0.18710 | `scripts/run_v41.py`, `analysis/analyze_v41.py` -> `results/v41_final/seeds.csv` | 16 fresh checkpoints/config (64 copies) | all | protocol v4.1 primary 1 (replicates v4: +0.307/+0.033/+0.181) | total effect over training |
| H5 | Adam gain +0.283 (C2), removed −0.020, reversed −0.171 (abstract, Table 1) | +0.28268 / −0.01966 / −0.17124 | same | same | all | protocol v4.1 | rounding note in caption |
| H6 | Rotational part is 3% of cumulative squared update (C2); 0.7% C1, 1.0% C6 (abstract, §4) | mean over copies of sum‖T‖²/sum‖D‖²: 0.0305 / 0.0067 / 0.0099 | `results/v41_final/seeds.csv` (tfrac_proposed) | 16 checkpoints | all | protocol v4.1 secondary | Frobenius metric on W |
| H7 | Removal 0.47% of ‖Y0‖ from Adam vs other batches 1.53% (abstract, Table 1) | 0.475 / 1.532 (C2); 0.196 / 6.451 (C1); 0.275 / 1.841 (C6) | same (`pair`) | 16 | all | protocol v4.1 primary 2 | ordering, not equivalence; C1 half-width 0.012 > target 0.002 |
| H8 | Random tangent does nothing; reversed anti-aligns on every checkpoint (§4) | random − removed +0.001 [−0.000, 0.003] (C2) | same | 16 | all | protocol v4.1 secondary | — |
| H9 | Orientation, not persistence: Adam's own generators on frozen start +0.295, fixed conjugation +0.007, fresh +0.009 (C2) (§4, App. J) | `results/rev6_conj/summary.json` | `scripts/run_conj_replay.py`, `src/conj_replay.py` | 8 new checkpoints (7600–7607)/config | all | exploratory | replay without feedback |
| H10 | Untied: encoder localization transfer 0.240 [0.225, 0.257] (abstract, §5) | `results/untied_rm_final_analysis/primary.json` | `scripts/run_untied_removal.py`, `analysis/review/untied_primary.py` | 16 checkpoints (9910–9925) | all | protocol v6b primary 1: supported | — |
| H11 | Untied: removal does not keep predictions closer than other batches, F = +0.7 [−1.2, 2.7] pp (abstract, §5) | same | same | 16 | all | protocol v6b primary 2: not supported | pilot (n=2) had −1.7, −1.5 |
| H12 | Curvature adds held-out cosine +0.023 [0.019, 0.026] (C2), +0.036 [0.030, 0.042] (C1), +0.0019 [0.0012, 0.0026] (C6) (abstract, §6) | `results/rev6_dir_confirm_analysis/primary.json` | `scripts/run_rev6_direction.py confirm`, `analysis/review/direction_rev6.py`, `report_v6.py` | 16 checkpoints (7400–7415)/config | all | protocol v6 primary | small; C6 below the 0.01 threshold |
| H13 | Smooth localization predicts nearly as well: cos s4-ascent 0.539 / 0.333 / 0.715 vs P 0.609 / 0.382 / 0.744 (§6, Fig. 3a) | same (checkpoints.csv) | same | 16 | all | protocol v6 secondary | — |
| H14 | Anchored curvature change turns the rotation: c = 0.592 [0.581, 0.602] (C2), 0.621 [0.608, 0.634] (C6) (abstract, §6, Fig. 3c) | `results/anchored_final_analysis/primary.json` | `scripts/run_anchored.py`, `analysis/review/analyze_anchored.py` | 16 checkpoints (7710–7725)/config | all; kappa=1.0 files kept separately | protocol v6c primary (one logged deviation) | perturbs objective away from anchor; not specific to sqrt |
| H15 | Reversal: all-run contrast +0.510 [0.501, 0.520]; retained +0.519 [0.509, 0.531]; leave C2 out +0.416 [0.406, 0.427] (§7, App. C) | `results/rev6_audit/reversal.json` | `analysis/review/audit_rev6.py` | 12 seeds/cell, seed-paired bootstrap | all-run primary here | committed plan (v2); C2 high cell not analysable under the plan's rule | sensitivity analyses do not change the plan's verdict |
| H16 | Exclusion rule reproduced (9 of 12 C2 high-cell runs = the 9 with coverage < 40) (App. C) | `results/rev6_audit/exclusion_all.csv`, `exclusion_C2_high.csv` | `analysis/review/audit_rev6.py`; `tests/test_rev6_audit.py` | runs | — | audit | per-run selection probe is noisy |
| H17 | Lemma 3 / fourth-power identity / square-root bound / m=3 counterexample (§6, App. I) | `results/rev6_audit/curvature_math.json` | `analysis/review/curvature_math_rev6.py`; `tests/test_rev6_math.py` | proof + numerics | — | theory | ideal frame only; approximate version vacuous (`bound_slack.json`: E 51 / 137 vs Haar range 0.5) |
| H18 | Width 80: Adam 0.33 vs best found 0.99; longer runs end near 0.01 (§7) | `results/ratio/runs.csv`, `results/long80/` | `scripts/run_phase.py ratio`, `scripts/run_long80.py`, `analysis/review/analyze_long80.py` | 8 seeds | all | exploratory | cannot separate slow convergence from a limit |
| H19 | C6 localization 0.997 but normalized selectivity 0.43 (§7) | `results/audit/` | `analysis/audit/geometry.py` | 12 seeds | all | post hoc (committed plan data) | — |

## Discrepancy summary (details in `results/rev6_audit/AUDIT.md`)
D1 exclusion-rule description wrong (now corrected); D2 Table rounding note, half-width convention, "780 pairs" is a
pooled norm; D3 late-drift design described wrongly in the appendix (fresh skew per strength; 52 vs 48 starts);
D4 baseline estimates; D5 sign conventions verified; D6 geometry wording; D7 kappa deviation in v6c.
