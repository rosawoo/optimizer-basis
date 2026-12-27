# Source-to-result ledger (seventh revision, 2026-12-22; rows H1-H19 from the sixth revision, R1-R12 new)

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

## Seventh revision (protocol v7 and audit)

Rebuild everything below with:
`python scripts/run_v7.py final 4 && NPROC=4 python analysis/analyze_v7.py final && python analysis/readout_v7.py final && python analysis/readout_v7.py final_v41 && python analysis/primary_v7.py && python analysis/figs_v7.py all`

| # | Claim (location) | Exact output | Script -> data | Unit, n | Status | Verdict / limitation |
|---|---|---|---|---|---|---|
| R1 | Unedited forks reproduce the uninterrupted run (§4) | max diff 0.0 on 192 forks | `results/v7_final/fork_reproduction.json` | fork | check | exact |
| R2 | P1: Adam minus removal, 6k fork to 18k (abstract, §4) | C2 0.766 [0.695, 0.841]; C6 0.265 [0.242, 0.287]; C1 0.029 [0.019, 0.038]; Holm p 3.5e-12, 8.3e-13, 1.2e-5; sign 16/16, 16/16, 13/16 | `analysis/primary_v7.py` -> `results/v7_final/primary.json` | 16 lineages/config | protocol v7 primary | supported, all three |
| R3 | Removal from step 0 keeps localization at chance (abstract, §4) | C2 -0.03, C6 -0.03 at 18k vs Adam 0.89, 0.98 | `results/v7_final/dbase.csv` | 16 | v7 secondary | loss 4.2e-3 vs 3.8e-3 (C2) |
| R4 | Prediction disagreement during ordinary training (§4, Fig. 2c) | C2 8.9% vs 6.5% (rm - alt +2.4 pp [-0.0, 5.2]); C6 1.0 vs 3.3; C1 5.8 vs 14.5 | `results/v7_final/analysis.json` | 16 | v7 secondary | C2 removal is not closer than resampling |
| R5 | Conditions A, B, C and restart R (§4) | C2 0.300, 0.268, 0.265; R(6k) 0.248; B-C <= 0.003 | same | 16 | v7 secondary | — |
| R6 | P2: K90 aligned replay minus Adam at 18k (abstract, §6, Table 2) | C2 7.47 [7.23, 7.70]; C6 8.10 [7.91, 8.29]; C1 0.60 [0.48, 0.71] | `analysis/readout_v7.py final` -> `results/v7_readout/`; `primary.json` | 16 | protocol v7 primary | supported in C2 and C6; not supported in C1 (below 1 neuron) |
| R7 | Single-neuron AP 0.92 vs 0.36; dense AP 0.985 for both (abstract, §6) | `results/v7_readout/lineages.csv` | same | 16 | v7 secondary | synthetic features with known identities |
| R8 | Ablation is nonspecific for 93% of C2 features under Adam (§6) | `nonspecific` column | same | 16 | v7 secondary | the threshold of 0.5 was fixed in code before the final runs |
| R9 | Rotated starts: K90 4.5 vs 9.5 (C2), 6.2 vs 9.6 (C6) (§6) | `results/v7_readout_v41/analysis.json` | `readout_v7.py final_v41` | 16 | v7 pre-specified secondary on v4.1 runs | — |
| R10 | Proposition 1: patching identity; Haar K90 ~ 0.445 m (§2) | proof; `tests/test_v7.py::test_patching_identity_ideal_frame`; Monte Carlo 9.8 at m = 20 | — | theory | — | ideal frame, zero baseline only |
| R11 | Reversed replay keeps Gram and step lengths (§3) | `tests/test_v7.py` | — | theory | — | offline only, never fed back |
| R12 | Untied denominators: encoder 0.228 / 0.233 / 0.170, decoder 0.182 / 0.234 / 0.153 (§7) | `results/untied_rm_final_analysis/denominators.json` | `analysis/review/untied_denominators.py` | 16 | exploratory | — |

**Audit (rev7).**
- f(3) example: corrected.
- Hard-coded f(10) and f(20): match the paper.
- C6 curvature gain: stated as tested against zero, and below the 0.01 threshold.
- v6c: the C2 checkpoints 7710-7720 were first run at kappa = 1.0 and then reused at 0.3. This is disclosed.
- Sign-test convention: exact one-sided binomial test, alongside the Holm-adjusted one-sided t-test, with the configurations as the family.
- C2 reversal of the eta-T sweep: the all-run contrast is primary here. The plan's rule marks the cell as not analysable.

## Revision 8 additions

| Claim (location) | Evidence | Unit, n | Status |
|---|---|---|---|
| Finite exact edit removes localization during ordinary training (abstract, §4) | `results/v8_final/analysis.json`, `scripts/run_v8.py`, `analysis/analyze_v8.py`; reproduced bit for bit from stored slots | lineage, 16 per config, fresh 7900–7915 | Supported (prespecified Q1) |
| Finite edit changes predictions less than another stream (§4) | same, `pair_proc_minus_alt` | lineage, 16 | C6 and C1 supported; C2 inconclusive (−0.8 [−3.5, 1.8] pp) |
| Momentum SGD does not localize from the fork; scalar-v2 and β1=0 arms unstable (§4, App. B) | same, arms sgdm/scalv/b1zero | lineage, 16 | Exploratory |
| K90 difference robust to background; mass curve predicts K90; direction patching exact (§6) | `results/v8_readout/summary.json`, `analysis/readout_v8.py` | lineage, 16 (v7) | Exploratory |
| Sign of first rotation (Prop. 2) | `paper/THEORY_NOTE_rev8.md` §1, `tests/test_theory_rev8.py` | proof + numerical check | Proved |
| No state predictor beats the base rate at 250 steps (§8, Table 4) | `results/forecast_v7/`, `results/forecast_v8/` scores.json | lineage, 16 per origin | Exploratory, predictors fixed in advance |
| Width-80 orientation test (§9, App. F) | `results/w80/summary.json`, `scripts/run_w80.py` | seed, 8 | Exploratory |
| No effect in attention value space (§9) | `paper/ATTN_REPORT_rev8.md`, `results/attn_final/` | seed, 8 per setting | Prespecified (v8attn), null |
| Effect appears in an attention head with sparse superposed value features (abstract, §9) | `results/v9_final/analysis.json`, `scripts/run_v9.py`, `analysis/analyze_v9.py`, `plans/PROTOCOL_v9.md` | seed, 16 per config (9620–9635) | `two`: supported (P1); `dense`: detectable, below SESOI; P2 supported in dense only |
