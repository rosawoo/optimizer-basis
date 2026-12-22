# optimizer-basis

Controlled toy-model study of how the optimizer (SGD-m, Adam, Signum, Muon, Adam with a
rotated hidden parameterization) shapes the feature–neuron basis (Paper A), and of Muon's
tail-class advantage in Zipfian associative memory (Paper B).

- Pre-registration: `plans/PLAN.md` (see the sections "REVISED PRE-REGISTRATION" and "B2
  ADDENDUM"). Deviations: `plans/DEVIATIONS.md`.
- Code: `src/` (optimizers, models, runner). Tests: `tests/`. Drivers: `scripts/`. Analysis and
  figures: `analysis/`.
- Results: `results/RESULTS.md`. Figures: `results/figs/`.

## Sixth revision (2026-12-22): audit, smooth comparators, anchored curvature, untied transfer

Paper: `paper/main.tex` / `paper/main.pdf`. Ledger: `paper/CLAIMS_EVIDENCE.md`. Discrepancy log:
`results/rev6_audit/AUDIT.md`. Mock review: `paper/REVIEWER_REPORT.md`. Change log: `paper/CHANGELOG_rev6.md`.
Environment: `results/rev6_audit/env.txt` (Python 3.13, torch 2.16 CPU, numpy 2.5, scipy 1.18, matplotlib 3.11).
All runs use single-thread CPU workers.

```bash
python -m pytest -q tests                                   # 66 tests
python analysis/review/audit_rev6.py                        # exclusion rule, reversal contrasts -> results/rev6_audit/
python analysis/review/curvature_math_rev6.py               # algebra checks -> results/rev6_audit/curvature_math.json
python analysis/review/bound_slack_rev6.py                  # approximate-bound slack
python scripts/run_rev6_direction.py pilot                  # tau selection (7290-7291)
python scripts/run_rev6_direction.py v5seeds                # exploratory reanalysis of 7300-7315
python scripts/run_rev6_direction.py confirm                # protocol v6, 7400-7415
python analysis/review/direction_rev6.py confirm
python analysis/review/report_v6.py                         # registered primary with Holm
python scripts/run_untied_removal.py final 3                # protocol v6b, 9910-9925 (about 1.3 CPU-h)
python scripts/run_untied_removal.py analyze_final
python analysis/review/untied_primary.py
python scripts/run_anchored.py final 1                      # protocol v6c, 7710-7725, kappa 0.3
python analysis/review/analyze_anchored.py
python scripts/run_conj_replay.py 2                         # exploratory, 7600-7607
python analysis/figs_rev6.py                                # paper/figs/fig_compare.pdf
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Protocols: `plans/PROTOCOL_v6.md`, `PROTOCOL_v6b.md`, `PROTOCOL_v6c.md` (each committed before its evaluation run).
Deviation: the first v6c attempt used kappa = 1.0; those files are in `results/anchored_final_kappa1_deviation/`.

## Fifth revision (2026-12-22): which part of Adam's update localizes features, and in which direction

Paper: `paper/main.tex` / `paper/main.pdf`, titled "Same Function, Different Neurons: Adam Aligns Features with Neuron Axes Through Rotational Updates" (the rev4 title, restored). Rev4 sources: `paper/original/main_rev4.*`. Ledger: `paper/CLAIMS_EVIDENCE.md`; internal review:
`paper/REVIEWER_REPORT.md`; change log: `paper/CHANGELOG_rev5.md`; corrections: `plans/DEVIATIONS.md` (2026-12-22).

```bash
NPROC=4 python analysis/review/audit_v5.py          # regenerate Table 2 from unrounded records + robustness checks
python analysis/review/check_adam_sharpness.py      # counterexample to the concavity argument (needs torch)
python scripts/run_v5.py pilot 4                    # protocol v5 pilot (checkpoints 7290-7291)
python scripts/run_v5.py final 4                    # protocol v5 evaluation (7300-7315), ~5 min on 4 CPUs
python scripts/run_v5.py final_r4 4                 # rerun adding the r4 sensitivity outcome (deviation D-v5-1)
python analysis/analyze_v5.py                       # -> results/v5_final/{checkpoints.csv,summary.json}
python scripts/run_v5_explore.py                    # post hoc: other diagonal functionals
python analysis/review/block_fit_v5.py              # block-form fit on checkpoints 7280-7287
python analysis/figs_v5.py                          # Fig. 4
python -c "from analysis import figs_v4 as f; f.fig_v41()"              # Fig. 3
python -c "from analysis import figs_revised as f; f.fig_intervene_main()"   # Fig. 2
python -m pytest -q tests/                          # 52 tests
```

## Fourth revision (2026-12-21): fresh-checkpoint replication, direct comparisons, exact replay

- Protocol: `plans/PROTOCOL_v4.1.md`, committed in 5bee40e before any final run (not an external preregistration).
- Results: `results/v41_final/` (`copies.csv`, `seeds.csv`, `traj.csv`, `analysis.json`); pilot `results/v41_pilot/`.
- Exploratory sharpness proxy: `results/sharpness/`.
- Earlier versions: `paper/original/*_rev3.*`.

```bash
python -m pytest -q tests/                                  # includes tests/test_continuation2.py (replay, arms, Muon counterexample)
python scripts/run_v41.py pilot 4                           # results/v41_pilot/
python scripts/run_v41.py final 4                           # results/v41_final/ (about 2.8 CPU-h)
NPROC=4 python analysis/analyze_v41.py final                # copies.csv, seeds.csv, traj.csv, analysis.json
python analysis/review/sharpness_proxy.py && python analysis/review/sharpness_paired.py   # results/sharpness/ (needs results/direction/late__*.npz)
python -c "import sys; sys.path.insert(0,'.'); from analysis import figs_v4; figs_v4.fig_v41('final')"   # paper/figs/fig_v41.*
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Third revision (2026-12-21): tangent-removal study

- Protocol: `plans/PROTOCOL_v4.md`, committed in cae34a9 before any final run. It is not an external preregistration.
- Ledger: `paper/CLAIMS_EVIDENCE.md`.
- One-page skeptical review: `paper/REVIEWER_REPORT.md`.
- Earlier versions: `paper/original/*_rev2.*`.

Reproduce. Each command writes to the directory named in its comment.

```bash
python -m pytest -q tests/                                 # includes count, uniqueness and table checks (tests/test_audit_counts.py)
python analysis/audit/audit_v4.py                          # results/audit_v4/ (720 vs 648, bias, antipodal matching, per-copy shares)
python analysis/audit/table_cells.py                       # paper/tab_cells_rows.tex, regenerated from raw logs
python analysis/review/fl_upper.py                         # results/review/fl_bounds*.{csv,json}: two-sided geometry bounds
python scripts/run_continuation.py pilot 4                 # protocol v4 pilot: results/continuation_pilot/
python scripts/run_continuation.py final 4                 # protocol v4 final: results/continuation_final/ (about 3.6 CPU-h)
NPROC=3 python analysis/analyze_continuation.py final      # copies.csv, seeds.csv, analysis.json
python scripts/run_direction.py early 4 && python analysis/review/analyze_direction.py early   # exploratory
python scripts/run_direction.py late 4 && python analysis/review/analyze_direction.py late     # exploratory
python scripts/run_untied.py run 4 && python scripts/run_untied.py analyze                     # exploratory: results/untied/
python scripts/run_long80.py 2 && python analysis/review/analyze_long80.py                     # exploratory: results/long80/
python -c "import sys; sys.path.insert(0,'.'); from analysis import figs_v4; figs_v4.fig_causal('final'); figs_v4.fig_bounds()"
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Revision (2026-12-20): "Same Function, Different Neurons"

- Manuscript: `paper/main.tex` → `paper/main.pdf` (ICML 2027 style, blind). The original v1 is preserved in `paper/original/`.
- Deliverables:
  - `paper/CLAIMS_EVIDENCE.md`: claim-to-evidence table
  - `paper/REVIEWER_REPORT.md`: skeptical review naming the strongest remaining objection
  - `results/REVISION_RESULTS.md`: what was run and its status
- New protocols: `plans/PROTOCOL_v3.md` and `plans/PROTOCOL_v3.1.md`, each pushed before its final runs. Deviations are appended to `plans/DEVIATIONS.md`.

Reproduce. Each command writes its results to the directory named in its comment. The protocol was capped at 4 CPU-h; the total used is in `results/REVISION_RESULTS.md`.

```bash
python analysis/audit/audit_confirm.py   # results/audit/confirm_runs.csv (common probe set, geometry)
python analysis/audit/audit_stats.py     # results/audit/confirm_audit.json
python analysis/theory/haar_null.py      # results/audit/haar_null.json
python scripts/run_eps_check.py          # exploratory epsilon check
python scripts/run_intervene.py final && python analysis/analyze_intervene.py final && python analysis/analyze_intervene_stats.py final
python scripts/run_noise.py final && python analysis/analyze_noise.py final
python scripts/run_noise_followup.py && python analysis/summarize_noise_followup.py   # exploratory
python scripts/run_width.py && python analysis/analyze_width.py   # exploratory
python analysis/protocol_v3_summary.py   # Holm family + labelling example
python scripts/run_noise_matched.py final && python analysis/analyze_noise_matched.py final   # protocol v3.1
python analysis/review/run_flmax.py study2 && python analysis/review/run_flmax.py width   # geometry ceiling
python analysis/review/procrustes_decomp.py && python analysis/review/summarize_decomp.py
python analysis/review/stats_fixes.py
python scripts/run_mechanism.py && python analysis/review/analyze_mechanism.py && python analysis/review/summarize_mechanism.py
python scripts/run_phase.py phase && python analysis/review/analyze_phase.py phase
python scripts/run_phase.py ratio && python analysis/review/analyze_phase.py ratio
python analysis/figs_revised.py          # paper/figs/
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
