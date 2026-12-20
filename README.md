# optimizer-basis

Controlled toy-model study of how the optimizer (SGD-m, Adam, Signum, Muon, Adam with a
rotated hidden parameterization) shapes the feature–neuron basis (Paper A), and of Muon's
tail-class advantage in Zipfian associative memory (Paper B).

- Pre-registration: `plans/PLAN.md` (see the sections "REVISED PRE-REGISTRATION" and "B2
  ADDENDUM"). Deviations: `plans/DEVIATIONS.md`.
- Code: `src/` (optimizers, models, runner). Tests: `tests/`. Drivers: `scripts/`. Analysis and
  figures: `analysis/`.
- Results: `results/RESULTS.md`. Figures: `results/figs/`.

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
