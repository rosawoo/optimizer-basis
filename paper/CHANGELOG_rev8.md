# Revision 8 changelog (paper/main.tex)

- **Title** scoped to superposition models, following the brief's decision rule after the attention null.
- **Abstract** rewritten around three results and their limits:
  - the finite-edit contrast;
  - neuron-count versus direction-level patching;
  - forecasts at base rate;
  - the attention null.
- **§1**
  - Closest prior work now credits Shirodkar Lemma 10 and his frozen variant, Silverstein–Kunin–Shyam, Tanaka–Kunin and DAS.
  - The contributions list is rewritten.
  - The Arora et al. citation is corrected: their method is attribution plus mean ablation, not activation patching.
- **§3** The aligned replay is renamed "rotation-removed replay" throughout.
- **§4**
  - New paragraph on the exact function-preserving finite edit (protocol v8, fresh lineages 7900–7915), with the Q1 and Q2 results, step-0 runs and optimizer controls.
  - The restart/reset/rotation detail moves to Appendix E.
- **§5** Condensed. Sensitivity details move to Appendix E.
- **§6** Adds backgrounds robustness, the mass-curve prediction, exact direction-level patching and random-direction recovery. The selectivity example moves here from §9.
- **§7** Condensed to one paragraph. The full results move to Appendix H.
- **§8**
  - New Proposition 2 (sign of the first rotation), with its proof in Appendix G.
  - Forecast results (Part F) added, with Table 4 in Appendix G.
  - Curvature condensed under "Intervening on local curvature at a matched initial state".
- **§9**
  - Width-80 orientation test added; full results in Appendix F.
  - New attention value-space boundary paragraph.
- **§10** Rewritten: summary, implications for neuron-level analysis, limitations.
- **Appendix**
  - Protocol ledger rows for v8 and v8attn, plus a note on the v8 control arms.
  - Duplicate idealized-frame paragraph removed.
  - Grammar fix in the f(m) sentence.
- **refs.bib**
  - Added silverstein2026symmetry and tanaka2021noether.
  - Arora changed to ICML 2026 inproceedings.
  - Kunstner changed to an arXiv preprint.
- **tests/test_v8.py** Autouse fixture pins float32, so the full suite passes regardless of test order (158 pass).

## Revision 9
- §9: the attention paragraph now reports protocol v9, the positive control with sparse superposed value features,
  next to the v8attn null. The width-80 paragraph is shortened.
- Abstract: the last sentence now states where the attention effect appears.
- Contributions: the boundary bullet is updated.
- Limitations: rewritten.
- Appendix B: v9 row added to the protocol ledger.
- New files:
  - `src/attn_sparse.py`, `tests/test_attn_sparse.py` (4 tests)
  - `scripts/run_v9.py`, `analysis/analyze_v9.py`
  - `plans/PROTOCOL_v9.md`
  - `results/v9_pilot/`, `results/v9_final/`
