# Change log, sixth revision (2026-12-22)

Starting point: commit 41bb7be ("main (12).pdf", 20 pages). Result: 23 pages, main text ends on page 8.

- **Title**: kept ("Same Function, Different Neurons: Adam Aligns Features with Neuron Axes Through Rotational Updates"),
  as last chosen by the authors. The brief's suggestion "How Adam Rotates Features Toward Neuron Axes in a Toy Model
  of Superposition" is an option.
- **Abstract**: rewritten around the question, the orbit split, the C2 paired contrast with interval, reversal,
  direct prediction comparison, the smooth-comparator result, the anchored test and the untied boundary.
- **§1**: lead question; localization defined in words; closest prior work moved up (Singh 2026 v2, Shirodkar 2026,
  Zhang et al., Xie et al., de Varda et al., Elhage et al., Caples & Neuhaus); three contributions; no priority claims.
- **§2**: configurations described in words (C2, C1, C6 in that order); worked single-column example; fourth-power
  score; disagreement vs drift; independent unit; study status moved to the appendix ledger.
- **§3**: Proposition moved to the appendix; Lemma 2 kept; Muon example moved to the appendix; the orbit split, the
  identities W^T T + T^T W = 0 and (W+T)^T(W+T) = W^T W + T^T T, and the metric note.
- **§4**: rotated-copy results compressed (figure moved to appendix); intervention described as a list; Fig. 2
  (fresh checkpoints) and Table 1 (paired differences and functional contrast with intervals; Gram rows separated;
  rounding note); conjugation-replay result added; "every copy" verified (64/64).
- **§5 (new)**: untied joint tangent removal (protocol v6b), including the unsupported functional primary.
- **§6**: heading is a question; definitions before results; concavity example; m = 2 and m = 3 counterexamples;
  fourth-power identity; quantitative square-root bound; vacuous approximate version; v6 incremental-prediction
  test with smooth comparators (new Fig. 3); anchored-curvature intervention (protocol v6c).
- **§7**: phase reversal, high-rate breakdown (37%), width-80 stall, geometry bounds and antipodal pairs compressed
  into one Scope section; phase figure moved to the appendix.
- **§8**: claims restated with metric and schedule qualifiers; limitations updated.
- **Appendix**: protocol index as a table (v1-v6c) with deviations; exclusion rule corrected and reproduced; 720 vs 648
  explained; late-drift design corrected (fresh skew per strength; 52/48 starts); geometry wording as bounds; new
  sections on curvature algebra (proofs, sign conventions, clipping), v6/v6c design, v6b secondaries and the
  conjugation replay.
- **Figures**: new `fig_compare` (analysis/figs_rev6.py); Fig. 2c labels "reproduced"/"remainder"; Fig. 2 caption
  states the step-0 position on the log axis.
- **Bibliography**: added Shirodkar 2026 and Zhai et al. 2020 (verified on arxiv.org); Singh 2026 marked version 2.
- **Wording**: no "preregistered" or "failed" (authors' instruction); the plan's verdicts are stated as plain values
  and the C2 high cell as "not analysable under the plan's rule".

## Follow-up edits (wording and appendix length, at the author's request)
- Removed the word "asks" and rewrote every prose colon in the main text, captions and appendix. Colons remain only in mathematics, the title, the template's correspondence line and cited titles. Figure 6 panel labels no longer use colons.
- Shortened the appendix from 15 pages to 6. It now keeps the proof, a protocol summary with logged deviations, the sweep table and exclusion rule, the ReLU note, the intervention design and step attribution, geometry bounds and antipodal pairs, the curvature derivations and test designs, the untied and replay results, and a noise summary. Granular details (per-study seeds, wall times, file paths, secondary outcomes, the Study 1 and clock-exponent audits, and nine secondary figures) were removed from the paper only; all of them remain in `results/`, `plans/`, `results/REVISION_RESULTS.md`, `results/rev6_audit/AUDIT.md` and the earlier PDF in git history.
