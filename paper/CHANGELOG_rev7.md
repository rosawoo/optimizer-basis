# Change log, seventh revision (2026-12-22)

Starting point: `d0bf4f0` (14 pages, main text ends on page 8). Result: 16 pages, main text still ends on page 8.
Title kept, as the authors last chose. The suggested alternative "Same Function, Different Circuits: How Adam Shapes
the Apparent Sparsity of Neural Computation" now fits the results and is an option for the authors.

## New evidence (protocol v7, `plans/PROTOCOL_v7.md`, frozen in `a5ad7fd` before the final runs)
- Ordinary training. 16 lineages per configuration (7800-7815) on one uninterrupted 18k schedule, forked at 1.5k, 3k,
  6k and 12k. Every unedited fork reproduces the uninterrupted run bit for bit (192/192,
  `results/v7_final/fork_reproduction.json`).
- P1 (6k fork, Adam minus removal, change to 18k): C2 0.766 [0.695, 0.841], C6 0.265 [0.242, 0.287],
  C1 0.029 [0.019, 0.038]. All three are supported under the protocol's rule.
- P2 (18k, K90 of the aligned replay minus Adam's): C2 7.47 [7.23, 7.70] and C6 8.10 [7.91, 8.29] are supported.
  C1 0.60 [0.48, 0.71] is not supported, because its interval lies below the 1-neuron threshold.
- Secondaries:
  - Conditions A-C: resetting the moments has no material effect; the Haar rotation adds at most 0.03.
  - Restart branch R has a smaller effect than D.
  - Removal from step 0 keeps localization at chance.
  - Prediction disagreement in D: in C2, removal is not closer to Adam than another batch stream (+2.4 pp [-0.0, 5.2]).
  - Readout on stored v4.1 runs: C2 K90 4.5 under Adam vs 9.5 for its aligned replay.
- Compute: 13.3 CPU-h for the final runs, against a 16 CPU-h cap.

## Audit fixes
- §2: f(3) example corrected from 0.61 to 1/3 + 2/(pi sqrt 3) = 0.701, so the example column scores 0.39.
- §8 (curvature):
  - The C6 gain is now stated as tested against zero, with its interval below the 0.01 threshold.
  - The text now discloses that the C2 v6c checkpoints 7710-7720 had first been evaluated at the wrong penalty scale.
- Wording: "registered" replaced by "primary" for the protocol outcomes.
- "does nothing" replaced by the random-minus-removed estimate.

## Text and structure
- Abstract rewritten around ordinary training, rotated starts and the neuron-level readout.
- §1 question and contributions rewritten.
- §2 adds neuron-level readouts and Proposition 1 (patching identity in the ideal frame, with proof).
- §3:
  - Adds the two offline replays, aligned and reversed, with the Gram and step-length identities.
  - The edit definitions moved here, with an appendix diagram.
- §4 is new (ordinary training, Fig. 2).
- §5 (rotated starts) is condensed, and its figure moved to the appendix.
- §6 is new (neuron-level readout, Table 2).
- §7 (untied model) adds the denominator sensitivity.
- §8 (curvature) is cut to three paragraphs; its figure and the idealized-frame algebra moved to Appendix G.
- §9 (scope) is condensed. The discussion and the impact statement are updated.
- References added after checking arXiv metadata: Geiger et al. 2023 (2303.02536) and Arora et al. 2026 (2601.22594).
  Arora et al. is cited from arXiv only, because the ICML proceedings page was not reachable from this environment.

## Tests
- New tests:
  - `tests/test_v7.py`, 11 tests, including the patching identity and the reversed-replay identities.
  - `tests/test_same_proxy.py`, the same-proxy penalty algebra.
- Full suite: 78 passed.

## Not done
- Sign-pattern counterfactual experiment: only its algebra was checked.
- Width sweep of the patching result.
- Hybrid SGD or scalar-Adam trajectory driven by Adam's rotational field.
- Attention or transformer transfer.
- Sparse autoencoders and distributed alignment search.
- Theorem 3 certificate.
- Spectral bound.
