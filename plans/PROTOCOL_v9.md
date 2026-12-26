# Protocol v9: positive control in an attention head with superposed sparse features

Status: DRAFT, written during the pilot (seeds 9600–9601). The pilot-dependent fields (learning rate, smallest
effects of interest, seed count) are filled in and the protocol is committed before any final seed (9620–9635) runs.

## Question
Revision 8's attention study (protocol v8attn) found no localization effect in attention value spaces trained on
key–value retrieval. There, value codes were dense, so no orientation of the same function was much more localized
than another. Does the effect appear in an attention head whose value space must hold sparse features in
superposition?

## Model and symmetry
`src/attn_sparse.py`: one attention head with learned key/query embeddings. Value map W_V (m×n), output map W_O
(n×m), output ReLU with bias. The loss is exactly invariant under (W_V, W_O) → (Q W_V, W_O Q^T) for Q ∈ O(m), which
is unit-tested to 1e-12. The orbit tangent is computed on the joint block Z = [W_V, W_O^T] in the Frobenius metric.

Task: L = 4 positions, 16 key tokens, n = 40 features per position, value dimension m = 20. The target is the feature
vector at the position whose key matches the query.

Configurations:
- `two`: S = 0.99, importance 0.97^i. This is two features per value coordinate, the analogue of C2.
- `dense`: S = 0.95, equal importance. This is the analogue of C6.

## Design (per seed and configuration)
- **Base.** Adam from initialization for 6k steps on an 18k-step schedule (warmup 200, cosine to 0.1).
- **Fork.** From the 6k state (weights, moments, counter), the arms adam, adam_alt, rm (matched-norm tangent removal),
  rev (reversal) and proc (finite Procrustes edit, exact function per step) run 6k → 18k on shared fresh batches.
  The exception is adam_alt, which uses an independent stream.
- **Zero.** From initialization, the arms adam, rm and proc run 0 → 18k. The adam arm carries the offline
  rotation-removed replay.

## Outcomes
- **Localization.** Ã_V is the normalized localization of the represented columns of W_V (value coordinates), with
  f(20) = 0.24582. Ã_O is the same for the rows of W_O.
- **Prediction disagreement.** ‖Y_arm − Y_adam‖_F / ‖Y_fork‖_F at 18k, on a common evaluation set of 4096 sequences
  per seed.

## Primary contrasts (unit: seed)
- **P1.** For each configuration, Adam minus proc in the change of Ã_V from 6k to 18k. One-sided paired t-test of H0
  "difference ≤ 0" with Holm correction over the two configurations. A result is supported if the Holm p < 0.05 and
  the 95% bootstrap lower bound exceeds the smallest effect of interest (SESOI). Both are reported.
- **P2.** For each configuration, the proc minus adam_alt prediction disagreement at 18k. One-sided test of H0
  "difference ≥ 0.01" (one percentage point of ‖Y_fork‖) with Holm correction over two. Supported means rejected.

## Secondary (reported, not gating)
- Adam minus rm and Adam minus rev.
- Ã_O.
- Step-0 runs: Adam versus proc at 18k.
- Weight-based patching count (mass-K90 of W_V columns) for Adam versus its rotation-removed replay.
- Losses, represented counts and attention accuracy.

## Interpretation rule (fixed in advance)
- **Effect transfers.** P1 is supported in `two`. The rev8 attention null is then attributed to dense value codes,
  and the paper states that the effect appears in attention value spaces holding sparse superposed features.
- **Effect does not transfer.** P1 is not supported in either configuration. The paper reports that the effect is
  absent in attention even with superposition, and the claims stay restricted to the tied and untied models.
- **Mixed.** Otherwise, report per configuration without a general claim.

## Exclusions
- None planned.
- A seed whose base run ends with loss above 2× the pilot's mean base loss at 6k is reported and kept in the primary
  analysis. A sensitivity analysis drops it.
