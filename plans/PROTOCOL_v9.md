# Protocol v9: positive control in an attention head with superposed sparse features

Status: FROZEN 2026-12-26 (UTC), after the pilot on seeds 9600–9601 and before any final seed (9620–9635) has run.
Pilot outputs: `results/v9_pilot/` (configurations two, dense, two64; dense64 stopped after its base run, see below).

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

## Fields fixed after the pilot
- **Learning rate.** The peak rate is 0.016 for all parameters, with warmup 200 and cosine to 0.1 over 18k steps.
  - The pilot also tried 0.064, the toy-model rate.
  - At that rate the head did not learn the retrieval: attention on the queried position reached 0.73–0.80, only 7 of
    40 features were represented, and every evaluation output was exactly zero at the 6k fork and at 18k (all output
    ReLUs inactive). The prediction comparison is therefore undefined, shown as NaN in `two64.json`.
  - The 0.064 configurations are dropped. This is reported as a pilot outcome, not run on final seeds.
- **Smallest effects of interest (P1).** 0.05 in both configurations, the value used for C2 and C6 in v7 and v8.
  - It is fixed by that precedent, not by the pilot effects, which were 0.097 (two) and 0.038 (dense).
  - With SESOI 0.05 the dense configuration may be detectable but below the threshold. Both are reported.
- **Margin (P2).** 1 percentage point of ‖Y_fork‖, as in v8.
- **Seeds.** 16 final seeds, 9620–9635.
  - Pilot paired SDs of the P1 contrast were below 0.03 (two) and 0.001 (dense).
  - So 16 seeds give 95% half-widths well under 0.02, enough to place the lower bound relative to 0.05.
- **Compute.** About 1.5 CPU-hours per configuration on 4 cores.
- **Exploratory, noted before the final runs.** In the pilot's step-0 runs, removal and the finite edit ended with
  lower evaluation loss than Adam in the dense configuration (0.023–0.024 against 0.039). The final runs report the
  step-0 losses for all arms. No test of this was planned.

### Correction (2026-12-26, same day, before any final result was read)
The first frozen text said the 0.064 pilot's evaluation outputs "contained NaN values". In fact they were exactly zero,
and the NaN came from dividing by a zero output norm. The wording was corrected. No design field changed.
