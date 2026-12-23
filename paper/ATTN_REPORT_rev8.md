# Attention-head value space: does Adam's orbit-tangent step change localization? (rev8, Stage A)

Date: 2026-12-23 (UTC). Protocol: `plans/PROTOCOL_v8attn.md`, written after the pilots and before any final seed.
Code: `src/attn.py`, `scripts/run_attn.py`, `analysis/analyze_attn.py`. Tests: `tests/test_attn.py` (14 pass).
Results: `results/attn_final/` (summary.json, per_seed_s{1,2}.csv, per_head_s{1,2}.csv, fig_attn_final.{pdf,png}),
per-seed JSON in `results/attn_final_s1/`, `results/attn_final_s2/`, symmetry checks in `results/attn_symcheck/`.
Stage B (natural text) was not attempted.

## Verdict in one paragraph
The toy-model effect does **not** transfer to the value space of attention heads in this setting. In the primary
setting (s1, 8 seeds), removing the orbit-tangent part of Adam's head-block step at matched step norm changed final
value-space localization by -1.2e-5 (95% bootstrap CI [-4.4e-5, +1.9e-5]; SESOI 0.05). The function-identical aligned
replay needed exactly as many value coordinates as Adam for 90% patching recovery in every seed (K90 difference 0, CI
[0, 0]; SESOI 1). Both primary endpoints meet the protocol's "absent at the resolution of interest" rule. Value
codes stay at the Haar (random-orientation) level of localization from initialization to the end of training in
every arm. The tangent is 0.1-1% of Adam's head-block step norm squared. The only consistent signs are 50-1000 times
below the SESOI. At the early fork in s1, removal and reversal ended slightly more localized than Adam in 8 of 8 seeds
(7e-4 and 1.5e-3). The offline replay was slightly more localized than Adam (+0.004, 7 of 8 seeds). Both point in the
direction opposite to the toy model, but the effects are negligible. Treat this as a scope boundary, not as evidence
for a reverse effect.

## Design
* **Model.** Pre-LN decoder-only transformer with a row-vector convention: 2 layers, 4 heads, d_model 64, head dim
  16 (s1) or 8 (s2), learned positions, GELU MLP (4x), untied unembedding and no dropout. Every head has separate
  W_V (d x dh), b_V and W_O (dh x d), with V = X W_V + 1 b_V^T, Z = P V and Y = Z W_O. No coordinate-wise operation
  sits between V and W_O. The model is smaller than the brief's d_model 128 / dh 32. A step at d_model 128 cost about
  65 ms per arm against about 17 ms at d_model 64, which the 5 CPU-hour budget could not afford.
* **Symmetry.** W_V -> W_V Q, b_V -> b_V Q, W_O -> Q^T W_O. The joint block is B = [W_V^T | b_V | W_O] in
  R^{dh x (2d+1)}, and the left action is B -> Q^T B (`rotate_heads(p, R)` applies B -> R B).
* **Tangent.** Omega S + S Omega = dB B^T - B dB^T with S = B B^T, T = Omega B and H = dB - T, computed in float64
  with the toy model's `skew_solve`. Convention: B + T = (I + Omega) B ~ exp(Omega) B, i.e. Q^T = exp(Omega). A unit
  test checks that exp(Omega) B leaves the logits unchanged to 1e-10, and that B + eps Omega B changes W_V W_O and
  B^T B only at O(eps^2).
* **Task.** Key-value retrieval with 6 (key, value) pairs, 32 keys, and 32 values (s1) or 64 values (s2). The target
  is the value paired with the query key. Combinations with (7k + v) mod 10 = 0 never appear in training; the test set
  queries only those. **Deviation from the brief:** the interleaved layout (k1 v1 ... k6 v6 kq) stayed on the
  "copy any in-context value" plateau for about 10k steps (`results/attn_pilot_seqlayout_abandoned/`), which the
  budget could not afford. The runs therefore use a factored input: position i carries emb[k_i] + emb[v_i], and the
  last position carries emb[k_q] + emb[null]. The task is then solved within about 300 steps by attention from the
  query position to the matching pair position in layer 0.
* **Training.** Plain Adam (0.9/0.999, eps 1e-8, no weight decay), batch 64, peak learning rate 1e-3, 200 warmup
  steps, then cosine decay to 0.1 at step 4000.
* **Forks.** Early fork: the first evaluation (every 25 steps) with validation accuracy >= 0.5 (steps 175-200 in s1,
  225 in s2). Late fork: step 1000, after the task is learned (validation accuracy 1.0, loss about 0.004).
* **Arms.** From each fork to step 4000, all paired arms see the same batches:
  * adam: continues the base stream. Its run is bit-identical to the uninterrupted run (verified on the pilot: the
    two forks' Adam endpoints agree exactly).
  * adam_ind: Adam on an independent data stream.
  * rm: H rescaled to ||dB|| per head.
  * rev: H - T, rescaled.
  * proc: B_new = R*(B + dB), with moments untouched.
  * scalv_n: one scalar second moment per head block, rescaled to the coordinatewise step norm.
  * Offline aligned replays of adam, never fed back: replayF starts at the fork, replay0 at step 0.
* **Measurements.** All at the query position, on the head's Z before W_O:
  * Localization: for each value class, the unit vector of the class-mean difference, scored as the mean over
    classes of max_j u_j^2. It is normalized by the Haar mean (Monte Carlo, 2e5 draws), so that 0 is the Haar level
    and 1 means axis-aligned.
  * Activation patching: on counterfactual pairs that change only the queried value. Coordinates are added in greedy
    order chosen on 256 calibration pairs, and recovery is evaluated on 512 held-out pairs, normalized by that model's
    full-head recovery. Outputs: K50, K90 and R1.
  * Dense controls: transported-subspace patching and a ridge probe.
  * Head selection: full-head recovery on calibration pairs >= 0.2 at the fork.
  * Minimum effect for K statistics: full-head recovery on held-out pairs >= 0.1. Every selected head met it, so
    coverage was 100%.
* **Statistics.** The model seed is the unit: 8 final seeds per setting (s1 8810-8817, s2 8820-8827), disjoint from
  the pilot seeds 8800-8803. Intervals are paired 95% percentile bootstraps over seeds (2e4 resamples), with
  one-sided t-tests, Holm correction over the two primary endpoints, and exact sign tests.

## Exact-function checks (independent of the learning results)
`results/attn_symcheck/symcheck.json` covers four models: initialization, 500 Adam steps, and two final s1 models.
Each model got 3 signed permutations and 3 Haar draws per dtype, on 512 sequences.

| dtype | Q | max rel. logit diff | max abs loss diff | max rel. error of transformed block grad | other grads |
|---|---|---|---|---|---|
| float64 | signed perm | 8.8e-16 | 6.9e-18 | 9.4e-14 | 1.9e-14 |
| float64 | Haar | 8.3e-16 | 1.0e-17 | 1.2e-13 | 1.2e-14 |
| float32 | signed perm | 4.4e-7 | 3.7e-9 | 7.9e-5 | 9.2e-6 |
| float32 | Haar | 5.2e-7 | 3.7e-9 | 5.5e-5 | 9.2e-6 |

**Precision baseline.** Evaluating the same parameters in float32 instead of float64 gives relative logit differences
of 3.7-4.3e-7 and relative block-gradient differences of up to 3.9e-4. The float32 symmetry errors are therefore at
rounding level.

**Other checks.**
* Rotating W_V without W_O changes the logits, so the test has power (unit test).
* The aligned replays have Adam's logits at the end of every fork in every final seed: maximum relative difference
  5.1e-7 (float32).
* The Procrustes arm is function-identical to the unedited proposal from the same state (unit test, 1e-10 in
  float64).

The transported-subspace K90 and the ridge probe of the replays equal Adam's in every seed, as rotation invariance
requires.

## Results (s1 is primary; all seeds are in the CSVs and plotted in fig_attn_final)
| contrast (localization at step 4000) | s1 late | s1 early | s2 late | s2 early |
|---|---|---|---|---|
| **Adam - removal (P1)** | **-1.2e-5 [-4.4e-5, 1.9e-5], 3/8 >0** | -7.4e-4 [-1.0e-3, -4.9e-4], 0/8 | 4.2e-5 [0.0, 7.8e-5], 6/8 | 4.0e-4 [-1.2e-5, 8.3e-4], 5/8 |
| Adam - reversal | -2.3e-5 [-8.6e-5, 3.8e-5] | -1.5e-3 [-2.1e-3, -9.9e-4], 0/8 | 8.5e-5 [1.4e-6, 1.6e-4] | 7.9e-4 [-4.3e-5, 1.7e-3] |
| Adam - Procrustes | -1.1e-5 [-4.3e-5, 1.9e-5] | -7.4e-4 [-1.0e-3, -4.8e-4] | 4.2e-5 [3e-7, 7.9e-5] | 4.0e-4 [-1.1e-5, 8.3e-4] |
| Adam - scalar-v | 2.6e-5 [-2.7e-5, 8.4e-5] | -9.4e-4 [-2.8e-3, 9.9e-4] | -7.7e-6 [-9.9e-5, 9.9e-5] | 2.3e-5 [-9.7e-4, 9.4e-4] |
| Adam - Adam (indep. stream) | -2.0e-6 [-2.4e-5, 1.5e-5] | -3.7e-4 [-5.2e-3, 4.2e-3] | -3.1e-5 [-7.6e-5, 1.8e-5] | -8.5e-4 [-3.2e-3, 1.4e-3] |
| replay0 - Adam | 3.9e-3 [1.9e-3, 5.9e-3], 7/8 | (same endpoint) | 6.0e-4 [-6.1e-4, 2.0e-3] | (same endpoint) |
| **K90 replay0 - Adam (P2)** | **0 [0, 0], 8/8 ties** | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| K50 replay0 - Adam | -0.38 [-0.75, -0.13] | -0.25 [-0.5, -0.06] | +0.06 [0, 0.19] | +0.06 [0, 0.19] |

Holm-adjusted p-values for the primary endpoints are 1.0 for both, and both are absent at the resolution of interest.
The same holds for all eight setting-by-fork secondary checks. In s2 the late-fork Adam - removal contrast has an
uncorrected one-sided p of 0.047, with an effect of 4e-5, about 1/1000 of the SESOI.

Other quantities:

* **Localization level.** Seed-level means over selected heads lie between -0.055 and +0.023 (normalized, 0 = Haar)
  in every arm, at both forks and at the end.
  Adam's own change from fork to end is -5e-4 [-1.6e-3, 4e-4] (s1, late) and +5e-3 [-3.6e-3, 1.3e-2] (s1, early).
* **Patching.**
  * Coordinate patching is dense. K90 is 14-15 of 16 coordinates (s1) and 7-8 of 8 (s2), the same for Adam,
    removal, reversal, Procrustes, scalar-v and both replays.
  * Single-coordinate recovery R1 (Adam) is 0.046-0.081 in s1, near 1/16 = 0.0625, and 0.12-0.16 in s2, near
    1/8 = 0.125. Both are what a code with no localization would give.
  * The transported subspace needs 9-11 of 16 (s1) and 6-7 of 8 (s2) dimensions. The head's information is
    low-dimensional only in a non-axis basis.
* **Mediation.** Retrieval is mediated by layer-0 heads: 1-3 per seed are selected, with full-head recovery 0.13-0.50
  each. Layer-1 heads have full-head recovery of about 0 at the query position. Validation and held-out-combination
  accuracy are 1.0 in every arm.
* **Function change relative to Adam at step 4000 (relative L2 of logits).**
  * Removal, reversal and Procrustes: 1e-6 to 1e-5 (late fork) and 6e-5 to 4e-4 (early fork).
  * Adam on an independent stream: 2e-3 (late) and 2e-2 to 8e-2 (early).
  * Argmax disagreement is 0 in every arm. Removing or reversing the tangent changes the function 100-1000 times less
    than resampling the data stream.
* **Rotation share** (sum||T||^2 / sum||dB||^2, Adam): 0.28-0.39% on selected s1 heads, 0.12-0.21% on s2, and at most
  1.0% on any head. Selected heads have a lower share than unselected ones.
* **Weight movement.** Relative block displacement from fork to end is 2% (late fork) and 23-46% (early fork). In the
  early fork the head blocks move substantially, yet no arm localizes.

## Cost
Single-thread CPU on a shared 4-core machine; process time, two workers.
* Final runs: s1 1.34 CPU-h (564-654 s per seed), s2 1.60 CPU-h (632-812 s per seed).
* Pilots: s1 about 0.41 CPU-h and s2 about 0.32 CPU-h.
* Abandoned interleaved pilot and planning runs: about 0.8-1.0 CPU-h, estimated from wall time because CPU time was
  not recorded for them.
* Total about 4.5-4.7 CPU-h.
* A plain Adam step costs about 15-17 ms of CPU; the tangent solve adds a few percent.

## Interpretation and limitations
* **Scope.** This tests one small architecture on one synthetic task with a factored input. Two things differ from
  the toy regime in ways that plausibly matter:
  * The loss goes to about 1e-3, so after the fit there is no persistent interference pressure of the kind that keeps
    the toy model moving.
  * There is no coordinate-wise nonlinearity downstream of Z before W_O, so nothing makes the value basis privileged
    for the function. Only Adam's coordinatewise preconditioning of W_V, b_V and W_O could.

  The s2 setting (64 value classes through head dim 8) was meant to add capacity pressure. It also solved the task to
  near-zero loss, so it did not create a persistent-loss regime. A null here does not rule out an effect in larger
  models trained far from fit, on natural text, or for many more steps.
* **Readout.** Localization is measured on class-mean difference directions at the query position. With 32 or 64
  classes in 16 or 8 dimensions, perfect axis alignment is impossible, so the metric's ceiling is below 1. No positive
  control was run (for example a deliberately axis-aligned rotation) to show how large a localization difference the
  metric would register on these models. The patching curves give an independent and equally null readout.
* **Selection.** Head selection, the threshold and the forks were fixed on pilot seeds that had already shown the
  null. The final runs bound the null; they were not used to search for a setting that produces an effect, and no such
  search was done.
* **Online and offline comparisons.**
  * The online arms (removal, reversal, Procrustes) are separate trajectories. Their function differs from Adam's by
    1e-6 to 4e-4 relative, so they are not the same function throughout, only very close.
  * The replays have exactly Adam's function and are not optimizers. They say only that, along this trajectory,
    undoing every step's rotation leaves the value orientation essentially as random as Adam's.
* **Tiny opposite-signed regularities.** In s1 at the early fork, reversal > removal > Adam in localization in 8 of 8
  seeds, and the step-0 replay ends slightly more localized than Adam (7 of 8). Here Adam's tangent appears to push
  value directions very slightly away from axes. The effects are 1e-3 and 4e-3 in normalized units, far below any
  effect of interest. They were not prespecified as directional hypotheses and should not be read as a reverse effect.

## Reproduce
```bash
python -m pytest -q tests/test_attn.py
python scripts/run_attn.py pilot 2 && python scripts/run_attn.py pilot_s2 2        # planning only
python scripts/run_attn.py final_s1 2 && python scripts/run_attn.py final_s2 2     # about 3 CPU-h
python scripts/run_attn.py symcheck
python analysis/analyze_attn.py final        # results/attn_final/ (decisions, CSVs, figure)
python analysis/analyze_attn.py final_s1; python analysis/analyze_attn.py final_s2   # per-setting logs and figures
```
