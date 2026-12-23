# Protocol v8attn: the orbit-tangent intervention in attention-head value space

Written 2026-12-23 (UTC) after the pilots listed below and before any final seed was run. Internal, time-stamped
protocol in this repository; not an external registration. Code: `src/attn.py`, `scripts/run_attn.py`,
`analysis/analyze_attn.py`; tests `tests/test_attn.py` (14 tests, all passing at the time of writing).

## Question
In a small transformer whose attention heads have an exact orthogonal symmetry of the value/output block, does the
orbit-tangent part of Adam's step change how the known causal variable (the retrieved value identity) is localized
on the coordinates of a head's value space, and does an exactly function-preserving reorientation (aligned replay)
change how many value coordinates activation patching needs?

## Model, symmetry, and intervention (fixed)
Pre-LN decoder-only transformer, row-vector convention, 2 layers, 4 heads, d_model 64, learned positions, GELU MLP
(4x), untied unembedding, no dropout. Per head separate W_V (d x dh), b_V, W_O (dh x d); V = X W_V + 1 b_V^T,
Z = P V, Y = Z W_O. Symmetry W_V -> W_V Q, b_V -> b_V Q, W_O -> Q^T W_O. Joint block B = [W_V^T | b_V | W_O]
(dh x (2d+1)), left action B -> Q^T B. Tangent of Adam's proposed block increment dB: Omega S + S Omega =
dB B^T - B dB^T, S = B B^T, T = Omega B, H = dB - T (float64). All other parameters always get the ordinary Adam
update. Adam beta 0.9/0.999, eps 1e-8, no weight decay, batch 64, peak 1e-3, warmup 200, cosine to 0.1 over 4000
steps. Moments of every arm are updated from its own gradients in the fixed frame.

## Task (fixed)
Key-value retrieval, factored-input layout: 6 (key, value) pairs, position i carries emb[k_i] + emb[v_i], the last
position carries emb[k_q] + emb[null]; target = value paired with k_q; keys and values distinct within a sequence.
Combinations with (7k + v) mod 10 = 0 never occur in training; the test set queries exactly those.

Deviation from the brief, decided on planning runs only: the interleaved one-token-per-position layout
(k1 v1 ... kK vK kq) sat on the "copy any value in context" plateau (loss ~ ln K) for about 10k steps at d_model 64
(seeds 8800-8801 in `results/attn_pilot_seqlayout_abandoned/`, and four shorter planning runs), which the 5 CPU-hour
budget cannot afford across arms and seeds. d_model 64 / head dim 16 instead of 128 / 32 for the same reason
(d_model 128 cost ~65 ms per step per arm against ~17 ms).

## Settings (both fixed before final seeds)
* **s1** (primary): 32 keys, 32 values, head dim 16. Late fork at step 1000, required validation accuracy >= 0.97.
* **s2** (secondary, capacity setting chosen a priori, not from its outcome): 32 keys, 64 values, head dim 8 (more
  value classes than coordinates per head). Late fork at step 1000 (no accuracy requirement; the pilot reached 1.0).
Early fork in both: first evaluation (every 25 steps) with validation accuracy >= 0.5 (pilot: steps 175-225).

## Arms (from each fork to step 4000; the same future batches for all paired arms)
adam (continues the base stream; bit-identical to the uninterrupted run, checked on the pilot); adam_ind (independent
stream); rm (H rescaled to ||dB|| per head); rev (H - T, rescaled); proc (B_new = R*(B + dB), R* = argmin over O(dh)
of ||R(B + dB) - B||, moments untouched); scalv_n (head blocks: Adam first moment over one scalar second moment per
head, rescaled to the coordinatewise step norm). Offline aligned replays of adam (never fed back): replayF from the
fork, replay0 from step 0; each undoes every step's Procrustes rotation per head; function identity checked at the end.

## Measurements
At the query position, per head: Z (before W_O). Localization: for each value class, the unit direction of class
mean minus grand mean of Z on 4096 calibration sequences; mean over classes of max_j u_j^2, normalized
(L - h)/(1 - h) with h = Haar mean for dh (Monte Carlo, 2e5 draws). Activation patching on counterfactual pairs that
change only the queried value: base = corrupted, source = clean; recovery of mean LD = logit(v) - logit(v') relative to
the clean-corrupt gap; greedy coordinate order on 256 calibration pairs, curves on 512 held-out pairs, normalized by
the full-head recovery of that model; K50, K90, R1. Transported-subspace patching (top singular directions of
Z_clean - Z_corr on calibration pairs). Ridge probe (rotation-invariant penalty). Validation loss/accuracy, held-out
combination accuracy, logit disagreement with adam (relative L2, argmax, KL), rotation share sum||T||^2/sum||dB||^2,
proposed-step path length, block displacement.

**Head selection (fixed):** heads whose full-head recovery on the calibration pairs is >= 0.2 in the fork model.
**Minimum effect for K statistics:** full-head recovery on the evaluation pairs >= 0.1, else K is undefined and the head
is excluded from K contrasts (coverage reported).

## Primary endpoints (model seed = independent unit)
* **P1.** s1, late fork: localization at step 4000 under adam minus under rm (equal at the fork, so this is the paired
  change from fork to end), averaged over the selected heads. Smallest effect of interest (SESOI) 0.05 (as in the toy
  protocol v4/v7).
* **P2.** s1: K90 of replay0 minus K90 of adam at step 4000, averaged over selected heads with K defined in both.
  SESOI 1 coordinate.
Decision: an effect is *supported* if the one-sided paired t-test gives p < 0.05 after Holm over {P1, P2} and the 95%
bootstrap lower bound exceeds the SESOI. It is *absent at the resolution of interest* if the 95% bootstrap CI lies
inside (-SESOI, +SESOI). Otherwise inconclusive. Exact sign test and every seed reported alongside.
The same two contrasts in s2 and at the early fork are secondary (same rule, no multiplicity claim).

## Secondary (reported in full)
rev, proc, scalv_n and adam_ind contrasts; per-arm changes from the fork; function change of each arm relative to
adam compared with adam_ind; rotation share; K50, R1, K90 of transported subspaces (should be identical between adam
and its replays); probe accuracy; held-out-combination accuracy; all heads (selected or not) in `per_head.csv`.

## Pilot facts used here (seeds 8800-8801 s1, 8802-8803 s2; never reused)
Learning: validation accuracy 0.5 at step 175-225, 1.0 by step 500, loss 0.004-0.008 at step 1000. Selected heads:
1-3 per seed, all in layer 0; layer-1 heads have full-head recovery ~0. Localization of every head stays within
+-0.05 of the Haar level from initialization to step 4000 in every arm. Rotation share 0.1-1.1%. P1 pilot values
|P1| < 1e-4 (late) and < 0.005 (early); K90 15 of 16 (s1) and 7-8 of 8 (s2) for adam, replays and removal alike.
Relative logit change vs adam at 4000: rm/rev/proc <= 4e-4, adam_ind 2e-3 (late) to 0.08 (early). These pilot results
already suggest a null; the final runs are there to bound it, not to search for a different setting.
Cost: 745 CPU-s per s1 seed, 580 CPU-s per s2 seed (single thread, shared machine).

## Seeds and budget
Final: s1 seeds 8810-8817 (8), s2 seeds 8820-8827 (8). Estimated 1.7 + 1.3 CPU-h; with pilots and planning runs about
4.6 CPU-h in total. If the budget forces fewer s2 seeds, s2 is reported as exploratory with its actual n.
Command: `python scripts/run_attn.py final_s1 2 && python scripts/run_attn.py final_s2 2`, then
`python analysis/analyze_attn.py final_s1` (and `final_s2`), `python scripts/run_attn.py symcheck`.
