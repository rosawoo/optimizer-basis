# PLAN: optimizer-basis (Paper A primary, Paper B secondary)

Status: PRE-REGISTRATION. Written 2026-12-20, before any confirmatory run. Any edit to the
"Pre-registered predictions", "Primary metrics", "Primary tests" or "Go/no-go" sections after
Stage 1 starts must be logged in `plans/DEVIATIONS.md` with date and reason. The predictions
must NOT be silently changed.

Hardware: 4 CPU cores, 15 GB RAM, no GPU. Total budget ≈ 8 CPU-hours (≈ 2 wall-hours if 4
single-thread processes run in parallel). Python: `/home/user/venv/bin/python` (torch CPU, numpy,
scipy, sklearn, matplotlib, pandas).

**Disclosure.** The planner ran two contaminated micro-pilots: one seed-batch, with CPU
contention, and with different hyperparameters than below. They were for timing only. Results
are in §0. They influenced the *direction* of prediction A-P1, which is flagged there.

---

## 0. Planner micro-pilot observations (timing + sanity only, NOT evidence)

- **Timing (single thread).** n=40, m=20, B=512 ReLU autoencoder, forward+backward costs
  ≈0.32 s per model per 1k steps. Stacking models in a batch dimension (K=8..32) gives a flat
  per-model cost. With the optimizer step included, budget **0.45 s per model per 1k steps**.
  With 4 threads in one process, it is only 1.4x faster, so run **4 single-thread processes**.
  Batched SVD of 16×64×64 takes 4.3 ms per call.
- **TMS pilot.** n=40, m=20, S=0.95, I_i=0.95^i, 3k steps, K=16 seeds, 2 LRs per optimizer.
  - Final losses differed hugely: Muon ≈0.015, Adam ≈0.08, SGD-m ≈0.115. **Loss matching is
    mandatory.**
  - Weight-based metrics sat near the Haar-rotation null for all optimizers.
  - In the linear-hidden TMS, Adam's per-neuron top-feature share was 0.20–0.22, *below* the
    rotation null of 0.25–0.26, i.e. weak **anti**-alignment. SGD-m was at the null (0.208 vs
    0.202), as the theorem requires.
  - In the ReLU-hidden AE, SGD-m had *higher* per-feature max-cos than Adam (0.57–0.63 vs
    0.42–0.48; null 0.49).
  - Conclusion: the naive prediction "Adam ⇒ cleaner neurons" is far from guaranteed. The
    weight-space metric is noisy, polluted by dead units, and ignores biases. Hence the
    activation-based primary metric in §A.5.
- **Associative-memory pilot.** d=64, N=1024 Gaussian, α=1, 2k steps, B=256.
  - Tail recall (ranks > N/2) was ≈1% for every optimizer: a floor effect. The regime must be
    calibrated (Stage 0B).
  - Head recall: Muon/polar 0.99, SGD 0.98, Adam 0.89. Cost ≈10 s per 8 models per 2k steps.
- **Kaon scalar map** (Algorithm 2 of 2605.11181: X←4.1(I−XXᵀ)²X, 5 iterations, /1.175, from
  X₀=G/‖G‖_F).
  - Below σ/‖G‖_F ≈ 1e-3 the map is *linear* (×≈1000), so it **preserves the gradient's
    spectral ordering in the tail**.
  - It is chaotic in the middle of the range.
  - σ/‖G‖_F=1 maps to **0**: a rank-1-dominated gradient has its top direction annihilated.
  - NS5 (Keller coefficients) is likewise linear (×≈480) below ≈1e-3.
  - Both facts matter for tail-class experiments, which is where small singular values live.

---

# PAPER A: "Is the clean-neuron basis an optimizer artifact?"

## A.1 Research questions

- **RQ-A1 (can an optimizer create a basis?).** In architectures with *no* architecturally
  privileged hidden basis (linear-hidden TMS), do per-coordinate optimizers (Adam, Signum,
  Adafactor-lite) produce feature–neuron alignment that differs from the exact Haar-rotation
  null? In which direction: aligned (monosemantic) or anti-aligned (dense)?
- **RQ-A2 (marginal effect where the basis is privileged).** In ReLU/GELU-hidden models, where
  the nonlinearity already privileges the neuron basis, does the optimizer family change
  neuron monosemanticity *at matched loss*? Is the optimizer effect larger or smaller than the
  architecture effect (SGD-vs-null)?
- **RQ-A3 (causal attribution).** Does Adam's effect follow Adam's *coordinate system*? Test this
  with Adam in a randomly rotated parameterization (rotated on the hidden side, the input side,
  or both). Alignment that moves with R is optimizer-caused. Alignment that stays with the
  neurons is nonlinearity-caused.
- **RQ-A4 (dissociation).** Are activation kurtosis / outlier features (known Adam effects, He
  et al. 2405.19279) and ablation robustness (the Goodfire "92%" analogue) the *same*
  phenomenon as ground-truth monosemanticity, or dissociable?
- **RQ-A5 (allocation).** With heterogeneous feature *frequencies* (Zipfian), does the optimizer
  change *which* features get dedicated neurons? Per-coordinate normalization equalizes
  per-feature step sizes. This links to Paper B.

## A.2 Symmetry facts the design relies on (prove in appendix; unit-test in code)

- **Fact 1.** Let the loss be invariant under the hidden-space rotation W₁→RW₁ (and W₂→W₂Rᵀ,
  b₁→Rb₁), as in linear-hidden TMS. Let the init distribution be left-rotation invariant (iid
  Gaussian, zero biases). Then for SGD, heavy-ball SGD, and Muon (Muon(RGQ)=R·Muon(G)·Q), the law
  of W₁(t) is left-rotation invariant at every t. **Hence any neuron-alignment statistic has
  exactly its Haar-null distribution.** Per-coordinate methods (Adam, Signum, Adafactor) are not
  equivariant and can deviate.
- **Fact 2.** Adam on W₁' with W₁=RW₁', R~Haar, under the same loss and init: the law of the
  trained W₁ is again left-rotation invariant (in linear TMS). So Adam-rotH must sit on the
  null in the neuron basis. Its alignment *to the R-axes* (i.e. of W₁') must equal plain Adam's
  neuron-basis alignment.
- **Fact 3.** In ReLU/GELU-hidden models the loss is *not* rotation invariant. Here no theorem
  applies, and these are the substantive experiments.
- **Implementation consequence.** In SGD-m and Muon arms, every hidden-space vector parameter
  (b₁) must use a rotation-equivariant update: SGD-m. Using Adam on b₁ would break Fact 1. For
  the rotated arms, b₁ = R b₁' as well.

**Unit tests (must pass before Stage 1)** in `tests/test_equivariance.py`:
- (a) muon(R G Q) == R muon(G) Q to 1e-4, for NS5 and exact polar.
- (b) One SGD-m / Muon step commutes with hidden rotation.
- (c) Rotated-parameterization init has the same law: two-sample KS test on alignment
  statistics over 500 draws.
- (d) Freon c=0.5 == polar.
- (e) Kaon(G) singular values == scalar Kaon map applied to σ(G)/‖G‖_F.

## A.3 Architectures and data generators

All models are stacked K-wide (seeds × LRs in the batch dimension, per-model LR as a K×1×1
tensor) and trained with batched matmuls.

Notation: n = #features, m = #hidden units, S = sparsity (P[x_i=0]), I_i = importance.
Default importance I_i = 0.97^(i-1). Init: W ~ N(0, 1/fan_in) iid; biases 0. Fresh samples every
step (online, no dataset reuse). Batch B=512.

| ID | Model | Data / target | Configs (core in **bold**) |
|---|---|---|---|
| **L-TMS** | x̂ = ReLU(WᵀWx + b), W∈R^{m×n} (tied; Anthropic TMS) | x_i = U[0,1] w.p. 1−S else 0; target x; loss Σ_i I_i(x_i−x̂_i)² | n=40; **m=10, S=0.99**; m=10, S=0.9 |
| **R-AE** | h = σ(W₁x+b₁), x̂ = ReLU(W₂h+b₂), untied, σ=ReLU (GELU variant) | same as L-TMS | n=40; **m=10, S=0.99**; m=40, S=0.99 (no superposition pressure); m=10, S=0.9; GELU m=10, S=0.99 |
| **ABS** | h = σ(W₁x+b₁), ŷ = ReLU(W₂h+b₂) (TMS "computation in superposition") | x_i = U[−1,1] w.p. 1−S; target y_i=\|x_i\| | n=40; **m=20, S=0.99**; **m=20, S=0.9**; m=80, S=0.99 (2n neurons: no pressure); GELU m=20, S=0.99 |
| ZIPF | R-AE and ABS with per-feature activation prob q_i ∝ i^{-1}, mean density 0.05, I_i=1 | as above | R-AE m=10; ABS m=20 |
| TX (optional, Stage A4) | 1-layer transformer, d=128, 4 heads, MLP 512 GELU, no LayerNorm bias tricks | modular addition p=59, train frac 0.8, full batch | ground truth = Fourier frequencies |

L-TMS is the *mechanism probe* for RQ-A1 (the exact null is known). R-AE and ABS are the
*substantive* tests for RQ-A2/A3. ABS at m=80 and R-AE at m=40 are "no-pressure" controls: the
monosemantic solution is available and loss-optimal.

## A.4 Optimizer arms (formulas)

g = gradient. Matrices W₁, W₂ get the arm's rule. Vectors: see "biases".
Schedule for all arms: 200-step linear warmup, then cosine decay to 0.1×lr. T = 6000 steps.

| Arm | Update |
|---|---|
| SGD-m | m←0.9m+g; θ←θ−lr·m |
| Adam | m←β₁m+(1−β₁)g; v←β₂v+(1−β₂)g²; θ←θ−lr·m̂/(√v̂+ε); β=(0.9,0.999), ε=1e-8, no weight decay |
| Signum | m←0.9m+0.1g; θ←θ−lr·sign(m) |
| Adafactor-lite | factored v: row r←β₂r+(1−β₂)mean_cols(g²), col c similarly; v̂=r cᵀ/mean(r); β₁=0.9 momentum; no update clipping or relative step |
| Muon | M←0.95M+g; D=NS5(g+0.95M) (Nesterov); coefficients (3.4445, −4.7750, 2.0315), 5 iterations on X₀=D/‖D‖_F (transpose if rows>cols); θ←θ−lr·√max(1,rows/cols)·D |
| Muon-polar | same as Muon with exact UVᵀ from SVD (equivariance reference) |
| Adam-rotH | parameterize W₁=RW₁', b₁=Rb₁', W₂=W₂'Rᵀ (R~Haar m×m, fixed per run); Adam on (W₁', b₁', W₂', b₂) |
| Adam-rotIn | W₁=W₁'Q, W₂=QᵀW₂' (Q~Haar n×n, input/output feature side) (for L-TMS tied: W=W'Q) |
| Adam-rotBoth | W₁=RW₁'Q, etc. |
| Signum-rotH | as Adam-rotH with Signum |
| Adam-ε sweep | ε ∈ {1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1} (large ε → SGD-m with lr/ε) |
| Adam-β₂ | β₂ ∈ {0.9, 0.999} only if Stage 2 shows an Adam effect (β₂ small ≈ Signum) |

- **Biases.** Adam/Signum/Adafactor arms use the arm's rule on biases. SGD-m, Muon and
  Muon-polar arms use SGD-m on all vectors, with the same lr multiplier as the Stage-1 best
  SGD-m lr. This keeps hidden-space equivariance.
- **LR grids.**
  - Stage 1 (coarse, per arm × config): 9 points, log-spaced by √10, centred on the Stage-0
    optimum: Adam/Adafactor ~1e-2, Signum ~1e-3, SGD-m ~1e-1, Muon ~3e-2. For large ε, the
    centre is scaled by ε/median√v (from Stage 0).
  - Stage 2 (evaluation): the Stage-1 best lr plus both neighbours (×√10^{±1/2}, i.e. ×√3.16):
    3 lrs.

## A.5 Metrics (all computed at logged steps every 250 steps, on held-out probes)

Let h_j(x) be hidden unit j's post-activation. For L-TMS, "hidden unit" = coordinate j of Wx
(linear), and responses use |·|.

1. **Response matrix.** For feature i and probe amplitude c ∈ {0.5} (R-AE/L-TMS) or
   c ∈ {+0.5, −0.5} (ABS; take the max over signs):
   r_ji = |h_j(c·e_i) − h_j(0)|.
2. **Neuron monosemanticity (PRIMARY, A-M1).** MS_j = max_i r_ji / Σ_i r_ji ∈ [1/n, 1].
   Average over *alive* neurons (Σ_i r_ji > 1e-3·max_j Σ_i r_ji and active on ≥0.1% of 4096
   data samples). Report the dead fraction separately.
3. **Feature localization (PRIMARY for L-TMS, A-M2).** FL_i = max_j W_{ji}² / Σ_j W_{ji}²
   (squared max-cos of feature i's embedding to a neuron axis). Average over represented
   features (‖W_{:,i}‖ > 0.5·max_i ‖W_{:,i}‖).
4. **Exact Haar null.** For each trained model, draw 64 R~Haar, compute FL and weight-MS on
   R·W₁, and average. Normalized alignment: Ã = (A − A_null)/(1 − A_null). 0 = null, 1 =
   perfectly axis-aligned, <0 = anti-aligned (dense).
5. **One-job fraction (A-M3).** Fraction of alive neurons with MS_j ≥ 0.9.
6. **Dedicated-neuron allocation (ZIPF only, A-M4).** Feature i is *owned* if ∃j: MS_j≥0.9 and
   argmax_i r_ji = i. Fit a logistic curve of P(owned) vs log q_i and report its midpoint
   frequency.
7. **Kurtosis (A-M5).**
   (a) Excess kurtosis of h(x) across the m units, averaged over 4096 data samples (He et al.
   style).
   (b) Per-unit kurtosis over samples, averaged over units.
8. **Ablation robustness (A-M6).** Per sample, zero the smallest-|h_j| p% of units, p ∈ {50, 80,
   92}. ΔL/L on 4096 samples. For L-TMS also compute this in a Haar-rotated basis (a
   function-preserving rotation exists there).
9. **R-basis alignment (rotated arms only).** The same metrics computed on W₁'=RᵀW₁ (Adam's
   coordinate frame).
10. Loss: final population loss (8192 fresh samples). **EMA-loss crossing time** for each target
    L*.

## A.6 Loss matching and analysis protocol

- **Seeds.**
  - *Tuning seeds* {0,1}: Stage 1 only.
  - *Evaluation seeds* {100..105}: 6 fresh seeds, Stage 2.
  - A seed fixes the init draw, the data stream and R/Q. The same seed is shared across arms, so
    comparisons are paired.
- **Matched-loss readout (primary).**
  - Per config, L* = 1.10 × max over {SGD-m, Adam, Muon} of their median Stage-1 best final
    loss: the loosest target that all three main arms reach.
  - Metrics are read at the first logged step where EMA(train loss, 0.98) ≤ L*.
  - Runs that never reach L* are excluded, and the exclusion count is reported. If an arm misses
    L* on more than half its evaluation runs, its matched-loss comparison is reported as "not
    attainable".
- **Secondary readouts.** (i) Final (fixed-budget) metrics. (ii) The frontier: all Stage-1+2 runs
  in an (log final loss, Ã) scatter, with an ANCOVA Ã ~ arm + log loss.
- **Primary tests.** Holm-corrected across the family listed in A.7 marked [PRIMARY]. Paired
  difference over 6 eval seeds × 3 LRs (pool LRs that reach L*). Use a paired bootstrap 95% CI
  (10k resamples, seed-level clusters) and a Wilcoxon signed-rank test. An "effect" requires
  Holm-p<0.05 AND |ΔÃ| ≥ 0.05 (minimum effect of interest).

## A.7 Pre-registered predictions (Paper A)

Probabilities are the planner's credences. "Null" = within the CI of the Haar null / of each
other.

| ID | Prediction | Credence |
|---|---|---|
| A-P0 (sanity, must hold) | L-TMS: SGD-m, Muon, Muon-polar, Adam-rotH have Ã_FL indistinguishable from 0 (95% CI ∋ 0, \|Ã\|<0.02). Adam-rotH's R-basis Ã equals Adam's neuron-basis Ã (CIs overlap). | 0.97 (failure ⇒ bug) |
| A-P1 [PRIMARY] | L-TMS: Adam and Signum deviate from the null (\|Ã_FL\| ≥ 0.05). | 0.70 |
| A-P1-dir | …and the deviation is **negative** (dense, anti-aligned hidden codes; the sign-like update pushes towards hypercube diagonals). *Direction influenced by the contaminated pilot.* | 0.60 |
| A-P2 [PRIMARY] | R-AE and ABS core configs at matched loss: \|Ã_MS(Adam) − Ã_MS(SGD-m)\| is **smaller** than the architecture effect Ã_MS(SGD-m) − 0, i.e. the nonlinearity dominates. | 0.70 |
| A-P3 [PRIMARY] | R-AE/ABS: if Adam ≠ SGD-m (A-P2 effect present), Adam-rotH moves ≥50% of the way from Adam to SGD-m. Adam-rotIn does *not* (the input-side basis is the feature basis, so rotating it removes Adam's per-feature step equalization rather than the neuron preference). | 0.55 |
| A-P4 [PRIMARY] | Kurtosis (A-M5a) Adam > SGD-m in R-AE/ABS at matched loss (replicates He et al. in toys). Muon ≤ SGD-m. | 0.75 |
| A-P5 | Dissociation: across all runs in a config, Spearman ρ(kurtosis, MS) < 0.3 while ρ(kurtosis, ablation-robustness@92%) > 0.5. Heavy tails ≠ monosemanticity. | 0.50 |
| A-P6 | ε dose-response: as ε→1, every Adam metric converges monotonically (Spearman over ε, \|ρ\|≥0.8) to the SGD-m value. | 0.80 |
| A-P7 | Muon ≈ SGD-m on Ã_MS (within ±0.05) in R-AE/ABS. Muon reaches lower loss at equal steps. | 0.60 |
| A-P8 | ZIPF: Adam's ownership midpoint frequency is lower than SGD-m's, i.e. Adam gives dedicated neurons to rarer features (by ≥2×). | 0.55 |
| A-P9 | "No-pressure" controls (R-AE m=40, ABS m=80): all optimizers reach high one-job fraction (≥0.7); optimizer differences < 0.05. | 0.65 |

**What is publishable under each outcome:**
- **Positive** (A-P1 and A-P3 hold): "per-coordinate optimizers create or shape the neuron basis,
  and the rotated control proves causality".
- **A-P2 holds with A-P4/A-P5**: "the nonlinearity, not Adam, makes neurons clean. Adam's
  heavy-tailed activations are a separate phenomenon". This corrects folk wisdom from the
  LessWrong post and OSP.
- **Either way**, the L-TMS result is a clean, theorem-backed demonstration of whether an
  optimizer can create a privileged basis from nothing.

## A.8 Controls (summary)
- Exact Haar null (A.5-4).
- Rotated-parameterization arms (H / In / Both, Adam and Signum).
- ε dose-response.
- Matched-loss readout plus the frontier.
- Tuned LR per arm, with separate tuning and evaluation seeds.
- No-pressure configs.
- The linear-hidden theorem as a built-in positive control for the pipeline.
- Paired seeds.
- Dead-unit accounting.
- GELU variant.
- A second horizon: metrics also reported at T/3 = 2000 steps.

## A.9 Optional Stage A4: tiny transformer (external validity)
- **Model and task.** TX config, arms {AdamW (wd=0.1), SGD-m (wd), Muon (hidden matrices) + AdamW
  (embed/unembed), Adam-rotH on the MLP (W_in=RW', W_out=W'Rᵀ)}.
- **Training.** 3 LRs × 4 seeds. Run until train acc=1 and test acc ≥0.95, or 5k steps.
- **Metrics.**
  - Per-MLP-neuron frequency selectivity: FVE of the neuron's activation (over all (a,b)) by
    the 2D Fourier components of its top key frequency (Nanda et al.).
  - Fraction of neurons with FVE ≥0.85.
  - Kurtosis.
  - Ablation@92%.
- **Gating.** Run only if Stage 2 finds any optimizer effect, or if the A-P2/A-P4 dissociation
  framing needs external validity, and if budget remains.

---

# PAPER B: "Spectrum or step size? Dissecting Muon's tail-memory advantage"

## B.1 Research questions
- **RQ-B1.** In Zipfian associative memory, is Muon's tail-class advantage (2509.26030,
  2602.05725) due to the *shape* of the update spectrum or to the *step-size/normalization*
  (2605.11181 "Kaon")?
- **RQ-B2.** Do spectrum manipulations that leave average loss unchanged (Kaon-chaos, Kaon-iid,
  Freon-c) still change tail recall? Is "Kaon is right on average loss, isotropy is right on the
  tail" true?
- **RQ-B3.** Does Newton–Schulz's finite-iteration linear regime (σ/‖G‖_F < 1e-3 is *not*
  orthogonalized) cost tail recall relative to exact polar at high α / large N?
- **RQ-B4 (mechanism).** Does a single per-class "update balance" statistic predict tail recall
  across all optimizers?

## B.2 Task / data generator
- **Classes and frequencies.** Classes i=1..N, frequencies π_i ∝ i^{−α}. Input embeddings
  e_i = E_in[i] and output embeddings u_i = E_out[i] in R^d are fixed (not trained).
- **Model.** Logits z = E_out W e_i ∈ R^N, W∈R^{d×d}, init W=0. Cross-entropy loss. Batch
  B=256 iid from π, online. T steps (default 4000; calibrated in Stage 0B so that the best arm's
  tail recall at T is in [0.2, 0.8]).
- **Regimes.**
  - **ORTH** (analytic): N=d, E_in and E_out independent Haar-orthogonal.
  - **GAUSS** (main): E_in, E_out iid N(0, 1/d), N ∈ {4d, 16d}, so correlated and overloaded.
- **Grid.** d=64. α ∈ {0.5, 1.0, 1.5} for GAUSS N=4d and N=16d; ORTH at α=1. Replication: d=128,
  N=4d, α=1. 8 configs total.
- A seed fixes the embeddings and the sample stream. Seeds are shared across arms (paired).

## B.3 Optimizer arms (all act on the single matrix W; no other params)
M = momentum buffer, M←βM+G (β=0.95 for spectral arms, 0.9 for SGD/Signum). Spectral maps act on
the Nesterov combination N=G+βM. Write N = U diag(σ) Vᵀ and r = d. **All spectral-shape arms are
normalized to ‖D‖_F = √r**, so lr means the same Frobenius step for every shape; only the shape
differs.

| Arm | D (update = −lr·D) | Role |
|---|---|---|
| SGD | M (heavy ball 0.9) | baseline |
| NormSGD | √r·N/‖N‖_F | **SGD spectrum at Muon's step norm** (pure step-size control) |
| Adam | m̂/(√v̂+1e-8), β=(0.9,0.999) | baseline |
| Adam@MuonNorm | √r·Δ_Adam/‖Δ_Adam‖_F | Adam direction, Muon norm |
| Signum | sign(M) | per-coordinate |
| Muon-NS5 | NS5(N) (Keller coeffs, 5 iterations) | practical Muon |
| Polar | U Vᵀ (exact SVD) | ideal isotropic spectrum |
| Muon@AdamNorm | U Vᵀ · ‖Δ_Adam‖_F/√r, with Δ_Adam from a shadow Adam state fed the same G | Muon direction, Adam norm |
| Kaon-chaos | Algorithm 2 of 2605.11181 verbatim: X₀=N/‖N‖_F; 5× {A=XXᵀ; X←4.1(I−A)²X}; D=X/1.175, then Frobenius-normalized | faithful Kaon |
| Kaon-iid | U diag(s) Vᵀ, s_k ~ U(0,1) iid, fresh every step (Thm 2.5 / App. H version) | random spectrum, no NS artefacts |
| Freon-c | U diag(σ^{1−2c}) Vᵀ for c ∈ {0.25, 0.75, 1.0}. Floor σ_k ≥ 1e-4·σ_1 for c>0.5. c=0 is SGD-shape and c=0.5 is Polar. c∈[0,½] is Schatten-p steepest descent with p=1+1/(1−2c) (c=0.25 → p=3). c>½ is outside any norm (2605.11181 Thm 2.1). c=1.0 = **inverted spectrum** | spectrum dose-response |

That is 13 arms: SGD, NormSGD, Adam, Adam@MuonNorm, Signum, Muon-NS5, Polar, Muon@AdamNorm,
Kaon-chaos, Kaon-iid, and Freon c ∈ {0.25, 0.75, 1.0}. Schedule: constant lr
with 100-step warmup (keeps time-to-tail interpretable). Variant with cosine decay only if
budget remains.

**LR grid.**
- Stage 0B: coarse 12 points spanning 1e-5..3e0 by factor √10, 1 seed, on GAUSS N=4d α=1, for
  all arms.
- Stage 1B (per config × arm): 6 points by factor 2 around the Stage-0B optimum, tuning seeds
  {0,1}.
- **Selection criterion, decided now:**
  - PRIMARY = best *tail recall at T* (each arm's best shot at the tail).
  - SECONDARY = best population loss at T. Both selections are reported.
- Stage 2B: the selected lr(s) × evaluation seeds {100..104} (5 seeds).

## B.4 Metrics
- **Per-class accuracy.** a_i = 1[argmax_k z_k(e_i) = i] at T and at every logged step (every
  100 steps).
- **Tail recall TR (PRIMARY, B-M1).** Unweighted mean a_i over ranks i > N/2.
- **Head recall.** Ranks ≤ N/10.
- **Band recall.** 8 log-spaced frequency bands. This is the Figure-1 x-axis.
- **Population loss.** L_π = Σ π_i ℓ_i. Also uniform loss L_u = mean ℓ_i.
- **Time-to-tail.** τ₅₀ = first step at which TR ≥ 0.5 (censored at T).
- **Gini** of per-class error.
- **Update balance slope β_upd (mechanism, B-M2).**
  - Per-class effective step b_i(t) = u_iᵀ D_t e_i (signed progress on the class-i logit
    direction), averaged over steps in [T/10, T/2].
  - β_upd = OLS slope of log|b̄_i| on log π_i.
  - 0 means balanced; ≈1 means SGD-like (∝ frequency).
- **Kaon-paper quantities.** Alignment cos(D_t, ∇L_π) and step norm ‖lr·D_t‖_F, logged every
  100 steps (lets us test their "step-size optimality" account directly).
- **Spectrum diagnostics.** Fraction of singular values of N_t with σ/‖N‖_F < 1e-3 (the NS/Kaon
  linear regime).

## B.5 Pre-registered predictions (Paper B)

| ID | Prediction | Credence |
|---|---|---|
| B-P0 (sanity) | ORTH: β_upd(Polar) ∈ [−0.1, 0.1] and β_upd(SGD) ∈ [0.8, 1.2]. Polar TR > SGD TR. | 0.95 |
| B-P1 [PRIMARY] | Replication: GAUSS α=1, N=4d: TR(Muon-NS5) − TR(Adam) ≥ 0.10 and TR(Muon) − TR(SGD) ≥ 0.10 at tuned lr. | 0.75 |
| B-P2 [PRIMARY] | "Kaon is right on average": L_π at loss-tuned lr is within 5% (relative) across {Muon-NS5, Polar, Kaon-iid, Kaon-chaos, Freon 0.25/0.75}. | 0.60 |
| B-P3 [PRIMARY] | Step size alone does not buy the tail: TR(NormSGD) ≤ 0.5·TR(Polar), or ≥0.15 absolute below it. | 0.80 |
| B-P4 [PRIMARY] | Direction > magnitude: Muon@AdamNorm keeps ≥70% of the Polar−Adam TR gap. Adam@MuonNorm recovers ≤30% of it. | 0.65 |
| B-P5 | Kaon-iid TR within 0.05 of Polar (random but decoupled-from-gradient spectra balance classes *in expectation*). | 0.60 |
| B-P6 | Freon dose-response: TR increases monotonically from c=0 to c=0.5. c=1.0 (inverted) has TR ≥ Polar but worse head recall and L_π (by ≥5%). | 0.55 |
| B-P7 | Finite-iteration effect: at α=1.5, N=16d, TR(Polar) − TR(Muon-NS5) ≥ 0.05 and TR(Kaon-iid) − TR(Kaon-chaos) ≥ 0.05. Both gaps are ≈0 at α=0.5. | 0.50 |
| B-P8 | Adam's tail deficit vs Polar is larger in GAUSS than in ORTH (2509.26030's embedding dependence). | 0.70 |
| B-P9 (mechanism) | Across all arms × configs at tuned lr, Spearman ρ(β_upd, TR) ≤ −0.8. | 0.65 |

**Reconciliation outcome** (B-P2 and B-P3 and B-P5 all hold): the claim becomes "what matters
for the tail is *decoupling* the update spectrum from gradient magnitudes, not isotropy per se
and not the step norm". This refines both 2509.26030 and 2605.11181. The other outcomes are also
reportable (see the TOP5 notes).

**Analytic appendix.** For ORTH with W=0 init and the early-time linearization, derive the
per-class logit growth under each spectral map. This is where the critic says the result is
near-analytic, so present it as a derivation; GAUSS is the experiment.

---

# STAGED RUN ORDER, GO/NO-GO, COMPUTE

Cost model: 0.45 s per model per 1k steps for TMS-size models, single thread. Associative
memory with d=64, N≤1024: ≈0.6 s/model/1k steps incl. SVD (verify in Stage 0). Run 4
single-thread worker processes. "CPU-h" = core-hours.

### Stage 0: smoke + pilot (≤10 min wall, ≈0.3 CPU-h)
- **0-pre.** Implement `src/optim.py`, `src/tms.py`, `src/assoc.py`, `src/metrics.py`. The unit
  tests in A.2 must pass.
- **0A.** L-TMS (m=10, S=0.99) and R-AE (m=10, S=0.99).
  - Arms {SGD-m, Adam, Signum, Muon, Adam-rotH}, 5 lrs (×√10 spacing), K=4 seeds stacked,
    3000 steps.
  - ≈200 model-runs ≈ 270 CPU-s.
- **0B.** GAUSS d=64, α=1, N ∈ {4d, 16d}.
  - Arms {SGD, Adam, Muon-NS5, Polar, Kaon-chaos}, 6 lrs, 2 seeds, 4000 steps.
  - ≈120 runs ≈ 290 CPU-s.
- **Go/no-go A:**
  - **G-A0.** A-P0 sanity holds on L-TMS for SGD-m/Muon/Adam-rotH (|Ã|<0.03 with 4 seeds). FAIL
    ⇒ bug; fix before anything else.
  - **G-A1 (is there any optimizer effect at all?).** |Ã(Adam) − Ã(SGD-m)| ≥ 0.05 on *either*
    L-TMS (FL) or R-AE (MS), *or* kurtosis(Adam)/kurtosis(SGD-m) ≥ 2 on R-AE.
  - **If none of the three: PIVOT-A.** Re-centre Paper A on RQ-A5: run ZIPF first, as the
    "optimizer decides *which* features get neurons" paper, plus the TX Fourier-selectivity
    study. Reframe as "Neuron cleanliness is robust to the optimizer: a controlled null", with
    the theorem-backed L-TMS and the rotated controls as the core. Report at MechInterp/SciDL as
    a negative result.
  - **G-A2.** At least 2 of the 3 main arms reach a common L* within 3000 steps on R-AE. If not,
    increase T to 10k for R-AE only (+50% Stage-2 cost).
- **Go/no-go B:**
  - **G-B1 (base effect reproduces).** TR(Muon or Polar) − TR(Adam) ≥ 0.10 on at least one N.
  - **G-B2 (no floor/ceiling).** Best-arm TR at T ∈ [0.2, 0.8]. If below, lower N/d or raise T
    (×2). If above, raise N/d.
  - **If G-B1 fails after one recalibration: PIVOT-B.** Drop the "spectrum vs step-size"
    framing. Run a 1-hidden-layer factorized memory W=W₂W₁ (h=2d) as the last attempt. If that
    also fails, kill Paper B and reassign its budget to Paper A Stage A4.

### Stage 1: LR calibration (≈1.5 CPU-h)
- **1A.** Core configs (L-TMS m10 S.99, R-AE m10 S.99, ABS m20 S.99, ABS m20 S.9).
  - 10 arms {SGD-m, Adam, Signum, Adafactor-lite, Muon, Muon-polar, Adam-rotH, Adam-rotIn,
    Adam-rotBoth, Signum-rotH} × 9 lrs × 2 tuning seeds × 6000 steps.
  - 720 runs ≈ 1950 CPU-s ≈ 0.55 CPU-h.
- **1A'.** Non-core configs (6), with 4 arms {SGD-m, Adam, Muon, Adam-rotH} × 7 lrs × 2 seeds.
  - 336 runs ≈ 0.25 CPU-h.
- **1B.** 8 configs × 13 arms × 6 lrs × 2 seeds × 4000 steps.
  - 1248 runs ≈ 3000 CPU-s ≈ 0.8 CPU-h. The d=128 config costs ≈3×; included.
- **Output.** `results/stage1_best_lr.json`, plus fixed L* per config, written **before** Stage 2
  is launched.

### Stage 2: confirmatory runs (≈2.6 CPU-h)
- **2A core.** 10 arms × 3 lrs × 6 eval seeds × 4 configs: 720 runs ≈ 0.55 CPU-h.
- **2A ε sweep.** On L-TMS core and R-AE core: 7 ε × 5 lrs. Tune on seeds {0,1}, evaluate the
  best ±1 lr on 6 eval seeds: ≈ 7×2×(10+18) = 392 runs ≈ 0.3 CPU-h.
- **2A non-core.** 4 arms × 3 lrs × 6 seeds × 6 configs: 432 runs ≈ 0.33 CPU-h.
- **2A ZIPF.** 2 configs × 4 arms × 3 lrs × 6 seeds: 144 runs ≈ 0.1 CPU-h.
- **2B.** 8 configs × 13 arms × (best-tail lr and best-loss lr) × 5 eval seeds: ≤1040 runs ≈
  0.7 CPU-h.
- **Analysis scripts.** These produce every pre-registered test in one pass:
  `analysis/prereg_A.py`, `analysis/prereg_B.py`. Each writes `results/PREREG_RESULTS.md`, with
  each prediction marked CONFIRMED / REFUTED / INCONCLUSIVE.

### Stage 3: robustness and extensions (≤1.5 CPU-h, gated)
- **3A.** If an Adam effect exists: Adam-β₂ ∈ {0.9, 0.95}, batch size {128, 2048}, init scale
  ×{0.3, 3} on the R-AE core. 3 arms × 6 seeds each: ≈0.3 CPU-h.
- **3A4.** TX transformer (A.9): ≈1.0 CPU-h.
- **3B.** Cosine-schedule variant of 2B on 2 configs; a 1-hidden-layer factorized memory: ≈0.3
  CPU-h.

**Total planned:** 0.3 + 1.6 + 2.0 + ≤1.5 ≈ 5.4 CPU-h, leaving ≈2.6 CPU-h reserve for reruns and
bug fixes. Hard stop rule: if cumulative use exceeds 7 CPU-h, run nothing beyond what is
needed to complete the PRIMARY tests.

---

# PLANNED FIGURES

**Paper A**
- **Figure 1** (three panels: L-TMS | R-AE | ABS, core configs).
  - x = final population loss (log), y = normalized neuron alignment Ã (FL for L-TMS, MS
    otherwise).
  - One point per run (all Stage-1/2 lrs × seeds). Colour = arm. Filled = standard
    parameterization, hollow = rotated (rotH).
  - Dashed horizontal line at the Haar null (0). Vertical dotted line at L*.
  - Inset: a box plot of the matched-loss Ã per arm.
  - The intended reading: where Adam sits relative to the null and to SGD/Muon, and whether
    hollow Adam collapses onto SGD.
- **Figure 2.** ε dose-response: x = ε (log), left y = Ã, right y = kurtosis. SGD-m and Adam-1e-8
  levels are shown as bands.
- **Figure 3.** Dissociation: kurtosis vs MS and kurtosis vs ablation-ΔL@92%, all runs, coloured
  by arm.
- **Figure 4.** Example response matrices r_ji (neurons × features, sorted) for SGD-m / Adam /
  Adam-rotH / Muon at matched loss.
- **Figure 5** (ZIPF). P(feature owned) vs feature frequency, per arm.

**Paper B**
- **Figure 1** (two panels, shared legend, GAUSS d=64 N=16d α=1).
  - Left: population loss L_π vs step at loss-tuned lr. The prediction is that the spectral arms
    overlap.
  - Right: recall vs frequency band at T, at tail-tuned lr. Arms: SGD, NormSGD, Adam,
    Muon-NS5, Polar, Kaon-chaos, Kaon-iid, Freon-1.0, Muon@AdamNorm.
- **Figure 2.** Freon-c dose-response: TR and L_π vs c ∈ {0, .25, .5, .75, 1}. Horizontal markers
  for Kaon-iid, Kaon-chaos, NormSGD, Muon@AdamNorm, Adam@MuonNorm.
- **Figure 3.** Heatmaps over (α, N/d): TR(Polar) − TR(Adam), TR(Polar) − TR(Muon-NS5),
  TR(Kaon-iid) − TR(Kaon-chaos).
- **Figure 4.** Mechanism: β_upd vs TR, all arms × configs. ORTH analytic prediction overlaid.

---

# THREATS TO VALIDITY (and mitigations)

1. **LR / hyperparameter unfairness.** Wide per-arm grids. Separate tuning and evaluation seeds
   to avoid the winner's curse. Report the full lr-sensitivity curves. Matched-loss readout.
   Two selection criteria in B.
2. **Loss confound.** Better optimizers reach different solutions simply by being further
   along. Mitigations: the matched-loss readout, the frontier, ANCOVA, and the second horizon.
3. **Metric degrees of freedom.** Primary metrics fixed above. The exact Haar null normalizes
   for m. Dead-neuron and represented-feature filters are fixed in advance. Every metric is
   reported for every run, with no selective reporting.
4. **Dead ReLUs / bias handling.** These differ across optimizers, and Adam on biases can break
   equivariance. Mitigations: biases use SGD-m in the equivariant arms, the dead fraction is
   reported, and a sensitivity analysis uses a "leaky" alive threshold.
5. **Init dependence.** The scale ×{0.3, 3} check in Stage 3. Fact 1 requires an isotropic init;
   a non-Gaussian init (e.g. uniform) would break the null, so Gaussian is mandatory.
6. **Adam ε relative to gradient scale.** Report median √v̂ so ε is interpretable. The ε sweep
   is anchored to it.
7. **Muon on non-square, tiny matrices.** m×n with m=10 has rank ≤10. NS5 is accurate there,
   but the Muon-polar arm guards against NS artefacts.
8. **Kaon fidelity.** There is no public code. We implement Algorithm 2 verbatim (λ=4.1, 5
   iterations, /1.175) *and* the iid-SVD variant used in their App. H. Their GPT-2 runs use a
   per-optimizer lr multiplier ρ; we tune lr instead, which is equivalent. The chaotic map
   annihilates σ/‖G‖_F=1 and is linear for σ/‖G‖_F<1e-3; we report spectrum diagnostics so
   readers see which regime applies.
9. **Inverted spectrum numerics.** σ^{−1} explodes for tiny σ. The floor 1e-4·σ₁ is fixed in
   advance, plus a float64 check on one config.
10. **External validity.** Toy linear memories and TMS are far from LLMs. Claims are scoped to
    "mechanism in controlled settings". TX is the external-validity hedge for A; d=128 is the
    hedge for B.
11. **Multiple comparisons.** Holm correction within each paper's PRIMARY family. Everything
    else is labelled exploratory.
12. **Pilot contamination.** The planner's micro-pilot was seen before pre-registration (§0). It
    affected A-P1-dir; this is disclosed.
13. **Scoop risk.** Re-run the novelty search (arXiv listing/WebSearch: "optimizer
    monosemanticity toy", "Kaon tail", "spectral optimizer Zipf") before writing up.
14. **Seed-level non-independence.** Models stacked in one batch share the RNG stream but have
    separate seeds per slot. Data streams are generated per slot from seed-specific
    generators, so slots are independent; pairing across arms is by seed.

---

# Repo layout (to be created by implementers)
```
src/optim.py        # all arms incl. rotated wrappers, Kaon, Freon, norm-matched variants
src/tms.py          # L-TMS, R-AE, ABS, ZIPF generators + stacked models
src/assoc.py        # ORTH/GAUSS associative memory
src/metrics.py      # MS, FL, Haar null, kurtosis, ablation, band recall, beta_upd
src/tx.py           # optional transformer
tests/test_equivariance.py
scripts/stage{0,1,2,3}_{A,B}.py   # each writes results/<stage>/*.jsonl (one line per run)
analysis/prereg_{A,B}.py, analysis/figs.py
plans/PLAN.md (this), plans/DEVIATIONS.md
```
Every run logs: config, arm, lr, seed, steps, metrics-at-logged-steps, wall time, git hash.

---

# REVISED PRE-REGISTRATION (binding; supersedes A.4–A.7, B.3–B.5 and the Stage plan above)

Written 2026-12-20 by the implementer **before any confirmatory run**. It adopts
`plans/CRITIQUE.md` (primary claims, metric changes, pruned arms, the minimal decisive
experiment set A1, A2, B1). The only things seen before writing this section: the planner
pilots (§0), the critic's pilots c1–c4 (CRITIQUE §1), and timing/smoke runs of the new code
(≤500 steps, used for timing only; their metric values are not used). Predictions below
are frozen. Anything changed later goes in `plans/DEVIATIONS.md`.

Compute: ≤2 single-thread workers, hard cap ≈5 CPU-h. Measured cost: ≈0.3 s per TMS model
per 1k steps, ≈0.6 s per associative-memory model per 1k steps.

## Common protocol

**Seeds.**
- Tuning seeds: 0–7 (A1 core), 0–3 (A1 robustness and A2), 0–1 (B1).
- Evaluation seeds: 100–131 (A1 core), 100–115 (A1 robustness and A2), 100–107 (B1).
- Tuning seeds are used only for lr / T selection. Every test uses evaluation seeds only.
- A seed fixes the init (and the Haar R of rotated arms) or the embeddings (B).
- The data stream is shared across arms slot-by-slot, so comparisons are paired by seed.

**Statistics.**
- 95% CIs come from a percentile bootstrap over evaluation seeds (10k resamples). For paired
  contrasts we resample seeds jointly.
- Equivalence uses TOST, implemented as a 90% bootstrap CI inside ±margin.
- One-sided p-values for the Holm family come from a paired bootstrap (fraction of resamples on
  the wrong side of 0, ×1). Holm is applied within each paper's PRIMARY family.

**LR selection.** Each arm and config has its own tuning grid. The selected lr ("tuned lr") is
argmin of the median final probe loss over tuning seeds. (B1 uses two selections; see below.)
Runs that diverge (NaN) count as loss=+inf.

## A1 — Linear-hidden tied TMS (theorem-backed; PRIMARY for Paper A)

**Model.**
- x̂ = ReLU(WᵀWx + b), with n=40, m=10, S=0.99 and I_i = 0.97^(i−1).
- x_i ~ U[0,1] with prob. 1−S. B=512, T=6000.
- Schedule: 200-step warmup, then cosine decay to 0.1×.
- Init: W ~ N(0, 1/n), b = 0.

**Arms.**
- SGD-m (0.9).
- Adam (0.9, 0.999, ε=1e-8).
- Adam-rotH (W = R W', R ~ Haar fixed per seed; Adam on W' and b).
- Muon-polar (Nesterov 0.95, exact UVᵀ; b by SGD-m with lr_b = 0.3).
- Signum (m ← 0.9m + 0.1g; step lr·sign(m)).

**Tuning grids** (7 points, factor 2):

| arm | tuning lr grid |
|---|---|
| SGD-m | 0.05 … 3.2 |
| Adam, Adam-rotH | 5e-4 … 3.2e-2 |
| Signum | 2.5e-4 … 1.6e-2 |
| Muon-polar | 2.5e-3 … 0.16 |

**Evaluation.** Tuned lr × {¼, ½, 1, 2, 4} (5 lrs) × 32 eval seeds.

**Metric.**
- Ã_FL = (FL − FL₀)/(1 − FL₀), where FL is the mean over represented features of
  max_j W_ji²/Σ_j W_ji².
- FL₀ is the per-model exact Haar null, computed from 64 rotations.
- For Adam-rotH, Ã_R is the same statistic on W' (Adam's own frame).
- Logged every 250 steps.

**Readout.**
- PRIMARY: final step (t=6000) at the tuned lr.
- Secondary: matched loss. L* = 1.1 × the max over arms of the median tuning final loss; read
  at the first logged step with probe loss ≤ L*.

**ε sweep.**
- Adam with ε ∈ {1e-8, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1}.
- ν = median over W-entries of √v̂ at t=2000 for Adam at its tuned lr, on tuning seeds 0–3.
- lr grid for ε: lr*_Adam · max(1, ε/ν) · {¼, ½, 1, 2, 4}. Tune on seeds 0–7, then evaluate
  the tuned lr on 32 eval seeds.

**Robustness configs.**
- (n=40, m=20, S=.99), (n=40, m=10, S=.9), (n=80, m=20, S=.99).
- Arms: SGD-m, Adam, Adam-rotH, Muon-polar.
- Tuning: core-tuned lr × {¼, ½, 1, 2, 4} on seeds 0–3.
- Evaluation: tuned lr × {½, 1, 2} on 16 eval seeds.

**Predictions (A1).**

| ID | Prediction | Decision rule | Credence |
|---|---|---|---|
| A-P0 (sanity) | Ã(SGD-m), Ã(Muon-polar), Ã(Adam-rotH, neuron basis) ≈ 0 | each \|mean\| < 0.02 at tuned lr | 0.9 |
| A-P0b (sanity) | Adam-rotH's Ã_R equals Adam's Ã | 90% CI of the difference (paired by seed) ⊂ (−0.03, 0.03) | 0.85 |
| **A-P1 [PRIMARY]** | Adam is anti-aligned: Ã(Adam) < 0 | mean ≤ −0.05 AND 95% CI upper < 0 at tuned lr | 0.85 |
| **A-P1s [PRIMARY]** | Signum is anti-aligned | mean ≤ −0.05 AND 95% CI upper < 0 at tuned lr | 0.75 |
| **A-P6 [PRIMARY]** | ε dose-response | Spearman(log ε, mean Ã) ≥ 0.8 AND \|Ã(ε=1)\| < 0.02 | 0.7 |
| A-P1-lr | Adam anti-alignment holds at every eval lr | 95% CI upper < 0 at all 5 lrs | 0.7 |
| A-P1-sig | Signum is the extreme point | Ã(Signum) < Ã(Adam), paired 95% CI < 0 | 0.5 |
| A-P1-ml | A-P1 holds at the matched-loss readout too | same rule as A-P1 | 0.8 |
| A-P-R | Robustness | Ã(Adam) 95% CI < 0 at tuned lr in all 3 robustness configs, and \|Ã(rotH)\| < 0.02 in all 3 | 0.65 |

Holm family for A1: {A-P1, A-P1s, A-P6}. For A-P6, the p-value is that of the Spearman
correlation.

## A2 — ReLU models (secondary claim of Paper A: equivalence)

**Configs.**
- R-AE: n=40, m=10, S=.99. h = ReLU(W₁x + b₁), x̂ = ReLU(W₂h + b₂).
- ABS: n=40, m=20, S=.99. x ~ U[−1,1]; target |x|.
- T=6000, same schedule as A1.

**Arms.**
- SGD-m, Adam, Adam-rotH (W₁ = RW₁', b₁ = Rb₁', W₂ = W₂'Rᵀ), Muon-polar (biases SGD-m with
  lr_b = 0.3).
- Tuning grids are as in A1.
- Tuning: 4 seeds. Evaluation: tuned lr × {¼, ½, 1, 2, 4} × 16 eval seeds.

**Metrics** (every 250 steps, on 4096 fixed probe samples).
- Raw MS = mean over alive units of max_i r_ji / Σ_i r_ji, where r_ji = |h_j(c e_i) − h_j(0)|,
  with c = 0.5 (R-AE) or the max over c = ±0.5 (ABS).
- Alive means Σ_i r_ji > 1e-3 · max_j Σ_i r_ji AND active on ≥0.1% of probe samples.
- dead = 1 − alive fraction.
- nrep = #features whose output at c·e_i exceeds 0.25 (both signs for ABS).
- Probe loss.
- **No Haar-normalized MS** (it is ill-defined with ReLU). The references are SGD-m and
  Adam-rotH.

**Readout.**
- Matched loss: L* = 1.1 × max over the 4 arms of the median tuning-seed final loss at the tuned
  lr. Use the first logged step with probe loss ≤ L*.
- Runs that never reach L* are excluded and the count is reported.
- Also reported: final values, and the iso-nrep readout (first logged step with nrep ≥ nrep*,
  where nrep* = min over arms of the median final nrep at tuned lr).

**Predictions (A2).**

| ID | Prediction | Decision rule | Credence |
|---|---|---|---|
| **A-P2a [PRIMARY, TOST]** | Decoupling Adam's frame from the neurons does not change monosemanticity | Paired MS(Adam) − MS(Adam-rotH) at matched loss, tuned lr: 90% CI ⊂ (−0.03, 0.03) in BOTH configs. REFUTED if, in either config, the 95% CI excludes 0 and \|point\| ≥ 0.03. Otherwise INCONCLUSIVE. | 0.6 |
| **A-P2b [PRIMARY, TOST]** | Adam ≡ SGD-m after covariates | Over all eval runs of {Adam, SGD-m} (5 lrs × 16 seeds) at matched-loss readout, OLS MS ~ arm + dead + nrep + log(loss). The arm coefficient's 90% seed-cluster bootstrap CI ⊂ (−0.03, 0.03) in BOTH configs. REFUTED/INCONCLUSIVE as above. | 0.55 |
| A-P2c | Muon-polar ≡ SGD-m | Same as A-P2b | 0.5 |
| A-P2d | SGD-m has more dead units than Adam | dead(SGD-m) − dead(Adam) > 0 at matched loss (tuned lr), 95% CI > 0, in R-AE | 0.75 |
| A-P2e | — (no prediction) | Descriptive only: raw matched-loss Adam − SGD-m, per-lr curves, iso-nrep readout | — |

Holm family for A2: {A-P2a, A-P2b}. The p-value is the TOST p, i.e. the max of the two
one-sided bootstrap p-values.

## B1 — Zipfian associative memory (Paper B)

**Model.**
- z = E_out W e_i, W ∈ R^{64×64}, init 0, CE loss.
- B=256, π_i ∝ i^(−α).
- Constant lr after a 100-step warmup. T_max = 4000.

**Configs.**
- G1 (PRIMARY): GAUSS, N=256 (=4d), α=1.
- G2: GAUSS, N=128, α=1.
- G3: GAUSS, N=256, α=1.5.
- G4: GAUSS, N=128, α=1.5.
- OR: ORTH, N=64, α=1.
- Uniform-π ceiling: Polar with α=0 for G1 and G2.

**Arms.**
- SGD (heavy-ball 0.9).
- Adam.
- Polar.
- Muon-NS5.
- NormSGD (Nesterov N rescaled).
- Kaon-chaos (Alg. 2 verbatim).
- Kaon-iid (s ~ U(0,1) fresh each step).
- Freon c=0.25 and c=0.75.

All spectral arms use the Nesterov buffer (β = 0.95) and ‖D‖_F = √64.

**LR tuning grids** (7 points, factor 2, seeds 0–1):
- SGD: 0.125 … 8.
- Adam: 4e-4 … 2.56e-2.
- All spectral arms: 2.5e-3 … 0.16.

**T calibration (per config, decided from Polar tuning runs).**
- T = 4000 if the best Polar mean TR at 4000 is ≤ 0.8.
- Otherwise T = the largest logged step (multiple of 250, ≥ 500) at which the best-lr Polar TR
  is ≤ 0.8.
- The lr is constant after warmup, so a run of length T equals the T-prefix of the T_max run. Lr
  selection for all arms uses tuning metrics at step T.
- If the best Polar TR < 0.2 at T_max, the config is flagged as floored. If G1 is floored,
  the B primary tests are INCONCLUSIVE.

**Selection and evaluation.**
- Tail-tuned lr = argmax mean TR at T (ties broken by lower L_π).
- Loss-tuned lr = argmin mean L_π at T.
- Evaluate both on seeds 100–107 for T steps.

**Metrics.**
- TR = mean per-class accuracy over ranks > N/2.
- HR = mean per-class accuracy over ranks ≤ N/10.
- L_π, and band recall (8 log bands).
- β_upd = slope of log|mean_t u_iᵀD_t e_i| on log π_i, over t ∈ [T/10, T/2].
- Spectrum diagnostic: fraction of σ(G)/‖G‖_F < 1e-3.

Recovery ratio of arm X: ρ_X = (TR_X − TR_SGD)/(TR_Polar − TR_SGD), with a paired bootstrap CI.

**Predictions (B1).** All are at the tail-tuned lr unless stated.

| ID | Prediction | Decision rule | Credence |
|---|---|---|---|
| B-P0 (sanity, OR) | Polar balances updates; SGD does not | TR(Polar) > TR(SGD), β_upd(Polar) ∈ [−0.15, 0.15], β_upd(SGD) ≥ 0.6 | 0.7 |
| **B-P1 [PRIMARY]** (G1) | Polar beats Adam and SGD on the tail | TR(Polar) − TR(Adam) ≥ 0.10 AND TR(Polar) − TR(SGD) ≥ 0.10, each with 95% CI lower > 0 | 0.7 |
| **B-P3 [PRIMARY]** (G1) | Step norm alone does not give the tail | ρ_NormSGD ≤ 0.30 (point) and 95% CI upper < 0.5 | 0.7 |
| **B-P5 [PRIMARY]** (G1) | A random decoupled spectrum recovers most of Polar's tail gain | ρ_Kaon-iid ≥ 0.70 (point) and 95% CI lower > 0.4, AND TR(Kaon-iid) − TR(Adam) ≥ 0.7·(TR(Polar) − TR(Adam)) | 0.55 |
| B-P2 | Average loss is spectrum-insensitive | At loss-tuned lr, L_π of {NS5, Kaon-iid, Kaon-chaos, Freon.25, Freon.75} is within 5% (relative) of L_π(Polar) | 0.45 |
| B-P6 | Freon dose-response | Mean TR(NormSGD) < TR(Freon.25) < TR(Polar) | 0.6 |
| B-P7 | Kaon-chaos and NS5 lose tail relative to exact maps at α=1.5 | G3: TR(Polar) − TR(NS5) ≥ 0.05 AND TR(Kaon-iid) − TR(Kaon-chaos) ≥ 0.05 | 0.35 |
| B-P9 | Update balance predicts the tail | Spearman(β_upd, TR) ≤ −0.6 across all arms × GAUSS configs (arm-config means) | 0.6 |
| B-Rep | B-P1, B-P3 and B-P5 replicate | The same rules hold in G2, G3 and G4 (each reported separately) | 0.4 |
| B-Ceil | The comparison is not capacity-floored | Polar TR in G1 < 0.9 × the uniform-π ceiling TR | 0.8 |

Holm family for B1: {B-P1, B-P3, B-P5}. Each p-value is the bootstrap p of the
least-favourable sub-condition.

## Dropped (per CRITIQUE)

- One-job fraction, cross-unit kurtosis, ablation robustness, A-P4/A-P5/A-P8/A-P9.
- ZIPF, TX, GELU.
- Adafactor, rotIn, rotBoth, Signum-rotH.
- Muon@AdamNorm, Adam@MuonNorm, Freon-1.0.
- Haar-normalized MS for ReLU models.

---

# B2 ADDENDUM: recalibrated Paper B pre-registration (written before any B2 run)

**Why.** B1 as pre-registered hit a **ceiling**. In every config, the T-calibration rule
gave T=500 with best Polar TR=1.0. The tuned lr sat at the top edge of every grid (for
spectral arms, SGD and Adam). B1 is still analysed and reported as pre-registered, but its
primary tests are uninformative: they measure a saturated metric at a grid edge.

**Disclosure.** The B1 tuning curves (N=256, tuning seeds only) were seen before writing B2.
In them NormSGD looked as fast as Polar at equal lr. B2's G5 config (N=1024) is fresh: it was
never run. G5 is therefore the primary B2 config, and the N=256 configs are secondary.

**Design.**
- **Configs.** d=64, GAUSS embeddings.
  - G5 (PRIMARY): N=1024, α=1, T_max=4000.
  - G1: N=256, α=1, T_max=2000.
  - G3: N=256, α=1.5, T_max=2000.
- **Arms.** Same 9 as B1.
- **Logging.** TR and L_π every 25 steps.
- **LR grids** (8 points, factor 2, extended upward to reach divergence):
  - Spectral arms: 0.01 … 1.28.
  - SGD: 0.5 … 64.
  - Adam: 0.0032 … 0.41.
- **Seeds.** Tuning seeds 0–1. Evaluation seeds 100–107 (data_seed=2).
- **Primary metric: time-to-tail τ50.** τ50 is the first logged step with TR ≥ 0.5, censored
  at T_max (censored runs count as T_max).
  - Tuned lr = argmin of the mean τ50 over tuning seeds. Ties go to the lower final L_π.
  - We compare log τ50.
- **Speed-recovery ratio.** ρ_X = (log τ_SGD − log τ_X)/(log τ_SGD − log τ_Polar), using
  per-arm means of log τ50 over eval seeds. CIs from a paired seed bootstrap.
- **Secondary metrics.**
  - TR at T* = the median τ50 of Polar on eval seeds.
  - L_π at T_max.
  - β_upd.
  - τ50 per frequency band is not computed.

**Predictions (B2).**

| ID | Prediction | Decision rule | Credence |
|---|---|---|---|
| **B2-P1 [PRIMARY]** (G5) | Polar reaches the tail ≥1.5× faster than both SGD and Adam | mean log τ(SGD) − log τ(Polar) ≥ log 1.5 and the same for Adam, each with 95% CI lower > 0 | 0.6 |
| **B2-P3 [PRIMARY]** (G5) | Step normalization explains most of the speed-up. *Direction revised vs B-P3 after seeing the B1 tuning curves; disclosed* | ρ_NormSGD ≥ 0.7, 95% CI lower > 0.4 | 0.55 |
| **B2-P5 [PRIMARY]** (G5) | A random decoupled spectrum recovers most of it | ρ_Kaon-iid ≥ 0.7, 95% CI lower > 0.4 | 0.6 |
| B2-P2 (G5) | Spectral shape is nearly irrelevant once ‖D‖_F is fixed | All 7 Frobenius-normalized arms have mean τ50 within 1.5× of Polar | 0.5 |
| B2-Rep | B2-P1, B2-P3 and B2-P5 hold in G1 and G3 | Same rules | 0.5 |

Holm family for B2: {B2-P1, B2-P3, B2-P5}.
