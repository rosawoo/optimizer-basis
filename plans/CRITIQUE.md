# CRITIQUE of plans/PLAN.md (skeptical reviewer, HiLD / Mech-Interp / OPT)

Date: 2026-12-20. I read PLAN.md, the pilots (p1, p2), critic.md and advocate.md. I ran three
small checks of my own (single thread, under 5 min each). The scripts are in
`/tmp/claude-0/s/571210218766/scratchpad/critic/` (c1–c4.py), and their numbers are quoted below.
These are 1-seed-batch checks (K=8–16 models), so treat them as **pilot evidence, not
results**.

## Verdict

**Paper A: GO, but with a different primary claim and roughly 1/3 of the arms.** The
theorem-backed L-TMS experiment already gives a clean, large, *negative-direction* effect in
4 CPU-minutes (below). The ReLU part is dominated by confounds that the plan underweights:
dead units, the number of represented features, and LR. Several metrics (one-job fraction,
across-unit kurtosis, the Haar-normalized activation MS) are broken or ill-defined in these
toys.

**Paper B: GO as secondary, pruned to 8 arms.** The "Kaon ≈ Muon because both are linear on
small singular directions" reframing is **not** supported. I measured it: only 0–5% of the
singular values sit in the linear regime at α≤1. Do not make it the headline.

**"100% accepted" is not a property any plan has.** What we can control is a crisp, pre-registered
claim with a large effect, a causal control and an honest null half. The revised plan below
aims for that.

---

## 1. Evidence from my checks

### c2: L-TMS (tied, linear hidden)

Setup: n=40, m=10, S=0.99, 4k steps, K=16 seeds, all arms at matched loss (0.0064–0.0068).
All 40 features were represented in every arm.

| arm | FL | Haar null | Ã_FL (±SE) |
|---|---|---|---|
| SGD-m lr .3 | 0.385 | 0.381 | +0.007 ± 0.007 |
| SGD-m lr 1 | 0.391 | 0.380 | +0.018 ± 0.008 |
| Adam lr 3e-3 | 0.320 | 0.380 | **−0.096 ± 0.008** |
| Adam lr 1e-2 | 0.345 | 0.381 | **−0.057 ± 0.010** |
| Adam-rotH lr 1e-2 | 0.378 | 0.380 | −0.003 ± 0.007. Its R-basis FL is 0.346, which equals Adam's 0.345 |

What this shows:
- A-P0 (sanity), A-P1 and A-P1-dir all look true, with a 6–12 SE effect.
- The rotated control behaves exactly as Fact 2 says it should.
- Adam makes hidden codes **denser / anti-aligned**, not monosemantic.
- The effect size depends on LR. That fits the ℓ∞ / sign-descent implicit-bias literature,
  which says Adam's ℓ∞ geometry should prefer "spread-out" coordinates (Zhang et al. 2024
  implicit bias of Adam; Xie & Li 2024 AdamW ≈ ℓ∞-constrained). It also fits 2611.01929, which
  finds Adam's margin bias depends on the LR schedule.
- Weight energy across hidden dims is isotropic for every arm (tight frame), so there are **no
  rogue/outlier dimensions** in this toy.

### c1 / c4: R-AE (ReLU hidden)

Configs: n=40; the pilot config m=20, S=0.95; and the core config m=10, S=0.99.
All values are at t=4000.

| config | arm | loss | MS (activation) | represented features | dead |
|---|---|---|---|---|---|
| m10 S.99 | Adam 3e-3 / 1e-2 | 0.031 / 0.029 | 0.147 / 0.162 | 18.8 / 18.5 | 0 |
| m10 S.99 | SGD-m 0.3 / 1.0 | 0.037 / 0.038 | 0.145 / 0.192 | 14.6 / 13.1 | 0.11 / 0.16 |
| m10 S.99 | Adam-rotH 1e-2 | 0.028 | 0.174 | 19.0 | 0 |
| m20 S.95 | Adam (3 lrs) | 0.068–0.073 | 0.09–0.15 | 29.4 | 0 |
| m20 S.95 | SGD-m (3 lrs) | 0.100–0.113 | 0.13–0.15 | 23.5–24 | 0.08–0.11 |

What this shows:
- **The pilot's "SGD > Adam" is not credible evidence of an optimizer effect.** SGD sits at
  1.3–1.5× higher loss, represents 5–6 fewer features and has 8–16% dead units. Adam revives
  every unit. Fewer features per alive neuron mechanically raises any max/sum selectivity. Within
  an arm, the LR spread (SGD 0.145→0.192) is **larger** than the gap between arms.
- **Adam-rotH ≥ Adam** on MS. This is the opposite of what "Adam causes monosemanticity" would
  predict, and it is consistent with the L-TMS anti-alignment.
- **One-job fraction (MS≥0.9) is 0.00 for every arm**, a floor. Kill it as a metric.
- **Across-unit kurtosis is negative (−1.4 … 0) everywhere, and SGD ≥ Adam.** With m=10 units
  and sparse inputs this statistic is meaningless. He et al.'s kurtosis is over d≈768 residual
  dims. A-P4 would be tested on noise, so drop A-P4 and A-P5.

### c3: Paper B gradient spectra

Setup: GAUSS, d=64, B=256, Nesterov momentum buffer, under Muon training. Columns give the
fraction of σ/‖N‖_F below each threshold, at t ∈ {1, 50, 400}.

| α | N | <1e-3 | <1e-2 | median σ/F | max σ/F |
|---|---|---|---|---|---|
| 0.5 | 256 / 1024 | 0.00–0.03 | 0.08–0.11 | 0.06–0.08 | 0.3–0.44 |
| 1.0 | 256 / 1024 | 0.02–0.05 | 0.14–0.34 | 0.02–0.05 | 0.5–0.8 |
| 1.5 | 256 / 1024 | 0.14–0.30 | 0.6–0.73 | 0.003–0.006 | **0.93–0.95** |

Scalar-map check: NS5 gain is ≈487× and Kaon gain ≈986× below 1e-3. Kaon is chaotic from 1e-3
to 1. Kaon(0.7)=0.04 and Kaon(1)=0: **dominant directions are suppressed.**

---

## 2. Attack points, answered

### (1) Is the metric sound, and is SGD>Adam an artifact?

The activation-based MS is a reasonable *raw* statistic. **"Normalized to random rotation" is
ill-defined for ReLU models.**
- A hidden rotation changes the function: ReLU(RW₁x+Rb₁) is a different network, not a
  re-description of the same one. So "MS of R·W₁" is neither the activation MS of an equivalent
  model nor a null the optimizer could have reached.
- The Haar null is exact and meaningful **only** for L-TMS (and for pre-activation/weight
  statistics).

Required fixes:
- In ReLU models, drop Ã_MS. Report raw MS with **two references**: SGD-m (an equivariant
  optimizer) and Adam-rotH (the same optimizer with its frame decoupled from the ReLU frame).
- Make **represented-feature count (nrep) and dead fraction mandatory covariates.** Read metrics
  at matched loss *and* report nrep there.
- Add an "iso-nrep" readout: compare arms at the first step where nrep reaches a common value.
- Show per-LR frontiers. Never pool LRs into the primary test: LR moves MS more than arm does.

The SGD>Adam pilot result is explained by four things, none of them evidence:
- **Loss mismatch.** SGD is 1.4× higher.
- **Fewer represented features.** SGD has 24 vs 29.
- **Dead units.** SGD has about 10%; Adam has 0.
- **A weight-space metric.** It averaged over dead and unrepresented units and ignored biases.

### (2) Is the rotated-Adam control correctly specified?

**Yes.** W₁=RW₁', b₁=Rb₁', W₂=W₂'Rᵀ (hidden side), and W=RW' in tied L-TMS, are the right
parameterizations.
- With iid Gaussian init, the induced init law is unchanged (Fact 2 holds; c2 confirms it
  numerically).
- In ReLU models this cleanly separates Adam's frame (R-axes) from the ReLU's frame (neuron
  axes). That is the right causal contrast.

Two smaller issues:
- **Drop Adam-rotIn and rotBoth.** The input side is the data's own privileged (feature) basis.
  Rotating it changes the problem geometry for Adam (per-feature step equalization), not
  "Adam's preference for neurons". It invites a reviewer fight and is not needed for any primary
  claim.
- **Unit test (c) as written is weak.** A KS test on alignment statistics at init is fine, but
  add the stronger check that the Adam-rotH *R-basis* statistic matches plain Adam's
  neuron-basis statistic (c2 already shows 0.346 vs 0.345).

### (3) Does prior work already answer Paper A?

**Partially; it frames rather than scoops the paper.**
- **Elhage et al. 2023, "Privileged Bases in the Transformer Residual Stream", and the 2023
  LessWrong replication.** They already show that Adam's per-dimension normalizers create a
  privileged basis (outlier/rogue dims) where the architecture has none, and that SGD does not.
  **RQ-A1 as worded ("can an optimizer create a basis?") is therefore answered: yes.** Do not
  claim it as new.
- **He et al. 2405.19279 and 2410.19964.** These cover outlier features/kurtosis and Adam's
  rotation sensitivity (including rotated-parameter Adam on transformers). Rotated-Adam as a
  *technique* is not new; using it to attribute *feature–neuron alignment* is.
- **2606.09658 (Muon features have higher effective rank) and 2606.19941 (compositionality).**
  These are adjacent, but neither measures ground-truth feature–neuron alignment.
- I found no paper with optimizer × ground-truth monosemanticity in TMS-style toys (WebSearch,
  extended mode). transformer-circuits.pub is blocked from this sandbox, so I could not re-read
  Elhage 2023's exact controls. The implementer must check whether they ran rotated Adam.

**The novel and quotable angle (from c2):** the basis Adam privileges is *not* a monosemantic
one. At the level of features, Adam is **anti-aligned (denser than chance)**, and the effect
follows Adam's coordinate frame. "Adam privileges a basis" ≠ "Adam makes neurons
interpretable". That corrects the folk inference from Elhage/LessWrong/OSP.

### (4) Is Kaon-linearity a stronger contribution for Paper B?

**No. Check done; the claim fails in the main regimes.** There are four reasons:
- **Few directions are in the linear regime.** At α≤1, 0–5% of momentum singular values have
  σ/F<1e-3. Most sit at 1e-2–1e-1, which is Kaon's *chaotic* range and NS5's *saturated* range,
  where the two maps differ completely. GPT-2's d=768, large-batch gradients are even less
  likely to have a big sub-1e-3 tail. So "Kaon≈Muon because both leave the tail untouched"
  cannot explain Kaon's GPT-2 result.
- **The two linear gains differ.** Even in the linear regime the gains differ by 2× (487 vs
  986), and after Frobenius normalization the tail's share depends on the rest of the spectrum.
- **Tail classes are not the smallest singular directions in GAUSS.** In GAUSS the class
  directions are not the singular directions, because the embeddings are correlated. Tail-class
  signal is spread across the spectrum, not confined to the smallest σ.
- **The more important Kaon quirk is head suppression.** Map(0.7)≈0.04 and map(1)=0. At α=1.5,
  σ_max/F≈0.95. Kaon-chaos can raise tail recall *by suppressing the head direction*. That
  confound is not "random spectrum". **Kaon-iid vs Kaon-chaos is the control for it; keep both.**

Use the linear-regime fraction as a reported diagnostic and a paragraph, plus the B-P7 test at
α=1.5. It is not the title.

### (5) Too many arms: the pruning

**Paper A** goes from 10+ arms × 10 configs to:
- **Arms:** SGD-m, Adam, Adam-rotH, Muon-polar.
- **Optional:** Signum (dose-response endpoint) and an ε sweep {1e-8, 1e-4, 1e-2, 1} on L-TMS
  only.
- **Configs:** L-TMS (m10 S.99 core; m20 S.99 and m10 S.9 robustness), R-AE m10 S.99, ABS m20
  S.99.
- **Drop:** Adafactor, NS5 (keep polar, or NS5 with one spot-check), rotIn, rotBoth, Signum-rotH,
  GELU, ZIPF, TX, the kurtosis/ablation dissociation (A-P4, A-P5) and the one-job fraction.

**Paper B** goes from 13 arms to:
- **Arms:** SGD, Adam, Polar, Muon-NS5, NormSGD, Kaon-chaos, Kaon-iid, and Freon c∈{0.25, 0.75}
  (Freon-1.0 optional).
- **Drop:** Signum, Muon@AdamNorm, Adam@MuonNorm. The step-size question is answered by NormSGD
  plus per-arm LR tuning.
- **Configs:** GAUSS d=64, N∈{2d, 4d}, α∈{1, 1.5}; ORTH α=1 as the analytic check. Drop
  N=16d: it is probably capacity-floored, which explains the pilot's ~1% tail recall.
- **Add a capacity ceiling:** the same model trained on *uniform* π with the best optimizer.
  Without it, "low tail recall" is uninterpretable.

### (6) Gates and power

- **G-A0 and G-A1 effectively pass** (c2). Re-run on the real code.
- **L-TMS:** SE≈0.008 with 16 seeds, so 32 seeds per (arm, lr) gives SE≈0.006. That is ample
  for the |Ã|≥0.05 minimum effect of interest.
- **ReLU models:** the likely result is *no* Adam-vs-SGD difference beyond loss, nrep and LR.
  - A null needs an **equivalence test (TOST, margin ±0.03 MS)**, not "Holm-p>0.05". Pre-register
    TOST.
  - With between-LR SD≈0.02–0.03, use **≥16 seeds per (arm, lr)**.
- **G-A2 will bite.** SGD does not reach Adam's loss in R-AE (0.037 vs 0.029).
  - Keep L* = loosest common loss, but also report the iso-nrep readout and the dead fraction.
  - Optionally add an SGD arm with b₁ init +0.1 to reduce dead units. That is a pre-registered
    sensitivity analysis, not a fishing expedition.
- **A-P1-dir is pilot-contaminated, and now doubly so** (my c2 check). Disclose it in
  DEVIATIONS.md and promote L-TMS anti-alignment to the primary pre-registered test with fresh
  evaluation seeds {100…131}.
- **Paper B:** G-B2 must be met at N∈{2d, 4d} before anything else. Pick T so the best arm's
  tail recall is in [0.2, 0.8] *and* below 0.9× the uniform-π ceiling.

---

## 3. Ranked required changes

1. **Re-centre Paper A on L-TMS anti-alignment plus the rotated control.** The ReLU result is
   the secondary claim (an equivalence/attribution result).
2. **Delete the ill-defined Haar-normalized activation MS for ReLU models.** Use raw MS plus the
   SGD and Adam-rotH references, plus nrep and dead fraction as covariates. Add per-LR frontiers
   and the iso-nrep readout.
3. **Kill the one-job fraction, across-unit kurtosis, A-P4, A-P5, TX and ZIPF** from the core
   plan.
4. **Prune the arms** as in §2(5). Drop rotIn and rotBoth.
5. **Pre-register TOST** for the ReLU null. Use ≥16 seeds per (arm, lr) in ReLU models and 32 in
   L-TMS.
6. **Add mechanism and dose-response to L-TMS.** Show Ã vs Adam lr, ε and β₂ (ε→large must
   recover 0), and Ã vs training step (does anti-alignment grow?). Signum should be the extreme
   point. Tie this to ℓ∞ implicit bias and cite 2611.01929.
7. **Paper B:** prune to 8–9 arms, drop N=16d, add the uniform-π capacity ceiling, and keep
   Kaon-iid vs Kaon-chaos as the head-suppression control. Treat the linear regime as a
   diagnostic only.
8. **Re-run the scoop search.** Specifically check Elhage 2023's controls (the site is blocked
   here) and any 2026 "Adam superposition/feature alignment" preprint.

---

## 4. Recommended primary claims

**Paper A.** "Adam privileges a basis, but not a monosemantic one."
- In a model with no architectural privileged basis (tied linear-hidden TMS), SGD and Muon
  provably sit at the Haar null, while Adam yields feature embeddings that are significantly
  *less* neuron-aligned than chance (Ã≈−0.06…−0.10). The effect moves with Adam's coordinate
  frame under a random hidden rotation and vanishes as ε→∞.
- In ReLU models, where the nonlinearity privileges neurons, neuron monosemanticity at matched
  loss is equivalent across optimizers within ±0.03 once dead units and the represented-feature
  count are accounted for. Decoupling Adam's frame from the neurons does not reduce
  monosemanticity.
- "Clean neurons" are an architecture effect, not an Adam effect.
- The ReLU half is a prediction that must survive TOST. If Adam-rotH turns out reliably > Adam,
  the claim becomes "Adam slightly *hurts* monosemanticity", which is even more quotable.

**Paper B.** "Muon's tail advantage comes from decoupling the update spectrum from gradient
magnitudes, not from isotropy or step norm."
- At per-arm tuned LR in correlated-embedding associative memory, a random spectrum (Kaon-iid)
  recovers ≥X% of Polar's tail-recall gain over SGD and Adam.
- SGD's spectrum at Muon's step norm (NormSGD) recovers ≤Y%, while average loss is
  spectrum-insensitive.
- Caveat for faithful Kaon: report the fraction of singular values in the linear regime and the
  head-suppression effect.

---

## 5. Minimal decisive experiment set (≈2–3 CPU-h total)

**A1 (Figure 1a/b, primary).** L-TMS n=40, m=10, S=0.99, 6k steps.
- Arms {SGD-m, Adam, Adam-rotH, Muon-polar, Signum} × 5 lrs × 32 eval seeds (tuning seeds
  separate).
- Outputs: Ã_FL with the exact Haar null, plus Adam-rotH's R-basis Ã.
- ε sweep {1e-8, 1e-4, 1e-2, 1} at Adam's best lr; Ã logged every 250 steps.
- Robustness: m=20 and S=0.9, with 3 arms × best lr × 16 seeds.
- Cost: ≈ 1000 runs × 2.7 s ≈ 0.75 CPU-h.

**A2 (Figure 1c, secondary).** R-AE m10 S.99 and ABS m20 S.99, 6k steps.
- Arms {SGD-m, Adam, Adam-rotH, Muon-polar} × 5 lrs × 16 seeds.
- Logged every 250 steps: MS, nrep, dead fraction, loss.
- Readouts: matched-loss, iso-nrep and final, each with TOST against Adam-rotH and SGD.
- Cost: ≈ 640 runs ≈ 0.5 CPU-h.

**B1.** GAUSS d=64, N∈{2d, 4d}, α∈{1, 1.5}, plus ORTH α=1.
- Arms: the 8–9 pruned arms.
- Stage 0 calibration, plus a uniform-π ceiling.
- LR: 6 lrs × 2 tuning seeds, then 8 eval seeds at the tail-best and loss-best lr.
- Spectrum diagnostics logged.
- Cost: ≈ 0.8 CPU-h.

**Figure 1 (Paper A).**
- (a) Strip plot of Ã_FL per arm in L-TMS, with the Haar null band. Adam-rotH is shown in both
  the neuron basis and the R basis.
- (b) Ã vs Adam ε / lr, falling to 0 at large ε and most negative for Signum.
- (c) ReLU R-AE: MS vs loss per arm and lr. Marker size = nrep; hollow = Adam-rotH.

---

## Sources checked

- arXiv abstracts: 2605.11181, 2410.19964, 2606.09658, 2606.19941.
- WebSearch: Elhage 2023 privileged basis (the LessWrong replication), 2509.26030, 2603.26554,
  2611.01929, 2505.24022.
- transformer-circuits.pub was not reachable from this sandbox.
