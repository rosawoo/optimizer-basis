# RESULTS: optimizer-basis

All numbers below come from `results/A/prereg_A.json`, `results/A/explore_A.json`,
`results/B/prereg_B.json` and `results/B2/prereg_B2.json`.

How to read them:
- Errors are 95% percentile-bootstrap CIs over evaluation seeds (10k resamples), unless marked
  otherwise. n = number of seeds.
- Tuning seeds and evaluation seeds are disjoint.
- Pre-registration: `plans/PLAN.md`, the sections "REVISED PRE-REGISTRATION" and "B2 ADDENDUM".
  Both were committed before the runs they govern.
- Every deviation is in `plans/DEVIATIONS.md`.
- Compute: ≈3.7 CPU-h in total, at most 2 single-thread workers.

Reproduce:
```
python -m pytest tests
python scripts/run_A.py
python scripts/run_A_explore.py
python scripts/run_B.py
python scripts/run_B2.py
python analysis/analyze_A.py
python analysis/explore_A.py
python analysis/analyze_B.py
python analysis/analyze_B2.py
python analysis/figs.py
```

Unit tests (9 pass) check that:
- polar output is orthogonal;
- NS5 and polar are bi-rotation equivariant;
- Freon(½) equals polar;
- Kaon's singular values equal its scalar map;
- Adam-rotH equals Adam run in the rotated frame, step for step;
- SGD-m and Muon steps commute with the hidden rotation, while Adam's do not;
- trained SGD-m L-TMS sits on the Haar null.

---

## Paper A — "Adam privileges a basis, but whether it is monosemantic is set by the learning rate"

### Pre-registered verdicts

**A1: linear-hidden tied TMS**
- Setup: n=40, m=10, S=0.99, T=6000.
- Seeds: 32 eval seeds per (arm, lr).
- Tuned lrs: SGD-m 3.2, Adam 0.032, Adam-rotH 0.016, Muon 0.01, Signum 0.004.

| ID | Verdict | Effect [95% CI], n |
|---|---|---|
| A-P0: SGD-m, Muon and Adam-rotH (neuron basis) sit on the Haar null | **CONFIRMED** | SGD-m −0.007 [−0.016, 0.003]; Muon +0.009 [−0.001, 0.019]; Adam-rotH −0.005 [−0.015, 0.006] (n=32 each). All also hold at all 5 lrs and in all 3 robustness configs (\|Ã\|≤0.02) |
| A-P0b: Adam-rotH's R-frame Ã = Adam's Ã (at their own tuned lrs) | **REFUTED** (as specified) | −0.044 [−0.056, −0.032]. The rule compared different lrs (0.016 vs 0.032). At the **same** lr they agree to within 0.005 at all four common lrs (exploratory E1, below) |
| **A-P1 [PRIMARY]**: Adam is anti-aligned at tuned lr (Ã ≤ −0.05) | **REFUTED** | Ã = −0.005 [−0.015, 0.005], n=32; Holm p=0.19 |
| **A-P1s [PRIMARY]**: Signum is anti-aligned | **CONFIRMED** | Ã = −0.057 [−0.066, −0.047], n=32; Holm p<1e-4 |
| **A-P6 [PRIMARY]**: ε dose-response (Spearman ≥ 0.8, \|Ã(ε=1)\| < 0.02) | **CONFIRMED** | Spearman 0.86 (p=0.014; Holm p=0.027). Ã goes −0.064 (ε=1e-8) → −0.040 (1e-3) → −0.006 (1e-2) → −0.008 [−0.016, 0.001] (ε=1) |
| A-P1-lr: anti-aligned at all 5 eval lrs | **REFUTED** | Ã = −0.062, −0.052, −0.005, **+0.079 [0.072, 0.086]**, **+0.186 [0.169, 0.203]** at lr 0.008…0.128 |
| A-P1-sig: Signum below Adam | **CONFIRMED** | −0.052 [−0.067, −0.036] (paired) |
| A-P1-ml: A-P1 at matched loss | **REFUTED** (sign only) | −0.024 [−0.039, −0.010], n=27 (below the 0.05 MEI) |
| A-P-R: robustness (Adam < 0 in all 3 configs) | **REFUTED** | m=10, S=0.9: −0.055 [−0.067, −0.042]. n=80, m=20: −0.043 [−0.047, −0.038]. **m=20, S=0.99: +0.56 [0.49, 0.63]**. Adam-rotH ≈0 in all 3 |

**A2: ReLU models**
- R-AE: n=40, m=10. ABS: n=40, m=20. Both S=0.99.
- 16 eval seeds × 5 lrs per arm.
- Readout at matched loss.

| ID | Verdict | Effect |
|---|---|---|
| **A-P2a [PRIMARY, TOST ±0.03]**: MS(Adam) ≡ MS(Adam-rotH) | **REFUTED** | R-AE −0.069, 90% CI [−0.081, −0.057]. ABS −0.032 [−0.034, −0.029] (n=16 paired). Adam is **less** monosemantic than the same optimizer with its frame decoupled from the neurons |
| **A-P2b [PRIMARY, TOST]**: Adam ≡ SGD-m after dead/nrep/loss covariates | **REFUTED** | Adjusted coefficient: R-AE −0.030 [−0.047, −0.014] (90%; n=128 runs); ABS −0.037 [−0.044, −0.031] (n=136) |
| A-P2c: Muon ≡ SGD-m (adjusted) | REFUTED (R-AE +0.051 [0.032, 0.066]); equivalent in ABS (+0.001 [−0.007, 0.008]) | — |
| A-P2d: SGD-m has more dead units than Adam | **CONFIRMED** | R-AE +0.050 [0.017, 0.092]; ABS +0.045 [0.020, 0.075]. Adam and Adam-rotH: 0 dead |
| Descriptive | — | Raw matched-loss Adam − SGD-m: R-AE −0.046 [−0.064, −0.027]; ABS −0.043. Iso-nrep readout: Adam − SGD −0.030 / −0.043; Adam − rotH −0.062 / −0.026 |

### Exploratory, post hoc (new seeds 200–215; logged in DEVIATIONS)

- **E1: frame tracking at the same lr.** Adam-rotH's Ã in Adam's own frame minus Adam's Ã:

  | lr | difference [95% CI] |
  |---|---|
  | 0.008 | −0.001 [−0.015, 0.014] |
  | 0.016 | +0.004 [−0.010, 0.017] |
  | 0.032 | +0.004 [−0.009, 0.019] |
  | 0.064 | +0.005 [−0.006, 0.015] |

  The whole lr curve, sign flip included, moves with Adam's coordinate frame. In the neuron
  basis, Adam-rotH stays at 0.
- **E1b: full lr curve (Fig. 1a).** Adam's Ã rises monotonically with lr, from −0.15 (lr 5e-4)
  through 0 (≈0.03) to +0.19 (0.128). Final losses are similar (0.0061–0.0074) except at
  0.128. Signum shows the same curve shifted about 4× lower in lr (zero crossing ≈0.008 vs ≈0.03).
- **E4: time as well as lr.** Every Adam run starts strongly anti-aligned (Ã ≈ −0.1 to −0.16
  at step 250) and then drifts towards alignment. At lr 0.032, training 4× longer (T=24k) moves
  Ã from −0.005 to **+0.099 [0.084, 0.113]**. At lr 0.016 it moves from −0.052 to −0.002. Loss
  is unchanged. So the sign is set by how far the drift along the rotation-symmetric valley has
  progressed, roughly lr × time.
- **E5: gradient noise.** At lr 0.064, B=4096 gives Ã=+0.048 [0.037, 0.059] vs +0.078 [0.067,
  0.089] at B=512 (difference −0.030 [−0.045, −0.014]). Less noise means slower drift, so the
  drift is partly noise-driven.
- **E2: ε at fixed lr.**
  - At lr 0.008, Ã goes from −0.072 (ε=1e-8) to −0.009/−0.016 (ε ≥ 1e-2): the basis vanishes.
  - At lr 0.064, Ã goes from +0.078 to ≈−0.02 at ε ≥ 0.1. Loss is degraded there (0.06 vs
    0.0066) because the lr-rescaling rule over-steps, so this arm is weak evidence.
- **E6: ReLU models at higher lr.** Adam − Adam-rotH MS:
  - R-AE: −0.043, −0.030, −0.032, −0.025, −0.018 at lr 2.5e-4…4e-3, then **+0.001
    [−0.025, 0.023] at 0.016** and +0.001 at 0.064.
  - ABS: −0.016 / −0.012 at 1e-3 / 2e-3, then +0.002 at 0.016.

  So the "Adam's frame lowers monosemanticity" effect is a small-lr effect. It vanishes in the
  same lr range where L-TMS anti-alignment turns into alignment. This is the same two-phase
  picture.

### Take-away (what we would claim)

1. In a model with no architecturally privileged basis, SGD-m and Muon provably and empirically
   sit on the exact Haar null. Adam and Signum create a privileged basis from nothing. Its
   magnitude is large (|Ã| up to 0.19 at m=10 and **0.56 at m=20**). It lives exactly in the
   optimizer's coordinate frame (rotated-parameterization control) and is removed by ε → large.
2. **Whether that basis is monosemantic or anti-monosemantic is not a property of Adam.** It is
   set by lr × training time, and partly by batch noise. Early or small-lr Adam gives dense,
   anti-aligned codes; late or large-lr Adam gives aligned codes. Our pre-registered directional
   claim ("Adam ⇒ anti-aligned") was **refuted** at Adam's tuned lr.
3. In ReLU models at small lr, coupling Adam's frame to the neurons *reduces* neuron
   monosemanticity (−0.03 to −0.07 MS vs Adam-rotH). The pre-registered "optimizer is
   irrelevant" equivalence is **refuted**. The effect fades at larger lr.

Figures:
- `results/figs/paperA_fig1.{pdf,png}`: (a) Ã vs lr with frame tracking; (b) time course;
  (c) ε; (d) ReLU MS vs lr.
- Supplementary: `paperA_supp_tuned_and_relu`, `paperA_lr_time`, `paperA_relu_perlr`.

---

## Paper B — Muon's tail advantage in Zipfian associative memory

### B1 (as pre-registered): **uninformative, ceiling**

- The pre-registered T-calibration chose T=500 in every config, with best Polar TR=1.0.
- The tuned lr sat at the top edge of every grid.
- B-Ceil (Polar TR < 0.9 × uniform ceiling) was **REFUTED** (1.0 vs 1.0), so the B1 primary
  tests are uninterpretable.
- The formal verdicts, for completeness:

  | ID | Verdict |
  |---|---|
  | B-P1 | REFUTED |
  | B-P3 | REFUTED |
  | B-P5 | "CONFIRMED", but it is a 0/0 ratio artefact |
  | B-P2 | REFUTED |
  | B-P6 | REFUTED |
  | B-P7 | REFUTED |
  | B-P9 | CONFIRMED: Spearman(β_upd, TR) = −0.72, p<1e-6, over arm × config means |
  | B-P0 | REFUTED: TR 1.0 vs 1.0; β_upd(SGD) = −0.47 |

- The one non-saturated config, G3 (N=256, α=1.5, T=500, 8 seeds), gave tail recall:

  | arm | TR |
  |---|---|
  | Adam | 0.04 |
  | SGD | 0.34 |
  | Freon c=.75 | 0.45 |
  | Kaon-chaos | 0.94 |
  | Kaon-iid | 0.96 |
  | NormSGD | 0.975 |
  | Polar / NS5 / Freon c=.25 | 0.98 |

  NormSGD (SGD's spectrum at Muon's Frobenius norm) recovered ~99% of Polar's gain. This
  contradicts pre-registered B-P3.

### B2 (recalibrated, pre-registered before running; time-to-tail τ50, lr grids extended 8×)

- **Primary config G5 (N=1024) is capacity-floored for every arm.**
  - Tuned so far: SGD, Adam, Polar, NS5, 8 lrs each. TR ≤ 0.03; L_π = 1.76 for all at their
    best lr.
  - B2-P1, B2-P3, B2-P5 and B2-P2 are therefore **INCONCLUSIVE**. The remaining G5 arms were
    skipped (DEVIATIONS).
- **Secondary configs G1 and G3** (N=256; 8 seeds; geometric-mean τ50; resolution 25 steps):

  | arm | τ50, G1 (α=1) | τ50, G3 (α=1.5) |
  |---|---|---|
  | SGD (lr 64) | **75** | 150 |
  | Adam (lr 0.41) | 90 | **206** |
  | Polar | 100 | **125** |
  | Muon-NS5 | 100 | 125 |
  | NormSGD | 100 | 150 |
  | Kaon-iid | 100 | 128 |
  | Kaon-chaos | 100 | 134 |
  | Freon c=.25 | 100 | 140 |
  | Freon c=.75 | 143 | 172 |

- B2 verdicts in the secondary configs:

  | ID | G1 | G3 |
  |---|---|---|
  | B2-P1 (Polar ≥1.5× faster than SGD and Adam) | REFUTED: SGD is faster | REFUTED: 1.2× vs SGD, 1.65× vs Adam |
  | B2-P3 (ρ_NormSGD ≥ 0.7) | CONFIRMED, but degenerate (all spectral arms tie) | REFUTED: ρ=0.0 |
  | B2-P5 (ρ_Kaon-iid ≥ 0.7) | CONFIRMED (degenerate) | CONFIRMED: ρ=0.88 [0.63, 1.0] |
  | B2-P2 (all normalized arms within 1.5× of Polar) | CONFIRMED | CONFIRMED |

- **Honest summary for Paper B.**
  - With per-arm lr grids wide enough, Muon's tail advantage over SGD in this toy is small
    (≤1.2×) or absent.
  - The robust regularity is that **Adam is the slowest on the tail at α=1.5** (1.65× slower
    than Polar).
  - An **inverted spectrum (Freon c=.75) consistently hurts** (1.4× slower).
  - Random spectra (Kaon-iid) do as well as Polar.
  - We do **not** have a publishable positive "spectrum vs step size" result. The pre-registered
    tests were ceilinged (B1) or floored (B2-G5), and the best lrs still sit at grid edges.
    Paper B should be dropped or reframed as a negative / benchmark-pitfall note.

Figures: `results/figs/paperB_fig1.{pdf,png}` (B1 G3 band recall; B2 τ50; B2 G3 tail
curves), `paperB_tr_table`, `paperB_supp_B1_G1`.

---

## Confirmatory (pre-registered in plans/CONFIRMATORY.md; full report: results/CONFIRMATORY_RESULTS.md)

Fresh seeds 3000–3011, 6 L-TMS configs, R-AE, 936 runs, 1.63 CPU-h (cap overrun logged).

Gates G1 and G2 pass: the Haar null and frame tracking hold.

| Prediction | Verdict | Statistic [95% CI] |
|---|---|---|
| P1 sign reversal along lr × time | FAILED under the NA rule (numeric criteria met) | +0.519 [+0.511, +0.527]; 5/6 configs |
| P2 the clock is η²t | REFUTED | â = 1.375 [1.300, 1.450] (needed ≥ 1.4) |
| P3 the Φ proxy falls as alignment rises | FAILED under the NA rule (numeric criteria met) | z_Φ = −22.2 [−23.3, −21.1] |
| P4 the aligned drift needs gradient noise | CONFIRMED | ΔÃ = −0.096 [−0.114, −0.078] |
| P5 the ReLU frame cost closes with lr × time | CONFIRMED | +0.069 [+0.025, +0.119]; ρ = 0.87 |

**Why P1 and P3 fail.** The NA cell is C2 (0.064, 24k). It has near-zero loss, so the
3×-median exclusion threshold is 9e-4, and 9 of 12 runs exceed it; the rotH control degrades
the same way. By the binding rules, P1 and P3 count as failed.

**Kill criteria applied.**
- The η²t / slow-SDE clock claim and the Li et al. mechanism language are dropped.
- P1 and P2 both fail, so the Paper A headline is abandoned.
- Kept:
  - the pre-registered Paper A results;
  - P4: noise-dependence of the aligned drift;
  - P5: the ReLU frame cost closes with lr × time.

**Non-binding.** Without the exclusion rule:
- P1 holds in 6/6 configs and P3 in 6/6.
- The clock exponent is ≈1.4: it decisively rejects ηt but is not η²t.

## Limitations

- **Toy models only.** TMS-style autoencoders (n ≤ 80, m ≤ 20) and a 64×64 linear memory.
  Nothing here is tested on transformers.
- **The Paper A headline changed relative to the pre-registered direction.** The lr × time
  account (E1b, E4, E5, E6) is post hoc and exploratory. It needs a fresh confirmatory run
  (e.g. new lr grid, m ∈ {10, 20, 40}, longer T) before submission. The m=20 result (+0.56) is
  a single config with 16 seeds.
- **L-TMS losses are nearly flat across lr,** so lr "tuning" there is close to arbitrary. That
  is why we report full per-lr curves.
- **ReLU matched-loss readout.** Many SGD-m runs never reached L* (R-AE 32/80, ABS 24/80
  excluded). MS is read at different steps per arm. The ABS nrep metric (both signs > 0.25) is
  near the floor.
- **Paper B.** Grid-edge lrs, coarse τ50 resolution (25 steps; several CIs degenerate because
  all seeds tie), and a 100-step warmup comparable to τ50. NormSGD diverged late in G1 (final
  L_π huge) even though it reached the tail early. Capacity floor at N=16d.
- **Stability during the run.** A container restart and one crash (SVD on a diverged model)
  were handled by resumable jobs plus the logged fix. The fix does not change any
  non-diverged trajectory.
