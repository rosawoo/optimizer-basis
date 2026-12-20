# Claim-to-evidence table (revision of 2026-12-20)

Status key:
- **confirmatory-old**: a prediction preregistered in `plans/PLAN.md` or `plans/CONFIRMATORY.md`, with its verdict as originally recorded.
- **confirmatory-new**: a primary test in `plans/PROTOCOL_v3.md`. That protocol was written by us after pilots and pushed before any final-seed run. It is **not** an external preregistration.
- **post hoc**: an analysis of existing data done during this revision.
- **exploratory**: a new run on new seeds that was not in any protocol.

All intervals are 95% unless stated otherwise. Ã is normalized alignment against the exact Haar null f(m).

| # | Claim in the paper | Evidence (file) | Numbers | Status |
|---|---|---|---|---|
| 1 | The Haar mean of feature localization is f(m) for any nonempty set of nonzero columns selected by a rotation-invariant rule. | Lemma 1 (App. A); `analysis/theory/haar_null.py` → `results/audit/haar_null.json` | f(10)=0.37998, f(20)=0.24582, f(40)=0.15233. The 64-rotation estimate is unbiased; its error SD in Ã is 0.0035 (m=10) and 0.0022 (m=20). | theorem + numerical check |
| 2 | Equivariant optimizers and rotated-frame Adam sit at the null. | `results/confirm_analysis.json` gates G1/G2; Study 1 A-P0 | Within 0.006 (Study 2) and 0.02 (Study 1) | confirmatory-old (pass) |
| 3 | Adam's alignment changes sign: negative when η and T are small, positive when they are large. | `results/audit/confirm_runs.csv`, `results/audit/confirm_audit.json` | Contrast +0.519 [0.511, 0.527] on retained runs, configurations weighted equally at 1/6; all runs +0.510 [0.498, 0.520]; leave C2 out +0.416 [0.408, 0.425]; 6/6 configurations reverse | P1 **failed** its preregistered rule (the void C2 cell). The estimates are post hoc sensitivity analyses. |
| 4 | Near-one alignment happens only at n/m=2 and consists of antipodal pairs rotated into a signed permutation. | `results/audit/confirm_runs.csv` (pair columns); Fig. 3 | C2 and C6 have 20 pairs in every high cell; n/m=4 configurations have 0. Signed neuron selectivity 0.998 vs unsigned 0.43 (C6). | post hoc |
| 5 | Localization can flip an interpretability conclusion. | `results/protocol_v3_summary.json` → `labelling_example` | C6 seed 3000: unsigned labelling 20/40 features; signed 40/40 (top share 0.998); rotated copy 32 (top share 0.27) | post hoc illustration |
| 6 | n/m matters more than width. | `results/width/analysis.json` | n/m=2: 0.98, 0.87, 0.61 at m=10, 20, 40; n/m=4: 0.14, 0.12, 0.02. At m=40, n/m=2 also drops features (67/80 covered). | exploratory (Study W) |
| 7 | Adam rotates Haar-rotated copies of one function toward the axes (I-1). | `results/intervene_final/analysis.json`, `geometry.csv` | Rise C2 0.288 [0.279, 0.299]; C1 0.034 [0.030, 0.038]; Holm p<1e-10 | confirmatory-new (pass) |
| 8 | In C2 this motion lies along the symmetry orbit (I-2). | same | E_P 0.0011 [0.0008, 0.0015]; prediction change 0.021 vs 0.019 under SGD; Gram change 0.035 vs 0.034 | confirmatory-new (pass in C2) |
| 8b | In C1 the stability condition holds. | same | E_P 0.022 [0.003, 0.046] exceeds 0.02; prediction change 0.085 | confirmatory-new (**fails**, reported) |
| 8c | At high continuation rates the geometry reorganizes. | same | E_P 0.23 (C1) / 0.82 (C2); Gram change 0.41 / 0.98 | protocol secondary |
| 9 | At matched η, minibatch noise around the exact full gradient raises alignment (N-1, N-2). | `results/noise_final/analysis.json`, `runs.csv` | D(λ=1 − λ=0): C1 0.129 [0.114, 0.145]; C2 0.377 [0.327, 0.421]; both CIs above their SESOI | confirmatory-new (pass) |
| 10 | Noise is not necessary for alignment. | `results/noise_followup/runs.csv` | Full-batch (λ=0) at η=0.128: C2 median Ã 0.196 with loss 4e-4; C1 0.014 | exploratory |
| 11 | Noise also changes step size. | `results/noise_final/runs.csv` (`upd_mean`) | Update norm λ=0 vs λ=1: C1 0.015 vs 0.114; C2 0.020 vs 0.065 | measured. Limits the interpretation of claim 9. |
| 12 | Large ε drives Ã toward 0 because Adam approaches SGD, not because learning stops. | `results/audit/eps_check.json` | At the selected learning rates, update RMS is 0.7–1.1e-3 for every ε and loss is unchanged. At a fixed lr of 0.032 and ε=1, learning stalls. | exploratory |
| 13 | The two ε=1e-8 values differ because of learning rate. | `results/audit/confirm_audit.json` (eps) | −0.005 at η=0.032 vs −0.064 at η=0.008. Every ε selected its grid minimum. The sequence is not strictly monotone. | post hoc |
| 14 | P5 statistics are relabelled. | `results/audit/confirm_audit.json` (P5) | The reported "0.87" is Spearman against ln η²T (exact p=0.0021). The reported "p<1e-4" is the bootstrap p of the +0.069 contrast. Endpoint gap +0.028, paired CI [−0.002, 0.065]: not equivalent within ±0.03. | post hoc correction |
| 15 | The clock exponent a≈2 is not supported. | `results/confirm_analysis.json` | â=1.375 [1.30, 1.45]; P2 refuted and void | confirmatory-old (refuted) |
