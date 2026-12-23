# Literature and novelty audit, revision 8 (2026-12-23)

Scope: every entry of `paper/refs.bib`, the seven priority sources named in the audit request, and a search for
closer recent work. Supersedes `LITERATURE_rev6.md` (kept unchanged). Nothing below was filled in from memory:
each field is marked **verified** (read on the primary source or an official listing in this session) or
**unverified** (source unreachable from this environment; the existing bib value is left as is and flagged).

## 0. Access log

| host | status | used for |
|---|---|---|
| arxiv.org (abs, html, pdf, search) | reachable | titles, authors, version histories, comments/journal-refs, full texts |
| icml.cc | reachable | ICML 2018, 2024 and 2026 paper listings |
| transformer-circuits.pub | **blocked by proxy** | Elhage et al. 2023 could not be opened |
| alignmentforum.org, lesswrong.com | **blocked by proxy** | Caples & Neuhaus 2024 could not be opened |
| proceedings.mlr.press, openreview.net, jmlr.org | **blocked by proxy** | DAS published venue, ICLR venues, JMLR volume could not be checked |
| kellerjordan.github.io; github.com repo pages | **blocked / 403** | Muon blog and code-repo citation blocks could not be checked |

Search method: arXiv keyword search (abstract/title fields; not full text) plus forward/backward reference chasing
from Singh (2026), Shirodkar (2026), Silverstein et al. (2026) and He et al. (2024), plus title scans of the ICML
2026 accepted-paper list (6,628 titles). This is not exhaustive; Google Scholar, Semantic Scholar and OpenReview
were not available, so citing-work search for the blog posts was impossible.

## 1. Verified-reference table for `refs.bib`

| key | title / authors / year on primary source | version / venue evidence | status | action |
|---|---|---|---|---|
| elhage2022tms | Toy Models of Superposition; 16 authors exactly as in bib; arXiv:2209.10652 v1 (21 Sep 2022) | arXiv only (comment points to transformer-circuits) | verified | none |
| elhage2023privileged | Privileged Bases in the Transformer Residual Stream | source blocked. Author list "Nelson Elhage, Robert Lasenby, Christopher Olah, 2023" is corroborated only secondarily by He et al. (NeurIPS 2024, ref. [14]) | **unverified** | keep the VERIFY comment; reword it (Sec. 1b) |
| caples2024adam | Adam Optimizer Causes Privileged Basis in Transformer LM Residual Stream | source blocked; the request calls it an Alignment Forum post, the bib says LessWrong. Neither, nor the second author's first name, nor the date, could be checked. No arXiv version found | **unverified** | keep VERIFY; do not state specifics beyond "Adam vs SGD in a small LM" until checked |
| singh2026loss | The Loss Does Not See the Basis, but Adam Does; Devender Singh; arXiv:2608.05136 | v1 5 Aug 2026, **v2 23 Nov 2026 is the latest** ("revised and expanded") | verified | none (note={version 2} is correct) |
| shirodkar2026dead | Dead-Direction Conditioners: Gauge-Equivariant Preconditioning for Deep Networks; Tejas Pradeep Shirodkar; arXiv:2606.29176 | v1 only (28 Jun 2026), 69 pp. | verified | none; but the text's description is incomplete (Sec. 3) |
| geiger2023das | Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations; Geiger, Wu, Potts, Icard, Goodman | v1 5 Mar 2023 … **v4 21 Feb 2024**; no journal-ref on arXiv; published venue not checkable (PMLR blocked) | verified (arXiv) | optional: note v4 |
| arora2026sparse | Language Model Circuits Are Sparse in the Neuron Basis; Arora, Wu, Steinhardt, Schwettmann; arXiv:2601.22594 | v2 11 Jun 2026, comment "ICML Spotlight, camera-ready"; listed at icml.cc/virtual/2026/poster/64312 | verified | **change to ICML 2026** (BibTeX below); **change how it is cited** (Sec. 5) |
| li2025adamsharp | Adam Reduces a Unique Form of Sharpness: Theoretical Insights Near the Minimizer Manifold; Li, Wen, Lyu; arXiv:2511.02773 | arXiv journal-ref: NeurIPS 2025 | verified | add eprint |
| zhang2026finegrained | Fine-Grained Analysis of Adam's Implicit Bias Near the Minimizer Manifold; Kaixin Zhang, Haodong Wen, Xinghan Li, Kaifeng Lyu; arXiv:2612.00236 v1 (30 Nov 2026) | arXiv only | verified | none (not cited in text) |
| he2024outlier | Understanding and Minimising Outlier Features in Neural Network Training; He, Noci, Paliotta, Schlag, Hofmann; arXiv:2405.19279 | v2 comment "NeurIPS 2024 camera ready" | verified | add eprint; **consider citing in text** (Sec. 2) |
| zhang2024rotation | Understanding Adam Requires Better Rotation Dependent Assumptions; 8 authors as in bib; arXiv:2410.19964 | v3 comment "Published at NeurIPS 2025" | verified | none (key says 2024, year field 2025 is right) |
| jordan2024muon | Muon blog post | blog and GitHub blocked | **unverified** | keep; author list unchecked |
| kunstner2023noise | Noise Is Not the Main Factor Behind the Gap Between SGD and Adam on Transformers, but Sign Descent Might Be; Kunstner, Chen, Lavington, Schmidt; arXiv:2304.13960 | arXiv has no venue; ICLR 2023 not checkable here | title/authors verified; venue **unverified** | entry type is wrong (`@article` with `journal={ICLR}`); fix type, keep venue flagged |
| bernstein2018signsgd | signSGD: Compressed Optimisation for Non-Convex Problems; Bernstein, Wang, Azizzadenesheli, Anandkumar; arXiv:1802.04434 | present in icml.cc ICML 2018 schedule | verified | none |
| kingma2014adam | Adam: A Method for Stochastic Optimization; Kingma, Ba; arXiv:1412.6980 | arXiv comment: ICLR 2015 | verified | none |
| malladi2022sde | On the SDEs and Scaling Rules for Adaptive Gradient Algorithms; Malladi, Lyu, Panigrahi, Arora; arXiv:2205.10287 (v3) | venue not on arXiv | title/authors verified; NeurIPS 2022 **unverified** | none (not cited in text) |
| li2021zeroloss | What Happens after SGD Reaches Zero Loss? --A Mathematical Framework; Li, Wang, Arora; arXiv:2110.06914 | arXiv comment: ICLR 2022 | verified | none |
| xie2024linf | Adam Exploits ℓ∞-geometry of Loss Landscape via Coordinate-wise Adaptivity; Xie, Mohamadi, Li; arXiv:2410.08198 (v3 Jun 2025) | venue not on arXiv | title/authors verified; ICLR 2025 **unverified** | add eprint |
| jermyn2022engineering | Engineering Monosemanticity in Toy Models; Jermyn, Schiefer, Hubinger; arXiv:2211.09169 | arXiv only | verified | none (not cited in text) |
| brown2023privileged | On Privileged and Convergent Bases in Neural Network Representations; Brown, Vyas, Bansal; arXiv:2307.12941 | comment: ICML 2023 HiLD workshop | verified | optional note; not cited in text |
| vyas2025soap | SOAP: Improving and Stabilizing Shampoo using Adam; 8 authors as in bib; arXiv:2409.11321 | venue not on arXiv | title/authors verified; ICLR 2025 **unverified** | none (not cited in text) |
| devarda2026partially | Partially canonical axes in large language model representations; de Varda, D'Elia, Tuckute, Fedorenko, Khosla; arXiv:2611.26920 v1 (20 Nov 2026) | arXiv only | verified | none |
| marcotte2024momentum | Keep the Momentum: Conservation Laws beyond Euclidean Gradient Flows; Marcotte, Gribonval, Peyré; arXiv:2405.12888 | arXiv comment "Accepted to ICML 2024"; icml.cc/virtual/2024/poster/33401 | verified | none |
| zhai2020l4 | Complete Dictionary Learning via ℓ⁴-Norm Maximization over the Orthogonal Group; Zhai, Yang, Liao, Wright, Ma; arXiv:1906.02435 (v4 Apr 2021) | JMLR blocked | title/authors verified; JMLR 21 (2020) **unverified** | add eprint |

No title or author mismatch was found in any reachable entry. Eleven entries are in `refs.bib` but not cited in the
text (`zhang2026finegrained, he2024outlier, jordan2024muon, kunstner2023noise, bernstein2018signsgd,
kingma2014adam, malladi2022sde, li2021zeroloss, jermyn2022engineering, brown2023privileged, vyas2025soap`);
they will not appear in the bibliography without `\nocite`. Adam itself (kingma2014adam) is never cited; add it at
first mention of Adam.

### 1a. Corrected BibTeX (only fields verified in this session are added)

```bibtex
@inproceedings{arora2026sparse,
  title={Language Model Circuits Are Sparse in the Neuron Basis},
  author={Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  booktitle={International Conference on Machine Learning},
  year={2026},
  note={arXiv:2601.22594}}

@inproceedings{li2025adamsharp,
  title={Adam Reduces a Unique Form of Sharpness: Theoretical Insights Near the Minimizer Manifold},
  author={Li, Xinghan and Wen, Haodong and Lyu, Kaifeng},
  booktitle={Advances in Neural Information Processing Systems},
  year={2025},
  note={arXiv:2511.02773}}

@inproceedings{he2024outlier,
  title={Understanding and Minimising Outlier Features in Neural Network Training},
  author={He, Bobby and Noci, Lorenzo and Paliotta, Daniele and Schlag, Imanol and Hofmann, Thomas},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024},
  note={arXiv:2405.19279}}

% Venue (ICLR 2023) could not be verified here: keep as an arXiv preprint until checked on OpenReview.
@article{kunstner2023noise,
  title={Noise Is Not the Main Factor Behind the Gap Between {SGD} and {Adam} on Transformers, but Sign Descent Might Be},
  author={Kunstner, Frederik and Chen, Jacques and Lavington, Jonathan Wilder and Schmidt, Mark},
  journal={arXiv preprint arXiv:2304.13960},
  year={2023}}

% Optional eprint notes (venues left as in the current file, flagged unverified):
%   xie2024linf: add note={arXiv:2410.08198}
%   zhai2020l4:  add note={arXiv:1906.02435}
%   geiger2023das: add note={version 4}
```

### 1b. Replacement VERIFY comments

```bibtex
% VERIFY BEFORE SUBMISSION: transformer-circuits.pub blocked in rev6 and rev8. Author list matches the
% citation in He et al. (NeurIPS 2024, ref. [14]) but has not been checked on the primary page.
% VERIFY BEFORE SUBMISSION: lesswrong.com and alignmentforum.org blocked in rev6 and rev8. Platform
% (LessWrong vs. Alignment Forum), second author's first name and date are unchecked.
```

## 2. Primary-source notes for the priority works

**Elhage et al. 2022, Toy Models of Superposition** (arXiv:2209.10652 v1). Section "Privileged vs Non-privileged
Bases" defines the term. Section "Superposition in a Privileged Basis" opens by stating that the ReLU-output model
`ReLU(WᵀWx+b)` has no privileged basis because `(OW)ᵀ(OW)=WᵀW`, so `W'=OW` is "an identical model"; the paper
then adds a hidden ReLU (`h=ReLU(Wx)`) to obtain one. Antipodal pairs: "The Geometry of Superposition" and
"Superposition and Learning Dynamics". The arXiv text never names the optimizer (the only "Adam" string is an
acknowledged person). Consequence for us: TMS supplies the exact symmetry and the antipodal-pair geometry, and it
never claims the hidden basis of the linear-hidden model is meaningful.

**Elhage, Lasenby, Olah 2023, Privileged Bases in the Transformer Residual Stream.** Not reachable. Secondary
reading only, from He et al. 2024: Elhage et al. found outlier features persist without trainable norm parameters,
concluded that "the blame likely lies with the diagonally adaptive Adam", and showed a random-rotation result
similar to He et al.'s Fig. 8. The paper's sentence "attributed privileged bases in transformers to Adam's
per-dimension normalizers" agrees with that secondary description. It cannot be checked further here.

**Caples & Neuhaus 2024.** Not reachable; no arXiv version found. The paper's description ("basis-aligned residual
activations with Adam but not SGD") is unchecked.

**Singh 2026, arXiv:2608.05136 v2 (23 Nov 2026).** Factored model `L(U,V)=f(UVᵀ)`, gauge `(U,V)→(UQ,VQ)`
(Sec. 2, Def. 2.1). Prop. A.1: GD and any fixed linear combination of past gradients (momentum), scalar-Adam, Muon
and Shampoo are equivariant. Prop. 3.1: no fixed coordinatewise nonlinearity is equivariant. Thm 3.2 (after Villar
et al. 2021): memoryless equivariant rules are exactly `H(GGᵀ)G`. Cor. 3.3: norm-based test (spectral passes, ℓ∞
fails). Thm 3.4/Lemma A.6: transfer to gradient-flow paths. Prop. A.7: balancedness drift under diagonal
preconditioning. Sec. 5: attention Q/K "gauge twins" split at step 1 under Adam, with identity, 1e-7 noise and
different-init twins as controls; their `W_QᵀW_K` end 56% apart; Procrustes-aligned merging costs +0.052 nats;
LoRA twins also split. App. E.3/Table 12: Adam is exactly equivariant under signed permutations, not dense
rotations. App. E.6/E.7: Adam-p anisotropy dial and a row-pooled equivariant control. **Singh never measures
localization, axis alignment, neuron readouts or interpretability outcomes, and never edits the orbit component
of a step.** Outcomes are recovery error, effective rank and merge cost.

**Shirodkar 2026, arXiv:2606.29176 v1.** A new optimizer (DDC). Sec. 2.2: Adam's `1/√v̂` is equivariant only for
permutation actions, and the per-head `O(d_head)` attention rotation is the non-abelian case. Sec. 3.1, Eq. (1):
split the gradient by `ρ`-orthogonal projectors, use per-coordinate Adam on the horizontal part with an outer
re-projection `Π_H(·)`, and an orbit-collapsed scalar second moment on the vertical part. Its "Vertical mode"
paragraph defines **DDCAdam-frozen (zero vertical update)**. App. A.2, **Lemma 10**, gives a closed form for
per-coordinate Adam's vertical leakage on the rotation gauge: `leak = (p̄_Q−p̄_K)Asym(g_QᵀW_Q) + Asym(S^Q+S^K)`,
where `S_rs = m·Cov_i(P̃_ir, g_ir W_is)`. The orbit projection is a Lyapunov solve (Lemma 25, App. A.6). Remark 12
gives cumulative drift `O_T = exp(Σ η A_t)+O(η²)`. Sec. 5.5: toggling the projection with fixed init and batches
moves the query weights by 0.122 along the gauge mode. **Sec. 5.4/Fig. 7 (Muon base, modular addition): the
gauge-projected run's "dead basis aligns with the coordinate axes at 0.889 against the matched Muon's 0.718."**
That is a case where *removing* orbit motion goes with *more* axis alignment. It uses a different base optimizer,
a different object (the dead basis) and a different metric, so it does not contradict our tied-TMS result, but a
reviewer may raise it.

*By our reading*, when the loss is exactly invariant the Frobenius gradient is already horizontal (`GWᵀ`
symmetric). So `Π_V g = 0`, `v̂^H` equals Adam's `v̂`, and the generic DDCAdam-frozen update of Eq. (1) reduces to
`Π_H(Adam step) = H`. That is our **unscaled** tangent-removed arm. Shirodkar's rotation-gauge experiments use
other `v̂` constructions (default `body_frame_topk`), so the experiments differ, but the update rule does not.

**Geiger et al. DAS, arXiv:2303.02536 v4.** Distributed interchange interventions on a learned orthogonal rotation
of a hidden layer (Sec. 3.4–3.5, Def. 4; App. C on the learned rotation matrix). Sec. 3.4 gives a toy linear network
where localist (neuron-aligned) alignment fails and a rotated alignment succeeds. Sec. 4 (Table 1) compares
learned distributed alignments with the closest localist (signed-permutation) alignment. This is the standard
reference for the claim that interchange-intervention results depend on the basis.

**Arora et al. 2026, arXiv:2601.22594 v2 (ICML 2026).** Circuits are scored by **mean ablation** of the complement
(Sec. 3.2, Eqs. 1–4: faithfulness and completeness), with nodes ranked by Integrated Gradients or RelP
attribution. This is not source-to-base activation patching. Sec. 5.1/Fig. 1: MLP activations give circuits about
100× smaller than MLP outputs. Footnote 3 hypothesizes that this is because activations are a privileged basis "due
to the element-wise nonlinearity". App. F analyses attribution spread. There is no random-rotation baseline and no
optimizer comparison.

**Li, Wen, Lyu 2025 (NeurIPS 2025).** Thm 4.1 gives a slow SDE for adaptive methods with `1−β₂=Θ(η²)`. Sec. 5.1 and
Table 1: under label noise Adam (β₁=0) minimizes `tr(Diag(H)^{1/2})`, against SGD's `tr(H)`. Sec. 5.2: in diagonal
nets this gives a sparsity bias. Sec. 6, Figs. 3–4: in deep matrix factorization, which is rotation-symmetric, Adam
ends at larger `tr(H)` and smaller `tr(Diag(H)^{1/2})`. They do not relate the regularizer to localization or
hidden-basis orientation.

## 3. Closer recent work not in `refs.bib`

| work (verified on arXiv) | what it does that touches us | must cite? |
|---|---|---|
| Silverstein, Kunin, Shyam 2026, *Symmetry Breaking in Transformers for Efficient and Interpretable Training*, arXiv:2601.22257 v1 | Sec. 3.2: Q–K and V–O `O(d_head)` symmetries, with generators being skew matrices; Eq. (10) gives the conserved Noether currents (angular momenta). Fig. 2 caption: zero-initialized SGDM "conserves zero angular momentum". They add unlearned query/value biases to break the symmetry, and Sec. 5.2 reports interpretable `b_Q` alignment | **yes**. Our Lemma 2 (`Λ_{t+1}=βΛ_t`, zero tangent from `M_0=0`) is the discrete counterpart of their statement. It is also the attention representation any transformer extension would test |
| Tanaka & Kunin 2021, *Noether's Learning Dynamics: Role of Symmetry Breaking in Neural Networks*, arXiv:2105.02716 (NeurIPS 2021, journal-ref) | Sec. 2.2: "kinetic symmetry breaking", where the learning rule's metric breaks a symmetry of the loss. Sec. 3 (NLD) has a term for non-Euclidean geometry, and the rotation-symmetry term vanishes only under the Euclidean metric | **yes**. This is the general framework behind "Adam's metric differs from the readout metric" |
| Kunin et al. 2021, *Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics*, arXiv:2012.04728 (ICLR 2021) | symmetry implies gradient/Hessian constraints and conservation laws; finite learning rates break them | yes (one clause) |
| Zhang 2026, *PolarAdamW*, arXiv:2605.07067 | proves Muon's polar step is Schur-gauge-equivariant and AdamW's is not | optional |
| Lau & Su 2026, *Symmetry-Compatible Principle for Optimizer Design*, arXiv:2605.18106 v5 | symmetry-equivariant optimizer design per block | optional |
| DePavia, Charisopoulos, Willett 2025, *How do simple rotations affect the implicit bias of Adam?*, arXiv:2510.23804 | small data rotations flip Adam's richness bias | optional; it sits next to zhang2024rotation |
| Shirodkar 2026, *Dead Directions: Geometric Singular Learning*, arXiv:2606.05957 v2 | precursor to DDC; quotient-rate theory | no |
| Xie & Li 2024, *Implicit Bias of AdamW: ℓ∞ Norm Constrained Optimization*, arXiv:2404.04454; Zhang, Zou, Cao 2024, *The Implicit Bias of Adam on Separable Data*, arXiv:2406.10650 | Adam as smoothed SignGD; max-ℓ∞-margin limits | yes, for the sign lemma (Sec. 4, row 6) |
| Bird 2025, *The Spotlight Resonance Method*, arXiv:2505.13471 (ICLR 2025 Re-Align workshop) | claims activation functions directly cause axis alignment to the privileged basis | yes, as the competing architectural explanation (our model has no hidden nonlinearity) |
| Ghosh, Yu, Warmuth, Bartlett 2026, *Hard labels sampled from sparse targets mislead rotation invariant algorithms*, arXiv:2603.20967 (ICML 2026 list) | rotation-invariant vs non-invariant algorithms on sparse targets | optional context |
| Talukder et al. 2026, arXiv:2605.09160; Siu et al. 2026 (COLM 2026), arXiv:2610.06903 | other mechanisms for a privileged basis (Matryoshka), and residual-dimension sparsity of refusal steering | no |

Searches for an earlier paper that (a) edits plain Adam's proposed step by its orbit component, (b) measures signed
feature localization, or (c) runs neuron-level readouts on function-identical replays found none. This rests on
keyword search, not full-text search.

## 4. Novelty table

| candidate contribution | closest prior (location) | what we add | what would defeat the novelty claim |
|---|---|---|---|
| **Signed online edit of Adam's proposed step** (remove/reverse/half/random tangent, norm-matched, forked from one uninterrupted run) | Shirodkar 2026, Sec. 3.1 Eq. (1) "DDCAdam-frozen" (zero vertical update) and the projection toggle in Sec. 5.5/Remark 12. For an exactly invariant loss and the Frobenius metric, DDCAdam-frozen equals our *unscaled* removal arm (our reading). Singh 2026 App. E.6–E.7 changes the preconditioner, not the step's orbit component | The edit is used as a **causal intervention** on an interpretability outcome, not as an optimizer. It is signed (reversal, ±half, random-direction control), norm-matched, forked at 1.5k–12k from saved full state, replicated over 16 lineages × 3 configs, and its outcome is localization plus neuron readouts | A paper reporting DDC-frozen or an equivalent projection against AdamW **with an axis-alignment/localization outcome in a rotation-symmetric model**. Shirodkar's Sec. 5.4 axis-alignment number (Muon base, 0.889 vs 0.718, higher under projection) is the nearest such result, and its direction is opposite. Say plainly that the removal update is an instance of a projection already proposed; claim only the signed causal design and the outcome |
| **Offline function-identical replay** (aligned and reversed replays of Adam's path) | Singh 2026 Sec. 5/App. E.3: gauge, identity and noise twins started at rotated copies, plus Procrustes-aligned merging (Sec. 5, App. E.4). Silverstein 2026 Fig. 2 (toy) | A whole *trajectory* re-oriented step by step with an exact Gram match at every recorded step and Adam's step lengths (reversed replay). It isolates orientation along one fixed path, where Singh's twins compare two independent Adam runs | A prior per-step Procrustes de-rotation of a recorded trajectory used to compare readouts. None was found. Novelty is methodological and modest, since the replay is a post-hoc diagnostic, not an optimizer |
| **Patching consequence** (K90 = 1.3 vs 8.7 at identical function; Prop. 1, R(S) = column mass) | DAS (Geiger et al.), Sec. 3.4 toy example and Sec. 4 localist vs distributed alignment: neuron-aligned interventions can fail where a rotated basis succeeds. Arora et al. 2026 Sec. 5.1: neuron sparsity differs between privileged (MLP activations) and non-privileged (MLP outputs) sites. de Varda et al. 2026: native axes beat random rotations | Ties the neuron count of a causal intervention to the *optimizer's trajectory* at an exactly fixed function. Supplies an ideal-frame closed form (1 vs ⌈0.9m⌉ vs ≈0.445m for Haar) and dense-probe invariance as the control | The basis dependence of patching is **not** new (DAS). Only the attribution to the optimizer, with exact function matching, is. A reviewer can call Prop. 1 an elementary corollary of DAS-style reasoning, so present it as a calibration tool |
| **Untied transfer** (joint `O(m)` tangent of `[E, Dᵀ]`) | Shirodkar 2026 Lemma 10 and Lemma 25: the same Lyapunov-projected rotation gauge for Q/K and V/O pairs. Singh 2026 Sec. 5: Q/K gauge twins | The localization effect persists in a two-factor model with an extra `GL(m)` symmetry. Prediction stability does not (contrast not supported) | An existing measurement of axis alignment under a joint-tangent edit in an encoder–decoder. None was found. Claim it as a scoped replication, not as generality |
| **Curvature counterfactual** (penalty that changes local curvature at fixed first steps, with a predicted steering direction) | Li, Wen, Lyu 2025, Sec. 5.1/Table 1 (`tr Diag(H)^{1/2}`) and Sec. 6 (matrix factorization); Zhang et al. 2026 (other β₂ scalings); Shirodkar Lemma 10(iii) (leakage set by the covariance of preconditioner variation with `g ⊙ W`) | An interventional test that Adam's orbit motion follows a concave diagonal-curvature proxy in a symmetric model, with a scalar-Adam null | The theory is theirs, with assumptions (label noise, `1−β₂=Θ(η²)`, near the manifold) that are not verified here. Lemma 10(iii) already gives a one-step formula for the leakage direction. If that covariance predicts the windowed rotation as well as Φ, the curvature proxy adds nothing beyond a known identity. **Run that comparison before claiming directional prediction** |
| **Sign lemma** (sign-like steps `±a·sign(w)`: shrinking raises max-share localization, growing lowers it, until a sign change) | Adam as smoothed SignGD and ℓ∞ geometry: Xie & Li 2024, Zhang–Zou–Cao 2024, Xie et al. 2025, Kunstner et al. 2023, Bernstein et al. 2018. Li–Wen–Lyu Sec. 5.2: sparsity bias in diagonal nets | A two-line derivative of `φ(w)` along `±sign(w)`, used to explain early anti-alignment | This is an elementary calculation, and a reviewer may call it folklore. No exact prior statement was found, but it should be called an "observation", not a contribution. It also covers only isolated columns: the paper's own data show the sign approximation barely beats the majority sign (69% vs 65%) |
| Lemma 2 (conserved angular momentum, `Λ_{t+1}=βΛ_t`) | Silverstein et al. 2026 Eq. (10), Fig. 2; Marcotte et al. 2024; Kunin et al. 2021; Singh Prop. A.1(1) | discrete-time statement with an exact decay factor | Already a near-restatement. Cite all three and claim no priority |

## 5. Recommended wording changes

1. **Closest-prior paragraph (Intro).** Replace "\citet{shirodkar2026dead} projects updates onto and off symmetry
   orbits with a Lyapunov equation to build a new, gauge-equivariant preconditioner. We do not propose an
   optimizer." with: "\citet{shirodkar2026dead} projects updates onto symmetry orbits with a Lyapunov equation,
   gives a closed form for the orbit component of coordinatewise Adam's step on the attention rotation gauge
   (his Lemma 10), and builds an equivariant optimizer, one variant of which zeroes the orbit update. For an
   exactly invariant loss that variant coincides with our unscaled removal arm. We use the edit as a signed,
   norm-matched intervention on ordinary Adam and measure its effect on localization and on neuron-level
   readouts." Add that his Sec. 5.4 reports higher axis alignment under the projected Muon variant.
2. **Add Silverstein et al. 2026 and Tanaka & Kunin 2021** to the closest-prior paragraph, and to Lemma 2 ("This is
   a discrete analogue of the conserved angular momenta of attention rotations \citep{silverstein2026symmetry} and
   of conservation laws of momentum flows \citep{marcotte2024momentum,kunin2021neural}"). After "the tangent
   therefore measures how Adam's metric differs from the one in which we read neurons", add "an instance of
   kinetic symmetry breaking \citep{tanaka2021noether}".
3. **Activation patching citation.** "we use activation patching~\citep{geiger2023das,arora2026sparse}" overstates
   Arora et al., who use attribution plus mean ablation. Change it to "interchange interventions (activation
   patching) \citep{geiger2023das}; neuron-level circuit sparsity has recently been reported in language models
   \citep{arora2026sparse}". In the readout section add one sentence: "That a neuron-level intervention can fail
   where a rotated basis succeeds is the motivation of DAS \citep{geiger2023das}. What is new here is that the
   optimizer's trajectory selects which case an analyst meets, at an exactly fixed function."
4. **Contribution 3** ("The rotation changes neuron-level conclusions at a fixed function"): keep it. Drop any
   implication that the basis dependence of patching is itself new.
5. **Contribution 4 / Sec. 7 (direction):** until the comparison with Shirodkar's Lemma 10 covariance predictor
   is run, change "the rotation's direction follows smooth localization, and a controlled change of local
   curvature steers it as a concave diagonal-curvature proxy predicts" to "…steers it in the direction a concave
   diagonal-curvature proxy predicts (cosine ≈ 0.6). As a forecaster, curvature adds 0.02–0.04 to geometry." Cite
   Li–Wen–Lyu as the source of the functional, not as validation, since their assumptions are not checked.
6. **Sign lemma (App. Geometry):** call it "an elementary observation" and cite Xie & Li 2024 / Kunstner et al.
   2023 / Bernstein et al. 2018 for the sign-descent view of Adam.
7. **Elhage 2023 / Caples & Neuhaus:** neither source could be verified in rev6 or rev8. Until they are, keep their
   description to one clause each, and do not use "neither has a matched-function control" for Caples & Neuhaus
   (the statement is unchecked). Suggested: "\citet{elhage2023privileged} and \citet{caples2024adam} attribute
   basis-aligned residual-stream structure in transformers to Adam's per-coordinate normalizer."
8. **Competing explanation:** in the setup or scope paragraph, note that architectural nonlinearities also create
   privileged bases \citep{elhage2022tms,bird2025spotlight,arora2026sparse}. Our model has no hidden
   nonlinearity, so it isolates the optimizer and says nothing about their relative size in ReLU/MLP layers.
   Optionally cite He et al. 2024: non-diagonal preconditioning (SOAP/Shampoo) reduces outlier features, and
   normalization placement also matters.
9. **Priority language:** the current text claims no priority for the projection, the fourth-power criterion or
   antipodal pairs. Keep that, and add Lemma 2 and the removal update rule to the "no priority" list. Nowhere
   say or imply "first" or "the first to show that Adam's rotational update causes localization". The defensible
   claim is "a signed, function-controlled intervention study"; "first" cannot be supported by keyword search.
10. **Singh description:** accurate as written, but say "equivariant under the gauge of factored models
    $f(UV^\top)$ (Prop. A.1)" and add that Adam is exactly equivariant under signed permutations (his App. E.3),
    which justifies the "signed permutation of Adam" row of Table 3.

### New BibTeX entries (verified fields only)

```bibtex
@article{silverstein2026symmetry,
  title={Symmetry Breaking in Transformers for Efficient and Interpretable Training},
  author={Silverstein, Eva and Kunin, Daniel and Shyam, Vasudev},
  journal={arXiv preprint arXiv:2601.22257}, year={2026}}
@inproceedings{tanaka2021noether,
  title={Noether's Learning Dynamics: Role of Symmetry Breaking in Neural Networks},
  author={Tanaka, Hidenori and Kunin, Daniel},
  booktitle={Advances in Neural Information Processing Systems}, year={2021}, note={arXiv:2105.02716}}
@inproceedings{kunin2021neural,
  title={Neural Mechanics: Symmetry and Broken Conservation Laws in Deep Learning Dynamics},
  author={Kunin, Daniel and Sagastuy-Brena, Javier and Ganguli, Surya and Yamins, Daniel L. K. and Tanaka, Hidenori},
  booktitle={International Conference on Learning Representations}, year={2021}, note={arXiv:2012.04728}}
@article{xie2024adamw,
  title={Implicit Bias of {AdamW}: $\ell_\infty$ Norm Constrained Optimization},
  author={Xie, Shuo and Li, Zhiyuan}, journal={arXiv preprint arXiv:2404.04454}, year={2024}}
@article{zhang2024separable,
  title={The Implicit Bias of {Adam} on Separable Data},
  author={Zhang, Chenyang and Zou, Difan and Cao, Yuan}, journal={arXiv preprint arXiv:2406.10650}, year={2024}}
@misc{bird2025spotlight,
  title={The Spotlight Resonance Method: Resolving the Alignment of Embedded Activations},
  author={Bird, George}, year={2025},
  note={2nd Workshop on Representational Alignment, ICLR 2025. arXiv:2505.13471}}
@article{depavia2025rotations,
  title={How do simple rotations affect the implicit bias of {Adam}?},
  author={DePavia, Adela and Charisopoulos, Vasileios and Willett, Rebecca},
  journal={arXiv preprint arXiv:2510.23804}, year={2025}}
@article{zhang2026polaradamw,
  title={{PolarAdamW}: Disentangling Spectral Control and Schur Gauge-Equivariance in Matrix Optimisation},
  author={Zhang, Haozhou}, journal={arXiv preprint arXiv:2605.07067}, year={2026}}
```
(Xie & Li 2024 and Zhang–Zou–Cao 2024 may have later venues. None appears on arXiv, so they are left as preprints.)
