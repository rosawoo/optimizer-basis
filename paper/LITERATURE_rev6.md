# Literature check for revision 6 (2026-12-22)

Checked on arxiv.org abstract and full-text pages. Not reachable from this environment: transformer-circuits.pub,
alignmentforum.org / lesswrong.com, doi.org, siam.org, jmlr.org, proceedings.neurips.cc.

| work | symmetry / group | optimizer side | matched-function starts | orbit projection | intervenes on Adam's proposed step | direction of axis drift | direct prediction comparison |
|---|---|---|---|---|---|---|---|
| Elhage et al. 2023 (privileged basis; not reachable here) | residual-stream rotations | attributes privileged basis to Adam's per-dimension normalizers | no | no | no | no | no |
| Caples & Neuhaus 2024 (not reachable here) | residual stream | Adam vs SGD in a small transformer | no | no | no | basis-aligned outliers under Adam | no |
| Singh 2026, arXiv:2608.05136 v2 (23 Nov 2026) | factored models (U,V)->(UQ,VQ), Q/K heads, LoRA | equivariance theorem; scalar-Adam and row-pooled moments | yes (gauge twins) | no | no | no (low-rank bias, twin divergence) | yes (logit distance) |
| Shirodkar 2026, arXiv:2606.29176 v1 | logit shift, ReLU rescaling, norms, per-head O(d) | new optimizer (DDC): orbit-split second moments, horizontal re-projection | no | yes (Lyapunov eq., Frobenius for rotations) | no (changes state/conditioning of a new optimizer) | measures dead-direction axis alignment as an outcome | no |
| Li, Wen, Lyu 2025, arXiv:2511.02773 (NeurIPS 2025) | none (minimizer manifold) | slow SDE; 1-beta2 = Theta(eta^2); label noise -> tr(Diag(H)^{1/2}) | no | no | no | no | no |
| Zhai et al. 2020, arXiv:1906.02435 (JMLR 21) | O(n) | static l4 maximization; maxima at signed permutations | no | no | no | n/a | no |
| Marcotte, Gribonval, Peyre 2024, arXiv:2405.12888 (ICML 2024) | general | continuous-time momentum flows; time-dependent conservation laws | no | no | no | no | no |
| Zhang et al., arXiv:2410.19964 (NeurIPS 2025) | random parameter rotations | Adam degrades under random rotations | no | no | no | no | no |
| this paper | hidden O(m), tied linear-hidden TMS; joint O(m) in untied model | Adam vs. Adam with its proposed step's orbit part removed/reversed/randomized | yes | yes (Frobenius; standard quotient geometry) | yes | yes (signed) | yes |

Massart & Absil (SIMAX 2020) could not be checked here (no arXiv version found); we cite the projection as standard
quotient geometry without a proposition number. Full verified BibTeX notes: see the git history of this file's commit.
