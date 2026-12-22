# Protocol v6b: joint orbit-tangent removal in the untied encoder-decoder

Written 2026-12-22 after a two-checkpoint pilot (seeds 9900-9901, `results/untied_rm_pilot*`) and before any run on the
checkpoints below. Status: frozen at the commit that adds this file; not externally registered.

## Design (fixed now)
- Model and base training as `src/untied.py` (n=40, m=20, S=0.99, importance 0.97^i, B=512; Adam 0.064 for 6k steps).
- Continuation (`src/untied_removal.py`): four Haar copies (Q, from Generator(seed+666666)) of each checkpoint, shared by
  all arms; reset optimizer state; eta 0.016, warmup 200, cosine to 0.1 over 12k steps; shared batch stream
  (Generator(seed+444444)); arms adam, tanrm_n, tanrm, tanrev_n, adam_alt (stream seed+444445), scalv.
- Joint tangent: Z = [E, D^T], Omega S + S Omega = dZ Z^T - Z dZ^T, S = Z Z^T (Frobenius metric on (E, D)); only the
  orthogonal part of the GL(m) symmetry is removed. Bias step unchanged. Norm-kept arms rescale to the arm's own current
  proposal norm; if the residual norm is below 1e-8 of the proposal the residual is applied unscaled.
- Checkpoints 9910-9925 (never used). Unit: checkpoint (mean over its 4 copies). 10,000-resample bootstrap.

## Primary outcomes (Holm over the two)
1. Encoder transfer: Adam minus tanrm_n in the 12k-step change of encoder-column normalized alignment.
   One-sided paired t-test > 0; smallest effect of interest 0.05. Supported if Holm p < 0.05 and the 95% lower bound > 0.05.
2. Functional comparison: F = pair(tanrm_n) - pair(adam_alt), where pair is the prediction disagreement with the paired
   Adam copy on 16,384 probe inputs divided by the start's prediction norm. One-sided t-test F < 0. Supported
   ("removal changes predictions less than resampling the batch stream") if Holm p < 0.05 and the 95% CI excludes 0.
Pilot (n = 2): encoder contrast 0.220, 0.234; decoder 0.123, 0.114; F -0.017, -0.015.

## Secondary (reported, no decision)
Decoder-row alignment contrast; reversed and unscaled arms; scalar arm; passive exact replay; product drift from start
and between arms (D E); held-out loss on an independent 16,384-input set; coverage (diag(DE)+b >= 0.5); factor norms and
condition numbers; per-factor cumulative step length; tangent share of the squared proposal; rescaling factors.
The pilot already shows product drift near 1 between any two arms, including two Adam streams; this is reported as is.

## Exclusions, stopping, compute
No exclusions. One run. Cap 2.5 CPU-h (expected about 1.2).
