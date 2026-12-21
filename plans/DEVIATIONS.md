# Deviations log

- 2026-12-20 (before confirmatory runs): The pre-registration was revised per plans/CRITIQUE.md
  (see "REVISED PRE-REGISTRATION" in PLAN.md).
  - Disclosure: A-P1's direction (anti-alignment) was informed by the planner pilot (§0) and by
    the critic's c2 check (16 seeds, tuning-like settings). That is why A1 uses fresh
    evaluation seeds 100–131.
  - Disclosure: the critic's c1/c4 ReLU pilots informed the equivalence framing of A2.
- 2026-12-20, after the A1 core evaluation (sgdm/adam/adam_rotH/muon_polar files) was seen:
  - Observation: Adam's Ã depends strongly on lr, and its sign flips. At the tuned lr (0.032) Ã
    is near 0; it is negative at lower lr and positive at higher lr. The pre-registered ε sweep
    is anchored at the tuned lr, where Ã≈0, so it is weakly informative.
  - Added a POST-HOC exploratory ε sweep (scripts/run_A_explore.py) at lr=0.008 (anti-aligned
    regime) and lr=0.064 (aligned regime), on new seeds 200–215 with data_seed=3.
  - The pre-registered predictions and decision rules are unchanged and are reported as
    pre-registered. The lr-dependence is reported as an exploratory finding.
- 2026-12-20, after the full A analysis was seen: added POST-HOC exploratory E4–E6 to
  scripts/run_A_explore.py. E4: training length. E5: batch size / gradient noise. E6: ReLU
  models at higher Adam lr. All use new seeds 200–215 and are labelled exploratory in
  RESULTS.md.
  - Note on A-P0b: the pre-registered comparison used each arm's own tuned lr (Adam 0.032,
    Adam-rotH 0.016). Ã depends strongly on lr, so this compares different lrs. The rule is
    applied as written (REFUTED). A same-lr comparison is reported separately as exploratory.
- 2026-12-20: B1 tuning crashed when a high-lr spectral arm diverged, because SVD of NaN
  failed. Fix: diverged models are frozen (their gradient is zeroed) and scored as TR=0 and
  loss=inf, as pre-registered for NaN runs. Completed tuning files are unaffected (no
  divergence happens in them before the fix point) and were kept. The container also restarted
  once, which killed jobs; all jobs are resumable at file granularity.
- 2026-12-20, B2: the primary config G5 (N=1024) is capacity-floored for every arm tuned so far:
  SGD, Adam, Polar and Muon-NS5, all 8 lrs. Tail recall stays ≤0.03 and τ50 is censored at
  4000. Final L_π is 1.76 for all four at their best lr.
  - By the pre-registered rule (Polar censored on more than half the seeds), the B2 primary
    tests are INCONCLUSIVE (floored).
  - To save compute, the remaining 5 G5 arms and the G5 evaluation were NOT run. The G5
    floor is reported from the tuning seeds.
  - G1 and G3 (the pre-registered secondary B2 configs) are run as planned.

## Confirmatory study (plans/CONFIRMATORY.md)
- 2026-12-20 07:40 UTC, written while jobs were running and **before any confirmatory result was
  looked at** (no analysis had been run on results/confirm/):
  - Measured cost is above the plan's estimate. The C3 T=24000 job took 1029 s, not the ≈12 min
    planned. Projected total ≈ 1.6 CPU-h, against the 1.5 CPU-h hard cap.
  - By the time this was detectable, the C6 T=24000 job (≈80% of C6's cost) had already finished.
    Dropping C6 now would save only ≈2–3 CPU-min, so the total would still be over the cap.
  - **Decision:**
    - Finish the C6 grid. The primary analysis is the full pre-registered C1–C6 design.
    - The literal cap rule ("C6 grid dropped") is applied as a **sensitivity analysis**: P1–P3
      recomputed on C1–C5, with the "≥5 of 6" criteria scaled to "≥4 of 5".
    - If primary and sensitivity verdicts disagree, the disagreement is reported in
      CONFIRMATORY_RESULTS.md.
  - Implementation choices not spelled out in the plan, all fixed before looking at results:
    - Data: L-TMS Adam jobs stack the 3 lrs × 12 seeds into one K=36 batch per (config, T).
      Each slot draws its own data from Generator(31).
    - Φ probe: Generator(9999), 8192 samples. Haar rotations for Φ also come from
      Generator(9999).
    - Exclusion reference for the rotH, SGD-m and B=2048 controls: the Adam η=0.004 cell of the
      same config at the control's own T (B=512). For R-AE, the reference is the same arm's
      η=0.004 cell.
    - Bootstraps are unpaired: seeds are resampled independently in each cell.
    - P2 seed bootstrap: resample seed ids jointly across all cells (as in
      analysis/attack/afit.py).
    - P5 matched-loss secondary uses L* = 0.0517 from results/A/tuned.json.
    - Verdict rule:
      - CONFIRMED: all pre-registered conditions are met and the Holm-adjusted p < 0.05.
      - REFUTED: a point or threshold condition fails. Per the plan, this includes P2's
        "CI lower bound ≤ 1.25" and an NA cell.
      - INCONCLUSIVE: the point conditions hold but CI or Holm significance fails.
- 2026-12-20, after the confirmatory runs finished:
  - Total measured compute is 1.63 CPU-h (sum of per-job wall time, 4 single-thread workers),
    against the 1.5 CPU-h cap. All 30 jobs ran.
  - The C6-dropped sensitivity analysis gives the same verdicts as the primary analysis.
  - The exclusion rule made the C2 (η=0.064, T=24k) cells NA (Adam 9/12 excluded, rotH 10/12),
    because C2 is near-lossless: the 3×-median threshold is 9e-4.
  - The NA rule is applied as written. P1, P2 and P3 count as failed and enter Holm with
    p = 1.
  - A no-exclusion re-analysis is reported as clearly non-binding context only.

## Revision audit and Study I / N / W (plans/PROTOCOL_v3.md)
- 2026-12-20 ~18:30 UTC: post hoc audit of the existing Study 2 data (`analysis/audit/`,
  `results/audit/`). It recomputes losses on a common probe set from the saved final weights and
  adds geometry diagnostics. It does not change any preregistered verdict.
- 2026-12-20 ~18:35–18:50 UTC: pilots run on seeds 7000–7003 (intervention) and 8000–8003 (noise).
  Then `plans/PROTOCOL_v3.md` was written and committed before any final-seed run.
- 2026-12-20 18:56 UTC, final runs in progress, no final result looked at: PROTOCOL_v3 §2 says final Ã
  values are recomputed with 256 Haar rotations. We instead use the exact Haar mean f(m) (shown in
  `analysis/theory/haar_null.py` to be a constant for norm-selected represented sets; 4e7-sample
  Monte Carlo, SE ≤ 2e-5). This removes rotation-sampling noise (SD 0.002–0.004 per run) and
  changes no decision rule.
- 2026-12-20 19:39 UTC, after Study N final results were seen: added an EXPLORATORY, post hoc
  follow-up (`scripts/run_noise_followup.py`, seeds 8200–8207): deterministic λ=0 Adam at peak lr
  0.128/0.256/0.512 (and λ=1 at the same rates), because the λ=0 arm also takes much smaller Adam
  steps than the λ=1 arm. Not part of the protocol's primary family. Reported as exploratory.
- Study N/I/W outcomes: all runs finished, no run had a non-finite test loss, so nothing was
  excluded. Study W used less compute than estimated, so the cap rule was not triggered.

## 2026-12-20T20:05Z — Protocol v3.1 (update-size-matched noise study)
- Added after Study N, to test the step-size confound. Pilots 8300–8303 (four arms) and 8304–8307 (four arms plus an isotropic-noise arm) were run and looked at before the protocol was written. The iso1 arm was added before pilot 2.
- `src/noise.py` gained `mag_from`, `iso` and cumulative-update logging. Study N arms reproduce bit-for-bit (checked on C2, seed 8100, 200 steps; all logs equal).
- An external review of the revised manuscript was received during this study. It motivated the iso1 arm and the cumulative-update logging. Its other requests are handled as exploratory analyses and are logged separately.

## 2026-12-20T20:12Z — Exploratory analyses responding to an external review (no protocol)
Logged before any of their results were seen. None of these is confirmatory.
- Geometry ceiling: `analysis/review/flmax.py`, `run_flmax.py`, applied to existing Study 2 and Study W weights.
- Procrustes decomposition of the Study I alignment change: `analysis/review/procrustes_decomp.py`. Its aggregate was printed during development; it is reported as is.
- Orbit-tangent mechanism runs: `src/mechanism.py`, `scripts/run_mechanism.py`, seeds 9300–9307.
- Common-schedule phase diagram and ratio sweep: `src/phase.py`, `scripts/run_phase.py`, seeds 9400–9407 and 9500–9507.
- The Schmidt (2026) citation could not be verified (arxiv.org search; the venue listing was seen only in a search snippet). It is removed from the manuscript.

## 2026-12-20T20:28Z — Protocol v3.1 final results
- All 32 final seeds ran (8310–8341). No exclusions and no non-finite runs. Compute: about 1.2 CPU-h of wall time across 4 workers, run alongside other jobs; under the 1.5 CPU-h cap.
- Verdicts under the pre-written rule:
  - R_C1: update size accounts for the effect within the SESOI. R is −0.019 [−0.030, −0.007], so at matched size noise slightly *lowers* alignment.
  - R_C2: noise effect beyond update size, but below the SESOI. R is +0.049 [+0.007, +0.090]; Holm p = 0.029.

## 2026-12-21: Protocol v4 (tangent-removal continuation) and audit corrections

- **Protocol v4 written after the C2 pilot.** `plans/PROTOCOL_v4.md` was written after the C2 pilot (checkpoints 7000–7003) and committed before any final-seed run. The pilot is reported separately.
- **Plug-in bias figure replaced.** The second revision quoted a plug-in bias of −0.00014 (SE 0.00011). No saved analysis reproduces that figure. `analysis/audit/audit_v4.py` gives +0.00004 (SE 0.00015) on the 648-run grid and +0.00003 (SE 0.00014) on all 720 runs. The new values replace the old one.
- **Correlation sample restated.** The correlation of normalized localization with selectivity was quoted over 720 runs, a sample that includes the 72 control runs. On the intended 648-run grid it is 0.9947.
- **Wrong argument corrected in the paper.** The suggested unit test, "a momentum step's tangent need not vanish under an equivariant optimizer", is false from a zero initial state. The paper states the conservation law instead (see protocol v4).

### 2026-12-21 (b): two transcription errors in the "all nine cells" table
`tests/test_audit_counts.py` regenerates the appendix table of cell means from the raw Study 2 logs
(`analysis/audit/table_cells.py`). Two printed values disagreed with the logs:
C2 at (η=0.016, T=6k) was printed +0.003 (logged mean +0.0016 → +0.002), and C2 at (0.016, 24k) was
printed +0.429 (logged +0.4296 → +0.430). Both are corrected in the manuscript; no verdict depends on
either cell. The earlier rows are retained in `paper/original/` and in git history.

## 2026-12-21 (c): Protocol v4.1 outcomes and review-driven corrections

- **v4.1 ran as written.** 48 final checkpoints (7200–7215 × C2, C1, C6), no exclusions, 2.83 CPU-h against a 3 CPU-h cap. The functional contrast's precision target (95% half-width ≤ 0.002) was met in C2 and C6 but **missed in C1** (0.012); the verdict there still holds.
- **Correction to the entry of 2026-12-21 (a).** That entry called the suggested claim "a momentum step's tangent need not vanish under an equivariant optimizer" false. It is false for heavy-ball momentum and scalar-second-moment Adam from a zero state (Lemma 2), but true in general: an external review supplied a Muon (polar-step) counterexample, now a unit test. The paper's statement is narrowed accordingly.
- **Added after the v4.1 runs, not in any protocol:** the adaptive-sharpness proxy analysis (`analysis/review/sharpness_proxy.py`, `sharpness_paired.py`), suggested by the external review. Labelled exploratory.
- **Untied-model text corrected:** the third revision attributed part of the change in DE to the GL(m) scaling freedom, which preserves DE exactly.
