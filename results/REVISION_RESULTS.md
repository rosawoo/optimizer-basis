# Revision results (2026-12-20)

This revision changed none of the original manuscript, protocols, logs or results. Originals:
- `paper/original/`: the v1 manuscript, its figures and its bib.
- `plans/PLAN.md`, `plans/CONFIRMATORY.md`
- `results/confirm*`, `results/A*`, `results/B*`

`plans/DEVIATIONS.md` was appended to only. The new protocol is `plans/PROTOCOL_v3.md`. It was pushed at 18:54 UTC, before any final-seed run.

## What was run

| Item | Status | Seeds | Compute (CPU-h) | Output |
|---|---|---|---|---|
| Reproduce `analyze_confirm.py` | byte-identical | — | — | `results/confirm_analysis.json` |
| Audit of Study 2: common probe set, config table, P1 variants, C2 exclusions, P5 statistics, ε | post hoc | existing 720 runs | <0.1 | `results/audit/` |
| Haar null, exact vs 64 rotations | done | — | <0.01 | `results/audit/haar_null.json` |
| ε step-size check | exploratory | 9000–9003 | <0.05 | `results/audit/eps_check.json` |
| Pilots for I and N | pilot (not analysed for claims) | 7000–7003, 8000–8003 | 0.46 | `results/*_pilot/` |
| Study I: checkpoint rotation | confirmatory under protocol v3 | 7100–7115 | 0.85 | `results/intervene_final/` |
| Study N: matched-objective noise | confirmatory under protocol v3 | 8100–8115 | 1.70 | `results/noise_final/` |
| Noise follow-up at larger η | exploratory (added after N results were seen) | 8200–8207 | 0.23 (with other follow-ups) | `results/noise_followup/` |
| Study W: width vs ratio | exploratory | 9100–9107 | 0.24 | `results/width/` |

No final run was excluded. All seeds are reported. The summary of the primary family is in `results/protocol_v3_summary.json`.

## Primary family (protocol v3, Holm over four tests)

The I-1 and N primaries are one-sided tests that the mean exceeds 0.

| Test | Estimate [95% CI] | SESOI | Holm p | Verdict |
|---|---|---|---|---|
| I-1 C1: rise in Ã of Haar copies (η_c=0.016) | 0.034 [0.030, 0.038] | 0.01 | 7e-11 | pass |
| I-1 C2: same test | 0.288 [0.279, 0.299] | 0.05 | 3e-18 | pass |
| N-1 C1: Ã(λ=1) − Ã(λ=0), η=0.064 | 0.129 [0.114, 0.145] | 0.03 | 1e-10 | pass |
| N-2 C2: same test | 0.377 [0.327, 0.421] | 0.10 | 1e-10 | pass |

The I-2 stability condition is a secondary decision rule. It requires the 95% upper bound of E_P to be ≤ 0.02 and the prediction change to be ≤ 0.05.
- C2: passes. E_P is 0.0011 [0.0008, 0.0015] and the prediction change is 0.021.
- C1: **fails**. E_P is 0.022 [0.003, 0.046] and the prediction change is 0.085.

## Key secondary and exploratory findings

- **Low rate, η=0.004.** Noise does not raise Ã: C1 −0.015 [−0.036, 0.008], C2 −0.016 [−0.025, −0.007].
- **Update norm, λ=0 vs λ=1.** C1 0.015 vs 0.114; C2 0.020 vs 0.065. This is the main confound.
- **Full batch at η=0.128 (exploratory).** C2 median Ã is 0.196 with loss 4e-4, so noise is not necessary for alignment.
- **Width vs ratio.** n/m=2 gives 0.98 / 0.87 / 0.61 at m=10 / 20 / 40; n/m=4 gives 0.14 / 0.12 / 0.02.

## Remaining uncertainties and blockers

- **Step-size confound.** No arm matches update norms across λ (see `paper/REVIEWER_REPORT.md`).
- **Blocked literature hosts.** transformer-circuits.pub, lesswrong.com and neurips.cc are blocked by this environment's network policy. Three bibliography details are flagged as unverified in `paper/refs.bib`.
- **Not an external preregistration.** Protocol v3 is a dated, versioned file in this repository, not an external registry entry.
- **Not submitted.** Nothing was submitted or published.
