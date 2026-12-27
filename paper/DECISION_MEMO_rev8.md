# Revision 8: decision memo

Reference draft: `main (2).pdf`, SHA-256 6e85b842…7b7b2. It matches `paper/main.pdf` at commit 2f5bb17.
Revised source: `paper/main.tex`. The compiled PDF is `paper/main.pdf`: 18 pages, with the main text ending on page 8.

## Verdict
The intervention result is strong and replicated. Adam's rotational update is what localizes features, both during ordinary training and after a rotation, and this changes neuron-level readouts at a fixed function.

The explanation is partial:
- The theory explains why the update has a rotational component and gives its sign early in training.
- It does not forecast the sign late in training.
- The effect did not transfer to the attention value spaces we tested.

Per the brief's decision rules ("reliable toy theory with weak or absent transformer effects"), the paper leads with the conditions under which alignment occurs and keeps the attention null visible as a boundary. The title is now scoped to superposition models:

> Same Function, Different Neurons: Adam's Rotational Updates Align Features with Neuron Axes in Superposition Models

## The four questions

1. **What did we learn beyond prior work?**
   - Shirodkar (2026, Lemma 10) gives the closed form of the orbit component, and his frozen variant equals our unscaled removal. Singh (2026) builds rotated twins.
   - What is new here is a signed causal intervention on ordinary Adam: remove, reverse or randomize the orbit component, including an exact finite rotation that leaves each step's outputs unchanged. Measured on fresh lineages, the effect is:

     | Config | Adam minus finite edit [95% CI] |
     |---|---|
     | C2 | 0.744 [0.696, 0.791] |
     | C6 | 0.255 [0.238, 0.275] |
     | C1 | 0.029 [0.019, 0.039] |

   - A neuron-level consequence: patching needs 1.3 neurons per feature against 8.7 at the same function. This holds on every background tested. The count is predicted by the weights. Direction-level patching is unaffected.

2. **Which result could have falsified the central claim?**
   - The v8 finite-edit contrast on fresh seeds (7900–7915). It was prespecified and could have come out at zero.
   - The direct prediction comparison: in C2, finite-edit minus second-stream disagreement was inconclusive.
   - The attention test, which did come out null.

3. **Where does the explanation fail?**
   - The sign lemma is exact only for an isolated input before fit.
   - At trained states, the column-wise sign rule is right at 12–75% of origins, always below the base rate. No state predictor beats "it will align".
   - Curvature steers the rotation, but non-specifically.
   - At width 80, long schedules learn geometries that admit only about 0.55 alignment.
   - Attention value codes do not localize under any arm.

4. **What should an interpretability researcher do differently?**
   - Report the optimizer.
   - Compare neuron counts against a random rotation or a replay of the same function.
   - Report direction-level patching next to neuron counts.
   - Split neurons by sign before calling them monosemantic.

## Completed, exploratory and not run

**Completed (prespecified):**
- v8 Q1 (finite edit): supported in C2, C6 and C1.
- v8 Q2 (prediction margin): supported in C6 and C1; inconclusive in C2.
- v8attn Stage A: null.

**Exploratory:**
- Readout extensions (backgrounds, mass curve, direction patching, ablation).
- Forecasts (Part F, frozen predictors).
- Width-80 orientation test.
- Optimizer controls: scalar second moment, β1 = 0, momentum SGD. The scalar and β1 = 0 arms destabilize training at this rate, so they are not interpreted.

**Not run:**
- Generator-shuffle controls.
- Attention Stage B (natural text).
- The v7rep phase of v8.
- A positive control for attention, i.e. an attention task with sparse superposed value features.

**Highest-priority next experiment:** an attention or MLP setting with superposed sparse features, where some orientations of the same function are much more localized than others. That test decides whether the effect transfers beyond the toy model.

## Revision 9 update: attention positive control (protocol v9)
Protocol v9 was frozen after the pilot on seeds 9600–9601. The final runs used 16 new seeds, 9620–9635.

**Configuration `two`** (two features per value coordinate):
- P1 supported. Adam minus the finite edit is 0.114 [0.105, 0.124], 16 of 16 seeds, Holm p = 3e-13.
- From step 0, Adam ends at 0.16 and the edit at −0.07.
- Weight-based patching count: 6.1 coordinates per feature under Adam against 10.4 for its rotation-removed replay.
- P2 not supported (Holm p = 0.53). On 13 of 16 seeds the edit stays closer to Adam's predictions than another
  stream does. On the other 3, the edit reached a different solution with lower loss. This split is exploratory.

**Configuration `dense`** (5% active, equal importance):
- P1 detectable but below the threshold: 0.039 [0.035, 0.043], 16 of 16 seeds, lower bound below SESOI 0.05.
- P2 supported: −2.0 [−2.4, −1.6] percentage points.

**Pilot only:** at the toy-model learning rate of 0.064, the head did not learn the task, so that rate was dropped.

**Verdict under the frozen rule:** the effect transfers to an attention head when its value space holds sparse
superposed features. It is weaker than in the tied model and was absent with dense value codes.

The paper's §9, abstract, contributions and limitations were updated accordingly. The title stays scoped to
superposition models, which now covers the attention result.

Still not run:
- MLP neurons (no exact continuous symmetry).
- Natural-text transformers.
- Generator shuffles.
