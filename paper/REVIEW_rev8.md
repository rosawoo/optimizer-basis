# Adversarial review, revision 8

## Three strongest remaining objections

1. **The scope is limited to models with an exact continuous hidden rotation symmetry and sparse superposed features.**
   - Revision 9 update: a positive control in an attention head with sparse superposed value features shows the effect: 0.114 [0.105, 0.124] in `two`, and 0.039 in `dense`, below SESOI. MLP neurons remain untested.
   - The only test outside the toy model, the attention value space, found nothing. Value codes stayed at the random-rotation level in every arm.
   - Response: the paper now scopes the title and states the boundary. The positive control that would settle the question (attention or MLP with superposed sparse features) was not run.

2. **The mechanism is not predictive late in training.**
   - Proposition 2 is exact only for an isolated input before fit.
   - At trained states the column-wise sign rule is below the base rate, and no state-based predictor beats "it will align".
   - The curvature intervention steers rotation, but other concave functionals predict as well, and 11 of the 16 C2 checkpoints were first run at the wrong penalty scale.
   - Response: these results are reported as they are. The paper claims a causal component (the orbit part), not a predictive dynamical theory.

3. **The functional-stability claim is mixed.**
   - In C2 during ordinary training, the finite edit versus another stream is −0.8 [−3.5, 1.8] percentage points, which is inconclusive. In v7 it was +2.4 pp.
   - In the untied model, removal is not closer to Adam than resampling.
   - Response: the abstract and §4 claim an ordering only where it is established: C6, C1, and the rotated-start design.

## Prioritized unresolved issues
1. ~~A positive control for attention~~ (done in revision 9). An MLP superposition test remains.
2. A dynamical account of late drift.
3. Generator-shuffle controls (not run).
4. External registration: protocols were committed in the repository but not registered externally.
5. Elhage et al. (2023) and Caples & Neuhaus could not be fetched during this revision. Their citations rely on earlier verification.
