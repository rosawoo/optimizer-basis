"""Is the approximate (non-ideal) curvature bound informative on trained checkpoints? (rev6, exploratory)
For each v6 C6/C2 window start: fit B_i ~ a_i I + c_i u_i u_i^T (PSD-clipped), and bound the orbit-uniform error of Phi by
E = sum_i sum_j sqrt(||B_i - B~_i||_op)  (|sqrt x - sqrt y| <= sqrt|x - y|, |diag difference| <= operator norm).
Compare E with (i) the Haar spread of Phi (sd over 64 rotations) and (ii) the ideal bound's scale sum_i c_i-type terms."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import numpy as np
from scipy.stats import special_ortho_group
from src.direction_v5 import blocks, probe, phi, rep_of
from analysis.review.direction_rev6 import fit_axial, CONF
out = {}
rng = np.random.default_rng(0)
for cid in ['C6', 'C2']:
    n, m, S, imp = CONF[cid]; X = probe(n, S); rows = []
    for f in sorted(glob.glob(f'results/rev6_dir_confirm/{cid}__s*.npz'))[:8]:
        z = np.load(f)
        for i in [1, 4]:                       # snapshots 1000 and 6000, first Haar start
            W0, b0 = z['W0'][i, 0], z['b0'][i, 0].ravel(); rep = rep_of(W0)
            _, Bgn, _ = blocks(W0, b0, X, imp)
            a, c, res, U = fit_axial(Bgn, W0, rep)
            a = np.maximum(a, 0); c = np.maximum(c, -a)                 # PSD fit
            Bt = a[:, None, None] * np.eye(m)[None] + c[:, None, None] * np.einsum('ji,ki->ijk', U, U)
            eps = np.array([np.linalg.norm(Bgn[k] - Bt[k], 2) for k in range(n)])
            E = float((m * np.sqrt(eps[rep])).sum())
            ph = [phi(Bgn[rep], special_ortho_group.rvs(m, random_state=rng))[0] for _ in range(64)]
            ideal_scale = float(sum((np.sqrt(np.maximum(a[k], 0)) - np.sqrt(a[k] + c[k])) ** 2 /
                                    (2 * max(np.sqrt(a[k]), np.sqrt(a[k] + c[k]), 1e-300)) for k in np.where(rep)[0]))
            rows.append(dict(E=E, haar_sd=float(np.std(ph)), haar_range=float(np.ptp(ph)), phi=phi(Bgn[rep])[0],
                             ideal_c_sum=ideal_scale, fit_res=float(np.median(res[rep]))))
    out[cid] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    out[cid]['n_windows'] = len(rows)
print(json.dumps(out, indent=1)); json.dump(out, open('results/rev6_audit/bound_slack.json', 'w'), indent=1)
