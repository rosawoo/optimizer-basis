"""Protocol v7 engine: does the rotational part of Adam's step shape localization during ordinary training, or
mainly restore it after a rotation and an optimizer reset?

A slot is one trajectory. Every slot of a job steps in lockstep on the same seed's batch streams, so arms of the
same start see identical future batches (except `adam_alt`). Each slot carries its own start state
(W, b, Adam moments, bias-correction counter) and its own learning-rate schedule
    lr_t = peak * lr_factor(off + t, Tsch)          (warmup 200, cosine to 0.1, as in every earlier study)
so a slot can continue an uninterrupted schedule (off = fork step) or restart one (off = 0).

Arms (D = Adam's proposed increment for W, T = Omega W its Frobenius orbit-tangent part, H = D - T):
  adam      apply D                                   adam_alt  apply D, independent batch stream
  rm        H * ||D||/||H||                           rm_u      H (unscaled)
  rev       (H - T) * ||D||/||H - T||                 rand      (H + T') * ||D||/||H + T'||, ||T'|| = ||T||
  half      (H + T/2) * ||D||/||H + T/2||             neghalf   (H - T/2) * ||D||/||H - T/2||
Renormalisation falls back to the unscaled vector if its norm is <= 1e-8 ||D|| (counted in acc['fallback']).
The bias always follows ordinary Adam. Moments are updated from each slot's own gradients in the fixed frame.
Adam slots also carry two offline replays of their own iterates (neither is fed back):
  aligned   Z_t = F_t W_t, F_t = F_{t-1} U_t^T      (each step's best rotation undone; = argmin ||R W_t - Z_{t-1}||)
  reversed  Y_t = G_t W_t, G_t = G_{t-1} U_t^T U_t^T (each step's best rotation inverted)
with U_t = polar(W_t W_{t-1}^T) = argmin_{U in O(m)} ||U W_{t-1} - W_t||_F. Both have W_t's Gram matrix, hence its
function with the same bias, at every step; the reversed replay also has W's step lengths exactly, because
||U^T U^T W_t - W_{t-1}||^2 and ||W_t - W_{t-1}||^2 share the cross term tr(U^T P) = tr(U P), W_t W_{t-1}^T = U P."""
import torch
from .tms import sample, forward, loss_per_model
from .optimizers import lr_factor
from .continuation import eig_S, skew_solve, procrustes_R

ARMS7 = ['adam', 'adam_alt', 'rm', 'rm_u', 'rev', 'rand', 'half', 'neghalf']
# Protocol v8 arms (added in revision 8; the v7 arms above are unchanged):
#   proc    finite Procrustes removal: B = W + D, apply R B with R = argmin_{R in O(m)} ||R B - W||_F
#           (exactly B's Gram matrix and outputs for the same bias; the step is generally shorter; not rescaled)
#   scalv   Adam with the W second moment replaced by one scalar per slot (running mean of g^2 over W's entries)
#   b1zero  Adam with beta1 = 0 on W and b (second moments as Adam)
#   sgdm    SGD with heavy-ball momentum 0.9 on W and b, lr = SGD_RATIO * Adam's lr (buffers in MW, Mb)
ARMS8 = ['proc', 'scalv', 'b1zero', 'sgdm']
SGD_RATIO = 25.0                                        # 1.6 / 0.064, the momentum-SGD rate used since v4
COEF = {'rm': 0.0, 'rm_u': 0.0, 'rev': -1.0, 'half': 0.5, 'neghalf': -0.5}


def run_slots(cfg, n_seeds, sl, T, gen_main, gen_alt, gen_rand, snap_t, save_state_at=()):
    """sl: dict of per-slot lists/tensors: sidx, arm, W, b, MW, VW, Mb, Vb (tensors, K leading), tbc (K ints),
    peak, off, Tsch (K numbers). gen_main/gen_alt: lists of torch.Generator per seed (already positioned).
    Returns snapshots, accumulators and full states at save_state_at (relative steps)."""
    K = len(sl['arm'])
    sidx = torch.as_tensor(sl['sidx'])
    arm = sl['arm']
    msk = lambda names: torch.tensor([a in names for a in arm]).view(-1, 1, 1)
    is_alt = msk({'adam_alt'})
    is_adam = torch.tensor([a == 'adam' for a in arm])
    plain = msk({'adam', 'adam_alt'})
    is_rmu, is_rand = msk({'rm_u'}), msk({'rand'})
    is_proc, is_scal, is_b1z, is_sgd = msk({'proc'}), msk({'scalv'}), msk({'b1zero'}), msk({'sgdm'})
    plain = plain | is_scal | is_b1z | is_sgd             # arms whose own step is applied as proposed
    coef = torch.tensor([COEF.get(a, 1.0) for a in arm], dtype=torch.float64).view(-1, 1, 1)
    W, b = sl['W'].clone().float(), sl['b'].clone().float()
    MW, VW, Mb, Vb = (sl[k].clone().float() for k in ['MW', 'VW', 'Mb', 'Vb'])
    tbc = torch.as_tensor(sl['tbc'], dtype=torch.float64)
    peak = torch.as_tensor(sl['peak'], dtype=torch.float32)
    off, Tsch = list(sl['off']), list(sl['Tsch'])
    Z = W.double().clone()
    Y = W.double().clone()
    G = torch.eye(cfg.m, dtype=torch.float64).repeat(K, 1, 1)
    acc = {k: torch.zeros(K, dtype=torch.float64) for k in ['len', 'lensq', 'tsq', 'tsq_prop', 'sq_prop', 'fallback',
                                                            'len_stored', 'len_rev', 'gram_rev', 'gram_proc',
                                                            'out_proc']}
    snaps = dict(t=[], W=[], b=[], Z=[], Y=[], acc=[])
    states = {}

    def snap(t):
        snaps['t'].append(t); snaps['W'].append(W.clone()); snaps['b'].append(b.clone())
        snaps['Z'].append(Z.float().clone()); snaps['Y'].append(Y.float().clone()); snaps['acc'].append({k: v.clone() for k, v in acc.items()})

    def save(t):
        states[t] = dict(W=W.clone(), b=b.clone(), MW=MW.clone(), VW=VW.clone(), Mb=Mb.clone(), Vb=Vb.clone(),
                         tbc=(tbc + 0).clone(), gen_main=[g.get_state() for g in gen_main],
                         gen_alt=[g.get_state() for g in gen_alt])

    snap(0)
    if 0 in save_state_at:
        save(0)
    for t in range(1, T + 1):
        xs = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gen_main])
        xa = torch.stack([sample(cfg, 1, cfg.B, g)[0] for g in gen_alt])
        x = torch.where(is_alt.view(-1, 1, 1), xa[sidx], xs[sidx])
        Wg = W.clone().requires_grad_(True)
        bg = b.clone().requires_grad_(True)
        _, y = forward(cfg, (Wg, bg), x)
        gW, gb = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), [Wg, bg])
        lr = (peak * torch.tensor([lr_factor(off[k] + t, Tsch[k]) for k in range(K)], dtype=torch.float32)).view(-1, 1, 1)
        with torch.no_grad():
            sg = is_sgd.float()
            MW = torch.where(is_sgd, 0.9 * MW + gW, 0.9 * MW + 0.1 * gW)
            Mb = torch.where(is_sgd.view(-1, 1, 1), 0.9 * Mb + gb, 0.9 * Mb + 0.1 * gb)
            VW = torch.where(is_scal, 0.999 * VW + 0.001 * (gW * gW).mean((1, 2), keepdim=True),
                             0.999 * VW + 0.001 * gW * gW)  # same operation order as protocol v7 (bit-exact)
            Vb = 0.999 * Vb + 0.001 * gb * gb
            tbc = tbc + 1
            bc1 = (1 - 0.9 ** tbc).float().view(-1, 1, 1)
            bc2 = (1 - 0.999 ** tbc).float().view(-1, 1, 1)
            mW = torch.where(is_b1z, gW, MW / bc1)
            mb = torch.where(is_b1z.view(-1, 1, 1), gb, Mb / bc1)
            D = -lr * mW / ((VW / bc2).sqrt() + 1e-8)
            Db = -lr * mb / ((Vb / bc2).sqrt() + 1e-8)
            D = torch.where(is_sgd, -SGD_RATIO * lr * MW, D)
            Db = torch.where(is_sgd.view(-1, 1, 1), -SGD_RATIO * lr * Mb, Db)
            Wd, Dd = W.double(), D.double()
            s, U = eig_S(Wd)
            TD = skew_solve(Wd, Dd, s, U) @ Wd
            H = Dd - TD
            nD = Dd.flatten(1).norm(dim=1)
            nT = TD.flatten(1).norm(dim=1)
            Gr = torch.randn(K, cfg.m, cfg.m, generator=gen_rand, dtype=torch.float64)
            Tr = (0.5 * (Gr - Gr.transpose(1, 2))) @ Wd
            Tr = Tr * (nT / Tr.flatten(1).norm(dim=1).clamp_min(1e-300)).view(-1, 1, 1)
            V = torch.where(is_rand, H + Tr, H + coef * TD)
            nV = V.flatten(1).norm(dim=1)
            ok = nV > 1e-8 * nD
            Vn = V * torch.where(ok, nD / nV.clamp_min(1e-300), torch.ones_like(nV)).view(-1, 1, 1)
            step = torch.where(plain, Dd, torch.where(is_rmu, H, Vn))
            if bool(is_proc.any()):
                Bp = Wd + Dd
                Rp = procrustes_R(Wd, Bp)
                Wp = Rp @ Bp
                gB = Bp.transpose(1, 2) @ Bp
                gp = (Wp.transpose(1, 2) @ Wp - gB).flatten(1).norm(dim=1) / gB.flatten(1).norm(dim=1).clamp_min(1e-300)
                xo = x.double()
                bo = (b + Db).double()
                yB = torch.relu(Bp.transpose(1, 2) @ (Bp @ xo) + bo)
                yP = torch.relu(Wp.transpose(1, 2) @ (Wp @ xo) + bo)
                go = (yP - yB).flatten(1).norm(dim=1) / yB.flatten(1).norm(dim=1).clamp_min(1e-300)
                pm = is_proc.view(-1)
                acc['gram_proc'] = torch.where(pm, torch.maximum(acc['gram_proc'], gp), acc['gram_proc'])
                acc['out_proc'] = torch.where(pm, torch.maximum(acc['out_proc'], go), acc['out_proc'])
                step = torch.where(is_proc, Wp - Wd, step)
            acc['fallback'] += ((~ok) & ~plain.view(-1) & ~is_rmu.view(-1) & ~is_proc.view(-1)).double()
            Om = skew_solve(Wd, step, s, U)
            acc['tsq'] += (Om @ Wd).flatten(1).norm(dim=1) ** 2
            acc['tsq_prop'] += nT ** 2
            acc['sq_prop'] += nD ** 2
            nd = step.flatten(1).norm(dim=1)
            acc['len'] += nd
            acc['lensq'] += nd ** 2
            W = (Wd + step).float()
            Wn = W.double()
            Z = torch.where(is_adam.view(-1, 1, 1), procrustes_R(Z, Wn) @ Wn, Z)
            Ut = procrustes_R(Wn, Wd)                          # argmin_U ||U W_{t-1} - W_t||
            G = torch.where(is_adam.view(-1, 1, 1), G @ Ut.transpose(1, 2) @ Ut.transpose(1, 2), G)
            Yn = G @ Wn
            acc['len_stored'] += (Wn - Wd).flatten(1).norm(dim=1)
            acc['len_rev'] += (Yn - Y).flatten(1).norm(dim=1)
            gY = Yn.transpose(1, 2) @ Yn
            gW_ = Wn.transpose(1, 2) @ Wn
            acc['gram_rev'] = torch.maximum(acc['gram_rev'], (gY - gW_).flatten(1).norm(dim=1) / gW_.flatten(1).norm(dim=1))
            Y = torch.where(is_adam.view(-1, 1, 1), Yn, Y)
            b = b + Db
        if t in snap_t:
            snap(t)
        if t in save_state_at:
            save(t)
    return dict(snaps=snaps, states=states)
