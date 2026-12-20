"""Common-schedule training for the alignment phase diagram (exploratory; review response).
Same code path as Study 2 (src/confirm.train_confirm): StackedOpt Adam, bias lr 0.3x, fresh batches
from one data stream. Differences: the schedule is either one cosine schedule over T_total (warmup
200, decay to 0.1 at T_total) or constant after warmup, and weights are saved at the given steps, so
short and long runs share one learning-rate trajectory."""
import torch
from .tms import init_params, effective, forward, loss_per_model, sample
from .optimizers import StackedOpt, lr_factor


def train_phase(cfg, lrs, seeds, data_seed, T_total, cosine, snaps, lr_bias=0.3):
    K = len(seeds)
    P, isM, R = init_params(cfg, seeds, False)
    opt = StackedOpt('adam', P, isM, torch.tensor(lrs, dtype=torch.float32), eps=1e-8, lr_bias=lr_bias)
    gen = torch.Generator().manual_seed(int(data_seed))
    out = {}
    for t in range(1, T_total + 1):
        x = sample(cfg, K, cfg.B, gen)
        _, y = forward(cfg, effective(cfg, P, R), x)
        gs = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), P)
        opt.step(gs, lr_factor(t, T_total, cosine=cosine))
        if t in snaps:
            out[t] = (P[0].detach().clone(), P[1].detach().clone())
    return out
