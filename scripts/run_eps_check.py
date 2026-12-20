"""Exploratory audit check (post hoc): does large eps in the Study-1 eps sweep shrink Adam's
effective step or stop learning? Re-runs the eps sweep at each eps's selected lr (results/A/tuned2.json)
on new seeds 9000-9003 (C1 setting, T=6000, B=512, data_seed 9) and logs, every 250 steps:
probe loss, Ã, the fraction of W entries whose sqrt(v_hat) exceeds eps (Adam-like regime),
and the RMS per-step update of W. Output: results/audit/eps_check.json"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
from src.tms import Cfg, init_params, effective, forward, loss_per_model, sample, fl_stat, fl_null, atilde
from src.optimizers import StackedOpt, lr_factor


def main():
    torch.set_num_threads(4)
    t2 = json.load(open('results/A/tuned2.json'))['eps']
    eps_list = [float(e) for e in t2]
    seeds = [9000, 9001, 9002, 9003]
    cfg = Cfg(model='ltms', n=40, m=10, S=0.99, imp=0.97, B=512, T=6000)
    out = {}
    for e in eps_list:
        lr = t2[f'{e:g}']['lr']
        for lr_use, tag in [(lr, 'selected'), (0.032, 'lr0.032')]:
            P, isM, R = init_params(cfg, seeds, False)
            opt = StackedOpt('adam', P, isM, torch.tensor([lr_use] * 4), eps=e)
            gen = torch.Generator().manual_seed(9)
            xp = sample(cfg, 4, 4096, torch.Generator().manual_seed(999))
            ng = torch.Generator().manual_seed(4242)
            logs = []
            upd = 0.
            for t in range(1, cfg.T + 1):
                x = sample(cfg, 4, cfg.B, gen)
                _, y = forward(cfg, (P[0], P[1]), x)
                gs = torch.autograd.grad(loss_per_model(cfg, y, x).sum(), P)
                W0 = P[0].detach().clone()
                opt.step(gs, lr_factor(t, cfg.T))
                upd += ((P[0].detach() - W0) ** 2).mean().item()
                if t % 250 == 0:
                    with torch.no_grad():
                        _, yp = forward(cfg, (P[0], P[1]), xp)
                        vh = opt.v[0] / (1 - 0.999 ** opt.t)
                        FL, _ = fl_stat(P[0])
                        logs.append(dict(t=t, loss=loss_per_model(cfg, yp, xp).mean().item(),
                                         At=atilde(FL, fl_null(P[0], ng)).mean().item(),
                                         frac_adamlike=(vh.sqrt() > e).float().mean().item(),
                                         median_sqrt_vhat=vh.sqrt().median().item(),
                                         upd_rms=(upd / 250) ** 0.5))
                        upd = 0.
            out[f'{e:g}_{tag}'] = dict(eps=e, lr=lr_use, logs=logs)
            print(e, tag, lr_use, {k: round(v, 5) for k, v in logs[-1].items()},
                  'mean upd_rms', sum(l['upd_rms'] for l in logs) / len(logs), flush=True)
    os.makedirs('results/audit', exist_ok=True)
    json.dump(out, open('results/audit/eps_check.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
