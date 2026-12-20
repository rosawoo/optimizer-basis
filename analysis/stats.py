import numpy as np

RNG = np.random.default_rng(12345)
NB = 10000


def boot_mean(x, nb=NB, rng=None):
    rng = rng or np.random.default_rng(12345)
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    idx = rng.integers(0, len(x), (nb, len(x)))
    return x.mean(), x[idx].mean(1), len(x)


def ci(bs, level=0.95):
    a = (1 - level) / 2
    return float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def summary(x, nb=NB):
    m, bs, n = boot_mean(x, nb)
    lo, hi = ci(bs)
    lo90, hi90 = ci(bs, 0.90)
    return dict(mean=float(m), ci95=[lo, hi], ci90=[lo90, hi90], n=int(n),
                p_ge0=float((bs >= 0).mean()), p_le0=float((bs <= 0).mean()), boot=bs)


def paired(a, b, nb=NB):
    """a, b: dicts seed->value. Returns summary of a-b over common finite seeds."""
    s = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in s], float)
    return summary(d[np.isfinite(d)], nb)


def tost(sm, margin):
    bs = sm['boot']
    p = max(float((bs >= margin).mean()), float((bs <= -margin).mean()))
    equiv = sm['ci90'][0] > -margin and sm['ci90'][1] < margin
    return p, equiv


def holm(pvals):
    """pvals: dict name->p. Returns dict name->adjusted p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def fmt(sm, k=3):
    return f"{sm['mean']:+.{k}f} [{sm['ci95'][0]:+.{k}f}, {sm['ci95'][1]:+.{k}f}] (n={sm['n']})"
