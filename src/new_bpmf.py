"""Bayesian PMF by Gibbs sampling (Salakhutdinov & Mnih, ICML 2008) with sampled biases and time effects.

r = mu + b_u + b_i + p_u . q_i + b_i,bin(t) + b_u,day + noise(1/alpha)
[p_u, b_u] and [q_i, b_i] each have a Normal-Wishart prior; the time biases have zero-mean Gaussian
priors with sampled precision. Predictions are averaged over the samples after burn-in.
"""
import argparse
import time

import numpy as np
import torch

from src.common import load, probe_mask_A, rmse, run1_epochs, save_preds
from src.data import NMOVIES
from src.mf import NBINS, _find_days, _user_days
from src.new_flip import item_order

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PASS = 250_000  # rows per chunk in the passes over all ratings; predict needs 3 * PASS * factors floats


def gpu(a):
    return torch.from_numpy(np.array(a)).to(DEVICE)


def chunks(ptr, budget, max_batch=1024):
    """Batches of rows (users or movies) of similar length, with batch * longest <= budget."""
    count = np.diff(ptr)
    order = np.argsort(count, kind="stable")
    length = np.maximum(count[order], 1)
    out, s = [], 0
    while s < len(order):
        e = min(s + max_batch, len(order))
        if (e - s) * length[e - 1] > budget:
            e = s + max(1, budget // length[e - 1])
        out.append(gpu(order[s:e]))
        s = e
    return out[::-1]  # largest first: in ascending order no cached GPU block is ever big enough to reuse


def hyper(X):
    """Sample (mean, precision) of the rows of X from the Normal-Wishart posterior."""
    n, D = X.shape
    mean = X.mean(0)
    C = X - mean
    scatter, mean = (C.T @ C).double().cpu(), mean.double().cpu()
    beta = 2.0 + n
    Winv = torch.eye(D, dtype=torch.float64) + scatter + 2.0 * n / beta * torch.outer(mean, mean)
    Lw = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Winv)))
    A = torch.randn(D, D, dtype=torch.float64).tril(-1)  # Bartlett decomposition
    A += torch.diag(torch.distributions.Chi2(D + n - torch.arange(D, dtype=torch.float64)).sample().sqrt())
    A = Lw @ A
    Lam = A @ A.T
    cov = torch.linalg.cholesky(torch.linalg.cholesky(beta * Lam).cholesky_inverse())
    mu = n / beta * mean + cov @ torch.randn(D, dtype=torch.float64)
    return mu.float().to(DEVICE), Lam.float().to(DEVICE)


def precision(x):
    """Gamma posterior sample of the precision of zero-mean x."""
    return float(np.random.gamma(1 + len(x) / 2, 1 / (1 + float(x.square().sum(dtype=torch.float64)) / 2)))


def sample_side(X, feats, ptr, batches, other, ratings, offset, alpha, mu0, Lam):
    """Redraw every row of X = [factors, bias] given the other side's feats = [factors, bias]."""
    z = feats.clone()
    z[:, -1] = 1  # the design column of this side's bias
    prior = Lam @ mu0
    for ids in batches:
        start = ptr[ids]
        count = ptr[ids + 1] - start
        col = torch.arange(max(int(count.max()), 1), device=DEVICE)
        mask = col < count[:, None]
        pos = (start[:, None] + col).clamp_max(len(other) - 1)
        o = other[pos].long()
        y = (ratings[pos] - feats[:, -1][o] - offset(pos, o, ids)) * mask
        Z = z[o] * mask[..., None]
        L = torch.linalg.cholesky(alpha * (Z.mT @ Z) + Lam)
        b = alpha * (Z.mT @ y[..., None]) + prior[:, None]
        w = torch.linalg.solve_triangular(L, b, upper=False)
        X[ids] = torch.linalg.solve_triangular(L.mT, w + torch.randn_like(w), upper=True)[..., 0]


def sample_bias(err, index, old, lam, alpha):
    """Redraw the biases b[index[k]] given residuals err (which include -old); err is updated in place."""
    total, count = torch.zeros_like(old), torch.zeros_like(old)
    for s in range(0, len(err), PASS):
        i = index(s, min(s + PASS, len(err)))
        e = err[s:s + PASS]
        total.index_add_(0, i, e + old[i])
        count.index_add_(0, i, torch.ones_like(e))
    prec = lam + alpha * count
    new = alpha * total / prec + torch.randn_like(old) / prec.sqrt()
    for s in range(0, len(err), PASS):
        i = index(s, min(s + PASS, len(err)))
        err[s:s + PASS] += old[i] - new[i]
    return new


def train(factors=100, iters=80, burn=15, name=None, budget=300_000, seed=0):
    name = name or "new_bpmf"
    iters = run1_epochs(name, iters, "iters")
    if DEVICE == "cuda":  # at the cap the allocator frees its cache instead of spilling into slow shared memory
        torch.cuda.set_per_process_memory_fraction(0.7)
    torch.manual_seed(seed)
    np.random.seed(seed)
    ptr, items, ratings, d = (load(n) for n in ("user_ptr", "train_m", "train_r", "train_d"))
    ptr, items, ratings, d = (np.asarray(x) for x in (ptr, items, ratings, d))
    qu, qm, qd, truth = (load(n, mmap=False) for n in ("probe_u", "probe_m", "probe_d", "probe_r"))
    a = probe_mask_A()
    U, N = len(ptr) - 1, len(items)
    ndays = int(max(d.max(), qd.max(), load("qual_d").max(initial=0))) + 1
    mu = float(ratings.mean(dtype=np.float64))

    day_ptr, days, slot = _user_days(ptr, d)
    qslot = gpu(_find_days(qu, qd, day_ptr, days)).long()
    n_slots = len(days)
    del days, day_ptr

    # both orderings of the training rows live on the GPU (about 2 GB for the full data)
    um, ur, ud, uslot = gpu(items), gpu(ratings), gpu(d), gpu(slot)
    mptr, perm = item_order(items)
    iu = gpu(np.repeat(np.arange(U, dtype=np.int32), np.diff(ptr))[perm])
    ir, idd, islot = gpu(ratings[perm]), gpu(d[perm]), gpu(slot[perm])
    del perm, slot
    user_batches, movie_batches = chunks(ptr, budget), chunks(mptr, budget)
    uptr, mptr = gpu(ptr), gpu(mptr)

    D = factors + 1
    P = 0.1 * torch.randn(U, D, device=DEVICE)
    Q = 0.1 * torch.randn(NMOVIES, D, device=DEVICE)
    P[:, -1] = Q[:, -1] = 0
    bit = torch.zeros(NMOVIES * NBINS, device=DEVICE)
    bday = torch.zeros(n_slots, device=DEVICE)
    err = torch.empty(N, device=DEVICE)
    alpha, lam_bit, lam_day = 1.5, 100.0, 10.0

    def tbin(days_):
        return days_.long() * NBINS // ndays

    def user_offset(pos, o, ids):
        return mu + bit[o * NBINS + tbin(ud[pos])] + bday[uslot[pos].long()]

    def movie_offset(pos, o, ids):
        return mu + bit[ids[:, None] * NBINS + tbin(idd[pos])] + bday[islot[pos].long()]

    def predict(u, m, t, s):
        """s = user-day slot, -1 if the user has no training rating that day."""
        day = bday[s.clamp_min(0)] * (s >= 0)
        return (mu + P[u, -1] + Q[m, -1] + (P[u, :-1] * Q[m, :-1]).sum(1)
                + bit[m * NBINS + tbin(t)] + day)

    def bit_index(s, e):
        return um[s:e].long() * NBINS + tbin(ud[s:e])

    def day_index(s, e):
        return uslot[s:e].long()

    qu_, qm_, qd_ = gpu(qu).long(), gpu(qm).long(), gpu(qd)
    total, kept, info = 0, 0, {}
    for it in range(1, iters + 1):
        t0 = time.time()
        for X, Y, p, batches, other, r, offset in ((P, Q, uptr, user_batches, um, ur, user_offset),
                                                   (Q, P, mptr, movie_batches, iu, ir, movie_offset)):
            if it == 1:  # a hyperprior fitted to the random init would shrink everything to zero
                mu0, Lam = torch.zeros(D, device=DEVICE), 5 * torch.eye(D, device=DEVICE)
            else:
                mu0, Lam = hyper(X)
            sample_side(X, Y, p, batches, other, r, offset, alpha, mu0, Lam)
        for s in range(0, N, PASS):
            e = min(s + PASS, N)
            u = torch.searchsorted(uptr, torch.arange(s, e, device=DEVICE), right=True) - 1
            err[s:e] = ur[s:e] - predict(u, um[s:e].long(), ud[s:e], uslot[s:e].long())
        bit = sample_bias(err, bit_index, bit, lam_bit, alpha)
        bday = sample_bias(err, day_index, bday, lam_day, alpha)
        lam_bit, lam_day = precision(bit), precision(bday)
        sse = sum(float(x.square().sum(dtype=torch.float64)) for x in err.split(PASS))
        alpha = float(np.random.gamma(1 + N / 2, 1 / (1 + sse / 2)))

        sample = torch.cat([predict(*q) for q in zip(*(x.split(PASS) for x in (qu_, qm_, qd_, qslot)))]).cpu().numpy()
        if it > burn:
            total, kept = total + sample.astype(np.float64), kept + 1
        pred = total / kept if kept else sample
        score = rmse(np.clip(pred, 1, 5)[a], truth[a])
        seconds = time.time() - t0
        print(f"{name} iter {it}: rmse_A={score:.5f} sample={rmse(np.clip(sample, 1, 5)[a], truth[a]):.5f} "
              f"alpha={alpha:.2f} {seconds:.1f}s", flush=True)
        info = save_preds(name, pred, dict(model="bpmf", factors=factors, iters=it, burn=burn, averaged=kept,
                                           seed=seed, iter_seconds=round(seconds, 1)))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", type=int, default=100)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--burn", type=int, default=15, help="samples discarded before averaging")
    ap.add_argument("--name")
    ap.add_argument("--budget", type=int, default=300_000, help="padded ratings per batch; lower if GPU OOM")
    ap.add_argument("--seed", type=int, default=0)
    train(**vars(ap.parse_args()))
