"""Matrix factorization family trained by SGD (after Koren / BellKor).

baseline  : mu + b_u + b_i
svd       : baseline + q_i . p_u
svdpp     : p_u replaced by p_u + |N(u)|^-0.5 * sum_{j in N(u)} y_j
timesvdpp : "Collaborative Filtering with Temporal Dynamics"
            mu + b_u + alpha_u*dev_u(t) + b_u,day + (b_i + b_i,bin(t)) * (c_u + c_u,day)
            + q_i . (p_u + alpha_p_u*dev_u(t) + implicit term)
"""
import argparse
import os
import time

import numba
import numpy as np

from src.common import cache_dir, final, load, probe_mask_A, rmse, run1_epochs, save_preds
from src.data import NMOVIES

NBINS = 30
BETA = 0.4  # exponent of dev_u(t)
DECAY = 0.9  # per-epoch learning rate decay

# order:              b_u    b_i    alpha_u b_i,bin b_u,day c_u    c_u,day p,q,y  alpha_p
# static biases and factors: SVD++ paper (KDD'08)
LR = np.array([0.007, 0.007, 0, 0, 0, 0, 0, 0.007, 0])
REG = np.array([0.005, 0.005, 0, 0, 0, 0, 0, 0.015, 0])
# temporal biases: BellKor 2009 Grand Prize baseline predictors; alpha_p follows alpha_u
LR_T = np.array([0.003, 0.002, 0.00001, 0.00005, 0.005, 0.008, 0.002, 0.007, 0.00001])
REG_T = np.array([0.03, 0.03, 50, 0.1, 0.005, 0.01, 0.005, 0.015, 50])


@numba.njit(cache=True)
def _dev(diff):
    return np.sign(diff) * abs(diff) ** BETA


@numba.njit(cache=True)
def _user_days(ptr, d):
    """Distinct rating days per user (d is date-sorted within user) and each rating's day slot."""
    day_ptr = np.zeros(len(ptr), np.int64)
    days = np.empty(len(d), np.int16)
    slot = np.empty(len(d), np.int32)
    n = 0
    for u in range(len(ptr) - 1):
        for k in range(ptr[u], ptr[u + 1]):
            if k == ptr[u] or d[k] != d[k - 1]:
                days[n] = d[k]
                n += 1
            slot[k] = n - 1
        day_ptr[u + 1] = n
    return day_ptr, days[:n].copy(), slot


@numba.njit(cache=True)
def _find_days(u, d, day_ptr, days):
    """Day slot of each (user, day) pair, -1 if the user rated nothing that day in training."""
    slot = np.full(len(u), -1, np.int32)
    for k in range(len(u)):
        s, e = day_ptr[u[k]], day_ptr[u[k] + 1]
        j = s + np.searchsorted(days[s:e], d[k])
        if j < e and days[j] == d[k]:
            slot[k] = j
    return slot


@numba.njit(cache=True, fastmath=True)
def _epoch(users, ptr, items, ratings, d, slot, tu, ndays, imp_ptr, imp_m, mu,
           bu, bi, alpha, bib, but, cu, cut, P, Q, Y, AP, lr, reg, implicit, temporal):
    F = P.shape[1]
    pu = np.zeros(F, np.float32)
    sumy = np.zeros(F, np.float32)  # |N(u)|^-0.5 * sum y_j, kept current while user u trains
    acc = np.zeros(F, np.float32)  # gradient part of y_j, shared by all j in N(u)
    decay = 1 - lr[7] * reg[7]
    for u in users:
        if ptr[u] == ptr[u + 1]:
            continue
        if implicit:
            a, b = imp_ptr[u], imp_ptr[u + 1]
            norm = (b - a) ** -0.5
            sumy[:] = 0
            acc[:] = 0
            shrink = 1.0
            for x in range(a, b):
                j = imp_m[x]
                for f in range(F):
                    sumy[f] += norm * Y[j, f]
        for k in range(ptr[u], ptr[u + 1]):
            i = items[k]
            pred = mu + bu[u]
            if temporal:
                dev = _dev(d[k] - tu[u])
                t = slot[k]
                bn = d[k] * NBINS // ndays
                item = bi[i] + bib[i, bn]
                scale = cu[u] + cut[t]
                pred += alpha[u] * dev + but[t] + item * scale
            else:
                dev = 0.0
                pred += bi[i]
            for f in range(F):
                pu[f] = P[u, f] + sumy[f] + AP[u, f] * dev
                pred += pu[f] * Q[i, f]
            err = ratings[k] - pred

            bu[u] += lr[0] * (err - reg[0] * bu[u])
            if temporal:
                bi[i] += lr[1] * (err * scale - reg[1] * bi[i])
                alpha[u] += lr[2] * (err * dev - reg[2] * alpha[u])
                bib[i, bn] += lr[3] * (err * scale - reg[3] * bib[i, bn])
                but[t] += lr[4] * (err - reg[4] * but[t])
                cu[u] += lr[5] * (err * item - reg[5] * (cu[u] - 1))
                cut[t] += lr[6] * (err * item - reg[6] * cut[t])
            else:
                bi[i] += lr[1] * (err - reg[1] * bi[i])
            for f in range(F):
                q = Q[i, f]
                Q[i, f] += lr[7] * (err * pu[f] - reg[7] * q)
                P[u, f] += lr[7] * (err * q - reg[7] * P[u, f])
                if temporal:
                    AP[u, f] += lr[8] * (err * dev * q - reg[8] * AP[u, f])
            if implicit:
                # same result as updating every y_j after every rating, without the O(|N|) loop
                shrink *= decay
                for f in range(F):
                    q = Q[i, f]
                    acc[f] = decay * acc[f] + lr[7] * err * norm * q
                    sumy[f] = decay * sumy[f] + lr[7] * err * q
        if implicit:
            for x in range(a, b):
                j = imp_m[x]
                for f in range(F):
                    Y[j, f] = shrink * Y[j, f] + acc[f]


@numba.njit(cache=True, fastmath=True)
def _add_implicit(P, imp_ptr, imp_m, Y):
    """P + |N(u)|^-0.5 * sum y_j for every user."""
    out = P.copy()
    for u in range(len(P)):
        a, b = imp_ptr[u], imp_ptr[u + 1]
        if a == b:
            continue
        norm = np.float32((b - a) ** -0.5)
        for x in range(a, b):
            j = imp_m[x]
            for f in range(P.shape[1]):
                out[u, f] += norm * Y[j, f]
    return out


@numba.njit(cache=True, fastmath=True)
def _predict(u, m, d, slot, tu, ndays, mu, bu, bi, alpha, bib, but, cu, cut, P, Q, AP, temporal):
    out = np.empty(len(u), np.float32)
    for k in range(len(u)):
        x, i = u[k], m[k]
        pred = mu + bu[x]
        dev = 0.0
        if temporal:
            dev = _dev(d[k] - tu[x])
            t = slot[k]
            day_b = but[t] if t >= 0 else 0.0
            day_c = cut[t] if t >= 0 else 0.0
            pred += alpha[x] * dev + day_b + (bi[i] + bib[i, d[k] * NBINS // ndays]) * (cu[x] + day_c)
        else:
            pred += bi[i]
        for f in range(P.shape[1]):
            pred += (P[x, f] + AP[x, f] * dev) * Q[i, f]
        out[k] = pred
    return out


def train(model, factors=50, epochs=30, name=None, seed=0, freg=None, lr_mult=1.0, decay=DECAY):
    F = 0 if model == "baseline" else factors
    name = name or (model if F == 0 else f"{model}_f{F}")
    epochs = run1_epochs(name, epochs)
    implicit, temporal = model in ("svdpp", "timesvdpp"), model == "timesvdpp"
    lr, reg = (LR_T, REG_T) if temporal else (LR, REG)
    lr, reg = lr * lr_mult, reg.copy()
    if freg is not None:
        reg[7] = freg  # regularization of the p, q, y factors

    ptr, items, ratings, d = (load(n, mmap=False) for n in ("user_ptr", "train_m", "train_r", "train_d"))
    imp_ptr, imp_m = load("imp_ptr", mmap=False), load("imp_m", mmap=False)
    pu_, pm, pd, truth = (load(n, mmap=False) for n in ("probe_u", "probe_m", "probe_d", "probe_r"))
    mask = probe_mask_A()
    U = len(ptr) - 1
    ndays = int(max(d.max(), pd.max(), load("qual_d").max(initial=0))) + 1
    mu = float(ratings.mean(dtype=np.float64))

    day_ptr, days, slot = _user_days(ptr, d)
    probe_slot = _find_days(pu_, pd, day_ptr, days)
    count = np.diff(ptr)
    users_of = np.repeat(np.arange(U, dtype=np.int32), count)
    tu = np.bincount(users_of, weights=d, minlength=U) / np.maximum(count, 1)
    del users_of

    rng = np.random.default_rng(seed)

    def zeros(*shape):
        return np.zeros(shape, np.float32)

    bu, bi, alpha, bib = zeros(U), zeros(NMOVIES), zeros(U), zeros(NMOVIES, NBINS)
    but, cu, cut = zeros(len(days)), np.ones(U, np.float32), zeros(len(days))
    P = rng.normal(0, 0.1 / max(F, 1) ** 0.5, (U, F)).astype(np.float32)
    Q = rng.normal(0, 0.1 / max(F, 1) ** 0.5, (NMOVIES, F)).astype(np.float32)
    Y, AP = zeros(NMOVIES, F), zeros(U, F)

    best, bad, info = np.inf, 0, {}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        _epoch(rng.permutation(U), ptr, items, ratings, d, slot, tu, ndays, imp_ptr, imp_m, mu,
               bu, bi, alpha, bib, but, cu, cut, P, Q, Y, AP,
               lr * decay ** (epoch - 1), reg, implicit, temporal)
        seconds = time.time() - t0
        full_P = _add_implicit(P, imp_ptr, imp_m, Y) if implicit else P
        pred = np.clip(_predict(pu_, pm, pd, probe_slot, tu, ndays, mu, bu, bi, alpha, bib, but,
                                cu, cut, full_P, Q, AP, temporal), 1, 5)
        score = rmse(pred[mask], truth[mask])
        print(f"{name} epoch {epoch}: rmse_A={score:.5f} train={seconds:.1f}s", flush=True)
        if final() or score < best:  # final: fixed epoch count, keep the last
            best, bad = score, 0
            info = save_preds(name, pred, dict(model=model, factors=F, epochs=epoch, seed=seed,
                                               epoch_seconds=round(seconds, 1)))
            if F:
                out = cache_dir() / "models"
                out.mkdir(exist_ok=True)
                np.savez(out / f"{name}.tmp.npz", mu=mu, bu=bu, bi=bi, P=full_P, Q=Q)
                os.replace(out / f"{name}.tmp.npz", out / f"{name}.npz")
        else:
            bad += 1
            if bad == 2:
                break
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["baseline", "svd", "svdpp", "timesvdpp"])
    ap.add_argument("--factors", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--name")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freg", type=float, help="factor regularization (default: table value)")
    ap.add_argument("--lr-mult", type=float, default=1.0)
    ap.add_argument("--decay", type=float, default=DECAY)
    train(**vars(ap.parse_args()))
