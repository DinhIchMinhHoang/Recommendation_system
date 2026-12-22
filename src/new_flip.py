"""Flipped SVD++: implicit feedback on the movie side.

r = mu + b_i + b_u + p_u . (q_i + |R(i)|^-0.5 * sum_{v in R(i)} y_v), where R(i) is the set of users
who rated or were queried about movie i. It is mf.py's SVD++ kernel with users and movies swapped.
"""
import argparse
import time

import numba
import numpy as np

from src.common import load, probe_mask_A, rmse, save_preds
from src.data import NMOVIES
from src.mf import DECAY, LR, REG, _add_implicit, _epoch, _predict


@numba.njit(cache=True)
def item_order(items):
    """Counting sort of the rows by movie: (ptr, perm) with perm[ptr[i]:ptr[i+1]] the rows of movie i."""
    ptr = np.zeros(NMOVIES + 1, np.int64)
    for i in items:
        ptr[i + 1] += 1
    ptr = np.cumsum(ptr)
    at = ptr[:-1].copy()
    perm = np.empty(len(items), np.int32)
    for k in range(len(items)):
        perm[at[items[k]]] = k
        at[items[k]] += 1
    return ptr, perm


def by_movie(user_ptr, items, *values):
    """Movie-ordered (ptr, user of each row, *values) from user-ordered rows."""
    ptr, perm = item_order(np.asarray(items))
    users = np.repeat(np.arange(len(user_ptr) - 1, dtype=np.int32), np.diff(user_ptr))
    return (ptr, users[perm], *(v[perm] for v in values))


def train(factors=50, epochs=30, name=None, seed=0):
    name = name or "new_flip"
    user_ptr, items, ratings = load("user_ptr", mmap=False), load("train_m"), load("train_r")
    mu = float(ratings.mean(dtype=np.float64))
    ptr, users, r = by_movie(user_ptr, items, ratings)
    # shortcut: _epoch decays y_v once per rating of the movie, so on full data the most popular movies
    # regularize y much harder than ordinary SVD++; keep it: with a 30x weaker y decay full data diverges to nan
    imp_ptr, imp_u = by_movie(load("imp_ptr", mmap=False), load("imp_m"))
    pu, pm, truth = (load(n, mmap=False) for n in ("probe_u", "probe_m", "probe_r"))
    mask = probe_mask_A()
    U = len(user_ptr) - 1

    rng = np.random.default_rng(seed)

    def zeros(*shape):
        return np.zeros(shape, np.float32)

    # "u" side of the kernel = movies, "i" side = users
    bm, bu = zeros(NMOVIES), zeros(U)
    P = rng.normal(0, 0.1 / factors ** 0.5, (NMOVIES, factors)).astype(np.float32)
    Q = rng.normal(0, 0.1 / factors ** 0.5, (U, factors)).astype(np.float32)
    Y = zeros(U, factors)
    # temporal terms are unused (temporal=False) but the kernel signature needs arrays
    t1, t2 = zeros(1), zeros(1, 1)
    AP = zeros(NMOVIES, factors)  # full size: the kernels read AP[u, f] even when temporal=False
    d, slot = np.zeros(1, np.int16), np.zeros(1, np.int32)
    tu = np.zeros(1)

    best, bad, info = np.inf, 0, {}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        _epoch(rng.permutation(NMOVIES), ptr, users, r, d, slot, tu, 1, imp_ptr, imp_u, mu,
               bm, bu, t1, t2, t1, t1, t1, P, Q, Y, AP, LR * DECAY ** (epoch - 1), REG, True, False)
        seconds = time.time() - t0
        full_P = _add_implicit(P, imp_ptr, imp_u, Y)
        pred = np.clip(_predict(pm, pu, d, slot, tu, 1, mu, bm, bu, t1, t2, t1, t1, t1,
                                full_P, Q, AP, False), 1, 5)
        score = rmse(pred[mask], truth[mask])
        print(f"{name} epoch {epoch}: rmse_A={score:.5f} train={seconds:.1f}s", flush=True)
        if score < best:
            best, bad = score, 0
            info = save_preds(name, pred, dict(model="flip_svdpp", factors=factors, epochs=epoch, seed=seed,
                                               epoch_seconds=round(seconds, 1)))
        else:
            bad += 1
            if bad == 2:
                break
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--factors", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--name")
    ap.add_argument("--seed", type=int, default=0)
    train(**vars(ap.parse_args()))
