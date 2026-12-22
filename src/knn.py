"""Item-item kNN on residuals of a baseline, with shrunk Pearson similarity.

baseline : mu + b_i + b_u (regularized means on train), or an MF model via --residual-from
similarity: corr(e_i, e_j) over common raters * n_ij / (n_ij + shrink)
prediction: baseline + weighted residual of the K most similar movies the user rated
"""
import argparse
import os
import time

import numpy as np
import torch

from src.common import load, probe_mask_A, rmse, save_preds
from src.data import NMOVIES

LAMBDA_I, LAMBDA_U = 25, 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def baseline(u, m, r, n_users, n_movies, model=None):
    """Returns predict(u, m) -> baseline rating of each pair."""
    if model:
        if os.path.basename(model).startswith("timesvdpp"): raise SystemExit(f"{model} has no temporal terms, so residuals from it are wrong; use an svd/svdpp model")
        z = np.load(model)
        mu, bu, bi, P, Q = (z[k] for k in ("mu", "bu", "bi", "P", "Q"))
    else:
        mu = r.mean(dtype=np.float64)
        bi = np.bincount(m, r - mu, n_movies) / (LAMBDA_I + np.bincount(m, minlength=n_movies))
        bu = np.bincount(u, r - mu - bi[m], n_users) / (LAMBDA_U + np.bincount(u, minlength=n_users))
        P = Q = None

    def predict(u, m):
        out = np.empty(len(u), np.float32)
        for s in range(0, len(u), 2_000_000):  # chunked: 100M pairs would not fit in temporaries
            x, i = u[s:s + 2_000_000], m[s:s + 2_000_000]
            pred = mu + bu[x] + bi[i]
            if P is not None:
                pred += np.einsum("kf,kf->k", P[x], Q[i])
            out[s:s + 2_000_000] = pred
        return out

    return predict


def similarity(ptr, items, resid, n_movies, shrink, chunk=2048):
    """(n_movies, n_movies) float32 similarity. Users are densified `chunk` at a time on the GPU."""
    C, N, D = (torch.zeros(n_movies, n_movies, device=DEVICE) for _ in range(3))
    n_users = len(ptr) - 1
    for u0 in range(0, n_users, chunk):
        u1 = min(u0 + chunk, n_users)
        a, b = ptr[u0], ptr[u1]
        row = torch.from_numpy(np.repeat(np.arange(u1 - u0), np.diff(ptr[u0:u1 + 1]))).to(DEVICE)
        col = torch.from_numpy(items[a:b].astype(np.int64)).to(DEVICE)
        X = torch.zeros(u1 - u0, n_movies, device=DEVICE)
        M = torch.zeros_like(X)
        X[row, col] = torch.from_numpy(resid[a:b].astype(np.float32)).to(DEVICE)
        M[row, col] = 1
        C.addmm_(X.T, X)  # sum e_i e_j over common raters
        N.addmm_(M.T, M)  # number of common raters
        D.addmm_(X.square_().T, M)  # sum e_i^2 over raters of both i and j
        del X, M
    S = np.empty((n_movies, n_movies), np.float32)
    for s in range(0, n_movies, 1024):  # by row block, so no extra full matrix on the GPU
        e = min(s + 1024, n_movies)
        sim = C[s:e] / (D[s:e] * D[:, s:e].T).sqrt().clamp_min(1e-8)
        S[s:e] = (sim * N[s:e] / (N[s:e] + shrink)).cpu().numpy()
    np.fill_diagonal(S, 0)
    return S


def neighbours(S, ptr, items, resid, qu, qm, k):
    """Weighted residual of the top-k positively similar rated movies, for each query (qu, qm)."""
    out = np.zeros(len(qu), np.float32)
    order = np.argsort(qu, kind="stable")
    users, start = np.unique(qu[order], return_index=True)
    for u, a, b in zip(users, start, np.append(start[1:], len(qu))):
        lo, hi = ptr[u], ptr[u + 1]
        if lo == hi:
            continue
        q = order[a:b]
        sim = S[np.ix_(qm[q], items[lo:hi])]
        e = resid[lo:hi]
        if hi - lo > k:
            top = np.argpartition(sim, -k, axis=1)[:, -k:]
            sim, e = np.take_along_axis(sim, top, 1), e[top]
        w = np.maximum(sim, 0)
        out[q] = (w * e).sum(1) / (w.sum(1) + 1e-8)
    return out


def train(k=30, shrink=100, name=None, residual_from=None):
    name = name or f"knn_k{k}_s{shrink:g}"
    ptr, items, r = (load(n, mmap=False) for n in ("user_ptr", "train_m", "train_r"))
    u = load("train_u", mmap=False)
    qu, qm = load("probe_u", mmap=False), load("probe_m", mmap=False)
    base = baseline(u, items, r, len(ptr) - 1, NMOVIES, residual_from)
    resid = base(u, items)
    np.subtract(r, resid, out=resid)
    del u, r

    t0 = time.time()
    S = similarity(ptr, items, resid, NMOVIES, shrink)
    sim_seconds = time.time() - t0
    print(f"{name}: similarity {sim_seconds:.1f}s", flush=True)

    t0 = time.time()
    pred = np.clip(base(qu, qm) + neighbours(S, ptr, items, resid, qu, qm, k), 1, 5)
    info = save_preds(name, pred, dict(model="knn", k=k, shrink=shrink, residual_from=residual_from,
                                       sim_seconds=round(sim_seconds, 1)))
    a = probe_mask_A()
    truth = load("probe_r")
    global_mean = np.full(len(truth), load("train_r").mean(dtype=np.float64))
    print(f"{name}: rmse_A={info['rmse_A']:.5f} global_mean={rmse(global_mean[a], truth[a]):.5f} "
          f"baseline={rmse(np.clip(base(qu, qm), 1, 5)[a], truth[a]):.5f} predict={time.time() - t0:.1f}s")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--shrink", type=float, default=100)
    ap.add_argument("--name")
    ap.add_argument("--residual-from", help="mf model .npz to use instead of the baseline")
    train(**vars(ap.parse_args()))
