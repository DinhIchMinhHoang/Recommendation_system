"""Deep autoencoder for CF (Kuchaiev & Ginsburg 2017): MSE on hidden ratings, SELU, high dropout, dense re-feeding.

User-based. Input: the user's ratings as residuals of a regularized baseline, plus the 0/1 vector of
movies rated or queried (imp_*, includes probe/qualifying pairs). Output: residual for every movie.
"""
import argparse
import time

import numpy as np
import torch
from torch import nn

from src.common import final, load, probe_mask_A, rmse, run1_epochs, save_preds
from src.data import NMOVIES
from src.knn import LAMBDA_I, LAMBDA_U
from src.rbm import DEVICE, ranges, to_gpu

CHUNK = 5_000_000
HIDE = 0.5  # share of each user's ratings hidden from the input and used as targets
# final mode has no labels to react to: halve the lr after the same epochs as run 1 did (from its log)
HALVE_AFTER = {"new_ae": (5, 11, 14, 16), "new_ae_d50": (5, 8, 10)}


def biases(ptr, items, r, mu):
    """knn.baseline's formulas, accumulated in chunks so 100M ratings need no large temporaries."""
    n_users = len(ptr) - 1
    total, count = np.zeros(NMOVIES), np.zeros(NMOVIES)
    for s in range(0, len(items), CHUNK):
        m = items[s:s + CHUNK]
        total += np.bincount(m, r[s:s + CHUNK] - mu, NMOVIES)
        count += np.bincount(m, minlength=NMOVIES)
    bi = (total / (LAMBDA_I + count)).astype(np.float32)
    total = np.zeros(n_users)
    for s in range(0, len(items), CHUNK):
        e = min(s + CHUNK, len(items))
        first, last = np.searchsorted(ptr, [s, e - 1], side="right") - 1
        u = np.repeat(np.arange(first, last + 1), np.diff(np.clip(ptr[first:last + 2], s, e)))
        total += np.bincount(u, r[s:e] - mu - bi[items[s:e]], n_users)
    return (total / (LAMBDA_U + np.diff(ptr))).astype(np.float32), bi


def network(hidden, code, dropout):
    sizes = [2 * NMOVIES, hidden, hidden, code, hidden, hidden, NMOVIES]
    layers = []
    for k, (i, o) in enumerate(zip(sizes, sizes[1:])):
        linear = nn.Linear(i, o)
        nn.init.normal_(linear.weight, std=i ** -0.5)  # LeCun normal, as SELU requires
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if k < len(sizes) - 2:
            layers.append(nn.SELU())
        if k == 2:
            layers.append(nn.Dropout(dropout))
    nn.init.zeros_(layers[-1].weight)  # start at the baseline
    return nn.Sequential(*layers).to(DEVICE)


def train(epochs=60, name=None, hidden=512, code=1024, dropout=0.8, batch=256, lr=0.0003, seed=0):
    name = name or "new_ae"
    epochs = run1_epochs(name, epochs)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ptr, imp_ptr = load("user_ptr", mmap=False), load("imp_ptr", mmap=False)
    items, r, imp_m = load("train_m"), load("train_r"), load("imp_m")
    qu, qm, truth = (load(n, mmap=False) for n in ("probe_u", "probe_m", "probe_r"))
    a = probe_mask_A()
    n_users = len(ptr) - 1
    mu = float(r.mean(dtype=np.float64))
    bu, bi = biases(ptr, items, r, mu)
    bu_gpu, bi_gpu = torch.from_numpy(bu).to(DEVICE), torch.from_numpy(bi).to(DEVICE)

    net = network(hidden, code, dropout)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def dense(users):
        """(residuals, rated mask, rated-or-queried flags), each users x movies."""
        row, pos = ranges(ptr, users)
        row, m = to_gpu(row), to_gpu(items[pos])
        X = torch.zeros(len(users), NMOVIES, device=DEVICE)
        M, F = torch.zeros_like(X), torch.zeros_like(X)
        values = torch.from_numpy(np.array(r[pos], np.float32)).to(DEVICE)
        X[row, m] = values - mu - bu_gpu[to_gpu(users)][row] - bi_gpu[m]
        M[row, m] = 1
        row, pos = ranges(imp_ptr, users)
        F[to_gpu(row), to_gpu(imp_m[pos])] = 1
        return X, M, F

    def update(loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    probe_users, user_row = np.unique(qu, return_inverse=True)
    order = np.argsort(user_row, kind="stable")
    start = np.searchsorted(user_row[order], np.arange(0, len(probe_users) + batch, batch))

    @torch.no_grad()
    def predict():
        net.eval()
        pred = mu + bu[qu] + bi[qm]
        for n, s in enumerate(range(0, len(probe_users), batch)):
            X, _, F = dense(probe_users[s:s + batch])
            out = net(torch.cat([X, F], 1))
            q = order[start[n]:start[n + 1]]
            pred[q] += out[to_gpu(user_row[q] - s), to_gpu(qm[q])].cpu().numpy()
        return pred

    best, bad, info = np.inf, 0, {}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        net.train()
        users = rng.permutation(n_users)
        for s in range(0, n_users, batch):
            X, M, F = dense(users[s:s + batch])
            # hide some ratings (flag stays 1, as for probe pairs) and score only those, else the net learns to copy
            H = M * (torch.rand_like(M) < HIDE)
            out = net(torch.cat([X * (1 - H), F], 1))
            update(((out - X) * H).square().sum() / H.sum().clamp_min(1))
            # dense re-feeding: the output is a new, complete training example
            y = out.detach()
            update((net(torch.cat([y, F], 1)) - y).square().mean())
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - t0
        pred = np.clip(predict(), 1, 5)
        score = rmse(pred[a], truth[a])
        print(f"{name} epoch {epoch}: rmse_A={score:.5f} lr={opt.param_groups[0]['lr']:.2g} "
              f"train={seconds:.1f}s", flush=True)
        if final() or score < best:
            best, bad = score, 0
            info = save_preds(name, pred, dict(model="autoencoder", hidden=hidden, code=code, dropout=dropout,
                                               epochs=epoch, batch=batch, lr=lr, seed=seed))
        else:
            bad += 1
            opt.param_groups[0]["lr"] *= 0.5
            if bad == 4:
                break
        if final() and epoch in HALVE_AFTER.get(name, ()):
            opt.param_groups[0]["lr"] *= 0.5
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--name")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--code", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.0003)
    ap.add_argument("--seed", type=int, default=0)
    train(**vars(ap.parse_args()))
