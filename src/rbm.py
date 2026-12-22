"""Conditional RBM (Salakhutdinov, Mnih, Hinton, ICML 2007).

One RBM per user, all sharing weights. Visible units: a softmax over 5 ratings per rated movie.
Hidden units are also conditioned on r, the 0/1 vector of every movie the user rated, including
probe/qualifying pairs whose rating is unknown. Trained with CD-T.
"""
import argparse
import time

import numpy as np
import torch

from src.common import final, load, probe_mask_A, rmse, run1_epochs, save_preds
from src.data import NMOVIES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def ranges(ptr, users):
    """Positions of all rows of `users` in a ptr-indexed array, and each row's place in the batch."""
    count = ptr[users + 1] - ptr[users]
    row = np.repeat(np.arange(len(users)), count)
    pos = np.arange(count.sum()) + np.repeat(ptr[users] - (np.cumsum(count) - count), count)
    return row, pos


def to_gpu(a):
    return torch.from_numpy(np.asarray(a, np.int64)).to(DEVICE)


def train(hidden=100, epochs=30, name=None, batch=500, lr=0.01, T=1, seed=0):
    name = name or f"rbm_h{hidden}"
    epochs = run1_epochs(name, epochs)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ptr, items, r = (load(n, mmap=False) for n in ("user_ptr", "train_m", "train_r"))
    imp_ptr, imp_m = load("imp_ptr", mmap=False), load("imp_m", mmap=False)
    qu, qm, truth = (load(n, mmap=False) for n in ("probe_u", "probe_m", "probe_r"))
    a = probe_mask_A()
    n_users = len(ptr) - 1

    W = 0.01 * torch.randn(NMOVIES, 5, hidden, device=DEVICE)
    D = torch.zeros(NMOVIES, hidden, device=DEVICE)
    bh = torch.zeros(hidden, device=DEVICE)
    # visible biases start at each movie's log rating frequencies
    freq = np.bincount(items.astype(np.int64) * 5 + r - 1, minlength=NMOVIES * 5).reshape(NMOVIES, 5) + 1.0
    bv = torch.from_numpy(np.log(freq / freq.sum(1, keepdims=True)).astype(np.float32)).to(DEVICE)
    mW, mD, mbv, mbh = (torch.zeros_like(x) for x in (W, D, bv, bh))

    def conditional(users):
        row, pos = ranges(imp_ptr, users)
        R = torch.zeros(len(users), NMOVIES, device=DEVICE)
        R[to_gpu(row), to_gpu(imp_m[pos])] = 1
        return R

    def visible(users):
        row, pos = ranges(ptr, users)
        row, m, k = to_gpu(row), to_gpu(items[pos]), to_gpu(r[pos]) - 1
        V = torch.zeros(len(users), NMOVIES, 5, device=DEVICE)
        V[row, m, k] = 1
        return V.flatten(1)

    def hidden_prob(V, R):
        return torch.sigmoid(V @ W.view(-1, hidden) + R @ D + bh)

    def step(users):
        V, R = visible(users), conditional(users)
        mask = V.view(len(users), NMOVIES, 5).sum(2, keepdim=True)
        ph = hidden_prob(V, R)
        pn, Vn = ph, V
        for _ in range(T):
            h = torch.bernoulli(pn)
            logits = (h @ W.view(-1, hidden).T).view(len(users), NMOVIES, 5) + bv
            Vn = (logits.softmax(2) * mask).flatten(1)  # reconstruct only the rated movies
            pn = hidden_prob(Vn, R)
        # per-movie gradients are averaged over that movie's raters in the batch
        seen = mask.sum(0).clamp_min(1)  # (movies, 1)
        imp_seen = R.sum(0).clamp_min(1).unsqueeze(1)
        gW = (V.T @ ph - Vn.T @ pn).view(NMOVIES, 5, hidden) / seen.unsqueeze(2)
        gbv = (V - Vn).sum(0).view(NMOVIES, 5) / seen
        gD = R.T @ (ph - pn) / imp_seen
        gbh = (ph - pn).mean(0)
        for p, mom, g, decay in ((W, mW, gW, 0.001), (D, mD, gD, 0.001), (bv, mbv, gbv, 0), (bh, mbh, gbh, 0)):
            mom.mul_(momentum).add_(g - decay * p, alpha=lr)
            p.add_(mom)

    probe_users, user_row = np.unique(qu, return_inverse=True)
    order = np.argsort(user_row, kind="stable")
    start = np.searchsorted(user_row[order], np.arange(0, len(probe_users) + batch, batch))

    def predict():
        pred = np.empty(len(qu), np.float32)
        stars = torch.arange(1.0, 6.0, device=DEVICE)
        for n, s in enumerate(range(0, len(probe_users), batch)):
            users = probe_users[s:s + batch]
            h = hidden_prob(visible(users), conditional(users))
            q = order[start[n]:start[n + 1]]
            m = to_gpu(qm[q])
            logits = bv[m] + torch.einsum("qkf,qf->qk", W[m], h[to_gpu(user_row[q] - s)])
            pred[q] = (logits.softmax(1) @ stars).cpu().numpy()
        return pred

    global_mean = np.full(len(truth), r.mean(dtype=np.float64))
    print(f"{name}: global_mean rmse_A={rmse(global_mean[a], truth[a]):.5f}", flush=True)
    best, info = np.inf, {}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        momentum = 0.5 if epoch <= 5 else 0.9
        users = rng.permutation(n_users)
        for s in range(0, n_users, batch):
            step(users[s:s + batch])
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - t0
        pred = predict()
        score = rmse(pred[a], truth[a])
        print(f"{name} epoch {epoch}: rmse_A={score:.5f} train={seconds:.1f}s", flush=True)
        if final() or score < best:
            best = score
            info = save_preds(name, pred, dict(model="rbm", hidden=hidden, epochs=epoch, T=T,
                                               batch=batch, lr=lr, seed=seed))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--name")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--T", type=int, default=1, help="Gibbs steps in CD-T")
    ap.add_argument("--seed", type=int, default=0)
    train(**vars(ap.parse_args()))
