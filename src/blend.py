"""Blend probe predictions: fit on probe half A only, report RMSE on half B.

`python -m src.blend --models "svd*,knn*,rbm*" --name blend1` (globs match names in preds/).
"""
import argparse
import json
from fnmatch import fnmatch

import lightgbm as lgb
import numpy as np

from src.common import load, preds_dir, probe_mask_A, rmse, save_preds

RIDGE = 1.0


def pick_models(globs, include_blends=False):
    names = []
    for path in sorted(preds_dir().glob("*.npy")):
        name, meta = path.stem, path.with_suffix(".json")
        if not any(fnmatch(name, g.strip()) for g in globs.split(",")) or not meta.exists():
            continue
        if include_blends or json.loads(meta.read_text()).get("model") != "blend":
            names.append(name)
    return names


def ridge(X, y, fit):
    """Ridge regression fitted on rows `fit` (y holds only those rows); predicts every row."""
    mean, ymean = X[fit].mean(0), y.mean()
    Z = X[fit] - mean
    w = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(X.shape[1]), Z.T @ (y - ymean))
    return (X - mean) @ w + ymean


def gbdt(X, y, fit, seed=0):
    """LightGBM fitted on rows `fit`, early stopping on a 20% split of them; predicts every row."""
    idx = np.random.default_rng(seed).permutation(len(y))
    n = len(y) // 5
    val, tr = idx[:n], idx[n:]
    rows = np.flatnonzero(fit)
    train_set = lgb.Dataset(X[rows[tr]], y[tr])
    model = lgb.train(
        dict(objective="regression", metric="rmse", learning_rate=0.03, num_leaves=31,
             min_data_in_leaf=200, lambda_l2=1.0, seed=seed, verbosity=-1),
        train_set, num_boost_round=3000, valid_sets=[lgb.Dataset(X[rows[val]], y[val], reference=train_set)],
        callbacks=[lgb.early_stopping(100, verbose=False)])
    return model.predict(X, num_iteration=model.best_iteration)


def blend(models, name, include_blends=False):
    names = [n for n in pick_models(models, include_blends) if n != name]
    if not names:
        raise SystemExit(f"no predictions in {preds_dir()} match {models!r}")
    X = np.column_stack([np.load(preds_dir() / f"{n}.npy") for n in names]).astype(np.float64)
    a = probe_mask_A()
    truth = load("probe_r")
    y_A = np.asarray(truth[a], np.float64)  # the only labels the fit sees

    linear = ridge(X, y_A, a)
    u, m = load("probe_u"), load("probe_m")
    user_count = np.diff(load("user_ptr"))
    movie_count = np.bincount(load("train_m"), minlength=int(m.max()) + 1)
    features = np.column_stack([X, np.log1p(user_count[u]), np.log1p(movie_count[m]), load("probe_d"), linear])
    boosted = gbdt(features, y_A, a)

    truth_B = truth[~a]  # report only
    for n, col in zip(names, X.T):
        print(f"{n}: rmse_B={rmse(col[~a], truth_B):.5f}")
    ridge_B = rmse(np.clip(linear, 1, 5)[~a], truth_B)
    print(f"ridge: rmse_B={ridge_B:.5f}")
    info = save_preds(name, boosted, dict(model="blend", inputs=names, rmse_B_ridge=ridge_B))
    print(f"gbdt:  rmse_B={info['rmse_B']:.5f}")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated globs of prediction names")
    ap.add_argument("--name", required=True)
    ap.add_argument("--include-blends", action="store_true")
    blend(**vars(ap.parse_args()))
