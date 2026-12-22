"""Score run-2 (preds_full/) predictions on the Netflix Prize quiz and test sets.

`python -m src.final`. The blend is fitted on run-1 probe predictions (preds/) only, then applied to the
qualifying predictions; the qualifying labels are loaded last and used for reporting only.
"""
import json
from pathlib import Path

import numpy as np

from src.blend import gbdt, ridge
from src.common import rmse
from src.data import NMOVIES

MODELS = ["baseline", "svd_f50", "svd_f200", "svdpp_f200", "timesvdpp_f50", "timesvdpp_f200",
          "c_svdpp_f200_r008", "c_timesvdpp_f200_r008", "knn_k30_s100", "knn_svdpp", "rbm_h100", "c_rbm_h200",
          "new_bpmf", "new_bpmf_f200", "new_ae", "new_ae_d50"]
LABELS = "data/external/qual_ratings.csv.gz"  # untrusted download, only ever parsed as CSV


def blend(names):
    """(ridge, gbdt) qualifying predictions."""
    load = lambda n: np.load(f"cache/{n}.npy")  # run-1 cache for both fit and apply
    P = np.column_stack([np.load(f"preds/{n}.npy") for n in names])
    Q = np.column_stack([np.load(f"preds_full/{n}.npy") for n in names])
    X = np.vstack([P, Q]).astype(np.float64)
    fit = np.arange(len(X)) < len(P)
    y = load("probe_r").astype(np.float64)
    linear = ridge(X, y, fit)
    u, m, d = (np.concatenate([load(f"probe_{k}"), load(f"qual_{k}")]) for k in "umd")
    user_count = np.diff(load("user_ptr"))
    movie_count = np.bincount(load("train_m"), minlength=NMOVIES)
    features = np.column_stack([X, np.log1p(user_count[u]), np.log1p(movie_count[m]), d, linear])
    return [np.clip(p[~fit], 1, 5) for p in (linear, gbdt(features, y, fit))]


def main():
    names = [n for n in MODELS if Path(f"preds_full/{n}.npy").exists()]
    if not names:
        raise SystemExit("no predictions in preds_full/")
    print("missing:", [n for n in MODELS if n not in names])
    preds = {n: np.load(f"preds_full/{n}.npy") for n in names}
    for label, group in (("classic", [n for n in names if not n.startswith("new_")]), ("all", names)):
        if group:
            preds[f"blend_{label}_ridge"], preds[f"blend_{label}_gbdt"] = blend(group)

    rating, is_test = np.loadtxt(LABELS, delimiter=",", skiprows=1, unpack=True)
    test = is_test == 0  # the file's flag is swapped relative to the published set sizes
    if (test.sum(), (~test).sum()) != (1_408_789, 1_408_342):
        raise SystemExit("unexpected quiz/test sizes")
    out = {"models": names}
    for n, p in preds.items():
        out[n] = {"quiz": rmse(p[~test], rating[~test]), "test": rmse(p[test], rating[test])}
        print(f"{n:28s} quiz={out[n]['quiz']:.5f} test={out[n]['test']:.5f}")
    Path("preds_full/final.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
