"""Top-N demo: `python -m src.recommend --model cache/models/X.npz --user <CustomerID> --n 10`."""
import argparse
import os

import numpy as np

from src.common import load


def titles():
    """movie index -> "title (year)"; titles may contain commas."""
    out = {}
    with open("data/movie_titles.csv", encoding="latin-1") as f:
        for line in f:
            i, year, title = line.rstrip("\n").split(",", 2)
            out[int(i) - 1] = f"{title} ({year})"
    return out


def recommend(model, user, n=10):
    ids = load("user_ids")
    u = int(np.searchsorted(ids, user))
    if u == len(ids) or ids[u] != user:
        raise SystemExit(f"unknown CustomerID {user}; try {ids[0]}")
    names = titles()

    ptr = load("user_ptr")
    rated = load("train_m")[ptr[u]:ptr[u + 1]]
    stars = load("train_r")[ptr[u]:ptr[u + 1]]
    print(f"Top rated by {user}:")
    for k in np.argsort(-stars, kind="stable")[:n]:
        print(f"  {stars[k]}  {names[int(rated[k])]}")

    if os.path.basename(model).startswith("timesvdpp"): raise SystemExit(f"{model} has no temporal terms, so scoring with it is wrong; use an svd/svdpp model")
    z = np.load(model)
    score = z["mu"] + z["bu"][u] + z["bi"] + z["Q"] @ z["P"][u]
    imp_ptr = load("imp_ptr")
    score[load("imp_m")[imp_ptr[u]:imp_ptr[u + 1]]] = -np.inf  # already rated, incl. probe/qualifying
    print(f"Recommended (predicted rating):")
    for i in np.argsort(-score)[:n]:
        if np.isfinite(score[i]):
            print(f"  {min(score[i], 5):.2f}  {names[int(i)]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--user", type=int, required=True)
    ap.add_argument("--n", type=int, default=10)
    recommend(**vars(ap.parse_args()))
