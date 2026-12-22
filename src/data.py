"""Parse the Netflix Prize text files into .npy arrays.

`python -m src.data` builds cache/; `--sample N` builds cache_sample/ from N random users.
"""
import argparse
import os
from pathlib import Path

import numba
import numpy as np

NMOVIES = 17770


@numba.njit(cache=True)
def _days(y, m, d):
    """Days since 1970-01-01 (Howard Hinnant's days_from_civil)."""
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m - 3 if m > 2 else m + 9) + 2) // 5 + d - 1
    return era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468


@numba.njit(cache=True)
def _parse(buf, movie, cust, rating, day):
    """One row per non-header line: "cust", "cust,date" or "cust,rating,date". Returns row count."""
    base = _days(1998, 10, 1)
    f = np.zeros(8, np.int64)  # numbers on the current line
    k = x = n = cur = 0
    digits = header = False
    for i in range(len(buf) + 1):
        c = buf[i] if i < len(buf) else 10
        if 48 <= c <= 57:
            x = x * 10 + c - 48
            digits = True
            continue
        if digits:
            f[k] = x
            k += 1
            x = 0
            digits = False
        if c == 58:  # ':'
            header = True
        elif c == 10:
            if header:
                cur = f[0] - 1
            elif k:
                movie[n] = cur
                cust[n] = f[0]
                rating[n] = f[1] if k == 5 else 0
                day[n] = _days(f[k - 3], f[k - 2], f[k - 1]) - base if k >= 4 else 0
                n += 1
            k = 0
            header = False
    return n


def parse(path):
    buf = np.fromfile(path, np.uint8)
    size = np.count_nonzero(buf == 10) + 1
    out = (np.empty(size, np.int16), np.empty(size, np.int32),
           np.empty(size, np.int8), np.empty(size, np.int16))
    n = _parse(buf, *out)
    return [a[:n] for a in out]


def build(data_dir="data", cache="cache", sample=None):
    data_dir, cache = Path(data_dir), Path(cache)
    parts = [parse(p) for p in sorted(data_dir.glob("combined_data_*.txt"))]
    m, c, r, d = (np.concatenate(x) for x in zip(*parts))
    del parts

    user_ids = np.unique(c)
    if sample:
        user_ids = np.sort(np.random.default_rng(0).choice(user_ids, min(sample, len(user_ids)), replace=False))
    U = len(user_ids)
    lookup = np.full(int(c.max()) + 1, -1, np.int32)
    lookup[user_ids] = np.arange(U, dtype=np.int32)

    u = lookup[c]
    del c
    if sample:
        keep = u >= 0
        u, m, r, d = u[keep], m[keep], r[keep], d[keep]
    total = len(u)

    def pairs(name):
        """probe / qualifying rows in file order, restricted to the kept users."""
        pm, pc, _, pd = parse(data_dir / name)
        pu = lookup[pc]
        keep = pu >= 0
        return pu[keep], pm[keep], pd[keep]

    probe_u, probe_m, _ = pairs("probe.txt")
    qual_u, qual_m, qual_d = pairs("qualifying.txt")

    # locate probe pairs among the ratings
    key = u.astype(np.int64) * NMOVIES + m
    order = np.argsort(key)
    key = key[order]
    probe_key = probe_u.astype(np.int64) * NMOVIES + probe_m
    pos = np.minimum(np.searchsorted(key, probe_key), total - 1)
    if not np.array_equal(key[pos], probe_key):
        raise ValueError("probe pair missing from combined_data")
    idx = order[pos]
    del key, order
    probe_r, probe_d = r[idx], d[idx]

    full = cache.name == "cache_full"  # final run: probe stays in train, the "probe" slot holds qualifying
    if full:
        probe_u, probe_m, probe_d = qual_u, qual_m, qual_d
        probe_r = np.zeros(len(qual_u), r.dtype)  # dummy: qualifying labels are unknown here
    else:
        keep = np.ones(total, bool)
        keep[idx] = False
        u, m, r, d = u[keep], m[keep], r[keep], d[keep]
    order = np.argsort(u.astype(np.int64) * 65536 + d, kind="stable")  # user, then date
    u, m, r, d = u[order], m[order], r[order], d[order]
    del order

    def ptr(users):
        return np.concatenate([[0], np.cumsum(np.bincount(users, minlength=U))]).astype(np.int64)

    extra_u, extra_m = ([], []) if full else ([probe_u], [probe_m])  # full: probe is already in u, m
    imp_u = np.concatenate([u, *extra_u, qual_u])
    imp_m = np.concatenate([m, *extra_m, qual_m])[np.argsort(imp_u, kind="stable")]

    cache.mkdir(parents=True, exist_ok=True)
    arrays = dict(user_ids=user_ids, train_u=u, train_m=m, train_r=r, train_d=d, user_ptr=ptr(u),
                  probe_u=probe_u, probe_m=probe_m, probe_r=probe_r, probe_d=probe_d,
                  qual_u=qual_u, qual_m=qual_m, qual_d=qual_d, imp_ptr=ptr(imp_u), imp_m=imp_m)
    for name, a in arrays.items():
        np.save(cache / f"{name}.npy", a)

    stats = dict(total=total, probe=len(probe_u), qualifying=len(qual_u), train=len(u),
                 users=U, movies=len(np.unique(np.concatenate([m, probe_m]))))
    print(" ".join(f"{k}={v}" for k, v in stats.items()), flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="build from N random users (seed 0)")
    args = ap.parse_args()
    build(cache=os.environ.get("REC_CACHE", "cache_sample" if args.sample else "cache"), sample=args.sample)
