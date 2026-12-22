import numpy as np
import pytest

from src import common, data, mf


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """60 users x 40 movies with bias + rank-2 structure, every 8th rating held out as probe."""
    root = tmp_path_factory.mktemp("tiny")
    raw = root / "data"
    raw.mkdir()
    rng = np.random.default_rng(1)
    users = np.sort(rng.choice(100000, 60, replace=False)) + 1
    bu, bi = rng.normal(0, 0.6, 60), rng.normal(0, 0.6, 40)
    p, q = rng.normal(0, 0.6, (60, 2)), rng.normal(0, 0.6, (40, 2))
    combined, probe, held, qual, n = [], [], {}, [], 0
    for m in range(40):
        combined.append(f"{m + 1}:")
        probe.append(f"{m + 1}:")
        for u in range(60):
            if rng.random() < 0.6:
                r = int(np.clip(round(3.2 + bu[u] + bi[m] + p[u] @ q[m]), 1, 5))
                date = f"200{rng.integers(0, 6)}-0{rng.integers(1, 10)}-15"
                combined.append(f"{users[u]},{r},{date}")
                n += 1
                if n % 8 == 0:
                    probe.append(f"{users[u]}")
                    held[(u, m)] = r
    qual = ["1:", f"{users[0]},1998-10-02", f"{users[1]},2005-12-31"]
    (raw / "combined_data_1.txt").write_text("\n".join(combined) + "\n")
    (raw / "probe.txt").write_text("\r\n".join(probe) + "\r\n")  # CRLF must parse too
    (raw / "qualifying.txt").write_text("\n".join(qual))  # no trailing newline
    stats = data.build(raw, root / "cache")
    return root, stats, n, held, users


def test_parsing_and_probe_exclusion(tiny, monkeypatch):
    root, stats, n, held, users = tiny
    monkeypatch.setenv("REC_CACHE", str(root / "cache"))
    L = common.load
    assert stats["total"] == n and stats["probe"] == len(held) and stats["train"] == n - len(held)
    assert np.array_equal(L("user_ids"), users)
    train = set(zip(L("train_u").tolist(), L("train_m").tolist()))
    assert len(train) == n - len(held) and not train & set(held)
    probe = list(zip(L("probe_u").tolist(), L("probe_m").tolist()))
    assert probe == list(held) and L("probe_r").tolist() == list(held.values())  # file order
    assert L("qual_u").tolist() == [0, 1] and L("qual_d").tolist() == [1, 2648]
    ptr, u, d = L("user_ptr"), L("train_u"), L("train_d")
    assert all((u[a:b] == i).all() and (np.diff(d[a:b]) >= 0).all() for i, (a, b) in enumerate(zip(ptr, ptr[1:])))
    imp_ptr, imp_m = L("imp_ptr"), L("imp_m")
    assert imp_ptr[-1] == n + 2
    assert {(i, j) for i in range(60) for j in imp_m[imp_ptr[i]:imp_ptr[i + 1]].tolist()} >= train | set(held)
    mask = common.probe_mask_A()
    assert mask.sum() == len(held) // 2


def test_sample(tiny):
    root = tiny[0]
    stats = data.build(root / "data", root / "cache_sample", sample=20)
    assert stats["users"] == 20 and stats["train"] == stats["total"] - stats["probe"]


@pytest.mark.parametrize("model", ["baseline", "svd", "svdpp", "timesvdpp"])
def test_model_beats_global_mean(tiny, monkeypatch, model):
    root = tiny[0]
    monkeypatch.setenv("REC_CACHE", str(root / "cache"))
    monkeypatch.chdir(root)
    info = mf.train(model, factors=4, epochs=40)
    truth, a = common.load("probe_r"), common.probe_mask_A()
    mean_rmse = common.rmse(np.full(a.sum(), common.load("train_r").mean()), truth[a])
    assert info["rmse_A"] < mean_rmse - 0.02
    name = model if model == "baseline" else f"{model}_f4"
    assert common.rmse(np.load(root / "preds" / f"{name}.npy")[a], truth[a]) == pytest.approx(info["rmse_A"])
    if model != "baseline":
        saved = np.load(root / "cache" / "models" / f"{name}.npz")
        assert saved["P"].shape == (60, 4) and saved["Q"].shape == (data.NMOVIES, 4)
