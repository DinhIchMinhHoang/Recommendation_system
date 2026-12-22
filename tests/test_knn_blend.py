import numpy as np
import pytest

from src import blend, knn
from src.common import probe_mask_A, save_preds


def test_similarity_and_neighbours():
    rng = np.random.default_rng(0)
    M = rng.random((50, 8)) < 0.6
    X = np.where(M, rng.normal(size=M.shape), 0).astype(np.float32)
    ptr = np.concatenate([[0], np.cumsum(M.sum(1))])
    users, items = np.nonzero(M)
    S = knn.similarity(ptr, items.astype(np.int16), X[users, items], 8, shrink=10, chunk=7)
    for i, j in [(0, 1), (3, 5), (6, 2)]:
        both = M[:, i] & M[:, j]
        x, y, n = X[both, i], X[both, j], both.sum()
        want = (x @ y) / np.sqrt((x @ x) * (y @ y)) * n / (n + 10)
        assert S[i, j] == pytest.approx(want, rel=1e-4)
    assert np.all(np.diag(S) == 0)

    out = knn.neighbours(S, ptr, items, X[users, items], np.array([2]), np.array([0]), k=2)
    rated = items[ptr[2]:ptr[3]]
    top = rated[np.argsort(-S[0, rated])[:2]]
    w = np.maximum(S[0, top], 0)
    assert out[0] == pytest.approx((w @ X[2, top]) / (w.sum() + 1e-8), rel=1e-4)


def test_blend_fits_without_half_B_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REC_CACHE", str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()
    rng = np.random.default_rng(0)
    n = 6000
    truth = rng.integers(1, 6, n).astype(np.int8)
    arrays = dict(probe_r=truth, probe_u=rng.integers(0, 100, n), probe_m=rng.integers(0, 20, n),
                  probe_d=rng.integers(0, 2000, n), user_ptr=np.arange(101) * 30,
                  train_m=rng.integers(0, 20, 3000).astype(np.int16))
    for name, a in arrays.items():
        np.save(tmp_path / "cache" / f"{name}.npy", a)
    for name in ("m1", "m2"):
        save_preds(name, truth + rng.normal(0, 1, n), dict(model=name))

    info = blend.blend("m*", "out")
    first = np.load("preds/out.npy")
    assert info["rmse_B"] < 0.8  # two noisy models of rmse ~0.9 each
    assert blend.pick_models("*") == ["m1", "m2"]  # earlier blend output is excluded

    scrambled = truth.copy()
    b = ~probe_mask_A()
    scrambled[b] = 6 - scrambled[b]
    np.save(tmp_path / "cache" / "probe_r.npy", scrambled)
    blend.blend("m*", "out")
    np.testing.assert_array_equal(np.load("preds/out.npy"), first)
