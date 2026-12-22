import numpy as np
import pytest
from test_data_mf import tiny  # noqa: F401  (fixture)

from src import common, new_ae, new_bpmf, new_flip
from src.knn import baseline


@pytest.mark.parametrize("name,fit", [
    ("new_bpmf", lambda: new_bpmf.train(factors=4, iters=30, burn=10)),
    ("new_ae", lambda: new_ae.train(epochs=30, hidden=32, code=32, batch=8, dropout=0.2)),
    ("new_flip", lambda: new_flip.train(factors=4, epochs=40)),
])
def test_model_beats_global_mean(tiny, monkeypatch, name, fit):  # noqa: F811
    root = tiny[0]
    monkeypatch.setenv("REC_CACHE", str(root / "cache"))
    monkeypatch.chdir(root)
    info = fit()
    truth, a = common.load("probe_r"), common.probe_mask_A()
    mean_rmse = common.rmse(np.full(a.sum(), common.load("train_r").mean()), truth[a])
    assert info["rmse_A"] < mean_rmse - 0.02
    assert common.rmse(np.load(root / "preds" / f"{name}.npy")[a], truth[a]) == pytest.approx(info["rmse_A"])


def test_item_order():
    items = np.random.default_rng(0).integers(0, 50, 1000).astype(np.int16)
    ptr, perm = new_flip.item_order(items)
    np.testing.assert_array_equal(perm, np.argsort(items, kind="stable"))
    assert ptr[-1] == 1000 and ptr[7] == (items < 7).sum()


def test_chunked_biases_match_knn_baseline(monkeypatch):
    rng = np.random.default_rng(0)
    ptr = np.concatenate([[0], np.cumsum(rng.integers(0, 9, 100))])
    items = rng.integers(0, 30, ptr[-1]).astype(np.int16)
    r = rng.integers(1, 6, ptr[-1]).astype(np.int8)
    users = np.repeat(np.arange(100), np.diff(ptr))
    monkeypatch.setattr(new_ae, "CHUNK", 7)
    bu, bi = new_ae.biases(ptr, items, r, r.mean())
    want = baseline(users, items, r, 100, new_ae.NMOVIES)(users, items)
    np.testing.assert_allclose(r.mean() + bu[users] + bi[items], want, rtol=1e-5)
