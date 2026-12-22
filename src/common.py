"""Cache loading, probe split and prediction saving shared by all models."""
import json
import os
from pathlib import Path

import numpy as np


def cache_dir():
    return Path(os.environ.get("REC_CACHE", "cache"))


def final():
    """Final mode (REC_CACHE=cache_full): train includes probe, "probe_*" are the qualifying rows, probe_r is zeros."""
    return cache_dir().name == "cache_full"


def preds_dir():
    return Path({"cache_sample": "preds_sample", "cache_full": "preds_full"}.get(cache_dir().name, "preds"))


def run1_epochs(name, default, key="epochs"):
    """Final mode: the epoch count run 1 ended on. Default mode and smoke_* names keep `default`."""
    if not final() or name.startswith("smoke"):
        return default
    return json.loads((Path("preds") / f"{name}.json").read_text())[key]


def load(name, mmap=True):
    return np.load(cache_dir() / f"{name}.npy", mmap_mode="r" if mmap else None)


def probe_mask_A():
    """Random half of probe. A = tuning / blend fit; B (= ~A) = final report only."""
    n = len(load("probe_u"))
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    return mask


def rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred, np.float64) - np.asarray(true, np.float64)) ** 2)))


def save_preds(name, pred, extra: dict):
    """Write preds/<name>.npy (clipped, probe order) and <name>.json with rmse_A / rmse_B."""
    pred = np.clip(np.asarray(pred, np.float32), 1, 5)
    true, a = load("probe_r"), probe_mask_A()
    nan = float("nan")  # final mode has no labels
    info = {"rmse_A": nan if final() else rmse(pred[a], true[a]),
            "rmse_B": nan if final() else rmse(pred[~a], true[~a]), **extra}
    out = preds_dir()
    out.mkdir(exist_ok=True)
    # write then rename, so a killed run never leaves a truncated file
    np.save(out / f"{name}.tmp.npy", pred)
    os.replace(out / f"{name}.tmp.npy", out / f"{name}.npy")
    (out / f"{name}.json.tmp").write_text(json.dumps(info, indent=2))
    os.replace(out / f"{name}.json.tmp", out / f"{name}.json")
    return info
