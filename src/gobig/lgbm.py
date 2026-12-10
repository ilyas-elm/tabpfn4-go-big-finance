"""LightGBM baseline: fixed parameters, number of trees chosen by early stopping.

For each training set: fit on all but its last month, pick the number of trees by average
precision on that month, then refit on all of its rows with that number. Every size therefore
uses exactly the rows TabPFN gets, and the scoring window is never used for tuning.

Scores for every row of the window are cached under data/scores, so changing the test set
or a metric re-evaluates without refitting.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import config, metrics, runlog, samld

PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
MAX_TREES, PATIENCE = 3000, 150


def fit(data: lgb.Dataset, y: np.ndarray, is_val: np.ndarray, params: dict) -> tuple[lgb.Booster, dict]:
    """`data` is binned once; the early-stopping split and the refit share it, which saves memory."""
    t0 = time.perf_counter()
    tr, va = data.subset(np.flatnonzero(~is_val)), data.subset(np.flatnonzero(is_val))
    stopped = lgb.train(params, tr, MAX_TREES, valid_sets=[va], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    trees = max(stopped.best_iteration, 1)
    info = {"trees": trees, "val_ap": stopped.best_score["valid_0"]["average_precision"],
            "val_positives": int(y[is_val].sum()), "select_s": time.perf_counter() - t0}  # fmt: skip
    del tr, va, stopped
    gc.collect()
    t0 = time.perf_counter()
    model = lgb.train(params, data, trees)
    return model, info | {"refit_s": time.perf_counter() - t0}


def rid_for(period: str, rows: int, seed: int, columns: str) -> str:
    return runlog.run_id("samld" if period == "test" else f"samld_{period}", "laundering", "lightgbm", rows, seed, columns)


def score_path(rid: str) -> Path:
    return config.DATA / "scores" / f"{rid}.npy"


def fit_and_score(ds: samld.SamlD, n: int, seed: int, rid: str) -> None:
    params = PARAMS | {"seed": seed, "num_threads": os.cpu_count()}
    t0 = time.perf_counter()
    x, y, is_val = ds.load_train(n, seed)
    cols = x.shape[1]
    data = lgb.Dataset(x, y, params=params, free_raw_data=True).construct()
    del x
    gc.collect()
    load_s = time.perf_counter() - t0
    model, info = fit(data, y, is_val, params)
    del data
    gc.collect()
    x_win = ds.load_window()
    t0 = time.perf_counter()
    scores = model.predict(x_win).astype(np.float32)
    record = {
        "dataset": "samld", "period": ds.period, "task": "laundering", "model": "lightgbm",
        "model_version": lgb.__version__, "feature_set": ds.feature_set, "n_train": len(y), "is_full": len(y) == ds.n_train,
        "n_train_positives": int(y.sum()), "n_features": cols, "seed": seed,
        "time": {"load_s": load_s, "fit_s": info["select_s"] + info["refit_s"],
                 "predict_s": time.perf_counter() - t0, "predict_rows": len(scores)},
        "fit": info, "params": PARAMS | {"max_trees": MAX_TREES, "patience": PATIENCE}, **runlog.stamp(),
    }  # fmt: skip
    score_path(rid).parent.mkdir(parents=True, exist_ok=True)
    score_path(rid).with_suffix(".json").write_text(json.dumps(record))
    np.save(score_path(rid), scores)  # written last: its presence means the run is complete


def run_samld(features: Path, sizes, seeds, *, columns: str, period: str = "test", memory_gb: float = 2) -> None:
    ds = samld.SamlD(features, columns=columns, period=period, memory_gb=memory_gb)
    win = ds.window_meta()
    y, typology, shortcut = win.y.to_numpy(), win.typology.to_numpy(), win.shortcut.to_numpy()
    negatives = config.SAMLD_TEST_NEGATIVES if period == "test" else len(y)
    at, w = samld.sample_test(y, negatives)
    args = dict(window_rows=ds.n_window, budgets=config.REVIEW_BUDGETS, targets=config.CATCH_TARGETS)
    for n in sizes:
        for seed in seeds:
            rows = ds.n_train if n == config.FULL else n
            rid = rid_for(period, rows, seed, columns)
            if not score_path(rid).exists():
                fit_and_score(ds, n, seed, rid)
            s, record = np.load(score_path(rid)), json.loads(score_path(rid).with_suffix(".json").read_text())
            m = metrics.evaluate(y[at], s[at], w, typology[at], shortcut=shortcut[at], **args)
            full = metrics.evaluate(y, s, np.ones(len(y)), typology, shortcut=shortcut, **args)
            runlog.save(rid, record | {"n_test": len(at), "n_test_positives": int(y.sum()), "metrics": m,
                                       "window_metrics": full}, None)  # fmt: skip
            print(f"{rid}: window AP {full['ap']:.4f}  alerts to catch 90% {full['alerts_to_catch_0.9']:.0f}  "
                  f"recall@0.1% {full['recall@0.001']:.3f}  @1% {full['recall@0.01']:.3f}  trees {record['fit']['trees']}  "
                  f"fit {record['time']['fit_s']:.0f}s", flush=True)  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=config.DATA / "samld" / "features")
    p.add_argument("--sizes", type=int, nargs="+", default=list(config.SIZES), help="0 means every training row")
    p.add_argument("--seeds", type=int, nargs="+", default=list(config.SEEDS))
    p.add_argument("--columns", choices=samld.FEATURE_SETS, default="sender_view")
    p.add_argument("--period", choices=list(config.SAMLD_PERIODS), default="test")
    p.add_argument("--memory-gb", type=float, default=2)
    a = p.parse_args()
    run_samld(a.features, a.sizes, a.seeds, columns=a.columns, period=a.period, memory_gb=a.memory_gb)
    runlog.table()


if __name__ == "__main__":
    main()
