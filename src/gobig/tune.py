"""LightGBM tuned on the HMDA choice set, for the denial task. The test applications play no part.

Rules fixed before any tuned test score was looked at:

- Candidates: the untuned settings (number 0) and N_DRAWS random draws from SPACE, the same draws at
  every size. Learning rate stays at 0.1 and the number of trees is still chosen by early stopping
  on a tenth of the training rows, then refit on all of them, as for the untuned runs.
- At 100k, 300k and 1M rows every candidate is fit (seed 0). At 3M rows and full size, where one fit
  takes up to half an hour, only the untuned settings and the TOP best candidates at 1M are fit.
- The choice: the candidate with the highest AP on the choice set, all applicants, at that size.
- The chosen settings are then fit with seeds 1 and 2 too, and all three are scored on the same
  100,000 test applications as every other model. They are saved as model "lightgbm-tuned".

The choice set is a random 6.25% of 2023 applications, apart from the training rows and the test pool.

    python -m gobig.tune          every step; finished fits are skipped, so it can be stopped and restarted
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, hmda, lgbm, runlog

TASK = "denial"
MODEL = "lightgbm-tuned"
SPACE = {
    "num_leaves": [63, 127, 255, 511, 1023],
    "min_data_in_leaf": [20, 50, 100, 300],
    "feature_fraction": [0.5, 0.7, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
    # How finely categories such as the lender are split. The defaults (100, 10, 32) merge small lenders.
    "min_data_per_group": [10, 30, 100],
    "cat_smooth": [1.0, 10.0, 30.0],
    "max_cat_threshold": [32, 64, 128],
}
N_DRAWS, DRAW_SEED, TOP = 24, 20261217, 3
SEARCH = (100_000, 300_000, 1_000_000)
NARROW = (3_000_000, config.FULL)
LOG = config.RESULTS / "hmda_tuning.csv"


def candidates() -> list[dict]:
    """Number 0 is the untuned settings: no changes."""
    rng, out, seen = np.random.default_rng(DRAW_SEED), [{}], set()
    while len(out) <= N_DRAWS:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        key = tuple(c.values())
        if key not in seen:
            seen.add(key)
            out.append({k: (float(v) if isinstance(v, float) else int(v)) for k, v in c.items()})
    return out


def params(i: int, seed: int) -> dict:
    return lgbm.HMDA_PARAMS[TASK] | candidates()[i] | {"seed": seed, "num_threads": os.cpu_count()}


def path(rows: int, i: int, seed: int, split: str):
    return config.DATA / "scores" / "tune" / f"n{rows}-c{i}-s{seed}.{split}.npy"


def fit(ds: hmda.Hmda, rows: int, i: int, seed: int) -> dict:
    """One candidate fit; scores for the choice set and the test pool are cached, the fit record returned."""
    done = path(rows, i, seed, "test")
    if i == 0:  # the untuned runs already exist
        rid = lgbm.hmda_rid(TASK, rows, seed)
        return {"choice": lgbm.hmda_score_path(rid, "choice"), "test": lgbm.hmda_score_path(rid, "test"),
                "record": json.loads(lgbm.hmda_score_path(rid, "test").with_suffix(".json").read_text())}  # fmt: skip
    if not done.exists():
        p = params(i, seed)
        t0 = time.perf_counter()
        x, y, is_val = ds.load_train(config.FULL if rows == ds.n_train else rows, seed)
        cols = x.shape[1]
        data = lgb.Dataset(x, y, params=p, free_raw_data=True).construct()
        del x
        gc.collect()
        load_s = time.perf_counter() - t0
        model, info = lgbm.fit(data, y, is_val, p, lgbm.HMDA_MAX_TREES[TASK])
        del data
        gc.collect()
        done.parent.mkdir(parents=True, exist_ok=True)
        t0, n_pred = time.perf_counter(), 0
        for split in ("choice", "test"):
            x_eval = ds.load_eval(split)
            np.save(path(rows, i, seed, split), model.predict(x_eval).astype(np.float32))
            n_pred += len(x_eval)
            del x_eval
        record = {
            "dataset": f"hmda_{TASK}", "period": "2023", "task": TASK, "model": MODEL, "model_version": lgb.__version__,
            "feature_set": "all", "n_train": len(y), "is_full": len(y) == ds.n_train, "n_train_positives": int(y.sum()),
            "n_features": cols, "seed": seed, "tuned_candidate": i,
            "time": {"load_s": load_s, "fit_s": info["select_s"] + info["refit_s"], "predict_s": time.perf_counter() - t0,
                     "predict_rows": n_pred},
            "fit": info, "params": {k: v for k, v in p.items() if k != "num_threads"} | {"max_trees": lgbm.HMDA_MAX_TREES[TASK],
                                                                                     "patience": lgbm.PATIENCE},
        }  # fmt: skip
        done.with_suffix(".json").write_text(json.dumps(record))
    return {"choice": path(rows, i, seed, "choice"), "test": done, "record": json.loads(done.with_suffix(".json").read_text())}


def log() -> pd.DataFrame:
    return pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["n_train", "candidate", "seed"])


def search(ds: hmda.Hmda, sizes, which) -> None:
    """Fit candidates at each size (seed 0) and log their choice-set scores; nothing is scored on the test pool."""
    choice = ds.eval_meta("choice")
    for n in sizes:
        rows = ds.n_train if n == config.FULL else n
        for i in which(rows):
            if ((log().n_train == rows) & (log().candidate == i) & (log().seed == 0)).any():
                continue
            f = fit(ds, rows, i, 0)
            m = lgbm.hmda_evaluate(TASK, choice, np.load(f["choice"]))
            row = {"n_train": rows, "candidate": i, "seed": 0, "choice_ap": m["ap"], "choice_small_lender_ap": m["small_lender"]["ap"],
                   "trees": f["record"]["fit"]["trees"], "fit_s": round(f["record"]["time"]["fit_s"], 1),
                   "settings": json.dumps(candidates()[i])}  # fmt: skip
            pd.concat([log(), pd.DataFrame([row])]).sort_values(["n_train", "candidate"]).to_csv(LOG, index=False, float_format="%.6g")
            print(f"n={rows:,} candidate {i}: choice-set AP {m['ap']:.4f} (small lenders {m['small_lender']['ap']:.4f}), "
                  f"{row['trees']} trees, {row['fit_s']:.0f} s", flush=True)  # fmt: skip


def shortlist(rows: int = 1_000_000) -> list[int]:
    """The untuned settings and the TOP best candidates at `rows`."""
    g = log()[(log().n_train == rows) & (log().seed == 0)]
    if len(g) < N_DRAWS + 1:
        raise SystemExit(f"the search at {rows:,} rows is not finished")
    best = g[g.candidate != 0].sort_values(["choice_ap", "candidate"], ascending=[False, True]).candidate.head(TOP)
    return [0, *map(int, best)]


def chosen(rows: int) -> int:
    g = log()[(log().n_train == rows) & (log().seed == 0)]
    return int(g.sort_values(["choice_ap", "candidate"], ascending=[False, True]).candidate.iloc[0])


def record_runs(ds: hmda.Hmda, sizes) -> None:
    """The chosen settings at each size, three seeds, scored on the 100,000 test applications."""
    meta = ds.eval_meta("test")
    at = hmda.sample_test(meta, config.HMDA_TEST_ROWS[TASK])
    for n in sizes:
        rows = ds.n_train if n == config.FULL else n
        i = chosen(rows)
        for seed in config.SEEDS:
            rid = runlog.run_id(f"hmda_{TASK}", TASK, MODEL, rows, seed)
            if runlog.exists(rid):
                continue
            f = fit(ds, rows, i, seed)
            s = np.load(f["test"])
            rec = f["record"] | {"model": MODEL, "tuned_candidate": i, "settings": candidates()[i]}
            runlog.save(rid, rec | {"n_test": len(at), "metrics": lgbm.hmda_evaluate(TASK, meta.iloc[at], s[at]),
                                    "window_metrics": lgbm.hmda_evaluate(TASK, meta, s), **runlog.stamp()}, s[at])  # fmt: skip
            print(f"{rid}: candidate {i}, recorded", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--memory-gb", type=float, default=2)
    a = p.parse_args()
    ds = hmda.Hmda(hmda.table_path(), TASK, memory_gb=a.memory_gb)
    everyone = range(N_DRAWS + 1)
    search(ds, SEARCH, lambda rows: everyone)
    search(ds, NARROW, lambda rows: shortlist())
    record_runs(ds, (*SEARCH, *NARROW))
    runlog.table()


if __name__ == "__main__":
    main()
