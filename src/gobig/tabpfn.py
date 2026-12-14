"""SAML-D and HMDA on the TabPFN API: same rows, same features and same test set as LightGBM.

Finished runs are skipped, so this can be stopped and started freely. Each run is quoted
first and is not sent if it costs more than --max-tokens.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import api, config, hmda, lgbm, metrics, runlog, samld


def run_samld(features: Path, version: str, sizes, seeds, *, columns: str, max_tokens: int, memory_gb: float = 2) -> None:
    ds = samld.SamlD(features, columns=columns, memory_gb=memory_gb)
    win = ds.window_meta()
    at, w = samld.sample_test(win.y.to_numpy(), config.SAMLD_TEST_NEGATIVES)
    x_test, test = ds.load_window().iloc[at].reset_index(drop=True), win.iloc[at]
    del win
    for n in sizes:
        rows = ds.n_train if n == config.FULL else n
        if version == "v3.5" and rows > config.TABPFN35_MAX_ROWS:
            print(f"TabPFN-3.5 stops at {config.TABPFN35_MAX_ROWS:,} rows: skipping {rows:,}")
            continue
        for seed in seeds:
            rid = runlog.run_id("samld", "laundering", f"tabpfn-{version}", rows, seed, columns)
            if runlog.exists(rid):
                continue
            x, y, _ = ds.load_train(n, seed)
            scores, rec = api.fit_predict(version, x, y, x_test, task="classification", seed=seed,
                                          max_tokens=max_tokens, state=config.DATA / "state" / f"{rid}.json")  # fmt: skip
            m = metrics.evaluate(test.y.to_numpy(), scores, w, test.typology.to_numpy(), window_rows=ds.n_window,
                                 budgets=config.REVIEW_BUDGETS, targets=config.CATCH_TARGETS, shortcut=test.shortcut.to_numpy())  # fmt: skip
            runlog.save(rid, {
                "dataset": "samld", "period": ds.period, "task": "laundering", "model": f"tabpfn-{version}",
                "feature_set": columns, "n_train": rows, "is_full": rows == ds.n_train, "n_train_positives": int(y.sum()),
                "n_features": x.shape[1], "seed": seed, "test_setting": config.SAMLD_TEST_SETTING, "n_test": len(scores), "n_test_positives": int(test.y.sum()),
                "metrics": m, **runlog.stamp(), **rec,
            }, scores)  # fmt: skip
            cases = m["by_case"]
            print(f"{rid}: AP {m['ap']:.4f}  alerts to catch 90% {m['alerts_to_catch_0.9']:.0f} (rule-caught cases only "
                  f"{cases['shortcut']['alerts_to_catch_0.9']:.0f}, other cases only {cases['other']['alerts_to_catch_0.9']:.0f})  "
                  f"{rec['time']}", flush=True)  # fmt: skip


def run_hmda(table: Path, task: str, version: str, sizes, seeds, *, max_tokens: int, memory_gb: float = 2) -> None:
    """Same training rows, features and test set as LightGBM on this HMDA task."""
    ds = hmda.Hmda(table, task, memory_gb=memory_gb)
    meta = ds.eval_meta("test")
    at = hmda.sample_test(meta, config.HMDA_TEST_ROWS[task])
    x_test, test = ds.load_eval("test").iloc[at].reset_index(drop=True), meta.iloc[at]
    kind = "classification" if task == "denial" else "regression"
    for n in sizes:
        rows = ds.n_train if n == config.FULL else n
        if version == "v3.5" and rows > config.TABPFN35_MAX_ROWS:
            print(f"TabPFN-3.5 stops at {config.TABPFN35_MAX_ROWS:,} rows: skipping {rows:,}")
            continue
        for seed in seeds:
            rid = runlog.run_id(f"hmda_{task}", task, f"tabpfn-{version}", rows, seed)
            if runlog.exists(rid):
                continue
            x, y, _ = ds.load_train(n, seed)
            if task == "denial":
                y = y.astype(int)
            scores, rec = api.fit_predict(version, x, y, x_test, task=kind, seed=seed, max_tokens=max_tokens,
                                          state=config.DATA / "state" / f"{rid}.json")  # fmt: skip
            m = lgbm.hmda_evaluate(task, test, scores)
            runlog.save(rid, {
                "dataset": f"hmda_{task}", "period": "2023", "task": task, "model": f"tabpfn-{version}",
                "feature_set": "all", "n_train": rows, "is_full": rows == ds.n_train,
                "n_train_positives": int(y.sum()) if task == "denial" else None, "n_features": x.shape[1], "seed": seed,
                "n_test": len(scores), "metrics": m, **runlog.stamp(), **rec,
            }, scores)  # fmt: skip
            head = "ap" if task == "denial" else "rmse_bp"
            print(f"{rid}: {head} {m[head]:.4f}  small lenders {m['small_lender'][head]:.4f}  {rec['time']}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("version", choices=sorted(api.ESTIMATORS))
    p.add_argument("--features", type=Path, default=config.DATA / "samld" / "features")
    p.add_argument("--sizes", type=int, nargs="+", default=[1_000_000, config.FULL], help="0 means every training row")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--columns", choices=samld.FEATURE_SETS, default="sender_view")
    p.add_argument("--max-tokens", type=int, required=True, help="most one run may cost")
    p.add_argument("--memory-gb", type=float, default=2)
    p.add_argument("--hmda", choices=hmda.TASKS, help="run an HMDA task instead of SAML-D")
    a = p.parse_args()
    api.load_token()
    if a.hmda:
        run_hmda(hmda.table_path(), a.hmda, a.version, a.sizes, a.seeds, max_tokens=a.max_tokens, memory_gb=a.memory_gb)
        runlog.table()
        return
    run_samld(a.features, a.version, a.sizes, a.seeds, columns=a.columns, max_tokens=a.max_tokens, memory_gb=a.memory_gb)
    runlog.table()


if __name__ == "__main__":
    main()
