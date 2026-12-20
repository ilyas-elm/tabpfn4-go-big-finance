"""The one comparison the 5M-token allowance pays for: HMDA denial, TabPFN-4, all rows vs 1M rows.

lightgbm free, no token. Is the LightGBM gain measurable on this test set with one seed per size?
check    free. Daily and monthly tokens left, the server's row limits, and the quote for both runs.
full     the full-size run, then stop. The fit is free; the prediction is charged.
small    the 1M-row run. Refused until `full` is done, and refused if the server reported fewer rows.
both     full, then small, with one token prompt. Goes on when the server reports no row count, stops
         when it reports fewer rows or when the full-size result is clearly broken.
export   free, needs the HMDA table. Puts the test labels and LightGBM's scores in results/predictions.
compare  free, needs only results/predictions. TabPFN-4 next to LightGBM on the same test rows.

Both runs use seed 0 and the same 100k test rows. Every server reply is logged to data/state/.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import api, config, hmda, lgbm, metrics, runlog

TASK, SEED, SMALL, TINY = "denial", 0, 1_000_000, 100_000
SEGMENTS = ("all", "small_lender")


class FewerRows(RuntimeError):
    """The server reported using fewer training rows than were sent."""


def run_id(rows: int) -> str:
    return runlog.run_id("hmda_denial", TASK, "tabpfn-v4", rows, SEED)


def log_path(rid: str):
    return config.DATA / "state" / f"{rid}.replies.jsonl"


def preflight(train_sizes: list[int], n_cols: int) -> list[int]:
    """Quote the runs still to pay for and refuse unless all of them fit in today's and this month's tokens."""
    from tabpfn_client.client import ServiceClient

    u = api.usage_numbers()
    show = ("daily_tokens_used", "daily_token_limit", "monthly_tokens_used", "monthly_token_limit", "daily_usage",
            "daily_limit", "daily_reset_time", "monthly_usage", "monthly_limit", "monthly_reset_time",
            "current_usage", "usage_limit", "reset_time")  # fmt: skip
    print("usage reported by the server:")
    for k in show:
        if u.get(k) is not None:
            print(f"  {k}: {u[k]}")
    limits = ServiceClient.get_settings()
    v4 = {str(getattr(k, "value", k)): v for k, v in limits.model_limits.items()}["v4"]
    print(f"v4 limits: {v4.train_set_max_rows:,} training rows, {v4.train_set_max_cells:,} cells per estimator, "
          f"{v4.train_set_max_upload_cells:,} cells per upload, {limits.dataset_max_size_bytes:,} bytes")  # fmt: skip
    for n in train_sizes:
        if n > v4.train_set_max_rows or n * n_cols > v4.train_set_max_cells:
            raise SystemExit(f"{n:,} rows is above the server's limit per estimator: it would have to drop rows")
    quotes = [api.quote("v4", n, config.HMDA_TEST_ROWS[TASK], n_cols) for n in train_sizes]
    for n, q in zip(train_sizes, quotes):
        print(f"quote, {n:,} training rows + {config.HMDA_TEST_ROWS[TASK]:,} test rows: {q:,} tokens")
    pairs = {"daily": ("daily_token_limit", "daily_tokens_used"), "monthly": ("monthly_token_limit", "monthly_tokens_used"),
             "current": ("usage_limit", "current_usage")}  # fmt: skip
    left = {k: int(u[a]) - int(u.get(b) or 0) for k, (a, b) in pairs.items() if u.get(a) is not None and int(u[a]) != -1}
    print(f"together {sum(quotes):,}; left: " + ", ".join(f"{k} {v:,}" for k, v in left.items()))
    if any(sum(quotes) > v for v in left.values()):
        raise SystemExit("STOP: the runs do not fit in what is left. Nothing was sent.")
    print("OK: the runs fit.")
    return quotes


def already_charged(rid: str) -> bool:
    """A prediction was submitted before the process died: the rerun picks it up and pays nothing new."""
    return any((config.DATA / "state").glob(f"{rid}.[0-9]*.*"))


def still_to_pay(sizes: list[int]) -> list[int]:
    return [n for n in sizes if not runlog.exists(run_id(n)) and not already_charged(run_id(n))]


# Best single field for denial has AP 0.559 (results/hmda_single_feature.csv). A 41-field model below
# that means something is broken, such as swapped classes, and a second paid run would be wasted.
BROKEN_AP = 0.559


def both(ds: hmda.Hmda) -> None:
    cols = len(ds.features)
    preflight(still_to_pay([ds.n_train, SMALL]), cols)
    cap = api.quote("v4", ds.n_train, config.HMDA_TEST_ROWS[TASK], cols)
    print("\n=== full size", flush=True)
    if run(ds, config.FULL, cap) == "fewer":
        raise SystemExit("STOP: the server reports fewer training rows than were sent. The 1M run was not sent.")
    ap = json.loads((config.RESULTS / "runs" / f"{run_id(ds.n_train)}.json").read_text())["metrics"]["ap"]
    if ap < BROKEN_AP:
        raise SystemExit(f"STOP: full-size AP is {ap:.3f}, below a single field's {BROKEN_AP}. The 1M run was not sent.")
    print("\n=== 1M rows", flush=True)
    preflight(still_to_pay([SMALL]), cols)
    run(ds, SMALL, api.quote("v4", SMALL, config.HMDA_TEST_ROWS[TASK], cols))
    u = api.usage_numbers()
    print(f"monthly tokens used, according to the server: {u.get('monthly_tokens_used', u['current_usage']):,}")
    print("=== BOTH DONE", flush=True)


def rows_verdict(rid: str, sent: int) -> str:
    """'fewer', 'all' or 'not reported', from the logged server replies."""
    seen = api.reported_rows(log_path(rid))
    for endpoint, name, v in seen:
        print(f"  server reports {name} = {v:,} ({endpoint})")
    if any(v < 0.99 * sent for _, _, v in seen):
        return "fewer"
    return "all" if seen else "not reported"


def run(ds: hmda.Hmda, n: int, quote: int) -> str:
    """One paid run. The row check happens after the free fit and again after the prediction."""
    rows = ds.n_train if n == config.FULL else n
    rid, meta = run_id(rows), ds.eval_meta("test")
    if runlog.exists(rid):
        print(f"{rid} is already done")
        return json.loads((config.RESULTS / "runs" / f"{rid}.json").read_text())["rows_check"]
    at = hmda.sample_test(meta, config.HMDA_TEST_ROWS[TASK])
    x_test, test = ds.load_eval("test").iloc[at].reset_index(drop=True), meta.iloc[at]
    x, y, _ = ds.load_train(n, SEED)
    if len(x) != rows:
        raise RuntimeError(f"built {len(x):,} training rows, expected {rows:,}")

    def gate(model):
        print(f"fit accepted, id {getattr(model, 'model_id_', None)}, timings {model.get_timings().get('fit')}", flush=True)
        if rows_verdict(rid, rows) == "fewer":
            raise FewerRows(f"STOP: the server reports fewer than the {rows:,} training rows sent. Nothing was charged.")

    cats = [i for i, c in enumerate(x.columns) if isinstance(x[c].dtype, pd.CategoricalDtype)]
    print(f"sending {len(x):,} training rows and {len(x_test):,} test rows", flush=True)
    before = api.usage_numbers()
    with api.log_replies(log_path(rid)):
        p, rec = api.fit_predict("v4", x, y.astype(int), x_test, task="classification", seed=SEED,
                                 max_tokens=quote + 1, state=config.DATA / "state" / f"{rid}.json",
                                 model_args={"categorical_features_indices": cats}, before_predict=gate)  # fmt: skip
    after = api.usage_numbers()
    verdict = rows_verdict(rid, rows)
    runlog.save(rid, {
        "dataset": "hmda_denial", "period": "2023", "task": TASK, "model": "tabpfn-v4", "feature_set": "all",
        "n_train": rows, "is_full": rows == ds.n_train, "n_train_positives": int(y.sum()), "n_features": x.shape[1],
        "seed": SEED, "n_test": len(p), "metrics": lgbm.hmda_evaluate(TASK, test, p), "rows_check": verdict,
        "tokens_charged": int(after["current_usage"]) - int(before["current_usage"]), **runlog.stamp(), **rec,
    }, p)  # fmt: skip
    runlog.table()
    print(f"saved {rid}; training rows according to the server: {verdict}; server time {rec['server_time']}")
    return verdict


def full_size() -> int:
    """Training rows of the finished full-size TabPFN-4 run."""
    runs = [json.loads(f.read_text()) for f in (config.RESULTS / "runs").glob("hmda_denial-denial-tabpfn-v4-*.json")]
    return next(r["n_train"] for r in runs if r["is_full"])


def lightgbm_check(reps: int = 1000) -> pd.DataFrame:
    """LightGBM's 1M -> full AP gain on the API test set, one seed pair at a time, rows resampled.

    Rule set before running it: measurable means every seed's 95% interval excludes zero."""
    ds = hmda.Hmda(hmda.table_path(), TASK)
    meta = ds.eval_meta("test")
    at = hmda.sample_test(meta, config.HMDA_TEST_ROWS[TASK])
    test, y = meta.iloc[at], meta.iloc[at].y.to_numpy(dtype=float)
    ap = metrics.denial_stats(config.HMDA_REVIEW_SHARES)["ap"]
    masks = {"all": np.ones(len(y)), "small_lender": test.small_lender.to_numpy(dtype=float)}
    draws = [np.bincount(np.random.default_rng(i).integers(len(y), size=len(y)), minlength=len(y)) for i in range(reps)]
    rows = []
    for seed in config.SEEDS:
        a, b = (metrics.hmda_model(TASK, np.load(lgbm.hmda_score_path(lgbm.hmda_rid(TASK, n, seed), "test"))[at], y)
                for n in (SMALL, ds.n_train))  # fmt: skip
        for seg, m in masks.items():
            d = np.array([ap(b, w * m) - ap(a, w * m) for w in draws])
            lo, hi = np.quantile(d, [0.025, 0.975])
            rows.append({"rows": seg, "seed": seed, "test_rows": int(m.sum()), "denied": int((m * y).sum()), "ap_1M": ap(a, m),
                         "ap_full": ap(b, m), "gain": ap(b, m) - ap(a, m), "lo": lo, "hi": hi, "se": d.std(),
                         "measurable": bool(lo > 0 or hi < 0)})  # fmt: skip
    df = pd.DataFrame(rows).sort_values(["rows", "seed"])
    df.to_csv(config.RESULTS / "hmda_100k_check.csv", index=False, float_format="%.6g")
    print(df.to_string(index=False))
    return df


def test_rows_path():
    return config.RESULTS / "predictions" / "hmda_denial_test_rows.parquet"


def export() -> None:
    """Everything `compare` needs, small enough for the repo: labels, the small-lender flag, whether an
    identical application is in the training rows, and LightGBM's seed-0 scores. No applicant fields."""
    ds = hmda.Hmda(hmda.table_path(), TASK)
    meta = ds.eval_meta("test")
    at = hmda.sample_test(meta, config.HMDA_TEST_ROWS[TASK])
    test = meta.iloc[at].reset_index(drop=True)
    key = "hash(" + ", ".join(f"COALESCE({c}::VARCHAR, '~')" for c in ds.features) + ")"
    ds.con.register("wanted_test", test[["row_id"]])
    copies = ds.con.execute(
        f"WITH a AS (SELECT row_id, split, {key} AS h FROM {ds.table}), t AS (SELECT DISTINCT h FROM a WHERE split = 'train') "
        "SELECT row_id, t.h IS NOT NULL AS copy_in_training FROM wanted_test JOIN a USING (row_id) LEFT JOIN t USING (h)").df()  # fmt: skip
    out = test.merge(copies, on="row_id", validate="one_to_one")
    out = out.assign(y=out.y.astype("int8"))[["y", "small_lender", "copy_in_training"]]
    if test_rows_path().exists() and not pd.read_parquet(test_rows_path()).equals(out):
        raise SystemExit("These test applications differ from the ones TabPFN-4 was scored on, so the saved TabPFN-4 scores don't fit "
                         "them. Rebuild the HMDA table with `make hmda-data`.")  # fmt: skip
    for n, seed in [(TINY, SEED), (SMALL, SEED), (ds.n_train, SEED)] + [(n, k) for n in (SMALL, ds.n_train) for k in (1, 2)]:
        rid = lgbm.hmda_rid(TASK, n, seed)
        if seed == SEED or lgbm.hmda_score_path(rid, "test").exists():  # the other seeds feed only `seeds`
            runlog.save_scores(rid, np.load(lgbm.hmda_score_path(rid, "test"))[at])
    out.to_parquet(test_rows_path(), index=False)


SEEDS_TABPFN, SEEDS_LIGHTGBM = (0, 1), (0, 1, 2)


def seeds(reps: int = 2000) -> pd.DataFrame:
    """How much a result moves with the seed: TabPFN-4 with seeds 0 and 1, LightGBM with seeds 0 to 2, at 1M and full.

    A seed picks a different random 1M rows; at full size every seed has the same rows, and the seed only
    changes the model's own randomness. Quantities per model and seed: the value at each size and the gain
    from 1M to full; "seed 1 minus seed 0" for TabPFN-4; and TabPFN-4 at 1M minus LightGBM at full with the
    same seed. Test rows are resampled, the same draw for everything."""
    test = pd.read_parquet(test_rows_path())
    y = test.y.to_numpy(dtype=float)
    sizes = {"1M": SMALL, "full": full_size()}
    preds = {}
    for size, n in sizes.items():
        for k in SEEDS_TABPFN:
            preds["tabpfn-v4", k, size] = metrics.hmda_model(TASK, runlog.load_scores(runlog.run_id("hmda_denial", TASK, "tabpfn-v4", n, k)), y)
        for k in SEEDS_LIGHTGBM:
            preds["lightgbm", k, size] = metrics.hmda_model(TASK, runlog.load_scores(lgbm.hmda_rid(TASK, n, k)), y)
    ap = metrics.denial_stats(config.HMDA_REVIEW_SHARES)["ap"]
    masks = {"all": np.ones(len(y)), "small_lender": test.small_lender.to_numpy(dtype=float)}

    def values(w):
        out = {}
        for seg, m in masks.items():
            v = {key: ap(p, w * m) for key, p in preds.items()}
            for (model, k, size), x in v.items():
                out[seg, model, k, size] = x
            for model, ks in (("tabpfn-v4", SEEDS_TABPFN), ("lightgbm", SEEDS_LIGHTGBM)):
                for k in ks:
                    out[seg, model, k, "gain"] = v[model, k, "full"] - v[model, k, "1M"]
            for q in (*sizes, "gain"):
                out[seg, "tabpfn-v4", "1 minus 0", q] = out[seg, "tabpfn-v4", 1, q] - out[seg, "tabpfn-v4", 0, q]
            for k in SEEDS_TABPFN:
                out[seg, "tabpfn-v4 minus lightgbm", k, "1M against full"] = v["tabpfn-v4", k, "1M"] - v["lightgbm", k, "full"]
        return out

    rng = np.random.default_rng(0)
    point = values(np.ones(len(y)))
    boot = np.array([list(values(rng.poisson(1.0, len(y)).astype(float)).values()) for _ in range(reps)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    df = pd.DataFrame([dict(zip(("rows", "model", "seed", "quantity"), key)) | {"metric": "ap", "value": x, "lo": a, "hi": b}
                       for (key, x), a, b in zip(point.items(), lo, hi)])  # fmt: skip
    df = df.assign(seed=df.seed.astype(str), test_rows=len(y))
    df.to_csv(config.RESULTS / "hmda_seeds.csv", index=False, float_format="%.6g")
    return df


def compare(reps: int = 2000) -> pd.DataFrame:
    """AP and decisions called right at 100k, 1M and full, the gains, and TabPFN-4 minus LightGBM.

    Quantities: the value at each size; "gain" is full minus 1M, "gain from 100k" is 1M minus 100k.

    Test rows are resampled, the same draw for every model. One seed per fit, so the intervals do not
    include how much a result moves with the seed."""
    test = pd.read_parquet(test_rows_path())
    y = test.y.to_numpy(dtype=float)
    sizes = {"100k": TINY, "1M": SMALL, "full": full_size()}
    tuned = {n: runlog.run_id("hmda_denial", TASK, "lightgbm-tuned", n, SEED) for n in sizes.values()}
    models = ("lightgbm", "tabpfn-v4") + (("lightgbm-tuned",) if all(map(runlog.exists, tuned.values())) else ())
    preds = {}
    for size, n in sizes.items():
        for model, rid in (("lightgbm", lgbm.hmda_rid(TASK, n, SEED)), ("tabpfn-v4", run_id(n)), ("lightgbm-tuned", tuned[n])):
            if model in models:
                preds[model, size] = metrics.hmda_model(TASK, runlog.load_scores(rid), y)
    sizes_q = (*sizes, "gain", "gain from 100k")
    pairs = {"tabpfn-v4 minus lightgbm": ("tabpfn-v4", "lightgbm"), "tabpfn-v4 minus lightgbm-tuned": ("tabpfn-v4", "lightgbm-tuned"),
             "lightgbm-tuned minus lightgbm": ("lightgbm-tuned", "lightgbm")}  # fmt: skip
    pairs = {k: v for k, v in pairs.items() if set(v) <= set(models)}
    stats = {k: metrics.denial_stats(config.HMDA_REVIEW_SHARES)[k] for k in ("ap", "accuracy@0.5", "precision@0.1", "reviews_to_catch_0.8")}
    masks = {"all": np.ones(len(y)), "small_lender": test.small_lender.to_numpy(dtype=float)}

    def values(w):
        out = {}
        for seg in SEGMENTS:
            for name, f in stats.items():
                v = {k: f(p, w * masks[seg]) for k, p in preds.items()}
                for m in models:
                    for q in sizes:
                        out[seg, name, m, q] = v[m, q]
                    out[seg, name, m, "gain"] = v[m, "full"] - v[m, "1M"]
                    out[seg, name, m, "gain from 100k"] = v[m, "1M"] - v[m, "100k"]
                for d, (m1, m2) in pairs.items():
                    for q in sizes_q:
                        out[seg, name, d, q] = out[seg, name, m1, q] - out[seg, name, m2, q]
                    out[seg, name, d, "1M against full"] = v[m1, "1M"] - v[m2, "full"]
                    out[seg, name, d, "100k against 1M"] = v[m1, "100k"] - v[m2, "1M"]
        return out

    point, rng = values(np.ones(len(y))), np.random.default_rng(0)
    boot = pd.DataFrame([values(np.bincount(rng.integers(len(y), size=len(y)), minlength=len(y)).astype(float)) for _ in range(reps)])
    rows = []
    for i, (key, v) in enumerate(point.items()):
        lo, hi = boot.iloc[:, i].quantile([0.025, 0.975])
        rows.append(dict(zip(("rows", "metric", "model", "quantity"), key)) | {"value": v, "lo": lo, "hi": hi})
    df = pd.DataFrame(rows).assign(test_rows=len(y), seed=SEED)
    df.to_csv(config.RESULTS / "hmda_tabpfn_vs_lightgbm.csv", index=False, float_format="%.6g")
    print(df.to_string(index=False))

    # The same AP without the test applications that have an identical copy in the training rows.
    copy, rows = test.copy_in_training.to_numpy(), []
    for seg in SEGMENTS:
        for kept, keep in (("every row", np.ones(len(y))), ("without copies", (~copy).astype(float))):
            w = masks[seg] * keep
            rows.append({"rows": seg, "kept": kept, "test_rows": int(w.sum())}
                        | {f"{m} {size}": stats["ap"](p, w) for (m, size), p in preds.items()})  # fmt: skip
    dup = pd.DataFrame(rows)
    dup.to_csv(config.RESULTS / "hmda_duplicate_check.csv", index=False, float_format="%.6g")
    print(dup.to_string(index=False))
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["lightgbm", "check", "full", "small", "tiny", "both", "export", "compare", "seeds"])
    p.add_argument("--rows-not-reported-ok", action="store_true", help="allow `small` when the server did not say how many rows it used")
    a = p.parse_args()
    free = {"compare": compare, "lightgbm": lightgbm_check, "export": export, "seeds": seeds}
    if a.step in free:
        free[a.step]()
        return
    ds = hmda.Hmda(hmda.table_path(), TASK)
    cols = len(ds.features)
    if a.step == "small":
        f = config.RESULTS / "runs" / f"{run_id(ds.n_train)}.json"
        if not f.exists():
            raise SystemExit("run `full` first")
        verdict = json.loads(f.read_text())["rows_check"]
        if verdict == "fewer" or (verdict == "not reported" and not a.rows_not_reported_ok):
            raise SystemExit(f"STOP: training rows used by the full-size run: {verdict}. Nothing was sent.")
    api.load_token()
    if a.step == "check":
        preflight([ds.n_train, SMALL], cols)
    elif a.step == "both":
        both(ds)
    elif a.step == "full":
        run(ds, config.FULL, preflight([ds.n_train, SMALL], cols)[0])  # both must still fit
    elif a.step == "tiny":
        run(ds, TINY, preflight([TINY], cols)[0])
    else:
        run(ds, SMALL, preflight([SMALL], cols)[0])


if __name__ == "__main__":
    main()
