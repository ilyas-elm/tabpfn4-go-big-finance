"""TabPFN-4 against LightGBM on the interest rate and on SAML-D, seed 0, on the locked test sets.

Every size where TabPFN-4 has a run is compared with LightGBM at the same size, and each model's
change from one size to the next is given. 95% intervals come from 2,000 bootstrap replicates of
the test rows (HMDA: applications; SAML-D: whole sending accounts, since one account's transfers
are not independent), the same replicate for every model. They do not cover the seed.

    python -m gobig.versus export hmda_rate    needs the HMDA data: saves the test rows and LightGBM's scores
    python -m gobig.versus compare hmda_rate   needs only results/
    python -m gobig.versus compare samld       needs the SAML-D data, whose rows stay out of this repo
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config, hmda, lgbm, metrics, runlog, samld

DIFF = "tabpfn-v4 minus lightgbm"
REPS = 2000
STATS = {"hmda_rate": ("rmse_bp", "mae_bp", "within_25bp"), "samld": ("ap", "alerts_to_catch_0.9", "recall@0.005")}


def rid(task: str, model: str, rows: int) -> str:
    if task == "samld":
        return runlog.run_id("samld", "laundering", model, rows, 0, "sender_view")
    return runlog.run_id(task, task.removeprefix("hmda_"), model, rows, 0)


def sizes(task: str) -> dict[str, int]:
    """Label -> training rows, for every size with a finished seed-0 TabPFN-4 run."""
    runs = pd.read_csv(config.RESULTS / "runs.csv", low_memory=False)
    runs = runs[(runs.dataset == task) & (runs.model == "tabpfn-v4") & (runs.seed == 0)]
    if task == "samld":
        runs = runs[runs.feature_set == "sender_view"]
    out = {}
    for n, full in sorted(zip(runs.n_train, runs.is_full)):
        out["full" if full else (f"{n // 1_000_000}M" if n >= 1_000_000 else f"{n // 1000}k")] = int(n)
    return out


def rows_path(task: str):
    return config.RESULTS / f"{task}_test_rows.parquet"


def export(task: str = "hmda_rate") -> None:
    """The interest-rate test rows (rate and small-lender flag only) and LightGBM's seed-0 scores on them."""
    if task != "hmda_rate":
        raise SystemExit("only the interest rate is exported: SAML-D rows may not be shared")
    ds = hmda.Hmda(hmda.table_path(), "rate")
    meta = ds.eval_meta("test")
    at = hmda.sample_test(meta, config.HMDA_TEST_ROWS["rate"])
    test = meta.iloc[at].reset_index(drop=True)
    for n in sizes(task).values():
        r = lgbm.hmda_rid("rate", n, 0)
        runlog.save_scores(r, np.load(lgbm.hmda_score_path(r, "test"))[at])
    test[["y", "small_lender"]].assign(small_lender=test.small_lender.astype(bool)).to_parquet(rows_path(task), index=False)


def load(task: str):
    """(models by (model, size label), weights, clusters, segment masks, stats)."""
    labels = sizes(task)
    if task == "hmda_rate":
        test = pd.read_parquet(rows_path(task))
        y = test.y.to_numpy(dtype=float)
        w, clusters = np.ones(len(y)), np.arange(len(y))
        segments = {"all": np.ones(len(y)), "small_lender": test.small_lender.to_numpy(dtype=float)}
        lg = {q: runlog.load_scores(rid(task, "lightgbm", n)) for q, n in labels.items()}
        allstats = metrics.rate_stats(config.HMDA_RATE_BANDS_BP)
        make = metrics.Pred
    else:
        ds = samld.SamlD(config.DATA / "samld" / "features", columns="sender_view")
        win = ds.window_meta()
        at, w = samld.sample_test(win.y.to_numpy(), config.SAMLD_TEST_NEGATIVES)
        test = win.iloc[at]
        y, clusters = test.y.to_numpy(dtype=float), test.sender.to_numpy()
        neg, rule = (y == 0), test.shortcut.fillna(False).to_numpy(dtype=bool)
        # A segment keeps every negative and only its own positives.
        segments = {"all": np.ones(len(y)), "shortcut": (neg | rule).astype(float), "other": (neg | ~rule).astype(float)}
        lg = {q: np.load(lgbm.score_path(lgbm.rid_for("test", n, 0, "sender_view")))[at] for q, n in labels.items()}
        allstats = {"ap": lambda r, w: r.ap(w)} | {f"alerts_to_catch_{t:g}": (lambda r, w, t=t: r.alerts_to_catch(w, t)) for t in config.CATCH_TARGETS} | {
            f"recall@{b:g}": (lambda r, w, b=b: r.recall(w, b * ds.n_window)) for b in config.REVIEW_BUDGETS}  # fmt: skip
        make = metrics.Ranking
    models = {("lightgbm", q): make(s, y) for q, s in lg.items()}
    models |= {("tabpfn-v4", q): make(runlog.load_scores(rid(task, "tabpfn-v4", n)), y) for q, n in labels.items()}
    return models, w, clusters, segments, {k: allstats[k] for k in STATS[task]}, list(labels)


def compare(task: str, reps: int = REPS) -> pd.DataFrame:
    models, w, clusters, segments, stats, labels = load(task)
    steps = list(zip(labels, labels[1:]))
    if {"1M", "full"} <= set(labels) and ("1M", "full") not in steps:
        steps.append(("1M", "full"))

    def values(weights):
        out = {}
        for seg, mask in segments.items():
            for name, f in stats.items():
                v = {k: f(m, weights * mask) for k, m in models.items()}
                for (m, q), x in v.items():
                    out[seg, name, m, q] = x
                for q in labels:
                    out[seg, name, DIFF, q] = v["tabpfn-v4", q] - v["lightgbm", q]
                for a, b in steps:
                    for m in ("lightgbm", "tabpfn-v4"):
                        out[seg, name, m, f"{a} to {b}"] = v[m, b] - v[m, a]
                    out[seg, name, DIFF, f"{a} to {b}"] = out[seg, name, "tabpfn-v4", f"{a} to {b}"] - out[seg, name, "lightgbm", f"{a} to {b}"]
                    out[seg, name, DIFF, f"{a} against {b}"] = v["tabpfn-v4", a] - v["lightgbm", b]
        return out

    _, idx = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(0)
    point = values(w)
    boot = np.array([list(values(w * rng.poisson(1.0, idx.max() + 1)[idx]).values()) for _ in range(reps)])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    df = pd.DataFrame([dict(zip(("rows", "metric", "model", "quantity"), k)) | {"value": v, "lo": a, "hi": b}
                       for (k, v), a, b in zip(point.items(), lo, hi)])  # fmt: skip
    df = df.assign(test_rows=len(w), seed=0)
    df.to_csv(config.RESULTS / f"{task}_tabpfn_vs_lightgbm.csv", index=False, float_format="%.6g")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["export", "compare"])
    p.add_argument("task", choices=["hmda_rate", "samld"])
    p.add_argument("--reps", type=int, default=REPS)
    a = p.parse_args()
    if a.step == "export":
        export(a.task)
    else:
        df = compare(a.task, a.reps)
        print(df[df.quantity.isin(["1M", "full", "1M to full", "1M against full"])].to_string(index=False))


if __name__ == "__main__":
    main()
