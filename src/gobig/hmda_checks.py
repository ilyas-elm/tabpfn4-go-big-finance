"""Checks on the HMDA results, the same ones SAML-D had. Each writes one CSV to results/.

workload  which plain-language metric to report, chosen on the choice set by a fixed rule.
testsize  how many test-pool rows the API test set needs, by a fixed rule.
gain      1M -> full and 3M -> full on the test pool, with bootstrap intervals.
curve     every model's metrics by training size, seed mean and range (no data needed).

The rules below were written before any HMDA result was looked at. Test rows are a random
sample of 2023 applications, so the bootstrap resamples rows; seeds are resampled as for SAML-D.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config, hmda, lgbm, metrics, runlog

HEADLINE = {"denial": "ap", "rate": "rmse_bp"}
# Candidates for the plain-language metric. Rule: on the choice set, take the one whose LightGBM
# change from 1M rows to full is largest relative to its spread across seeds (the larger of the
# two seed SDs). Ties go to the earlier one in the list.
PLAIN_CANDIDATES = {
    "denial": ["precision@0.1", "recall@0.1", "recall@0.25", "reviews_to_catch_0.8", "accuracy@0.5"],
    "rate": ["within_25bp", "within_50bp", "within_12.5bp", "mae_bp", "median_error_bp"],
}
# Test-set size rule: the smallest candidate at which 95% of sampling errors in the headline
# metric, at 1M rows and at full size, stay below a tenth of LightGBM's 1M -> full change on the
# choice set, or below FLOOR if that tenth is smaller. If no candidate meets it, the largest.
TEST_SIZES = (25_000, 50_000, 100_000, 200_000)
FLOOR = {"denial": 0.002, "rate": 0.5}  # AP; basis points of RMSE


class Pair:
    """One model's scores at a small size and at full size, on one split of one task."""

    def __init__(self, task: str, split: str, small: int = 1_000_000, model: str = "lightgbm") -> None:
        ds = hmda.Hmda(hmda.table_path(), task)
        meta = ds.eval_meta(split)
        if model == "lightgbm":
            self.rows = np.arange(len(meta))
            scores = [[np.load(lgbm.hmda_score_path(lgbm.hmda_rid(task, n, s), split)) for s in config.SEEDS]
                      for n in (small, ds.n_train)]  # fmt: skip
        else:
            if split != "test":
                raise ValueError("API runs exist only for the test pool")
            self.rows = hmda.sample_test(meta, config.HMDA_TEST_ROWS[task])
            scores = [[runlog.load_scores(r) for r in api_runs(task, model, n)] for n in (small, ds.n_train)]
            if not all(scores):
                raise SystemExit(f"{model} needs finished {task} runs at {small:,} rows and at full size first")
        self.task, self.meta = task, meta.iloc[self.rows]
        y = self.meta.y.to_numpy(dtype=float)
        self.a, self.b = ([metrics.hmda_model(task, s, y) for s in group] for group in scores)
        self.w = np.ones(len(self.rows))
        self.segments = {"small_lender": self.meta.small_lender.to_numpy(), "small_county": self.meta.small_county.to_numpy()}

    def stats(self, names: list[str], segments: bool = False) -> dict:
        allstats = metrics.denial_stats(config.HMDA_REVIEW_SHARES) if self.task == "denial" else metrics.rate_stats(
            config.HMDA_RATE_BANDS_BP)  # fmt: skip
        out = {k: allstats[k] for k in names}
        if segments:
            for seg, mask in self.segments.items():
                out |= {f"{seg}|{k}": (lambda r, w, f=allstats[k], m=mask: f(r, w * m)) for k in names}
        return out

    def bootstrap(self, stats: dict, reps: int):
        return metrics.bootstrap(stats, self.a, self.b, self.w, np.arange(len(self.rows)), reps=reps)


def api_runs(task: str, model: str, rows: int, max_seed: int = 10) -> list[str]:
    ids = [runlog.run_id(f"hmda_{task}", task, model, rows, s) for s in range(max_seed)]
    return [r for r in ids if runlog.exists(r)]


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows for the tasks in `df` replace that task's rows in the file; other tasks' rows stay."""
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    f = config.RESULTS / f"{name}.csv"
    if f.exists() and "task" in df:
        old = pd.read_csv(f)
        df = pd.concat([old[~old.task.isin(df.task.unique())], df]).sort_values("task", kind="stable")
    df.to_csv(f, index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(df.to_string(index=False))
    return df


def workload(reps: int, tasks=hmda.TASKS) -> pd.DataFrame:
    """The plain-language metric for each task, chosen on the choice set only."""
    rows = []
    for task in tasks:
        p = Pair(task, "choice")
        names = [HEADLINE[task]] + PLAIN_CANDIDATES[task]
        stats = p.stats(names)
        summary, _ = p.bootstrap(stats, reps)
        for name in names:
            v = summary[name]
            sd = [np.std([stats[name](r, p.w) for r in group], ddof=1) for group in (p.a, p.b)]
            rows.append({"task": task, "metric": name, "candidate": name != HEADLINE[task], "at_1M": v["a"],
                         "at_full": v["b"], "change": v["diff"], "change_lo": v["diff_lo"], "change_hi": v["diff_hi"],
                         "seed_sd_1M": sd[0], "seed_sd_full": sd[1], "signal_to_noise": abs(v["diff"]) / max(sd)})  # fmt: skip
    df = pd.DataFrame(rows)
    df["chosen"] = False
    for task in tasks:
        c = df[(df.task == task) & df.candidate]
        df.loc[c.signal_to_noise.idxmax(), "chosen"] = True
    return _save(df, "hmda_choice_workload")


def chosen_metric(task: str) -> str:
    df = pd.read_csv(config.RESULTS / "hmda_choice_workload.csv")
    return df[(df.task == task) & df.chosen].metric.iloc[0]


def testsize(draws: int = 200, tasks=hmda.TASKS) -> pd.DataFrame:
    choice = pd.read_csv(config.RESULTS / "hmda_choice_workload.csv")
    rows = []
    for task in tasks:
        head = HEADLINE[task]
        change = abs(choice[(choice.task == task) & (choice.metric == head)].change.iloc[0])
        target = max(change / 10, FLOOR[task])
        p = Pair(task, "test")
        f = p.stats([head])[head]
        truth = [np.mean([f(r, p.w) for r in group]) for group in (p.a, p.b)]
        rng = np.random.default_rng(0)
        for k in TEST_SIZES:
            err = []
            for _ in range(draws):
                w = np.zeros(len(p.w))
                w[rng.choice(len(w), k, replace=False)] = 1
                err.append([np.mean([f(r, w) for r in group]) - t for group, t in zip((p.a, p.b), truth)])
            e = np.quantile(np.abs(err), 0.95, axis=0)
            rows.append({"task": task, "test_rows": k, "pool_rows": len(p.w), "metric": head, "target": target,
                         "error_95_at_1M": e[0], "error_95_at_full": e[1], "meets_target": bool(e.max() < target)})  # fmt: skip
    df = pd.DataFrame(rows)
    df["chosen"] = False
    for task in tasks:
        t = df[df.task == task]
        ok = t[t.meets_target]
        df.loc[ok.test_rows.idxmin() if len(ok) else t.test_rows.idxmax(), "chosen"] = True
    return _save(df, "hmda_test_size")


def gain(reps: int, model: str = "lightgbm", tasks=hmda.TASKS) -> pd.DataFrame:
    rows = []
    for task in tasks:
        for small in (1_000_000, 3_000_000):
            try:
                p = Pair(task, "test", small, model)
            except SystemExit as e:
                print(f"skipped {task} from {small:,}: {e}")
                continue
            names = [HEADLINE[task], chosen_metric(task)]
            summary, _ = p.bootstrap(p.stats(names, segments=True), reps)
            for k, v in summary.items():
                seg, metric = k.split("|") if "|" in k else ("all", k)
                rows.append({"model": model, "task": task, "from_rows": small, "rows": seg, "metric": metric, **v})
    return _save(pd.DataFrame(rows), "hmda_lightgbm_gain" if model == "lightgbm" else f"hmda_gain_{model}")


def curve() -> pd.DataFrame:
    """Seed mean, lowest and highest of each metric, on the API test set and on the whole test pool."""
    runs = runlog.table()
    runs = runs[runs.dataset.str.startswith("hmda_")]
    out = []
    for (task, model, n), g in runs.groupby(["task", "model", "n_train"]):
        names = [HEADLINE[task]] + PLAIN_CANDIDATES[task]
        keys = names + [f"{seg}.{k}" for seg in ("small_lender", "small_county") for k in names]
        row = {"task": task, "model": model, "n_train": n, "is_full": bool(g.is_full.iloc[0]), "seeds": len(g)}
        for key in keys:
            for prefix, tag in (("metrics.", ""), ("window_metrics.", "pool_")):
                if prefix + key in g and g[prefix + key].notna().any():
                    v = g[prefix + key]
                    row |= {f"{tag}{key}": v.mean(), f"{tag}{key}_min": v.min(), f"{tag}{key}_max": v.max()}
        out.append(row)
    return _save(pd.DataFrame(out), "hmda_curve")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["workload", "testsize", "gain", "curve"])
    p.add_argument("--reps", type=int, default=1000)
    p.add_argument("--model", default="lightgbm")
    p.add_argument("--task", choices=hmda.TASKS, help="one task only (default: both)")
    a = p.parse_args()
    tasks = [a.task] if a.task else list(hmda.TASKS)
    if a.check == "workload":
        workload(a.reps, tasks)
    elif a.check == "testsize":
        testsize(tasks=tasks)
    elif a.check == "gain":
        gain(a.reps, a.model, tasks)
    else:
        curve()


if __name__ == "__main__":
    main()
