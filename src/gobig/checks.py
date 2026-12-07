"""Local checks made with LightGBM before any API run. Each writes one CSV to results/.

workload  which plain-language metric can still move? Decided on June, inside the training period.
rule      how precise is the simulator shortcut, and the half of it that the sending bank can see?
leak      does the 1M -> full gain come only from cases the simulator shortcut catches?
gain      1M -> full for each feature set, and 3M -> full, with bootstrap intervals.
testsize  how many negatives must the API test set hold for its AP to match the whole window?
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, lgbm, metrics, samld

# Fixed before the results were seen.
LEAK_MAX_SHARE = 0.90  # stop if at least this share of the AP gain comes from shortcut cases
TESTSIZE_MAX_ERROR = 0.007  # a tenth of the AP gain seen on June; 95% of sampling errors must be smaller


class Pair:
    """Cached LightGBM scores at 1M and at full size, on one window, cut to the rows that matter."""

    def __init__(self, features: Path, period: str, columns: str, small: int = 1_000_000) -> None:
        ds = samld.SamlD(features, columns=columns, period=period)
        win = ds.window_meta()
        y = win.y.to_numpy()
        self.window_rows, self.days = len(win), ds.days
        scores = [[np.load(lgbm.score_path(lgbm.rid_for(period, n, s, columns))) for s in config.SEEDS]
                  for n in (small, ds.n_train)]  # fmt: skip
        keep = metrics.rows_that_matter(scores[0] + scores[1], y)
        # A review budget must end above the rows that were cut, so keep enough of them.
        deepest = int(max(config.REVIEW_BUDGETS) * len(win) * 1.5)
        for s in scores[0] + scores[1]:
            keep |= s >= np.partition(s, -deepest)[-deepest]
        self.rows = np.flatnonzero(keep)
        self.win, self.y = win.iloc[self.rows], y[self.rows]
        self.negatives = np.flatnonzero(y == 0)
        self.a, self.b = ([metrics.Ranking(s[self.rows], self.y) for s in group] for group in scores)
        self.ones = np.ones(len(self.rows))

    def bootstrap(self, stats: dict, reps: int):
        return metrics.bootstrap(stats, self.a, self.b, self.ones, self.win.sender.to_numpy(), reps=reps)


def basic_stats(window_rows: int) -> dict:
    stats = {"ap": lambda r, w: r.ap(w)}
    for t in config.CATCH_TARGETS:
        stats[f"alerts_to_catch_{t:g}"] = lambda r, w, t=t: r.alerts_to_catch(w, t)
    for b in config.REVIEW_BUDGETS:
        stats[f"recall@{b:g}"] = lambda r, w, b=b: r.recall(w, b * window_rows)
    return stats


def _save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(df.to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
    return df


def workload(features: Path, reps: int) -> pd.DataFrame:
    """Candidates on June: how far each is from its limit, and how noisy it is across seeds."""
    p = Pair(features, "june", "sender_view")
    stats = basic_stats(p.window_rows)
    summary, _ = p.bootstrap(stats, reps)
    rows = []
    for name, v in summary.items():
        seeds = np.array([stats[name](r, p.ones) for r in p.a]), np.array([stats[name](r, p.ones) for r in p.b])
        rows.append({"metric": name, "at_1M": v["a"], "at_full": v["b"], "change": v["diff"], "change_lo": v["diff_lo"],
                     "change_hi": v["diff_hi"], "seed_sd_1M": seeds[0].std(ddof=1), "seed_sd_full": seeds[1].std(ddof=1)})  # fmt: skip
    print(f"June window: {p.window_rows:,} transfers, {int(p.y.sum()):,} laundering, {p.days} days")
    return _save(pd.DataFrame(rows), "samld_june_workload")


def rule(features: Path) -> pd.DataFrame:
    ds, rows = samld.SamlD(features), []
    rules = {"both accounts already active, first transfer between them": samld.SHORTCUT,
             "same, receiver last paid over 3.5 hours ago": samld.SHORTCUT_NARROW,
             "sender's half only: active sender, first transfer to this receiver": samld.SHORTCUT_SENDER_HALF}  # fmt: skip
    for period, where in (("training period", f"row_id < {ds.n_train}"), ("test window", ds.window_where())):
        for name, r in rules.items():
            flagged, hits, total = ds._rows(
                f"SELECT count(*) FILTER (WHERE {r}), count(*) FILTER (WHERE {r} AND y = 1), sum(y)::BIGINT "
                f"FROM {ds.table} WHERE {where}")[0]  # fmt: skip
            rows.append({"period": period, "rule": name, "flagged": flagged, "laundering": hits,
                         "precision": hits / flagged, "share_of_laundering_caught": hits / total})  # fmt: skip
    return _save(pd.DataFrame(rows), "samld_shortcut_rule")


def leak_table(p: Pair, reps: int, flag: str = "shortcut") -> tuple[pd.DataFrame, dict]:
    """The AP gain split exactly between shortcut cases and the rest, plus each group on its own."""
    pos, is_shortcut = p.y == 1, p.win[flag].to_numpy()
    groups = {"shortcut": pos & is_shortcut, "other": pos & ~is_shortcut}
    stats = {"all|ap": lambda r, w: r.ap(w)}
    for g, mask in groups.items():
        alone = np.where(pos & ~mask, 0.0, 1.0)  # the same ranking with the other group's cases removed
        stats |= {
            f"{g}|ap_part": lambda r, w, m=mask: float((r.precision_at_rows(w) * w)[m].sum() / w[pos].sum()),
            f"{g}|ap_alone": lambda r, w, k=alone: r.ap(w * k),
            f"{g}|alerts_to_catch_0.9": lambda r, w, k=alone: r.alerts_to_catch(w * k, 0.9),
            f"{g}|recall@0.001": lambda r, w, m=mask: float(
                (r.reviewed(w, 0.001 * p.window_rows) * w)[m].sum() / w[m].sum()),
        }  # fmt: skip
    summary, draws = p.bootstrap(stats, reps)
    names = list(stats)
    d = draws[:, 1] - draws[:, 0]
    gain, part = d[:, names.index("all|ap")], d[:, names.index("shortcut|ap_part")]
    share = summary["shortcut|ap_part"]["diff"] / summary["all|ap"]["diff"]
    verdict = {"share_of_cases": groups["shortcut"].sum() / pos.sum(), "share_of_gain_from_shortcut": share,
               "share_lo": float(np.nanpercentile(part / gain, 2.5)), "share_hi": float(np.nanpercentile(part / gain, 97.5)),
               "other_gain_lo": summary["other|ap_alone"]["diff_lo"]}  # fmt: skip
    verdict["stop"] = bool(share >= LEAK_MAX_SHARE or verdict["other_gain_lo"] <= 0)
    n = {"all": int(pos.sum())} | {g: int(m.sum()) for g, m in groups.items()}
    df = pd.DataFrame([dict(zip(("cases", "metric"), k.split("|")), n_cases=n[k.split("|")[0]], at_1M=v["a"],
                            at_full=v["b"], change=v["diff"], change_lo=v["diff_lo"], change_hi=v["diff_hi"])
                       for k, v in summary.items()])  # fmt: skip
    return df, verdict


def leak(features: Path, reps: int) -> pd.DataFrame:
    p, tables, verdicts = Pair(features, "test", "sender_view"), [], []
    for flag in ("shortcut", "shortcut_narrow"):
        df, verdict = leak_table(p, reps, flag)
        tables.append(df.assign(rule=flag))
        verdicts.append({"rule": flag, **verdict})
    _save(pd.DataFrame(verdicts), "samld_leak_verdict")
    return _save(pd.concat(tables), "samld_leak_check")


def gain(features: Path, reps: int) -> pd.DataFrame:
    """1M -> full for every feature set, and 3M -> full where the curve looked flat."""
    rows = []
    for columns, small in (("sender_view", 1_000_000), ("sender_view", 3_000_000), ("no_payee_novelty", 1_000_000),
                           ("both_sides", 1_000_000), ("transaction", 1_000_000)):  # fmt: skip
        p = Pair(features, "test", columns, small)
        wanted = ("ap", "alerts_to_catch_0.5", "alerts_to_catch_0.9", "recall@0.001", "recall@0.01")
        summary, _ = p.bootstrap({k: v for k, v in basic_stats(p.window_rows).items() if k in wanted}, reps)
        rows += [{"feature_set": columns, "from_rows": small, "metric": k, **v} for k, v in summary.items()]
    return _save(pd.DataFrame(rows), "samld_lightgbm_gain")


def testsize(features: Path, draws: int = 200) -> pd.DataFrame:
    """Redraw the negatives many times and compare each sampled metric with the whole window."""
    p = Pair(features, "test", "sender_view")
    stats = {"ap": lambda r, w: r.ap(w), "alerts_to_catch_0.9": lambda r, w: r.alerts_to_catch(w, 0.9)}

    def both(w: np.ndarray) -> dict:
        out = {}
        for k, f in stats.items():
            a, b = np.mean([f(r, w) for r in p.a]), np.mean([f(r, w) for r in p.b])
            out |= {f"{k} at 1M": a, f"{k} at full": b, f"{k} gain": b - a}
        return out

    truth, rng, rows = both(p.ones), np.random.default_rng(0), []
    is_neg, total = p.y == 0, len(p.negatives)
    where = np.full(p.window_rows, -1)
    where[p.rows] = np.arange(len(p.rows))
    for k in (200_000, 400_000, 600_000, 800_000, 998_000, 1_250_000):
        err = []
        for _ in range(draws):
            at = where[rng.choice(p.negatives, k, replace=False)]
            w = np.where(is_neg, 0.0, 1.0)
            w[at[at >= 0]] = total / k
            got = both(w)
            err.append({m: got[m] - truth[m] for m in truth})
        e = pd.DataFrame(err).abs().quantile(0.95)
        rows.append({"negatives": k, "test_rows": k + int(p.y.sum())} | {f"{m}: 95% of errors below": v for m, v in e.items()})
    df = pd.DataFrame(rows)
    ap_cols = [c for c in df if c.startswith("ap ")]
    df["good_enough"] = (df[ap_cols] < TESTSIZE_MAX_ERROR).all(axis=1)
    print("whole window:", {k: round(v, 4) for k, v in truth.items()})
    return _save(df, "samld_test_size")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["workload", "rule", "leak", "gain", "testsize"])
    p.add_argument("--features", type=Path, default=config.DATA / "samld" / "features")
    p.add_argument("--reps", type=int, default=1000)
    a = p.parse_args()
    if a.check in ("rule", "testsize"):
        {"rule": rule, "testsize": testsize}[a.check](a.features)
    else:
        {"workload": workload, "leak": leak, "gain": gain}[a.check](a.features, a.reps)


if __name__ == "__main__":
    main()
