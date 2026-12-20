"""Write results/findings.md: each recorded finding in words, with the file and row it comes from.

SAML-D first, then HMDA (once its curve exists).

Generated from the CSV files, so a sentence cannot drift from its number. A change is called
measurable only when its 95% interval excludes zero.
"""

from __future__ import annotations

import json

import pandas as pd

from . import config

VIEWS = {
    "both_sides": "both accounts' history",
    "sender_view": "sending bank's view (main setup)",
    "no_payee_novelty": "sending bank's view without the six 'is this payee new?' features",
    "transaction": "the transfer alone",
}


def _ap(v: float) -> str:
    return f"{v:.3f}"


def _n(v: float) -> str:
    return f"{v:,.0f}"


def _signed(v: float, fmt) -> str:
    return ("+" if v >= 0 else "−") + fmt(abs(v))


def _change(r: pd.Series, fmt, a="a", b="b", d="diff") -> str:
    ci = f"95% CI {_signed(r[d + '_lo'], fmt)} to {_signed(r[d + '_hi'], fmt)}"
    word = "measurable" if r[d + "_lo"] > 0 or r[d + "_hi"] < 0 else "not measurable"
    return f"{fmt(r[a])} → {fmt(r[b])}, change {_signed(r[d], fmt)} ({ci}; {word})"


def _row(df: pd.DataFrame, **where) -> pd.Series:
    m = pd.Series(True, index=df.index)
    for k, v in where.items():
        m &= df[k] == v
    if m.sum() != 1:
        raise ValueError(f"expected one row for {where}, found {m.sum()}")
    return df[m].iloc[0]


# HMDA metrics: how to name them, whether higher is better, and how to print a value and a change.
HMDA_NAMES = {
    "ap": "AP",
    "accuracy@0.5": "decisions called right",
    "precision@0.1": "share denied among the 10% of applications most likely to be denied",
    "recall@0.1": "share of denials found in the 10% of applications most likely to be denied",
    "recall@0.25": "share of denials found in the 25% of applications most likely to be denied",
    "reviews_to_catch_0.8": "share of applications to review, most likely first, to find 80% of denials",
    "rmse_bp": "RMSE",
    "mae_bp": "average error",
    "median_error_bp": "median error",
    "within_12.5bp": "loans whose rate is predicted within 0.125 percentage points",
    "within_25bp": "loans whose rate is predicted within 0.25 percentage points",
    "within_50bp": "loans whose rate is predicted within 0.5 percentage points",
}
HMDA_DEFS = {
    "accuracy@0.5": "share of applications where the model's call matches the lender's decision, calling an "
    "application denied when its predicted chance of denial is 50% or more",
    "mae_bp": "the average gap between the predicted and the actual interest rate, in basis points (100 bp = one "
    "percentage point)",
}
LOWER_IS_BETTER = ("rmse_bp", "mae_bp", "median_error_bp", "reviews_to_catch_0.8")
SEGMENTS = {"all": "all applications", "small_lender": "small lenders", "small_county": "small counties"}


def _level(metric: str):
    if metric == "ap":
        return _ap
    if metric.endswith("_bp"):
        return lambda v: f"{v:.1f} bp"
    return lambda v: f"{100 * v:.1f}%"


def _step(metric: str):
    if metric == "ap" or metric.endswith("_bp"):
        return _level(metric)
    return lambda v: f"{100 * v:.1f} points"


def _hmda_change(r: pd.Series, metric: str) -> str:
    lv, st = _level(metric), _step(metric)
    measurable = r.diff_lo > 0 or r.diff_hi < 0
    better = (r["diff"] < 0) == (metric in LOWER_IS_BETTER)
    word = ("measurable, better" if better else "measurable, worse") if measurable else "not measurable"
    return (f"{lv(r.a)} → {lv(r.b)}, change {_signed(r['diff'], st)} "
            f"(95% CI {_signed(r.diff_lo, st)} to {_signed(r.diff_hi, st)}; {word})")  # fmt: skip


def _improves(r: pd.Series, metric: str) -> bool:
    return r.diff_hi < 0 if metric in LOWER_IS_BETTER else r.diff_lo > 0


def hmda_section() -> list[str]:
    r = config.RESULTS
    split = pd.read_csv(r / "hmda_split.csv").set_index("split")
    choice = pd.read_csv(r / "hmda_choice_workload.csv")
    size = pd.read_csv(r / "hmda_test_size.csv")
    gain = pd.read_csv(r / "hmda_lightgbm_gain.csv")
    gain = gain[gain.model == "lightgbm"]
    curve = pd.read_csv(r / "hmda_curve.csv")
    single = pd.read_csv(r / "hmda_single_feature.csv")
    t = split.loc["test"]
    lines = [
        "# Recorded findings: HMDA 2023 with LightGBM",
        "",
        "Decided 2023 mortgage applications, split at random once: a test pool, a choice set for choosing metrics, "
        f"and training rows. Denial: {_n(split.loc['train'].denial_rows)} training rows, test pool "
        f"{_n(t.denial_rows)}, of which {t.denied_share:.1%} were denied. Interest rate: originated loans only, "
        f"{_n(split.loc['train'].rate_rows)} training rows, test pool {_n(t.rate_rows)}, average rate "
        f"{t.mean_rate_bp / 100:.2f}%. A small lender, or small county, has fewer than 1,000 decided applications in "
        f"2023 ({t.small_lender_share:.1%} and {t.small_county_share:.1%} of test applications). `hmda_split.csv`.",
        "",
        "Labels are lenders' decisions and prices, not ground truth about borrowers. Numbers below are on the whole "
        "test pool. Intervals are 95% bootstrap intervals that resample applications and seeds; a change is called "
        "measurable only when its interval excludes zero.",
        "",
        "## Metrics and test-set size, fixed before any TabPFN result",
        "",
    ]
    for task, head in (("denial", "ap"), ("rate", "rmse_bp")):
        c = choice[(choice.task == task) & choice.chosen]
        if len(c) != 1:
            raise ValueError(f"expected one chosen metric for {task}")
        c = c.iloc[0]
        others = choice[(choice.task == task) & choice.candidate & ~choice.chosen]
        z = _row(size, task=task, chosen=True)
        err = (lambda v: f"{v:.4f}") if head == "ap" else (lambda v: f"{v:.2f} bp")
        lines.append(
            f"- {task.capitalize()}: headline {HMDA_NAMES[head]}. Plain-language metric: {HMDA_NAMES[c.metric]}, "
            f"{HMDA_DEFS.get(c.metric, HMDA_NAMES[c.metric])}. It is the candidate whose 1M → full change on the "
            f"choice set was largest against its spread across seeds ({c.signal_to_noise:.0f} seed SDs; "
            + ", ".join(f"`{m}` {v:.0f}" for m, v in zip(others.metric, others.signal_to_noise))
            + f"). Test-set size rule: {_n(z.test_rows)} rows, the smallest size tried whose 95% sampling error in "
            f"{HMDA_NAMES[head]} ({err(max(z.error_95_at_1M, z.error_95_at_full))}) is below the target "
            f"({err(z.target)}). `hmda_choice_workload.csv`, `hmda_test_size.csv`.")  # fmt: skip
        used = config.HMDA_TEST_ROWS[task]
        if used != z.test_rows:
            u = _row(size, task=task, test_rows=used)
            lines.append(
                f"- {task.capitalize()} API test set: fixed at {_n(used)} rows instead, before any TabPFN result, to fit "
                f"the token allowance. The sampling error in {HMDA_NAMES[head]} is then "
                f"{err(max(u.error_95_at_1M, u.error_95_at_full))}, above the target. `hmda_test_size.csv`.")  # fmt: skip
            if task == "denial":
                k = pd.read_csv(r / "hmda_100k_check.csv")
                k = k[k.rows == "small_lender"]
                lines.append(
                    f"- LightGBM's 1M → full gain for small lenders is {'still' if k.measurable.all() else 'no longer'} "
                    f"measurable on that test set with one seed per size: {k.gain.min():+.3f} to {k.gain.max():+.3f} AP "
                    f"across the three seeds, lowest interval end {k.lo.min():+.3f} ({_n(k.test_rows.iloc[0])} small-lender "
                    f"applications, {_n(k.denied.iloc[0])} denied). `hmda_100k_check.csv`.")  # fmt: skip
    a = _row(choice, task="denial", metric="accuracy@0.5")
    if a.chosen:
        lines.append(f"- Calling every application approved scores {1 - t.denied_share:.1%} on decisions called "
                     "right, so that metric starts high. `hmda_split.csv`.")  # fmt: skip
    best = {task: single[single.task == task].sort_values("ap" if task == "denial" else "r2").iloc[-1] for task in ("denial", "rate")}
    lines += [
        f"- No single field gives the answer away. Best single field for denial: `{best['denial'].feature}`, AP "
        f"{best['denial'].ap:.3f} ({best['denial'].times_base_rate:.2f}× the denial rate). For the rate: "
        f"`{best['rate'].feature}`, R² {best['rate'].r2:.2f}. `hmda_single_feature.csv`.",
        "",
    ]
    for task, head in (("denial", "ap"), ("rate", "rmse_bp")):
        plain = _row(choice, task=task, chosen=True).metric
        lines += [f"## Where LightGBM stops improving: {'denial' if task == 'denial' else 'interest rate'}", ""]
        for small, label in ((1_000_000, "1M → full"), (3_000_000, "3M → full")):
            for seg, seg_label in SEGMENTS.items():
                h = _row(gain, task=task, from_rows=small, rows=seg, metric=head)
                q = _row(gain, task=task, from_rows=small, rows=seg, metric=plain)
                lines.append(f"- {label}, {seg_label}: {HMDA_NAMES[head]} {_hmda_change(h, head)}. "
                             f"{HMDA_NAMES[plain].capitalize()}: {_hmda_change(q, plain)}. "
                             f"`hmda_lightgbm_gain.csv`, task `{task}`, from_rows {small}, rows `{seg}`.")  # fmt: skip
        g1 = _row(gain, task=task, from_rows=1_000_000, rows="all", metric=head)
        g3 = _row(gain, task=task, from_rows=3_000_000, rows="all", metric=head)
        if _improves(g3, head):
            verdict = "is still improving at full size: the gain from 3M rows to full is measurable"
        elif _improves(g1, head):
            verdict = "gains measurably from 1M rows to full, but not from 3M rows to full"
        else:
            verdict = "does not gain measurably from 1M rows to full"
        lines += ["", f"On {HMDA_NAMES[head]}, LightGBM {verdict}."]
        if _improves(g1, head):
            lines.append(f"The gain from 3M rows to full is {g3['diff'] / g1['diff']:.0%} of the gain from 1M rows "
                         "to full.")  # fmt: skip
        s1 = _row(gain, task=task, from_rows=1_000_000, rows="small_lender", metric=head)
        if _improves(s1, head) and _improves(g1, head):
            bigger = abs(s1["diff"]) > abs(g1["diff"])
            apart = s1.diff_lo > g1.diff_hi or s1.diff_hi < g1.diff_lo
            lines.append(f"From 1M rows to full, small lenders gain {'more' if bigger else 'less'} than all "
                         f"applications on this metric ({_step(head)(abs(s1['diff']))} against "
                         f"{_step(head)(abs(g1['diff']))}; the intervals {'do not' if apart else 'do'} overlap). "
                         f"They also start further behind ({_level(head)(s1.a)} against {_level(head)(g1.a)} "
                         "at 1M rows).")  # fmt: skip
        lines += ["This is LightGBM with fixed settings; it says nothing about where TabPFN-4 stops improving.", ""]
        lg = curve[(curve.task == task) & (curve.model == "lightgbm")].sort_values("n_train")
        lines += [f"{HMDA_NAMES[head]} on the whole test pool by training rows, mean of three seeds (lowest to "
                  f"highest). `hmda_curve.csv`, task `{task}`, model `lightgbm`, columns `pool_*`.", ""]  # fmt: skip
        lines.append("| Applications | " + " | ".join("full" if f else f"{n / 1e6:g}M" for n, f in zip(lg.n_train, lg.is_full)) + " |")
        lines.append("|---" * (len(lg) + 1) + "|")
        lv = _level(head)
        for seg, seg_label in SEGMENTS.items():
            col = f"pool_{head}" if seg == "all" else f"pool_{seg}.{head}"
            lines.append(f"| {seg_label} | " + " | ".join(
                f"{lv(row[col])} ({lv(row[col + '_min'])}–{lv(row[col + '_max'])})" for _, row in lg.iterrows()) + " |")  # fmt: skip
        lines.append("")
    return lines


def tabpfn_section() -> list[str]:
    """HMDA denial, TabPFN-4 at 100k rows, 1M rows and full size, next to LightGBM. One seed per fit."""
    r = config.RESULTS
    t = pd.read_csv(r / "hmda_tabpfn_vs_lightgbm.csv")
    runs = pd.read_csv(r / "runs.csv", low_memory=False)
    runs = runs[(runs.dataset == "hmda_denial") & (runs.model == "tabpfn-v4") & (runs.seed == 0)]
    full, small = runs[runs.is_full].iloc[0], runs[runs.n_train == 1_000_000].iloc[0]
    sec = "server_time.fit.train_set_transform_s"
    pred = {k: json.loads((r / "runs" / f"{v.run_id}.json").read_text())["server_time"]["predict"][0]["predict_s"]
            for k, v in (("full", full), ("1M", small))}  # fmt: skip

    def get(seg, model, q, metric="ap"):
        return _row(t, rows=seg, metric=metric, model=model, quantity=q)

    def ci(x):
        return f"{_signed(x.value, _ap)} (95% CI {_signed(x.lo, _ap)} to {_signed(x.hi, _ap)})"

    lines = [
        "# Recorded findings: TabPFN-4 on HMDA denial at 100k rows, 1M rows and full size",
        "",
        f"One fit per size, seed 0, on the same {_n(t.test_rows.iloc[0])} test applications as LightGBM with seed 0. Intervals "
        "are 95% bootstrap intervals over test applications. They do not cover how much a result moves with the seed. "
        "`hmda_tabpfn_vs_lightgbm.csv`, metric `ap`.",
        "",
        "| AP | Model | 100k rows | 1M rows | Full size | Gain from 100k to 1M | Gain from 1M to full |",
        "|---|---|---|---|---|---|---|",
    ]
    for seg, label in (("all", "All applications"), ("small_lender", "Small lenders")):
        for m, name in (("tabpfn-v4", "TabPFN-4"), ("lightgbm", "LightGBM")):
            lines.append(f"| {label} | {name} | {get(seg, m, '100k').value:.3f} | {get(seg, m, '1M').value:.3f} | {get(seg, m, 'full').value:.3f} "
                         f"| {ci(get(seg, m, 'gain from 100k'))} | {ci(get(seg, m, 'gain'))} |")  # fmt: skip
    lines.append("")
    for seg, label in (("all", "All applications"), ("small_lender", "Small lenders")):
        d = "tabpfn-v4 minus lightgbm"
        lines.append(f"- {label}, TabPFN-4 minus LightGBM: at 100k {ci(get(seg, d, '100k'))}, at 1M {ci(get(seg, d, '1M'))}, "
                     f"at full size {ci(get(seg, d, 'full'))}. TabPFN-4 at 100k rows minus LightGBM at 1M: {ci(get(seg, d, '100k against 1M'))}. "
                     f"TabPFN-4 at 1M rows minus LightGBM at full size: {ci(get(seg, d, '1M against full'))}. Difference between "
                     f"the two gains, 100k to 1M: {ci(get(seg, d, 'gain from 100k'))}; 1M to full: {ci(get(seg, d, 'gain'))}.")  # fmt: skip
    lines += [
        f"- The server does not report how many training rows it used (`rows_check`: {full.rows_check}). Its settings for the "
        f"run list no row subsampling. The full-size prediction took {pred['full']:.0f} s of server time against "
        f"{pred['1M']:.0f} s at 1M rows ({pred['full'] / pred['1M']:.1f} times), for {full.n_train / small.n_train:.1f} times the rows; "
        f"preparing the training rows took {full[sec]:.0f} s against {small[sec]:.0f} s. That fits with more rows being "
        "used, but it is not proof that every row was. `runs.csv`.",
        f"- LightGBM tuned on the choice set (`hmda_tuning.csv`), seed 0, TabPFN-4 minus tuned LightGBM: all applications at 1M "
        f"{ci(get('all', 'tabpfn-v4 minus lightgbm-tuned', '1M'))}, at full size {ci(get('all', 'tabpfn-v4 minus lightgbm-tuned', 'full'))}; "
        f"small lenders at 1M {ci(get('small_lender', 'tabpfn-v4 minus lightgbm-tuned', '1M'))}, at full size "
        f"{ci(get('small_lender', 'tabpfn-v4 minus lightgbm-tuned', 'full'))}. TabPFN-4 at 1M minus tuned LightGBM at full size: all "
        f"{ci(get('all', 'tabpfn-v4 minus lightgbm-tuned', '1M against full'))}, small lenders "
        f"{ci(get('small_lender', 'tabpfn-v4 minus lightgbm-tuned', '1M against full'))}. Tuned minus first settings at full size: all "
        f"{ci(get('all', 'lightgbm-tuned minus lightgbm', 'full'))}, small lenders {ci(get('small_lender', 'lightgbm-tuned minus lightgbm', 'full'))}.",
        "",
    ]
    return lines


def seeds_section() -> list[str]:
    """HMDA denial: TabPFN-4 with seeds 0 and 1 at 1M and full size, next to LightGBM's three seeds."""
    t = pd.read_csv(config.RESULTS / "hmda_seeds.csv", dtype={"seed": str})

    def get(seg, model, seed, q):
        return _row(t, rows=seg, model=model, seed=seed, quantity=q)

    def ci(x):
        return f"{x.value:+.4f} (95% CI {x.lo:+.4f} to {x.hi:+.4f})".replace("-", "−")

    lines = ["# Recorded findings: a second TabPFN-4 seed on HMDA denial", "",
             "AP on the same 100,000 test applications. Intervals resample test applications only. `hmda_seeds.csv`.", ""]
    for seg, label in (("all", "All applications"), ("small_lender", "Small lenders")):
        tab = ", ".join(f"seed {k}: 1M {get(seg, 'tabpfn-v4', k, '1M').value:.4f}, full {get(seg, 'tabpfn-v4', k, 'full').value:.4f}" for k in ("0", "1"))
        lg = ", ".join(f"seed {k}: 1M {get(seg, 'lightgbm', k, '1M').value:.4f}, full {get(seg, 'lightgbm', k, 'full').value:.4f}" for k in ("0", "1", "2"))
        lines.append(f"- {label}. TabPFN-4 {tab}. LightGBM {lg}. TabPFN-4 seed 1 minus seed 0: at 1M "
                     f"{ci(get(seg, 'tabpfn-v4', '1 minus 0', '1M'))}, at full size {ci(get(seg, 'tabpfn-v4', '1 minus 0', 'full'))}, gain "
                     f"{ci(get(seg, 'tabpfn-v4', '1 minus 0', 'gain'))}. TabPFN-4 at 1M minus LightGBM at full size, seed 0 "
                     f"{ci(get(seg, 'tabpfn-v4 minus lightgbm', '0', '1M against full'))}, seed 1 "
                     f"{ci(get(seg, 'tabpfn-v4 minus lightgbm', '1', '1M against full'))}.")  # fmt: skip
    return lines + [""]


VERSUS = {
    "hmda_rate": dict(
        title="TabPFN-4 on the HMDA interest rate", unit="test loans", segments={"all": "All loans", "small_lender": "Small lenders"},
        metrics={"rmse_bp": (1, ".1f", "bp"), "mae_bp": (1, ".1f", "bp"), "within_25bp": (100, ".1f", "points per 100 loans")},
        note="Errors in basis points; lower is better.", tail="LightGBM was not tuned for the interest rate."),
    "samld": dict(
        title="TabPFN-4 on SAML-D, the sending bank's view", unit="test transfers (all 1,813 laundering, 120,000 others weighted)",
        segments={"all": "All cases", "shortcut": "Cases the shortcut flags", "other": "Other cases"},
        metrics={"ap": (1, ".3f", "AP"), "alerts_to_catch_0.9": (1, ",.0f", "alerts"), "recall@0.005": (100, ".1f", "% of laundering caught")},
        note="Intervals resample whole sending accounts.", tail="LightGBM seed 0 was the best of its three seeds at full size on this test set."),
}  # fmt: skip


def versus_section(task: str) -> list[str]:
    """TabPFN-4 next to LightGBM at each size both have, seed 0, from `gobig.versus`."""
    cfg = VERSUS[task]
    t = pd.read_csv(config.RESULTS / f"{task}_tabpfn_vs_lightgbm.csv")
    d = "tabpfn-v4 minus lightgbm"

    def ci(metric, seg, model, q):
        x = _row(t, rows=seg, metric=metric, model=model, quantity=q)
        k, f, _ = cfg["metrics"][metric]
        return f"{k * x.value:+{f}} (95% CI {k * x.lo:+{f}} to {k * x.hi:+{f}})".replace("-", "−")

    sizes = [q for q in ("100k", "300k", "1M", "3M", "full") if q in set(t.quantity)]
    lines = [
        f"# Recorded findings: {cfg['title']}",
        "",
        f"One TabPFN-4 fit per size, seed 0, on the same {_n(t.test_rows.iloc[0])} {cfg['unit']} as LightGBM with seed 0. "
        f"{cfg['note']} 95% bootstrap intervals; they do not cover the seed. `{task}_tabpfn_vs_lightgbm.csv`.",
        "",
        "| Rows | Metric | Model | " + " | ".join(sizes) + " |",
        "|---|---|---|" + "---|" * len(sizes),
    ]
    for seg, label in cfg["segments"].items():
        for metric, (k, f, _) in cfg["metrics"].items():
            for m, name in (("tabpfn-v4", "TabPFN-4"), ("lightgbm", "LightGBM")):
                cells = [f"{k * _row(t, rows=seg, metric=metric, model=m, quantity=q).value:{f}}" for q in sizes]
                lines.append(f"| {label} | {metric} | {name} | " + " | ".join(cells) + " |")
    lines.append("")
    pairs = [q for q in set(t.quantity) if " to " in q or " against " in q]
    for seg, label in cfg["segments"].items():
        for metric, (_, _, unit) in cfg["metrics"].items():
            parts = [f"{q}: TabPFN-4 minus LightGBM {ci(metric, seg, d, q)}" for q in sizes]
            parts += [f"{q}: TabPFN-4 {ci(metric, seg, 'tabpfn-v4', q)}, LightGBM {ci(metric, seg, 'lightgbm', q)}, "
                      f"difference {ci(metric, seg, d, q)}" for q in sorted(pairs) if " to " in q]  # fmt: skip
            parts += [f"TabPFN-4 at {q.replace(' against ', ', LightGBM at ')}: {ci(metric, seg, d, q)}" for q in sorted(pairs) if " against " in q]
            lines.append(f"- {label}, {metric} ({unit}). " + "; ".join(parts) + ".")
    lines += [f"- {cfg['tail']}", ""]
    return lines

def build() -> str:
    r = config.RESULTS
    gain = pd.read_csv(r / "samld_lightgbm_gain.csv")
    leak = pd.read_csv(r / "samld_leak_check.csv")
    verdict = pd.read_csv(r / "samld_leak_verdict.csv")
    june = pd.read_csv(r / "samld_june_workload.csv")
    curve = pd.read_csv(r / "samld_curve.csv")
    lines = [
        "# Recorded findings: SAML-D with LightGBM",
        "",
        "Written by `python -m gobig.findings` from the CSV files in this folder. Each line names the file and row "
        "it comes from. Unless marked June, numbers are on the test window: 1 July to 23 August 2023, 1,558,821 "
        "transfers, 1,813 of them laundering. Full size is 7,946,031 training rows. Intervals are 95% bootstrap "
        "intervals that resample sending accounts and seeds; a change is called measurable only when its interval "
        "excludes zero.",
        "",
        "## Metrics",
        "",
        "- The headline metric is AP (average precision). The workload metric is the number of alerts an analyst "
        "must check, best first, to catch 90% of the laundering. It was chosen on June, before any TabPFN result, "
        "because it was the least noisy target that could still move "
        f"(seed SD at 1M rows: {_n(_row(june, metric='alerts_to_catch_0.9').seed_sd_1M)}, against "
        f"{_n(_row(june, metric='alerts_to_catch_0.8').seed_sd_1M)} for 80% and "
        f"{_n(_row(june, metric='alerts_to_catch_0.95').seed_sd_1M)} for 95%). "
        "`samld_june_workload.csv`, rows `alerts_to_catch_*`.",
        "",
        "## Where LightGBM stops improving (sending bank's view)",
        "",
    ]
    for small, label in ((1_000_000, "1M → full"), (3_000_000, "3M → full")):
        a = _row(gain, feature_set="sender_view", from_rows=small, metric="ap")
        w = _row(gain, feature_set="sender_view", from_rows=small, metric="alerts_to_catch_0.9")
        lines.append(f"- {label}: AP {_change(a, _ap)}. Alerts to catch 90%: {_change(w, _n)}. "
                     f"`samld_lightgbm_gain.csv`, feature_set `sender_view`, from_rows {small}.")  # fmt: skip
    lines += [
        "",
        "LightGBM gains measurably from 1M rows to full, but not from 3M rows to full: it stops improving at about "
        "3M rows. This is LightGBM with fixed settings; it says nothing about where TabPFN-4 stops improving.",
        "",
        "## The 1M → full workload saving, split by case type",
        "",
        "Rule-caught cases are the laundering transfers flagged by the simulator shortcut (a first-ever transfer "
        "between two accounts that were both already active). `samld_leak_check.csv`, rule `shortcut`.",
        "",
    ]
    for cases, label in (("shortcut", "Rule-caught cases"), ("other", "Other cases")):
        w = _row(leak, rule="shortcut", cases=cases, metric="alerts_to_catch_0.9")
        a = _row(leak, rule="shortcut", cases=cases, metric="ap_alone")
        lines.append(f"- {label} ({_n(w.n_cases)}): alerts to catch 90% "
                     f"{_change(w, _n, 'at_1M', 'at_full', 'change')}. AP on these cases alone "
                     f"{_change(a, _ap, 'at_1M', 'at_full', 'change')}.")  # fmt: skip
    v = _row(verdict, rule="shortcut")
    lines += [
        f"- Rule-caught cases are {v.share_of_cases:.0%} of the cases and give {v.share_of_gain_from_shortcut:.0%} "
        f"of the AP gain (95% CI {v.share_lo:.0%} to {v.share_hi:.0%}). The stop rule set before the check "
        f"(at least 90% of the gain from rule-caught cases, or no measurable gain in the others) "
        f"{'was' if v.stop else 'was not'} met. `samld_leak_verdict.csv`, rule `shortcut`.",
        "",
        "Most of the workload saving comes from cases that the simulator's quirk makes easier. On the other cases "
        "the saving is too small to measure, even though their AP rises.",
        "",
        "## What the model can see decides whether more rows help",
        "",
        "AP on the whole test window, mean of three seeds (lowest to highest). `samld_curve.csv`, model `lightgbm`, "
        "columns `window_ap*`.",
        "",
    ]
    lg = curve[curve.model == "lightgbm"]
    sizes = sorted(lg.n_train.unique())
    lines.append("| What the model sees | " + " | ".join(
        "full" if s == lg.n_train.max() else f"{s / 1e6:g}M" for s in sizes) + " |")  # fmt: skip
    lines.append("|---" * (len(sizes) + 1) + "|")
    for view, label in VIEWS.items():
        cells = []
        for s in sizes:
            g = lg[(lg.feature_set == view) & (lg.n_train == s)]
            cells.append("" if g.empty else f"{g.window_ap.iloc[0]:.3f} ({g.window_ap_min.iloc[0]:.3f}–{g.window_ap_max.iloc[0]:.3f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    if (r / "hmda_curve.csv").exists():
        lines += [""] + hmda_section()
    if (r / "hmda_tabpfn_vs_lightgbm.csv").exists():
        lines += tabpfn_section()
    if (r / "hmda_seeds.csv").exists():
        lines += seeds_section()
    for task in VERSUS:
        if (r / f"{task}_tabpfn_vs_lightgbm.csv").exists():
            lines += versus_section(task)
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> None:
    text = build()
    (config.RESULTS / "findings.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
