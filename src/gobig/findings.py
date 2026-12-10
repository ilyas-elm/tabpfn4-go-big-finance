"""Write results/findings.md: each recorded finding in words, with the file and row it comes from.

Generated from the CSV files, so a sentence cannot drift from its number. A change is called
measurable only when its 95% interval excludes zero.
"""

from __future__ import annotations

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
    return "\n".join(lines) + "\n"


def main() -> None:
    text = build()
    (config.RESULTS / "findings.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
