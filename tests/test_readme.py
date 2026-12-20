"""Every number quoted in README.md and APPENDIX.md, rebuilt from the CSV file it came from."""

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
V4, LG, DIFF = "tabpfn-v4", "lightgbm", "tabpfn-v4 minus lightgbm"
SIZES = {"1M": 1_000_000, "full": 6_996_607}


@pytest.fixture(scope="module")
def docs():
    return {f: " ".join((ROOT / f).read_text().replace("**", "").split()) for f in ("README.md", "APPENDIX.md")}


@pytest.fixture(scope="module")
def cmp():
    return pd.read_csv(R / "hmda_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])


@pytest.fixture(scope="module")
def runs():
    return pd.read_csv(R / "runs.csv", low_memory=False)


def signed(v, digits=3, scale=1):
    return f"{v * scale:+.{digits}f}".replace("-", "−")


def spread(r, digits=3, scale=1):
    return f"{signed(r.value, digits, scale)} ({signed(r.lo, digits, scale)} to {signed(r.hi, digits, scale)})"


def test_readme_tables(docs, cmp):
    cols = [(LG, "1M"), (LG, "full"), (V4, "1M"), (V4, "full")]
    for seg, flagged in (("small_lender", 0), ("all", 1)):
        for label, metric, show in (
            ("Of 100 applications it is most sure about, how many were denied", "precision@0.1", lambda v: f"{100 * v:.{flagged}f}"),
            ("Share of applications to read, riskiest first, to find 80% of the denials", "reviews_to_catch_0.8", lambda v: f"{100 * v:.0f}%"),
            ("Yes/no calls right, out of 100", "accuracy@0.5", lambda v: f"{100 * v:.1f}"),
            ("Ranking score (AP)", "ap", lambda v: f"{v:.3f}"),
        ):  # fmt: skip
            row = f"| {label} | " + " | ".join(show(cmp.value[seg, metric, m, q]) for m, q in cols) + " |"
            assert row in docs["README.md"], row


def test_every_gain_in_the_tables_is_measurable(cmp):
    """README: every step from 1M to 7M rows is larger than the uncertainty from the test applications."""
    gains = cmp[cmp.index.get_level_values("quantity") == "gain"]
    gains = gains[gains.index.get_level_values("model").isin([V4, LG])]
    assert len(gains) == 16 and ((gains.lo > 0) | (gains.hi < 0)).all()


def test_headline_claims(docs, cmp, runs):
    text, v = docs["README.md"], cmp.value
    s, a = ({(m, q): v[seg, "ap", m, q] for m in (V4, LG) for q in SIZES} for seg in ("small_lender", "all"))
    assert (f"{s[V4, '1M']:.3f} against {s[LG, 'full']:.3f} at small lenders, and a narrow {a[V4, '1M']:.3f} against "
            f"{a[LG, 'full']:.3f} across all applicants") in text  # fmt: skip
    assert f"rises to {s[V4, 'full']:.3f} at small lenders and {a[V4, 'full']:.3f} across all applicants" in text
    assert f"from {v['small_lender', 'ap', V4, '100k']:.3f} with 100,000 rows to {s[V4, '1M']:.3f} with 1 million" in text
    g100 = {seg: v[seg, 'ap', V4, 'gain from 100k'] for seg in ('small_lender', 'all')}
    assert f"From 100,000 to 1 million rows it rose by {g100['small_lender']:.3f} and {g100['all']:.3f}." in text
    assert all(cmp.lo[seg, 'ap', V4, 'gain from 100k'] > 0 for seg in g100)
    assert cmp.lo["small_lender", "ap", DIFF, "1M against full"] > cmp.hi["all", "ap", DIFF, "1M against full"]
    at = {q: 100 * v["small_lender", "precision@0.1", V4, q] for q in SIZES}
    assert (f"At small lenders, {at['full']:.0f} in 100 of those had really been denied when TabPFN-4 saw all 7 million rows, "
            f"up from {at['1M']:.0f} with 1 million. We picked this figure after the runs") in text  # fmt: skip
    for seg in ("all", "small_lender"):
        for q in ("1M", "full", "1M against full"):
            assert cmp.lo[seg, "ap", DIFF, q] > 0  # TabPFN-4 ahead at both sizes, and at 1M against 7M
        assert cmp.hi[seg, "ap", DIFF, "gain"] < 0  # LightGBM gains more from the extra rows
    for q in SIZES:  # the lead is largest at small lenders
        assert cmp.lo["small_lender", "ap", DIFF, q] > cmp.hi["all", "ap", DIFF, q]
    assert cmp.lo["small_lender", "ap", V4, "gain"] > cmp.hi["all", "ap", V4, "gain"]
    assert f"rose by {v['small_lender', 'ap', V4, 'gain']:.3f} for small lenders and by {v['all', 'ap', V4, 'gain']:.3f} overall" in text
    assert f"from {v['small_lender', 'ap', DIFF, '1M']:.3f} at 1 million rows to {v['small_lender', 'ap', DIFF, 'full']:.3f} at 7 million" in text
    assert f"only {100 * v['all', 'accuracy@0.5', V4, 'gain']:.1f} more right answers per 100" in text
    tie = cmp.loc[("all", "accuracy@0.5", DIFF, "1M against full")]
    assert tie.lo < 0 < tie.hi
    d = runs[(runs.dataset == "hmda_denial") & (runs.model == LG) & runs.n_train.isin(SIZES.values())]
    assert d.groupby("seed").size().tolist() == [2, 2, 2]
    moved = d.groupby("n_train")["metrics.small_lender.ap"].agg(lambda x: x.max() - x.min()).max()
    assert f"moved by at most {moved:.3f} on the small-lender" in text
    assert d["time.fit_s"].max() < 20 * 60 and "in under 20 minutes" in text


def test_base_rates_and_shares(docs):
    k = pd.read_csv(R / "hmda_100k_check.csv").query("seed == 0").set_index("rows")
    share = k.denied / k.test_rows
    assert f"right {100 - 100 * share['small_lender']:.1f} times out of 100 at small lenders and {100 - 100 * share['all']:.1f} times overall" in docs["README.md"]
    assert f"score {share['all']:.2f} for all applicants and {share['small_lender']:.2f} at small lenders" in docs["README.md"]
    assert f"({100 * share['all']:.1f}% denied overall, {100 * share['small_lender']:.1f}% at small lenders)" in docs["APPENDIX.md"]
    assert f"{k.test_rows['small_lender']:,} rows, {k.denied['small_lender']:,} denials" in docs["APPENDIX.md"]
    split = pd.read_csv(R / "hmda_split.csv").set_index("split")
    assert f"received {100 * split.small_lender_share['test']:.0f}% of the applications" in docs["README.md"]
    assert f"Training {split.denial_rows['train']:,} rows, test pool {split.denial_rows['test']:,}" in docs["APPENDIX.md"]


def test_appendix_ranges(docs, cmp):
    text = docs["APPENDIX.md"]
    names = {"all": "All applicants", "small_lender": "Small lenders"}
    for seg, who in names.items():
        for m, model in ((V4, "TabPFN-4"), (LG, "LightGBM")):
            row = [f"{cmp.value[seg, 'ap', m, q]:.3f}" for q in ("100k", *SIZES)]
            assert (f"| {who} | {model} | {' | '.join(row)} | {spread(cmp.loc[(seg, 'ap', m, 'gain from 100k')])} "
                    f"| {spread(cmp.loc[(seg, 'ap', m, 'gain')])} |") in text  # fmt: skip
    for label, q in (("Both at 100k rows", "100k"), ("Both at 1M rows", "1M"), ("Both at full size", "full"),
                     ("TabPFN-4 at 100k, LightGBM at 1M", "100k against 1M"), ("TabPFN-4 at 1M, LightGBM at full size", "1M against full"),
                     ("TabPFN-4's gain minus LightGBM's, 100k to 1M", "gain from 100k"), ("TabPFN-4's gain minus LightGBM's, 1M to full", "gain")):  # fmt: skip
        assert f"| {label} | " + " | ".join(spread(cmp.loc[(s, "ap", DIFF, q)]) for s in names) + " |" in text
    for m, model in ((V4, "TabPFN-4"), (LG, "LightGBM")):
        a, b = (100 * cmp.value["small_lender", "precision@0.1", m, q] for q in SIZES)
        assert f"| {model} | {a:.1f}% | {b:.1f}% | {spread(cmp.loc[('small_lender', 'precision@0.1', m, 'gain')], 1, 100)} |" in text
    tie = cmp.loc[("all", "accuracy@0.5", DIFF, "1M against full")]
    assert f"is {signed(tie.value, 2, 100)} points ({signed(tie.lo, 2, 100)} to {signed(tie.hi, 2, 100)})" in text


def test_run_details(docs):
    text = docs["APPENDIX.md"]
    three = [json.loads((R / "runs" / f"hmda_denial-denial-tabpfn-v4-n{n}-s0.json").read_text()) for n in (SIZES["full"], SIZES["1M"], 100_000)]
    full, small = three[:2]
    prep = [r["server_time"]["fit"]["train_set_transform_s"] for r in three]
    pred = [r["server_time"]["predict"][0]["predict_s"] for r in three]

    def row(label, f):
        return f"| {label} | " + " | ".join(f(r) for r in three) + " |"

    assert row("Training rows sent", lambda r: f"{r['n_train']:,}") in text
    assert row("Server time, preparing the training rows", lambda r: f"{r['server_time']['fit']['train_set_transform_s']:.1f} s") in text
    assert row("Server time, prediction", lambda r: f"{r['server_time']['predict'][0]['predict_s']:.1f} s") in text
    assert row("Total time seen from the laptop, with upload", lambda r: f"{r['time']['total_s']:.0f} s") in text
    assert row("Tokens quoted beforehand", lambda r: f"{r['tokens_quoted']:,}") in text
    assert row("Tokens charged", lambda r: f"{r['tokens_charged']:,}") in text
    assert row("Training rows used, according to the server", lambda r: r["rows_check"]) in text
    assert row("Fit job ID", lambda r: f"`{r['server_fit_id']}`") in text
    assert row("Prediction job ID", lambda r: f"`{r['server_predict_id']}`") in text
    assert f"Together they were charged {sum(r['tokens_charged'] for r in three):,} tokens" in text
    ratio = full["n_train"] / small["n_train"]
    assert f"Prediction took {pred[0] / pred[1]:.1f} times as long for {ratio:.1f} times as many rows" in text
    assert f"Preparing the training rows took {prep[0] / prep[1]:.1f} times as long" in text
    assert f"{full['tokens_charged']:,} for denial)" in docs["README.md"]


def test_lightgbm_times(docs, runs):
    d = runs[(runs.dataset == "hmda_denial") & (runs.model == LG)].groupby("n_train")
    for n, g in d:
        t, k = g["time.fit_s"], g["fit.trees"]
        assert f"| {n:,} | {t.min():,.0f}–{t.max():,.0f} s | {k.min():,.0f}–{k.max():,.0f} |" in docs["APPENDIX.md"]
        assert (k < g["params.max_trees"] - g["params.patience"]).all()


def test_copies(docs):
    d = pd.read_csv(R / "hmda_duplicate_check.csv").set_index(["rows", "kept"])
    assert f"{d.test_rows['all', 'every row'] - d.test_rows['all', 'without copies']} of the 100,000" in docs["APPENDIX.md"]
    aps = d.drop(columns="test_rows")
    moved = max((aps.loc[s, "every row"] - aps.loc[s, "without copies"]).abs().max() for s in ("all", "small_lender"))
    assert f"no AP changes by more than {moved:.4f}" in docs["APPENDIX.md"]


def test_samld_and_rates(docs):
    g = pd.read_csv(R / "samld_lightgbm_gain.csv").query("feature_set == 'sender_view'").set_index(["from_rows", "metric"])
    ap, work = g.loc[(3_000_000, "ap")], g.loc[(1_000_000, "alerts_to_catch_0.9")]
    one = g.loc[(1_000_000, "ap")].a
    assert f"{one:.3f} with 1 million rows, {ap.a:.3f} with 3 million and {ap.b:.3f} with all 7.9 million" in docs["README.md"]
    rule = pd.read_csv(R / "samld_shortcut_rule.csv").query("period == 'test window'").iloc[0]
    assert rule.precision == 1 and f"catches {100 * rule.share_of_laundering_caught:.0f}% of the cases" in docs["README.md"]
    assert f"from {work.a:,.0f} to {work.b:,.0f} transfers" in docs["README.md"]
    assert f"changes by {signed(ap['diff'])} (95% range {signed(ap.diff_lo)} to {signed(ap.diff_hi)})" in docs["APPENDIX.md"]
    k = pd.read_csv(R / "samld_leak_check.csv").query("rule == 'shortcut' and metric == 'alerts_to_catch_0.9'").set_index("cases")
    s, o = k.loc["shortcut"], k.loc["other"]
    assert s.change_hi < 0 and o.change_lo < 0 < o.change_hi
    assert f"falls by {-s.change:,.0f} (95% range {-s.change_hi:,.0f} to {-s.change_lo:,.0f})" in docs["APPENDIX.md"]
    assert f"falls by {-o.change:,.0f}, with a range from {-o.change_lo:,.0f} fewer to {o.change_hi:,.0f} more" in docs["APPENDIX.md"]
    c = pd.read_csv(R / "samld_curve.csv").query("model == 'lightgbm'").set_index(["feature_set", "n_train"]).window_ap
    for label, f in (("Sending bank's view (main setup)", "sender_view"), ("Both accounts' history", "both_sides"), ("The transfer alone", "transaction")):
        assert f"| {label} | " + " | ".join(f"{c[f, n]:.3f}" for n in (1_000_000, 3_000_000, 7_946_031)) + " |" in docs["APPENDIX.md"]
    assert f"rises from {c['sender_view', 100_000]:.2f} to {c['sender_view'].max():.2f}" in docs["README.md"]
    assert c["both_sides"].min() > 0.98 and round(c["transaction"].max(), 2) == 0.10
    r = pd.read_csv(R / "hmda_curve.csv").query("task == 'rate' and model == 'lightgbm'").set_index("n_train").pool_mae_bp / 100
    assert f"from {r[1_000_000]:.2f} to {r[4_791_256]:.2f} percentage points" in docs["APPENDIX.md"]


def test_links_point_at_real_files(docs):
    import re

    for text in docs.values():
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text):
            assert (ROOT / target).exists(), target


LT = "lightgbm-tuned"


def test_tuning_side_by_side(docs, cmp, runs):
    text, v = docs["README.md"], cmp.value
    for seg, who in (("all", "All applicants"), ("small_lender", "Small lenders")):
        for m, name in ((LG, "LightGBM, first settings"), (LT, "LightGBM, tuned"), (V4, "TabPFN-4")):
            assert f"| {who}: {name} | " + " | ".join(f"{v[seg, 'ap', m, q]:.3f}" for q in ("100k", "1M", "full")) + " |" in text
    effect = {seg: [v[seg, "ap", f"{LT} minus {LG}", q] for q in ("100k", "1M", "full")] for seg in ("all", "small_lender")}
    assert all(x >= 0 for e in effect.values() for x in e)  # "raised"
    assert (f"Tuning raised LightGBM's score by {max(effect['all']):.3f} or less across all applicants, and by "
            f"{max(effect['small_lender']):.3f} or less at small lenders.") in text  # fmt: skip
    d = f"{V4} minus {LT}"
    assert f"by {v['all', 'ap', d, '1M against full']:.3f} overall and {v['small_lender', 'ap', d, '1M against full']:.3f} at small lenders" in text
    for seg in ("all", "small_lender"):  # "stays ahead at every size", and at 1M against tuned LightGBM at 7M
        assert all(cmp.lo[seg, "ap", d, q] > 0 for q in ("100k", "1M", "full", "1M against full"))
    assert "with all 7 million, tuned or not" in text and "Tuning LightGBM did not close the gap." in text


def test_tuning_appendix(docs, cmp, runs):
    text = docs["APPENDIX.md"]
    t = pd.read_csv(R / "hmda_tuning.csv")
    assert set(t.groupby("n_train").size()) == {25, 4} and t.candidate.max() == 24
    r = runs[(runs.dataset == "hmda_denial") & runs.model.isin([LG, LT]) & (runs.n_test == 100_000)]
    assert r.groupby(["n_train", "model"]).size().eq(3).all() and r.model.eq(LT).sum() == 15
    mean = r.groupby(["n_train", "model"])[["metrics.ap", "metrics.small_lender.ap"]].mean()
    for n, g in t.groupby("n_train"):
        g = g.sort_values(["choice_ap", "candidate"], ascending=[False, True])
        best, first = g.iloc[0], g[g.candidate == 0].iloc[0]
        assert (r[(r.n_train == n) & (r.model == LT)].tuned_candidate == best.candidate).all()
        assert (f"| {len(g)} | " in text and f"| {first.choice_ap:.4f} → {best.choice_ap:.4f} | "
                f"{mean.loc[(n, LG), 'metrics.ap']:.4f} → {mean.loc[(n, LT), 'metrics.ap']:.4f} | "
                f"{mean.loc[(n, LG), 'metrics.small_lender.ap']:.4f} → {mean.loc[(n, LT), 'metrics.small_lender.ap']:.4f} |") in text  # fmt: skip
    for label, d, q in (("Tuned minus first settings, at full size", f"{LT} minus {LG}", "full"),
                        ("TabPFN-4 at 1M minus tuned LightGBM at full size", f"{V4} minus {LT}", "1M against full")):  # fmt: skip
        assert f"| {label} | " + " | ".join(spread(cmp.loc[(s, "ap", d, q)]) for s in ("all", "small_lender")) + " |" in text


def test_interest_rate(docs):
    text, app = docs["README.md"], docs["APPENDIX.md"]
    c = pd.read_csv(R / "hmda_rate_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    v = c.value
    for seg, label in (("all", "Typical error, all loans (basis points, lower is better)"), ("small_lender", "Typical error, loans from small lenders")):
        cells = [f"{v[seg, 'rmse_bp', m, q]:.1f}" for m in (LG, V4) for q in ("1M", "full")]
        assert f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |" in text
    w = [f"{100 * v['all', 'within_25bp', m, q]:.1f}" for m in (LG, V4) for q in ("1M", "full")]
    assert f"out of 100 (higher is better) | {w[0]} | {w[1]} | {w[2]} | {w[3]} |" in text
    for seg in ("all", "small_lender"):  # "predicted interest rates more closely", at every size and at 1M against full
        assert all(c.hi[seg, m, DIFF, q] < 0 for m in ("rmse_bp", "mae_bp") for q in ("1M", "full", "1M against full"))
        assert c.lo[seg, "within_25bp", DIFF, "1M against full"] > 0
        assert c.lo[seg, "rmse_bp", DIFF, "1M to full"] > 0  # LightGBM's error falls more
        assert c.hi[seg, "rmse_bp", V4, "1M to full"] < 0  # TabPFN-4 still improves measurably
    x = c.loc[("all", "rmse_bp", DIFF, "1M against full")]
    assert f"error is {-x.value:.1f} basis points smaller than LightGBM's with all 4.8 million (range {-x.hi:.1f} to {-x.lo:.1f})" in text
    g = {(m, s): -v[s, "rmse_bp", m, "1M to full"] for m in (V4, LG) for s in ("all", "small_lender")}
    assert (f"its error falls by {g[V4, 'all']:.1f} points across all loans and by {g[V4, 'small_lender']:.1f} at small lenders. "
            f"LightGBM's falls by {g[LG, 'all']:.1f} and {g[LG, 'small_lender']:.1f}") in text  # fmt: skip
    assert f"fell by only {g[V4, 'all']:.1f} basis points, about {g[V4, 'all'] / 100:.2f} percentage points" in text
    for seg, who in (("all", "All loans"), ("small_lender", "Small lenders")):
        for m, name in ((V4, "TabPFN-4"), (LG, "LightGBM")):
            assert (f"| {who} | {name} | " + " | ".join(f"{v[seg, 'rmse_bp', m, q]:.1f}" for q in ("100k", "1M", "full")) + " | "
                    f"{spread(c.loc[(seg, 'rmse_bp', m, '100k to 1M')], 1)} | {spread(c.loc[(seg, 'rmse_bp', m, '1M to full')], 1)} |") in app  # fmt: skip
        assert c.hi[seg, "rmse_bp", DIFF, "100k"] < 0 and c.hi[seg, "rmse_bp", DIFF, "100k against 1M"] < 0
    for label, q in (("Both at 100k rows", "100k"), ("Both at 1M rows", "1M"), ("Both at full size", "full"),
                     ("TabPFN-4 at 100k, LightGBM at 1M", "100k against 1M"), ("TabPFN-4 at 1M, LightGBM at full size", "1M against full"),
                     ("TabPFN-4's change minus LightGBM's, 100k to 1M", "100k to 1M"), ("TabPFN-4's change minus LightGBM's, 1M to full", "1M to full")):  # fmt: skip
        assert f"| {label} | " + " | ".join(spread(c.loc[(s, "rmse_bp", DIFF, q)], 1) for s in ("all", "small_lender")) + " |" in app
    two = [json.loads((R / "runs" / f"hmda_rate-rate-tabpfn-v4-n{n}-s0.json").read_text()) for n in (4_791_256, 1_000_000, 100_000)]
    for label, f in (("Training rows sent", lambda r: f"{r['n_train']:,}"), ("Tokens quoted beforehand", lambda r: f"{r['tokens_quoted']:,}"),
                     ("Tokens charged", lambda r: f"{r['tokens_charged']:,}"), ("Fit job ID", lambda r: f"`{r['server_fit_id']}`"),
                     ("Prediction job ID", lambda r: f"`{r['server_predict_id']}`"),
                     ("Server time, prediction", lambda r: f"{r['server_time']['predict'][0]['predict_s']:.1f} s"),
                     ("Server time, preparing the training rows", lambda r: f"{r['server_time']['fit']['train_set_transform_s']:.1f} s"),
                     ("Total time seen from the laptop, with upload", lambda r: f"{r['time']['total_s']:.0f} s")):  # fmt: skip
        assert f"| {label} | {f(two[0])} | {f(two[1])} | {f(two[2])} |" in app
    assert all(r["tokens_quoted"] == r["tokens_charged"] for r in two[:2])
    x = c.loc[("all", "rmse_bp", DIFF, "100k against 1M")]
    assert (f"With only 100,000 rows, TabPFN-4's error ({v['all', 'rmse_bp', V4, '100k']:.1f}) is already below LightGBM's with 1 million "
            f"({v['all', 'rmse_bp', LG, '1M']:.1f}), by {-x.value:.1f} basis points (range {-x.hi:.1f} to {-x.lo:.1f})") in text  # fmt: skip
    assert f"From 100,000 to 1 million rows its error falls by {-v['all', 'rmse_bp', V4, '100k to 1M']:.1f} points." in text
    assert -v["all", "rmse_bp", V4, "100k to 1M"] > -v["all", "rmse_bp", V4, "1M to full"]  # "less and less"
    assert "ahead on interest rates (with 100,000, 1 million and 4.8 million rows)" in text
    assert f"charged about 2.4 million API tokens ({two[0]['tokens_charged']:,} for the interest rate, 2,416,084 for denial)" in text
    pred = [r["server_time"]["predict"][0]["predict_s"] for r in two]
    assert f"Prediction took {pred[0] / pred[1]:.1f} times as long for {two[0]['n_train'] / two[1]['n_train']:.1f} times as many rows" in app


def test_sizes_tuning_line_and_limits(docs, cmp, runs):
    text = docs["README.md"]
    d = runs[(runs.dataset == "hmda_denial") & (runs.model == V4) & (runs.seed == 0)]
    assert sorted(d.n_train) == [100_000, 1_000_000, 6_996_607]
    assert "beat LightGBM with 100,000, 1 million and 7 million rows, the three sizes we tested" in text
    for seg in ("all", "small_lender"):
        assert all(cmp.lo[seg, "ap", m, q] > 0 for m in (DIFF, f"{V4} minus lightgbm-tuned") for q in ("100k", "1M", "full"))
    c = pd.read_csv(R / "hmda_rate_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"]).value
    share = -c["all", "rmse_bp", DIFF, "full"] / c["all", "rmse_bp", LG, "full"]
    assert (f"where TabPFN-4's lead across all applicants was small ({cmp.value['all', 'ap', DIFF, 'full']:.3f} in ranking score "
            f"with all rows), and not for the interest rate, where TabPFN-4's error is {100 * share:.0f}% lower") in text  # fmt: skip
    assert "default limits are 5,000,000 tokens a day and 5,000,000 a month" in text
    assert "every size" not in text and "every size" not in docs["APPENDIX.md"]


def test_samld_tabpfn(docs, runs):
    text, app = docs["README.md"], docs["APPENDIX.md"]
    c = pd.read_csv(R / "samld_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    v, A9 = c.value, "alerts_to_catch_0.9"
    ap = [f"{v['all', 'ap', m, q]:.3f}" for m in (LG, V4) for q in ("1M", "full")]
    al = [f"{v['all', A9, m, q]:,.0f}" for m in (LG, V4) for q in ("1M", "full")]
    assert f"| Ranking score (AP, higher is better) | {' | '.join(ap)} |" in text
    assert f"to catch 90% of the laundering (fewer is better) | {' | '.join(al)} |" in text
    x, g, o = (c.loc[k] for k in (("all", "ap", DIFF, "1M against full"), ("all", "ap", V4, "1M to full"), ("other", "ap", V4, "1M to full")))
    assert x.lo > 0 and g.lo > 0 and o.lo < 0 < o.hi and c.lo["shortcut", "ap", V4, "1M to full"] > 0
    assert f"already scores above LightGBM with all 7.9 million, by {x.value:.3f} (range {x.lo:.3f} to {x.hi:.3f})" in text
    assert f"From 1 million to 7.9 million rows it rose by {g.value:.3f} (range {g.lo:.3f} to {g.hi:.3f})" in text
    assert f"({signed(o.value)}, range {signed(o.lo)} to {signed(o.hi)})" in text
    for q in ("1M", "full"):  # "ranked simulated money-laundering transfers better, with 1 million and 7.9 million"
        assert c.lo["all", "ap", DIFF, q] > 0 and c.hi["all", A9, DIFF, q] < 0
    a9 = c.loc[("all", A9, V4, "1M to full")]
    assert a9.lo < 0 < a9.hi and f"fell by only {-a9.value:.0f} transfers, too little to measure" in text
    lg = runs[(runs.dataset == "samld") & (runs.feature_set == "sender_view") & (runs.model == LG) & (runs.n_test == 121_813) & (runs.n_train == 7_946_031)]
    assert lg.set_index("seed")["metrics.ap"].idxmax() == 0
    assert f"at 7.9 million rows it was the best of three ({lg['metrics.ap'].min():.3f} to {lg['metrics.ap'].max():.3f})" in text
    seg = {"all": "All cases", "shortcut": "Cases the shortcut flags", "other": "Other cases"}
    for s, who in seg.items():
        for m, name in ((V4, "TabPFN-4"), (LG, "LightGBM")):
            assert (f"| {who} | {name} | " + " | ".join(f"{v[s, 'ap', m, q]:.3f}" for q in ("100k", "1M", "full")) +
                    f" | {spread(c.loc[(s, 'ap', m, '100k to 1M')])} | {spread(c.loc[(s, 'ap', m, '1M to full')])} |") in app  # fmt: skip
    assert "| TabPFN-4 at 1M, LightGBM at full size | " + " | ".join(spread(c.loc[(s, "ap", DIFF, "1M against full")]) for s in seg) + " |" in app
    rs = [json.loads((R / "runs" / f"samld-laundering-tabpfn-v4-n{n}-s0-sender_view.json").read_text()) for n in (7_946_031, 1_000_000)]
    for label, f in (("Fit job ID", lambda r: f"`{r['server_fit_id']}`"), ("Prediction job ID", lambda r: f"`{r['server_predict_id']}`"),
                     ("Tokens charged", lambda r: f"{r['tokens_charged']:,}"), ("Server time, prediction", lambda r: f"{r['server_time']['predict'][0]['predict_s']:.1f} s")):  # fmt: skip
        assert f"| {label} | {f(rs[0])} | {f(rs[1])} |" in app
    assert all(r["tokens_quoted"] == r["tokens_charged"] and r["n_test"] == 121_813 for r in rs)



def test_samld_100k(docs):
    text, app = docs["README.md"], docs["APPENDIX.md"]
    c = pd.read_csv(R / "samld_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    v = c.value
    x, g = c.loc[("all", "ap", DIFF, "100k against 1M")], c.loc[("all", "ap", V4, "100k to 1M")]
    assert x.lo < 0 < x.hi and g.lo > 0 and g.value > c.value["all", "ap", V4, "1M to full"]  # "too small to call"; "less and less"
    assert (f"{v['all', 'ap', V4, '100k']:.3f} against {v['all', 'ap', LG, '1M']:.3f}, a difference too small to call "
            f"({signed(x.value)}, range {signed(x.lo)} to {signed(x.hi)}). LightGBM with 100,000 rows scores {v['all', 'ap', LG, '100k']:.3f}") in text  # fmt: skip
    assert f"From 100,000 to 1 million rows its score rose by {g.value:.3f}." in text
    for q in ("100k", "1M", "full"):  # "ahead on simulated money laundering (with 100,000, 1 million and 7.9 million)"
        assert c.lo["all", "ap", DIFF, q] > 0
    assert "on simulated money laundering (with 100,000, 1 million and 7.9 million)" in text
    for s, who in (("all", "All cases"), ("other", "Other cases")):
        for m, name in ((V4, "TabPFN-4"), (LG, "LightGBM")):
            assert (f"| {who} | {name} | " + " | ".join(f"{v[s, 'ap', m, q]:.3f}" for q in ("100k", "1M", "full")) +
                    f" | {spread(c.loc[(s, 'ap', m, '100k to 1M')])} | {spread(c.loc[(s, 'ap', m, '1M to full')])} |") in app  # fmt: skip
    r = json.loads((R / "runs" / "samld-laundering-tabpfn-v4-n100000-s0-sender_view.json").read_text())
    assert r["tokens_quoted"] == r["tokens_charged"] and f"`{r['server_fit_id']}`" in app



def test_second_seed(docs, runs):
    text, app = docs["README.md"], docs["APPENDIX.md"]
    d = pd.read_csv(R / "hmda_seeds.csv", dtype={"seed": str}).set_index(["rows", "model", "seed", "quantity"])
    moved = max(abs(d.value[s, V4, "1 minus 0", q]) for s in ("all", "small_lender") for q in ("1M", "full"))
    assert f"where the two runs differed by {moved:.3f} or less" in text and f"Its scores moved by {moved:.3f} or less" in text
    h = {s: d.loc[(s, "tabpfn-v4 minus lightgbm", k, "1M against full")] for s in ("all", "small_lender") for k in ("1",)}
    assert all(d.lo[s, "tabpfn-v4 minus lightgbm", k, "1M against full"] > 0 for s in ("all", "small_lender") for k in ("0", "1"))
    assert f"by {h['all'].value:.3f} overall and {h['small_lender'].value:.3f} at small lenders. Every other TabPFN-4 number is a single run." in text
    s0 = runs[(runs.dataset == "hmda_denial") & (runs.model == V4) & (runs.seed == 1)]
    assert sorted(s0.n_train) == [1_000_000, 6_996_607]
    for k in ("0", "1"):
        assert f"| Small lenders | TabPFN-4, seed {k} | {d.value['small_lender', V4, k, '1M']:.3f} | {d.value['small_lender', V4, k, 'full']:.3f} | {spread(d.loc[('small_lender', V4, k, 'gain')])} |" in app
    r1 = [json.loads((R / "runs" / f"hmda_denial-denial-tabpfn-v4-n{n}-s1.json").read_text()) for n in (6_996_607, 1_000_000)]
    for label, f in (("Tokens quoted beforehand", lambda r: f"{r['tokens_quoted']:,}"), ("Tokens charged", lambda r: f"{r['tokens_charged']:,}"),
                     ("Fit job ID", lambda r: f"`{r['server_fit_id']}`"), ("Prediction job ID", lambda r: f"`{r['server_predict_id']}`")):  # fmt: skip
        assert f"| {label} | {f(r1[0])} | {f(r1[1])} |" in app
    assert r1[1]["tokens_charged"] - r1[1]["tokens_quoted"] == 1 and "The 1M run was charged one token more than quoted." in app
