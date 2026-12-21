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
    return {f: " ".join((ROOT / f).read_text().replace("**", "").split()) for f in ("README.md", "APPENDIX.md", "TUTORIAL.md")}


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
            assert row in docs["APPENDIX.md"], row


def test_every_gain_in_the_tables_is_measurable(cmp):
    """README: every step from 1M to 7M rows is larger than the uncertainty from the test applications."""
    gains = cmp[cmp.index.get_level_values("quantity") == "gain"]
    gains = gains[gains.index.get_level_values("model").isin([V4, LG])]
    assert len(gains) == 16 and ((gains.lo > 0) | (gains.hi < 0)).all()


def test_headline_claims(docs, cmp, runs):
    text, app, v = docs["README.md"], docs["APPENDIX.md"], cmp.value
    at = {q: 100 * v["small_lender", "precision@0.1", V4, q] for q in SIZES}
    assert (f"At small lenders, {at['full']:.0f} in 100 of those had really been denied when TabPFN-4 saw all 7 million rows, "
            f"up from {at['1M']:.0f} with 1 million. We picked this figure after the runs") in app  # fmt: skip
    assert "We chose the \"out of 100\" measure after the runs" in text
    for seg in ("all", "small_lender"):
        for q in ("100k", "1M", "full", "1M against full"):
            assert cmp.lo[seg, "ap", DIFF, q] > 0  # TabPFN-4 ahead at all three sizes, and at 1M against 7M
        assert cmp.hi[seg, "ap", DIFF, "gain"] < 0  # LightGBM gains more from the extra rows
    for q in SIZES:  # the lead is largest at small lenders
        assert cmp.lo["small_lender", "ap", DIFF, q] > cmp.hi["all", "ap", DIFF, q]
    assert f"TabPFN-4 got only {100 * v['all', 'accuracy@0.5', V4, 'gain']:.1f} more applications right per 100" in text
    tie = cmp.loc[("all", "accuracy@0.5", DIFF, "1M against full")]
    assert tie.lo < 0 < tie.hi
    d = runs[(runs.dataset == "hmda_denial") & (runs.model == LG) & runs.n_train.isin(SIZES.values())]
    assert d.groupby("seed").size().tolist() == [2, 2, 2]
    assert d["time.fit_s"].max() < 20 * 60 and "in under 20 minutes" in text


def test_base_rates_and_shares(docs):
    k = pd.read_csv(R / "hmda_100k_check.csv").query("seed == 0").set_index("rows")
    share = k.denied / k.test_rows
    assert f"right {100 - 100 * share['small_lender']:.1f} times out of 100 at small lenders and {100 - 100 * share['all']:.1f} times overall" in docs["APPENDIX.md"]
    t = runs_tabpfn_samld()
    assert (f"Random guessing would score {share['all']:.2f} for all mortgage applicants, {share['small_lender']:.2f} at small lenders "
            f"and {t.n_test_positives / window_rows():.3f} for laundering") in docs["README.md"]  # fmt: skip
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
    assert f"Together these three were charged {sum(r['tokens_charged'] for r in three):,} tokens" in docs["TUTORIAL.md"]
    ratio = full["n_train"] / small["n_train"]
    assert f"Prediction took {pred[0] / pred[1]:.1f} times as long for {ratio:.1f} times as many rows" in text
    assert f"Preparing the training rows took {prep[0] / prep[1]:.1f} times as long" in text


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
    assert f"| Sending bank's view (main setup) | {one:.3f} | {ap.a:.3f} | {ap.b:.3f} |" in docs["APPENDIX.md"]
    rule = pd.read_csv(R / "samld_shortcut_rule.csv").query("period == 'test window'").iloc[0]
    assert rule.precision == 1 and all(f"catches {100 * rule.share_of_laundering_caught:.0f}% of the cases" in docs[f] for f in ("README.md", "APPENDIX.md"))
    assert f"{work.a:,.0f} to {work.b:,.0f} overall" in docs["APPENDIX.md"]
    assert f"changes by {signed(ap['diff'])} (95% range {signed(ap.diff_lo)} to {signed(ap.diff_hi)})" in docs["APPENDIX.md"]
    k = pd.read_csv(R / "samld_leak_check.csv").query("rule == 'shortcut' and metric == 'alerts_to_catch_0.9'").set_index("cases")
    s, o = k.loc["shortcut"], k.loc["other"]
    assert s.change_hi < 0 and o.change_lo < 0 < o.change_hi
    assert f"falls by {-s.change:,.0f} (95% range {-s.change_hi:,.0f} to {-s.change_lo:,.0f})" in docs["APPENDIX.md"]
    assert f"falls by {-o.change:,.0f}, with a range from {-o.change_lo:,.0f} fewer to {o.change_hi:,.0f} more" in docs["APPENDIX.md"]
    c = pd.read_csv(R / "samld_curve.csv").query("model == 'lightgbm'").set_index(["feature_set", "n_train"]).window_ap
    for label, f in (("Sending bank's view (main setup)", "sender_view"), ("Both accounts' history", "both_sides"), ("The transfer alone", "transaction")):
        assert f"| {label} | " + " | ".join(f"{c[f, n]:.3f}" for n in (1_000_000, 3_000_000, 7_946_031)) + " |" in docs["APPENDIX.md"]
    assert f"rises from {c['sender_view', 100_000]:.2f} to {c['sender_view'].max():.2f}" in docs["APPENDIX.md"]
    assert c["both_sides"].min() > 0.98 and round(c["transaction"].max(), 2) == 0.10
    r = pd.read_csv(R / "hmda_curve.csv").query("task == 'rate' and model == 'lightgbm'").set_index("n_train").pool_mae_bp / 100
    assert f"from {r[1_000_000]:.2f} to {r[4_791_256]:.2f} percentage points" in docs["APPENDIX.md"]


def test_links_point_at_real_files(docs):
    import re

    for text in docs.values():
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", text):
            assert target.startswith("https://") or (ROOT / target).exists(), target


LT = "lightgbm-tuned"


def test_tuning_side_by_side(docs, cmp, runs):
    text, v = docs["APPENDIX.md"], cmp.value
    for seg, who in (("all", "All applicants"), ("small_lender", "Small lenders")):
        for m, name in ((LG, "LightGBM, first settings"), (LT, "LightGBM, tuned"), (V4, "TabPFN-4")):
            assert f"| {who}: {name} | " + " | ".join(f"{v[seg, 'ap', m, q]:.3f}" for q in ("100k", "1M", "full")) + " |" in text
    effect = {seg: [v[seg, "ap", f"{LT} minus {LG}", q] for q in ("100k", "1M", "full")] for seg in ("all", "small_lender")}
    assert all(x >= 0 for e in effect.values() for x in e)  # "raised"
    assert (f"Tuning raised LightGBM's score by {max(effect['all']):.3f} or less across all applicants, and by "
            f"{max(effect['small_lender']):.3f} or less at small lenders.") in text  # fmt: skip
    d = f"{V4} minus {LT}"
    for seg in ("all", "small_lender"):  # "stays ahead at every size", and at 1M against tuned LightGBM at 7M
        assert all(cmp.lo[seg, "ap", d, q] > 0 for q in ("100k", "1M", "full", "1M against full"))
    biggest = max(abs(x) for e in effect.values() for x in e)
    assert (f"Its scores changed by {biggest:.3f} or less, and TabPFN-4 with 1 million examples still beat tuned LightGBM with all 7 million"
            in docs["README.md"])  # fmt: skip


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
    for seg in ("all", "small_lender"):  # "predicted interest rates more closely", at every size and at 1M against full
        assert all(c.hi[seg, m, DIFF, q] < 0 for m in ("rmse_bp", "mae_bp") for q in ("1M", "full", "1M against full"))
        assert c.lo[seg, "within_25bp", DIFF, "1M against full"] > 0
        assert c.lo[seg, "rmse_bp", DIFF, "1M to full"] > 0  # LightGBM's error falls more
        assert c.hi[seg, "rmse_bp", V4, "1M to full"] < 0  # TabPFN-4 still improves measurably
    g = {(m, s): -v[s, "rmse_bp", m, "1M to full"] for m in (V4, LG) for s in ("all", "small_lender")}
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
    assert -v["all", "rmse_bp", V4, "100k to 1M"] > -v["all", "rmse_bp", V4, "1M to full"]  # "but less"
    pred = [r["server_time"]["predict"][0]["predict_s"] for r in two]
    assert f"Prediction took {pred[0] / pred[1]:.1f} times as long for {two[0]['n_train'] / two[1]['n_train']:.1f} times as many rows" in app


def test_sizes_tuning_line_and_limits(docs, cmp, runs):
    text = docs["README.md"]
    d = runs[(runs.dataset == "hmda_denial") & (runs.model == V4) & (runs.seed == 0)]
    assert sorted(d.n_train) == [100_000, 1_000_000, 6_996_607]
    assert "TabPFN-4 beat LightGBM at all three sizes we tested, in all three tasks. Even with 1 million examples, it beat LightGBM trained on all of them." in text
    for seg in ("all", "small_lender"):
        assert all(cmp.lo[seg, "ap", m, q] > 0 for m in (DIFF, f"{V4} minus lightgbm-tuned") for q in ("100k", "1M", "full"))
    c = pd.read_csv(R / "hmda_rate_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"]).value
    share = -c["all", "rmse_bp", DIFF, "full"] / c["all", "rmse_bp", LG, "full"]
    assert (f"LightGBM was tuned only for task 1, where TabPFN-4's lead across all applicants was small ({cmp.value['all', 'ap', DIFF, 'full']:.3f} "
            f"in ranking score with all examples). It was not tuned for the interest rate, where TabPFN-4's error is {100 * share:.0f}% lower") in text  # fmt: skip
    assert "default limits are 5,000,000 tokens a day and 5,000,000 a month" in text
    assert not any("every size" in t for t in docs.values())


def test_samld_tabpfn(docs, runs):
    text, app = docs["README.md"], docs["APPENDIX.md"]
    c = pd.read_csv(R / "samld_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    v, A9 = c.value, "alerts_to_catch_0.9"
    x, g, o = (c.loc[k] for k in (("all", "ap", DIFF, "1M against full"), ("all", "ap", V4, "1M to full"), ("other", "ap", V4, "1M to full")))
    assert x.lo > 0 and g.lo > 0 and o.lo < 0 < o.hi and c.lo["shortcut", "ap", V4, "1M to full"] > 0
    for q in ("1M", "full"):  # "ranked simulated money-laundering transfers better, with 1 million and 7.9 million"
        assert c.lo["all", "ap", DIFF, q] > 0 and c.hi["all", A9, DIFF, q] < 0
    a9 = c.loc[("all", A9, V4, "1M to full")]
    assert a9.lo < 0 < a9.hi and f"fell by only {-a9.value:.0f} transfers, too little to measure" in text
    lg = runs[(runs.dataset == "samld") & (runs.feature_set == "sender_view") & (runs.model == LG) & (runs.n_test == 121_813) & (runs.n_train == 7_946_031)]
    assert lg.set_index("seed")["metrics.ap"].idxmax() == 0
    assert f"best of its three seeds on this test set ({lg['metrics.ap'].min():.3f} to {lg['metrics.ap'].max():.3f})" in app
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
    assert f"| TabPFN-4 at 100k, LightGBM at 1M | {spread(x)} |" in app
    for q in ("100k", "1M", "full"):  # "ahead on simulated money laundering (with 100,000, 1 million and 7.9 million)"
        assert c.lo["all", "ap", DIFF, q] > 0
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
    assert moved < 0.01 and "The ranking scores moved by less than 0.01" in text
    h = {s: d.loc[(s, "tabpfn-v4 minus lightgbm", k, "1M against full")] for s in ("all", "small_lender") for k in ("1",)}
    assert all(d.lo[s, "tabpfn-v4 minus lightgbm", k, "1M against full"] > 0 for s in ("all", "small_lender") for k in ("0", "1"))
    assert "TabPFN-4 with 1 million examples was again ahead of LightGBM with all 7 million. Every other TabPFN-4 number is a single run." in text
    s0 = runs[(runs.dataset == "hmda_denial") & (runs.model == V4) & (runs.seed == 1)]
    assert sorted(s0.n_train) == [1_000_000, 6_996_607]
    for k in ("0", "1"):
        assert f"| Small lenders | TabPFN-4, seed {k} | {d.value['small_lender', V4, k, '1M']:.3f} | {d.value['small_lender', V4, k, 'full']:.3f} | {spread(d.loc[('small_lender', V4, k, 'gain')])} |" in app
    r1 = [json.loads((R / "runs" / f"hmda_denial-denial-tabpfn-v4-n{n}-s1.json").read_text()) for n in (6_996_607, 1_000_000)]
    for label, f in (("Tokens quoted beforehand", lambda r: f"{r['tokens_quoted']:,}"), ("Tokens charged", lambda r: f"{r['tokens_charged']:,}"),
                     ("Fit job ID", lambda r: f"`{r['server_fit_id']}`"), ("Prediction job ID", lambda r: f"`{r['server_predict_id']}`")):  # fmt: skip
        assert f"| {label} | {f(r1[0])} | {f(r1[1])} |" in app
    assert r1[1]["tokens_charged"] - r1[1]["tokens_quoted"] == 1 and "The 1M run was charged one token more than quoted." in app


Q3 = ("100k", "1M", "full")
A9 = "alerts_to_catch_0.9"


def runs_tabpfn_samld():
    r = pd.read_csv(R / "runs.csv", low_memory=False)
    t = r[(r.dataset == "samld") & (r.model == V4)]
    assert t.n_test.nunique() == 1 and t.n_test_positives.nunique() == 1
    return t.iloc[0]


def window_rows():
    r = pd.read_csv(R / "runs.csv", low_memory=False)
    return r[(r.dataset == "samld") & (r.model == LG)]["time.predict_rows"].max()


def table_row(label, cells):
    return f"| {label} | " + " | ".join(cells) + " |"


def test_readme_data_section(docs, runs):
    text = docs["README.md"]
    split = pd.read_csv(R / "hmda_split.csv").set_index("split")
    t = runs_tabpfn_samld()
    full = runs[(runs.dataset == "samld") & (runs.model == V4)].n_train.max()
    assert (f"Up to {split.denial_rows['train'] / 1e6:.1f} million applications, and {split.rate_rows['train'] / 1e6:.1f} million loans "
            f"for the interest rate | Up to {full / 1e6:.1f} million transfers") in text  # fmt: skip
    test = runs[(runs.model == V4) & runs.dataset.isin(["hmda_denial", "hmda_rate"])].groupby("dataset").n_test.unique()
    assert all(list(n) == [100_000] for n in test) and "| 100,000 applications, and 100,000 loans |" in text
    window = window_rows()
    assert window == 1_558_821 and f"{window / 1e6:.2f} million transfers from 1 July to 23 August 2023, {t.n_test_positives:,.0f} of them laundering" in text
    assert f"{t.n_test_positives:,.0f} of them laundering among {window / 1e6:.2f} million" in text
    assert f"it ranked all {t.n_test_positives:,.0f} and a random {t.n_test - t.n_test_positives:,.0f} of the others" in text


def test_readme_task1(docs, cmp):
    text, v = docs["README.md"], cmp.value
    p = [f"{100 * v['small_lender', 'precision@0.1', V4, q]:.0f}" for q in Q3]
    assert (f"{p[0]} in 100 of them were really denied when it learned from 100,000 examples, {p[1]} in 100 when it learned from "
            f"1 million, and {p[2]} in 100 when it learned from all 7 million.") in text  # fmt: skip
    for label, m, show, better in (
        ("Of its riskiest 10% of applications, how many in 100 were denied", "precision@0.1", lambda x: f"{100 * x:.0f}", 1),
        ("Share of applications to check, riskiest first, to find 80% of the denials", "reviews_to_catch_0.8", lambda x: f"{100 * x:.0f}%", -1),
        ("Ranking score (1.0 is perfect)", "ap", lambda x: f"{x:.3f}", 1),
    ):  # fmt: skip
        assert table_row(label, [show(v["small_lender", m, V4, q]) for q in Q3] + [show(v["small_lender", m, LG, "full"])]) in text
        for q in ("gain from 100k", "gain"):  # "each step up in examples helped, by more than the luck of the test"
            r = cmp.loc[("small_lender", m, V4, q)]
            assert (r.lo > 0) if better > 0 else (r.hi < 0)
        assert better * (v["small_lender", m, V4, "full"] - v["small_lender", m, LG, "full"]) > 0
    assert ("Across all applicants, the pattern is the same but smaller. TabPFN-4's ranking score goes from "
            + " to ".join(f"{v['all', 'ap', V4, q]:.3f}" for q in Q3) + f", against {v['all', 'ap', LG, 'full']:.3f} for LightGBM with all 7 million.") in text
    for q in ("gain from 100k", "gain"):  # "the same but smaller", and "most of all for small lenders"
        assert cmp.lo["all", "ap", V4, q] > 0 and cmp.lo["small_lender", "ap", V4, q] > cmp.hi["all", "ap", V4, q]


def test_readme_task2(docs):
    text = docs["README.md"]
    c = pd.read_csv(R / "hmda_rate_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    v = c.value
    for label, seg, m, show in (
        ("Typical error, loans from small lenders (basis points, lower is better)", "small_lender", "rmse_bp", lambda x: f"{x:.1f}"),
        ("Typical error, all loans", "all", "rmse_bp", lambda x: f"{x:.1f}"),
        ("All loans predicted within a quarter of a percentage point, out of 100", "all", "within_25bp", lambda x: f"{100 * x:.1f}"),
    ):  # fmt: skip
        assert table_row(label, [show(v[seg, m, V4, q]) for q in Q3] + [show(v[seg, m, LG, "full"])]) in text
    s = "small_lender"
    assert f"from {v[s, 'rmse_bp', V4, '100k']:.1f} to {v[s, 'rmse_bp', V4, 'full']:.1f} basis points" in text
    assert (f"At small lenders, the error fell by {-v[s, 'rmse_bp', V4, '100k to 1M']:.1f} basis points from 100,000 to 1 million examples, "
            f"and by {-v[s, 'rmse_bp', V4, '1M to full']:.1f} more from 1 million to all 4.8 million.") in text  # fmt: skip
    for q in ("100k to 1M", "1M to full"):  # each step helps, and helps small lenders most
        assert c.hi["all", "rmse_bp", V4, q] < 0 and c.hi[s, "rmse_bp", V4, q] < c.lo["all", "rmse_bp", V4, q]
        assert c.lo["all", "within_25bp", V4, q] > 0


def test_readme_task3(docs):
    text = docs["README.md"]
    c = pd.read_csv(R / "samld_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    v = c.value
    assert table_row("Transfers to check, riskiest first, to catch 90% of the laundering (fewer is better)",
                     [f"{v['all', A9, V4, q]:,.0f}" for q in Q3] + [f"{v['all', A9, LG, 'full']:,.0f}"]) in text
    assert table_row("Ranking score (1.0 is perfect)", [f"{v['all', 'ap', V4, q]:.3f}" for q in Q3] + [f"{v['all', 'ap', LG, 'full']:.3f}"]) in text
    assert f"to catch 90% of the laundering fell from {v['all', A9, V4, '100k']:,.0f} to {v['all', A9, V4, '1M']:,.0f}." in text
    assert c.hi["all", A9, V4, "100k to 1M"] < 0 and c.lo["all", "ap", V4, "100k to 1M"] > 0
    a9 = c.loc[("all", A9, V4, "1M to full")]
    assert c.lo["all", "ap", V4, "1M to full"] > 0 and a9.lo < 0 < a9.hi
    assert (f"the ranking score rose again, from {v['all', 'ap', V4, '1M']:.3f} to {v['all', 'ap', V4, 'full']:.3f}. "
            f"But the checking fell by only {-a9.value:.0f} transfers, too little to measure.") in text  # fmt: skip
    assert c.lo["all", "ap", DIFF, "1M against full"] > 0 and c.hi["all", A9, DIFF, "1M against full"] < 0  # "on both measures"
    assert c.lo["shortcut", "ap", V4, "1M to full"] > 0 and c.lo["other", "ap", V4, "1M to full"] < 0 < c.hi["other", "ap", V4, "1M to full"]
    assert "Past 1 million examples, TabPFN-4's ranking score rose measurably only on those cases." in text
    for m in ("ap", A9):  # "LightGBM with all the examples caught up: the two can't be told apart"
        assert c.lo["other", m, DIFF, "full"] < 0 < c.hi["other", m, DIFF, "full"]
    assert "On those cases, LightGBM with all the examples caught up: the two can't be told apart." in text


def test_readme_gap_narrows_and_cost(docs, cmp, runs):
    text = docs["README.md"]
    rate = pd.read_csv(R / "hmda_rate_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    samld = pd.read_csv(R / "samld_tabpfn_vs_lightgbm.csv").set_index(["rows", "metric", "model", "quantity"])
    assert all(cmp.hi[s, "ap", DIFF, "gain"] < 0 and rate.lo[s, "rmse_bp", DIFF, "1M to full"] > 0 for s in ("all", "small_lender"))
    assert samld.hi["all", "ap", DIFF, "1M to full"] < 0
    assert "From 1 million examples to all of them, LightGBM gained more than TabPFN-4 in all three tasks." in text
    t = runs[runs.model == V4]
    big, small = t[t.n_train >= 1_000_000].tokens_charged, t[t.n_train == 100_000].tokens_charged
    assert (f"cost {big.min() / 1e6:.1f} to {big.max() / 1e6:.1f} million tokens, against about {small.min() / 1e6:.1f} million with 100,000 examples"
            in text and round(small.max() / 1e6, 1) == round(small.min() / 1e6, 1))  # fmt: skip
    assert "default limits are 5,000,000 tokens a day and 5,000,000 a month: two big runs a day, and two a month" in text
    assert 2 * big.max() < 5_000_000 < 3 * big.min()
    assert len(t) == 11 and f"All eleven runs in this study were charged {t.tokens_charged.sum():,.0f} tokens" in docs["TUTORIAL.md"]
    assert f"A run with 1 million rows or more costs about {big.min() / 1e6:.1f} to {big.max() / 1e6:.1f} million tokens" in docs["TUTORIAL.md"]


def test_readme_glossary_and_tutorial_sizes(docs):
    split = pd.read_csv(R / "hmda_split.csv").set_index("split")
    assert f"Together they received {100 * split.small_lender_share['test']:.0f}% of the applications" in docs["README.md"]
    src = pd.read_csv(R / "hmda_source.csv").iloc[0]
    assert f"unzips to {src.bytes / 1e9:.1f} GB" in docs["TUTORIAL.md"]
