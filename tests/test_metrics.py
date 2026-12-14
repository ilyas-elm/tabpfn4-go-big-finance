import types

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from gobig import checks, metrics


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.02).astype(int)
    score = np.round(y * 0.8 + rng.normal(0, 1, len(y)), 2)  # rounding creates ties
    return y, score, rng


def test_ap_matches_sklearn_and_splits_exactly(data):
    y, score, rng = data
    w = rng.uniform(0.5, 3, len(y))
    r = metrics.Ranking(score, y)
    assert r.ap(np.ones(len(y))) == pytest.approx(average_precision_score(y, score))
    assert r.ap(w) == pytest.approx(average_precision_score(y, score, sample_weight=w))
    part = (r.precision_at_rows(w) * w)[y == 1] / w[y == 1].sum()
    assert part.sum() == pytest.approx(r.ap(w))


def test_split_by_case_adds_up_and_matches_each_group_alone(data):
    y, score, rng = data
    w = rng.uniform(0.5, 3, len(y))
    flag = rng.random(len(y)) < 0.6
    m = metrics.evaluate(y, score, w, np.zeros(len(y)), window_rows=len(y), budgets=[0.01], targets=[0.9], shortcut=flag)
    cases = m["by_case"]
    assert cases["shortcut"]["ap_part"] + cases["other"]["ap_part"] == pytest.approx(m["ap"])
    assert cases["shortcut"]["cases"] + cases["other"]["cases"] == y.sum()
    drop = (y == 1) & flag  # "other cases only" must equal the same ranking with the flagged cases removed
    alone = metrics.evaluate(y[~drop], score[~drop], w[~drop], np.zeros((~drop).sum()), window_rows=len(y),
                             budgets=[0.01], targets=[0.9])  # fmt: skip
    assert cases["other"]["ap_alone"] == pytest.approx(alone["ap"])
    assert cases["other"]["alerts_to_catch_0.9"] == pytest.approx(alone["alerts_to_catch_0.9"])


def test_budget_and_workload_agree(data):
    y, score, _ = data
    r, w = metrics.Ranking(score, y), np.ones(len(y))
    assert r.reviewed(w, 200).sum() == pytest.approx(200)
    assert metrics.Ranking(np.zeros(len(y)), y).reviewed(w, 200) == pytest.approx(np.full(len(y), 0.01))
    need = r.alerts_to_catch(w, 0.9)
    assert r.recall(w, need) == pytest.approx(0.9, abs=1e-6)
    perfect = metrics.Ranking(y.astype(float), y)
    assert perfect.alerts_to_catch(w, 0.9) == pytest.approx(0.9 * y.sum())


def test_dropping_rows_below_every_positive_changes_nothing(data):
    y, score, rng = data
    score = np.where(y == 1, np.maximum(score, 0), score)
    keep, w = metrics.rows_that_matter([score], y), rng.poisson(1.0, len(y)).astype(float)
    assert keep.sum() < 0.7 * len(y)
    a, b = metrics.Ranking(score, y), metrics.Ranking(score[keep], y[keep])
    assert a.ap(w) == pytest.approx(b.ap(w[keep]))
    assert a.alerts_to_catch(w, 0.9) == pytest.approx(b.alerts_to_catch(w[keep], 0.9))


def test_sampled_negatives_estimate_the_whole_window(data):
    """Keeping all positives and re-weighting 20% of negatives recovers the full-data metrics."""
    y, score, rng = data
    one, full = np.ones(len(y)), metrics.Ranking(score, y)
    got = []
    for _ in range(200):
        keep = (y == 1) | (rng.random(len(y)) < 0.2)
        w = np.where(y == 1, 1.0, (y == 0).sum() / (keep & (y == 0)).sum()) * keep
        got.append([full.ap(w), full.recall(w, 1000), full.alerts_to_catch(w, 0.9)])
    ap, recall, alerts = np.mean(got, axis=0)
    assert ap == pytest.approx(full.ap(one), rel=0.05)
    assert recall == pytest.approx(full.recall(one, 1000), rel=0.02)
    assert alerts == pytest.approx(full.alerts_to_catch(one, 0.9), rel=0.02)


def test_bootstrap_finds_a_real_gap_and_not_a_fake_one(data):
    y, score, rng = data
    stat, w, clusters = {"ap": lambda r, w: r.ap(w)}, np.ones(len(y)), rng.integers(0, 3000, len(y))
    worse = [metrics.Ranking(score + rng.normal(0, 0.01, len(y)), y) for _ in range(3)]
    better = [metrics.Ranking(score + y + rng.normal(0, 0.01, len(y)), y) for _ in range(3)]
    s, draws = metrics.bootstrap(stat, worse, better, w, clusters, reps=100)
    assert s["ap"]["diff_lo"] > 0 and draws.shape == (100, 2, 1)
    s, _ = metrics.bootstrap(stat, worse, worse, w, clusters, reps=100)
    assert s["ap"]["diff"] == 0 and s["ap"]["diff_lo"] <= 0 <= s["ap"]["diff_hi"]


@pytest.mark.parametrize("improved, stop", [("shortcut", True), ("other", False), ("both", False)])
def test_leak_check_tells_the_two_outcomes_apart(improved, stop):
    """Plant an improvement in one group of positives and see whether the check says so."""
    rng = np.random.default_rng(0)
    y = (rng.random(30_000) < 0.03).astype(int)
    shortcut = (y == 1) & (rng.random(len(y)) < 0.55)
    base = y * 1.5 + rng.normal(0, 1, len(y))
    lift = {"shortcut": shortcut, "other": (y == 1) & ~shortcut, "both": y == 1}[improved] * 1.0
    noisy = lambda s: metrics.Ranking(s + rng.normal(0, 0.02, len(y)), y)  # noqa: E731
    p = types.SimpleNamespace(
        y=y, window_rows=len(y), win=pd.DataFrame({"shortcut": shortcut}),
        bootstrap=lambda stats, reps: metrics.bootstrap(
            stats, [noisy(base) for _ in range(3)], [noisy(base + lift) for _ in range(3)], np.ones(len(y)),
            np.arange(len(y)), reps=reps),
    )  # fmt: skip
    df, verdict = checks.leak_table(p, 100)
    assert verdict["stop"] is stop
    parts = df[df.metric == "ap_part"].change.sum()
    assert parts == pytest.approx(df[df.cases == "all"].change.iloc[0])


def test_hmda_metrics_match_sklearn(data):
    from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score

    y, score, rng = data
    p = 1 / (1 + np.exp(-score))
    seg = rng.random(len(y)) < 0.3
    m = metrics.evaluate_hmda("denial", y, p, {"seg": seg}, shares=[0.1], bands=[])
    assert m["auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["brier"] == pytest.approx(brier_score_loss(y, p))
    assert m["seg"]["auc"] == pytest.approx(roc_auc_score(y[seg], p[seg]))
    assert m["seg"]["ap"] == pytest.approx(average_precision_score(y[seg], p[seg]))
    top = np.argsort(-p)[: len(y) // 10]
    assert m["precision@0.1"] == pytest.approx(y[top].mean(), abs=0.01)
    truth = rng.normal(700, 80, len(y))
    pred = truth + rng.normal(0, 30, len(y))
    r = metrics.evaluate_hmda("rate", truth, pred, {"seg": seg}, shares=[], bands=[25])
    assert r["rmse_bp"] == pytest.approx(mean_squared_error(truth, pred) ** 0.5)
    assert r["mae_bp"] == pytest.approx(mean_absolute_error(truth, pred))
    assert r["median_error_bp"] == pytest.approx(np.median(np.abs(truth - pred)), rel=1e-3)
    assert r["within_25bp"] == pytest.approx(np.mean(np.abs(truth - pred) <= 25))
    assert r["seg"]["mae_bp"] == pytest.approx(mean_absolute_error(truth[seg], pred[seg]))
