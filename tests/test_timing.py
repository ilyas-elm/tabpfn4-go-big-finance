"""The timing step against the fake client: what it chooses to spend, and what it refuses to."""

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from gobig import timing
from test_api import Fake, client  # noqa: F401

LADDER = [("v4", 100, 10), ("v4", 100, 20), ("v4", 100, 40), ("v4", 400, 10), ("v4", 400, 40)]


@pytest.fixture
def priced(client, monkeypatch):  # noqa: F811
    """One token per training row times test row, so bigger points cost more."""
    monkeypatch.setattr(sys.modules["tabpfn_client"], "estimate_cost",
                        lambda a, b, **kw: types.SimpleNamespace(estimated_cost=a.shape[0] * b.shape[0]))  # fmt: skip
    monkeypatch.setattr(timing, "LADDER", LADDER)


def test_small_budget_times_the_test_row_ladder_and_stops(priced, tmp_path):
    t = timing.run(7_000, tmp_path / "t.json")  # the first three cost 1k + 2k + 4k
    assert list(zip(t.model, t.train_rows, t.test_rows)) == LADDER[:3] and Fake.fits == 3
    assert t.tokens_quoted.sum() <= 7_000
    g = timing.growth(t)
    assert len(g) == 1 and g.points.iloc[0] == 3


def test_larger_budget_later_adds_only_the_missing_points(priced, tmp_path):
    timing.run(7_000, tmp_path / "t.json")
    t = timing.run(30_000, tmp_path / "t.json")
    assert len(t) == len(LADDER) and Fake.fits == len(LADDER)  # nothing was timed twice
    assert t.tokens_quoted.sum() <= 30_000


def test_budget_too_small_for_the_ladder_sends_nothing(priced, tmp_path):
    t = timing.run(6_999, tmp_path / "t.json")
    assert len(t) == 0 and Fake.fits == 0 and not (tmp_path / "t.json").exists()


def test_smaller_test_sets_are_priced_with_their_error(priced, monkeypatch):
    monkeypatch.setattr(timing, "TASKS", {"samld": 1_000})
    monkeypatch.setattr(timing, "PLAN", {"v4": {100: 1, 0: 1}})
    q = timing.quote_options()
    assert list(q.negatives) == sorted(timing.TEST_OPTIONS, reverse=True)
    assert q.share_of_largest.iloc[0] == 1 and q.share_of_largest.is_monotonic_decreasing


def test_test_set_errors_match_the_results_file():
    """The notebook carries the sampling errors as constants; they must come from the check."""
    f = Path(__file__).parents[1] / "results" / "samld_test_size.csv"
    df = pd.read_csv(f).set_index("negatives")["ap at 1M: 95% of errors below"]
    for negatives, error in timing.TEST_OPTIONS.items():
        assert df[negatives] <= error < df[negatives] + 0.0005
