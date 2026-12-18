"""The price module against a fake client, and the price rule against the quotes the server gave."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gobig import api, config, prices
from test_api import client  # noqa: F401

GRID = Path(__file__).parents[1] / "results" / "api_price_grid.csv"


def test_quoted_prices_follow_the_stated_rule():
    """Docstring of prices.py: a quadratic in (training rows capped at 1M + test rows) per request."""
    g = pd.read_csv(GRID)
    per_request = []
    for r in g.itertuples():
        per = api.rows_per_request(r.model, r.train_rows)
        sizes = [min(per, r.test_rows - s) for s in range(0, r.test_rows, per)]
        per_request.append([min(r.train_rows, 1_000_000) + m for m in sizes])
    single = [(n[0], t) for n, t in zip(per_request, g.tokens) if len(n) == 1]
    a, b, c = np.polyfit([n for n, _ in single], [t for _, t in single], 2)
    predicted = [sum(a * n**2 + b * n + c for n in ns) for ns in per_request]
    assert np.allclose(predicted, g.tokens, rtol=1e-3)
    big = g[(g.model == "v4") & (g.train_rows >= 1_000_000)]
    assert big.groupby("test_rows").tokens.nunique().eq(1).all()  # 1M, 3M and 7.9M training rows cost the same


def test_plan_follows_the_agreed_order_and_adds_up(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sys.modules["tabpfn_client"], "estimate_cost",
                        lambda a, b, **kw: types.SimpleNamespace(estimated_cost=min(a.shape[0], 10**6) + b.shape[0]))  # fmt: skip
    q = prices.quote_plan()
    s = prices.by_step(q)
    assert sorted(i[0] for i in s.index) == list("123456")
    assert s.running_total.iloc[-1] == q.tokens.sum() == q.running_total.iloc[-1]
    assert len(q) == 9 and not q.duplicated(["task", "model", "train_rows", "seed"]).any() and set(q.model) == {"v4"}
    assert (q[q.task == "samld"].test_rows == 121_813).all() and (q[q.task != "samld"].test_rows == 100_000).all()
    first = q.iloc[0]
    assert (first.task, first.train_rows) == ("hmda_denial", 100_000)
    for task in ("hmda_rate", "samld"):  # full size before 1M, then 100k: three points per task
        pair = q[q.task == task]
        assert list(pair.train_rows) == [prices.FULL_ROWS[task], 1_000_000, 100_000]
    second = q[q.seed == 1]
    assert set(second.task) == {"hmda_denial"} and list(second.train_rows) == [prices.FULL_ROWS["hmda_denial"], 1_000_000]
    assert not q.train_rows.isin([300_000, 3_000_000]).any()


def test_schedule_keeps_every_day_within_the_daily_limit():
    d = prices.schedule(prices.quote_plan(quote=prices.local_quote))
    assert len(d) == 9 and d.groupby("day").tokens.sum().max() <= prices.DAILY_TOKENS


def test_local_rule_matches_the_server_quotes():
    g = pd.read_csv(GRID)
    local = [prices.local_quote(m, n, k) for m, n, k in g[["model", "train_rows", "test_rows"]].itertuples(index=False)]
    assert np.allclose(local, g.tokens, rtol=1e-3)
    q = prices.quote_plan(quote=prices.local_quote)
    assert q.running_total.is_monotonic_increasing


def test_prices_notebook_carries_every_module_it_needs(tmp_path):
    """The notebook writes its own copy of the code; importing it from an empty folder must work."""
    import json
    import subprocess

    nb = json.loads((Path(__file__).parents[1] / "notebooks" / "01_api_prices.ipynb").read_text())
    code = next("".join(c["source"]) for c in nb["cells"] if "open('gobig/" in "".join(c["source"]))
    script = code + "\nimport sys\nsys.path.insert(0, '.')\nfrom gobig import api, prices\n"
    r = subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
