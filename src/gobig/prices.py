"""What the API plan costs, before anything is spent. Free: the server prices table shapes only.

The prices quoted on 2026-12-10 (results/api_price_grid.csv) follow one rule per request:
roughly 2 x N^2 tokens, with N the training rows plus the test rows of that request, in
thousands, and training rows counted only up to 1M. So every request with 1M or more
training rows costs at least about 2M tokens, and the test set drives the rest of the price.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import api, config

COLS = 33  # the price does not depend on the number of columns
SAMLD_POSITIVES = 1_813
# Training rows at full size, and test rows, per task. HMDA test rows come from its size check.
FULL_ROWS = {"samld": 7_946_031, "hmda_denial": 6_996_607, "hmda_rate": 4_791_256}
TEST_ROWS = {"samld": SAMLD_POSITIVES + config.SAMLD_TEST_NEGATIVES, "hmda_denial": config.HMDA_TEST_ROWS["denial"], "hmda_rate": config.HMDA_TEST_ROWS["rate"]}

DENIAL, RATE, SAMLD = "hmda_denial", "hmda_rate", "samld"
SMALL_SIZES = (100_000, 300_000)
# (step, task, model, training rows, seed), in order of priority; 0 means full size. HMDA denial with
# TabPFN-4 at full size and at 1M rows, seed 0, was run on 2026-12-14. Each day takes the first runs in
# this list that still fit. The extra HMDA seed starts with 1M rows, not full size: there the seed also
# changes which rows are used, and that run carries the headline.
PLAN = [
    ("1. TabPFN-3.5 on denial", DENIAL, "v3.5", 1_000_000, 0),
    ("2. Interest rate, full vs 1M", RATE, "v4", 0, 0),
    ("2. Interest rate, full vs 1M", RATE, "v4", 1_000_000, 0),
    ("3. SAML-D, full vs 1M", SAMLD, "v4", 0, 0),
    ("3. SAML-D, full vs 1M", SAMLD, "v4", 1_000_000, 0),
    ("4. HMDA curves", DENIAL, "v4", 3_000_000, 0),
    ("4. HMDA curves", RATE, "v4", 3_000_000, 0),
    ("5. SAML-D curve", SAMLD, "v4", 3_000_000, 0),
    ("4. HMDA curves", RATE, "v3.5", 1_000_000, 0),
    *[("4. HMDA curves", t, m, n, 0) for m in ("v4", "v3.5") for t in (DENIAL, RATE) for n in SMALL_SIZES],
    ("5. SAML-D curve", SAMLD, "v4", 100_000, 0),
    ("5. SAML-D curve", SAMLD, "v4", 300_000, 0),
    ("5. SAML-D curve", SAMLD, "v3.5", 100_000, 0),
    ("5. SAML-D curve", SAMLD, "v3.5", 1_000_000, 0),
    ("6. Extra seeds", DENIAL, "v4", 1_000_000, 1),
    ("5. SAML-D curve", SAMLD, "v3.5", 300_000, 0),  # only where it fits: it must not push out the run above
    ("6. Extra seeds", DENIAL, "v4", 0, 1),
    ("6. Extra seeds", SAMLD, "v4", 1_000_000, 1),
]  # fmt: skip
DAILY_TOKENS = 5_000_000
COST_TRAIN = (100_000, 300_000, 1_000_000, 3_000_000, FULL_ROWS["samld"])
COST_TEST = (10_000, 100_000, 300_000, 1_000_000)


GRID = config.RESULTS / "api_price_grid.csv"  # the server's quotes, 2026-12-10


def _requests(model: str, n_train: int, n_test: int) -> list[int]:
    """Rows in each request: training rows (the server uses at most 1M) plus that request's test rows."""
    per = api.rows_per_request(model, n_train)
    return [min(n_train, 1_000_000) + min(per, n_test - s) for s in range(0, n_test, per)]


def local_quote(model: str, n_train: int, n_test: int, n_cols: int = COLS) -> float:
    """The price rule fitted to the server's quotes in GRID; needs no token and spends nothing."""
    g = pd.read_csv(GRID)
    single = [(r[0], t) for r, t in ((_requests(m, n, k), t) for m, n, k, t in g[["model", "train_rows", "test_rows",
              "tokens"]].itertuples(index=False)) if len(r) == 1]  # fmt: skip
    a, b, c = np.polyfit([n for n, _ in single], [t for _, t in single], 2)
    return float(sum(a * n**2 + b * n + c for n in _requests(model, n_train, n_test)))


def quote_plan(test_rows: dict | None = None, quote=None) -> pd.DataFrame:
    """Every planned fit with its price, and the running total in the agreed order.

    `quote` defaults to the server's free estimate (needs a token); pass local_quote to price it offline."""
    quote = quote or (lambda m, n, k: api.quote(m, n, k, COLS))
    test_rows = TEST_ROWS | (test_rows or {})
    rows, seen = [], {}  # ask once per shape
    for step, task, model, n, seed in PLAN:
        key = model, n or FULL_ROWS[task], test_rows[task]
        each = seen[key] = seen[key] if key in seen else quote(*key)
        rows.append({"step": step, "task": task, "model": model, "train_rows": key[1], "test_rows": key[2],
                     "seed": seed, "tokens": each})  # fmt: skip
    df = pd.DataFrame(rows)
    df["running_total"] = df.tokens.cumsum()
    return df


def by_step(q: pd.DataFrame) -> pd.DataFrame:
    s = q.groupby("step", sort=False).agg(fits=("tokens", "size"), tokens=("tokens", "sum"))
    return s.assign(running_total=s.tokens.cumsum())


def schedule(q: pd.DataFrame, daily: int = DAILY_TOKENS) -> pd.DataFrame:
    """The UTC day each run lands on: every day takes the first runs of the plan that still fit.

    The server charged 0.5% more than the offline rule for HMDA's 41 columns, so HMDA gets a margin."""
    cost = q.tokens * np.where(q.task == SAMLD, 1.0, 1.006)
    if cost.max() > daily:
        raise ValueError("a run costs more than a whole day's tokens")
    left, day, days = list(q.index), 0, {}
    while left:
        day, room = day + 1, daily
        for i in list(left):
            if cost[i] <= room:
                room -= cost[i]
                days[i] = day
                left.remove(i)
    return q.assign(day=pd.Series(days)).sort_values("day", kind="stable").drop(columns="running_total")


def cost_grid() -> pd.DataFrame:
    """Price of one fit at each training size and test size."""
    rows = []
    for model in ("v4", "v3.5"):
        for n in COST_TRAIN:
            if model == "v3.5" and n > 1_000_000:
                continue
            for m in COST_TEST:
                rows.append({"model": model, "train_rows": n, "test_rows": m, "tokens": api.quote(model, n, m, COLS)})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--local", action="store_true", help="price with the fitted rule: no token, no server")
    a = p.parse_args()
    if not a.local:
        api.load_token()
        print(api.usage())
    q = quote_plan(None, local_quote if a.local else None)
    print(schedule(q).to_string(index=False), "\n")
    print(by_step(q).to_string())


if __name__ == "__main__":
    main()
