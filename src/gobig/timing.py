"""Step 1: what does a run cost, and how does its time grow with context and test rows?

Cost needs no tokens: the server prices any table shape for free. `quote_plan` prices the whole
plan, `quote_options` prices it again for smaller test sets, and `cost_grid` shows how the price
grows with training rows and test rows.

Only time costs tokens. `run` times fits on random data shaped like the real table and spends at
most a set budget. It quotes every point of `LADDER` first, takes them in order while they fit,
prints its choice, and sends nothing unless the first three fit: three test-set sizes at one
context, the least that shows how time grows with test rows. Points already timed count against
the budget, so a second call with a larger budget only adds the points that were left out.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import api

POSITIVES = 1_813  # laundering cases in the SAML-D test window; all of them are in every test set
NEGATIVES = 998_000
N_TEST = POSITIVES + NEGATIVES
# Smaller test sets the plan could use instead: negatives kept -> 95% of sampling errors in AP at
# 1M training rows stay below this, measured with LightGBM (results/samld_test_size.csv, rounded up).
TEST_OPTIONS = {998_000: 0.0065, 800_000: 0.0075, 600_000: 0.0095, 400_000: 0.0147}
COLS = 33

# Training rows available per task, once a test set is held out. HMDA 2023 has 7,995,321 decided
# applications (originated, approved but not accepted, denied) and 5,475,162 originations with a rate.
TASKS = {"samld": 7_946_031, "hmda_denial": 7_500_000, "hmda_rate": 5_000_000}
# version -> {training rows: number of seeds}; 0 means every row.
PLAN = {
    "v4": {100_000: 3, 300_000: 3, 1_000_000: 3, 3_000_000: 1, 0: 1},
    "v3.5": {100_000: 1, 300_000: 1, 1_000_000: 3},
}
COST_TRAIN = (100_000, 300_000, 1_000_000, 3_000_000, TASKS["samld"])
COST_TEST = (10_000, 100_000, 300_000, 1_000_000)
V35_MAX_TRAIN = 1_000_000

# (version, training rows, test rows), most useful first. 1-3: time against test rows at one
# context. 4-5: the same at 1M training rows, to see whether that growth depends on the context.
# 6: TabPFN-3.5. 7-9 only with a larger budget. 1M x 1M comes last because the first real SAML-D
# run (1M training rows, the full test set) measures that point anyway.
LADDER = [
    ("v4", 100_000, 10_000),
    ("v4", 100_000, 100_000),
    ("v4", 100_000, 300_000),
    ("v4", 1_000_000, 10_000),
    ("v4", 1_000_000, 100_000),
    ("v3.5", 100_000, 10_000),
    ("v4", 100_000, 1_000_000),
    ("v4", 3_000_000, 100_000),
    ("v4", 1_000_000, 1_000_000),
]
MUST = 3


def quote_plan(n_test: int = N_TEST) -> pd.DataFrame:
    rows, seen = [], {}  # the tasks share most shapes: ask the server once per shape
    for task, full in TASKS.items():
        for version, sizes in PLAN.items():
            for n, seeds in sizes.items():
                key = version, n or full
                each = seen[key] = seen[key] if key in seen else api.quote(version, n or full, n_test, COLS)
                rows.append({"task": task, "model": version, "train_rows": n or full, "fits": seeds,
                             "tokens_each": each, "tokens": each * seeds})  # fmt: skip
    return pd.DataFrame(rows)


def quote_options() -> pd.DataFrame:
    """The whole plan priced at each test-set size, with what each size costs in accuracy."""
    rows = []
    for negatives, error in TEST_OPTIONS.items():
        q = quote_plan(POSITIVES + negatives)
        by_task = q.groupby("task").tokens.sum()
        rows.append({"negatives": negatives, "test_rows": POSITIVES + negatives, "ap_error_95": error,
                     **{f"tokens_{t}": int(v) for t, v in by_task.items()}, "tokens_total": int(q.tokens.sum())})  # fmt: skip
    df = pd.DataFrame(rows)
    df["share_of_largest"] = df.tokens_total / df.tokens_total.iloc[0]
    return df


def cost_grid() -> pd.DataFrame:
    """Price of one fit at each training size and test size. Free."""
    rows = []
    for version in ("v4", "v3.5"):
        for n in COST_TRAIN:
            if version == "v3.5" and n > V35_MAX_TRAIN:
                continue
            for m in COST_TEST:
                rows.append({"model": version, "train_rows": n, "test_rows": m, "tokens": api.quote(version, n, m, COLS)})
    df = pd.DataFrame(rows)
    df["tokens_per_billion_pairs"] = df.tokens / (df.train_rows * df.test_rows / 1e9)
    return df


def fake_table(rows: int, cols: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Random data shaped like the SAML-D table: 5 text categories, the rest numbers, 0.1% positives."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.lognormal(0, 2, (rows, cols - 5)).astype(np.float32)).add_prefix("f")
    for i, k in enumerate((7, 13, 13, 18, 18)):
        x[f"c{i}"] = pd.Categorical.from_codes(rng.integers(0, k, rows), [f"level_{j}" for j in range(k)])
    y = (rng.random(rows) < 0.001).astype(int)
    y[:2] = 0, 1
    return x, y


def _key(r: dict) -> tuple:
    return r["model"], r["train_rows"], r["test_rows"]


def choose(budget: int, done: list[dict]) -> tuple[list[tuple], list[tuple], int]:
    """Points to time now, points left out, and tokens already spent on earlier points."""
    spent = sum(r["tokens_quoted"] for r in done)
    timed, left, chosen = {_key(r) for r in done}, budget - spent, []
    skipped = []
    for version, n, m in LADDER:
        if (version, n, m) in timed:
            continue
        cost = api.quote(version, n, m, COLS)
        if cost <= left:
            chosen.append((version, n, m, cost))
            left -= cost
        else:
            skipped.append((version, n, m, cost))
    return chosen, skipped, spent


def run(max_total_tokens: int, out: Path) -> pd.DataFrame:
    done = json.loads(out.read_text()) if out.exists() else []
    chosen, skipped, spent = choose(max_total_tokens, done)
    print(f"budget {max_total_tokens:,} tokens, {spent:,} already spent on {len(done)} earlier points")
    for version, n, m, cost in chosen:
        print(f"  will time  {version:4} train {n:>9,} test {m:>9,}  {cost:>10,} tokens")
    for version, n, m, cost in skipped:
        print(f"  left out   {version:4} train {n:>9,} test {m:>9,}  {cost:>10,} tokens")
    ready = {_key(r) for r in done} | {c[:3] for c in chosen}
    if not all(p in ready for p in LADDER[:MUST]):
        print(f"The first {MUST} points do not fit in this budget, so nothing was sent.")
        return pd.DataFrame(done)
    for version, n, m, cost in chosen:
        x, y = fake_table(n, COLS, 0)
        xt, _ = fake_table(m, COLS, 1)
        t0 = time.perf_counter()
        _, rec = api.fit_predict(version, x, y, xt, task="classification", seed=0, max_tokens=cost,
                                 state=out.parent / f"timing-{version}-{n}-{m}.json")  # fmt: skip
        server = sum((p or {}).get("predict_s") or 0 for p in rec["server_time"]["predict"])
        done.append({"model": version, "train_rows": n, "test_rows": m, "total_s": time.perf_counter() - t0,
                     "server_predict_s": server, **rec})  # fmt: skip
        out.write_text(json.dumps(done, indent=1, default=str))
        print(f"{version} n={n:>9,} test={m:>9,}  total {done[-1]['total_s']:6.0f}s  server predict {server:.0f}s  "
              f"{cost:,} tokens  server subsampling: {rec['server_subsample_samples']}", flush=True)  # fmt: skip
    df = pd.DataFrame(done)
    print(growth(df).to_string(index=False))
    return df


def growth(df: pd.DataFrame) -> pd.DataFrame:
    """Per model and context: fixed seconds plus seconds per 100k test rows, by least squares.

    A straight line through two or three points. Use it to see the trend, not to promise a time.
    """
    rows = []
    for (version, n), g in df.groupby(["model", "train_rows"]):
        if g.test_rows.nunique() < 2:
            continue
        row = {"model": version, "train_rows": n, "points": len(g)}
        for col in ("total_s", "server_predict_s"):
            if col in g and g[col].notna().all():
                slope, fixed = np.polyfit(g.test_rows / 100_000, g[col], 1)
                row |= {f"{col}_fixed": fixed, f"{col}_per_100k_test_rows": slope}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["quote", "run"])
    p.add_argument("--max-total-tokens", type=int, default=500_000)
    p.add_argument("--out", type=Path, default=Path("timing.json"))
    a = p.parse_args()
    api.load_token()
    print(api.usage())
    if a.step == "quote":
        q = quote_plan()
        print(q.to_string(index=False))
        print(f"\nwhole plan: {q.fits.sum()} fits, {q.tokens.sum():,} tokens\n")
        print(quote_options().to_string(index=False))
        print(cost_grid().to_string(index=False))
    else:
        run(a.max_total_tokens, a.out)


if __name__ == "__main__":
    main()
