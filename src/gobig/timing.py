"""Step 1: what does a run cost, and how does its time grow with context and test rows?

`quote` asks the server to price the whole plan. That is free and sends only table shapes.
`run` times small fits on random data shaped like the real table, cheapest first, and stops
before a token limit. Random data is enough because the work depends on the shape.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import api

N_TEST = 999_813  # the SAML-D test set: 1,813 positives and 998,000 sampled negatives
COLS = 33

# Training rows available per task, once a test set is held out. HMDA 2023 has 7,995,321 decided
# applications (originated, approved but not accepted, denied) and 5,475,162 originations with a rate.
TASKS = {"samld": 7_946_031, "hmda_denial": 7_500_000, "hmda_rate": 5_000_000}
# version -> {training rows: number of seeds}; 0 means every row.
PLAN = {
    "v4": {100_000: 3, 300_000: 3, 1_000_000: 3, 3_000_000: 1, 0: 1},
    "v3.5": {100_000: 1, 300_000: 1, 1_000_000: 3},
}
# (version, training rows, test rows): first test-row growth at a small context, then context growth.
GRID = [
    ("v4", 100_000, 10_000),
    ("v4", 100_000, 100_000),
    ("v4", 100_000, 1_000_000),
    ("v3.5", 100_000, 10_000),
    ("v4", 300_000, 100_000),
    ("v4", 1_000_000, 100_000),
    ("v4", 1_000_000, 1_000_000),
]


def quote_plan() -> pd.DataFrame:
    rows = []
    for task, full in TASKS.items():
        for version, sizes in PLAN.items():
            for n, seeds in sizes.items():
                each = api.quote(version, n or full, N_TEST, COLS)
                rows.append({"task": task, "model": version, "train_rows": n or full, "fits": seeds,
                             "tokens_each": each, "tokens": each * seeds})  # fmt: skip
    return pd.DataFrame(rows)


def fake_table(rows: int, cols: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Random data shaped like the SAML-D table: 5 text categories, the rest numbers, 0.1% positives."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(rng.lognormal(0, 2, (rows, cols - 5)).astype(np.float32)).add_prefix("f")
    for i, k in enumerate((7, 13, 13, 18, 18)):
        x[f"c{i}"] = pd.Categorical.from_codes(rng.integers(0, k, rows), [f"level_{j}" for j in range(k)])
    y = (rng.random(rows) < 0.001).astype(int)
    y[:2] = 0, 1
    return x, y


def run(max_total_tokens: int, out: Path) -> pd.DataFrame:
    done = json.loads(out.read_text()) if out.exists() else []
    spent = sum(r["tokens_quoted"] for r in done)
    for version, n, m in GRID:
        if any((r["model"], r["train_rows"], r["test_rows"]) == (version, n, m) for r in done):
            continue
        cost = api.quote(version, n, m, COLS)
        if spent + cost > max_total_tokens:
            print(f"skipped {version} n={n:,} test={m:,}: {cost:,} tokens would pass the limit")
            continue
        x, y = fake_table(n, COLS, 0)
        xt, _ = fake_table(m, COLS, 1)
        t0 = time.perf_counter()
        _, rec = api.fit_predict(version, x, y, xt, task="classification", seed=0, max_tokens=cost,
                                 state=out.parent / f"timing-{version}-{n}-{m}.json")  # fmt: skip
        spent += cost
        done.append({"model": version, "train_rows": n, "test_rows": m, "total_s": time.perf_counter() - t0, **rec})
        out.write_text(json.dumps(done, indent=1, default=str))
        server = sum((p or {}).get("predict_s") or 0 for p in rec["server_time"]["predict"])
        print(f"{version} n={n:>9,} test={m:>7,}  total {done[-1]['total_s']:6.0f}s  server predict {server:.0f}s  {cost:,} tokens  "
              f"server subsampling: {rec['server_subsample_samples']}", flush=True)  # fmt: skip
    return pd.DataFrame(done)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["quote", "run"])
    p.add_argument("--max-total-tokens", type=int, default=1_500_000)
    p.add_argument("--out", type=Path, default=Path("timing.json"))
    a = p.parse_args()
    api.load_token()
    print(api.usage())
    if a.step == "quote":
        q = quote_plan()
        print(q.to_string(index=False))
        print(f"\nwhole plan: {q.fits.sum()} fits, {q.tokens.sum():,} tokens")
        print(q.groupby("task")[["fits", "tokens"]].sum().to_string())
    else:
        run(a.max_total_tokens, a.out)


if __name__ == "__main__":
    main()
