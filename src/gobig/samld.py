"""SAML-D: download, point-in-time features, and the fixed train/test split.

Every account feature describes what was known strictly before the transaction:
windows end one second before it, so a row never sees itself, a transfer in the
same second, or anything later. Features are computed once, from the full history,
so a 100k-row training set and the full one carry identical values for a given row.

`Laundering_type` names the pattern behind each label, so it is kept for evaluation
only and is never a feature. Account numbers are not features either.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config

DAY = 86_400
CATEGORICAL = [
    "payment_type",
    "payment_currency",
    "received_currency",
    "sender_location",
    "receiver_location",
]
# Evaluation and bookkeeping columns, never features.
META = ["row_id", "ts", "sender", "receiver", "y", "typology"]


def connect(memory_gb: float, threads: int, tmp: Path) -> duckdb.DuckDBPyConnection:
    tmp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{int(memory_gb * 1024)}MB'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET temp_directory='{tmp}'")
    return con


def download(dest: Path) -> Path:
    """Fetch SAML-D.csv with the Kaggle CLI, or use a copy Kaggle already mounted."""
    csv = dest / "SAML-D.csv"
    if csv.exists():
        return csv
    mounted = sorted(Path("/kaggle/input").rglob("SAML-D.csv")) if Path("/kaggle/input").exists() else []
    if mounted:
        return mounted[0]
    if shutil.which("kaggle") is None:
        raise SystemExit("The kaggle CLI is missing: run `make setup`, then see APPENDIX.md > Rerunning everything.")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", config.SAMLD_KAGGLE, "-p", str(dest)], check=True)
    for z in dest.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extract("SAML-D.csv", dest)
        z.unlink()
    return csv


_TX = """
CREATE OR REPLACE TABLE tx AS
WITH raw AS (
  SELECT epoch(Date + Time)::BIGINT AS ts,
         Sender_account AS sender, Receiver_account AS receiver, Amount::DOUBLE AS amount,
         Payment_type AS payment_type, Payment_currency AS payment_currency,
         Received_currency AS received_currency, Sender_bank_location AS sender_location,
         Receiver_bank_location AS receiver_location,
         Is_laundering::TINYINT AS y, Laundering_type AS typology
  FROM {source}
), ordered AS (
  -- (ts, sender, receiver, amount) is unique in SAML-D, so this order is reproducible.
  SELECT row_number() OVER (ORDER BY ts, sender, receiver, amount) - 1 AS row_id, * FROM raw
), pair AS (
  SELECT *, least(sender, receiver) AS lo, greatest(sender, receiver) AS hi FROM ordered
)
SELECT row_id, ts, sender, receiver, amount, payment_type, payment_currency, received_currency,
       sender_location, receiver_location, y, typology,
       row_number() OVER (PARTITION BY sender, receiver ORDER BY row_id) = 1 AS first_pair,
       ts - max(ts) OVER (PARTITION BY sender, receiver ORDER BY ts
                          RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS pair_secs_since,
       count(*) FILTER (WHERE sender = lo) OVER wp AS n_lo_hi,
       count(*) FILTER (WHERE sender = hi) OVER wp AS n_hi_lo
FROM pair
WINDOW wp AS (PARTITION BY lo, hi ORDER BY ts RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
"""


def _account_sql(bucket: int, buckets: int) -> str:
    """One row per (transaction, account role) with that account's prior activity."""
    cols = []
    for d, flag in (("out", "is_out"), ("in", "NOT is_out")):
        f = f"FILTER (WHERE {flag})"
        cols += [
            f"count(*) {f} OVER w_all AS {d}_n_all",
            f"count(*) {f} OVER w1 AS {d}_n_1d",
            f"count(*) {f} OVER w7 AS {d}_n_7d",
            f"count(*) {f} OVER w30 AS {d}_n_30d",
            f"coalesce(sum(amount) {f} OVER w7, 0) AS {d}_sum_7d",
            f"coalesce(sum(amount) {f} OVER w30, 0) AS {d}_sum_30d",
            f"avg(amount) {f} OVER w_all AS {d}_mean_all",
            f"ts - max(ts) {f} OVER w_all AS {d}_secs_since",
            f"count(*) FILTER (WHERE {flag} AND first_pair) OVER w_all AS {d}_parties_all",
            f"count(*) FILTER (WHERE {flag} AND first_pair) OVER w30 AS {d}_new_parties_30d",
        ]
    frame = "PARTITION BY acct ORDER BY ts RANGE BETWEEN {} PRECEDING AND 1 PRECEDING"
    return f"""
    WITH ev AS (
      SELECT row_id, ts, sender AS acct, true AS is_out, amount, first_pair FROM tx
      WHERE sender % {buckets} = {bucket}
      UNION ALL
      SELECT row_id, ts, receiver, false, amount, first_pair FROM tx
      WHERE receiver % {buckets} = {bucket}
    )
    SELECT row_id, is_out, {", ".join(cols)} FROM ev
    WINDOW w_all AS ({frame.format("UNBOUNDED")}), w1 AS ({frame.format(DAY)}),
           w7 AS ({frame.format(7 * DAY)}), w30 AS ({frame.format(30 * DAY)})
    """


ACCOUNT_FEATURES = [
    f"{d}_{s}"
    for d in ("out", "in")
    for s in ("n_all", "n_1d", "n_7d", "n_30d", "sum_7d", "sum_30d", "mean_all", "secs_since",
              "parties_all", "new_parties_30d")
]  # fmt: skip


# The simulator shortcut: a first-ever transfer between two accounts that were both already active
# (the sender has sent before, the receiver has received before). Needs the receiver's history, so
# it is never a feature in the sending bank's view. Used only to split results in `checks`.
SHORTCUT = "(pair_n = 0 AND s_out_n_all > 0 AND r_in_n_all > 0)"
# Variants for the same check: the version a decision tree first found (the receiver was last paid
# more than 12,531 seconds ago), and the half of the rule that the sending bank can see.
SHORTCUT_NARROW = "(pair_n = 0 AND s_out_n_all > 0 AND r_in_secs_since > 12531)"
SHORTCUT_SENDER_HALF = "(pair_n = 0 AND s_out_n_all > 0)"


FEATURE_SETS = ("transaction", "sender_view", "no_payee_novelty", "both_sides")


def feature_set(name: str, columns: list[str]) -> list[str]:
    """Which columns a model may see. The choice decides how hard SAML-D is (see README).

    transaction  the transfer itself: amount, time, payment type, currencies, countries
    sender_view  plus the sender's own history and its past transfers to this receiver: what
                 the sending bank can know, as the receiver's account may be at another bank
    no_payee_novelty  sender_view without anything that says whether the payee is new to the sender.
                 Only a probe: does the gain from more rows need the sender's half of the shortcut?
    both_sides   plus the receiver's history. In SAML-D this gives the label away: normal
                 accounts almost never start paying an account that is already active
    """
    transaction = [c for c in columns if not c.startswith(("s_", "r_", "pair_", "amount_vs_"))]
    sender = [c for c in columns if c.startswith("s_")] + ["pair_n", "pair_secs_since", "amount_vs_sender_mean"]
    novelty = [c for c in sender if "parties" in c or c.startswith("pair_")]
    chosen = {
        "transaction": transaction,
        "sender_view": transaction + sender,
        "no_payee_novelty": [c for c in transaction + sender if c not in novelty],
        "both_sides": columns,
    }[name]
    return [c for c in columns if c in chosen]


def build_features(
    source: str, out_dir: Path, *, memory_gb: float = 3, threads: int = 4, buckets: int = 8, chunk: int = 1_000_000
) -> None:
    """Write `out_dir/part-*.parquet`, ordered by time. `source` is a DuckDB table expression.

    Accounts are processed in buckets and rows in chunks, so memory stays bounded.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir.parent / (out_dir.name + "_tmp")
    shutil.rmtree(work, ignore_errors=True)
    con = connect(memory_gb, threads, work / "spill")
    con.execute(f"ATTACH '{work / 'tx.duckdb'}' AS work")
    con.execute("USE work")
    con.execute(_TX.format(source=source))
    for b in range(buckets):
        con.execute(f"COPY ({_account_sql(b, buckets)}) TO '{work}/acct-{b:02d}.parquet' (FORMAT parquet)")
    n = con.execute("SELECT count(*) FROM tx").fetchall()[0][0]
    for old in out_dir.glob("part-*.parquet"):
        old.unlink()
    role = lambda r: ", ".join(f"{r}.{c}::FLOAT AS {r}_{c}" for c in ACCOUNT_FEATURES)  # noqa: E731
    for i, lo in enumerate(range(0, n, chunk)):
        span = f"row_id >= {lo} AND row_id < {lo + chunk}"
        acct = f"(SELECT * FROM read_parquet('{work}/acct-*.parquet') WHERE {span} AND {{}})"
        con.execute(f"""
        COPY (
          SELECT t.row_id, t.ts, t.sender, t.receiver, t.y, t.typology,
                 {", ".join("t." + c for c in CATEGORICAL)},
                 t.amount::FLOAT AS amount,
                 (extract(hour FROM to_timestamp(t.ts) AT TIME ZONE 'UTC'))::FLOAT AS hour,
                 (isodow(to_timestamp(t.ts) AT TIME ZONE 'UTC'))::FLOAT AS weekday,
                 (t.payment_currency <> t.received_currency)::INT::FLOAT AS currency_differs,
                 (t.sender_location <> t.receiver_location)::INT::FLOAT AS country_differs,
                 (CASE WHEN t.sender < t.receiver THEN t.n_lo_hi ELSE t.n_hi_lo END)::FLOAT AS pair_n,
                 (CASE WHEN t.sender < t.receiver THEN t.n_hi_lo ELSE t.n_lo_hi END)::FLOAT AS pair_n_reverse,
                 t.pair_secs_since::FLOAT AS pair_secs_since,
                 (t.amount / nullif(s.out_mean_all, 0))::FLOAT AS amount_vs_sender_mean,
                 (t.amount / nullif(r.in_mean_all, 0))::FLOAT AS amount_vs_receiver_mean,
                 {role("s")}, {role("r")}
          FROM (SELECT * FROM tx WHERE {span}) t
          JOIN {acct.format("is_out")} s USING (row_id)
          JOIN {acct.format("NOT is_out")} r USING (row_id)
          ORDER BY t.row_id
        ) TO '{out_dir}/part-{i:02d}.parquet' (FORMAT parquet, COMPRESSION zstd)""")
    con.close()
    shutil.rmtree(work)


# --- Split and loading ------------------------------------------------------------


def _epoch(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp())


class SamlD:
    """The split: which rows train, which rows are scored, and how scored rows are weighted."""

    def __init__(self, features: Path, *, columns: str = "sender_view", period: str = "test",
                 memory_gb: float = 2, threads: int = 4) -> None:  # fmt: skip
        self.table = f"read_parquet('{features}/part-*.parquet')"
        self.con = duckdb.connect()
        self.con.execute(f"SET memory_limit='{int(memory_gb * 1024)}MB'")
        self.con.execute(f"SET threads={threads}")
        self.con.execute("SET enable_progress_bar=false")
        self.period, dates = period, {k: _epoch(v) for k, v in config.SAMLD_PERIODS[period].items()}
        self.val_start = dates["val_start"]
        self.days = (dates["test_end"] - dates["test_start"]) // DAY
        cols = [r[0] for r in self._rows(f"DESCRIBE SELECT * FROM {self.table}")]
        self.feature_set = columns
        self.features = feature_set(columns, [c for c in cols if c not in META])
        # Fixed category levels, so every subset encodes categories identically.
        self.levels = {
            c: [r[0] for r in self._rows(
                f"SELECT DISTINCT {c} FROM {self.table} WHERE ts < {dates['test_start']} ORDER BY 1")]
            for c in CATEGORICAL
        }  # fmt: skip
        # row_id is time-ordered and gapless: training rows are 0..n_train-1, the window follows.
        self.n_train, self.n_window = self._rows(
            f"SELECT count(*) FILTER (WHERE ts < {dates['test_start']}), count(*) FILTER "
            f"(WHERE ts >= {dates['test_start']} AND ts < {dates['test_end']}) FROM {self.table}"
        )[0]

    def _rows(self, sql: str) -> list[tuple]:
        return self.con.execute(sql).fetchall()

    def train_ids(self, n: int, seed: int) -> np.ndarray:
        """Nested uniform subsets: for one seed, the smaller set is inside the larger one."""
        if n in (config.FULL, self.n_train):
            return np.arange(self.n_train)
        if n > self.n_train:
            raise ValueError(f"asked for {n} training rows, only {self.n_train} exist")
        return np.sort(np.random.default_rng(seed).permutation(self.n_train)[:n])

    def _read(self, columns: list[str], where: str, join: str = "") -> pd.DataFrame:
        """Categories become fixed-level codes inside DuckDB, which keeps 8M rows small."""
        quoted = {c: ", ".join("'" + v.replace("'", "''") + "'" for v in self.levels[c]) for c in CATEGORICAL}
        sel = ", ".join(f"TRY_CAST({c} AS ENUM({quoted[c]})) AS {c}" if c in CATEGORICAL else c for c in columns)
        return self.con.execute(f"SELECT {sel} FROM {self.table} {join} WHERE {where} ORDER BY row_id").df()

    def load_train(self, n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """(features, labels, is_val) of one training set; is_val marks its last month."""
        ids = self.train_ids(n, seed)
        if len(ids) == self.n_train:
            df = self._read(["ts", "y"] + self.features, f"row_id < {self.n_train}")
        else:
            self.con.register("wanted", pd.DataFrame({"row_id": ids}))
            df = self._read(["ts", "y"] + self.features, "true", "SEMI JOIN wanted USING (row_id)")
        is_val, y = (df.pop("ts") >= self.val_start).to_numpy(), df.pop("y").to_numpy()
        return df, y, is_val

    def window_where(self) -> str:
        return f"row_id >= {self.n_train} AND row_id < {self.n_train + self.n_window}"

    def load_window(self) -> pd.DataFrame:
        """Features of every row in the scoring window, ordered by row_id."""
        return self._read(self.features, self.window_where())

    def window_meta(self) -> pd.DataFrame:
        """What scoring needs about each window row: label, typology, sender, and the shortcut flag."""
        return self.con.execute(
            f"SELECT row_id, sender, y, typology, {SHORTCUT} AS shortcut, "
            f"coalesce({SHORTCUT_NARROW}, false) AS shortcut_narrow FROM {self.table} "
            f"WHERE {self.window_where()} ORDER BY row_id"
        ).df()


def sample_test(y: np.ndarray, negatives: int, seed: int = config.SAMLD_TEST_SEED) -> tuple[np.ndarray, np.ndarray]:
    """(positions in the window, weights): every positive at weight 1, sampled negatives weighted up.

    For one seed a smaller sample is inside a larger one.
    """
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(negatives, len(neg))
    keep = np.random.default_rng(seed).permutation(neg)[:k]
    at = np.concatenate([pos, keep])
    w = np.concatenate([np.ones(len(pos)), np.full(k, len(neg) / k)])
    order = np.argsort(at)
    return at[order], w[order]


def main() -> None:
    raw = download(config.DATA / "samld")
    build_features(f"read_csv('{raw}', header=true)", config.DATA / "samld" / "features", buckets=16)


if __name__ == "__main__":
    main()
