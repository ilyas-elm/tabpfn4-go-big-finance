"""HMDA 2023: two tasks on the public loan/application register, with a random split inside 2023.

- denial: decided applications (originated, approved but not accepted, denied); label = denied.
- rate: originated loans with a numeric interest rate; target = the rate in basis points.

The public file has no application date, so the split is random. Every row gets one uniform
draw: the lowest 6.25% form the test pool, the next 6.25% the choice set (where metrics are
chosen, as June is for SAML-D), and the rest is training data. Both tasks use the same draw.

Race, ethnicity, sex and age are never read from the CSV, nor is the tract's minority share
(a stand-in for race). Fields that depend on the outcome are left out of the task they leak
into: see LEFT_OUT, which also gives the reasons.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import config

TASKS = ("denial", "rate")
SPLIT_SEED = 20230101
TEST_SHARE = CHOICE_SHARE = 0.0625
MAX_RATE = 20.0  # percent; 4 originations report more, read as reporting errors
SMALL = 1_000  # a lender or county with fewer decided 2023 applications than this is "small"

CATEGORICAL = [
    "lei", "state_code", "county_code", "derived_msa_md", "conforming_loan_limit", "derived_loan_product_type",
    "derived_dwelling_category", "preapproval", "loan_type", "loan_purpose", "lien_status", "reverse_mortgage",
    "open_end_line_of_credit", "business_or_commercial_purpose", "negative_amortization", "interest_only_payment",
    "balloon_payment", "other_nonamortizing_features", "construction_method", "occupancy_type",
    "manufactured_home_secured_property_type", "manufactured_home_land_property_interest", "total_units",
    "applicant_credit_score_type", "co_applicant_credit_score_type", "submission_of_application", "aus_1",
]  # fmt: skip
NUMERIC = [
    "loan_amount", "income", "loan_term", "intro_rate_period", "prepayment_penalty_term", "property_value",
    "combined_loan_to_value_ratio", "tract_population", "ffiec_msa_md_median_family_income",
    "tract_to_msa_income_percentage", "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
]  # fmt: skip
DERIVED = ["dti", "n_aus", "loan_to_income"]

# Left out of a task, with the reason. Protected fields are never read at all (see PROTECTED).
_COSTS = ["rate_spread", "total_loan_costs", "total_points_and_fees", "origination_charges", "discount_points", "lender_credits"]
LEFT_OUT = {
    "denial": {
        **{c: "reported only for loans that were made: always blank when denied" for c in ["interest_rate", *_COSTS]},
        "hoepa_status": "'not applicable' unless the loan was made",
        "purchaser_type": "who bought the loan after it was made",
        "initially_payable_to_institution": "'not applicable' unless the loan was made",
        "combined_loan_to_value_ratio": "reported only if relied on in the decision; blank for 18% of denied vs 7% of approved",
        "property_value": "reported only if relied on in the decision; blank for 10% of denied vs 4% of approved",
    },
    "rate": {
        **{c: "a cost or fee set together with the rate, or computed from it" for c in _COSTS},
        "hoepa_status": "depends on the rate (high-cost loans)",
        "purchaser_type": "who bought the loan after it was made",
        "initially_payable_to_institution": "settled at closing, with the rate",
    },
}
PROTECTED_PREFIXES = ("derived_ethnicity", "derived_race", "derived_sex", "applicant_ethnicity", "co_applicant_ethnicity",
                      "applicant_race", "co_applicant_race", "applicant_sex", "co_applicant_sex", "applicant_age",
                      "co_applicant_age")  # fmt: skip
NEVER_READ = ("tract_minority_population_percent", "activity_year", "multifamily_affordable_units")


def table_path() -> Path:
    return config.DATA / "hmda" / "table.parquet"


# The original: the CFPB's public 2023 snapshot of the loan/application register. The CFPB has changed the
# file behind this address since our copy of May 2024, so the rebuild downloads that exact copy from this
# repo's releases instead. Its fingerprint is checked against results/hmda_source.csv after unzipping.
RELEASE_URL = "https://github.com/ilyas-elm/tabpfn4-go-big-finance/releases/download/hmda-2023-data/2023_public_lar_csv.zip"
SOURCE_URL = "https://files.ffiec.cfpb.gov/static-data/snapshot/2023/2023_public_lar_csv.zip"
SOURCE_NAME = "2023_public_lar_csv.csv"


def download(dest: Path) -> Path:
    """Fetch and unzip our copy of the public file into dest/ (4.3 GB unzipped)."""
    import shutil
    import ssl
    import urllib.error
    import urllib.request
    import zipfile

    try:  # python.org's Python on macOS has no certificates of its own until "Install Certificates" is run
        import certifi

        tls = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        tls = ssl.create_default_context()

    dest.mkdir(parents=True, exist_ok=True)
    zipped = dest / (SOURCE_NAME.removesuffix(".csv") + ".zip")
    if not zipped.exists():
        if not RELEASE_URL:
            raise SystemExit("No download address is set yet. Use a local copy: python -m gobig.hmda --csv <file>")
        print(f"downloading {RELEASE_URL}", flush=True)
        req = urllib.request.Request(RELEASE_URL, headers={"User-Agent": "gobig-research-script"})
        try:
            with urllib.request.urlopen(req, context=tls) as r, open(zipped.with_suffix(".part"), "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 22)
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLCertVerificationError):
                raise SystemExit(f"Could not check GitHub's certificate: {e.reason}. Run `make setup` (it installs certifi), or "
                                 "on a python.org Python for macOS run its 'Install Certificates.command'.") from e  # fmt: skip
            raise
        zipped.with_suffix(".part").rename(zipped)
    with zipfile.ZipFile(zipped) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as src, open(dest / SOURCE_NAME, "wb") as out:
            shutil.copyfileobj(src, out, length=1 << 22)
    return dest / SOURCE_NAME


def source_record(csv: Path) -> pd.DataFrame:
    """Stop unless this is the exact file these results came from: size and SHA-256 in results/hmda_source.csv."""
    import hashlib

    h = hashlib.sha256()
    with open(csv, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    df = pd.DataFrame([{"file": csv.name, "bytes": csv.stat().st_size, "sha256": h.hexdigest(), "url": SOURCE_URL}])
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    f = config.RESULTS / "hmda_source.csv"
    if f.exists():
        old = pd.read_csv(f).iloc[0]
        if old.sha256 != df.sha256.iloc[0]:
            raise SystemExit(f"{csv} is not the file these results were built from. Expected SHA-256 {old.sha256}, "
                             f"{old.bytes:,} bytes; got {df.sha256.iloc[0]}, {df.bytes.iloc[0]:,} bytes.")  # fmt: skip
        print("source file matches the one these results were built from")
        return df
    df.to_csv(f, index=False)
    return df


def features(task: str) -> list[str]:
    return [c for c in CATEGORICAL + NUMERIC + DERIVED if c not in LEFT_OUT[task]]


def _num(c: str) -> str:
    return f"TRY_CAST(NULLIF(NULLIF({c}, 'NA'), 'Exempt') AS DOUBLE)"


# Debt-to-income is reported in ranges below 36% and above 49%: each range becomes its middle.
_DTI = """CASE debt_to_income_ratio WHEN '<20%' THEN 15 WHEN '20%-<30%' THEN 25 WHEN '30%-<36%' THEN 33
    WHEN '50%-60%' THEN 55 WHEN '>60%' THEN 65 ELSE TRY_CAST(debt_to_income_ratio AS DOUBLE) END"""


def prepare(csv: Path, out: Path, memory_gb: float = 2) -> None:
    """One Parquet file of decided applications with typed columns, labels, split and segments."""
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{int(memory_gb * 1024)}MB'")
    con.execute(f"SET temp_directory='{out.parent / 'tmp'}'")
    src = f"read_csv('{csv}', all_varchar=true, header=true)"
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
    missing = set(CATEGORICAL + NUMERIC + ["action_taken", "interest_rate", "debt_to_income_ratio"]) - set(cols)
    if missing:
        raise SystemExit(f"columns missing from {csv}: {sorted(missing)}")
    cat = ", ".join(f"NULLIF(NULLIF({c}, 'NA'), 'Exempt') AS {c}" for c in CATEGORICAL)
    num = ", ".join(f"{_num(c)} AS {c}" for c in NUMERIC)
    aus = " + ".join(f"(aus_{i} NOT IN ('NA', 'Exempt', '1111') AND aus_{i} IS NOT NULL)::INT" for i in range(1, 6))
    con.execute(f"""
        CREATE TEMP TABLE raw AS
        SELECT row_number() OVER () - 1 AS row_id, {cat}, {num},
               {_DTI} AS dti, ({aus}) AS n_aus,
               action_taken, {_num('interest_rate')} AS interest_rate
        FROM {src} WHERE action_taken IN ('1', '2', '3')""")  # fmt: skip
    n = con.execute("SELECT count(*) FROM raw").fetchall()[0][0]
    u = np.random.default_rng(SPLIT_SEED).random(n)
    con.register("draws", pd.DataFrame({"row_id": np.arange(n), "u": u}))
    con.execute(f"""
        COPY (
          WITH lender AS (SELECT lei, count(*) AS n FROM raw GROUP BY lei),
               county AS (SELECT county_code, count(*) AS n FROM raw GROUP BY county_code)
          SELECT raw.* EXCLUDE (action_taken, interest_rate),
                 loan_amount / NULLIF(income * 1000, 0) AS loan_to_income,
                 action_taken = '3' AS denied,
                 CASE WHEN action_taken = '1' AND interest_rate BETWEEN 0 AND {MAX_RATE}
                      THEN interest_rate * 100 END AS rate_bp,
                 CASE WHEN u < {TEST_SHARE} THEN 'test' WHEN u < {TEST_SHARE + CHOICE_SHARE} THEN 'choice'
                      ELSE 'train' END AS split,
                 u, lender.n < {SMALL} AS small_lender, coalesce(county.n < {SMALL}, true) AS small_county
          FROM raw JOIN draws USING (row_id) JOIN lender USING (lei)
          LEFT JOIN county ON raw.county_code IS NOT DISTINCT FROM county.county_code
          ORDER BY row_id
        ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")  # fmt: skip


class Hmda:
    """One task's rows. Row ids are positions in the decided-applications table."""

    def __init__(self, table: Path, task: str, memory_gb: float = 2, threads: int = 4) -> None:
        if task not in TASKS:
            raise ValueError(task)
        self.task, self.table = task, f"read_parquet('{table}')"
        self.con = duckdb.connect()
        self.con.execute(f"SET memory_limit='{int(memory_gb * 1024)}MB'")
        self.con.execute(f"SET threads={threads}")
        self.con.execute("SET enable_progress_bar=false")
        self.target = "denied" if task == "denial" else "rate_bp"
        self.rows_where = "true" if task == "denial" else "rate_bp IS NOT NULL"
        self.features = features(task)
        # Fixed category levels from the training rows, so every subset encodes them identically.
        self.levels = {c: [r[0] for r in self._rows(
            f"SELECT DISTINCT {c} FROM {self.table} WHERE {self._where('train')} AND {c} IS NOT NULL ORDER BY 1")]
            for c in CATEGORICAL if c in self.features}  # fmt: skip
        self.train_ids_all = np.array([r[0] for r in self._rows(
            f"SELECT row_id FROM {self.table} WHERE {self._where('train')} ORDER BY row_id")])  # fmt: skip
        self.n_train = len(self.train_ids_all)

    def _rows(self, sql: str) -> list[tuple]:
        return self.con.execute(sql).fetchall()

    def _where(self, split: str) -> str:
        return f"{self.rows_where} AND split = '{split}'"

    def train_ids(self, n: int, seed: int) -> np.ndarray:
        """Nested uniform subsets: for one seed, the smaller set is inside the larger one."""
        if n in (config.FULL, self.n_train):
            return self.train_ids_all
        if n > self.n_train:
            raise ValueError(f"asked for {n} training rows, only {self.n_train} exist")
        return np.sort(self.train_ids_all[np.random.default_rng(seed).permutation(self.n_train)[:n]])

    def _read(self, columns: list[str], where: str, join: str = "") -> pd.DataFrame:
        cols = []
        for c in columns:
            if c in self.levels:
                lv = ", ".join("'" + v.replace("'", "''") + "'" for v in self.levels[c])
                cols.append(f"TRY_CAST({c} AS ENUM({lv})) AS {c}")
            else:
                cols.append(f"{c}::FLOAT AS {c}" if c in NUMERIC + DERIVED else c)
        return self.con.execute(f"SELECT {', '.join(cols)} FROM {self.table} {join} WHERE {where} ORDER BY row_id").df()

    def load_train(self, n: int, seed: int, val_share: float = 0.1) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """(features, target, is_val); is_val is a random tenth, used only for early stopping."""
        ids = self.train_ids(n, seed)
        if len(ids) == self.n_train:
            df = self._read([self.target] + self.features, self._where("train"))
        else:
            self.con.register("wanted", pd.DataFrame({"row_id": ids}))
            df = self._read([self.target] + self.features, "true", "SEMI JOIN wanted USING (row_id)")
        y = df.pop(self.target).to_numpy(dtype=float)
        is_val = np.random.default_rng(seed + 1000).random(len(y)) < val_share
        return df, y, is_val

    def load_eval(self, split: str) -> pd.DataFrame:
        return self._read(self.features, self._where(split))

    def eval_meta(self, split: str) -> pd.DataFrame:
        return self.con.execute(
            f"SELECT row_id, {self.target} AS y, lei, small_lender, small_county, u FROM {self.table} "
            f"WHERE {self._where(split)} ORDER BY row_id").df()  # fmt: skip


def sample_test(meta: pd.DataFrame, rows: int) -> np.ndarray:
    """Positions in the test pool of the API test set: the `rows` pool rows with the lowest draw.

    The draw is the same one that made the split, so a smaller test set is inside a larger one.
    """
    return np.sort(np.argsort(meta.u.to_numpy(), kind="stable")[:rows])


def split_summary(table: Path) -> pd.DataFrame:
    """Rows, labels and segment shares per split, saved to results/hmda_split.csv."""
    df = duckdb.connect().execute(f"""SELECT split, count(*) AS denial_rows, avg(denied::INT) AS denied_share,
        count(rate_bp) AS rate_rows, avg(rate_bp) AS mean_rate_bp, avg(small_lender::INT) AS small_lender_share,
        avg(small_county::INT) AS small_county_share FROM '{table}' GROUP BY 1 ORDER BY 1""").df()  # fmt: skip
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "hmda_split.csv", index=False, float_format="%.6g")
    print(df.to_string(index=False))
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, help=f"a local copy of {SOURCE_NAME}; without it the file is downloaded")
    p.add_argument("--out", type=Path, default=table_path())
    p.add_argument("--summary-only", action="store_true", help="skip the conversion; only write hmda_split.csv")
    a = p.parse_args()
    if not a.summary_only:
        raw = config.DATA / "hmda" / "raw"
        csv = a.csv or (raw / SOURCE_NAME if (raw / SOURCE_NAME).exists() else download(raw))
        source_record(csv)
        prepare(csv, a.out)
    split_summary(a.out)


if __name__ == "__main__":
    main()
