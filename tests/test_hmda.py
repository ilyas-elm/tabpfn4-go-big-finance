"""HMDA on a small simulated register: what is read, what is left out, the split, and a full run."""

import numpy as np
import pandas as pd
import pytest

from gobig import config, hmda, hmda_checks, lgbm, runlog, tabpfn
from test_api import Fake, client  # noqa: F401

N = 8000


def register(n: int = N, seed: int = 0) -> pd.DataFrame:
    """A fake LAR file with the real column names, protected fields included, and planted leaks."""
    rng = np.random.default_rng(seed)
    action = rng.choice(["1", "2", "3", "4", "5", "6"], n, p=[0.6, 0.05, 0.2, 0.05, 0.05, 0.05])
    dti = rng.choice(["<20%", "20%-<30%", "30%-<36%", "40", "45", "50%-60%", ">60%", "NA", "Exempt"], n)
    df = pd.DataFrame({c: rng.choice(["1", "2", "3"], n) for c in hmda.CATEGORICAL})
    df["lei"] = rng.choice([f"L{i}" for i in range(40)], n, p=np.r_[np.full(4, 0.2), np.full(36, 0.2 / 36)])
    df["county_code"] = rng.choice([f"C{i}" for i in range(30)] + ["NA"], n)
    for c in hmda.NUMERIC:
        df[c] = np.round(rng.lognormal(4, 1, n), 1).astype(str)
    df.loc[rng.random(n) < 0.05, "property_value"] = "NA"
    df["debt_to_income_ratio"] = dti
    for i in range(1, 6):
        df[f"aus_{i}"] = rng.choice(["1", "2", "NA"], n)
    df["action_taken"] = action
    rate = np.where(action == "1", np.round(rng.normal(6.8, 1, n), 3).astype(str), "NA")
    rate[:3] = ["NA", "120", "0"]
    df["interest_rate"] = rate
    df["rate_spread"] = np.where(action == "1", "0.5", "NA")  # leaks the outcome: must never be a feature
    df["denial_reason_1"] = np.where(action == "3", "1", "10")
    df["applicant_race_1"] = rng.choice(["1", "5"], n)
    df["derived_sex"] = rng.choice(["Male", "Female"], n)
    df["applicant_age"] = rng.choice(["25-34", "35-44"], n)
    df["tract_minority_population_percent"] = "12.5"
    return df.sample(frac=1, axis=1, random_state=0)  # column order must not matter


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    d = tmp_path_factory.mktemp("hmda")
    raw = register()
    raw.to_csv(d / "lar.csv", index=False)
    hmda.prepare(d / "lar.csv", d / "hmda" / "table.parquet", memory_gb=0.5)
    return d, raw, pd.read_parquet(d / "hmda" / "table.parquet")


def test_only_decided_applications_and_no_protected_or_leaking_fields(table):
    _, raw, t = table
    assert len(t) == raw.action_taken.isin(["1", "2", "3"]).sum()
    for c in t.columns:
        assert not c.startswith(hmda.PROTECTED_PREFIXES) and c not in hmda.NEVER_READ
    assert not {"rate_spread", "denial_reason_1", "action_taken", "interest_rate"} & set(t.columns)
    for task in hmda.TASKS:
        assert not set(hmda.features(task)) & set(hmda.LEFT_OUT[task])
    assert "property_value" in hmda.features("rate") and "property_value" not in hmda.features("denial")


def test_labels_split_and_segments(table):
    _, raw, t = table
    decided = raw[raw.action_taken.isin(["1", "2", "3"])].reset_index(drop=True)
    assert (t.denied == (decided.action_taken == "3")).all()
    rate = pd.to_numeric(decided.interest_rate, errors="coerce")
    ok = (decided.action_taken == "1") & rate.between(0, hmda.MAX_RATE)
    assert t.rate_bp.notna().tolist() == ok.tolist() and np.allclose(t.rate_bp[ok], rate[ok] * 100)
    share = t.split.value_counts(normalize=True)
    assert abs(share["test"] - hmda.TEST_SHARE) < 0.02 and abs(share["choice"] - hmda.CHOICE_SHARE) < 0.02
    counts = decided.lei.value_counts()
    assert (t.small_lender == decided.lei.map(counts < hmda.SMALL)).all()
    assert t.dti[decided.debt_to_income_ratio == "<20%"].eq(15).all()
    assert t.dti[decided.debt_to_income_ratio.isin(["NA", "Exempt"])].isna().all()


def test_subsets_are_nested_and_the_test_set_is_fixed(table):
    d, _, _ = table
    ds = hmda.Hmda(d / "hmda" / "table.parquet", "rate", memory_gb=0.5)
    small, big = ds.train_ids(500, 1), ds.train_ids(2000, 1)
    assert set(small) <= set(big) and len(set(big)) == 2000
    x, y, is_val = ds.load_train(2000, 1)
    assert len(x) == len(y) == 2000 and list(x.columns) == ds.features and 0.05 < is_val.mean() < 0.15
    meta = ds.eval_meta("test")
    a, b = hmda.sample_test(meta, 50), hmda.sample_test(meta, 100)
    assert set(a) <= set(b) and len(b) == 100


def test_runs_end_to_end(table, monkeypatch, client):  # noqa: F811
    d, _, _ = table
    monkeypatch.setattr(config, "DATA", d)
    monkeypatch.setattr(config, "RESULTS", d / "results")
    monkeypatch.setattr(config, "HMDA_TEST_ROWS", {"denial": 200, "rate": 150})
    monkeypatch.setattr(config, "SEEDS", (0,))
    monkeypatch.setattr(lgbm, "MAX_TREES", 20)
    monkeypatch.setattr(lgbm, "HMDA_MAX_TREES", {"denial": 20, "rate": 20})
    for task in hmda.TASKS:
        lgbm.run_hmda(hmda.table_path(), task, [1000, config.FULL], [0], memory_gb=0.5)
        tabpfn.run_hmda(hmda.table_path(), task, "v4", [1000, config.FULL], [0], max_tokens=5000, memory_gb=0.5)
    assert Fake.fits == 4
    runs = runlog.table()
    assert len(runs) == 8 and set(runs.task) == {"denial", "rate"} and set(runs.model) == {"lightgbm", "tabpfn-v4"}
    for _, g in runs.groupby(["task", "n_train"]):  # both models: same rows, same features, same test set
        assert g.n_train_positives.nunique(dropna=False) == g.n_features.nunique() == g.n_test.nunique() == 1
    api_pair = hmda_checks.Pair("rate", "test", 1000, "tabpfn-v4")
    assert len(api_pair.rows) == 150 and api_pair.a[0].p.ndim == 1
    assert (runs[runs.task == "denial"].n_test == 200).all() and runs["metrics.small_lender.rows"].gt(0).all()
    assert runs[runs.model == "lightgbm"]["window_metrics.small_lender.rows"].gt(0).all()
    p = hmda_checks.Pair("rate", "choice", 1000)
    assert len(p.a) == len(p.b) == 1 and len(p.rows) == len(p.meta)
    c = hmda_checks.curve()
    assert set(c.task) == {"denial", "rate"} and "pool_ap" in c and "pool_rmse_bp" in c and len(c) == 8


def test_download_unzips_and_records_the_source(tmp_path, monkeypatch):
    import io
    import urllib.request
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("2023_public_lar_csv.csv", "lei,action_taken\nA,1\n")
    contexts = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, context: contexts.append(context) or io.BytesIO(buf.getvalue()))
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    with pytest.raises(SystemExit, match="No download address"):
        monkeypatch.setattr(hmda, "RELEASE_URL", "")
        hmda.download(tmp_path / "raw")
    monkeypatch.setattr(hmda, "RELEASE_URL", "https://example.test/file.zip")
    csv = hmda.download(tmp_path / "raw")
    assert csv.read_text() == "lei,action_taken\nA,1\n" and not (tmp_path / "raw" / "2023_public_lar_csv.part").exists()
    pytest.importorskip("certifi")  # GitHub's certificate is checked against certifi's list, not only the system's
    assert len(contexts) == 1 and contexts[0].verify_mode.name == "CERT_REQUIRED" and contexts[0].cert_store_stats()["x509_ca"] > 50
    first = hmda.source_record(csv)
    assert first.bytes.iloc[0] == csv.stat().st_size and len(first.sha256.iloc[0]) == 64
    assert hmda.source_record(csv).equals(first)
    kept = (tmp_path / "results" / "hmda_source.csv").read_text()
    csv.write_text("changed\n")
    with pytest.raises(SystemExit, match="not the file these results were built from"):
        hmda.source_record(csv)
    assert (tmp_path / "results" / "hmda_source.csv").read_text() == kept


def test_the_download_address_is_this_repos_release_of_the_same_file():
    from gobig import hmda

    assert hmda.RELEASE_URL.startswith("https://github.com/ilyas-elm/tabpfn4-go-big-finance/releases/download/")
    assert hmda.RELEASE_URL.endswith("/" + hmda.SOURCE_NAME.removesuffix(".csv") + ".zip")
    assert hmda.SOURCE_URL.endswith("/2023_public_lar_csv.zip")
