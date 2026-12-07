"""Leakage and split tests on a small simulated ledger with SAML-D's columns."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from gobig import config, samld


def ledger(n=4000, accounts=40, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 90 * samld.DAY // 60, n)) * 60, unit="s")
    s = rng.integers(0, accounts, n)
    r = (s + rng.integers(1, accounts, n)) % accounts
    return pd.DataFrame({
        "Time": t.time, "Date": t.date, "Sender_account": s, "Receiver_account": r,
        "Amount": np.round(rng.lognormal(7, 1, n), 2) + np.arange(n) * 1e-4,
        "Payment_currency": rng.choice(["UK pounds", "Euro"], n), "Received_currency": "UK pounds",
        "Sender_bank_location": "UK", "Receiver_bank_location": rng.choice(["UK", "Spain"], n),
        "Payment_type": rng.choice(["ACH", "Cheque"], n), "Is_laundering": (rng.random(n) < 0.03).astype(int),
        "Laundering_type": "x",
    })  # fmt: skip


def build(df, path, **kw):
    path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path / "raw.parquet")
    samld.build_features(f"read_parquet('{path}/raw.parquet')", path / "features", memory_gb=1, threads=2, **kw)
    return duckdb.sql(f"SELECT * FROM read_parquet('{path}/features/part-*.parquet') ORDER BY row_id").df()


@pytest.fixture(scope="module")
def raw():
    return ledger()


@pytest.fixture(scope="module")
def feats(raw, tmp_path_factory):
    return build(raw, tmp_path_factory.mktemp("full"), buckets=3, chunk=900)


def test_future_rows_cannot_change_past_features(raw, feats, tmp_path):
    """Deleting everything after a date must leave every earlier feature untouched."""
    past = raw[pd.to_datetime(raw.Date) < "2023-02-15"]
    truncated = build(past, tmp_path, buckets=2, chunk=10_000)
    pd.testing.assert_frame_equal(truncated, feats.iloc[: len(truncated)].reset_index(drop=True))


def test_labels_cannot_change_features(raw, feats, tmp_path):
    flipped = build(raw.assign(Is_laundering=1 - raw.Is_laundering, Laundering_type="z"), tmp_path)
    cols = [c for c in feats if c not in ("y", "typology")]
    pd.testing.assert_frame_equal(flipped[cols], feats[cols])


def test_matches_brute_force(feats):
    """Recompute account history row by row, using only strictly earlier rows."""
    f = feats
    for i in np.random.default_rng(1).choice(len(f), 150, replace=False):
        row, before = f.iloc[i], f[f.ts < f.ts.iloc[i]]
        for role, acct in (("s", row.sender), ("r", row.receiver)):
            out, inc = before[before.sender == acct], before[before.receiver == acct]
            for d, h, other in (("out", out, "receiver"), ("in", inc, "sender")):
                recent = h[h.ts >= row.ts - 7 * samld.DAY]
                assert row[f"{role}_{d}_n_all"] == len(h)
                assert row[f"{role}_{d}_n_7d"] == len(recent)
                assert row[f"{role}_{d}_sum_7d"] == pytest.approx(recent.amount.sum(), rel=1e-4)
                assert row[f"{role}_{d}_parties_all"] == h[other].nunique()
                gap = row[f"{role}_{d}_secs_since"]
                assert np.isnan(gap) if h.empty else gap == row.ts - h.ts.max()
        assert row.pair_n == ((before.sender == row.sender) & (before.receiver == row.receiver)).sum()
        assert row.pair_n_reverse == ((before.sender == row.receiver) & (before.receiver == row.sender)).sum()


def test_split_is_temporal_nested_and_weighted(feats, tmp_path, monkeypatch):
    d = tmp_path / "features"
    d.mkdir()
    feats.to_parquet(d / "part-00.parquet")
    dates = {"val_start": "2023-02-15", "test_start": "2023-03-01", "test_end": "2023-03-20"}
    monkeypatch.setitem(config.SAMLD_PERIODS, "test", dates)
    ds = samld.SamlD(d)
    small, big = ds.train_ids(500, 0), ds.train_ids(1500, 0)
    assert set(small) < set(big)
    assert not np.array_equal(small, ds.train_ids(500, 1))

    start, val, end = (int(pd.Timestamp(dates[k]).timestamp()) for k in ("test_start", "val_start", "test_end"))
    x, y, is_val = ds.load_train(1500, 0)
    expected = feats.set_index("row_id").loc[big]
    assert (expected.ts < start).all()
    assert np.array_equal(y, expected.y) and np.array_equal(is_val, expected.ts >= val)
    assert np.array_equal(x.amount, expected.amount) and (x.payment_type.astype(str) == expected.payment_type.values).all()
    assert len(ds.load_train(config.FULL, 0)[0]) == ds.n_train == (feats.ts < start).sum()

    win, x_win = ds.window_meta(), ds.load_window()
    inside = feats[(feats.ts >= start) & (feats.ts < end)]
    assert np.array_equal(win.row_id, inside.row_id) and np.array_equal(x_win.amount, inside.amount)
    at, w = samld.sample_test(win.y.to_numpy(), 200)
    assert w.sum() == pytest.approx(ds.n_window) and len(np.unique(at)) == len(at)
    assert win.y.iloc[at].sum() == win.y.sum()
    assert set(at) < set(samld.sample_test(win.y.to_numpy(), 400)[0])

    assert not [c for c in x if c.startswith("r_")]  # the sending bank's view hides the receiver's history
    assert "amount_vs_receiver_mean" not in x and "pair_n_reverse" not in x
    both = samld.SamlD(d, columns="both_sides")
    assert set(x.columns) < set(both.features) and len(samld.feature_set("transaction", both.features)) == 10
    probe = samld.feature_set("no_payee_novelty", both.features)
    assert set(probe) < set(x.columns) and not [c for c in probe if "pair" in c or "parties" in c]
    assert not {"y", "typology", "sender", "receiver", "row_id", "ts", "shortcut"} & set(both.features)
