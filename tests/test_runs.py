"""Both runners end to end on the small simulated ledger (the API one against the fake client)."""

import datetime as dt

import numpy as np
import pytest

from gobig import config, lgbm, runlog, tabpfn
from test_api import Fake, client  # noqa: F401
from test_samld import build, ledger


@pytest.fixture
def project(tmp_path, monkeypatch):
    raw = ledger(n=6000)
    raw["Date"] = [d + dt.timedelta(days=99) for d in raw.Date]  # 10 April to 9 July 2023
    build(raw, tmp_path / "samld")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(lgbm, "MAX_TREES", 20)
    return tmp_path / "samld" / "features"


def test_both_models_share_rows_and_log_every_run(project, client):  # noqa: F811
    lgbm.run_samld(project, [1000, config.FULL], [0], columns="sender_view", memory_gb=1)
    lgbm.run_samld(project, [1000], [0], columns="sender_view", period="june", memory_gb=1)
    args = dict(columns="sender_view", max_tokens=5000, memory_gb=1)
    tabpfn.run_samld(project, "v4", [1000, config.FULL], [0], **args)
    tabpfn.run_samld(project, "v4", [1000, config.FULL], [0], **args)  # second call must find the cached runs
    assert Fake.fits == 2  # only the first call reached the API
    runs = runlog.table()
    assert (runs.period == "june").sum() == 1
    runs = runs[runs.period == "test"]
    assert len(runs) == 4 and (config.RESULTS / "runs.csv").exists()
    for _, g in runs.groupby("n_train"):
        assert g.n_train_positives.nunique() == g.n_test.nunique() == g.n_features.nunique() == 1
    saved = {p.stem for p in (config.RESULTS / "predictions").iterdir()}
    assert saved == set(runs.run_id[runs.model == "tabpfn-v4"])  # only runs that cost tokens
    for rid in saved:
        s = runlog.load_scores(rid)
        assert len(s) == runs.n_test.iloc[0] and np.isfinite(s).all()
