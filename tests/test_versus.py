"""TabPFN-4 against LightGBM on the interest rate, on a small made-up HMDA table with a fake client."""

import json

import pytest

from gobig import config, hmda, lgbm, runlog, tabpfn, versus
from test_api import client  # noqa: F401
from test_hmda import table  # noqa: F401


def test_rate_comparison_needs_only_results_and_matches_the_runs(table, client, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "hmda").symlink_to(table[0] / "hmda")
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "HMDA_TEST_ROWS", {"denial": 200, "rate": 150})
    monkeypatch.setattr(lgbm, "HMDA_MAX_TREES", {"denial": 20, "rate": 20})
    lgbm.run_hmda(hmda.table_path(), "rate", [1000, config.FULL], [0], memory_gb=0.5)
    tabpfn.run_hmda(hmda.table_path(), "rate", "v4", [1000, config.FULL], [0], max_tokens=5000, memory_gb=0.5)
    runlog.table()
    full = hmda.Hmda(hmda.table_path(), "rate", memory_gb=0.5).n_train
    assert versus.sizes("hmda_rate") == {"1k": 1000, "full": full}
    versus.export("hmda_rate")
    monkeypatch.setattr(config, "DATA", tmp_path / "gone")  # the comparison needs only results/
    c = versus.compare("hmda_rate", reps=20).set_index(["rows", "metric", "model", "quantity"])
    for model in ("lightgbm", "tabpfn-v4"):
        run = json.loads((config.RESULTS / "runs" / f"{versus.rid('hmda_rate', model, 1000)}.json").read_text())
        assert c.value["all", "rmse_bp", model, "1k"] == pytest.approx(run["metrics"]["rmse_bp"], abs=1e-4)
        assert c.value["small_lender", "rmse_bp", model, "1k"] == pytest.approx(run["metrics"]["small_lender"]["rmse_bp"], abs=1e-4)
    v = c.value
    assert v["all", "mae_bp", versus.DIFF, "1k"] == pytest.approx(v["all", "mae_bp", "tabpfn-v4", "1k"] - v["all", "mae_bp", "lightgbm", "1k"])
    assert v["all", "rmse_bp", versus.DIFF, "1k against full"] == pytest.approx(
        v["all", "rmse_bp", "tabpfn-v4", "1k"] - v["all", "rmse_bp", "lightgbm", "full"])
    assert c[["lo", "hi"]].notna().all().all()
    with pytest.raises(SystemExit, match="SAML-D rows"):
        versus.export("samld")
