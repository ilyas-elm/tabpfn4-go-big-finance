"""LightGBM tuning on a small made-up HMDA table: the choice uses the choice set only."""

import json

import numpy as np

from gobig import config, hmda, lgbm, runlog, tune
from test_hmda import table  # noqa: F401


def test_tuning_chooses_on_the_choice_set_and_records_three_seeds(table, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "hmda").symlink_to(table[0] / "hmda")
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "HMDA_TEST_ROWS", {"denial": 200, "rate": 150})
    monkeypatch.setattr(lgbm, "HMDA_MAX_TREES", {"denial": 20, "rate": 20})
    monkeypatch.setattr(tune, "LOG", tmp_path / "results" / "hmda_tuning.csv")
    monkeypatch.setattr(tune, "N_DRAWS", 3)
    monkeypatch.setattr(tune, "TOP", 1)
    lgbm.run_hmda(hmda.table_path(), "denial", [1000, config.FULL], list(config.SEEDS), memory_gb=0.5)
    ds = hmda.Hmda(hmda.table_path(), "denial", memory_gb=0.5)

    assert tune.candidates()[0] == {} and len(tune.candidates()) == 4
    assert tune.candidates() == tune.candidates()  # the same draws every time
    tune.search(ds, (1000,), lambda rows: range(4))
    log = tune.log()
    assert len(log) == 4 and log.choice_ap.notna().all()
    top = tune.shortlist(1000)
    best = log[log.candidate > 0].sort_values("choice_ap", ascending=False).candidate.iloc[0]
    assert top == [0, best]
    tune.search(ds, (config.FULL,), lambda rows: top)
    assert len(tune.log()) == 6

    tune.record_runs(ds, (1000, config.FULL))
    runs = runlog.table()
    tuned = runs[runs.model == tune.MODEL]
    assert len(tuned) == 2 * len(config.SEEDS) and set(tuned.n_train) == {1000, ds.n_train}
    for rows, g in tuned.groupby("n_train"):
        best = tune.log().query("n_train == @rows").sort_values("choice_ap", ascending=False).candidate.iloc[0]
        assert (g.tuned_candidate == best).all()
        assert g.n_test.eq(200).all() and g.seed.tolist() == list(config.SEEDS)
    for rid in tuned.run_id:  # test scores are kept for the comparison with intervals
        assert len(runlog.load_scores(rid)) == 200
    rec = json.loads((config.RESULTS / "runs" / f"{tuned.run_id.iloc[0]}.json").read_text())
    assert "settings" in rec and np.isfinite(rec["metrics"]["ap"])
