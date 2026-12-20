"""The paid comparison's guards, against a fake client: no network, no token, nothing charged."""

import json
import types

import httpx
import pytest

from gobig import api, config, decisive, hmda, lgbm, runlog
from test_api import Fake, client  # noqa: F401
from test_hmda import table  # noqa: F401

ServiceClient = pytest.importorskip("tabpfn_client.client").ServiceClient


def usage(left=5_000_000):
    return {"daily_token_limit": 5_000_000, "daily_tokens_used": 0, "monthly_token_limit": 5_000_000,
            "monthly_tokens_used": 5_000_000 - left, "usage_limit": 5_000_000, "current_usage": 5_000_000 - left}  # fmt: skip


@pytest.fixture
def setup(table, client, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "hmda").symlink_to(table[0] / "hmda")
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "HMDA_TEST_ROWS", {"denial": 200, "rate": 150})
    monkeypatch.setattr(decisive, "SMALL", 1000)
    monkeypatch.setattr(api, "usage_numbers", usage)
    lim = types.SimpleNamespace(train_set_max_rows=10**7, train_set_max_cells=2 * 10**10, train_set_max_upload_cells=2 * 10**10)
    monkeypatch.setattr(ServiceClient, "get_settings", classmethod(
        lambda cls: types.SimpleNamespace(model_limits={"v4": lim}, dataset_max_size_bytes=10**10)))  # fmt: skip
    return hmda.Hmda(hmda.table_path(), "denial", memory_gb=0.5)


def server_says(monkeypatch, reply):
    """Make the fake fit answer through the real HTTP client, so the real logging hook sees it."""
    http = httpx.Client(base_url="http://x", transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply)))
    monkeypatch.setattr(ServiceClient, "httpx_client", http)
    monkeypatch.setattr(Fake, "wait_for_fit", lambda self: http.get("/tabpfn/get_fit_status") and self)


def test_fewer_rows_stops_after_the_free_fit(setup, monkeypatch):
    server_says(monkeypatch, {"status": "completed", "info": {"train_rows_used": 1000, "test_set_num_rows": 5}})
    with pytest.raises(decisive.FewerRows, match="Nothing was charged"):
        decisive.run(setup, config.FULL, 1000)
    assert Fake.fits == 1 and Fake.predicts == 0 and not runlog.exists(decisive.run_id(setup.n_train))


@pytest.mark.parametrize("extra, verdict", [({}, "not reported"), ({"n_train_rows": 10**9}, "all")])
def test_full_run_records_what_the_server_said(setup, monkeypatch, extra, verdict):
    server_says(monkeypatch, {"status": "completed", "prediction": [1], "x_url": "secret", "timings": {"fit_s": 1}} | extra)
    monkeypatch.setattr(Fake, "_last_meta", {})
    assert decisive.run(setup, config.FULL, 1000) == verdict
    log = decisive.log_path(decisive.run_id(setup.n_train)).read_text()
    assert '"fit_s": 1' in log and "secret" not in log and '"prediction": "<left out>"' in log


def test_small_run_needs_the_full_run_first(setup, monkeypatch):
    monkeypatch.setattr("sys.argv", ["decisive", "small"])
    monkeypatch.setattr(hmda, "table_path", lambda t=hmda.table_path(): t)
    with pytest.raises(SystemExit, match="first"):
        decisive.main()
    runlog.save(decisive.run_id(setup.n_train), {"rows_check": "not reported"}, None)
    with pytest.raises(SystemExit, match="not reported. Nothing was sent"):
        decisive.main()
    runlog.save(decisive.run_id(setup.n_train), {"rows_check": "fewer"}, None)
    monkeypatch.setattr("sys.argv", ["decisive", "small", "--rows-not-reported-ok"])
    with pytest.raises(SystemExit, match="fewer. Nothing was sent"):
        decisive.main()
    assert Fake.fits == 0


def test_preflight_refuses_when_both_runs_do_not_fit(setup, monkeypatch):
    assert decisive.preflight([7_000_000, 1_000_000], 41) == [1000, 1000]
    monkeypatch.setattr(api, "usage_numbers", lambda: usage(left=1500))
    with pytest.raises(SystemExit, match="do not fit"):
        decisive.preflight([7_000_000, 1_000_000], 41)
    with pytest.raises(SystemExit, match="drop rows"):
        decisive.preflight([11_000_000], 41)


def test_comparison_puts_both_models_on_the_same_rows(setup, monkeypatch):
    server_says(monkeypatch, {"status": "completed"})
    monkeypatch.setattr(Fake, "_last_meta", {})
    monkeypatch.setattr(lgbm, "HMDA_MAX_TREES", {"denial": 20, "rate": 20})
    monkeypatch.setattr(decisive, "TINY", 500)
    lgbm.run_hmda(hmda.table_path(), "denial", [500, 1000, config.FULL], [0], memory_gb=0.5)
    for n in (config.FULL, 1000, 500):
        decisive.run(setup, n, 1000)
    decisive.export()
    monkeypatch.setattr(config, "DATA", config.DATA / "gone")  # the comparison needs only results/
    c = decisive.compare(reps=20).set_index(["rows", "metric", "model", "quantity"]).value
    run = json.loads((config.RESULTS / "runs" / f"{decisive.run_id(1000)}.json").read_text())
    assert c["small_lender", "ap", "tabpfn-v4", "1M"] == pytest.approx(run["metrics"]["small_lender"]["ap"], abs=1e-5)
    light = json.loads((config.RESULTS / "runs" / f"{lgbm.hmda_rid('denial', 1000, 0)}.json").read_text())
    assert c["all", "ap", "lightgbm", "1M"] == pytest.approx(light["metrics"]["ap"], abs=1e-5)
    assert c["all", "ap", "tabpfn-v4", "gain"] == pytest.approx(0, abs=1e-9)  # the fake ignores its training rows
    assert run["n_train"] == 1000 and run["n_test"] == 200 and run["tokens_charged"] == 0


def test_seeds_compares_each_seed_on_the_same_rows(setup, monkeypatch):
    server_says(monkeypatch, {"status": "completed"})
    monkeypatch.setattr(Fake, "_last_meta", {})
    monkeypatch.setattr(lgbm, "HMDA_MAX_TREES", {"denial": 20, "rate": 20})
    monkeypatch.setattr(decisive, "TINY", 500)
    lgbm.run_hmda(hmda.table_path(), "denial", [500, 1000, config.FULL], [0, 1, 2], memory_gb=0.5)
    for seed in (0, 1):
        monkeypatch.setattr(decisive, "SEED", seed)
        for n in (config.FULL, 1000):
            decisive.run(setup, n, 1000)
    monkeypatch.setattr(decisive, "SEED", 0)
    decisive.export()
    monkeypatch.setattr(config, "DATA", config.DATA / "gone")  # needs only results/
    d = decisive.seeds(reps=20).set_index(["rows", "model", "seed", "quantity"]).value
    runs = {k: json.loads((config.RESULTS / "runs" / f"{runlog.run_id('hmda_denial', 'denial', 'tabpfn-v4', 1000, k)}.json").read_text())
            for k in (0, 1)}  # fmt: skip
    assert d["small_lender", "tabpfn-v4", "1", "1M"] == pytest.approx(runs[1]["metrics"]["small_lender"]["ap"], abs=1e-5)
    assert d["all", "tabpfn-v4", "1 minus 0", "1M"] == pytest.approx(runs[1]["metrics"]["ap"] - runs[0]["metrics"]["ap"], abs=1e-5)
    light = json.loads((config.RESULTS / "runs" / f"{lgbm.hmda_rid('denial', setup.n_train, 2)}.json").read_text())
    assert d["all", "lightgbm", "2", "full"] == pytest.approx(light["metrics"]["ap"], abs=1e-5)
    assert d["all", "tabpfn-v4 minus lightgbm", "1", "1M against full"] == pytest.approx(
        d["all", "tabpfn-v4", "1", "1M"] - d["all", "lightgbm", "1", "full"])


def test_both_runs_full_then_small_and_goes_on_without_a_row_count(setup, monkeypatch):
    server_says(monkeypatch, {"status": "completed"})
    monkeypatch.setattr(Fake, "_last_meta", {})
    monkeypatch.setattr(decisive, "BROKEN_AP", 0.0)
    decisive.both(setup)
    assert Fake.fits == Fake.predicts == 2 and all(runlog.exists(decisive.run_id(n)) for n in (setup.n_train, 1000))
    decisive.both(setup)  # a rerun finds both done
    assert Fake.fits == 2


@pytest.mark.parametrize("ap_floor, reply", [(1.0, {}), (0.0, {"rows_used": 500})])
def test_both_stops_before_the_second_payment(setup, monkeypatch, ap_floor, reply):
    server_says(monkeypatch, {"status": "completed"} | reply)
    monkeypatch.setattr(Fake, "_last_meta", {})
    monkeypatch.setattr(decisive, "BROKEN_AP", ap_floor)
    with pytest.raises((SystemExit, decisive.FewerRows), match="STOP"):
        decisive.both(setup)
    assert Fake.predicts <= 1 and not runlog.exists(decisive.run_id(1000))


def test_rerun_after_a_crash_does_not_pay_or_count_the_first_run_twice(setup, monkeypatch):
    server_says(monkeypatch, {"status": "completed"})
    monkeypatch.setattr(Fake, "_last_meta", {})
    monkeypatch.setattr(decisive, "BROKEN_AP", 0.0)
    Fake.crash_on_wait = 1
    with pytest.raises(ConnectionError):
        decisive.both(setup)
    assert decisive.still_to_pay([setup.n_train, 1000]) == [1000]
    monkeypatch.setattr(api, "usage_numbers", lambda: usage(left=1500))  # room for one run, not two
    decisive.both(setup)
    assert Fake.predicts == 2 and Fake.fits == 2
