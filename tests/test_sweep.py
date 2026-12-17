"""The queue of paid runs against a fake client: no network, no token, nothing charged."""

import types

import pytest

from gobig import api, config, decisive, hmda, lgbm, prices, runlog, sweep
from test_api import Fake, client  # noqa: F401
from test_decisive import server_says
from test_hmda import table  # noqa: F401

DAY = "2026-12-18 00:00:00 UTC"


MONTH = "2027-01-01 00:00:00 UTC"


def usage(used=0, monthly=None, monthly_used=4_832_168):
    u = {"daily_token_limit": 5_000_000, "daily_tokens_used": used, "daily_reset_time": DAY,
         "usage_limit": 5_000_000, "current_usage": used, "reset_time": DAY}  # fmt: skip
    return u | ({"monthly_token_limit": monthly, "monthly_tokens_used": monthly_used, "monthly_reset_time": MONTH} if monthly else {})


@pytest.fixture
def project(table, client, monkeypatch, tmp_path):  # noqa: F811
    (tmp_path / "hmda").symlink_to(table[0] / "hmda")
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "HMDA_TEST_ROWS", {"denial": 200, "rate": 150})
    full = {f"hmda_{t}": hmda.Hmda(hmda.table_path(), t, memory_gb=0.5).n_train for t in hmda.TASKS}
    monkeypatch.setattr(prices, "FULL_ROWS", prices.FULL_ROWS | full)
    monkeypatch.setattr(prices, "PLAN", [("2", "hmda_rate", "v4", 0, 0), ("2", "hmda_rate", "v4", 1000, 0), ("1", "hmda_denial", "v4", 100, 0)])
    monkeypatch.setattr(prices, "LAST_RUN_DAY", "2099-01-01")
    monkeypatch.setattr(sweep, "tuning_running", lambda: False)
    monkeypatch.setattr(api, "usage_numbers", usage)
    monkeypatch.setattr(sweep, "price", lambda j: 1000)
    monkeypatch.setattr(sweep, "SMALL", 1000)
    monkeypatch.setattr(sweep, "lightgbm_at_100k", lambda task: 0 if task == "hmda_denial" else 1e9)
    monkeypatch.setattr(Fake, "_last_meta", {})
    server_says(monkeypatch, {"status": "completed", "fitted_test_set_id": "job-7"})
    return full


def test_what_is_left_is_the_tighter_of_the_daily_and_monthly_limits(project, monkeypatch):
    assert sweep.left_today() == 5_000_000
    # What the server answered on 2026-12-17: the 'current' limit is the monthly one.
    real = usage(0, monthly=5_000_000) | {"current_usage": 4_832_168, "reset_time": MONTH}
    monkeypatch.setattr(api, "usage_numbers", lambda: real)
    assert sweep.other_caps(sweep.limits(real)) == {} and sweep.left_today() == 167_832
    monkeypatch.setattr(api, "usage_numbers", lambda: usage(4_000_000, monthly=40_000_000, monthly_used=0) | {"current_usage": 0, "usage_limit": 40_000_000, "reset_time": MONTH})
    assert sweep.left_today() == 1_000_000  # a raised monthly limit still leaves the daily one
    monkeypatch.setattr(api, "usage_numbers", lambda: usage() | {"monthly_token_limit": -1})  # -1 means no limit
    assert sweep.left_today() == 5_000_000


def test_a_limit_the_plan_does_not_know_stops_before_sending(project, monkeypatch):
    odd = usage(0, monthly=5_000_000) | {"usage_limit": 1_000_000, "current_usage": 0, "reset_time": "2026-12-25 00:00:00 UTC"}
    monkeypatch.setattr(api, "usage_numbers", lambda: odd)
    with pytest.raises(SystemExit, match="besides the daily and the monthly.*Nothing was sent"):
        sweep.next_run("2099-01-01")
    assert Fake.fits == 0


def test_no_run_starts_after_the_last_day(project, monkeypatch):
    monkeypatch.setattr(prices, "LAST_RUN_DAY", "2000-01-01")
    assert sweep.next_run("2099-01-01") == sweep.ALL_DONE and Fake.fits == 0


def test_queue_runs_the_plan_in_order_and_saves_what_is_needed(project, monkeypatch):
    monkeypatch.setattr(sweep, "SIMILAR_TIME", 0)
    ids = [j["rid"] for j in sweep.jobs()]
    for i in range(3):
        assert sweep.next_run("2099-01-01") == sweep.RAN
        assert [runlog.exists(r) for r in ids] == [k <= i for k in range(3)]
    assert sweep.next_run("2099-01-01") == sweep.ALL_DONE and Fake.predicts == 3
    r = sweep.read(ids[0])
    assert r["is_full"] and r["n_train"] == project["hmda_rate"] and r["n_test"] == 150 and r["tokens_charged"] == 0
    assert r["server_predict_id"] == "job-7" and r["rows_check"] == "not reported" and sweep.predict_seconds(r) == 2.0
    assert {"rmse_bp", "small_lender"} <= set(r["metrics"]) and len(runlog.load_scores(ids[0])) == 150


def test_a_run_that_does_not_fit_waits_and_nothing_skips_ahead(project, monkeypatch):
    monkeypatch.setattr(sweep, "price", lambda j: 4_000 if j["task"] == "hmda_rate" else 1000)
    monkeypatch.setattr(api, "usage_numbers", lambda: usage(5_000_000 - 1500))
    assert sweep.next_run("2099-01-01") == sweep.FULL_DAY and Fake.predicts == 0  # the cheap third run does not jump the queue
    monkeypatch.setattr(api, "usage_numbers", lambda: usage())
    assert sweep.next_run("2099-01-01") == sweep.RAN
    assert [runlog.exists(j["rid"]) for j in sweep.jobs()] == [True, False, False]
    assert sweep.next_run("2000-01-01") == sweep.ALL_DONE  # nothing starts after the last day


def test_no_paid_run_while_tuning_runs(project, monkeypatch):
    monkeypatch.setattr(sweep, "tuning_running", lambda: True)
    with pytest.raises(SystemExit, match="tuning is running. Nothing was sent"):
        sweep.next_run("2099-01-01")
    assert Fake.fits == 0


def test_flat_pair_with_similar_server_times_stops_the_queue(project):
    sweep.next_run("2099-01-01")
    with pytest.raises(SystemExit, match="no measurable change"):  # the fake ignores its training rows
        sweep.next_run("2099-01-01")


def test_a_bad_score_or_fewer_rows_stops_the_queue(project, monkeypatch):
    j = {"task": "hmda_rate", "model": "v4", "rows": 1_000_000, "seed": 0, "rid": "x"}
    monkeypatch.setattr(sweep, "lightgbm_at_100k", lambda task: 90.0)
    assert "worse than LightGBM" in sweep.reason_to_stop(j, {"metrics": {"rmse_bp": 95.0}})
    assert sweep.reason_to_stop(j | {"rows": 500}, {"metrics": {"rmse_bp": 95.0}}) is None
    server_says(monkeypatch, {"status": "completed", "rows_used": 3})
    with pytest.raises(decisive.FewerRows, match="Nothing was charged"):
        sweep.next_run("2099-01-01")
    assert Fake.predicts == 0


def test_a_crash_after_submitting_is_collected_without_a_second_charge(project, monkeypatch):
    monkeypatch.setattr(prices, "PLAN", prices.PLAN[2:])
    Fake.crash_on_wait = 1
    with pytest.raises(ConnectionError):
        sweep.next_run("2099-01-01")
    monkeypatch.setattr(api, "usage_numbers", lambda: usage(5_000_000))  # the day is full, but this one is paid for
    assert sweep.next_run("2099-01-01") == sweep.RAN and Fake.predicts == Fake.fits == 1
    assert sweep.read(sweep.jobs()[0]["rid"])["tokens_charged"] is None


def test_holder_goes_on_retries_and_pauses(project, monkeypatch):
    codes, calls, naps = iter([0, 0, sweep.NETWORK, sweep.FULL_DAY, 1, 0, sweep.ALL_DONE]), [], []
    monkeypatch.setattr(sweep.subprocess, "run", lambda cmd: calls.append(cmd[3]) or types.SimpleNamespace(returncode=next(codes)))
    monkeypatch.setattr(sweep, "wait_until", lambda ready: naps.append("wait") or (config.DATA / "state" / "resume").touch())
    monkeypatch.setattr(sweep.time, "sleep", lambda s: naps.append(s))
    sweep.hold("2099-01-01")
    assert calls == ["check"] + ["next"] * 6 and naps == ["wait", 120, "wait", "wait"][1:]


def test_every_planned_run_matches_a_lightgbm_run_and_the_locked_test_sets():
    for j in sweep.jobs():
        t = j["task"]
        light = lgbm.rid_for("test", j["rows"], j["seed"], "sender_view") if t == "samld" else lgbm.hmda_rid(t.removeprefix("hmda_"), j["rows"], j["seed"])
        assert runlog.exists(light) and sweep.read(light)["n_test"] == prices.TEST_ROWS[t], light
        assert sweep.read(light)["n_features"] == sweep.columns(t)


def test_check_only_never_starts_a_run(project, monkeypatch):
    monkeypatch.setattr("sys.argv", ["sweep", "next"])
    monkeypatch.setattr(api, "load_token", lambda: None)
    monkeypatch.setattr(sweep, "next_run", lambda day: pytest.fail("a run was started"))
    (config.DATA / "state").mkdir(exist_ok=True)
    sweep.check_only().touch()
    with pytest.raises(SystemExit, match="CHECK ONLY"):
        sweep.main()
    assert Fake.fits == 0
