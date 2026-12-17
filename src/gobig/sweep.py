"""Every paid TabPFN run of the project, in the order of prices.PLAN, inside the API's daily and monthly token limits.

    python -m gobig.sweep check    free: what the server says is left, and the price of every run
    python -m gobig.sweep run      the runs: each day takes the first ones that fit, then waits for midnight UTC

`run` asks for the token once, does not show it, and keeps it in memory only. It starts every run as its own
process, so a crash loses neither the token nor a run: one that was already submitted is picked up without
paying again. Finished runs are skipped. It pauses, with nothing more sent, when

- the server reports a limit besides the daily and the monthly one;
- the server says it used fewer training rows than were sent;
- a run at 1M rows or more scores worse than LightGBM does with 100k rows;
- full size gains nothing measurable over 1M rows and its prediction took about as long;
- a run fails for any reason other than the network;
- LightGBM tuning (gobig.tune) is running: it loads full-size data, and the laptop has 8 GB.

After a pause it goes on once the file data/state/resume exists.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import api, checks, config, decisive, hmda, hmda_checks, lgbm, metrics, prices, runlog, samld

HEAD = {"hmda_denial": ("ap", 1), "hmda_rate": ("rmse_bp", -1), "samld": ("ap", 1)}  # metric, +1 if higher is better
SMALL = 1_000_000
SIMILAR_TIME = 1.5  # full-size prediction time over the 1M one; rows alone would make it 4.8 or more


def job_id(task: str, model: str, rows: int, seed: int) -> str:
    if task == "samld":
        return runlog.run_id("samld", "laundering", f"tabpfn-{model}", rows, seed, "sender_view")
    return runlog.run_id(task, task.removeprefix("hmda_"), f"tabpfn-{model}", rows, seed)


def jobs() -> list[dict]:
    out = [{"step": s, "task": t, "model": m, "rows": n or prices.FULL_ROWS[t], "seed": k} for s, t, m, n, k in prices.PLAN]
    return [j | {"rid": job_id(j["task"], j["model"], j["rows"], j["seed"])} for j in out]


# --- What is left ---------------------------------------------------------------


def limits(u: dict) -> dict[str, tuple[int, int, str]]:
    """Every limit in the server's usage reply: name -> (limit, used, when it resets). -1 means no limit."""
    names = {"daily": ("daily_token_limit", "daily_tokens_used", "daily_reset_time"),
             "monthly": ("monthly_token_limit", "monthly_tokens_used", "monthly_reset_time"),
             "current": ("usage_limit", "current_usage", "reset_time")}  # fmt: skip
    return {k: (int(u[a]), int(u.get(b) or 0), str(u.get(c))) for k, (a, b, c) in names.items() if u.get(a) is not None and int(u[a]) >= 0}


def other_caps(lim: dict) -> dict:
    """Limits besides the daily and the monthly one. The reply's 'current' limit is one of those two when it matches it."""
    known = [lim[k] for k in ("daily", "monthly") if k in lim]
    return {k: v for k, v in lim.items() if k not in ("daily", "monthly") and v not in known}


def left_today() -> int:
    """Tokens that can still be spent today: the smaller of what the daily and the monthly limit leave.

    Stops everything if the server reports a limit the plan does not know about."""
    lim = limits(api.usage_numbers())
    if other_caps(lim):
        raise SystemExit("STOP: the server reports a limit besides the daily and the monthly one: " + "; ".join(
            f"{k}: {used:,} of {cap:,} used, resets {reset}" for k, (cap, used, reset) in other_caps(lim).items()) + ". Nothing was sent.")  # fmt: skip
    if "daily" not in lim:
        raise SystemExit("STOP: the server reports no daily limit. Nothing was sent.")
    return min(cap - used for cap, used, _ in lim.values())


def columns(task: str) -> int:
    if task == "samld":
        f = json.loads((config.RESULTS / "runs" / f"{lgbm.rid_for('test', 1_000_000, 0, 'sender_view')}.json").read_text())
        return f["n_features"]
    return len(hmda.features(task.removeprefix("hmda_")))


def price(j: dict) -> int:
    return api.quote(j["model"], j["rows"], prices.TEST_ROWS[j["task"]], columns(j["task"]))


def check() -> None:
    u = api.usage_numbers()
    print("usage reply, every field:", json.dumps(u, default=str))
    print("limits reported by the server:")
    for k, (cap, used, reset) in limits(u).items():
        print(f"  {k}: {used:,} of {cap:,} tokens used, {cap - used:,} left, resets {reset}")
    quoted = [j | {"tokens": price(j)} for j in jobs() if not runlog.exists(j["rid"])]
    for j in quoted:
        print(f"  {j['tokens']:>9,}  {j['rid']}  ({j['step']})")
    print(f"  {sum(j['tokens'] for j in quoted):>9,}  all {len(quoted)} runs still to do", flush=True)



# --- One run --------------------------------------------------------------------


def load(j: dict):
    """(training features, target, test features, test labels and segments, scoring function) for one run."""
    if j["task"] == "samld":
        ds = samld.SamlD(config.DATA / "samld" / "features", columns="sender_view")
        win = ds.window_meta()
        at, w = samld.sample_test(win.y.to_numpy(), config.SAMLD_TEST_NEGATIVES)
        test, x_test = win.iloc[at].reset_index(drop=True), ds.load_window().iloc[at].reset_index(drop=True)
        window = ds.n_window

        def score(p):
            return metrics.evaluate(test.y.to_numpy(), p, w, test.typology.to_numpy(), window_rows=window, budgets=config.REVIEW_BUDGETS,
                                    targets=config.CATCH_TARGETS, shortcut=test.shortcut.to_numpy())  # fmt: skip
    else:
        ds = hmda.Hmda(hmda.table_path(), j["task"].removeprefix("hmda_"))
        meta = ds.eval_meta("test")
        at = hmda.sample_test(meta, config.HMDA_TEST_ROWS[ds.task])
        test, x_test = meta.iloc[at].reset_index(drop=True), ds.load_eval("test").iloc[at].reset_index(drop=True)

        def score(p):
            return lgbm.hmda_evaluate(j["task"].removeprefix("hmda_"), test, p)

    x, y, _ = ds.load_train(config.FULL if j["rows"] == prices.FULL_ROWS[j["task"]] else j["rows"], j["seed"])
    if len(x) != j["rows"]:
        raise RuntimeError(f"built {len(x):,} training rows, expected {j['rows']:,}")
    return x, y if j["task"] == "hmda_rate" else y.astype(int), x_test, test, score


def run(j: dict, quote: int) -> dict:
    rid, task = j["rid"], j["task"]
    print(f"\n=== {rid}  ({j['step']}, {quote:,} tokens)", flush=True)
    x, y, x_test, test, score = load(j)
    cats = [i for i, c in enumerate(x.columns) if isinstance(x[c].dtype, pd.CategoricalDtype)]

    def gate(model):
        print(f"fit accepted, job {getattr(model, 'model_id_', None)}", flush=True)
        if decisive.rows_verdict(rid, j["rows"]) == "fewer":
            raise decisive.FewerRows(f"STOP: the server reports fewer than the {j['rows']:,} training rows sent. Nothing was charged.")

    before = limits(api.usage_numbers())["daily"]
    with api.log_replies(decisive.log_path(rid)):
        p, rec = api.fit_predict(j["model"], x, y, x_test, task="regression" if task == "hmda_rate" else "classification",
                                 seed=j["seed"], max_tokens=quote, state=config.DATA / "state" / f"{rid}.json",
                                 model_args={"categorical_features_indices": cats}, before_predict=gate)  # fmt: skip
    after = limits(api.usage_numbers())["daily"]
    record = {
        "dataset": task, "period": "test" if task == "samld" else "2023", "task": rid.split("-")[1], "model": f"tabpfn-{j['model']}",
        "feature_set": "sender_view" if task == "samld" else "all", "n_train": len(x), "is_full": len(x) == prices.FULL_ROWS[task],
        "n_train_positives": None if task == "hmda_rate" else int(y.sum()), "n_features": x.shape[1], "seed": j["seed"],
        "n_test": len(p), "n_test_positives": None if task == "hmda_rate" else int(test.y.sum()), "metrics": score(p),
        "rows_check": decisive.rows_verdict(rid, j["rows"]),
        # Not known if the day changed during the run, or if it was paid for before a restart.
        "tokens_charged": after[1] - before[1] if after[2] == before[2] and not rec["time"]["resumed"] else None,
        "server_predict_id": predict_id(decisive.log_path(rid)), **runlog.stamp(), **rec,
    }  # fmt: skip
    runlog.save(rid, record, p)
    runlog.table()
    name = HEAD[task][0]
    small = record["metrics"].get("small_lender", {}).get(name)
    print(f"DONE {rid}: {name} {record['metrics'][name]:.4f}" + (f", small lenders {small:.4f}" if small else "")
          + f"; charged {record['tokens_charged']}; server prediction {predict_seconds(record):.0f} s; "
          f"training rows according to the server: {record['rows_check']}", flush=True)  # fmt: skip
    return record


def predict_id(log: Path) -> str | None:
    """The prediction job's id, from the logged server replies."""
    for line in reversed(log.read_text().splitlines() if log.exists() else []):
        reply = json.loads(line)["reply"]
        if isinstance(reply, dict) and reply.get("fitted_test_set_id"):
            return reply["fitted_test_set_id"]
    return None


def predict_seconds(record: dict) -> float:
    return float(sum((p or {}).get("predict_s") or 0 for p in record["server_time"]["predict"]))


# --- Reasons to stop ------------------------------------------------------------


def read(rid: str) -> dict:
    return json.loads((config.RESULTS / "runs" / f"{rid}.json").read_text())


def lightgbm_at_100k(task: str) -> float:
    rid = lgbm.rid_for("test", 100_000, 0, "sender_view") if task == "samld" else lgbm.hmda_rid(task.removeprefix("hmda_"), 100_000, 0)
    return read(rid)["metrics"][HEAD[task][0]]


def gain(task: str, seed: int, reps: int = 500) -> dict:
    """TabPFN-4's change from 1M rows to full size on the headline metric, with a 95% interval."""
    name = HEAD[task][0]
    if task == "samld":
        p = checks.Pair(config.DATA / "samld" / "features", "test", "sender_view", SMALL, "tabpfn-v4")
        stats = {name: lambda r, w: r.ap(w)}
    else:
        p = hmda_checks.Pair(task.removeprefix("hmda_"), "test", SMALL, "tabpfn-v4")
        stats = p.stats([name])
    p.a, p.b = p.a[seed : seed + 1], p.b[seed : seed + 1]
    return p.bootstrap(stats, reps)[0][name]


def reason_to_stop(j: dict, record: dict) -> str | None:
    task, (name, sign) = j["task"], HEAD[j["task"]]
    if j["rows"] >= SMALL and sign * (record["metrics"][name] - lightgbm_at_100k(task)) < 0:
        return f"{j['rid']} scores {record['metrics'][name]:.4f}, worse than LightGBM with 100k rows ({lightgbm_at_100k(task):.4f})"
    pair = [job_id(task, "v4", n, j["seed"]) for n in (SMALL, prices.FULL_ROWS[task])]
    if j["model"] != "v4" or j["rid"] not in pair or not all(map(runlog.exists, pair)):
        return None
    g, (small, full) = gain(task, j["seed"]), map(read, pair)
    ratio = predict_seconds(full) / max(predict_seconds(small), 1e-9)
    flat = g["diff_lo"] <= 0 <= g["diff_hi"]
    print(f"PAIR {task} seed {j['seed']}: {name} {g['a']:.4f} at 1M, {g['b']:.4f} at full size, change {g['diff']:+.4f} "
          f"({g['diff_lo']:+.4f} to {g['diff_hi']:+.4f}); prediction took {ratio:.1f} times as long", flush=True)  # fmt: skip
    if flat and ratio < SIMILAR_TIME:
        return f"{task}: no measurable change from 1M rows to full size, and similar server times ({ratio:.1f} times)"
    return None


# --- The queue ------------------------------------------------------------------

RAN, FULL_DAY, ALL_DONE, NETWORK = 0, 10, 20, 30  # exit codes of `next`; anything else is a reason to pause


def check_only() -> Path:
    return config.DATA / "state" / "check_only"


def tuning_running() -> bool:
    return subprocess.run(["pgrep", "-f", "gobig.tune"], capture_output=True).returncode == 0


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def next_run(last_day: str) -> int:
    """One step of the queue: the next run of the plan, if it fits in what is left today. No run skips ahead."""
    last_day = min(last_day, prices.LAST_RUN_DAY)
    todo = [j for j in jobs() if not runlog.exists(j["rid"])]
    if not todo or f"{utc_now():%Y-%m-%d}" > last_day:
        print("ALL RUNS DONE" if not todo else f"LAST DAY PASSED ({last_day}); not run: " + ", ".join(j["rid"] for j in todo), flush=True)
        return ALL_DONE
    if tuning_running():
        raise SystemExit("WAIT: LightGBM tuning is running. Nothing was sent.")
    left = left_today()
    # A prediction submitted before a restart is paid for: collect it first, whatever is left today.
    j = next((j for j in todo if decisive.already_charged(j["rid"])), None)
    if j is None:
        j = todo[0]
        if price(j) > left:
            print(f"TODAY IS FULL: {left:,} tokens left, next run costs {price(j):,}, {len(todo)} runs to go", flush=True)
            return FULL_DAY
    if why := reason_to_stop(j, run(j, price(j))):
        raise SystemExit(f"STOP: {why}. Nothing more was sent.")
    return RAN


def wait_until(ready, every: float = 30) -> None:
    """Short naps, so a laptop that slept in between does not shift the moment."""
    while not ready():
        time.sleep(every)


def hold(last_day: str) -> None:
    """Keep the token in this process and start one process per run."""
    def child(*step) -> int:
        return subprocess.run([sys.executable, "-m", "gobig.sweep", *step, "--last-day", last_day]).returncode

    resume = config.DATA / "state" / "resume"
    resume.parent.mkdir(parents=True, exist_ok=True)
    resume.unlink(missing_ok=True)
    code = child("check")
    while True:
        if code == RAN:
            code = child("next")
            continue
        if code == ALL_DONE:
            return
        if code == FULL_DAY:
            until = (utc_now() + dt.timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
            print(f"WAITING until {until:%Y-%m-%d %H:%M} UTC", flush=True)
            wait_until(lambda: utc_now() >= until)
        elif code == NETWORK:
            print("NETWORK PROBLEM: trying again in 2 minutes", flush=True)
            time.sleep(120)
        else:
            print(f"PAUSED (exit code {code}). Nothing more is sent until {resume} exists.", flush=True)
            wait_until(resume.exists)
            resume.unlink()
            print("RESUMED", flush=True)
        code = RAN


def main() -> None:
    import httpx

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "run", "next"])
    p.add_argument("--last-day", default="2026-12-22", help="no run starts after this UTC date")
    a = p.parse_args()
    api.load_token()
    if a.step == "run":
        return hold(a.last_day)
    try:
        if check_only().exists():  # while this file exists no run can start, whatever the limits say
            check()
            sys.exit("CHECK ONLY: nothing was sent.")
        if a.step == "check":
            check()
            left_today()  # a limit besides the daily and the monthly one is reported here, before anything else
            return None
        sys.exit(next_run(a.last_day))
    except (httpx.TransportError, ConnectionError, TimeoutError) as e:
        print(f"{type(e).__name__}: {e}", flush=True)
        sys.exit(NETWORK)


if __name__ == "__main__":
    main()
