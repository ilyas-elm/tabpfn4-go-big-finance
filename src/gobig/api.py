"""One TabPFN API run: quote it, fit, predict, and record where the time went.

The fit and the prediction are submitted as server-side jobs and their ids are saved at
once, so a notebook that dies can be rerun and picks up the same job instead of paying
for a second one. The token is read from the TABPFN_TOKEN environment variable or from
Kaggle/Colab secrets. It is never written anywhere.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Each model's own default ensemble size, set explicitly so that quotes match the runs.
ESTIMATORS = {"v4": 4, "v3.5": 8}
# Server limit on training rows x test rows in one request (docs, December 2026).
ROW_PAIRS = {"v4": 10_000_000_000_000, "v3.5": 250_000_000_000}


def load_token() -> None:
    """Put the token in the environment from notebook secrets if it is not there yet."""
    if os.environ.get("TABPFN_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
        return
    except ImportError:
        pass
    try:
        from google.colab import userdata

        os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
    except ImportError:
        raise SystemExit("Set TABPFN_TOKEN, or add it as a Kaggle/Colab secret.") from None


def shape_only(rows: int, cols: int) -> np.ndarray:
    """An array with the right shape and no memory, for quotes."""
    return np.broadcast_to(np.float32(0), (rows, cols))


def rows_per_request(version: str, n_train: int) -> int:
    """Most test rows one request accepts, given the training rows."""
    return min(1_000_000, ROW_PAIRS[version] // n_train)


def quote(version: str, n_train: int, n_test: int, n_cols: int) -> int:
    """Tokens this run would be charged, according to the server. Free; sends shapes only."""
    from tabpfn_client import estimate_cost

    per_request, total = rows_per_request(version, n_train), 0
    for start in range(0, n_test, per_request):
        rows = min(per_request, n_test - start)
        total += estimate_cost(
            shape_only(n_train, n_cols), shape_only(rows, n_cols), model_version=version, n_estimators=ESTIMATORS[version]
        ).estimated_cost
    return total


def usage() -> str:
    from tabpfn_client import get_api_usage

    return get_api_usage()


def _wait(poll, what: str):
    """Keep waiting through client-side timeouts: the server job carries on regardless."""
    while True:
        try:
            return poll()
        except TimeoutError:
            print(f"  still waiting for the {what} ...", flush=True)


def fit_predict(
    version: str,
    x: pd.DataFrame,
    y: np.ndarray,
    x_test: pd.DataFrame,
    *,
    task: str,
    seed: int,
    state: Path,
    max_tokens: int,
    fit_args: dict | None = None,
    model_args: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Scores for `x_test` (probability of class 1, or the predicted mean) and a run record."""
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor, __version__

    cls = TabPFNClassifier if task == "classification" else TabPFNRegressor
    cost = quote(version, len(x), len(x_test), x.shape[1])
    if cost > max_tokens:
        raise RuntimeError(f"quoted {cost:,} tokens, above the limit of {max_tokens:,} for this run; nothing was sent")
    times: dict[str, float | None] = {}
    state.parent.mkdir(parents=True, exist_ok=True)

    resumed = state.exists()
    if resumed:
        model = cls.load_model(state)
    else:
        model = cls.create_default_for_version(
            version, n_estimators=ESTIMATORS[version], random_state=seed, **(model_args or {})
        )
        t0 = time.perf_counter()
        model.submit_fit(x, y, **(fit_args or {}))  # returns once the data is uploaded and accepted
        times["upload_s"] = time.perf_counter() - t0
        model.save_model(state)
    t0 = time.perf_counter()
    _wait(model.wait_for_fit, "fit")
    times["fit_wait_s"] = time.perf_counter() - t0
    model.save_model(state)
    server_fit = model.get_timings().get("fit")

    # One request if the test set fits, otherwise several. Every request leaves its own files, so a
    # rerun reloads finished parts, waits for the part in flight, and never mixes parts up.
    t0, parts, server_predict, leftovers = time.perf_counter(), [], [], [state]
    per_request = rows_per_request(version, len(x))
    for i, start in enumerate(range(0, len(x_test), per_request)):
        pending, done = state.with_suffix(f".{i}.json"), state.with_suffix(f".{i}.npy")
        leftovers += [pending, done]
        if not done.exists():
            if pending.exists():
                model, resumed = cls.load_model(pending), True
            else:
                part = x_test.iloc[start : start + per_request]
                model.submit_predict(part, **({"output_type": "probas"} if task == "classification" else {}))
                model.save_model(pending)
            out = np.asarray(_wait(model.wait_for_predict, "prediction"))
            if task == "classification":
                out = out[:, list(model.classes_).index(1)]
            server_predict.append(model.get_timings().get("predict"))
            tmp = done.with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.rename(done)  # a half-written part must never look finished
        parts.append(np.load(done))
    times["predict_s"] = time.perf_counter() - t0
    out = np.concatenate(parts)
    if len(out) != len(x_test) or not np.isfinite(out).all():
        raise RuntimeError("the API returned missing or non-finite predictions")

    meta = getattr(model, "last_meta", None) or getattr(model, "_last_meta", {}) or {}
    settings = meta.get("tabpfn_config") or {}
    record = {
        "model_version": meta.get("billing_model_version", version),
        "client_version": __version__,
        "n_estimators": meta.get("n_estimators", ESTIMATORS[version]),
        "tokens_quoted": cost,
        # Wall-clock seconds seen from here. A resumed run did not see the whole job, so it says so.
        "time": times | {"resumed": resumed, "total_s": None if resumed else sum(v for v in times.values() if v)},
        "requests": len(parts),
        "server_time": {"fit": server_fit, "predict": server_predict},
        # Row subsampling the server says it applied. The client drops nulls, so None means "none set".
        # This is the server's own statement, not independent proof that every row was used.
        "server_subsample_samples": (settings.get("inference_config") or {}).get("SUBSAMPLE_SAMPLES"),
        "server_meta": {k: v for k, v in meta.items() if k != "classes"},
    }
    for f in leftovers:
        f.unlink(missing_ok=True)
    return out, record
