"""One JSON file per run, and one CSV built from them all.

Separate files mean runs from different machines never overwrite each other. API runs also keep
their test predictions, so metrics and intervals rebuild without paying for the run again.
LightGBM scores are not kept here: `make lightgbm` recreates them, and data/scores caches them.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def where() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    return f"{platform.system()}-{platform.machine()}"


def run_id(dataset: str, task: str, model: str, n_train: int, seed: int, tag: str = "") -> str:
    return f"{dataset}-{task}-{model}-n{n_train}-s{seed}" + (f"-{tag}" if tag else "")


def exists(rid: str) -> bool:
    return (config.RESULTS / "runs" / f"{rid}.json").exists()


def stamp() -> dict:
    """When and where a run finished."""
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    return {"finished_utc": now, "where": where(), "cpus": os.cpu_count()}


def save(rid: str, record: dict, scores: np.ndarray | None) -> None:
    """`scores` is None for runs that can be repeated for free."""
    runs = config.RESULTS / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    if scores is not None:
        save_scores(rid, scores)
    (runs / f"{rid}.json").write_text(json.dumps({"run_id": rid} | record, indent=1) + "\n")


def save_scores(rid: str, scores: np.ndarray) -> None:
    preds = config.RESULTS / "predictions"
    preds.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"score": np.asarray(scores, dtype=np.float32)}).to_parquet(
        preds / f"{rid}.parquet", compression="zstd", compression_level=15, index=False,
        use_dictionary=False, use_byte_stream_split=True,
    )  # fmt: skip


def load_scores(rid: str) -> np.ndarray:
    return pd.read_parquet(config.RESULTS / "predictions" / f"{rid}.parquet").score.to_numpy()


def table(results: Path | None = None) -> pd.DataFrame:
    """Collect every run into results/runs.csv, one column per logged value."""
    results = results or config.RESULTS
    rows = [json.loads(p.read_text()) for p in sorted((results / "runs").glob("*.json"))]
    df = pd.json_normalize(rows, sep=".")
    if len(df):
        df = df.sort_values(["dataset", "period", "task", "model", "feature_set", "n_train", "seed"])
        df.to_csv(results / "runs.csv", index=False)
    return df
