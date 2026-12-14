"""Does any single feature give the label away?

Each feature is cut into bins (a blank is a bin of its own), the label's mean per bin is learned
on one random half of the training rows and scored on the other half. Any one-feature pattern
shows up this way, monotone or not, including a field that is blank mostly for one outcome.
Classification is scored by AP, regression by R^2.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config, hmda, metrics, samld


def bin_codes(x: pd.Series, fit: np.ndarray, bins: int = 200) -> np.ndarray:
    if isinstance(x.dtype, pd.CategoricalDtype):
        return x.cat.codes.to_numpy() + 1
    v = x.to_numpy(dtype=float)
    edges = np.unique(np.nanquantile(v[fit], np.linspace(0, 1, bins + 1)[1:-1]))
    return np.where(np.isnan(v), 0, np.searchsorted(edges, v, side="right") + 1)


def one_feature(x: pd.Series, y: np.ndarray, fit: np.ndarray, kind: str, prior: float = 200.0) -> float:
    code = bin_codes(x, fit)
    n = np.bincount(code[fit], minlength=code.max() + 1)
    s = np.bincount(code[fit], weights=y[fit], minlength=code.max() + 1)
    guess = ((s + prior * y[fit].mean()) / (n + prior))[code[~fit]]
    if kind == "classification":
        return metrics.Ranking(guess, y[~fit]).ap(np.ones(len(guess)))
    return 1 - np.mean((y[~fit] - guess) ** 2) / np.var(y[~fit])


def _table(x: pd.DataFrame, y: np.ndarray, kind: str) -> pd.DataFrame:
    fit = np.random.default_rng(0).random(len(y)) < 0.5
    score = pd.Series({c: one_feature(x[c], y, fit, kind) for c in x}).sort_values(ascending=False)
    out = score.rename("ap" if kind == "classification" else "r2").rename_axis("feature").reset_index()
    if kind == "classification":
        out["times_base_rate"] = (out.ap / y[~fit].mean()).round(2)
    out["blank_share"] = [float(x[c].isna().mean()) for c in out.feature]
    return out


def samld_main() -> pd.DataFrame:
    ds = samld.SamlD(config.DATA / "samld" / "features", columns="both_sides")
    x, y, _ = ds.load_train(3_000_000, 0)
    out = _table(x, y, "classification")
    out.round(5).to_csv(config.RESULTS / "samld_single_feature_ap.csv", index=False)
    return out


def hmda_main() -> pd.DataFrame:
    """Training rows only (3M per task), every feature each task uses."""
    tables = []
    for task in hmda.TASKS:
        ds = hmda.Hmda(hmda.table_path(), task)
        x, y, _ = ds.load_train(3_000_000, 0)
        kind = "classification" if task == "denial" else "regression"
        tables.append(_table(x, y, kind).assign(task=task))
        del x
    out = pd.concat(tables)
    out.round(5).to_csv(config.RESULTS / "hmda_single_feature.csv", index=False)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "samld"
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    print({"samld": samld_main, "hmda": hmda_main}[which]().to_string(index=False))
