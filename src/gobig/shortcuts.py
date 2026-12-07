"""Does any single feature give the label away? (Synthetic data often has such shortcuts.)

Uses training-period rows only. Each feature is cut into bins, the positive rate per bin
is learned on one random half and scored on the other, so any one-feature pattern shows up,
monotone or not.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, metrics, samld


def one_feature_ap(x: pd.Series, y: np.ndarray, fit: np.ndarray, bins: int = 200, prior: float = 200.0) -> float:
    if isinstance(x.dtype, pd.CategoricalDtype):
        code = x.cat.codes.to_numpy() + 1
    else:
        v = x.to_numpy()
        edges = np.unique(np.nanquantile(v[fit], np.linspace(0, 1, bins + 1)[1:-1]))
        code = np.where(np.isnan(v), 0, np.searchsorted(edges, v, side="right") + 1)
    n = np.bincount(code[fit], minlength=code.max() + 1)
    p = np.bincount(code[fit], weights=y[fit], minlength=code.max() + 1)
    rate = (p + prior * y[fit].mean()) / (n + prior)
    return metrics.average_precision(y[~fit], rate[code[~fit]])


def main(features: Path) -> pd.DataFrame:
    ds = samld.SamlD(features, columns="both_sides")
    x, y, _ = ds.load_train(3_000_000, 0)
    fit = np.random.default_rng(0).random(len(y)) < 0.5
    ap = pd.Series({c: one_feature_ap(x[c], y, fit) for c in x}, name="ap").sort_values(ascending=False)
    out = ap.rename_axis("feature").reset_index()
    out["times_base_rate"] = (out.ap / y[~fit].mean()).round(1)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out.round(5).to_csv(config.RESULTS / "samld_single_feature_ap.csv", index=False)
    print(f"rows {len(y):,}, positives {y.sum():,}, base rate {y[~fit].mean():.5f}")
    print(out.head(15).to_string(index=False))
    return out


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.DATA / "samld" / "features")
