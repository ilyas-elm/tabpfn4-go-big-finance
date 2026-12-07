"""Weighted ranking metrics and bootstrap intervals.

A test set may keep every positive and only a sample of negatives. Negatives then carry a
weight, so that sums over the sample estimate sums over the whole window: a precision, a
review budget or a number of alerts refers to the window, not to the enriched sample.
"""

from __future__ import annotations

import numpy as np


class Ranking:
    """One model's scores, sorted once, so metrics can be recomputed quickly under many weightings.

    Rows with equal scores form one block and are treated alike: row order never matters.
    """

    def __init__(self, score: np.ndarray, y: np.ndarray) -> None:
        score = np.asarray(score)
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last row of each tied block
        self.y = np.asarray(y, float)
        self._yo = self.y[self.order]

    def _cumulative(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positive weight and total weight down to the end of each block."""
        wo = w[self.order]
        return np.cumsum(wo * self._yo)[self.ends], np.cumsum(wo)[self.ends]

    def _block_precision(self, tp: np.ndarray, seen: np.ndarray) -> np.ndarray:
        return np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)

    def ap(self, w: np.ndarray) -> float:
        tp, seen = self._cumulative(w)
        if tp[-1] == 0:
            return float("nan")
        return float(np.sum(np.diff(tp, prepend=0.0) * self._block_precision(tp, seen)) / tp[-1])

    def precision_at_rows(self, w: np.ndarray) -> np.ndarray:
        """Precision among everything ranked at or above each row.

        AP is the average of this over the positives, so a change in AP splits exactly into
        the parts that come from different groups of positives.
        """
        per_block = self._block_precision(*self._cumulative(w))
        out = np.empty(len(self.y))
        out[self.order] = np.repeat(per_block, np.diff(self.ends, prepend=-1))
        return out

    def reviewed(self, w: np.ndarray, alerts: float) -> np.ndarray:
        """Share of each row that is reviewed when the `alerts` highest-ranked transfers are checked."""
        seen = np.cumsum(w[self.order])[self.ends]
        lo = np.r_[0.0, seen[:-1]]
        size = seen - lo
        share = np.clip(np.divide(alerts - lo, size, out=np.zeros_like(size), where=size > 0), 0, 1)
        out = np.empty(len(self.y))
        out[self.order] = np.repeat(share, np.diff(self.ends, prepend=-1))
        return out

    def recall(self, w: np.ndarray, alerts: float) -> float:
        return float((self.reviewed(w, alerts) * self.y * w).sum() / (self.y * w).sum())

    def alerts_to_catch(self, w: np.ndarray, target: float) -> float:
        """How many transfers must be reviewed, best first, to catch `target` of the positives."""
        tp, seen = self._cumulative(w)
        if tp[-1] == 0:
            return float("nan")
        need = target * tp[-1]
        b = int(np.searchsorted(tp, need - 1e-9 * tp[-1]))
        tp0, seen0 = (tp[b - 1], seen[b - 1]) if b else (0.0, 0.0)
        return float(seen0 + (seen[b] - seen0) * (need - tp0) / (tp[b] - tp0))


def evaluate(y, score, w, typology, *, window_rows: int, budgets, targets) -> dict:
    """All SAML-D metrics for one run. Typologies are used here and nowhere else."""
    r, w, pos = Ranking(score, y), np.asarray(w, float), np.asarray(y) == 1
    out: dict = {"ap": r.ap(w)}
    for t in targets:
        out[f"alerts_to_catch_{t:g}"] = r.alerts_to_catch(w, t)
    for b in budgets:
        share = r.reviewed(w, b * window_rows)
        out[f"recall@{b:g}"] = float(share[pos].mean())
        out[f"precision@{b:g}"] = float(share[pos].sum() / (share * w).sum())
        per = {str(t): float(share[pos & (typology == t)].mean()) for t in np.unique(typology[pos])}
        out[f"typology_recall_macro@{b:g}"] = float(np.mean(list(per.values())))
        out[f"typologies_mostly_caught@{b:g}"] = int(sum(v >= 0.5 for v in per.values()))
        out[f"typology_recall@{b:g}"] = per
    return out


def rows_that_matter(scores: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Rows ranked at or above the lowest positive by at least one model.

    The others cannot change AP, a recall target, or a review budget that ends above them.
    """
    return np.any([s >= s[y == 1].min() for s in scores], axis=0)


def bootstrap(stats, a: list[Ranking], b: list[Ranking], w, clusters, *, reps: int = 1000, seed: int = 0):
    """95% intervals for each statistic averaged over seeds, in a, in b, and for b minus a.

    `a` and `b` hold one Ranking per training seed, all scoring the same test rows.
    `stats` maps a name to a function of (ranking, weights). Each replicate redraws
    - the test set, by whole sending accounts (Poisson counts), because transfers of one
      account are not independent, with the same draw for every model; and
    - which seeds are averaged, so that luck in the training subset is part of the interval.
    With three seeds the second part is rough and tends to be too narrow.
    Returns the summary and the raw replicates, shaped (reps, 2, number of statistics).
    """
    _, idx = np.unique(clusters, return_inverse=True)
    k, rng, w = idx.max() + 1, np.random.default_rng(seed), np.asarray(w, float)
    names = list(stats)

    def values(models: list[Ranking], weights: np.ndarray) -> np.ndarray:
        return np.array([[stats[s](m, weights) for s in names] for m in models])

    draws = np.empty((reps, 2, len(names)))
    for i in range(reps):
        wi = w * rng.poisson(1.0, k)[idx]
        for j, models in enumerate((a, b)):
            draws[i, j] = values(models, wi)[rng.integers(0, len(models), len(models))].mean(axis=0)
    point = np.array([values(a, w).mean(axis=0), values(b, w).mean(axis=0)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    dlo, dhi = np.nanpercentile(draws[:, 1] - draws[:, 0], [2.5, 97.5], axis=0)
    summary = {
        s: {"a": point[0, i], "a_lo": lo[0, i], "a_hi": hi[0, i], "b": point[1, i], "b_lo": lo[1, i], "b_hi": hi[1, i],
            "diff": point[1, i] - point[0, i], "diff_lo": dlo[i], "diff_hi": dhi[i]}
        for i, s in enumerate(names)
    }  # fmt: skip
    return summary, draws
