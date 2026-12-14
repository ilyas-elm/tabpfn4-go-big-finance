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
        self.score = score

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

    def auc(self, w: np.ndarray) -> float:
        """Chance that a random positive outranks a random negative; ties count half."""
        wo = w[self.order]
        pos = np.add.reduceat(wo * self._yo, np.r_[0, self.ends[:-1] + 1])
        neg = np.add.reduceat(wo * (1 - self._yo), np.r_[0, self.ends[:-1] + 1])
        neg_above = np.cumsum(neg) - neg
        return float(np.sum(pos * (neg.sum() - neg_above - neg + 0.5 * neg)) / (pos.sum() * neg.sum()))

    def alerts_to_catch(self, w: np.ndarray, target: float) -> float:
        """How many transfers must be reviewed, best first, to catch `target` of the positives."""
        tp, seen = self._cumulative(w)
        if tp[-1] == 0:
            return float("nan")
        need = target * tp[-1]
        b = int(np.searchsorted(tp, need - 1e-9 * tp[-1]))
        tp0, seen0 = (tp[b - 1], seen[b - 1]) if b else (0.0, 0.0)
        return float(seen0 + (seen[b] - seen0) * (need - tp0) / (tp[b] - tp0))


def case_stats(y, flag, *, window_rows: int, target: float = 0.9, budget: float = 0.001) -> dict:
    """Metrics for the positives a rule flags ("shortcut") and for the rest ("other").

    Each value is a function of (ranking, weights), so it works for a point estimate and inside
    the bootstrap. `ap_part` splits AP exactly: the two parts add up to the overall AP. `ap_alone`
    and the workload treat the other group's positives as if they were not in the test set.
    """
    pos, flag = np.asarray(y) == 1, np.asarray(flag, bool)
    out = {}
    for g, mask in {"shortcut": pos & flag, "other": pos & ~flag}.items():
        keep = np.where(pos & ~mask, 0.0, 1.0)
        out |= {
            f"{g}|ap_part": lambda r, w, m=mask: float((r.precision_at_rows(w) * w)[m].sum() / w[pos].sum()),
            f"{g}|ap_alone": lambda r, w, k=keep: r.ap(w * k),
            f"{g}|alerts_to_catch_{target:g}": lambda r, w, k=keep: r.alerts_to_catch(w * k, target),
            f"{g}|recall@{budget:g}": lambda r, w, m=mask: float(
                (r.reviewed(w, budget * window_rows) * w)[m].sum() / w[m].sum()),
        }  # fmt: skip
    return out


def evaluate(y, score, w, typology, *, window_rows: int, budgets, targets, shortcut=None) -> dict:
    """All SAML-D metrics for one run. Typologies are used here and nowhere else.

    With `shortcut` (one flag per row), the result also splits the cases into those the simulator
    shortcut flags and the rest, so a workload number is never shown without that split.
    """
    r, w, pos = Ranking(score, y), np.asarray(w, float), np.asarray(y) == 1
    out: dict = {"ap": r.ap(w)}
    if shortcut is not None:
        flag = np.asarray(shortcut, bool)
        out["by_case"] = {g: {"cases": int((pos & (flag if g == "shortcut" else ~flag)).sum())} for g in ("shortcut", "other")}
        for name, f in case_stats(y, flag, window_rows=window_rows).items():
            g, m = name.split("|")
            out["by_case"][g][m] = f(r, w)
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


# --- HMDA ---------------------------------------------------------------------


class Pred:
    """A regression model's predictions and the true values, shaped like Ranking for the bootstrap."""

    def __init__(self, pred: np.ndarray, y: np.ndarray) -> None:
        self.p, self.y = np.asarray(pred, float), np.asarray(y, float)
        self.err = np.abs(self.p - self.y)
        self._order = np.argsort(self.err, kind="stable")


def weighted_median(r: Pred, w: np.ndarray) -> float:
    c = np.cumsum(w[r._order])
    return float(r.err[r._order][np.searchsorted(c, 0.5 * c[-1])])


def denial_stats(shares) -> dict:
    """Every denial metric as a function of (Ranking, weights). Scores must be probabilities."""
    stats = {
        "ap": lambda r, w: r.ap(w),
        "auc": lambda r, w: r.auc(w),
        "brier": lambda r, w: float(np.sum(w * (r.score - r.y) ** 2) / w.sum()),
        "accuracy@0.5": lambda r, w: float(np.sum(w * ((r.score >= 0.5) == (r.y == 1))) / w.sum()),
        "reviews_to_catch_0.8": lambda r, w: r.alerts_to_catch(w, 0.8) / w.sum(),
    }
    for s in shares:
        stats[f"recall@{s:g}"] = lambda r, w, s=s: r.recall(w, s * w.sum())
        stats[f"precision@{s:g}"] = lambda r, w, s=s: float(
            (lambda share: (share * r.y * w).sum() / (share * w).sum())(r.reviewed(w, s * w.sum())))
    return stats


def rate_stats(bands) -> dict:
    """Every rate metric as a function of (Pred, weights), in basis points."""
    stats = {
        "rmse_bp": lambda r, w: float(np.sqrt(np.sum(w * r.err**2) / w.sum())),
        "mae_bp": lambda r, w: float(np.sum(w * r.err) / w.sum()),
        "median_error_bp": weighted_median,
    }
    for b in bands:
        stats[f"within_{b:g}bp"] = lambda r, w, b=b: float(np.sum(w * (r.err <= b)) / w.sum())
    return stats


def hmda_model(task: str, pred: np.ndarray, y: np.ndarray):
    return Ranking(pred, y) if task == "denial" else Pred(pred, y)


def evaluate_hmda(task: str, y, pred, segments: dict, *, shares, bands) -> dict:
    """All metrics on all rows, and again on each segment (small lenders, small counties)."""
    stats = denial_stats(shares) if task == "denial" else rate_stats(bands)
    m, w = hmda_model(task, pred, y), np.ones(len(y))
    out = {k: f(m, w) for k, f in stats.items()}
    for name, mask in segments.items():
        out[name] = {"rows": int(mask.sum())} | {k: f(m, w * mask) for k, f in stats.items()}
    return out
