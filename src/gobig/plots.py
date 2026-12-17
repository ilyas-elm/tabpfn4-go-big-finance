"""The main plot, from results/runs.csv and results/hmda_tabpfn_vs_lightgbm.csv. No data, no token."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

from . import config

SURFACE, INK, SOFT, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
COLOR = {"tabpfn-v4": "#257de0", "lightgbm": "#f47230"}
NAME = {"tabpfn-v4": "TabPFN-4", "lightgbm": "LightGBM"}
PANELS = (("all", "ap", "All applicants"), ("small_lender", "small_lender.ap", "Applicants at small lenders"))


def curves() -> pd.DataFrame:
    """Seed-0 AP on the 100k test rows per model, size and panel, with LightGBM's range over seeds."""
    r = pd.read_csv(config.RESULTS / "runs.csv", low_memory=False)
    r = r[(r.dataset == "hmda_denial") & (r.n_test == config.HMDA_TEST_ROWS["denial"])]
    rows = []
    for seg, col, _ in PANELS:
        for (model, n), g in r.groupby(["model", "n_train"]):
            v = g["metrics." + col]
            rows.append({"rows": seg, "model": model, "n_train": n, "ap": v[g.seed == 0].iloc[0], "lo": v.min(), "hi": v.max(),
                         "seeds": len(g)})  # fmt: skip
    return pd.DataFrame(rows)


def main_plot(path=None):
    c = curves()
    check = pd.read_csv(config.RESULTS / "hmda_100k_check.csv")
    check = check[check.seed == 0].set_index("rows")
    guess = (check.denied / check.test_rows).to_dict()
    full = int(c.n_train.max())

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.7), sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.75, bottom=0.175, wspace=0.07)
    for ax, (seg, _, title) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log")
        ax.set_xlim(8e4, 1.9e7)
        ax.set_ylim(0.55, 0.90)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.set_major_locator(FixedLocator([1e5, 3e5, 1e6, 3e6, full]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["100k", "300k", "1M", "3M", "7M"])
        ax.set_xlabel("Example decisions given to the model (training rows)")
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=24)
        ax.text(0, 1.025, f"Random guessing would score {guess[seg]:.2f}", transform=ax.transAxes, color=SOFT, fontsize=10.5)
        ax.axvline(1e6, color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=1)
        for model in ("lightgbm", "tabpfn-v4"):
            g = c[(c.rows == seg) & (c.model == model)].sort_values("n_train")
            if model == "lightgbm":
                ax.fill_between(g.n_train, g.lo, g.hi, color=COLOR[model], alpha=0.18, lw=0)
            ax.plot(g.n_train, g.ap, color=COLOR[model], lw=2, marker="o", ms=9, mec=SURFACE, mew=1.5, solid_capstyle="round",
                    zorder=3)  # fmt: skip
            up = model == "tabpfn-v4"
            last = g.iloc[-1]
            # The upper line's label sits above its end, the lower line's below, so close ends stay readable.
            ax.annotate(f"{NAME[model]}\n{last.ap:.3f}", (last.n_train, last.ap), xytext=(11, -5 if up else 5),
                        textcoords="offset points", va="bottom" if up else "top", fontsize=11, fontweight="bold", linespacing=1.2)  # fmt: skip
            one = g[g.n_train == 1_000_000].iloc[0]
            ax.annotate(f"{one.ap:.3f}", (1e6, one.ap), xytext=(-7 if up else 8, 9 if up else -16), textcoords="offset points",
                        ha="right" if up else "left", fontsize=11, bbox={"fc": SURFACE, "ec": "none", "pad": 1})  # fmt: skip
    note = {"fontsize": 10.5, "color": INK, "linespacing": 1.4, "bbox": {"fc": SURFACE, "ec": "none", "pad": 2}}
    v = c.set_index(["rows", "model", "n_train"]).ap
    axes[0].text(1.13e6, 0.558, "1M rows: the most the previous\nversion, TabPFN-3.5, accepts", color=SOFT, fontsize=10, linespacing=1.4)
    axes[0].text(9e4, 0.715, "Already strong with 1M rows.\nSeven times more rows add\na small, measurable gain.", va="top", **note)
    axes[1].text(9e4, 0.835, "With only 1M rows, TabPFN-4\nis already above LightGBM\nwith all 7M.", va="top", **note)
    axes[1].text(1.13e6, 0.835, f"More rows still help:\n{v['small_lender', 'tabpfn-v4', 10**6]:.3f} to "
                 f"{v['small_lender', 'tabpfn-v4', full]:.3f}", va="top", **note)  # fmt: skip
    fig.text(0.06, 0.945, "More example decisions make better predictions, most of all for small lenders", fontsize=17, fontweight="bold")
    fig.text(0.06, 0.895, "How well each model ranks US mortgage applications by their chance of being denied. "
             "Higher is better; 1.0 is perfect (average precision, AP).", fontsize=11.5, color=SOFT)  # fmt: skip
    fig.text(0.06, 0.028, "HMDA 2023, the same 100,000 test applications for every point. Small lender: fewer than 1,000 decided applications "
             "in 2023 (11,001 of the test applications).\nEvery line is one fit per size (seed 0). The orange band is LightGBM's range over "
             "three seeds; TabPFN-4 was run once per size. The vertical axis starts at 0.55.",
             fontsize=9.5, color=SOFT, linespacing=1.5)  # fmt: skip
    path = path or config.ROOT / "plots" / "hmda_denial_ap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(main_plot())
