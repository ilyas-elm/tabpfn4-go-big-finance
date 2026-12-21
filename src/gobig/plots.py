"""The README plots, from the CSV files in results/. No data, no token."""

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
    fig.subplots_adjust(left=0.06, right=0.985, top=0.75, bottom=0.2, wspace=0.07)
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
        tuned = c[(c.rows == seg) & (c.model == "lightgbm-tuned")].sort_values("n_train")
        ax.plot(tuned.n_train, tuned.ap, color=COLOR["lightgbm"], lw=1.6, dashes=(3, 2), marker="o", ms=6, mfc=SURFACE,
                mec=COLOR["lightgbm"], mew=1.4, zorder=4)  # fmt: skip
        ax.axvline(config.TABPFN35_MAX_ROWS, color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=1)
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
    axes[0].text(1.13e6, 0.558, "TabPFN-3.5 takes at most 1M rows.\nRight of this line: TabPFN-4 only.", color=SOFT, fontsize=10, linespacing=1.4)
    axes[0].text(9e4, 0.715, "Already strong with 1M rows.\nSeven times more rows add\na small, measurable gain.", va="top", **note)
    axes[1].text(9e4, 0.835, "With only 1M rows, TabPFN-4\nis already above LightGBM\nwith all 7M, tuned or not.", va="top", **note)
    axes[1].text(1.13e6, 0.835, f"More rows still help:\n{v['small_lender', 'tabpfn-v4', 10**6]:.3f} to "
                 f"{v['small_lender', 'tabpfn-v4', full]:.3f}", va="top", **note)  # fmt: skip
    fig.text(0.06, 0.945, "More example decisions make better predictions, most of all for small lenders", fontsize=17, fontweight="bold")
    fig.text(0.06, 0.895, "How well each model ranks US mortgage applications by their chance of being denied. "
             "Higher is better; 1.0 is perfect (average precision, AP).", fontsize=11.5, color=SOFT)  # fmt: skip
    fig.text(0.06, 0.028, "HMDA 2023, the same 100,000 test applications for every point. Small lender: fewer than 1,000 decided applications "
             "in 2023 (11,001 of the test applications).\nEvery line is one fit per size (seed 0). The orange band is LightGBM's range over "
             "three seeds. TabPFN-4 was run twice at 1M and 7M rows (the runs differed by less than 0.01),\nonce at 100k. Dashed: LightGBM tuned on separate "
             "applications, almost on top of its first settings. The vertical axis starts at 0.55.",
             fontsize=9.5, color=SOFT, linespacing=1.5)  # fmt: skip
    path = path or config.ROOT / "plots" / "hmda_denial_ap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path


VIEWS = (("both_sides", "Both accounts"), ("sender_view", "Sending bank"), ("transaction", "Transfer only"))


def samld_plot(path=None):
    """LightGBM on SAML-D: AP by training rows for three views of the same transfers."""
    c = pd.read_csv(config.RESULTS / "samld_curve.csv")
    c = c[c.model == "lightgbm"]
    full = int(c.n_train.max())
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, ax = plt.subplots(figsize=(10.4, 6.3), facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.665, top=0.80, bottom=0.19)
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    ax.set_xlim(8e4, full * 1.12)
    ax.set_ylim(0, 1.06)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6)
    ax.xaxis.set_major_locator(FixedLocator([1e5, 3e5, 1e6, 3e6, full]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["100k", "300k", "1M", "3M", "7.9M"])
    ax.set_xlabel("Example transfers given to the model (training rows)")
    v = {}
    for name, label in VIEWS:
        g = c[c.feature_set == name].sort_values("n_train")
        v[name] = g.set_index("n_train").window_ap
        # LightGBM keeps its colour from the main plot for the main view; the two others are context.
        color = COLOR["lightgbm"] if name == "sender_view" else "#8a8a8a"
        ax.fill_between(g.n_train, g.window_ap_min, g.window_ap_max, color=color, alpha=0.18, lw=0)
        ax.plot(g.n_train, g.window_ap, color=color, lw=2, marker="o", ms=9, mec=SURFACE, mew=1.5, zorder=3)
        note = {"both_sides": "Near perfect: a quirk of the simulator\ngives most cases away.",
                "sender_view": f"More rows help up to about 3M\n({v[name][10**6]:.2f} at 1M, {v[name][3 * 10**6]:.2f} at 3M),\nthen no measurable gain.",
                "transaction": "Too little to go on,\nhowever many rows."}[name]  # fmt: skip
        y = g.window_ap.iloc[-1]
        ax.annotate(f"{label}: {y:.2f}", (full, y), xytext=(20, 18 if name == "transaction" else 0), textcoords="offset points",
                    va="center", fontsize=11, fontweight="bold", annotation_clip=False)  # fmt: skip
        ax.annotate(note, (full, y), xytext=(20, 7 if name == "transaction" else -11), textcoords="offset points", va="top", fontsize=10.5, color=SOFT,
                    linespacing=1.4, annotation_clip=False)  # fmt: skip
    fig.text(0.07, 0.935, "What the model can see decides whether more rows help", fontsize=17, fontweight="bold")
    fig.text(0.07, 0.875, "How well LightGBM ranks bank transfers by their chance of being money laundering.\n"
             "Each line gives the model a different view. Higher is better; 1.0 is perfect (average precision, AP).", fontsize=11.5, color=SOFT, va="center", linespacing=1.4)  # fmt: skip
    fig.text(0.07, 0.03, "SAML-D, computer-generated data: 1,558,821 test transfers, 1,813 of them laundering. Lines are the mean of three "
             "seeds,\nbands their range. Random guessing would score 0.001.", fontsize=9.5, color=SOFT, linespacing=1.5)  # fmt: skip
    path = path or config.ROOT / "plots" / "samld_views_ap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path



def rate_plot(path=None):
    """HMDA interest rate: RMSE in basis points by training rows, both models, all loans and small lenders."""
    r = pd.read_csv(config.RESULTS / "runs.csv", low_memory=False)
    r = r[(r.dataset == "hmda_rate") & (r.n_test == config.HMDA_TEST_ROWS["rate"]) & r.model.isin(list(COLOR))]
    full = int(r.n_train.max())
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.6), sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.75, bottom=0.215, wspace=0.07)
    for ax, (col, title) in zip(axes, (("rmse_bp", "All loans"), ("small_lender.rmse_bp", "Loans from small lenders"))):
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log")
        ax.set_xlim(8e4, 1.6e7)
        ax.set_ylim(60, 115)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.set_major_locator(FixedLocator([1e5, 3e5, 1e6, 3e6, full]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["100k", "300k", "1M", "3M", "4.8M"])
        ax.set_xlabel("Example loans given to the model (training rows)")
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=12)
        ax.axvline(config.TABPFN35_MAX_ROWS, color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=1)
        for model in ("lightgbm", "tabpfn-v4"):
            g = r[r.model == model].groupby("n_train")["metrics." + col]
            seed0 = r[(r.model == model) & (r.seed == 0)].set_index("n_train")["metrics." + col].sort_index()
            if model == "lightgbm":
                ax.fill_between(g.min().index, g.min(), g.max(), color=COLOR[model], alpha=0.18, lw=0)
            ax.plot(seed0.index, seed0, color=COLOR[model], lw=2, marker="o", ms=9, mec=SURFACE, mew=1.5, zorder=3)
            low = model == "tabpfn-v4"
            ax.annotate(f"{NAME[model]}\n{seed0.iloc[-1]:.1f}", (seed0.index[-1], seed0.iloc[-1]), xytext=(11, -5 if low else 5),
                        textcoords="offset points", va="top" if low else "bottom", fontsize=11, fontweight="bold", linespacing=1.2)  # fmt: skip
    axes[0].text(1.13e6, 112, "TabPFN-3.5 takes at most 1M rows.\nRight of this line: TabPFN-4 only.", color=SOFT, fontsize=10, va="top",
                 linespacing=1.4)  # fmt: skip
    fig.text(0.06, 0.935, "More examples, smaller errors: most of all for loans from small lenders", fontsize=17, fontweight="bold")
    fig.text(0.06, 0.875, "How far each model's predicted interest rate is from the real one (RMSE, in basis points; 100 = 1 percentage point). "
             "Lower is better.", fontsize=11.5, color=SOFT)  # fmt: skip
    fig.text(0.06, 0.03, "HMDA 2023, loans that were made: the same 100,000 test loans for every point. Small lender: fewer than 1,000 decided "
             "applications in 2023.\nEvery line is one fit per size (seed 0). The orange band is LightGBM's range over three seeds; TabPFN-4 was "
             "run once per size.\nLightGBM was not tuned for this task. The vertical axis starts at 60.", fontsize=9.5, color=SOFT, linespacing=1.5)  # fmt: skip
    path = path or config.ROOT / "plots" / "hmda_rate_rmse.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path



def samld_tabpfn_plot(path=None):
    """SAML-D, the sending bank's view: AP by training rows for both models on the locked test set."""
    r = pd.read_csv(config.RESULTS / "runs.csv", low_memory=False)
    r = r[(r.dataset == "samld") & (r.feature_set == "sender_view") & (r.n_test == config.SAMLD_TEST_NEGATIVES + 1_813)
          & r.model.isin(list(COLOR))]  # fmt: skip
    full = int(r.n_train.max())
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    fig, ax = plt.subplots(figsize=(10.4, 6.5), facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.8, top=0.78, bottom=0.215)
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log")
    ax.set_xlim(8e4, full * 1.15)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6)
    ax.xaxis.set_major_locator(FixedLocator([1e5, 3e5, 1e6, 3e6, full]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["100k", "300k", "1M", "3M", "7.9M"])
    ax.set_xlabel("Example transfers given to the model (training rows)")
    ax.axvline(config.TABPFN35_MAX_ROWS, color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=1)
    ax.text(1.1e6, 0.07, "TabPFN-3.5 takes at most 1M rows.\nRight of this line: TabPFN-4 only.", color=SOFT, fontsize=10, linespacing=1.4)
    for model in ("lightgbm", "tabpfn-v4"):
        g = r[r.model == model].groupby("n_train")["metrics.ap"]
        seed0 = r[(r.model == model) & (r.seed == 0)].set_index("n_train")["metrics.ap"].sort_index()
        if seed0.empty:
            continue
        if model == "lightgbm":
            ax.fill_between(g.min().index, g.min(), g.max(), color=COLOR[model], alpha=0.18, lw=0)
        ax.plot(seed0.index, seed0, color=COLOR[model], lw=2, marker="o", ms=9, mec=SURFACE, mew=1.5, zorder=3)
        up = model == "tabpfn-v4" and seed0.iloc[-1] >= r[(r.model == "lightgbm") & (r.seed == 0) & (r.n_train == full)]["metrics.ap"].max()
        ax.annotate(f"{NAME[model]}\n{seed0.iloc[-1]:.3f}", (seed0.index[-1], seed0.iloc[-1]), xytext=(12, 4 if up else -4),
                    textcoords="offset points", va="bottom" if up else "top", fontsize=11, fontweight="bold", linespacing=1.2,
                    annotation_clip=False)  # fmt: skip
    fig.text(0.07, 0.935, "Money laundering: the big gain comes before 1 million rows", fontsize=17, fontweight="bold")
    fig.text(0.07, 0.865, "How well each model ranks bank transfers by their chance of being laundering, seeing only what the sending\n"
             "bank sees. Higher is better; 1.0 is perfect (average precision, AP).", fontsize=11.5, color=SOFT, va="center", linespacing=1.4)  # fmt: skip
    fig.text(0.07, 0.03, "SAML-D, computer-generated data. The same test set for every point: all 1,813 laundering transfers from 1 July to "
             "23 August 2023\nand 120,000 of the other transfers, weighted to stand for all 1,557,008. Every line is one fit per size "
             "(seed 0). The orange band\nis LightGBM's range over three seeds; TabPFN-4 was run once per size. Random guessing would score "
             "0.001.", fontsize=9.5, color=SOFT, linespacing=1.5)  # fmt: skip
    path = path or config.ROOT / "plots" / "samld_tabpfn_ap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, metadata={"Software": None})
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(main_plot())
    print(samld_plot())
    print(rate_plot())
    print(samld_tabpfn_plot())
