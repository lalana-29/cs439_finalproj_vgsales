"""Expected vs actual sales view (Alex: model; shared by both user groups).

Scatter: predicted sales (x) vs actual sales (y), log-log. Dashed line = sold exactly as predicted.
Above the line = beat expectations, below = missed.
Right: biggest surprises. Bottom: click a game to see how its prediction was built.

The model is fit ONCE on all games (per sales region) and cached, then the filters just pick
which games to show. So a game's prediction stays the same no matter what's filtered.
"""
import tkinter as tk
from tkinter import ttk

import numpy as np

from analysis.model import FACTORS, fit_expected_sales
from views.base import BaseView, HoverTooltip
from views.comparable import MONTHS

OVER, UNDER, NEUTRAL = "#1D9E75", "#D85A30", "#B4B2A9"
FACTOR_LABEL = {"critic_score": "Review score", "genre": "Genre", "platform": "Platform", "month": "Release month"}


class ExpectedView(BaseView):
    title = "Expected vs actual"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.group_by = "game"
        self.direction = "over"
        self.selected = None
        self._fit = None
        self._fits = {}              # sales region -> (fit, r2), filled the first time it's needed

    def build_controls(self, frame):
        ttk.Label(frame, text="Group by:").pack(side=tk.LEFT, padx=4)
        self.gb = tk.StringVar(value=self.group_by)
        for v in ["game", "publisher", "platform", "genre"]:
            ttk.Radiobutton(frame, text=v.capitalize(), value=v, variable=self.gb, command=self._set).pack(side=tk.LEFT)
        ttk.Label(frame, text="   Surprises:").pack(side=tk.LEFT)
        self.dir = tk.StringVar(value=self.direction)
        for v, t in [("over", "Sold more than expected"), ("under", "Sold less")]:
            ttk.Radiobutton(frame, text=t, value=v, variable=self.dir, command=self._set).pack(side=tk.LEFT)
        ttk.Label(frame, text="   Click a dot for its breakdown").pack(side=tk.LEFT)

    def _set(self):
        self.group_by, self.direction = self.gb.get(), self.dir.get()
        self.redraw()

    def on_click(self, event):
        if self._fit is None or self.group_by != "game" or event.inaxes is not getattr(self, "scatter_ax", None):
            return
        d = self._fit
        dist = (np.log(d["predicted"]) - np.log(max(event.xdata, 1e-3))) ** 2 + \
               (np.log(d["sales"]) - np.log(max(event.ydata, 1e-3))) ** 2
        self.selected = dist.idxmin()
        self.redraw()

    def full_fit(self):
        """Fit the model on ALL games for the current sales region, once, and reuse it."""
        region = self.state.region
        if region not in self._fits:
            all_games = self.games.assign(sales=self.games[self.state.sales_col])
            self._fits[region] = fit_expected_sales(all_games)
        return self._fits[region]

    def plot(self, fig, df):
        full, r2 = self.full_fit()
        fit = full[full.index.isin(df.index)]   # only the games that pass the filters
        self._fit = fit
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[2.2, 1])
        ax, side, bottom = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        self.scatter_ax = ax
        if fit.empty or fit["predicted"].isna().all():
            ax.text(.5, .5, "Not enough games with review scores", ha="center", transform=ax.transAxes)
            return

        if self.group_by == "game":
            pts = fit.assign(label=fit["name"] + " (" + fit["platform"] + ")")
        else:
            col = self.group_by
            pts = fit.groupby(col).agg(sales=("sales", "sum"), predicted=("predicted", "sum"),
                                              n=("sales", "size")).reset_index()
            pts = pts[pts["n"] >= 5]
            pts["label"] = pts[col] + " (" + pts["n"].astype(str) + " games)"

        if pts.empty:
            ax.text(.5, .5, f"No {self.group_by} has 5+ games with review scores\n"
                            "under these filters. Try widening them.",
                    ha="center", va="center", transform=ax.transAxes)
            side.axis("off")
            bottom.axis("off")
            return

        pts["ratio"] = np.log(pts["sales"] / pts["predicted"])
        colors = np.where(pts["ratio"] > .5, OVER, np.where(pts["ratio"] < -.5, UNDER, NEUTRAL))

        sc = ax.scatter(pts["predicted"], pts["sales"], s=14 if self.group_by == "game" else 60,
                        c=colors, alpha=.6, lw=0)
        self.tooltip = HoverTooltip(fig, ax, sc, [f"{l}\nexpected {p:.2f}M · actual {a:.2f}M"
                                                  for l, p, a in zip(pts["label"], pts["predicted"], pts["sales"])])
        lo, hi = min(pts["predicted"].min(), pts["sales"].min()), max(pts["predicted"].max(), pts["sales"].max())
        ax.plot([lo, hi], [lo, hi], "--", color="#666", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Predicted sales (M)"); ax.set_ylabel(f"Actual {self.state.region} sales (M)")
        coverage = df["critic_score"].notna().mean()
        ax.set_title(f"Expected vs actual  ·  model R² = {r2:.2f}  ·  {len(fit)} games with scores "
                     f"({coverage:.0%} of filtered games)", loc="left", fontsize=10)
        ax.text(.03, .95, "beat expectations", color=OVER, transform=ax.transAxes, fontsize=9, va="top")
        ax.text(.97, .05, "missed expectations", color=UNDER, transform=ax.transAxes, fontsize=9, ha="right")
        ax.grid(alpha=.2)

        # biggest surprises
        pts["diff"] = pts["sales"] - pts["predicted"]
        top = pts.sort_values("diff", ascending=(self.direction == "under")).head(10).iloc[::-1]
        side.barh(range(len(top)), top["diff"],
                  color=OVER if self.direction == "over" else UNDER)
        side.set_yticks(range(len(top)), [l[:28] for l in top["label"]], fontsize=8)
        side.set_xlabel("Actual − expected (M)", fontsize=9)
        side.set_title("Biggest surprises", loc="left", fontsize=10)
        side.tick_params(axis="x", labelsize=8)
        side.spines[["top", "right"]].set_visible(False)

        # breakdown for the selected game
        bottom.spines[["top", "right"]].set_visible(False)
        if self.group_by != "game":
            bottom.axis("off")
            bottom.text(0, .5, "Breakdown is per game. Switch 'Group by' to Game.", fontsize=10)
            return
        if self.selected is None or self.selected not in fit.index:
            self.selected = (fit["residual"].idxmax() if self.direction == "over" else fit["residual"].idxmin())
        g = fit.loc[self.selected]
        ax.scatter([g["predicted"]], [g["sales"]], s=160, facecolors="none", edgecolors="k", lw=1.5, zorder=5)
        # show contributions as multipliers on the baseline, e.g. "x1.4"
        names = ["Baseline"] + [FACTOR_LABEL[f] for f in FACTORS]
        vals = [np.exp(g["baseline_log"])] + [np.exp(g[f"contrib_{f}"]) for f in FACTORS]
        detail = ["", f"{int(g['critic_score'])}", g["genre"], g["platform"], MONTHS[int(g['month']) - 1]]
        cols = ["#888"] + [OVER if v >= 1 else UNDER for v in vals[1:]]
        bottom.barh(range(len(vals))[::-1], [np.log(v) if i else 0 for i, v in enumerate(vals)], color=cols)
        bottom.set_yticks(range(len(vals))[::-1], [f"{n} {d}".strip() for n, d in zip(names, detail)], fontsize=8)
        for i, v in enumerate(vals):
            txt = f"{v:.2f}M" if i == 0 else f"×{v:.2f}"
            bottom.text(0, len(vals) - 1 - i, f"  {txt}", va="center", fontsize=8)
        bottom.axvline(0, color="#666", lw=.8)
        bottom.set_xlabel("Effect on prediction (log scale: right = pushes sales up)", fontsize=8)
        bottom.tick_params(axis="x", labelsize=7)
        bottom.set_title(f"{g['name']} ({g['platform']}, {int(g['year'])}): model expected {g['predicted']:.2f}M, "
                         f"actually sold {g['sales']:.2f}M", loc="left", fontsize=10)