"""Comparable-games explorer for studios/publishers (Tommy; lifecycle panel with Riadh).

The user describes a planned game (genre, platform, release year + month, expected review score)
and sees how similar past games actually sold: the full spread, not just an average.
The right panel shows where that console is in its lifecycle at the chosen release year.

Matching rule (placeholder): same genre + same platform, release month within ±1,
review score within ±8 if set. If fewer than MIN_MATCHES games match, the rule is relaxed
step by step and the panel says which rule was used.

TODO:
  - let the user pick which criteria must match
  - compare two plans side by side
  - regional breakdown of the comparables (NA vs EU vs JP)
"""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.ticker import FuncFormatter

from data.platforms import PLATFORMS
from views.base import BaseView, HoverTooltip

MIN_MATCHES = 15
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


class ComparableView(BaseView):
    title = "Plan a release (comparables)"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.plan = {"genre": "Action", "platform": "PS3", "year": 2011, "month": 11, "score": 80, "use_score": True}

    def build_controls(self, frame):
        self.v = {}

        def add(label, widget_fn, key):
            ttk.Label(frame, text=label).pack(side=tk.LEFT, padx=(8, 2))
            w = widget_fn()
            w.pack(side=tk.LEFT)
            return w

        self.v["genre"] = tk.StringVar(value=self.plan["genre"])
        add("Genre", lambda: ttk.Combobox(frame, textvariable=self.v["genre"], width=12, state="readonly",
                                          values=sorted(self.games["genre"].unique())), "genre")
        self.v["platform"] = tk.StringVar(value=self.plan["platform"])
        add("Platform", lambda: ttk.Combobox(frame, textvariable=self.v["platform"], width=6, state="readonly",
                                             values=list(PLATFORMS)), "platform")
        self.v["year"] = tk.IntVar(value=self.plan["year"])
        add("Year", lambda: ttk.Spinbox(frame, from_=2000, to=2020, textvariable=self.v["year"], width=6), "year")
        self.v["month"] = tk.StringVar(value=MONTHS[self.plan["month"] - 1])
        add("Month", lambda: ttk.Combobox(frame, textvariable=self.v["month"], width=5, state="readonly",
                                          values=MONTHS), "month")
        self.v["use_score"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Expected review score", variable=self.v["use_score"]).pack(side=tk.LEFT, padx=(10, 2))
        self.v["score"] = tk.IntVar(value=self.plan["score"])
        ttk.Spinbox(frame, from_=30, to=100, textvariable=self.v["score"], width=5).pack(side=tk.LEFT)
        ttk.Button(frame, text="Show comparables", command=self._apply).pack(side=tk.LEFT, padx=10)

    def _apply(self):
        try:
            self.plan = {"genre": self.v["genre"].get(), "platform": self.v["platform"].get(),
                         "year": int(self.v["year"].get()), "month": MONTHS.index(self.v["month"].get()) + 1,
                         "score": int(self.v["score"].get()), "use_score": self.v["use_score"].get()}
        except (ValueError, tk.TclError):
            return
        self.redraw()

    def find_comparables(self, df):
        p = self.plan
        maker = PLATFORMS[p["platform"]]["maker"]
        month_ok = df["month"].apply(lambda m: min(abs(m - p["month"]), 12 - abs(m - p["month"])) <= 1)
        score_ok = (df["critic_score"] - p["score"]).abs() <= 8 if p["use_score"] else True
        rules = [
            ("same genre + platform + month ±1" + (" + score ±8" if p["use_score"] else ""),
             (df["genre"] == p["genre"]) & (df["platform"] == p["platform"]) & month_ok & score_ok),
            ("same genre + platform" + (" + score ±8" if p["use_score"] else ""),
             (df["genre"] == p["genre"]) & (df["platform"] == p["platform"]) & score_ok),
            (f"same genre on any {maker} console",
             (df["genre"] == p["genre"]) & (df["maker"] == maker)),
            ("same genre, any console", df["genre"] == p["genre"]),
        ]
        for desc, mask in rules:
            m = df[mask]
            if len(m) >= MIN_MATCHES:
                return m, desc
        return df[rules[-1][1]], rules[-1][0]

    def plot(self, fig, df):
        p = self.plan
        gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[1, 1.3])
        ax, stats_ax, life_ax = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        comps, rule = self.find_comparables(df)
        s = comps["sales"].clip(lower=0.01)

        # distribution: box + jittered dots, log scale
        rng = np.random.default_rng(0)
        y = rng.uniform(-.25, .25, len(s))
        ax.boxplot(s, vert=False, widths=.7, showfliers=False, positions=[0],
                   medianprops=dict(color="#A32D2D", lw=2), boxprops=dict(color="#555"))
        sc = ax.scatter(s, y, s=18, alpha=.6, color="#185FA5", lw=0)
        self.tooltip = HoverTooltip(fig, ax, sc, [f"{r['name']}\n{r['platform']} {int(r['year'])} · {r['sales']:.2f}M"
                                                  for _, r in comps.iterrows()])
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_yticks([])
        ax.set_xlabel(f"{self.state.region} sales of comparable games (millions, log scale)")
        ax.set_title(f"How {len(comps)} comparable games sold", loc="left", fontsize=11)
        ax.grid(axis="x", alpha=.25)

        # summary numbers
        stats_ax.axis("off")
        q10, q25, q50, q75, q90 = np.percentile(s, [10, 25, 50, 75, 90]) if len(s) else [np.nan] * 5
        lines = [
            ("Your plan", f"{p['genre']} · {p['platform']} · {MONTHS[p['month'] - 1]} {p['year']}"
             + (f" · score ~{p['score']}" if p["use_score"] else "")),
            ("Matched on", rule),
            ("Typical result (median)", f"{q50:.2f}M"),
            ("Middle half sold", f"{q25:.2f}M – {q75:.2f}M"),
            ("Worst 10% / best 10%", f"below {q10:.2f}M / above {q90:.2f}M"),
        ]
        for i, (k, v) in enumerate(lines):
            stats_ax.text(0, 1 - i * .22, k, fontsize=8, color="#666", va="top", transform=stats_ax.transAxes)
            stats_ax.text(0, .9 - i * .22, v, fontsize=10, va="top", transform=stats_ax.transAxes)

        # lifecycle context for the chosen platform
        meta = PLATFORMS[p["platform"]]
        if meta["launch"] is None:              # PC has no lifecycle
            life_ax.axis("off")
            life_ax.text(0, .5, f"{p['platform']} has no launch date,\nso there's no lifecycle to show.", fontsize=9)
            return
        g = df.groupby(["platform", "years_since_launch"])["sales"].agg(["mean", "count"]).reset_index()
        g = g[g["count"] >= 3]
        avg_all = g.groupby("years_since_launch")["mean"].median()
        life_ax.plot(avg_all.index, avg_all.values, "--", color="#999", label="All consoles (median)")
        mine = g[g["platform"] == p["platform"]]
        life_ax.plot(mine["years_since_launch"], mine["mean"], color="#185FA5", lw=2, marker="o", ms=3, label=p["platform"])
        ysl = p["year"] - meta["launch"]
        life_ax.axvline(ysl, color="#A32D2D", lw=1.5)
        life_ax.text(ysl, life_ax.get_ylim()[1], f" your release\n year {ysl} of ~{meta['life']}",
                     color="#A32D2D", fontsize=8, va="top")
        life_ax.set_xlabel("Years since console launch", fontsize=9)
        life_ax.set_ylabel("Avg sales / game (M)", fontsize=9)
        life_ax.set_title("Where the console is in its life", loc="left", fontsize=10)
        life_ax.legend(fontsize=7, frameon=False, loc="lower left")
        life_ax.tick_params(labelsize=8)
        life_ax.grid(alpha=.25)
