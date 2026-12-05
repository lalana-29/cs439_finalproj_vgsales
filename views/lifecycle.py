"""Console lifecycle view (Riadh).

One line per console. Toggle between:
  - calendar time  (x = release year)        -> see generations overlap and hand off
  - aligned        (x = years since launch)  -> compare lifecycle shapes directly
Switching animates the lines sliding between the two layouts.

Hollow circles mark when each console's successor launched.

TODO:
  - dots for each console's top games on hover
  - brush a years-since-launch range to filter the other tabs
  - "front-loaded vs long-tail" metric to sort/color consoles
"""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.ticker import MaxNLocator

from data.platforms import MAKER_COLORS, PLATFORMS
from views.base import BaseView, HoverTooltip


class LifecycleView(BaseView):
    title = "Console lifecycle"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.t = 0.0                 # 0 = calendar layout, 1 = aligned layout
        self.metric = "per_game"     # or "total"
        self._anim = None

    # ---------- controls ----------
    def build_controls(self, frame):
        self.mode_btn = ttk.Button(frame, text="Align by launch year ▶", command=self.toggle_mode)
        self.mode_btn.pack(side=tk.LEFT, padx=4)
        ttk.Label(frame, text="Show:").pack(side=tk.LEFT, padx=(16, 4))
        self.metric_var = tk.StringVar(value=self.metric)
        for val, txt in [("per_game", "Avg sales per game"), ("total", "Total sales")]:
            ttk.Radiobutton(frame, text=txt, value=val, variable=self.metric_var,
                            command=self._metric_changed).pack(side=tk.LEFT)
        self._frame = frame

    def _metric_changed(self):
        self.metric = self.metric_var.get()
        self.redraw()

    def toggle_mode(self):
        target = 0.0 if self.t > 0.5 else 1.0
        self.mode_btn.config(text="Show calendar years ◀" if target == 1 else "Align by launch year ▶")
        self._animate(target)

    def _animate(self, target, steps=18, delay=30):
        if self._anim:
            self._frame.after_cancel(self._anim)
        start = self.t

        def step(i=1):
            k = i / steps
            k = k * k * (3 - 2 * k)                 # ease in/out
            self.t = start + (target - start) * k
            self.redraw()
            if i < steps:
                self._anim = self._frame.after(delay, step, i + 1)
        step()

    # ---------- drawing ----------
    def plot(self, fig, df):
        ax = fig.add_subplot(111)
        g = df.groupby(["platform", "year"])["sales"].agg(total="sum", per_game="mean", n="count").reset_index()
        g = g[g["n"] >= 3]                          # skip noisy years with very few games
        lines, labels = [], []
        for p, sub in g.groupby("platform"):
            meta = PLATFORMS[p]
            sub = sub.sort_values("year")
            x = sub["year"].to_numpy() - self.t * meta["launch"]
            y = sub[self.metric].to_numpy()
            (ln,) = ax.plot(x, y, color=MAKER_COLORS[meta["maker"]], lw=2, alpha=.75, marker="o", ms=3)
            lines.append(ln)
            labels.append(f"{p} (launched {meta['launch']})")
            ax.annotate(p, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                        color=MAKER_COLORS[meta["maker"]], va="center")
            succ = meta["successor"]
            if succ and succ in PLATFORMS:
                sy = PLATFORMS[succ]["launch"]
                hit = sub[sub["year"] == sy]
                if len(hit):
                    ax.plot(sy - self.t * meta["launch"], hit[self.metric].iloc[0], "o", ms=9,
                            mfc="none", mec=MAKER_COLORS[meta["maker"]], mew=1.5)

        ax.set_xlabel("Years since console launch" if self.t > 0.5 else "Release year")
        ax.set_ylabel(("Average" if self.metric == "per_game" else "Total") +
                      f" {self.state.region} sales per year (millions)")
        ax.set_title("Console lifecycles  ·  ○ = successor console launched", loc="left", fontsize=11)
        ax.grid(alpha=.25)
        for maker, c in MAKER_COLORS.items():
            ax.plot([], [], color=c, lw=2, label=maker)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, frameon=False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if lines:
            self.tooltip = HoverTooltip(fig, ax, lines, labels)
