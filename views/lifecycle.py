"""Console lifecycle view (Riadh).

One line per console. Toggle between:
  - calendar time  (x = release year)        -> see generations overlap and hand off
  - aligned        (x = years since launch)  -> compare lifecycle shapes directly
Switching animates the lines sliding between the two layouts.

Hollow circles mark when each console's successor launched.
Hover a point: that console-year's sales and its top 3 games.
Click a line (or pick one in "Highlight") to bring one console forward; click it again to reset.

Data notes:
  - The dataset is only complete through 2015 (2016 is partial, 2017+ has a handful of rows),
    so years after DATA_LAST_FULL_YEAR are left out. Otherwise every recent console would look
    like it "died" in 2016.
  - Consoles still on sale when the data ends are labeled with "→" so nobody reads their
    drop-off as the end of their life.
  - PSP and PS Vita launched in Japan about a year before North America, so a few games are
    dated before the NA launch year. Those are counted in the launch year.

TODO:
  - brush a years-since-launch range to filter the other tabs
  - "front-loaded vs long-tail" metric to sort/color consoles
"""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.ticker import MaxNLocator

from data.platforms import MAKER_COLORS, PLATFORMS
from views.base import BaseView

DATA_LAST_FULL_YEAR = 2015
MIN_GAMES = 3            # skip console-years with fewer games: their averages are too noisy
FADED = "#c4c4c4"
ALL = "All consoles"


def still_on_sale(platform):
    """True if the console had no successor yet when the data ends."""
    succ = PLATFORMS[platform]["successor"]
    return succ is None or PLATFORMS[succ]["launch"] > DATA_LAST_FULL_YEAR


class LifecycleView(BaseView):
    title = "Console lifecycle"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.t = 0.0                 # 0 = calendar layout, 1 = aligned layout
        self.metric = "per_game"     # or "total"
        self.highlight = None        # platform code brought to the front, or None
        self._anim = None
        self._ax = None
        self._lines = {}

    # ---------- controls ----------
    def build_controls(self, frame):
        self.mode_btn = ttk.Button(frame, text="Align by launch year ▶", command=self.toggle_mode)
        self.mode_btn.pack(side=tk.LEFT, padx=4)
        ttk.Label(frame, text="Show:").pack(side=tk.LEFT, padx=(16, 4))
        self.metric_var = tk.StringVar(value=self.metric)
        for val, txt in [("per_game", "Avg sales per game"), ("total", "Total sales")]:
            ttk.Radiobutton(frame, text=txt, value=val, variable=self.metric_var,
                            command=self._metric_changed).pack(side=tk.LEFT)
        ttk.Label(frame, text="Highlight:").pack(side=tk.LEFT, padx=(16, 4))
        self.highlight_var = tk.StringVar(value=ALL)
        box = ttk.Combobox(frame, textvariable=self.highlight_var, values=[ALL] + list(PLATFORMS),
                           state="readonly", width=12)
        box.pack(side=tk.LEFT)
        box.bind("<<ComboboxSelected>>", lambda _: self._set_highlight(
            None if self.highlight_var.get() == ALL else self.highlight_var.get()))
        self._frame = frame

    def _metric_changed(self):
        self.metric = self.metric_var.get()
        self.redraw()

    def _set_highlight(self, platform):
        self.highlight = platform
        if hasattr(self, "highlight_var"):
            self.highlight_var.set(platform or ALL)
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

    def on_click(self, event):
        toolbar = getattr(event.canvas, "toolbar", None)
        if event.inaxes is not self._ax or (toolbar is not None and toolbar.mode):
            return                                  # ignore clicks used for zoom/pan
        hit = next((p for p, ln in self._lines.items() if ln.contains(event)[0]), None)
        self._set_highlight(None if hit == self.highlight else hit)

    # ---------- data ----------
    def yearly(self, df):
        """Sales per console per year, plus the top 3 games of each console-year."""
        d = df[df["year"] <= DATA_LAST_FULL_YEAR].copy()
        d["year"] = np.maximum(d["year"], d["launch"])
        g = (d.groupby(["platform", "year"])["sales"]
             .agg(total="sum", per_game="mean", n="count").reset_index())
        g = g[g["n"] >= MIN_GAMES]
        top = (d.sort_values("sales", ascending=False).groupby(["platform", "year"]).head(3)
               .groupby(["platform", "year"])["name"].apply(list))
        return g, top

    # ---------- drawing ----------
    def plot(self, fig, df):
        ax = fig.add_subplot(111)
        self._ax, self._lines = ax, {}
        g, top = self.yearly(df)
        metric_name = "Avg per game" if self.metric == "per_game" else "Total"
        pts, tips = [], []

        for p, sub in g.groupby("platform"):
            meta = PLATFORMS[p]
            sub = sub.sort_values("year")
            focus = self.highlight is None or self.highlight == p
            color = MAKER_COLORS[meta["maker"]] if focus else FADED
            x = sub["year"].to_numpy() - self.t * meta["launch"]
            y = sub[self.metric].to_numpy()
            (ln,) = ax.plot(x, y, color=color, marker="o", ms=3,
                            lw=3 if self.highlight == p else 2,
                            alpha=.85 if focus else .6, zorder=5 if self.highlight == p else 2)
            ln.set_pickradius(6)
            self._lines[p] = ln
            ax.annotate(p + (" →" if still_on_sale(p) else ""), (x[-1], y[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, va="center", color=color,
                        fontweight="bold" if self.highlight == p else "normal")

            succ = meta["successor"]
            if succ and succ in PLATFORMS:
                sy = PLATFORMS[succ]["launch"]
                hit = sub[sub["year"] == sy]
                if len(hit):
                    ax.plot(sy - self.t * meta["launch"], hit[self.metric].iloc[0], "o", ms=9,
                            mfc="none", mec=color, mew=1.5, zorder=6)

            for xi, yi, (_, r) in zip(x, y, sub.iterrows()):
                pts.append((xi, yi))
                names = top.get((p, r["year"]), [])
                tips.append(f"{p} · {r['year']}  (year {r['year'] - meta['launch']} of its life)\n"
                            f"{metric_name}: {yi:.2f}M  ({r['n']} games)\n"
                            "Top: " + ", ".join(names))

        ax.set_xlabel("Years since console launch (North America)" if self.t > 0.5 else "Release year")
        ax.set_ylabel(f"{metric_name} {self.state.region} sales per year (millions)")
        ax.set_title("Console lifecycles  ·  ○ = successor launched  ·  → = still on sale when data "
                     f"ends ({DATA_LAST_FULL_YEAR})  ·  click a line to highlight",
                     loc="left", fontsize=10)
        ax.grid(alpha=.25)
        for maker, c in MAKER_COLORS.items():
            ax.plot([], [], color=c, lw=2, label=maker)
        ax.legend(loc="upper right", ncol=3, frameon=False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if pts:
            self.tooltip = PointHover(fig, ax, pts, tips)


class PointHover:
    """Tooltip for the nearest data point under the mouse (within a few pixels).

    Lives here rather than in base.py so this tab doesn't depend on shared-file changes.
    Has a .cid like HoverTooltip, so app.py disconnects it the same way on redraw.
    """

    def __init__(self, fig, ax, points, texts, radius_px=8):
        self.fig, self.ax, self.texts, self.radius = fig, ax, texts, radius_px
        self.points = np.asarray(points, dtype=float)
        self.annot = ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                                 fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="#888", alpha=.95),
                                 zorder=100)
        self.annot.set_visible(False)
        self.cid = fig.canvas.mpl_connect("motion_notify_event", self._hover)

    def disconnect(self):
        self.fig.canvas.mpl_disconnect(self.cid)

    def _hover(self, event):
        if event.inaxes is self.ax:
            screen = self.ax.transData.transform(self.points)
            dist = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
            i = int(dist.argmin())
            if dist[i] <= self.radius:
                right_half = event.x > self.ax.bbox.x0 + self.ax.bbox.width / 2
                self.annot.xy = self.points[i]
                self.annot.set_text(self.texts[i])
                self.annot.set_position((-10, 10) if right_half else (10, 10))
                self.annot.set_ha("right" if right_half else "left")
                self.annot.set_visible(True)
                self.fig.canvas.draw_idle()
                return
        if self.annot.get_visible():
            self.annot.set_visible(False)
            self.fig.canvas.draw_idle()
