"""Weighted ranking view for players (Austin).

Sliders set how much each criterion matters; the top-15 list re-ranks live.
Each bar is split into how much each criterion contributed to the game's score,
so the user can see WHY a game ranks where it does.

TODO:
  - "hidden gems" should use the expected-vs-actual model residual instead of the simple rule below
  - platform library comparison (pick 2-3 consoles, compare on the user's weights)
  - click a bar -> select that game in the similarity map
"""
import tkinter as tk
from tkinter import ttk

import numpy as np

from views.base import BaseView, HoverTooltip, normalize

CRITERIA = {"reviews": "#1D9E75", "popularity": "#378ADD", "recency": "#BA7517", "genre match": "#7F77DD"}


class RankingView(BaseView):
    title = "Find a game (ranking)"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.weights = {"reviews": 5, "popularity": 3, "recency": 2, "genre match": 4}
        self.favorite_genres = {"Role-Playing", "Platform"}
        self.hidden_gems = False

    def build_controls(self, frame):
        self.vars = {}
        for name in CRITERIA:
            box = ttk.Frame(frame)
            box.pack(side=tk.LEFT, padx=6)
            ttk.Label(box, text=name.capitalize()).pack()
            v = tk.IntVar(value=self.weights[name])
            ttk.Scale(box, from_=0, to=10, variable=v, length=110,
                      command=lambda _=None, n=name, var=v: self._set_weight(n, var)).pack()
            self.vars[name] = v
        box = ttk.Frame(frame)
        box.pack(side=tk.LEFT, padx=10)
        ttk.Label(box, text="Favorite genres").pack()
        self.genre_list = tk.Listbox(box, selectmode=tk.MULTIPLE, height=3, exportselection=False, width=16)
        for i, g in enumerate(sorted(self.games["genre"].unique())):
            self.genre_list.insert(tk.END, g)
            if g in self.favorite_genres:
                self.genre_list.selection_set(i)
        self.genre_list.bind("<<ListboxSelect>>", self._set_genres)
        self.genre_list.pack()
        self.gem_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text="Hidden gems only", variable=self.gem_var,
                        command=self._set_gems).pack(side=tk.LEFT, padx=10)

    def _set_weight(self, name, var):
        val = round(var.get())
        if val != self.weights[name]:
            self.weights[name] = val
            self.redraw()

    def _set_genres(self, _):
        self.favorite_genres = {self.genre_list.get(i) for i in self.genre_list.curselection()}
        self.redraw()

    def _set_gems(self):
        self.hidden_gems = self.gem_var.get()
        self.redraw()

    def score(self, df):
        d = df[df["critic_score"].notna()].copy()   # ranking needs a review score
        if self.hidden_gems:
            # simple placeholder rule: well reviewed but in the bottom half of sales for its genre
            pct = d.groupby("genre")["sales"].rank(pct=True)
            d = d[(d["critic_score"] >= 80) & (pct <= 0.5)]
        parts = {
            "reviews": normalize(d["critic_score"]),
            "popularity": normalize(np.log1p(d["sales"])),
            "recency": normalize(d["year"]),
            "genre match": d["genre"].isin(self.favorite_genres).astype(float),
        }
        total_w = sum(self.weights.values()) or 1
        for k, v in parts.items():
            d[f"part_{k}"] = v * self.weights[k] / total_w
        d["score"] = d[[f"part_{k}" for k in CRITERIA]].sum(axis=1)
        return d.sort_values("score", ascending=False)

    def plot(self, fig, df):
        ax = fig.add_subplot(111)
        top = self.score(df).head(15).iloc[::-1]
        if top.empty:
            ax.text(.5, .5, "No games match these filters", ha="center", transform=ax.transAxes)
            return
        left = np.zeros(len(top))
        ylabels = [f"{r['name']}  ({r['platform']}, {int(r['year'])})" for _, r in top.iterrows()]
        segments, labels = [], []
        for k, c in CRITERIA.items():
            vals = top[f"part_{k}"].to_numpy()
            bars = ax.barh(range(len(top)), vals, left=left, color=c, label=f"{k} (w={self.weights[k]})", height=.7)
            for bar, game, total in zip(bars, ylabels, top["score"]):
                contribution = bar.get_width()
                if contribution > 0:
                    segments.append(bar)
                    labels.append(f"{game}\n{k.capitalize()} contribution: {contribution:.3f}\n"
                                  f"Total match score: {total:.3f}")
            left += vals
        if segments:
            self.tooltip = HoverTooltip(fig, ax, segments, labels)
        for i, (_, r) in enumerate(top.iterrows()):
            ax.text(left[i] + .005, i, f"score {int(r['critic_score'])} · {r['sales']:.2f}M · {r['genre']}",
                    va="center", fontsize=8, color="#555")
        ax.set_yticks(range(len(top)), ylabels, fontsize=9)
        ax.set_xlim(0, max(left.max() * 1.45, .1))
        ax.set_xlabel("Match score (bar segments = how much each criterion contributed)")
        title = "Top 15 hidden gems for you" if self.hidden_gems else "Top 15 games for you"
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=len(CRITERIA),
                  frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
