"""Game similarity map (William).

Every game is placed on a 2D map so similar games sit close together.
Similarity = genre, console maker, release year, review score, sales (PCA down to 2D).
Click a game (or search for one) to highlight its nearest neighbors and list them.

The 2D layout is computed ONCE on the full dataset so dots don't jump around when filters change.

TODO:
  - better features: developer, franchise/series, maybe text similarity of names
  - try t-SNE/UMAP instead of PCA (clusters will separate more clearly)
  - neighbors list should link to the ranking tab
"""
import tkinter as tk
from tkinter import ttk

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from views.base import BaseView, HoverTooltip

K_NEIGHBORS = 8


def build_features(games):
    score = games["critic_score"].fillna(games["critic_score"].mean())
    num = pd.DataFrame({
        "year": (games["year"] - games["year"].mean()) / games["year"].std(),
        "score": (score - score.mean()) / score.std(),
        "sales": np.log1p(games["global_sales"]).pipe(lambda s: (s - s.mean()) / s.std()),
    })
    genre = pd.get_dummies(games["genre"], dtype=float) * 2.0     # genre matters most
    maker = pd.get_dummies(games["maker"], dtype=float) * 1.0
    return pd.concat([num, genre, maker], axis=1).to_numpy()


class SimilarityView(BaseView):
    title = "Similar games map"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.X = build_features(games)
        genres = sorted(games["genre"].unique())
        # Placeholder layout: one cluster per genre arranged in a circle; inside each cluster,
        # position comes from PCA of the other features (year, score, sales, maker).
        # Plain 2D PCA can't separate 12 genres, so a real version should use t-SNE/UMAP (see TODO).
        n_num = 3 + games["maker"].nunique()
        other = np.column_stack([self.X[:, :3], self.X[:, -games["maker"].nunique():]])[:, :n_num]
        oc = other - other.mean(axis=0)
        _, _, vt = np.linalg.svd(oc, full_matrices=False)
        local = oc @ vt[:2].T
        local /= np.abs(local).max(axis=0)
        angle = {g: 2 * np.pi * i / len(genres) for i, g in enumerate(genres)}
        cx = games["genre"].map(lambda g: np.cos(angle[g])).to_numpy() * 3
        cy = games["genre"].map(lambda g: np.sin(angle[g])).to_numpy() * 3
        self.games = games.assign(map_x=cx + local[:, 0] * .75, map_y=cy + local[:, 1] * .75)
        self.genre_center = {g: (np.cos(a) * 3, np.sin(a) * 3) for g, a in angle.items()}
        cmap = plt.get_cmap("tab20")
        self.genre_color = {g: cmap(i % 20) for i, g in enumerate(genres)}
        self.selected = None
        self._shown = None

    def build_controls(self, frame):
        ttk.Label(frame, text="Find a game:").pack(side=tk.LEFT, padx=4)
        self.search_var = tk.StringVar()
        e = ttk.Entry(frame, textvariable=self.search_var, width=28)
        e.pack(side=tk.LEFT)
        e.bind("<Return>", lambda _: self._search())
        ttk.Button(frame, text="Search", command=self._search).pack(side=tk.LEFT, padx=4)
        ttk.Label(frame, text="…or click any dot").pack(side=tk.LEFT, padx=10)

    def _search(self):
        q = self.search_var.get().strip().lower()
        hits = self.games[self.games["name"].str.lower().str.contains(q, regex=False)]
        if q and len(hits):
            self.selected = hits.sort_values("global_sales", ascending=False).index[0]
            self.redraw()

    def on_click(self, event):
        if self._shown is None or event.inaxes is None or event.xdata is None:
            return
        d = (self._shown["map_x"] - event.xdata) ** 2 + (self._shown["map_y"] - event.ydata) ** 2
        self.selected = d.idxmin()
        self.redraw()

    def neighbors(self, idx, pool_idx):
        dist = np.linalg.norm(self.X[pool_idx] - self.X[idx], axis=1)
        order = np.argsort(dist)
        pool_idx = np.asarray(pool_idx)[order]
        return [i for i in pool_idx if i != idx][:K_NEIGHBORS]

    def plot(self, fig, df):
        gs = fig.add_gridspec(1, 3, width_ratios=[2.4, .05, 1])
        ax, side = fig.add_subplot(gs[0]), fig.add_subplot(gs[2])
        shown = self.games.loc[df.index]
        self._shown = shown
        sizes = 6 + 40 * np.sqrt(shown["global_sales"].clip(upper=8))
        colors = [self.genre_color[g] for g in shown["genre"]]
        sc = ax.scatter(shown["map_x"], shown["map_y"], s=sizes, c=colors, alpha=.45, lw=0)
        labels = [f"{r.name_}\n{r.platform} {int(r.year)} · {r.genre}" for r in
                  shown.rename(columns={"name": "name_"}).itertuples()]
        self.tooltip = HoverTooltip(fig, ax, sc, labels)
        for g, (x, y) in self.genre_center.items():
            ax.text(x * 1.42, y * 1.42, g, ha="center", va="center", fontsize=9,
                    color=self.genre_color[g], weight="bold")
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-4.8, 4.8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Similar games sit close together (dot size = sales)", loc="left", fontsize=11)

        side.axis("off")
        if self.selected is None or self.selected not in shown.index:
            side.text(0, .95, "Click a dot or search\nto see its closest matches", va="top", fontsize=10)
            return
        sel = self.games.loc[self.selected]
        nbrs = self.neighbors(self.selected, shown.index.to_numpy())
        for n in nbrs:
            ax.plot([sel.map_x, self.games.at[n, "map_x"]], [sel.map_y, self.games.at[n, "map_y"]],
                    color="#444", lw=.8, alpha=.7)
        ax.scatter(self.games.loc[nbrs, "map_x"], self.games.loc[nbrs, "map_y"], s=60,
                   facecolors="none", edgecolors="#222", lw=1.2)
        ax.scatter([sel.map_x], [sel.map_y], s=180, marker="*", color="#E24B4A", edgecolors="k", zorder=5)
        score = "no score" if pd.isna(sel.critic_score) else f"score {int(sel.critic_score)}"
        side.text(0, .98, f"★ {sel['name']}", fontsize=11, weight="bold", va="top")
        side.text(0, .92, f"{sel.platform} · {int(sel.year)} · {sel.genre} · {score}", fontsize=9, va="top", color="#555")
        side.text(0, .84, "If you liked it, try:", fontsize=10, va="top")
        for i, n in enumerate(nbrs):
            r = self.games.loc[n]
            sc_txt = "–" if pd.isna(r.critic_score) else int(r.critic_score)
            side.text(0, .77 - i * .085, f"{r['name']}", fontsize=9, va="top")
            side.text(0, .735 - i * .085, f"{r.platform} {int(r.year)} · {r.genre} · score {sc_txt}",
                      fontsize=8, va="top", color="#666")
