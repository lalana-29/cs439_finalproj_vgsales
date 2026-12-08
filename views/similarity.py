"""Game similarity map (William).

Every game is a dot; games that are similar sit close together.

Similarity is measured on: genre (weighted most), console maker, release year, critic score,
and sales (log scale). Each game becomes a list of numbers ("feature vector"), and t-SNE
squeezes those vectors down to 2D while keeping similar games near each other.
How to read it: nearby dots = similar games. The x/y axes themselves have no meaning.

Click a game (or search for one) to see its 8 nearest neighbors. Neighbors are found in the
full feature space (not on the 2D map), and other-console versions of the same game are skipped.

t-SNE takes ~1 minute on the full dataset, so the layout is computed once and saved to
data/similarity_layout.npz. It's recomputed automatically if games.csv changes.
Needs scikit-learn (pip install scikit-learn); without it, a simple fallback layout is used.

Notes:
  - Most games have no critic score; those get the average score, so score matters less for them.

"""
import hashlib
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from views.base import BaseView, HoverTooltip

K_NEIGHBORS = 8
CACHE = Path(__file__).resolve().parent.parent / "data" / "similarity_layout.npz"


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


def tsne_layout(X):
    """2D t-SNE layout, cached on disk (keyed by a fingerprint of the features)."""
    key = hashlib.md5(np.ascontiguousarray(X).tobytes()).hexdigest()
    if CACHE.exists():
        saved = np.load(CACHE)
        if str(saved["key"]) == key:
            return saved["xy"]
    from sklearn.manifold import TSNE           # only needed when (re)computing
    print("Computing the similarity map (first run only, about a minute)...")
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X)
    np.savez(CACHE, key=key, xy=xy)
    print(f"Saved to {CACHE}")
    return xy


def fallback_layout(games, X):
    """Used only if scikit-learn isn't installed: one blob per genre around a circle."""
    genres = sorted(games["genre"].unique())
    angle = {g: 2 * np.pi * i / len(genres) for i, g in enumerate(genres)}
    rest = X[:, :3] - X[:, :3].mean(axis=0)
    _, _, vt = np.linalg.svd(rest, full_matrices=False)
    local = rest @ vt[:2].T
    local /= np.abs(local).max(axis=0)
    cx = games["genre"].map(lambda g: np.cos(angle[g])).to_numpy() * 3
    cy = games["genre"].map(lambda g: np.sin(angle[g])).to_numpy() * 3
    return np.column_stack([cx + local[:, 0] * .75, cy + local[:, 1] * .75])


class SimilarityView(BaseView):
    title = "Similar games map"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.X = build_features(games)
        try:
            xy = tsne_layout(self.X)
            self.method = "t-SNE"
        except ImportError:
            print("scikit-learn not installed: using the simple fallback layout for the similarity map")
            xy = fallback_layout(games, self.X)
            self.method = "fallback layout"
        self.games = games.assign(map_x=xy[:, 0], map_y=xy[:, 1],
                                  _key=games["name"].astype(str).str.strip().str.casefold())
        genres = sorted(games["genre"].unique())
        cmap = plt.get_cmap("tab20")
        self.genre_color = {g: cmap(i % 20) for i, g in enumerate(genres)}
        # label each genre at the middle of where its games ended up
        self.genre_center = self.games.groupby("genre")[["map_x", "map_y"]].median()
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
        """Closest games in feature space, skipping other-console versions of the same game."""
        pool_idx = np.asarray(pool_idx)
        dist = np.linalg.norm(self.X[pool_idx] - self.X[idx], axis=1)
        same_game = self.games.loc[pool_idx, "_key"].to_numpy() == self.games.at[idx, "_key"]
        dist[same_game] = np.inf
        order = np.argsort(dist)[:K_NEIGHBORS]
        return [pool_idx[i] for i in order if np.isfinite(dist[i])]

    def plot(self, fig, df):
        gs = fig.add_gridspec(1, 3, width_ratios=[2.4, .05, 1])
        ax, side = fig.add_subplot(gs[0]), fig.add_subplot(gs[2])
        shown = self.games.loc[df.index]
        self._shown = shown
        sizes = 4 + 30 * np.sqrt(df["sales"].clip(upper=8).to_numpy())  # selected region's sales
        colors = [self.genre_color[g] for g in shown["genre"]]
        sc = ax.scatter(shown["map_x"], shown["map_y"], s=sizes, c=colors, alpha=.45, lw=0)
        labels = [f"{r.name_}\n{r.platform} {int(r.year)} · {r.genre}" for r in
                  shown.rename(columns={"name": "name_"}).itertuples()]
        self.tooltip = HoverTooltip(fig, ax, sc, labels)
        for g, (x, y) in self.genre_center.iterrows():
            if g in set(shown["genre"]):
                ax.text(x, y, g, ha="center", va="center", fontsize=9, weight="bold",
                        color="#222", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=.7))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Similar games sit close together ({self.method}; dot size = sales; "
                     "axes have no units)", loc="left", fontsize=10)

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