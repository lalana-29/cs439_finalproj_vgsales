"""Weighted ranking view for players (Austin).

Everything for this view lives inside the figure; it adds nothing to the controls bar.

  Left    "Weights" mix bar. Each section is a criterion's share of the score (sums to 100%).
          Drag the dividers to re-weight; the ranking re-orders live. Hover a section or its
          label to see what it measures and how its points are calculated.
  Middle  Top 15 games. Gray bar = total match score (0-100); inside it one bar per criterion
          showing the points it added. A criterion adds at most its share (reviews at 35% adds
          0-35 points), so the mix bar and the game bars read on the same 0-100 scale.
          Hover a game for its details.
  Right   Presets ("Critically acclaimed", "Best sellers", ...). Each one sets the weights (and the
          hidden-gems filter) so the ranking matches its name. Edit them in PRESETS.
  Bottom  Filters strip: hidden-gems toggle and genre chips; click a chip to add/remove a favorite.

TODO:
  - "hidden gems" should use the expected-vs-actual model residual instead of the simple rule below
  - platform library comparison (pick 2-3 consoles, compare on the user's weights)
  - click a bar -> select that game in the similarity map
"""
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from views.base import BaseView, HoverTooltip, normalize

CRITERIA = {"reviews": "#1D9E75", "popularity": "#378ADD", "recency": "#BA7517", "genre match": "#7F77DD"}
DEFAULT_WEIGHTS = [5, 3, 2, 4]          # relative; converted to shares of 100 at start

TOTAL_COLOR = "#E6E6E6"
GRID_COLOR = "#E7E7E7"
INK = "#1A1A1A"
MUTED = "#666666"
FAINT = "#AAAAAA"
TIP_BOX = dict(boxstyle="round,pad=0.6", fc="white", ec="#BBBBBB", lw=0.6)

# genre chips (tints of the genre-match color)
CHIP_ON = dict(fc="#EEEDFE", ec="#7F77DD", text="#3C3489")
CHIP_OFF = dict(fc="white", ec="#D3D3D3", text=INK)
CHIP_HOVER_EC = "#555555"
TOGGLE_ON = dict(fc="#FAEEDA", ec="#BA7517", text="#633806")

TOP_N = 15
HANDLE_PICK_PX = 10                     # how close (pixels) a click must be to grab a divider


def apportion(raw, total=100):
    """Round non-negative numbers to ints that keep their proportions and sum to `total`."""
    raw = np.asarray(raw, dtype=float)
    if total <= 0:
        return [0] * len(raw)
    if raw.sum() <= 0:
        raw = np.ones_like(raw)
    exact = raw / raw.sum() * total
    out = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - out))[: total - out.sum()]:
        out[i] += 1
    return out.tolist()


def get_renderer(fig):
    """Renderer for measuring text: the Tk/Agg canvas has one; a bare Figure() may not."""
    try:
        return fig.canvas.get_renderer()
    except AttributeError:
        return fig._get_renderer()


def combine_platforms(df, max_year_gap=3):
    """Merge the per-console rows of the same game into one row.

    Rows are the same game when the name matches (ignoring case/extra spaces), each console
    appears once, and every version came out within `max_year_gap` years of the first one, so
    a remake years later stays separate (Need for Speed: Most Wanted 2005 vs 2012). Combined:
      sales         total across platforms
      critic_score  sales-weighted average of the versions that have a score
                    (plain average if none of them have sales)
      year          first release
      name, genre and any other column: from the best-selling version
      platform      all platforms, best-selling first ("PS4, XOne, PC")
      n_platforms   how many versions were merged
    A table with only one platform is returned unchanged.
    """
    if df.empty or df["platform"].nunique() <= 1:
        return df.assign(n_platforms=1)
    d = df.copy()
    d["_key"] = d["name"].astype(str).str.strip().str.casefold()
    d = d.sort_values(["_key", "year"], kind="stable")
    # walk each name in release order; start a new game when the year is more than
    # max_year_gap after that game's first release, or the console already has a version
    grp, g_id, last_key, start, seen = [], -1, None, None, set()
    for key, year, plat in zip(d["_key"], d["year"], d["platform"]):
        y = start if pd.isna(year) else year
        if key != last_key or (start is not None and y is not None and y - start > max_year_gap) \
                or plat in seen:
            g_id, last_key, start, seen = g_id + 1, key, y, set()
        seen.add(plat)
        grp.append(g_id)
    d["_grp"] = grp
    d = d.sort_values(["_grp", "sales"], ascending=[True, False], kind="stable")

    sales = d["sales"].fillna(0)
    has_cs = d["critic_score"].notna()
    d["_w"] = sales.where(has_cs, 0)
    d["_cs_w"] = d["critic_score"].fillna(0) * d["_w"]
    d["_platform"] = d["platform"].astype(str)

    g = d.groupby("_grp", sort=False)
    out = g.first()                                       # best-selling version's values
    out["sales"] = g["sales"].sum()
    out["year"] = g["year"].min()
    out["platform"] = g["_platform"].agg(", ".join)
    out["n_platforms"] = g.size()
    w, cs_w = g["_w"].sum(), g["_cs_w"].sum()
    out["critic_score"] = (cs_w / w).where(w > 0, g["critic_score"].mean())
    return out.drop(columns=["_key", "_w", "_cs_w", "_platform"]).reset_index(drop=True)


def shorten(text, n=24):
    return text if len(text) <= n else text[: n - 1] + "…"


# Preset rankings: (name, what it claims, shares by criterion, hidden-gems filter).
# Genre match is 0 in every preset except "For you", so the ranking backs up its name
# rather than your genre picks.
PRESETS = [
    ("For you", "quality + your genres", dict(zip(CRITERIA, apportion(DEFAULT_WEIGHTS))), False),
    ("Critically acclaimed", "highest critic scores",
     {"reviews": 90, "popularity": 10, "recency": 0, "genre match": 0}, False),
    ("Best sellers", "most copies sold",
     {"reviews": 0, "popularity": 100, "recency": 0, "genre match": 0}, False),
    ("Best of all time", "acclaimed and widely played",
     {"reviews": 60, "popularity": 40, "recency": 0, "genre match": 0}, False),
    ("Best new", "acclaimed, favoring recent",
     {"reviews": 50, "popularity": 10, "recency": 40, "genre match": 0}, False),
    ("Hidden gems", "great reviews, low sales",
     {"reviews": 85, "popularity": 0, "recency": 15, "genre match": 0}, True),
]


class RankingView(BaseView):
    title = "Find a game (ranking)"

    def __init__(self, state, games):
        super().__init__(state, games)
        self.shares = dict(zip(CRITERIA, apportion(DEFAULT_WEIGHTS)))   # ints summing to 100
        self.favorite_genres = {"Role-Playing", "Platform"}
        self.hidden_gems = False
        self.fig = self.ax = self.ax_mix = self.ax_presets = self.ax_strip = None
        self._canvas = None          # canvas our mouse handlers are connected to
        self._drag = None            # active divider drag
        self._pool = None            # every scored game (before the top-15 cut)
        self._top = None             # games on screen (for hover)
        self._tip = None             # game tooltip
        self._mix_tip = None         # criterion explanation tooltip
        self._mix_label_ys = []      # where each criterion's label sits (data y)
        self._mix_gap = 1.0
        self._clickables = []        # (artist, callback, hover-outline artist or None)
        self._hovered_chip = None
        self._cursor = None

    # ------------------------------------------------------------------ controls
    def build_controls(self, frame):
        """All controls for this view are drawn inside the figure (see plot)."""
        return

    def _apply(self, values):
        new = dict(zip(CRITERIA, (int(x) for x in values)))
        if new != self.shares:
            self.shares = new
            self.redraw()

    def _toggle_genre(self, genre):
        self.favorite_genres = self.favorite_genres ^ {genre}
        self.redraw()

    def _toggle_gems(self):
        self.hidden_gems = not self.hidden_gems
        self.redraw()

    # ------------------------------------------------------------------ scoring
    def combined(self, df):
        """df with each game's console versions merged (cached: merging is the slow part,
        and dragging a divider re-scores the same table many times)."""
        key = (len(df), int(pd.util.hash_pandas_object(df.index, index=False).sum()))
        if getattr(self, "_combined_key", None) != key:
            self._combined_key, self._combined = key, combine_platforms(df)
        return self._combined

    def score(self, df):
        # one row per game: when no single console is selected, versions are combined
        d = self.combined(df)
        d = d[d["critic_score"].notna()].copy()   # ranking needs a review score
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
        for k, v in parts.items():
            d[f"part_{k}"] = v * self.shares[k]          # points, 0..share
        d["score"] = d[[f"part_{k}" for k in CRITERIA]].sum(axis=1)   # 0..100
        return d.sort_values("score", ascending=False)

    def explain(self, k):
        """Hover text for one criterion: what it measures and how its points are worked out,
        with the numbers from the games currently being ranked.
        Matches views.base.normalize: min-max scaling (lowest -> 0, highest -> 1), and a value
        that is the same for every game gives everyone 0.5, i.e. half the points."""
        s = self.shares[k]
        d = self._pool if self._pool is not None else self.score(self.games)
        n = len(d)
        pool = f"the {n:,} games being ranked" + (" (hidden gems only)" if self.hidden_gems else "")
        if n == 0:
            return f"{k.capitalize()}: {s}% of the match score\n\nNo games match the filters."
        head = f"{k.capitalize()}: {s}% of the match score (0-{s} points)\n\n"
        flat = "Every game being ranked has the same {}, so each one gets half: {:.1f} points."
        if k == "reviews":
            lo, hi = d["critic_score"].min(), d["critic_score"].max()
            if lo == hi:
                return head + "What: the critic review score (0-100).\n" + flat.format("critic score", s / 2)
            return head + (
                "What: the critic review score (0-100).\n"
                f"How: rescaled across {pool}.\n"
                f"Lowest score ({lo:.0f}) gets 0 points, highest ({hi:.0f}) gets {s},\n"
                "on a straight line in between.")
        if k == "popularity":
            lo, hi, med = d["sales"].min(), d["sales"].max(), d["sales"].median()
            if lo == hi:
                return head + "What: total copies sold (millions).\n" + flat.format("sales", s / 2)
            return head + (
                "What: total copies sold (millions).\n"
                "How: uses log(1 + sales) so a few blockbusters don't squash\n"
                f"everyone else, then rescales across {pool}.\n"
                f"Lowest ({lo:.2f}M) gets 0 points, highest ({hi:.1f}M) gets {s}.\n"
                f"Median game sold {med:.2f}M. Doubling sales adds about the same\n"
                "points whether a game sold 1M or 10M.")
        if k == "recency":
            lo, hi = int(d["year"].min()), int(d["year"].max())
            if lo == hi:
                return head + "What: the release year.\n" + flat.format("release year", s / 2)
            per = s / (hi - lo)
            return head + (
                "What: the release year.\n"
                f"How: rescaled across {pool}.\n"
                f"Oldest ({lo}) gets 0 points, newest ({hi}) gets {s};\n"
                f"each year newer adds about {per:.2f} points.")
        favs = sorted(self.favorite_genres)
        hits = int(d["genre"].isin(self.favorite_genres).sum())
        return head + (
            "What: whether the game's genre is one of your favorites.\n"
            f"How: all or nothing. A favorite-genre game gets all {s} points,\n"
            "any other game gets 0. There's no partial credit.\n"
            + (f"Favorites: {', '.join(favs)} ({hits:,} of {n:,} games)."
               if favs else "No favorites selected, so every game gets 0."))

    # ------------------------------------------------------------------ drawing
    def plot(self, fig, df):
        self.fig = fig
        # This view places its panels itself (measured in points), so switch off any layout
        # engine the app put on the shared figure (constrained/tight would move the panels).
        try:
            fig.set_layout_engine("none")
        except Exception:
            pass
        self._connect(fig.canvas)
        self._clickables = []
        self._hovered_chip = None
        self._pool = self.score(df)
        top = self._pool.head(TOP_N)

        # Layout in pixels, from measured text, so it holds at any window size, font or DPI:
        #   bottom strip (as tall as its chip rows) -> room for the rotated game names ->
        #   fixed-width side panels sized to their labels -> the ranking chart gets the rest.
        r = get_renderer(fig)
        pt = fig.dpi / 72
        fw, fh = fig.bbox.width, fig.bbox.height
        probe = fig.text(0, 0, "")

        def width(text, size, bold=False):
            probe.set_text(text)
            probe.set_fontsize(size)
            probe.set_fontweight("bold" if bold else "normal")
            return probe.get_window_extent(r).width

        margin = 8 * pt
        mix_ticks = width("100%", 8) + 6 * pt                 # mix y-axis labels sit left of its axes
        unit = 36 * pt                                         # mix bar x unit (see _draw_mix)
        mix_w = 1.03 * unit + 27 * pt + max(width(k, 8) for k in CRITERIA) + 4 * pt
        preset_w = max([width(n, 8, True) + width("\u2713 ", 8, True) for n, *_ in PRESETS]
                       + [width(d, 7) for _, d, *_ in PRESETS] + [width("Click to set the weights", 7)]
                       + [width("click a preset to reset", 7)]) + 20 * pt
        chart_ticks = width("100", 8) + 10 * pt               # ranking y-axis labels
        self._legend_ncol = self._legend_columns(width, fw - 2 * margin - mix_ticks - mix_w
                                                 - chart_ticks - preset_w - 14 * pt, pt)
        probe.remove()

        placements, strip_px = self._strip_layout(fig, fw - 2 * margin)
        strip_px = min(strip_px, 0.4 * fh)
        label_room = max(self._tick_label_height(fig, top), 62 * pt)   # 62 pt also fits the mix notes
        y0 = strip_px + 4 * pt + label_room + 8 * pt                  # bottom of the three panels
        self._legend_rows = -(-len(self._legend_labels()) // self._legend_ncol)
        top_room = (40 + 13 * (self._legend_rows - 1)) * pt
        y1 = fh - top_room
        h = max(y1 - y0, 40 * pt)

        x_mix = margin + mix_ticks
        x_chart = x_mix + mix_w + chart_ticks
        x_presets = fw - margin - preset_w
        chart_w = max(x_presets - 14 * pt - x_chart, 80 * pt)
        frac = lambda x, y, w, hh: [x / fw, y / fh, w / fw, hh / fh]
        self.ax_mix = fig.add_axes(frac(x_mix, y0, mix_w, h))
        self.ax = fig.add_axes(frac(x_chart, y0, chart_w, h))
        self.ax_presets = fig.add_axes(frac(x_presets, y0, preset_w, h))
        self.ax_strip = fig.add_axes(frac(margin, 2 * pt, fw - 2 * margin, strip_px))
        self._draw_mix(self.ax_mix)
        self._draw_ranking(self.ax, top)
        self._draw_presets(self.ax_presets)
        self._draw_filter_strip(self.ax_strip, placements)
        # figure-level tooltips draw above every axes
        self._mix_tip = fig.text(0, 0, "", fontsize=8, color=INK, ha="left", va="center",
                                 bbox=TIP_BOX, zorder=50, visible=False, linespacing=1.4)

    def _title_pad(self):
        """Same title height for all three panels: room for the legend rows above the chart."""
        return 22 + 13 * (getattr(self, "_legend_rows", 1) - 1)

    def _legend_labels(self):
        return ["match score (0-100)"] + [f"{k} ({self.shares[k]}%)" for k in CRITERIA]

    def _legend_columns(self, width, avail_px, pt):
        """Most legend columns that fit across the chart (fewer columns = more rows)."""
        labels = self._legend_labels()
        if sum(width(t, 8) + 8 * pt * 3.8 for t in labels) <= avail_px:
            return len(labels)                                  # everything on one row
        entry = max(width(t, 8) for t in labels) + 8 * pt * 3.8  # swatch + gaps per entry
        return int(max(1, min(len(labels) - 1, avail_px // entry)))

    @staticmethod
    def _tick_labels(top):
        return [f"{i + 1}. {shorten(n)}" for i, n in enumerate(top["name"])]

    def _tick_label_height(self, fig, top):
        """Pixel height the rotated game names will need below the chart."""
        if top.empty:
            return 0
        r = get_renderer(fig)
        t = fig.text(0, 0, "", fontsize=8, rotation=40, rotation_mode="anchor", ha="right")
        h = 0
        for s in self._tick_labels(top):
            t.set_text(s)
            h = max(h, t.get_window_extent(r).height)
        t.remove()
        return h + 3.5 * fig.dpi / 72          # + matplotlib's default tick-label pad

    def _draw_mix(self, ax):
        bottom, centers = 0, []
        for k, c in CRITERIA.items():
            s = self.shares[k]
            if s:
                ax.bar(0, s, bottom=bottom, width=0.6, color=c, edgecolor="white", linewidth=1.5)
            centers.append(bottom + s / 2)
            bottom += s
        self._label_mix(ax, centers)
        for d in self._dividers():       # drag handles
            ax.add_patch(Rectangle((-0.2, d - 1.1), 0.4, 2.2, facecolor="white", edgecolor="#444444",
                                   linewidth=1, zorder=5))
        unit = 36 * ax.figure.dpi / 72                     # pixels per x unit (bar is 0.6 units)
        ax.set_xlim(-0.45, ax.get_window_extent().width / unit - 0.45)
        ax.set_ylim(0, 106)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=MUTED)
        ax.set_xticks([0], ["Mix"], fontsize=9, ha="center")
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.set_title("Weights", loc="left", fontsize=10, pad=self._title_pad())
        ax.annotate("drag dividers\nhover for details", xy=(-0.3, 0), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, -20), textcoords="offset points", ha="left", va="top", fontsize=7, color=MUTED)
        self._text_button(ax, -0.3, -46, "Split evenly", lambda: self._apply(apportion([1] * len(CRITERIA))))

    def _text_button(self, ax, x, y, label, callback):
        """Clickable label `y` points below the axis, at data x."""
        t = ax.annotate(label, xy=(x, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, y),
                        textcoords="offset points", ha="left", va="top", fontsize=8, color=INK,
                        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C8C8C8", lw=0.8))
        self._clickables.append((t, callback, t.get_bbox_patch()))

    def _label_mix(self, ax, centers):
        """Share + name beside each section; labels are pushed apart so small sections never
        overlap, with a short leader line back to the section when a label had to move."""
        px_per_unit = ax.get_window_extent().height / 106
        gap = (11 * ax.figure.dpi / 72) / max(px_per_unit, 1e-6)   # 11 pt between labels
        ys = list(centers)
        for i in range(1, len(ys)):                          # push up from the bottom
            ys[i] = max(ys[i], ys[i - 1] + gap)
        ys[-1] = min(ys[-1], 100 - gap / 3)
        for i in range(len(ys) - 2, -1, -1):                 # then back down from the top
            ys[i] = min(ys[i], ys[i + 1] - gap)
        self._mix_label_ys, self._mix_gap = ys, gap
        for (k, c), y_mid, y_lbl in zip(CRITERIA.items(), centers, ys):
            s = self.shares[k]
            if abs(y_lbl - y_mid) > 0.8:
                ax.plot([0.32, 0.44, 0.52], [y_mid, y_mid, y_lbl], color=FAINT, lw=0.8,
                        solid_capstyle="round")
            else:
                ax.plot([0.32, 0.52], [y_mid, y_mid], color="#CCCCCC", lw=0.8)
            col = INK if s else MUTED
            ax.text(0.58, y_lbl, f"{s}%", va="center", ha="left", fontsize=8, fontweight="bold", color=col)
            ax.annotate(k, xy=(0.58, y_lbl), va="center", ha="left", fontsize=8, color=col,
                        xytext=(27, 0), textcoords="offset points")     # names line up in a column

    def _draw_ranking(self, ax, top):
        self._top = top
        preset = self.active_preset()
        if preset:
            title = f"Top {TOP_N}: {preset.lower()}" if preset != "For you" else f"Top {TOP_N} games for you"
        else:
            title = f"Top {TOP_N} (custom weights" + (", hidden gems only)" if self.hidden_gems else ")")
        ax.set_title(title, loc="left", fontsize=11, pad=22)
        ax.set_ylim(0, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", labelsize=8, colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        if top.empty:
            ax.set_xticks([])
            ax.text(.5, .5, "No games match these filters", ha="center", transform=ax.transAxes)
            self._tip = None
            return

        x = np.arange(len(top))
        outer = 0.84
        inner = outer * 0.86
        w = inner / len(CRITERIA)
        ax.bar(x, top["score"], width=outer, color=TOTAL_COLOR, zorder=1)
        for j, (k, c) in enumerate(CRITERIA.items()):
            ax.bar(x - inner / 2 + w * (j + 0.5), top[f"part_{k}"], width=w * 0.85, color=c, zorder=2)
        for i, s in zip(x, top["score"]):
            ax.text(i, s + 1, f"{s:.0f}", ha="center", va="bottom", fontsize=8, color=INK)

        ax.set_xticks(x, self._tick_labels(top),
                      rotation=40, ha="right", rotation_mode="anchor", fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(top) - 0.4)

        colors = [TOTAL_COLOR] + list(CRITERIA.values())
        handles = [Patch(color=c, label=t) for c, t in zip(colors, self._legend_labels())]
        ncol = getattr(self, "_legend_ncol", len(handles))
        ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=11, pad=self._title_pad())
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol,
                  frameon=False, fontsize=8, handlelength=1, borderaxespad=0)

        self._tip = None              # built on hover (see _game_tip)
        self._tip_key = None

    @staticmethod
    def _px_axes(ax):
        """Turn an axes into a pixel canvas (y down) so chips have true rounded corners."""
        ax.set_axis_off()
        bb = ax.get_window_extent()
        ax.set_xlim(0, bb.width)
        ax.set_ylim(bb.height, 0)
        return bb.width, bb.height, ax.figure.dpi / 72

    def _chip(self, ax, x, y, w, h, style, callback, pt):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(h / 2, 7 * pt)}",
                           fc=style["fc"], ec=style["ec"], lw=0.9, zorder=1)
        ax.add_patch(p)
        self._clickables.append((p, callback, p))
        return p

    def active_preset(self):
        for name, _desc, shares, gems in PRESETS:
            if shares == self.shares and gems == self.hidden_gems:
                return name
        return None

    def _apply_preset(self, shares, gems):
        self.shares = dict(shares)
        self.hidden_gems = gems
        self.redraw()

    def _draw_presets(self, ax):
        """One button per preset ranking; the active one is highlighted."""
        W, H, pt = self._px_axes(ax)
        ax.set_title("Presets", loc="left", fontsize=10, pad=self._title_pad())
        ax.text(2, 2, "Click to set the weights", fontsize=7, color=MUTED, va="top")
        active = self.active_preset()
        top, gap = 16 * pt, 5 * pt
        bh = min(32 * pt, (H - top) / len(PRESETS) - gap)
        for i, (name, desc, shares, gems) in enumerate(PRESETS):
            y = top + i * (bh + gap)
            st = CHIP_ON if name == active else CHIP_OFF
            self._chip(ax, 1, y, W - 2, bh, st, lambda s=shares, g=gems: self._apply_preset(s, g), pt)
            two_lines = bh >= 24 * pt
            ax.text(9 * pt, y + (bh * 0.34 if two_lines else bh / 2), ("\u2713 " if name == active else "") + name,
                    fontsize=8, fontweight="bold", color=st["text"], va="center", zorder=2)
            if two_lines:
                ax.text(9 * pt, y + bh * 0.7, desc, fontsize=7, va="center", zorder=2,
                        color=st["text"] if name == active else MUTED)
        if active is None:
            ax.text(2, top + len(PRESETS) * (bh + gap) + 2 * pt, "Custom weights:\nclick a preset to reset",
                    fontsize=7, color=MUTED, va="top", style="italic")

    def _strip_items(self):
        """(label, count or None, style, callback) for every chip in the filters strip,
        in order: hidden-gems toggle, favorite genres, other genres."""
        genres = sorted(self.games["genre"].dropna().unique())
        counts = self._pool["genre"].value_counts() if self._pool is not None else {}
        items = [(("\u2713  " if self.hidden_gems else "\u25CB  ") + "Hidden gems only", None,
                  TOGGLE_ON if self.hidden_gems else CHIP_OFF, self._toggle_gems, False)]
        favs = [g for g in genres if g in self.favorite_genres]
        others = [g for g in genres if g not in self.favorite_genres]
        for i, g in enumerate(favs):
            items.append(("\u2713  " + g, int(counts.get(g, 0)), CHIP_ON,
                          lambda g=g: self._toggle_genre(g), i == 0))
        if not favs:
            items.append(("No favorite genres: genre match adds 0", None, None, None, True))
        for i, g in enumerate(others):
            items.append(("+  " + g, int(counts.get(g, 0)), CHIP_OFF,
                          lambda g=g: self._toggle_genre(g), i == 0))
        return items

    def _strip_layout(self, fig, width_px):
        """Measure and place every chip (flowing left to right, wrapping into rows).
        Returns (placements, total height in px). Used to size the strip, then to draw it."""
        r = get_renderer(fig)
        pt = fig.dpi / 72
        ch, gap, group_gap = 18 * pt, 6 * pt, 14 * pt
        x, y = 0.0, 17 * pt
        probe = fig.text(0, 0, "", fontsize=8)
        out = []
        for label, count, style, cb, new_group in self._strip_items():
            probe.set_fontsize(8 if style else 7.5)
            probe.set_text(label)
            tw = probe.get_window_extent(r).width
            cw = 0.0
            if count is not None:
                probe.set_fontsize(7)
                probe.set_text(f"{count:,}")
                cw = probe.get_window_extent(r).width + 6 * pt
            w = tw + cw + (18 * pt if style else 0)
            if new_group:
                x += group_gap
            if x + w > width_px and x > 0:                            # wrap to a new row
                x, y = 0.0, y + ch + gap * 0.7
            out.append((label, count, style, cb, x, y, w, tw))
            x += w + gap
        probe.remove()
        return out, y + ch + 2 * pt

    def _draw_filter_strip(self, ax, placements):
        """Horizontal strip: hidden-gems toggle, then genre chips (favorites first)."""
        W, H, pt = self._px_axes(ax)
        ax.axhline(0.5, color=GRID_COLOR, lw=1)                      # hairline above the strip
        ax.text(0, 8 * pt, "Filters", fontsize=9, fontweight="bold", color=INK, va="center")
        ax.text(42 * pt, 8 * pt, "\u2713 favorite genres get full genre-match points  \u00b7  "
                "click a chip to add or remove  \u00b7  numbers = games in the pool",
                fontsize=7, color=MUTED, va="center")
        ch = 18 * pt
        for label, count, style, cb, x, y, w, tw in placements:
            if style is None:                                         # plain note, no chip
                ax.text(x, y + ch / 2, label, fontsize=7.5, color=MUTED, va="center", style="italic")
                continue
            self._chip(ax, x, y, w, ch, style, cb, pt)
            ax.text(x + 9 * pt, y + ch / 2, label, fontsize=8, color=style["text"], va="center", zorder=2)
            if count is not None:
                ax.text(x + 9 * pt + tw + 6 * pt, y + ch / 2, f"{count:,}", fontsize=7, va="center", zorder=2,
                        color=style["text"] if style is CHIP_ON else MUTED)

    # ------------------------------------------------------------------ mouse
    def _connect(self, canvas):
        if self._canvas is canvas:          # the canvas outlives fig.clear(); connect once
            return
        self._canvas = canvas
        # clicks arrive through on_click(), which app.py wires to the canvas
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)
        canvas.mpl_connect("figure_leave_event", lambda _e: self._active() and self._hide_tips())
        canvas.mpl_connect("resize_event", self._on_resize)
        self._resize_timer = None

    def _active(self):
        """True only while this view's chart is what the figure is showing. These handlers stay
        connected after the user switches tabs, so every handler checks this first."""
        return (self.fig is not None and self.ax is not None and self.ax in self.fig.axes
                and self.fig.canvas is self._canvas)

    def on_click(self, event):
        """BaseView hook: app.py forwards canvas clicks here."""
        if self._active():
            self._on_press(event)

    def _on_resize(self, _event):
        """The layout is measured in pixels, so re-plot after the window is resized
        (debounced so dragging the window edge doesn't re-plot on every pixel)."""
        if not self._active():
            return
        try:
            if self._resize_timer is None:
                self._resize_timer = self._canvas.new_timer(interval=200)
                self._resize_timer.single_shot = True
                self._resize_timer.add_callback(lambda: self._active() and self.redraw())
            self._resize_timer.stop()
            self._resize_timer.start()
        except Exception:
            self.redraw()

    @staticmethod
    def _hit(artist, event):
        try:
            if hasattr(artist, "get_bbox_patch") and artist.get_bbox_patch() is not None:
                return artist.get_bbox_patch().contains(event)[0]
            return artist.contains(event)[0]
        except Exception:
            return False

    def _clickable_at(self, event):
        for artist, callback, outline in self._clickables:
            if self._hit(artist, event):
                return callback, outline
        return None, None

    def _dividers(self):
        return np.cumsum([self.shares[k] for k in CRITERIA])[:-1]

    def _mix_y(self, event):
        return self.ax_mix.transData.inverted().transform((event.x, event.y))[1]

    def _near_handles(self, event):
        """Indices of the divider(s) under the mouse, nearest first ([] if none)."""
        if self.ax_mix is None or event.inaxes is not self.ax_mix:
            return []
        px = np.array([self.ax_mix.transData.transform((0, d))[1] for d in self._dividers()])
        dist = np.abs(px - event.y)
        if dist.min() > HANDLE_PICK_PX or abs(event.xdata) > 0.4:
            return []
        return list(np.flatnonzero(dist <= dist.min() + 0.5))

    def _criterion_at(self, event):
        """Criterion whose mix section or label is under the mouse, else None."""
        if self.ax_mix is None or event.inaxes is not self.ax_mix or event.xdata is None:
            return None
        x, y = event.xdata, event.ydata
        if -0.32 <= x <= 0.32 and 0 <= y <= 100:                  # on the bar itself
            edges = np.cumsum([0] + [self.shares[k] for k in CRITERIA])
            for k, lo, hi in zip(CRITERIA, edges[:-1], edges[1:]):
                if lo <= y < hi or (y == 100 and hi == 100):
                    return k
        if x >= 0.45:                                             # on a label
            dist = [abs(y - ly) for ly in self._mix_label_ys]
            i = int(np.argmin(dist))
            if dist[i] <= self._mix_gap * 0.55:
                return list(CRITERIA)[i]
        return None

    def _on_press(self, event):
        if getattr(event, "button", None) != 1:
            return
        cands = self._near_handles(event)
        if cands:
            # several dividers can sit on the same spot when a criterion is at 0%;
            # pick which one moves once we know the drag direction
            self._drag = {"cands": cands, "index": cands[0] if len(cands) == 1 else None,
                          "start": self._mix_y(event)}
            self._hide_tips()
            return
        callback, _ = self._clickable_at(event)
        if callback:
            self._hide_tips()
            callback()

    def _on_motion(self, event):
        if not self._active():
            self._drag = None
            return
        if self._drag is not None:
            y = self._mix_y(event)
            drag = self._drag
            if drag["index"] is None:
                if abs(y - drag["start"]) < 0.5:
                    return
                drag["index"] = max(drag["cands"]) if y > drag["start"] else min(drag["cands"])
            self._move_divider(drag["index"], round(y))
            return

        if self._near_handles(event):
            self._set_cursor("resize")
            self._set_hovered_chip(None)
            self._hide_tips()
            return
        _, outline = self._clickable_at(event)
        self._set_cursor("hand" if outline is not None else None)
        self._set_hovered_chip(outline)
        self._show_mix_tip(event)
        self._hover_game(event)

    def _on_release(self, _event):
        self._drag = None

    def _move_divider(self, i, pos):
        """Move divider i (between criterion i and i+1); only those two shares change."""
        vals = [self.shares[k] for k in CRITERIA]
        lo, hi = sum(vals[:i]), sum(vals[:i + 2])
        pos = int(np.clip(pos, lo, hi))
        vals[i], vals[i + 1] = pos - lo, hi - pos
        self._apply(vals)                   # redraws only if a share actually changed

    def _set_cursor(self, kind):
        if kind == self._cursor:
            return
        self._cursor = kind
        try:
            from matplotlib.backend_tools import Cursors
            cur = {"resize": getattr(Cursors, "RESIZE_VERTICAL", Cursors.HAND),
                   "hand": Cursors.HAND}.get(kind, Cursors.POINTER)
            self.fig.canvas.set_cursor(cur)
        except Exception:
            pass

    def _set_hovered_chip(self, patch):
        if patch is self._hovered_chip:
            return
        if self._hovered_chip is not None:
            self._hovered_chip.set_linewidth(self._hovered_chip._base_lw)
            self._hovered_chip.set_edgecolor(self._hovered_chip._base_ec)
        if patch is not None:
            patch._base_lw, patch._base_ec = patch.get_linewidth(), patch.get_edgecolor()
            patch.set_linewidth(1.4)
            patch.set_edgecolor(CHIP_HOVER_EC)
        self._hovered_chip = patch
        self.fig.canvas.draw_idle()

    def _hide_tips(self):
        changed = False
        for t in (self._tip, self._mix_tip):
            if t is not None and t.get_visible():
                t.set_visible(False)
                changed = True
        if changed and self.fig is not None:
            self.fig.canvas.draw_idle()

    def _show_mix_tip(self, event):
        if self._mix_tip is None:
            return
        k = self._criterion_at(event)
        if k is None:
            if self._mix_tip.get_visible():
                self._mix_tip.set_visible(False)
                self.fig.canvas.draw_idle()
            return
        # place it just right of the label column, at the mouse's height
        x_px = self.ax_mix.get_window_extent().x1 + 8
        upper = event.y > self.fig.bbox.height * 0.55
        fx, fy = self.fig.transFigure.inverted().transform((x_px, event.y))
        self._mix_tip.set_position((fx, fy))
        self._mix_tip.set_verticalalignment("top" if upper else "bottom")
        text = self.explain(k)
        if self._mix_tip.get_text() != text or not self._mix_tip.get_visible():
            self._mix_tip.set_text(text)
            self._mix_tip.get_bbox_patch().set_edgecolor(CRITERIA[k])
            self._mix_tip.set_visible(True)
        self.fig.canvas.draw_idle()

    def _game_tip(self, i, r):
        """Tooltip box for one game: details, then the match score and one row per criterion,
        each with a small square in that criterion's bar color."""
        txt = lambda t, **kw: TextArea(t, textprops=dict(fontsize=8, color=kw.pop("color", INK), **kw))

        def swatch(color):
            da = DrawingArea(8, 8, 0, 0)
            edge = "#AAAAAA" if color == TOTAL_COLOR else "none"   # pale gray needs an outline on white
            da.add_artist(Rectangle((0.5, 0.5), 7, 7, facecolor=color, edgecolor=edge, linewidth=0.6))
            return da

        def row(color, text, bold=False):
            return HPacker(children=[swatch(color), txt(text, fontweight="bold" if bold else "normal")],
                           sep=5, pad=0, align="center")

        n_pf = int(r.get("n_platforms", 1))
        plats = r["platform"].split(", ")
        plat = ", ".join(plats[:3]) + (f" +{len(plats) - 3} more" if len(plats) > 3 else "")
        detail = (f"critic {r['critic_score']:.0f} (avg of {n_pf} versions) · {r['sales']:.2f}M sold in total"
                  if n_pf > 1 else f"critic {r['critic_score']:.0f} · {r['sales']:.2f}M sold")
        rows = [txt(f"#{i + 1}  {r['name']}", fontweight="bold"),
                txt(f"{plat}, {int(r['year'])} · {r['genre']}", color=MUTED),
                txt(detail, color=MUTED),
                row(TOTAL_COLOR, f"match {r['score']:.1f} / 100", bold=True)]
        rows += [row(c, f"{k}: {r[f'part_{k}']:.1f} of {self.shares[k]}") for k, c in CRITERIA.items()]
        box = VPacker(children=rows, sep=3, pad=0, align="left")
        tip = AnnotationBbox(box, (0, 0), xybox=(14, 14), xycoords="data", boxcoords="offset points",
                             pad=0.5, zorder=10, annotation_clip=False,
                             bboxprops=dict(boxstyle="round,pad=0.5", fc="white", ec="#BBBBBB", lw=0.6))
        self.ax.add_artist(tip)
        return tip

    def _hover_game(self, event):
        if self._top is None or self._top.empty:
            return
        hit = None
        if event.inaxes is self.ax and event.xdata is not None:
            i = int(round(event.xdata))
            if 0 <= i < len(self._top) and abs(event.xdata - i) <= 0.42:
                r = self._top.iloc[i]
                if 0 <= event.ydata <= max(r["score"], 4):
                    hit = (i, r)
        if hit is None:
            if self._tip is not None and self._tip.get_visible():
                self._tip.set_visible(False)
                self.fig.canvas.draw_idle()
            return
        i, r = hit
        if self._tip is None or self._tip_key != i:              # rebuild only for a new game
            if self._tip is not None:
                self._tip.remove()
            self._tip, self._tip_key = self._game_tip(i, r), i
        right_half = i > len(self._top) / 2
        upper_half = event.ydata > 50
        self._tip.xy = (event.xdata, event.ydata)                # follow the mouse, stay inside the plot
        self._tip.xybox = (-14 if right_half else 14, -14 if upper_half else 14)
        self._tip.box_alignment = (1 if right_half else 0, 1 if upper_half else 0)
        self._tip.set_visible(True)
        self.fig.canvas.draw_idle()
        
