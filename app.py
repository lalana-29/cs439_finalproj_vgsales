"""Video game sales explorer: main window.

Left: shared filters (apply to every tab).  Right: one tab per view.
Run:  python app.py
"""
import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from data.loader import REGIONS, load_games
from data.platforms import PLATFORMS
from state import FilterState
from views.comparable import ComparableView
from views.expected import ExpectedView
from views.lifecycle import LifecycleView
from views.ranking import RankingView
from views.similarity import SimilarityView
from views.lifecycle import DATA_LAST_FULL_YEAR

VIEW_CLASSES = [RankingView, SimilarityView, ComparableView, LifecycleView, ExpectedView]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Video game sales explorer")
        self.geometry("1400x850")
        self.games = load_games()
        self.state = FilterState(year_min=int(self.games["year"].min()),
                                 year_max=DATA_LAST_FULL_YEAR)
        self.state.subscribe(self.on_filters_changed)

        self._build_filter_panel()
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.tabs = []
        for cls in VIEW_CLASSES:
            self._add_tab(cls(self.state, self.games))
        self.notebook.bind("<<NotebookTabChanged>>", lambda _: self.redraw_current())
        self.redraw_current()

    # ---------- shared filters ----------
    def _build_filter_panel(self):
        p = ttk.Frame(self, padding=10, width=210)
        p.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(p, text="Filters (all tabs)", font=("TkDefaultFont", 11, "bold")).pack(anchor="w", pady=(0, 8))

        ttk.Label(p, text="Years").pack(anchor="w")
        yr = ttk.Frame(p); yr.pack(anchor="w", pady=(0, 8))
        self.ymin = tk.IntVar(value=self.state.year_min); self.ymax = tk.IntVar(value=self.state.year_max)
        ttk.Spinbox(yr, from_=1980, to=2025, textvariable=self.ymin, width=6).pack(side=tk.LEFT)
        ttk.Label(yr, text=" – ").pack(side=tk.LEFT)
        ttk.Spinbox(yr, from_=1980, to=2025, textvariable=self.ymax, width=6).pack(side=tk.LEFT)

        ttk.Label(p, text="Sales region").pack(anchor="w")
        self.region = tk.StringVar(value=self.state.region)
        ttk.Combobox(p, textvariable=self.region, values=list(REGIONS), state="readonly", width=16).pack(anchor="w", pady=(0, 8))

        present = set(self.games["platform"])
        self.plat_list = self._listbox(p, "Platforms (none = all)",
                                       [q for q in PLATFORMS if q in present], 8)
        self.genre_list = self._listbox(p, "Genres (none = all)", sorted(self.games["genre"].unique()), 8)

        ttk.Button(p, text="Apply filters", command=self.apply_filters).pack(fill=tk.X, pady=(8, 2))
        ttk.Button(p, text="Reset", command=self.reset_filters).pack(fill=tk.X)
        self.status = ttk.Label(p, text="", foreground="#555", wraplength=190)
        self.status.pack(anchor="w", pady=10)

    def _listbox(self, parent, label, items, height):
        ttk.Label(parent, text=label).pack(anchor="w")
        lb = tk.Listbox(parent, selectmode=tk.MULTIPLE, height=height, exportselection=False)
        for it in items:
            lb.insert(tk.END, it)
        lb.pack(fill=tk.X, pady=(0, 8))
        return lb

    def apply_filters(self):
        try:
            ymin, ymax = int(self.ymin.get()), int(self.ymax.get())
        except (ValueError, tk.TclError):
            return
        self.state.update(
            year_min=min(ymin, ymax), year_max=max(ymin, ymax), region=self.region.get(),
            platforms={self.plat_list.get(i) for i in self.plat_list.curselection()},
            genres={self.genre_list.get(i) for i in self.genre_list.curselection()},
        )

    def reset_filters(self):
        self.plat_list.selection_clear(0, tk.END); self.genre_list.selection_clear(0, tk.END)
        self.ymin.set(int(self.games["year"].min())); self.ymax.set(int(self.games["year"].max()))
        self.region.set("Global")
        self.apply_filters()
        self.ymax.set(DATA_LAST_FULL_YEAR)

    # ---------- tabs ----------
    def _add_tab(self, view):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=view.title)
        controls = ttk.Frame(frame, padding=(6, 6))
        controls.pack(side=tk.TOP, fill=tk.X)
        view.build_controls(controls)
        fig = Figure(figsize=(11, 7), dpi=100, layout="constrained")
        canvas = FigureCanvasTkAgg(fig, master=frame)
        NavigationToolbar2Tk(canvas, frame).pack(side=tk.BOTTOM, fill=tk.X)   # zoom + pan for free
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.mpl_connect("button_press_event", lambda e, v=view: v.on_click(e))
        tab = {"view": view, "fig": fig, "canvas": canvas, "dirty": True}
        view.redraw = lambda t=tab: self.redraw(t)
        self.tabs.append(tab)

    def redraw(self, tab):
        view, fig = tab["view"], tab["fig"]
        if getattr(view, "tooltip", None):
            view.tooltip.disconnect()
            view.tooltip = None
        fig.clear()
        df = self.state.apply(self.games)
        view.plot(fig, df)
        tab["canvas"].draw_idle()
        tab["dirty"] = False
        self.status.config(text=f"{len(df):,} games match the filters")

    def redraw_current(self):
        tab = self.tabs[self.notebook.index(self.notebook.select())]
        self.redraw(tab)

    def on_filters_changed(self):
        for t in self.tabs:
            t["dirty"] = True
        self.redraw_current()   # other tabs redraw when opened


if __name__ == "__main__":
    App().mainloop()
