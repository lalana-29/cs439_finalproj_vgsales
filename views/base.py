"""Base class for every tab.

Each view separates two things so it can run with or without the GUI:
  - build_controls(frame): the Tk widgets for that tab (only used by app.py)
  - plot(fig, df):         pure matplotlib drawing (also used by snapshot.py)
"""
import numpy as np
from matplotlib.collections import PathCollection


class BaseView:
    title = "View"

    def __init__(self, state, games):
        self.state = state          # shared FilterState
        self.games = games          # full unfiltered table
        self.redraw = lambda: None  # app.py replaces this with "re-plot this tab"

    def build_controls(self, frame):
        pass

    def plot(self, fig, df):
        raise NotImplementedError

    # optional hooks the app wires to the canvas
    def on_click(self, event):
        pass


class HoverTooltip:
    """Small hover tooltip for a scatter or a list of individual artists.

    labels: list of strings, one per point (scatter) or per artist.
    """

    def __init__(self, fig, ax, artists, labels):
        self.fig, self.ax, self.labels = fig, ax, labels
        self.artists = artists if isinstance(artists, list) else [artists]
        self.annot = ax.annotate("", xy=(0, 0), xytext=(10, 10), textcoords="offset points",
                                 fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="#888", alpha=.95),
                                 zorder=100)
        self.annot.set_in_layout(False)
        self.annot.set_visible(False)
        self.cid = fig.canvas.mpl_connect("motion_notify_event", self._hover)
        self.leave_cid = fig.canvas.mpl_connect("figure_leave_event", self._hide)

    def disconnect(self):
        self.fig.canvas.mpl_disconnect(self.cid)
        self.fig.canvas.mpl_disconnect(self.leave_cid)

    def _hover(self, event):
        if event.inaxes is not self.ax:
            self._hide(event)
            return
        for idx, art in enumerate(self.artists):
            hit, info = art.contains(event)
            if hit:
                if isinstance(art, PathCollection):
                    i = info["ind"][0]
                    self.annot.xy = art.get_offsets()[i]
                    self.annot.set_text(self.labels[i])
                else:
                    self.annot.xy = (event.xdata, event.ydata)
                    self.annot.set_text(self.labels[idx])
                _, anchor_y = self.ax.transData.transform(self.annot.xy)
                near_top = anchor_y > self.ax.bbox.ymax - .15 * self.ax.bbox.height
                self.annot.set_position((10, -10 if near_top else 10))
                self.annot.set_verticalalignment("top" if near_top else "bottom")
                self.annot.set_visible(True)
                self.fig.canvas.draw_idle()
                return
        self._hide(event)

    def _hide(self, _event):
        if self.annot.get_visible():
            self.annot.set_visible(False)
            self.fig.canvas.draw_idle()


def normalize(s):
    """Scale a series to 0..1 (constant series -> 0.5)."""
    if len(s) == 0:
        return s
    lo, hi = np.nanmin(s), np.nanmax(s)
    return (s - lo) / (hi - lo) if hi > lo else s * 0 + 0.5
