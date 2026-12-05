"""Shared filter state. Every view reads from it; the filter panel writes to it.

Views subscribe with state.subscribe(callback) and get called whenever a filter changes.
"""
from dataclasses import dataclass, field

import pandas as pd

from data.loader import REGIONS


@dataclass
class FilterState:
    year_min: int = 2000
    year_max: int = 2020
    platforms: set = field(default_factory=set)   # empty = all
    genres: set = field(default_factory=set)      # empty = all
    region: str = "Global"
    selected_game: int | None = None               # row index, shared so views can link later
    _listeners: list = field(default_factory=list, repr=False)

    def subscribe(self, fn):
        self._listeners.append(fn)

    def update(self, **changes):
        for k, v in changes.items():
            setattr(self, k, v)
        for fn in self._listeners:
            fn()

    @property
    def sales_col(self) -> str:
        return REGIONS[self.region]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the filtered rows with a 'sales' column for the chosen region."""
        m = df["year"].between(self.year_min, self.year_max)
        if self.platforms:
            m &= df["platform"].isin(self.platforms)
        if self.genres:
            m &= df["genre"].isin(self.genres)
        out = df[m].copy()
        out["sales"] = out[self.sales_col]
        return out
