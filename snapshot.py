"""Save a PNG of every view without opening the GUI (handy for the progress report).

Run:  python snapshot.py      -> screenshots/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

from data.loader import load_games  # noqa: E402
from state import FilterState  # noqa: E402
from views.comparable import ComparableView  # noqa: E402
from views.expected import ExpectedView  # noqa: E402
from views.lifecycle import LifecycleView  # noqa: E402
from views.ranking import RankingView  # noqa: E402
from views.similarity import SimilarityView  # noqa: E402

OUT = Path(__file__).with_name("screenshots")


def main():
    OUT.mkdir(exist_ok=True)
    games = load_games()
    state = FilterState()
    df = state.apply(games)

    sim = SimilarityView(state, games)
    sim.selected = df.sort_values("global_sales", ascending=False).index[3]
    life_aligned = LifecycleView(state, games); life_aligned.t = 1.0
    shots = {
        "1_ranking": RankingView(state, games),
        "2_similarity_map": sim,
        "3_comparable_games": ComparableView(state, games),
        "4a_lifecycle_calendar": LifecycleView(state, games),
        "4b_lifecycle_aligned": life_aligned,
        "5_expected_vs_actual": ExpectedView(state, games),
    }
    for name, view in shots.items():
        fig = Figure(figsize=(12, 7.5), dpi=110, layout="constrained")
        view.plot(fig, df)
        fig.savefig(OUT / f"{name}.png")
        print("saved", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
