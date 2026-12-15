# Video game sales explorer

CS 43900 final project. Python + matplotlib desktop app (Tkinter window) for digging through ~16k video game releases: sales by region plus critic scores. One tab per view, shared filters on the left.

Built for two kinds of people: players figuring out what to play next, and studios figuring out what to make and when to release it.

By Alex Davison, Riadh Alhumaidan, Austin Rawlins, William Ruan and Tommy Caragol.

## Run it

```bash
pip install -r requirements.txt
python app.py                        # opens the app
python snapshot.py                   # optional: saves a PNG of every view to screenshots/
```

Needs Python 3.10+. Tkinter ships with most Python installs; on Linux you may need `sudo apt install python3-tk`.
On Windows, if `pip` isn't recognized, try `python -m pip install -r requirements.txt`.

First launch takes about a minute because the similarity map gets computed. It's saved to `data/similarity_layout.npz`, so after that it's fast.

## The tabs

- **Ranking** (players): drag the weights for reviews, popularity, recency and favorite genres, or pick a preset, and the top 15 re-ranks live. Each game's bar shows why it ranks where it does.
- **Similarity map** (players): similar games sit close together. Click or search a game to get its 8 nearest neighbors.
- **Comparable games** (studios): describe a game you're planning and see how similar past games actually sold, as a range instead of one average.
- **Console lifecycle** (studios): sales per console over time. Toggle between calendar years and years since launch, click a line to highlight it, hover a point for that year's top games.
- **Expected vs actual** (both): a regression predicts sales from critic score, genre, platform and release month. The fun part is which games and publishers beat or missed it.

## Layout

```
app.py                 main window: filter panel + tabs
state.py               shared filters (years, platforms, genres, sales region)
snapshot.py            render every view to PNG without the GUI
data/
  games.csv               the merged dataset the app reads
  merge_datasets.py       merges the two Kaggle datasets into games.csv
  loader.py               loads games.csv, adds derived columns
  platforms.py            console launch years, successors, maker colors
analysis/
  model.py                expected-vs-actual regression
views/
  base.py                 BaseView + hover tooltip helper
  ranking.py              weighted ranking
  similarity.py           similar-games map + neighbors
  comparable.py           comparable-games explorer
  lifecycle.py            console lifecycle
  expected.py             expected vs actual sales
```

Every view has two parts: `build_controls(frame)` (Tk widgets for that tab) and `plot(fig, df)` (pure matplotlib). `df` is already filtered by the shared filters.

## Data

`data/games.csv` is already in the repo (~8 MB), so you don't need to download anything to run the app.

It's a merge of two Kaggle datasets, both scraped from VGChartz:
- [Video Game Sales](https://www.kaggle.com/datasets/anandshaw2001/video-game-sales) (anandshaw2001): sales by region. We trust these numbers.
- [VGChartz](https://www.kaggle.com/datasets/gsimonx37/vgchartz) (gsimonx37): we only take critic scores, release dates and developers from this one.

To rebuild it yourself:

```bash
python data/merge_datasets.py path/to/vgsales.csv path/to/vgchartz.csv
```

It prints a match report and dumps anything it couldn't match into `data/unmatched_games.csv`.

Heads up: the data is only complete through 2015 (2016 is partial), so the app stops there by default. Only about a quarter of games have a critic score.
