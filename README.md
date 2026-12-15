# Video Game Sales Explorer

CS 43900 final project (Fall 2026): an interactive desktop app for exploring about 16,000 video game releases, combining regional sales figures with critic scores. It is built around two users:

- **Players:** what should I play next, and which well-reviewed games did most people overlook?
- **Studios and publishers:** how did comparable past games sell, and where in a console's life is a release likely to do well?

Built with Python, Tkinter (window, tabs, controls) and matplotlib (charts). A filter panel on the left (years, platforms, genres, sales region) applies to every tab.

**Team:** Alex Davison, Riadh Alhumaidan, Austin Rawlins, William Ruan, Tommy Caragol

## Requirements

- Python 3.10 or newer
- Tkinter (included with most Python installs; on Linux: `sudo apt install python3-tk`)
- The packages in `requirements.txt`: matplotlib, NumPy, pandas, scikit-learn

## Run it

From the project folder:

```bash
pip install -r requirements.txt
python app.py
```

On Windows, if `pip` is not recognized, use `python -m pip install -r requirements.txt`.

The first launch takes about a minute while the similarity map layout is computed. It is saved to `data/similarity_layout.npz`, so later launches are fast.

Optional: `python snapshot.py` saves an image of every view to `screenshots/` without opening the window.

## Views

| Tab | For | What it does |
|---|---|---|
| Weighted ranking | Players | Drag weights for reviews, popularity, recency and favorite genres (or pick a preset) and the top 15 games re-rank live, with each score broken down per criterion |
| Similarity map | Players | Games placed by similarity (t-SNE); click or search a game to see its 8 nearest neighbors |
| Comparable games | Studios | Describe a planned game and see how similar past games actually sold, as a range of outcomes |
| Console lifecycle | Studios | Sales per console over time; toggle between calendar years and years since launch; click a line to highlight it, hover for each year's top games |
| Expected vs actual | Both | A regression predicts sales from critic score, genre, platform and release month; shows which games and publishers beat or missed expectations |

## Project layout

```
app.py                 main window: filter panel + tabs
state.py               shared filters (years, platforms, genres, sales region)
snapshot.py            saves a PNG of every view without opening the window
data/
  games.csv               merged dataset the app reads
  merge_datasets.py       builds games.csv from the two Kaggle datasets
  loader.py               loads games.csv and adds derived columns
  platforms.py            console launch years, successors, maker colors
analysis/
  model.py                expected-vs-actual regression model
views/
  base.py                 shared base class for every tab + hover tooltip helper
  ranking.py              weighted ranking
  similarity.py           similarity map
  comparable.py           comparable-games explorer
  lifecycle.py            console lifecycle
  expected.py             expected vs actual
```

## Data

`data/games.csv` (about 8 MB) is included, so no download is needed to run the app.

It merges two public Kaggle datasets, both originally scraped from VGChartz:

- Video Game Sales by anandshaw2001: https://www.kaggle.com/datasets/anandshaw2001/video-game-sales (sales by region, used as the source of truth for sales)
- VGChartz by gsimonx37: https://www.kaggle.com/datasets/gsimonx37/vgchartz (critic scores, release dates, developers)

To rebuild `games.csv` from the original files:

```bash
python data/merge_datasets.py path/to/vgsales.csv path/to/vgchartz.csv
```

The script prints a match report and writes games it could not match to `data/unmatched_games.csv`.

**Data limits:** coverage is complete only through 2015 (2016 is partial), so the app defaults to years up to 2015. Only about a quarter of games have a critic score.
