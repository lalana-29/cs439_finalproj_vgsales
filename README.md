# Video game sales explorer (work in progress)

Python + matplotlib desktop app (Tkinter window). One tab per view, shared filters on the left.
**Currently running on fake data** with the same columns the real merged dataset will have.

## Run it

```bash
pip install -r requirements.txt
python data/generate_fake_data.py   # creates data/games.csv (skip once the real merge exists)
python app.py                        # opens the app
python snapshot.py                   # optional: saves a PNG of every view to screenshots/
```

Tkinter ships with most Python installs. On Linux you may need `sudo apt install python3-tk`.

## Layout

```
app.py                 main window: filter panel + tabs
state.py               shared filters (years, platforms, genres, sales region)
snapshot.py            render every view to PNG without the GUI
data/
  generate_fake_data.py   FAKE dataset (delete once the real merge is ready)
  loader.py               loads data/games.csv, adds derived columns
  platforms.py            console launch years, successors, maker colors
analysis/
  model.py                expected-vs-actual regression (placeholder)
views/
  base.py                 BaseView + hover tooltip helper
  ranking.py              players: weighted ranking + hidden gems          (Austin)
  similarity.py           players: similar-games map + neighbors          (William)
  comparable.py           studios: comparable-games explorer              (Tommy)
  lifecycle.py            console lifecycle, calendar <-> aligned animation (Riadh)
  expected.py             expected vs actual sales                        (Alex)
```

Every view has two parts: `build_controls(frame)` (Tk widgets for that tab) and
`plot(fig, df)` (pure matplotlib). `df` is already filtered by the shared filters and has a
`sales` column for the selected region. Call `self.redraw()` after changing a setting.

## Swapping in the real data

The merge script should write `data/games.csv` with these columns:

`name, platform, year, genre, publisher, developer, na_sales, eu_sales, jp_sales,
other_sales, global_sales, critic_score (blank if no match), release_date (YYYY-MM-DD)`

Platform codes must match the keys in `data/platforms.py` (PS2, X360, Wii, …). Other platforms are
dropped for now.

## Status

**Working (basic versions)**
- Shared filters (years, platforms, genres, region) applied to every tab
- Zoom/pan toolbar and hover tooltips on all charts
- Ranking: weight sliders, favorite genres, contribution-per-criterion bars, "hidden gems" toggle
- Similarity map: genre clusters, search or click a game to see its 8 nearest neighbors
- Comparables: describe a planned game, see the sales spread of similar games, relaxed matching
  when too few match, lifecycle context panel
- Lifecycle: per-game or total sales, animated switch between calendar and launch-aligned layout,
  successor-launch markers
- Expected vs actual: regression model, scatter, biggest surprises, per-game factor breakdown,
  group by publisher

**Still to do** (also listed at the top of each view file)
- Data merge (real `games.csv`), match-rate report, decide on PC/older consoles
- Move model fitting offline; check fit per genre; hidden gems should use model residuals
- Similarity map: real 2D layout (t-SNE/UMAP), better features (developer, franchise)
- Linking between tabs (click a game anywhere → selected everywhere)
- Lifecycle: top-game dots, brush a lifecycle range to filter, front-loaded vs long-tail metric
- Comparables: choose which criteria must match, compare two plans, regional breakdown
- Expected vs actual: group by genre/platform
- Platform library comparison for players
