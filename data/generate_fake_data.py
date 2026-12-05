"""Generate a FAKE merged dataset with the same columns we expect from the real merge.

The real pipeline will join:
  - vgsales (anandshaw2001): name, platform, year, genre, publisher, regional sales
  - VGChartz (gsimonx37): critic_score, release_date, developer
Once that merge exists, drop its output at data/games.csv and delete this script's output.

Run:  python data/generate_fake_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from platforms import PLATFORMS

RNG = np.random.default_rng(42)
OUT = Path(__file__).with_name("games.csv")

GENRES = ["Action", "Adventure", "Fighting", "Platform", "Puzzle", "Racing",
          "Role-Playing", "Shooter", "Simulation", "Sports", "Strategy", "Misc"]
# log-scale sales effect per genre, plus regional taste (share of sales by NA/EU/JP/Other)
GENRE_EFFECT = {"Action": .25, "Adventure": -.35, "Fighting": -.05, "Platform": .2, "Puzzle": -.3,
                "Racing": .05, "Role-Playing": .15, "Shooter": .35, "Simulation": -.1,
                "Sports": .2, "Strategy": -.4, "Misc": -.05}
REGION_MIX = {"Role-Playing": [.35, .25, .32, .08], "Shooter": [.55, .33, .03, .09],
              "Sports": [.52, .33, .05, .10], "Strategy": [.40, .35, .18, .07]}
DEFAULT_MIX = [.48, .30, .12, .10]
PUBLISHERS = ["Nintendo", "Electronic Arts", "Activision", "Sony", "Ubisoft", "Take-Two",
              "Sega", "Capcom", "Bandai Namco", "Square Enix", "Konami", "THQ", "Microsoft",
              "Warner Bros", "Small Indie Co"]
DEVELOPERS = ["Studio North", "Blue Harbor", "Pixel Forge", "Red Lantern", "Iron Owl",
              "Moonlit Games", "Kite Interactive", "Granite Labs", "Tidewater", "Copperhead"]
WORDS_A = ["Shadow", "Crystal", "Iron", "Neon", "Star", "Dragon", "Rogue", "Thunder", "Silent",
           "Hyper", "Lost", "Ultra", "Pixel", "Galaxy", "Wild", "Frozen", "Royal", "Turbo"]
WORDS_B = ["Quest", "Legends", "Racer", "Tactics", "Odyssey", "Arena", "Kingdom", "Protocol",
           "Frontier", "Saga", "Strike", "League", "Chronicles", "Rush", "Tales", "Island"]
SUFFIX = ["", "", "", " II", " III", " 4", " HD", " Remix", " World", " Deluxe"]
# November/December releases sell more; summer less
MONTH_EFFECT = np.array([-.15, -.1, .0, -.05, -.1, -.15, -.2, -.1, .05, .1, .35, .25])


def lifecycle_weight(years_since_launch: int, life: int) -> float:
    """Release volume ramps up, peaks around year 3, fades after the console's life."""
    x = years_since_launch
    return max(0.05, np.exp(-((x - 3) ** 2) / (2 * (life / 2.2) ** 2)))


def make_name(i: int) -> str:
    return f"{RNG.choice(WORDS_A)} {RNG.choice(WORDS_B)}{RNG.choice(SUFFIX)}"


def main(n_games: int = 6000) -> None:
    plats = list(PLATFORMS)
    rows = []
    for i in range(n_games):
        p = RNG.choice(plats, p=np.array([PLATFORMS[q]["share"] for q in plats]) / sum(PLATFORMS[q]["share"] for q in plats))
        meta = PLATFORMS[p]
        span = np.arange(0, meta["life"] + 3)
        w = np.array([lifecycle_weight(x, meta["life"]) for x in span]); w /= w.sum()
        yrs_in = int(RNG.choice(span, p=w))
        year = meta["launch"] + yrs_in
        if year > 2020:
            continue
        genre = RNG.choice(GENRES)
        month = int(RNG.choice(12, p=np.array([5, 5, 7, 6, 6, 6, 5, 7, 10, 12, 18, 13]) / 100)) + 1
        score = float(np.clip(RNG.normal(72, 11), 25, 98))
        # lifecycle effect on per-game sales differs by console "shape"
        late_penalty = meta["tail"] * max(0, yrs_in - 3)
        log_sales = (np.log(0.25) + GENRE_EFFECT[genre] + 0.045 * (score - 72) + MONTH_EFFECT[month - 1]
                     + meta["base"] - late_penalty + RNG.normal(0, 0.85))
        total = float(np.exp(log_sales))
        mix = np.array(REGION_MIX.get(genre, DEFAULT_MIX)) * RNG.uniform(0.7, 1.3, 4)
        mix /= mix.sum()
        na, eu, jp, other = (total * mix).round(2)
        rows.append({
            "name": make_name(i), "platform": p, "year": year, "genre": genre,
            "publisher": RNG.choice(PUBLISHERS), "developer": RNG.choice(DEVELOPERS),
            "na_sales": na, "eu_sales": eu, "jp_sales": jp, "other_sales": other,
            "global_sales": round(na + eu + jp + other, 2),
            # ~35% of games won't match a critic score in the real merge
            "critic_score": round(score) if RNG.random() > 0.35 else np.nan,
            "release_date": f"{year}-{month:02d}-{int(RNG.integers(1, 28)):02d}",
        })
    df = pd.DataFrame(rows)
    df = df[df["global_sales"] >= 0.01]
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} fake games to {OUT}")


if __name__ == "__main__":
    main()
