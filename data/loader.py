"""Load the merged games table and add derived columns every view uses."""
from pathlib import Path

import pandas as pd

from data.platforms import PLATFORMS

CSV = Path(__file__).with_name("games.csv")
REGIONS = {"Global": "global_sales", "North America": "na_sales", "Europe": "eu_sales",
           "Japan": "jp_sales", "Other": "other_sales"}


def load_games(path: Path = CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python data/generate_fake_data.py")
    df = pd.read_csv(path)
    df = df[df["platform"].isin(PLATFORMS)].copy()   # TODO: decide what to do with PC / older consoles
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["month"] = df["release_date"].dt.month
    df["launch"] = df["platform"].map(lambda p: PLATFORMS[p]["launch"])
    df["years_since_launch"] = df["year"] - df["launch"]
    df["maker"] = df["platform"].map(lambda p: PLATFORMS[p]["maker"])
    df["has_score"] = df["critic_score"].notna()
    return df.reset_index(drop=True)
