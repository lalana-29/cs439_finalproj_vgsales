"""Merge the two Kaggle datasets into data/games.csv (the file the app reads).

  vgsales.csv  (anandshaw2001): Rank, Name, Platform, Year, Genre, Publisher,
                                NA_Sales, EU_Sales, JP_Sales, Other_Sales, Global_Sales
  vgchartz CSV (gsimonx37):     name, date, platform, publisher, developer, shipped, total,
                                america, europe, japan, other, vgc, critic, user

Sales numbers come from vgsales (more reliable). From VGChartz we only take:
critic score, release date, developer.

Run (from the project folder):
  python data/merge_datasets.py path/to/vgsales.csv path/to/vgchartz.csv
  python data/merge_datasets.py vgsales.csv vgchartz.csv --no-fuzzy     # faster, exact matches only

Outputs:
  data/games.csv            merged table for the app
  data/unmatched_games.csv  vgsales games that found no VGChartz match (spot-check these!)
  printed match-rate report (good numbers for the presentation)
"""
import argparse
import re
import unicodedata
from difflib import get_close_matches
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
FUZZY_CUTOFF = 0.92   # 0-1; higher = stricter. Check unmatched/fuzzy results if you change it.


def clean_name(s: str) -> str:
    """'Pokémon: Red/Blue™' -> 'pokemon red blue' so small differences don't block a match."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[™®©]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_vgsales(path):
    v = pd.read_csv(path)
    v = v.rename(columns={"Name": "name", "Platform": "platform", "Year": "year", "Genre": "genre",
                          "Publisher": "publisher", "NA_Sales": "na_sales", "EU_Sales": "eu_sales",
                          "JP_Sales": "jp_sales", "Other_Sales": "other_sales", "Global_Sales": "global_sales"})
    v["year"] = pd.to_numeric(v["year"], errors="coerce")
    before = len(v)
    v = v.dropna(subset=["year", "name", "platform"])
    v["year"] = v["year"].astype(int)
    print(f"vgsales: {before} rows, {before - len(v)} dropped (missing year/name/platform)")
    v["key"] = v["name"].map(clean_name)
    return v


def load_vgchartz(path):
    c = pd.read_csv(path)
    before = len(c)
    c = c[~c["platform"].isin(["All", "Series"])].copy()      # summary rows, not individual releases
    c["critic"] = pd.to_numeric(c["critic"], errors="coerce")
    # VGChartz critic scores are usually out of 10; the app expects 0-100
    if c["critic"].max() <= 10:
        c["critic"] = c["critic"] * 10
    c["date"] = pd.to_datetime(c["date"], errors="coerce")
    c["key"] = c["name"].map(clean_name)
    # if the same game+platform appears twice, keep the row with the most info
    c["_info"] = c[["critic", "date", "developer"]].notna().sum(axis=1)
    c = c.sort_values("_info", ascending=False).drop_duplicates(["key", "platform"])
    print(f"VGChartz: {before} rows, {len(c)} individual game+platform releases kept")
    return c[["key", "platform", "critic", "date", "developer"]]


def fuzzy_match(unmatched, vgc):
    """For each unmatched game, look for a very similar name on the SAME platform."""
    by_plat = {p: g for p, g in vgc.groupby("platform")}
    found = {}
    for idx, row in unmatched.iterrows():
        cands = by_plat.get(row["platform"])
        if cands is None:
            continue
        hit = get_close_matches(row["key"], cands["key"].tolist(), n=1, cutoff=FUZZY_CUTOFF)
        if hit:
            found[idx] = hit[0]
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vgsales")
    ap.add_argument("vgchartz")
    ap.add_argument("--no-fuzzy", action="store_true")
    args = ap.parse_args()

    v = load_vgsales(args.vgsales)
    c = load_vgchartz(args.vgchartz)

    # platform codes that don't appear in both files can never match: worth knowing
    only_v = sorted(set(v["platform"]) - set(c["platform"]))
    if only_v:
        print(f"⚠ platforms in vgsales but not VGChartz (will never match): {only_v}")

    # 1) exact match on cleaned name + platform
    m = v.merge(c, on=["key", "platform"], how="left", indicator=True)
    m["match"] = m["_merge"].map({"both": "exact", "left_only": "none"}).astype(str)
    m = m.drop(columns="_merge")
    print(f"exact matches: {(m['match'] == 'exact').sum()} / {len(m)}")

    # 2) fuzzy match for the rest
    if not args.no_fuzzy:
        print("fuzzy matching the rest (can take a minute)...")
        todo = m[m["match"] == "none"]
        found = fuzzy_match(todo, c)
        lookup = c.set_index(["key", "platform"])
        for idx, ckey in found.items():
            row = lookup.loc[(ckey, m.at[idx, "platform"])]
            m.loc[idx, ["critic", "date", "developer"]] = [row["critic"], row["date"], row["developer"]]
            m.at[idx, "match"] = "fuzzy"
        print(f"fuzzy matches: {len(found)}")

    # sanity check: matched release year far from vgsales year usually means a wrong match
    yr_gap = (m["date"].dt.year - m["year"]).abs()
    suspicious = m[yr_gap > 1]
    if len(suspicious):
        print(f"⚠ {len(suspicious)} matches have release dates >1 year off from vgsales; "
              "dropping their date/score (likely a remaster or wrong match)")
        m.loc[suspicious.index, ["critic", "date", "developer"]] = None
        m.loc[suspicious.index, "match"] = "rejected"

    out = pd.DataFrame({
        "name": m["name"], "platform": m["platform"], "year": m["year"], "genre": m["genre"],
        "publisher": m["publisher"], "developer": m["developer"],
        "na_sales": m["na_sales"], "eu_sales": m["eu_sales"], "jp_sales": m["jp_sales"],
        "other_sales": m["other_sales"], "global_sales": m["global_sales"],
        "critic_score": m["critic"].round(),
        "release_date": pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d"),
    })
    out.to_csv(HERE / "games.csv", index=False)
    m[m["match"] != "exact"][["name", "platform", "year", "match"]].to_csv(HERE / "unmatched_games.csv", index=False)

    # report
    n = len(out)
    print("\n===== MATCH REPORT =====")
    print(f"games:                 {n}")
    print(f"matched to VGChartz:   {m['match'].isin(['exact', 'fuzzy']).sum()} ({m['match'].isin(['exact', 'fuzzy']).mean():.0%})")
    print(f"have critic score:     {out['critic_score'].notna().sum()} ({out['critic_score'].notna().mean():.0%})")
    print(f"have release date:     {out['release_date'].notna().sum()} ({out['release_date'].notna().mean():.0%})")
    print("\ncritic score coverage by platform (top 15 by game count):")
    cov = out.groupby("platform").agg(games=("name", "size"), with_score=("critic_score", lambda s: s.notna().mean()))
    print(cov.sort_values("games", ascending=False).head(15).to_string(formatters={"with_score": "{:.0%}".format}))
    print(f"\nwrote {HERE / 'games.csv'}")
    print(f"wrote {HERE / 'unmatched_games.csv'} (open it and spot-check a few)")


if __name__ == "__main__":
    main()