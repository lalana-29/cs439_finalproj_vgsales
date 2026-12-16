"""Print the expected-vs-actual model's main findings, for the presentation slides.

Run from the project folder:  python findings.py
Uses the same model and filters as the app's default view (global sales, years up to 2015).
"""
import numpy as np

from analysis.model import fit_expected_sales
from data.loader import load_games
from views.lifecycle import DATA_LAST_FULL_YEAR
from views.comparable import MONTHS

games = load_games()
games = games[games["year"] <= DATA_LAST_FULL_YEAR]
fit, r2 = fit_expected_sales(games.assign(sales=games["global_sales"]))
mult = lambda log_effect: np.exp(log_effect)          # log effect -> "x1.4" style multiplier


def pct(m):
    return f"{(m - 1) * 100:+.0f}%"


print("=" * 60)
print("DATA")
print(f"  games (up to {DATA_LAST_FULL_YEAR}):        {len(games):,}")
print(f"  with a critic score:        {games['critic_score'].notna().sum():,} "
      f"({games['critic_score'].notna().mean():.0%})")
print(f"  used by the model:          {len(fit):,}")
print(f"  model R² (log sales):       {r2:.2f}   <- share of variation in sales the model explains")

print("\nCRITIC SCORE")
coef = np.polyfit(fit["critic_score"], fit["contrib_critic_score"], 1)[0]
print(f"  +10 critic points -> expected sales x{mult(10 * coef):.2f} ({pct(mult(10 * coef))}), "
      "other factors equal")

print("\nRELEASE MONTH (vs. an average month)")
m = fit.groupby("month")["contrib_month"].mean().apply(mult)
for month, v in m.sort_values(ascending=False).items():
    print(f"  {MONTHS[int(month) - 1]}  x{v:.2f} ({pct(v)})")

print("\nGENRE (vs. an average genre, same score/platform/month)")
g = fit.groupby("genre")["contrib_genre"].mean().apply(mult).sort_values(ascending=False)
for genre, v in g.items():
    print(f"  {genre:<14} x{v:.2f} ({pct(v)})")

print("\nPLATFORM, top 5 and bottom 5 (vs. average)")
p = fit.groupby("platform")["contrib_platform"].mean().apply(mult).sort_values(ascending=False)
for plat, v in list(p.head(5).items()) + [("...", None)] + list(p.tail(5).items()):
    print("  ..." if v is None else f"  {plat:<6} x{v:.2f} ({pct(v)})")

print("\nHOW WELL THE MODEL WORKS PER GENRE (within-genre R², 30+ games)")
for genre, d in sorted(fit.groupby("genre"), key=lambda x: -len(x[1])):
    if len(d) >= 30:
        r = np.corrcoef(np.log(d["sales"]), np.log(d["predicted"]))[0, 1]
        print(f"  {genre:<14} {len(d):>5} games   R² = {r * r:.2f}")

print("\nPUBLISHERS (20+ scored games): actual sales / expected")
pub = fit.groupby("publisher").agg(actual=("sales", "sum"), expected=("predicted", "sum"),
                                   n=("sales", "size"))
pub = pub[pub["n"] >= 20].assign(ratio=lambda d: d["actual"] / d["expected"]).sort_values("ratio")
print("  beat expectations most:")
for name, r in pub.tail(5).iloc[::-1].iterrows():
    print(f"    {name[:30]:<30} x{r['ratio']:.2f}  ({int(r['n'])} games)")
print("  missed expectations most:")
for name, r in pub.head(5).iterrows():
    print(f"    {name[:30]:<30} x{r['ratio']:.2f}  ({int(r['n'])} games)")

print("\nGAMES: biggest surprises (actual - expected, millions)")
fit["diff"] = fit["sales"] - fit["predicted"]
for label, part in [("over", fit.nlargest(5, "diff")), ("under", fit.nsmallest(5, "diff"))]:
    print(f"  sold {'more' if label == 'over' else 'less'} than expected:")
    for _, r in part.iterrows():
        print(f"    {r['name'][:34]:<34} {r['platform']:<5} expected {r['predicted']:.2f}M, "
              f"actual {r['sales']:.2f}M")
print("=" * 60)