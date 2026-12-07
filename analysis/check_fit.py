import numpy as np
from data.loader import load_games
from analysis.model import fit_expected_sales

games = load_games()
fit, r2 = fit_expected_sales(games.assign(sales=games["global_sales"]))
print(f"Overall R²: {r2:.2f}  ({len(fit)} games with scores)\n")

rows = []
for genre, d in fit.groupby("genre"):
    if len(d) >= 30:   # skip genres with too few games to judge
        r = np.corrcoef(np.log(d["sales"]), np.log(d["predicted"]))[0, 1]
        rows.append((genre, len(d), r ** 2))
for genre, n, r2g in sorted(rows, key=lambda x: -x[2]):
    print(f"{genre:<14} {n:>5} games   R² = {r2g:.2f}")