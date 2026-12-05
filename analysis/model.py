"""Expected-vs-actual sales model (placeholder version).

Linear regression on log(sales) with: critic score, genre, platform, release month.
Returns each game's predicted sales plus how much each factor pushed the prediction
up or down, so the UI can show a "why the model expected this" breakdown.

TODO (final version): run this offline in the data pipeline and save predictions to CSV,
check fit per genre, try adding publisher, report R^2 honestly in the progress report.
"""
import numpy as np
import pandas as pd

FACTORS = ["critic_score", "genre", "platform", "month"]


def fit_expected_sales(df: pd.DataFrame, sales_col: str = "sales") -> tuple[pd.DataFrame, float]:
    d = df[df["critic_score"].notna() & df["month"].notna() & (df[sales_col] > 0)].copy()
    if len(d) < 30:
        return d.assign(predicted=np.nan, residual=np.nan), float("nan")

    y = np.log(d[sales_col].to_numpy())
    score = d["critic_score"].to_numpy(float)
    score_c = score - score.mean()
    blocks = {"critic_score": score_c[:, None]}
    names = {"critic_score": ["critic_score"]}
    for col in ["genre", "platform", "month"]:
        dummies = pd.get_dummies(d[col].astype(str), prefix=col, drop_first=True, dtype=float)
        blocks[col] = dummies.to_numpy()
        names[col] = list(dummies.columns)

    X = np.column_stack([np.ones(len(d))] + [blocks[f] for f in FACTORS])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred_log = X @ coef

    # per-factor contribution (in log space), centered so "0" means average for that factor
    i = 1
    for f in FACTORS:
        k = blocks[f].shape[1]
        contrib = blocks[f] @ coef[i:i + k]
        d[f"contrib_{f}"] = contrib - contrib.mean()
        i += k
    # exp(predicted log) underestimates the average; "smearing" factor corrects it
    # (otherwise sums, e.g. per publisher, are all biased low)
    r2 = 1 - np.sum((y - pred_log) ** 2) / np.sum((y - y.mean()) ** 2)
    smear = np.mean(np.exp(y - pred_log))
    pred_log = pred_log + np.log(smear)
    d["baseline_log"] = pred_log - d[[f"contrib_{f}" for f in FACTORS]].sum(axis=1)
    d["predicted"] = np.exp(pred_log)
    d["residual"] = d[sales_col] - d["predicted"]
    d["log_ratio"] = y - pred_log
    return d, float(r2)
