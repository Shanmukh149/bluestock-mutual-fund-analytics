import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Paths
DB_PATH = Path("bluestock_mf.db")
OUT_DIR = Path("reports")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RF_ANNUAL = 0.065  # 6.5% RBI repo rate proxy
TRADING_DAYS = 252

# Load data from SQLite
conn = sqlite3.connect(DB_PATH)
nav_df = pd.read_sql_query("SELECT amfi_code, date, nav FROM fact_nav ORDER BY amfi_code, date", conn)
fund_df = pd.read_sql_query("SELECT amfi_code, scheme_name, fund_house, category, plan, expense_ratio_pct FROM dim_fund", conn)
bench_df = pd.read_sql_query("SELECT * FROM benchmark_indices", conn)
conn.close()

nav_df["date"] = pd.to_datetime(nav_df["date"])
bench_df["date"] = pd.to_datetime(bench_df["date"])

# Pivot NAVs so each column is one scheme
nav_wide = nav_df.pivot(index="date", columns="amfi_code", values="nav").sort_index()

# ---------------------------------------------------------
# 1. Daily Returns for all 40 schemes
# ---------------------------------------------------------
daily_returns = nav_wide.pct_change().dropna(how="all")

print("1. Daily Returns Summary (all 40 schemes):")
all_rets = daily_returns.stack()
print(f"   Observations : {len(all_rets):,}")
print(f"   Mean         : {all_rets.mean():.5f}")
print(f"   Std Dev      : {all_rets.std():.5f}")
print(f"   Min / Max    : {all_rets.min():.4f} / {all_rets.max():.4f}")

# ---------------------------------------------------------
# 2. CAGR (1yr, 3yr, 5yr)
# ---------------------------------------------------------
def calc_cagr(series, years):
    s = series.dropna()
    if len(s) < 2:
        return np.nan
    end_date = s.index[-1]
    target_start = end_date - pd.DateOffset(years=years)
    # Use the first available date on or after target_start
    window = s[s.index >= target_start]
    if len(window) < 2 or (window.index[0] - target_start).days > 45:
        return np.nan
    actual_years = (window.index[-1] - window.index[0]).days / 365.25
    if actual_years <= 0:
        return np.nan
    return (window.iloc[-1] / window.iloc[0]) ** (1 / actual_years) - 1

cagr_rows = []
for code in nav_wide.columns:
    s = nav_wide[code]
    cagr_rows.append({
        "amfi_code": code,
        "cagr_1yr_pct": round(calc_cagr(s, 1) * 100, 2) if pd.notna(calc_cagr(s, 1)) else np.nan,
        "cagr_3yr_pct": round(calc_cagr(s, 3) * 100, 2) if pd.notna(calc_cagr(s, 3)) else np.nan,
        "cagr_5yr_pct": round(calc_cagr(s, 5) * 100, 2) if pd.notna(calc_cagr(s, 5)) else np.nan,
    })
cagr_df = pd.DataFrame(cagr_rows)

# ---------------------------------------------------------
# 3. Sharpe Ratio & 4. Sortino Ratio
# ---------------------------------------------------------
rf_daily = RF_ANNUAL / TRADING_DAYS
ratio_rows = []

for code in daily_returns.columns:
    r = daily_returns[code].dropna()
    if len(r) < 30:
        continue
    excess = r - rf_daily
    sharpe = (excess.mean() / r.std()) * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan

    downside = r[r < 0]
    downside_std = downside.std()
    sortino = (excess.mean() / downside_std) * np.sqrt(TRADING_DAYS) if len(downside) > 1 and downside_std > 0 else np.nan

    ratio_rows.append({
        "amfi_code": code,
        "ann_volatility_pct": round(r.std() * np.sqrt(TRADING_DAYS) * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
    })

ratios_df = pd.DataFrame(ratio_rows)

# ---------------------------------------------------------
# 5. Alpha & Beta vs Nifty 100 (using scipy.stats.linregress)
# ---------------------------------------------------------
# Handle both wide and long benchmark_indices layouts
if "index_name" in bench_df.columns or "benchmark" in bench_df.columns:
    name_col = "index_name" if "index_name" in bench_df.columns else "benchmark"
    val_col = [c for c in bench_df.columns if c not in ("date", name_col)][0]
    bench_wide = bench_df.pivot(index="date", columns=name_col, values=val_col).sort_index()
else:
    bench_wide = bench_df.set_index("date").sort_index()

nifty100_col = [c for c in bench_wide.columns if "100" in str(c)][0]
nifty50_col = [c for c in bench_wide.columns if "50" in str(c) and "100" not in str(c) and "500" not in str(c)][0]

bench_returns = bench_wide.pct_change().dropna(how="all")
n100_ret = bench_returns[nifty100_col].dropna()
n50_ret = bench_returns[nifty50_col].dropna()

ab_rows = []
for code in daily_returns.columns:
    combined = pd.concat([daily_returns[code], n100_ret], axis=1, join="inner").dropna()
    combined.columns = ["fund", "bench"]
    if len(combined) < 30:
        continue
    res = stats.linregress(combined["bench"], combined["fund"])
    te_n100 = (combined["fund"] - combined["bench"]).std() * np.sqrt(TRADING_DAYS)

    combined_50 = pd.concat([daily_returns[code], n50_ret], axis=1, join="inner").dropna()
    combined_50.columns = ["fund", "bench"]
    te_n50 = (combined_50["fund"] - combined_50["bench"]).std() * np.sqrt(TRADING_DAYS)

    ab_rows.append({
        "amfi_code": code,
        "alpha_annual": round(res.intercept * TRADING_DAYS, 4),
        "alpha_annual_pct": round(res.intercept * TRADING_DAYS * 100, 2),
        "beta": round(res.slope, 3),
        "r_squared": round(res.rvalue ** 2, 3),
        "p_value": round(res.pvalue, 5),
        "tracking_error_n100_pct": round(te_n100 * 100, 2),
        "tracking_error_n50_pct": round(te_n50 * 100, 2),
    })

alpha_beta_df = pd.DataFrame(ab_rows).merge(
    fund_df[["amfi_code", "scheme_name", "fund_house", "category"]], on="amfi_code", how="left"
)
alpha_beta_df = alpha_beta_df[[
    "amfi_code", "scheme_name", "fund_house", "category",
    "alpha_annual", "alpha_annual_pct", "beta", "r_squared", "p_value",
    "tracking_error_n100_pct", "tracking_error_n50_pct"
]].sort_values("alpha_annual", ascending=False)

alpha_beta_df.to_csv(OUT_DIR / "alpha_beta.csv", index=False)

# ---------------------------------------------------------
# 6. Maximum Drawdown & Worst Drawdown Date Range
# ---------------------------------------------------------
dd_rows = []
for code in nav_wide.columns:
    s = nav_wide[code].dropna()
    running_max = s.cummax()
    dd = s / running_max - 1
    trough_date = dd.idxmin()
    max_dd = dd.min()
    peak_date = s.loc[:trough_date].idxmax()

    dd_rows.append({
        "amfi_code": code,
        "max_drawdown_pct": round(max_dd * 100, 2),
        "dd_peak_date": peak_date.strftime("%Y-%m-%d"),
        "dd_trough_date": trough_date.strftime("%Y-%m-%d"),
    })

dd_df = pd.DataFrame(dd_rows)

# ---------------------------------------------------------
# 7. Fund Scorecard (0 - 100 Composite)
# ---------------------------------------------------------
# 30% 3yr return + 25% Sharpe + 20% Alpha + 15% Expense Ratio (inv) + 10% Max DD (inv)
scorecard = (
    fund_df
    .merge(cagr_df, on="amfi_code", how="left")
    .merge(ratios_df, on="amfi_code", how="left")
    .merge(alpha_beta_df[["amfi_code", "alpha_annual_pct", "beta", "tracking_error_n100_pct", "tracking_error_n50_pct"]], on="amfi_code", how="left")
    .merge(dd_df, on="amfi_code", how="left")
)

# Percentile ranks from 0 to 100 (higher = better)
scorecard["rank_3yr"] = scorecard["cagr_3yr_pct"].rank(pct=True) * 100
scorecard["rank_sharpe"] = scorecard["sharpe_ratio"].rank(pct=True) * 100
scorecard["rank_alpha"] = scorecard["alpha_annual_pct"].rank(pct=True) * 100
scorecard["rank_expense_inv"] = scorecard["expense_ratio_pct"].rank(pct=True, ascending=False) * 100
# Less negative max drawdown is better (e.g. -10% > -35%)
scorecard["rank_max_dd_inv"] = scorecard["max_drawdown_pct"].rank(pct=True, ascending=True) * 100

scorecard["composite_score"] = (
    0.30 * scorecard["rank_3yr"].fillna(scorecard["rank_3yr"].median())
    + 0.25 * scorecard["rank_sharpe"].fillna(scorecard["rank_sharpe"].median())
    + 0.20 * scorecard["rank_alpha"].fillna(scorecard["rank_alpha"].median())
    + 0.15 * scorecard["rank_expense_inv"].fillna(scorecard["rank_expense_inv"].median())
    + 0.10 * scorecard["rank_max_dd_inv"].fillna(scorecard["rank_max_dd_inv"].median())
).round(2)

scorecard = scorecard.sort_values("composite_score", ascending=False).reset_index(drop=True)
scorecard["overall_rank"] = scorecard.index + 1

scorecard.to_csv(OUT_DIR / "fund_scorecard.csv", index=False)

# ---------------------------------------------------------
# 8. 3-Year Benchmark Comparison Chart (Top 5 vs Nifty 50 & Nifty 100)
# ---------------------------------------------------------
top5 = scorecard.head(5)
end_dt = nav_wide.index.max()
start_dt = end_dt - pd.DateOffset(years=3)

plt.figure(figsize=(12, 6.5))

for _, row in top5.iterrows():
    code = row["amfi_code"]
    label = f"{row['scheme_name']} (Score: {row['composite_score']})"
    s = nav_wide.loc[start_dt:end_dt, code].dropna()
    norm = (s / s.iloc[0]) * 100
    plt.plot(norm.index, norm.values, linewidth=1.8, label=label)

n50_3y = bench_wide.loc[start_dt:end_dt, nifty50_col].dropna()
n100_3y = bench_wide.loc[start_dt:end_dt, nifty100_col].dropna()
plt.plot(n50_3y.index, (n50_3y / n50_3y.iloc[0]) * 100, linestyle="--", linewidth=2.0, color="black", label="Nifty 50")
plt.plot(n100_3y.index, (n100_3y / n100_3y.iloc[0]) * 100, linestyle=":", linewidth=2.0, color="dimgray", label="Nifty 100")

plt.title("3-Year Normalized Growth: Top 5 Mutual Funds vs Nifty 50 & Nifty 100 (Base = 100)")
plt.xlabel("Date")
plt.ylabel("Normalized Value (Base = 100)")
plt.legend(loc="upper left", fontsize=8.5)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "benchmark_comparison_3yr.png", dpi=150)
plt.close()

print("\nTop 5 Funds by Composite Scorecard:")
print(scorecard[["overall_rank", "scheme_name", "cagr_3yr_pct", "sharpe_ratio", "alpha_annual_pct", "max_drawdown_pct", "composite_score"]].head(5).to_string(index=False))
print("\nSaved:")
print("  - reports/alpha_beta.csv")
print("  - reports/fund_scorecard.csv")
print("  - reports/benchmark_comparison_3yr.png")
