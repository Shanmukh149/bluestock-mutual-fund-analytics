import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DB_PATH = Path("bluestock_mf.db")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RF_ANNUAL = 0.065  # 6.5% RBI repo rate proxy
TRADING_DAYS = 252
RF_DAILY = RF_ANNUAL / TRADING_DAYS

# Load cleaned tables from SQLite
conn = sqlite3.connect(DB_PATH)
nav_df = pd.read_sql_query("SELECT amfi_code, date, nav FROM fact_nav ORDER BY amfi_code, date", conn)
fund_df = pd.read_sql_query("SELECT amfi_code, scheme_name, fund_house, category, plan FROM dim_fund", conn)
tx_df = pd.read_sql_query("SELECT * FROM fact_transactions", conn)
perf_df = pd.read_sql_query("SELECT * FROM fact_performance", conn)
holdings_df = pd.read_sql_query("SELECT * FROM portfolio_holdings", conn)
conn.close()

nav_df["date"] = pd.to_datetime(nav_df["date"])
tx_df["transaction_date"] = pd.to_datetime(tx_df["transaction_date"])

# Pivot NAVs and calculate daily returns
nav_wide = nav_df.pivot(index="date", columns="amfi_code", values="nav").sort_index()
daily_returns = nav_wide.pct_change().dropna(how="all")

# ---------------------------------------------------------
# 1. Historical VaR (95%) & CVaR (Expected Shortfall)
# ---------------------------------------------------------
var_rows = []
for code in daily_returns.columns:
    r = daily_returns[code].dropna()
    if len(r) < 30:
        continue
    var_95 = np.percentile(r, 5)
    cvar_95 = r[r <= var_95].mean()
    var_rows.append({
        "amfi_code": code,
        "obs_days": len(r),
        "var_95_daily_pct": round(var_95 * 100, 3),
        "cvar_95_daily_pct": round(cvar_95 * 100, 3),
        "var_95_1lakh_inr": round(abs(var_95) * 100000, 2),
        "cvar_95_1lakh_inr": round(abs(cvar_95) * 100000, 2),
    })

var_df = pd.DataFrame(var_rows).merge(
    fund_df[["amfi_code", "scheme_name", "fund_house", "category", "plan"]],
    on="amfi_code", how="left"
).sort_values("var_95_daily_pct", ascending=True)

var_df.to_csv(REPORT_DIR / "var_cvar_report.csv", index=False)
print("1. Historical VaR (95%) & CVaR saved to reports/var_cvar_report.csv")
print("   Highest downside risk (most negative 95% VaR):")
print(var_df[["scheme_name", "var_95_daily_pct", "cvar_95_daily_pct"]].head(3).to_string(index=False))

# ---------------------------------------------------------
# 2. Rolling 90-Day Sharpe Ratio (5 Key Funds)
# ---------------------------------------------------------
# Pick top 5 funds from Day 3 scorecard if present, otherwise first 5
scorecard_path = REPORT_DIR / "fund_scorecard.csv"
if scorecard_path.exists():
    top5_codes = pd.read_csv(scorecard_path)["amfi_code"].head(5).tolist()
else:
    top5_codes = fund_df["amfi_code"].head(5).tolist()

name_map = dict(zip(fund_df["amfi_code"], fund_df["scheme_name"]))

plt.figure(figsize=(12, 6))
for code in top5_codes:
    if code not in daily_returns.columns:
        continue
    r = daily_returns[code].dropna()
    excess = r - RF_DAILY
    roll_sharpe = (excess.rolling(90).mean() / r.rolling(90).std()) * np.sqrt(TRADING_DAYS)
    plt.plot(roll_sharpe.index, roll_sharpe.values, linewidth=1.6, label=name_map.get(code, str(code)))

plt.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
plt.title("Rolling 90-Day Annualized Sharpe Ratio — Top 5 Mutual Funds")
plt.xlabel("Date")
plt.ylabel("Rolling 90-Day Sharpe Ratio")
plt.legend(loc="upper left", fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_DIR / "rolling_sharpe_chart.png", dpi=150)
plt.close()
print("\n2. Rolling 90-day Sharpe chart saved to reports/rolling_sharpe_chart.png")

# ---------------------------------------------------------
# 3. Investor Cohort Analysis (by first transaction year)
# ---------------------------------------------------------
inv_col = "investor_id" if "investor_id" in tx_df.columns else "folio_no"
tx_sorted = tx_df.sort_values("transaction_date")
first_year = tx_sorted.groupby(inv_col)["transaction_date"].min().dt.year.rename("cohort_year")
tx_cohort = tx_df.merge(first_year, on=inv_col, how="left")

# Average SIP amount, total invested, and top fund preference per cohort
cohort_summary = tx_cohort.groupby("cohort_year").agg(
    unique_investors=(inv_col, "nunique"),
    total_invested_inr=("amount_inr", "sum"),
    avg_tx_amount_inr=("amount_inr", "mean"),
).reset_index()

sip_cohort = tx_cohort[tx_cohort["transaction_type"] == "SIP"].groupby("cohort_year")["amount_inr"].mean().rename("avg_sip_inr")
top_fund_cohort = (
    tx_cohort.groupby(["cohort_year", "amfi_code"])["amount_inr"].sum()
    .reset_index()
    .sort_values(["cohort_year", "amount_inr"], ascending=[True, False])
    .groupby("cohort_year").first()[["amfi_code"]]
    .merge(fund_df[["amfi_code", "scheme_name"]], on="amfi_code", how="left")
)
cohort_summary = cohort_summary.merge(sip_cohort, on="cohort_year", how="left")
cohort_summary["top_fund"] = top_fund_cohort["scheme_name"].values
cohort_summary["total_invested_cr"] = (cohort_summary["total_invested_inr"] / 1e7).round(2)
cohort_summary["avg_sip_inr"] = cohort_summary["avg_sip_inr"].round(2)

cohort_summary.to_csv(REPORT_DIR / "investor_cohorts.csv", index=False)
print("\n3. Investor Cohort Analysis:")
print(cohort_summary[["cohort_year", "unique_investors", "avg_sip_inr", "total_invested_cr", "top_fund"]].to_string(index=False))

# ---------------------------------------------------------
# 4. SIP Continuity Analysis (6+ SIPs, flag gap > 35 days)
# ---------------------------------------------------------
sip_only = tx_df[tx_df["transaction_type"] == "SIP"].sort_values([inv_col, "transaction_date"])
sip_counts = sip_only.groupby(inv_col).size()
eligible_investors = sip_counts[sip_counts >= 6].index
sip_elig = sip_only[sip_only[inv_col].isin(eligible_investors)].copy()

sip_elig["gap_days"] = sip_elig.groupby(inv_col)["transaction_date"].diff().dt.days
continuity = sip_elig.groupby(inv_col).agg(
    sip_count=("transaction_date", "count"),
    avg_gap_days=("gap_days", "mean"),
    max_gap_days=("gap_days", "max")
).reset_index()
continuity["status"] = np.where(continuity["avg_gap_days"] > 35, "At-Risk", "Consistent")

total_elig = len(continuity)
at_risk = (continuity["status"] == "At-Risk").sum()
consistent_pct = ((total_elig - at_risk) / total_elig * 100) if total_elig > 0 else 0.0

print(f"\n4. SIP Continuity Analysis (6+ SIPs):")
print(f"   Eligible investors : {total_elig}")
print(f"   Consistent (<=35d) : {total_elig - at_risk} ({consistent_pct:.1f}%)")
print(f"   At-Risk (>35d)     : {at_risk} ({100 - consistent_pct:.1f}%)")
print(f"   Overall avg gap    : {continuity['avg_gap_days'].mean():.1f} days")

# ---------------------------------------------------------
# 6. Sector HHI Concentration (Herfindahl-Hirschman Index)
# ---------------------------------------------------------
h_cols = holdings_df.columns.tolist()
sec_col = [c for c in h_cols if "sector" in c.lower()][0]
wt_col = [c for c in h_cols if "weight" in c.lower() or "pct" in c.lower() or "alloc" in c.lower()][0]
fund_key = "amfi_code" if "amfi_code" in h_cols else [c for c in h_cols if "scheme" in c.lower() or "fund" in c.lower()][0]

# Aggregate weights by fund and sector first, then sum squares
sec_wt = holdings_df.groupby([fund_key, sec_col], as_index=False)[wt_col].sum()
# Scale to 0–10,000 standard HHI convention (assuming weights are in percentage 0–100)
if sec_wt[wt_col].max() <= 1.0:
    sec_wt["wt_pct"] = sec_wt[wt_col] * 100
else:
    sec_wt["wt_pct"] = sec_wt[wt_col]

hhi = sec_wt.groupby(fund_key)["wt_pct"].apply(lambda s: (s ** 2).sum()).reset_index(name="sector_hhi")
if fund_key == "amfi_code":
    hhi = hhi.merge(fund_df[["amfi_code", "scheme_name", "category"]], on="amfi_code", how="left")
hhi = hhi.sort_values("sector_hhi", ascending=False)
hhi.to_csv(REPORT_DIR / "sector_hhi_concentration.csv", index=False)

print("\n6. Top 5 Most Concentrated Funds (Sector HHI):")
cols_show = [c for c in ["scheme_name", fund_key, "sector_hhi"] if c in hhi.columns][:2]
print(hhi[cols_show].head(5).to_string(index=False))
