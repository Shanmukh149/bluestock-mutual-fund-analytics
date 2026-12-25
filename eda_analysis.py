import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Setup paths and styling
DB_PATH = Path("bluestock_mf.db")
CHART_DIR = Path("reports/eda_charts")
CHART_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (11, 6)

# Load cleaned tables from SQLite
conn = sqlite3.connect(DB_PATH)
nav_df = pd.read_sql_query("SELECT amfi_code, date, nav FROM fact_nav ORDER BY amfi_code, date", conn)
fund_df = pd.read_sql_query("SELECT amfi_code, scheme_name, fund_house, category, plan, expense_ratio_pct FROM dim_fund", conn)
tx_df = pd.read_sql_query("SELECT * FROM fact_transactions", conn)
perf_df = pd.read_sql_query("SELECT * FROM fact_performance", conn)
aum_df = pd.read_sql_query("SELECT * FROM fact_aum", conn)
sip_df = pd.read_sql_query("SELECT * FROM monthly_sip_inflows", conn)
cat_df = pd.read_sql_query("SELECT * FROM category_inflows", conn)
folio_df = pd.read_sql_query("SELECT * FROM industry_folio_count", conn)
holdings_df = pd.read_sql_query("SELECT * FROM portfolio_holdings", conn)
conn.close()

nav_df["date"] = pd.to_datetime(nav_df["date"])
tx_df["transaction_date"] = pd.to_datetime(tx_df["transaction_date"])
aum_df["date"] = pd.to_datetime(aum_df["date"])

# Merge scheme names onto NAV
nav_full = nav_df.merge(fund_df[["amfi_code", "scheme_name", "category", "fund_house"]], on="amfi_code", how="left")

# ---------------------------------------------------------
# 1. NAV Trend Analysis (2022–2026) — Plotly + PNG
#    Highlight 2023 bull run and 2024 market corrections
# ---------------------------------------------------------
fig1 = px.line(
    nav_full,
    x="date",
    y="nav",
    color="scheme_name",
    title="Daily NAV Trends Across All 40 Mutual Fund Schemes (2022–2026)",
    labels={"date": "Date", "nav": "NAV (INR)", "scheme_name": "Scheme"},
)
fig1.add_vrect(
    x0="2023-03-01", x1="2023-12-31",
    fillcolor="green", opacity=0.10, line_width=0,
    annotation_text="2023 Bull Run", annotation_position="top left"
)
fig1.add_vrect(
    x0="2024-06-01", x1="2024-11-30",
    fillcolor="red", opacity=0.10, line_width=0,
    annotation_text="2024 Correction", annotation_position="top left"
)
fig1.update_layout(legend=dict(font=dict(size=7)), height=600)
fig1.write_html(CHART_DIR / "01_nav_trends_plotly.html")

# Static PNG version for report
plt.figure(figsize=(13, 6.5))
for code, grp in nav_full.groupby("amfi_code"):
    plt.plot(grp["date"], grp["nav"], alpha=0.55, linewidth=1.0)
plt.axvspan(pd.Timestamp("2023-03-01"), pd.Timestamp("2023-12-31"), color="green", alpha=0.10, label="2023 Bull Run")
plt.axvspan(pd.Timestamp("2024-06-01"), pd.Timestamp("2024-11-30"), color="red", alpha=0.10, label="2024 Correction")
plt.title("Daily NAV Trend Across All 40 Schemes (2022–2026)")
plt.xlabel("Date")
plt.ylabel("NAV (INR)")
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig(CHART_DIR / "01_nav_trends_all_schemes.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 2. AUM Growth Grouped Bar Chart (2022–2025) — Seaborn
#    Highlight SBI Mutual Fund dominance
# ---------------------------------------------------------
aum_df["year"] = aum_df["date"].dt.year
aum_yearly = aum_df.groupby(["fund_house", "year"], as_index=False)["aum_lakh_crore"].max()
top_houses = aum_yearly.groupby("fund_house")["aum_lakh_crore"].max().sort_values(ascending=False).head(8).index
aum_top = aum_yearly[aum_yearly["fund_house"].isin(top_houses)]

plt.figure(figsize=(13, 6.5))
ax = sns.barplot(data=aum_top, x="fund_house", y="aum_lakh_crore", hue="year", palette="viridis")
plt.xticks(rotation=30, ha="right")
plt.title("AUM Growth by Fund House (2022–2025) — SBI MF Leading at ~?12.5L Cr")
plt.xlabel("Fund House (AMC)")
plt.ylabel("AUM (? Lakh Crore)")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=7, padding=2)
plt.tight_layout()
plt.savefig(CHART_DIR / "02_aum_growth_by_fund_house.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. Monthly SIP Inflow Time-Series (Jan 2022 – Dec 2025)
#    Plotly + PNG, annotate Dec 2025 peak
# ---------------------------------------------------------
sip_cols = sip_df.columns.tolist()
date_col_sip = [c for c in sip_cols if "month" in c.lower() or "date" in c.lower()][0]
val_col_sip = [c for c in sip_cols if "inflow" in c.lower() or "crore" in c.lower() or "amount" in c.lower()][0]

sip_df["month_dt"] = pd.to_datetime(sip_df[date_col_sip], errors="coerce")
if sip_df["month_dt"].isna().all():
    sip_df["month_dt"] = pd.date_range("2022-01-01", periods=len(sip_df), freq="MS")
sip_df = sip_df.sort_values("month_dt")

peak_row = sip_df.loc[sip_df[val_col_sip].idxmax()]
peak_val = peak_row[val_col_sip]
peak_dt = peak_row["month_dt"]

fig3 = px.line(
    sip_df, x="month_dt", y=val_col_sip, markers=True,
    title="Monthly SIP Inflows (Jan 2022 – Dec 2025)",
    labels={"month_dt": "Month", val_col_sip: "SIP Inflow (? Crore)"}
)
fig3.add_annotation(
    x=peak_dt, y=peak_val,
    text=f"All-Time High: ?{peak_val:,.0f} Cr ({peak_dt.strftime('%b %Y')})",
    showarrow=True, arrowhead=2, ax=-60, ay=-40,
    bgcolor="lightyellow", bordercolor="orange"
)
fig3.write_html(CHART_DIR / "03_monthly_sip_inflows_plotly.html")

plt.figure(figsize=(12, 5.5))
plt.plot(sip_df["month_dt"], sip_df[val_col_sip], marker="o", linewidth=2, color="#1f77b4")
plt.scatter([peak_dt], [peak_val], color="red", zorder=5, s=80)
plt.annotate(
    f"All-Time High\n?{peak_val:,.0f} Cr ({peak_dt.strftime('%b %Y')})",
    xy=(peak_dt, peak_val),
    xytext=(peak_dt - pd.DateOffset(months=12), peak_val * 0.90),
    arrowprops=dict(arrowstyle="->", color="red"),
    fontsize=9, fontweight="bold"
)
plt.title("Monthly SIP Inflow Trend (Jan 2022 – Dec 2025)")
plt.xlabel("Month")
plt.ylabel("SIP Inflow (? Crore)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(CHART_DIR / "03_monthly_sip_inflows.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 4. Category Inflow Heatmap — Seaborn
# ---------------------------------------------------------
c_cols = cat_df.columns.tolist()
c_month = [c for c in c_cols if "month" in c.lower() or "date" in c.lower()][0]
c_cat = [c for c in c_cols if "cat" in c.lower()][0]
c_val = [c for c in c_cols if c not in (c_month, c_cat)][0]

cat_pivot = cat_df.pivot_table(index=c_cat, columns=c_month, values=c_val, aggfunc="sum")
plt.figure(figsize=(14, 5.5))
sns.heatmap(cat_pivot, cmap="RdYlGn", center=0, linewidths=0.3)
plt.title("Net Mutual Fund Inflows by Category Over Time (? Crore)")
plt.xlabel("Month")
plt.ylabel("Fund Category")
plt.tight_layout()
plt.savefig(CHART_DIR / "04_category_inflow_heatmap.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 5. Investor Demographics (Age Pie, SIP Box Plot, Gender Split)
# ---------------------------------------------------------
# 5a. Age Group Distribution Pie
age_counts = tx_df["age_group"].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(age_counts.values, labels=age_counts.index, autopct="%1.1f%%", startangle=140)
plt.title("Investor Distribution by Age Group")
plt.tight_layout()
plt.savefig(CHART_DIR / "05_age_group_pie.png", dpi=150)
plt.close()

# 5b. SIP Amount Box Plot by Age Group
sip_tx = tx_df[tx_df["transaction_type"] == "SIP"].copy()
plt.figure(figsize=(10, 5.5))
sns.boxplot(data=sip_tx, x="age_group", y="amount_inr", showfliers=False, palette="Set2")
plt.title("SIP Amount Distribution by Age Group (Outliers Hidden)")
plt.xlabel("Age Group")
plt.ylabel("SIP Amount (INR)")
plt.tight_layout()
plt.savefig(CHART_DIR / "06_sip_amount_by_age_boxplot.png", dpi=150)
plt.close()

# 5c. Gender Split Bar / Pie
gender_counts = tx_df["gender"].value_counts()
plt.figure(figsize=(6.5, 6.5))
plt.pie(gender_counts.values, labels=gender_counts.index, autopct="%1.1f%%", startangle=90, colors=["#4c72b0", "#dd8452", "#55a868"])
plt.title("Investor Gender Split")
plt.tight_layout()
plt.savefig(CHART_DIR / "07_gender_split_pie.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Geographic Distribution (State Bar + T30 vs B30 Pie)
# ---------------------------------------------------------
state_sip = sip_tx.groupby("state")["amount_inr"].sum().sort_values(ascending=True).tail(15)
plt.figure(figsize=(10, 6.5))
state_sip.plot(kind="barh", color="#2b8cbe")
plt.title("Top 15 States by Total SIP Amount")
plt.xlabel("Total SIP Amount (INR)")
plt.ylabel("State")
plt.tight_layout()
plt.savefig(CHART_DIR / "08_sip_by_state_barh.png", dpi=150)
plt.close()

tier_counts = tx_df["city_tier"].value_counts()
plt.figure(figsize=(6.5, 6.5))
plt.pie(tier_counts.values, labels=tier_counts.index, autopct="%1.1f%%", startangle=140)
plt.title("T30 vs B30 City Tier Distribution")
plt.tight_layout()
plt.savefig(CHART_DIR / "09_city_tier_t30_b30_pie.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 7. Industry Folio Count Growth (Jan 2022 – Dec 2025)
# ---------------------------------------------------------
f_cols = folio_df.columns.tolist()
f_date = [c for c in f_cols if "date" in c.lower() or "month" in c.lower() or "period" in c.lower()][0]
f_val = [c for c in f_cols if "folio" in c.lower() or "total" in c.lower() or "crore" in c.lower()][0]

folio_df["dt"] = pd.to_datetime(folio_df[f_date], errors="coerce")
if folio_df["dt"].isna().all():
    folio_df["dt"] = np.arange(len(folio_df))
folio_df = folio_df.sort_values("dt")

plt.figure(figsize=(11, 5.5))
plt.plot(folio_df[f_date].astype(str), folio_df[f_val], marker="o", linewidth=2.2, color="#2ca02c")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.scatter([0, len(folio_df) - 1], [folio_df[f_val].iloc[0], folio_df[f_val].iloc[-1]], color="red", zorder=5, s=70)
plt.annotate(f"Start: {folio_df[f_val].iloc[0]:.2f} Cr", (0, folio_df[f_val].iloc[0]), xytext=(5, 10), textcoords="offset points", fontweight="bold")
plt.annotate(f"Latest: {folio_df[f_val].iloc[-1]:.2f} Cr", (len(folio_df) - 1, folio_df[f_val].iloc[-1]), xytext=(-75, -18), textcoords="offset points", fontweight="bold")
plt.title("Mutual Fund Industry Folio Count Growth (2022–2025)")
plt.xlabel("Period")
plt.ylabel("Total Folios (Crore)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(CHART_DIR / "10_folio_count_growth.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 8. NAV Return Correlation Matrix (10 Selected Funds)
# ---------------------------------------------------------
nav_wide = nav_df.pivot(index="date", columns="amfi_code", values="nav").sort_index()
daily_ret = nav_wide.pct_change().dropna(how="all")

selected_codes = fund_df["amfi_code"].head(10).tolist()
short_names = dict(zip(fund_df["amfi_code"], fund_df["scheme_name"].str.slice(0, 22)))
corr = daily_ret[selected_codes].rename(columns=short_names).corr()

plt.figure(figsize=(10.5, 8.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5)
plt.title("Daily Return Correlation Matrix (10 Selected Mutual Funds)")
plt.xticks(rotation=35, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(CHART_DIR / "11_return_correlation_matrix.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 9. Sector Allocation Donut Chart (portfolio_holdings)
# ---------------------------------------------------------
h_cols = holdings_df.columns.tolist()
sec_col = [c for c in h_cols if "sector" in c.lower()][0]
wt_col = [c for c in h_cols if "weight" in c.lower() or "pct" in c.lower() or "alloc" in c.lower()][0]

sector_weights = holdings_df.groupby(sec_col)[wt_col].sum().sort_values(ascending=False)
top_sectors = sector_weights.head(8)
others = sector_weights.iloc[8:].sum()
if others > 0:
    top_sectors["Others"] = others

plt.figure(figsize=(8, 8))
wedges, texts, autotexts = plt.pie(
    top_sectors.values, labels=top_sectors.index, autopct="%1.1f%%",
    startangle=140, wedgeprops=dict(width=0.45)
)
plt.title("Aggregate Sector Allocation Across Equity Fund Holdings")
plt.tight_layout()
plt.savefig(CHART_DIR / "12_sector_allocation_donut.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# Bonus Charts (13–16) to ensure 15+ charts in EDA
# ---------------------------------------------------------
# 13. Transaction Type Volume Comparison
tx_type = tx_df.groupby("transaction_type")["amount_inr"].sum() / 1e7
plt.figure(figsize=(8, 5))
tx_type.plot(kind="bar", color=["#1f77b4", "#ff7f0e", "#2ca02c"])
plt.title("Total Transaction Volume by Type (? Crore)")
plt.xlabel("Transaction Type")
plt.ylabel("Volume (? Crore)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "13_transaction_type_volume.png", dpi=150)
plt.close()

# 14. Payment Mode Distribution
plt.figure(figsize=(8.5, 5))
sns.countplot(data=tx_df, y="payment_mode", order=tx_df["payment_mode"].value_counts().index, palette="muted")
plt.title("Investor Transactions by Payment Mode")
plt.xlabel("Number of Transactions")
plt.ylabel("Payment Mode")
plt.tight_layout()
plt.savefig(CHART_DIR / "14_payment_mode_distribution.png", dpi=150)
plt.close()

# 15. Expense Ratio Distribution (Direct vs Regular)
plt.figure(figsize=(8.5, 5))
sns.histplot(data=perf_df, x="expense_ratio_pct", hue="plan", bins=15, kde=True, palette="Set1")
plt.title("Expense Ratio Distribution: Direct vs Regular Plans")
plt.xlabel("Expense Ratio (%)")
plt.ylabel("Number of Schemes")
plt.tight_layout()
plt.savefig(CHART_DIR / "15_expense_ratio_direct_vs_regular.png", dpi=150)
plt.close()

# 16. Risk-Return Scatter (3Y Return vs Volatility)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=perf_df, x="std_dev_ann_pct", y="return_3yr_pct", hue="category", size="aum_crore", sizes=(50, 400), alpha=0.8)
plt.title("Risk vs Return Profile: 3-Year Return vs Annualized Volatility")
plt.xlabel("Annualized Volatility (%)")
plt.ylabel("3-Year Return (%)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig(CHART_DIR / "16_risk_return_scatter.png", dpi=150)
plt.close()

print("All 16 PNG charts + 2 interactive Plotly HTML charts exported to reports/eda_charts/")
