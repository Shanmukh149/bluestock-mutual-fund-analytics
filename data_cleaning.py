from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw(keyword: str) -> pd.DataFrame:
    matches = list(RAW_DIR.glob(f"*{keyword}*.csv"))
    if not matches:
        raise FileNotFoundError(f"No raw CSV matching '{keyword}'")
    return pd.read_csv(matches[0])

# 1. Clean nav_history.csv
nav = load_raw("nav_history")
nav["date"] = pd.to_datetime(nav["date"], errors="coerce")
nav["nav"] = pd.to_numeric(nav["nav"], errors="coerce")
nav = nav.dropna(subset=["amfi_code", "date"])
nav = nav.sort_values(["amfi_code", "date"]).drop_duplicates(subset=["amfi_code", "date"])
nav["nav"] = nav.groupby("amfi_code")["nav"].ffill()
nav = nav[nav["nav"] > 0].copy()
nav["date"] = nav["date"].dt.strftime("%Y-%m-%d")
nav.to_csv(OUT_DIR / "nav_history_clean.csv", index=False)
print(f"nav_history_clean.csv saved: {nav.shape}")

# 2. Clean investor_transactions.csv
tx = load_raw("investor_transactions")
tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="coerce")
tx["amount_inr"] = pd.to_numeric(tx["amount_inr"], errors="coerce")
tx = tx.dropna(subset=["investor_id", "transaction_date", "amfi_code"])
tx = tx[tx["amount_inr"] > 0].copy()

type_map = {
    "sip": "SIP",
    "lumpsum": "Lumpsum",
    "lump sum": "Lumpsum",
    "redemption": "Redemption",
    "redeem": "Redemption",
}
tx["transaction_type"] = (
    tx["transaction_type"].astype(str).str.strip().str.lower().map(type_map)
    .fillna(tx["transaction_type"].astype(str).str.strip())
)
tx["kyc_status"] = tx["kyc_status"].astype(str).str.strip().str.title()
print("Unique transaction_type:", tx["transaction_type"].unique())
print("Unique kyc_status:", tx["kyc_status"].unique())
tx["transaction_date"] = tx["transaction_date"].dt.strftime("%Y-%m-%d")
tx.drop_duplicates().to_csv(OUT_DIR / "investor_transactions_clean.csv", index=False)
print(f"investor_transactions_clean.csv saved: {tx.shape}")

# 3. Clean scheme_performance.csv
perf = load_raw("scheme_performance")
num_cols = [
    "return_1yr_pct", "return_3yr_pct", "return_5yr_pct", "benchmark_3yr_pct",
    "alpha", "beta", "sharpe_ratio", "sortino_ratio", "std_dev_ann_pct",
    "max_drawdown_pct", "aum_crore", "expense_ratio_pct"
]
for col in num_cols:
    if col in perf.columns:
        perf[col] = pd.to_numeric(perf[col], errors="coerce")

perf["expense_ratio_anomaly"] = ~perf["expense_ratio_pct"].between(0.1, 2.5)
anomalies = perf[perf["expense_ratio_anomaly"]]
print(f"Expense ratio anomalies (outside 0.1% - 2.5%): {len(anomalies)}")
perf.drop_duplicates(subset=["amfi_code"]).to_csv(OUT_DIR / "scheme_performance_clean.csv", index=False)
print(f"scheme_performance_clean.csv saved: {perf.shape}")

# 4. Clean remaining 7 datasets
remaining = {
    "fund_master": ("fund_master_clean.csv", ["launch_date"]),
    "portfolio_holdings": ("portfolio_holdings_clean.csv", ["portfolio_date"]),
    "benchmark_indices": ("benchmark_indices_clean.csv", ["date"]),
    "aum_by_fund_house": ("aum_by_fund_house_clean.csv", ["date"]),
    "monthly_sip_inflows": ("monthly_sip_inflows_clean.csv", []),
    "category_inflows": ("category_inflows_clean.csv", []),
    "industry_folio_count": ("industry_folio_count_clean.csv", []),
}

for keyword, (out_name, date_cols) in remaining.items():
    df = load_raw(keyword).drop_duplicates()
    for dc in date_cols:
        if dc in df.columns:
            df[dc] = pd.to_datetime(df[dc], errors="coerce").dt.strftime("%Y-%m-%d")
    df.to_csv(OUT_DIR / out_name, index=False)
    print(f"{out_name} saved: {df.shape}")

print("\nAll 10 cleaned CSVs saved to data/processed/")
