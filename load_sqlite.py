from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, text

PROC_DIR = Path("data/processed")
DB_PATH = Path("bluestock_mf.db")
SCHEMA_PATH = Path("sql/schema.sql")

if DB_PATH.exists():
    DB_PATH.unlink()

engine = create_engine(f"sqlite:///{DB_PATH}")

# 1. Create star schema tables from sql/schema.sql
with engine.begin() as conn:
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    for statement in schema_sql.split(";"):
        stmt = statement.strip()
        if stmt:
            conn.execute(text(stmt))

# 2. Load cleaned CSVs
fund_master = pd.read_csv(PROC_DIR / "fund_master_clean.csv")
nav = pd.read_csv(PROC_DIR / "nav_history_clean.csv")
tx = pd.read_csv(PROC_DIR / "investor_transactions_clean.csv")
perf = pd.read_csv(PROC_DIR / "scheme_performance_clean.csv")
aum = pd.read_csv(PROC_DIR / "aum_by_fund_house_clean.csv")

# Extra 4 cleaned datasets so all 10 CSVs are queryable in SQLite
holdings = pd.read_csv(PROC_DIR / "portfolio_holdings_clean.csv")
benchmarks = pd.read_csv(PROC_DIR / "benchmark_indices_clean.csv")
sip_inflows = pd.read_csv(PROC_DIR / "monthly_sip_inflows_clean.csv")
cat_inflows = pd.read_csv(PROC_DIR / "category_inflows_clean.csv")
folios = pd.read_csv(PROC_DIR / "industry_folio_count_clean.csv")

# 3. Build dim_date from all date columns across fact tables
all_dates = pd.concat([
    nav["date"],
    tx["transaction_date"],
    aum["date"],
    benchmarks["date"],
]).dropna().drop_duplicates()

dt = pd.to_datetime(all_dates)
dim_date = pd.DataFrame({
    "date": dt.dt.strftime("%Y-%m-%d"),
    "year": dt.dt.year,
    "month": dt.dt.month,
    "day": dt.dt.day,
    "quarter": dt.dt.quarter,
    "month_name": dt.dt.strftime("%B"),
    "day_of_week": dt.dt.strftime("%A"),
}).drop_duplicates(subset=["date"]).sort_values("date")

# 4. Load star schema tables
fund_master.to_sql("dim_fund", engine, if_exists="append", index=False)
dim_date.to_sql("dim_date", engine, if_exists="append", index=False)
nav.to_sql("fact_nav", engine, if_exists="append", index=False)
tx.to_sql("fact_transactions", engine, if_exists="append", index=False)
perf["expense_ratio_anomaly"] = perf["expense_ratio_anomaly"].astype(int)
perf.to_sql("fact_performance", engine, if_exists="append", index=False)
aum.to_sql("fact_aum", engine, if_exists="append", index=False)

# 5. Load remaining cleaned datasets
holdings.to_sql("portfolio_holdings", engine, if_exists="replace", index=False)
benchmarks.to_sql("benchmark_indices", engine, if_exists="replace", index=False)
sip_inflows.to_sql("monthly_sip_inflows", engine, if_exists="replace", index=False)
cat_inflows.to_sql("category_inflows", engine, if_exists="replace", index=False)
folios.to_sql("industry_folio_count", engine, if_exists="replace", index=False)

# 6. Verify row counts
expected = {
    "dim_fund": len(fund_master),
    "dim_date": len(dim_date),
    "fact_nav": len(nav),
    "fact_transactions": len(tx),
    "fact_performance": len(perf),
    "fact_aum": len(aum),
    "portfolio_holdings": len(holdings),
    "benchmark_indices": len(benchmarks),
    "monthly_sip_inflows": len(sip_inflows),
    "category_inflows": len(cat_inflows),
    "industry_folio_count": len(folios),
}

print("ROW COUNT VERIFICATION:")
with engine.connect() as conn:
    for table, exp_count in expected.items():
        actual = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
        status = "OK" if actual == exp_count else "MISMATCH"
        print(f"  {table:22s} -> CSV: {exp_count:6d} | SQLite: {actual:6d} [{status}]")

print(f"\nDatabase created successfully: {DB_PATH.resolve()}")
