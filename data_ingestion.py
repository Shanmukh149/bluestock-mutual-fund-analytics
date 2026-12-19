from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.glob("*.csv"))
print(f"Found {len(csv_files)} CSV files\n")

dfs = {}
for file in csv_files:
    df = pd.read_csv(file)
    dfs[file.name] = df
    print("=" * 60)
    print(f"FILE: {file.name}")
    print("Shape:", df.shape)
    print("\nData Types:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("Duplicate rows:", df.duplicated().sum())
    print()

fm_key = [k for k in dfs if "fund_master" in k.lower()][0]
nav_key = [k for k in dfs if "nav_history" in k.lower()][0]

fund_master = dfs[fm_key]
nav_history = dfs[nav_key]

print("=" * 60)
print("FUND MASTER EXPLORATION")
print("Total schemes:", len(fund_master))

for col in ["fund_house", "category", "sub_category", "risk_grade", "plan"]:
    if col in fund_master.columns:
        print(f"\nUnique {col} ({fund_master[col].nunique()}):")
        print(fund_master[col].unique())

fm_codes = set(fund_master["amfi_code"].dropna().astype(str))
nav_codes = set(nav_history["amfi_code"].dropna().astype(str))
missing_codes = fm_codes - nav_codes
extra_codes = nav_codes - fm_codes

print("\n" + "=" * 60)
print("AMFI CODE VALIDATION")
print("Codes in fund_master:", len(fm_codes))
print("Codes in nav_history:", len(nav_codes))
print("Missing from nav_history:", len(missing_codes), missing_codes)
print("Extra in nav_history:", len(extra_codes))

summary = f"""Day 1 Data Quality Summary
--------------------------
Total raw CSV files loaded: {len(csv_files)}
Total schemes in fund_master: {len(fund_master)}
Total rows in nav_history: {len(nav_history)}
AMFI codes in fund_master: {len(fm_codes)}
AMFI codes in nav_history: {len(nav_codes)}
Codes missing in nav_history: {len(missing_codes)}
"""
if missing_codes:
    summary += f"Missing codes list: {sorted(missing_codes)}\n"
else:
    summary += "All AMFI codes in fund_master exist in nav_history.\n"

out_file = REPORT_DIR / "data_quality_summary.txt"
out_file.write_text(summary, encoding="utf-8")
print(f"\nSaved summary to {out_file}")
