import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path("bluestock_mf.db")

def recommend_funds(risk_appetite: str, top_n: int = 3) -> pd.DataFrame:
    risk = risk_appetite.strip().title()
    if risk not in ("Low", "Moderate", "High"):
        raise ValueError("Invalid risk appetite. Choose from: Low, Moderate, High")

    conn = sqlite3.connect(DB_PATH)
    perf_df = pd.read_sql_query("SELECT * FROM fact_performance", conn)
    conn.close()

    if "risk_grade" in perf_df.columns:
        grade_map = {
            "Low": ["Low", "Low to Moderate", "Moderately Low"],
            "Moderate": ["Moderate", "Moderately High"],
            "High": ["High", "Very High"],
        }
        filtered = perf_df[perf_df["risk_grade"].isin(grade_map[risk])].copy()
        if filtered.empty:
            filtered = perf_df[perf_df["risk_grade"].str.contains(risk, case=False, na=False)].copy()
    else:
        q1 = perf_df["std_dev_ann_pct"].quantile(0.33)
        q2 = perf_df["std_dev_ann_pct"].quantile(0.67)
        if risk == "Low":
            filtered = perf_df[perf_df["std_dev_ann_pct"] <= q1].copy()
        elif risk == "Moderate":
            filtered = perf_df[(perf_df["std_dev_ann_pct"] > q1) & (perf_df["std_dev_ann_pct"] <= q2)].copy()
        else:
            filtered = perf_df[perf_df["std_dev_ann_pct"] > q2].copy()

    sort_col = "sharpe_ratio" if "sharpe_ratio" in filtered.columns else "return_3yr_pct"
    cols = [c for c in ["scheme_name", "category", "plan", "risk_grade", "return_3yr_pct", "expense_ratio_pct", "sharpe_ratio"] if c in filtered.columns]
    return filtered.sort_values(sort_col, ascending=False)[cols].head(top_n).reset_index(drop=True)

if __name__ == "__main__":
    user_risk = input("Enter risk appetite (Low / Moderate / High): ")
    recs = recommend_funds(user_risk)
    print(f"\nTop 3 Recommended Funds for '{user_risk.strip().title()}' Risk Appetite:")
    print(recs.to_string(index=False))
