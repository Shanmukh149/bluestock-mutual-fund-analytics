# Bluestock Mutual Fund Analytics — Data Dictionary

**Database:** `bluestock_mf.db` (SQLite)  
**Schema:** Star Schema (`dim_fund`, `dim_date`, `fact_nav`, `fact_transactions`, `fact_performance`, `fact_aum`) + 5 supporting analytical tables  
**Last Updated:** Day 2

---

## 1. Dimension Tables

### `dim_fund`
*Source:* `data/processed/fund_master_clean.csv`

| Column | Type | Key | Business Definition |
| :--- | :--- | :--- | :--- |
| `amfi_code` | INTEGER | PK | Unique AMFI scheme code identifying the mutual fund scheme |
| `fund_house` | TEXT | | Asset Management Company (AMC) managing the scheme |
| `scheme_name` | TEXT | | Full official name of the mutual fund scheme |
| `category` | TEXT | | Broad SEBI category (e.g., Equity, Debt, Hybrid) |
| `sub_category` | TEXT | | Specific SEBI sub-category (e.g., Large Cap, Mid Cap) |
| `plan` | TEXT | | Plan variant (`Direct` or `Regular`) |
| `launch_date` | TEXT | | Scheme inception date (`YYYY-MM-DD`) |
| `benchmark` | TEXT | | Benchmark index used to evaluate performance |
| `expense_ratio_pct` | REAL | | Annual Total Expense Ratio (TER) as a percentage |
| `exit_load_pct` | REAL | | Fee charged on early redemption as a percentage |
| `min_sip_amount` | INTEGER | | Minimum Systematic Investment Plan installment (INR) |
| `min_lumpsum_amount` | INTEGER | | Minimum one-time investment amount (INR) |
| `fund_manager` | TEXT | | Lead fund manager overseeing the scheme |
| `risk_category` | TEXT | | Scheme riskometer classification |
| `sebi_category_code` | TEXT | | Standardized SEBI category identifier |

### `dim_date`
*Source:* Derived from unique dates across `fact_nav`, `fact_transactions`, `fact_aum`, and `benchmark_indices`

| Column | Type | Key | Business Definition |
| :--- | :--- | :--- | :--- |
| `date` | TEXT | PK | Calendar date (`YYYY-MM-DD`) |
| `year` | INTEGER | | Four-digit calendar year |
| `month` | INTEGER | | Month number (`1–12`) |
| `day` | INTEGER | | Day of the month (`1–31`) |
| `quarter` | INTEGER | | Calendar quarter (`1–4`) |
| `month_name` | TEXT | | Full month name (e.g., January) |
| `day_of_week` | TEXT | | Full weekday name (e.g., Monday) |

---

## 2. Fact Tables

### `fact_nav`
*Source:* `data/processed/nav_history_clean.csv`

| Column | Type | Key | Business Definition |
| :--- | :--- | :--- | :--- |
| `nav_id` | INTEGER | PK | Surrogate auto-increment identifier |
| `amfi_code` | INTEGER | FK | References `dim_fund(amfi_code)` |
| `date` | TEXT | FK | References `dim_date(date)` |
| `nav` | REAL | | Daily Net Asset Value per unit (INR), forward-filled for holidays |

### `fact_transactions`
*Source:* `data/processed/investor_transactions_clean.csv`

| Column | Type | Key | Business Definition |
| :--- | :--- | :--- | :--- |
| `transaction_id` | INTEGER | PK | Surrogate auto-increment identifier |
| `investor_id` | TEXT | | Anonymized unique investor identifier |
| `transaction_date` | TEXT | FK | References `dim_date(date)` |
| `amfi_code` | INTEGER | FK | References `dim_fund(amfi_code)` |
| `transaction_type` | TEXT | | Standardized type (`SIP`, `Lumpsum`, `Redemption`) |
| `amount_inr` | REAL | | Transaction value in INR (`> 0`) |
| `state` | TEXT | | Investor state |
| `city` | TEXT | | Investor city |
| `city_tier` | TEXT | | City classification (e.g., T1, T2, T3) |
| `age_group` | TEXT | | Investor age bracket |
| `gender` | TEXT | | Investor gender |
| `annual_income_lakh` | REAL | | Declared annual income (INR Lakhs) |
| `payment_mode` | TEXT | | Payment channel used (e.g., UPI, NetBanking) |
| `kyc_status` | TEXT | | Investor KYC state (`Verified`, `Pending`) |

### `fact_performance`
*Source:* `data/processed/scheme_performance_clean.csv`

| Column | Type | Key | Business Definition |
| :--- | :--- | :--- | :--- |
| `amfi_code` | INTEGER | PK, FK | References `dim_fund(amfi_code)` |
| `scheme_name` | TEXT | | Scheme name |
| `fund_house` | TEXT | | Managing AMC |
| `category` | TEXT | | Scheme category |
| `plan` | TEXT | | Plan variant (`Direct` / `Regular`) |
| `return_1yr_pct` | REAL | | 1-year annualized return (%) |
| `return_3yr_pct` | REAL | | 3-year annualized return (%) |
| `return_5yr_pct` | REAL | | 5-year annualized return (%) |
| `benchmark_3yr_pct` | REAL | | 3-year benchmark return (%) |
| `alpha` | REAL | | Excess return over benchmark |
| `beta` | REAL | | Volatility relative to benchmark |
| `sharpe_ratio` | REAL | | Risk-adjusted return per unit of total volatility |
| `sortino_ratio` | REAL | | Risk-adjusted return per unit of downside volatility |
| `std_dev_ann_pct` | REAL | | Annualized standard deviation (%) |
| `max_drawdown_pct` | REAL | | Maximum peak-to-trough decline (%) |
| `aum_crore` | INTEGER | | Assets Under Management (INR Crore) |
| `expense_ratio_pct` | REAL | | Annual expense ratio (%) |
| `morningstar_rating` | INTEGER | | Star rating (`1–5`) |
| `risk_grade` | TEXT | | Risk grade label |
| `expense_ratio_anomaly` | INTEGER | | Flag (`1` if outside `0.1%–2.5%`, else `0`) |

### `fact_aum`
*Source:* `data/processed/aum_by_fund_house_clean.csv`

| Column | Type | Key | Business Definition |
| :--- | :--- | :--- | :--- |
| `aum_id` | INTEGER | PK | Surrogate auto-increment identifier |
| `date` | TEXT | FK | References `dim_date(date)` |
| `fund_house` | TEXT | | Managing AMC |
| `aum_lakh_crore` | REAL | | AUM in INR Lakh Crore |
| `aum_crore` | INTEGER | | AUM in INR Crore |
| `num_schemes` | INTEGER | | Active scheme count for the AMC |

---

## 3. Supporting Tables

| Table | Source CSV | Purpose |
| :--- | :--- | :--- |
| `portfolio_holdings` | `portfolio_holdings_clean.csv` | Underlying stock/bond holdings and weights per scheme |
| `benchmark_indices` | `benchmark_indices_clean.csv` | Historical daily closing values for market benchmarks |
| `monthly_sip_inflows` | `monthly_sip_inflows_clean.csv` | Industry-wide monthly SIP inflows and account counts |
| `category_inflows` | `category_inflows_clean.csv` | Monthly net inflows by mutual fund category |
| `industry_folio_count` | `industry_folio_count_clean.csv` | Industry-level folio counts over time |
