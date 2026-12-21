-- ============================================================================
-- Bluestock Mutual Fund Analytics - 10 Analytical SQL Queries
-- Database: bluestock_mf.db
-- ============================================================================

-- 1. Top 5 Funds by AUM
SELECT
    amfi_code,
    scheme_name,
    fund_house,
    category,
    aum_crore,
    return_3yr_pct,
    expense_ratio_pct
FROM fact_performance
ORDER BY aum_crore DESC
LIMIT 5;

-- 2. Average NAV per Month (across all schemes)
SELECT
    d.year,
    d.month,
    d.month_name,
    ROUND(AVG(n.nav), 2) AS avg_nav,
    COUNT(*) AS nav_records
FROM fact_nav n
JOIN dim_date d ON n.date = d.date
GROUP BY d.year, d.month, d.month_name
ORDER BY d.year, d.month;

-- 3. SIP YoY Growth (using investor transactions)
WITH yearly_sip AS (
    SELECT
        d.year,
        SUM(t.amount_inr) AS total_sip_inr,
        COUNT(*) AS sip_count
    FROM fact_transactions t
    JOIN dim_date d ON t.transaction_date = d.date
    WHERE t.transaction_type = 'SIP'
    GROUP BY d.year
)
SELECT
    year,
    ROUND(total_sip_inr, 2) AS total_sip_inr,
    sip_count,
    ROUND(
        (total_sip_inr - LAG(total_sip_inr) OVER (ORDER BY year)) * 100.0 /
        NULLIF(LAG(total_sip_inr) OVER (ORDER BY year), 0),
        2
    ) AS yoy_growth_pct
FROM yearly_sip
ORDER BY year;

-- 4. Transactions by State
SELECT
    state,
    COUNT(*) AS total_transactions,
    ROUND(SUM(amount_inr), 2) AS total_amount_inr,
    ROUND(AVG(amount_inr), 2) AS avg_amount_inr
FROM fact_transactions
GROUP BY state
ORDER BY total_amount_inr DESC;

-- 5. Funds with Expense Ratio < 1%
SELECT
    amfi_code,
    scheme_name,
    fund_house,
    category,
    plan,
    expense_ratio_pct,
    return_3yr_pct
FROM fact_performance
WHERE expense_ratio_pct < 1.0
ORDER BY expense_ratio_pct ASC;

-- 6. Transaction Type Breakdown (SIP vs Lumpsum vs Redemption)
SELECT
    transaction_type,
    COUNT(*) AS transaction_count,
    ROUND(SUM(amount_inr), 2) AS total_volume_inr,
    ROUND(AVG(amount_inr), 2) AS avg_ticket_size_inr
FROM fact_transactions
GROUP BY transaction_type
ORDER BY total_volume_inr DESC;

-- 7. Top 5 Best Risk-Adjusted Funds (by Sharpe Ratio)
SELECT
    amfi_code,
    scheme_name,
    category,
    sharpe_ratio,
    sortino_ratio,
    return_3yr_pct,
    std_dev_ann_pct
FROM fact_performance
ORDER BY sharpe_ratio DESC
LIMIT 5;

-- 8. Direct vs Regular Plan Average Performance & Expense Ratio
SELECT
    plan,
    COUNT(*) AS num_schemes,
    ROUND(AVG(expense_ratio_pct), 2) AS avg_expense_ratio_pct,
    ROUND(AVG(return_1yr_pct), 2) AS avg_return_1yr_pct,
    ROUND(AVG(return_3yr_pct), 2) AS avg_return_3yr_pct
FROM fact_performance
GROUP BY plan;

-- 9. KYC Verification Status Summary
SELECT
    kyc_status,
    COUNT(*) AS transaction_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM fact_transactions), 2) AS share_pct,
    ROUND(SUM(amount_inr), 2) AS total_amount_inr
FROM fact_transactions
GROUP BY kyc_status;

-- 10. Top 5 Fund Houses by Latest AUM
SELECT
    fund_house,
    MAX(date) AS latest_date,
    aum_lakh_crore,
    aum_crore,
    num_schemes
FROM fact_aum
GROUP BY fund_house
ORDER BY aum_crore DESC
LIMIT 5;
