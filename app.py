from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.optimize as sco
import streamlit as st

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Bluestock Mutual Fund Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(34, 211, 238, 0.22);
        border-radius: 12px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 1.55rem !important;
    }
    .subtle-note {
        color: #94a3b8;
        font-size: 0.82rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Relative paths (no hard-coded local directories)
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

TRADING_DAYS = 252
AGE_ORDER = ["18-25", "26-35", "36-45", "46-55", "56+"]


def clean_amfi(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype(str)


def style_fig(fig: go.Figure, height: int = 390, title: str | None = None) -> go.Figure:
    layout_kwargs = dict(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.35)",
        margin=dict(l=30, r=25, t=48 if title else 28, b=35),
        font=dict(color="#e2e8f0", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if title is not None:
        layout_kwargs["title"] = dict(text=title, font=dict(size=15, color="#f1f5f9"))
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)")
    return fig


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required data file: {path.relative_to(BASE_DIR)}")
    return pd.read_csv(path)


def read_optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_data() -> dict[str, pd.DataFrame]:
    aum = read_required_csv(PROCESSED_DIR / "aum_by_fund_house_clean.csv")
    bench = read_required_csv(PROCESSED_DIR / "benchmark_indices_clean.csv")
    cat_inflows = read_required_csv(PROCESSED_DIR / "category_inflows_clean.csv")
    master = read_required_csv(PROCESSED_DIR / "fund_master_clean.csv")
    folios = read_required_csv(PROCESSED_DIR / "industry_folio_count_clean.csv")
    tx = read_required_csv(PROCESSED_DIR / "investor_transactions_clean.csv")
    sip = read_required_csv(PROCESSED_DIR / "monthly_sip_inflows_clean.csv")
    nav = read_required_csv(PROCESSED_DIR / "nav_history_clean.csv")
    holdings = read_required_csv(PROCESSED_DIR / "portfolio_holdings_clean.csv")
    perf = read_required_csv(PROCESSED_DIR / "scheme_performance_clean.csv")

    scorecard = read_optional_csv(REPORTS_DIR / "fund_scorecard.csv")
    var_cvar = read_optional_csv(REPORTS_DIR / "var_cvar_report.csv")
    cohorts = read_optional_csv(REPORTS_DIR / "investor_cohorts.csv")
    hhi = read_optional_csv(REPORTS_DIR / "sector_hhi_concentration.csv")

    # Date conversions
    aum["date"] = pd.to_datetime(aum["date"], errors="coerce")
    bench["date"] = pd.to_datetime(bench["date"], errors="coerce")
    nav["date"] = pd.to_datetime(nav["date"], errors="coerce")
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="coerce")
    sip["month_dt"] = pd.to_datetime(sip["month"], format="%Y-%m", errors="coerce")
    folios["month_dt"] = pd.to_datetime(folios["month"], format="%Y-%m", errors="coerce")
    cat_inflows["month_dt"] = pd.to_datetime(cat_inflows["month"], format="%Y-%m", errors="coerce")

    # Standardize join key
    for df in (master, nav, tx, holdings, perf, scorecard, var_cvar, hhi):
        if not df.empty and "amfi_code" in df.columns:
            df["amfi_code"] = clean_amfi(df["amfi_code"])

    # Enrich scheme performance with broad asset class from fund_master
    if not master.empty and "category" in master.columns:
        enrich = master[["amfi_code", "category", "sub_category"]].rename(
            columns={"category": "asset_class"}
        )
        perf = perf.merge(enrich, on="amfi_code", how="left")

    return {
        "aum": aum,
        "bench": bench,
        "cat_inflows": cat_inflows,
        "master": master,
        "folios": folios,
        "tx": tx,
        "sip": sip,
        "nav": nav,
        "holdings": holdings,
        "perf": perf,
        "scorecard": scorecard,
        "var_cvar": var_cvar,
        "cohorts": cohorts,
        "hhi": hhi,
    }


@st.cache_data(show_spinner=False)
def build_nav_wide(nav_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot NAVs and reindex onto full business days with forward-fill for holidays."""
    wide = nav_df.pivot_table(index="date", columns="amfi_code", values="nav", aggfunc="last").sort_index()
    full_b_range = pd.date_range(wide.index.min(), wide.index.max(), freq="B")
    return wide.reindex(full_b_range).ffill()


@st.cache_data(show_spinner=False)
def build_bench_wide(bench_df: pd.DataFrame) -> pd.DataFrame:
    wide = bench_df.pivot_table(
        index="date", columns="index_name", values="close_value", aggfunc="last"
    ).sort_index()
    full_b_range = pd.date_range(wide.index.min(), wide.index.max(), freq="B")
    return wide.reindex(full_b_range).ffill()


def pick_default_markowitz_codes(perf_df: pd.DataFrame, valid_codes: set[str]) -> list[str]:
    """Pick 5 diverse default schemes for the Markowitz Efficient Frontier."""
    desired_cats = ["Large Cap", "Mid Cap", "Small Cap", "Flexi Cap", "Gilt", "Short Duration"]
    chosen: list[str] = []
    avail = perf_df[perf_df["amfi_code"].isin(valid_codes)].sort_values("plan")
    for cat in desired_cats:
        sub = avail[avail["category"] == cat]
        if not sub.empty:
            code = sub.iloc[0]["amfi_code"]
            if code not in chosen:
                chosen.append(code)
        if len(chosen) == 5:
            return chosen
    for code in avail["amfi_code"].tolist():
        if code not in chosen:
            chosen.append(code)
        if len(chosen) == 5:
            break
    return chosen


def run_markowitz_optimization(
    mu: np.ndarray, cov: np.ndarray, rf: float
) -> tuple[dict | None, dict | None, pd.DataFrame]:
    n = len(mu)
    bounds = tuple((0.0, 1.0) for _ in range(n))
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    init_w = np.full(n, 1.0 / n)

    def port_stats(w: np.ndarray) -> tuple[float, float, float]:
        ret = float(w @ mu)
        vol = float(np.sqrt(max(w @ cov @ w, 1e-12)))
        sharpe = (ret - rf) / vol
        return ret, vol, sharpe

    res_min = sco.minimize(
        lambda w: port_stats(w)[1],
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    min_info = None
    if res_min.success:
        r, v, s = port_stats(res_min.x)
        min_info = {"weights": res_min.x, "ret": r, "vol": v, "sharpe": s}

    res_max = sco.minimize(
        lambda w: -port_stats(w)[2],
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=[sum_constraint],
    )
    max_info = None
    if res_max.success:
        r, v, s = port_stats(res_max.x)
        max_info = {"weights": res_max.x, "ret": r, "vol": v, "sharpe": s}

    start_ret = min_info["ret"] if min_info else float(np.min(mu))
    end_ret = float(np.max(mu)) * 0.999
    frontier_rows = []
    if end_ret > start_ret:
        for target in np.linspace(start_ret, end_ret, 28):
            cons = [
                sum_constraint,
                {"type": "eq", "fun": lambda w, t=target: float(w @ mu) - t},
            ]
            res = sco.minimize(
                lambda w: port_stats(w)[1],
                init_w,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
            )
            if res.success:
                r, v, s = port_stats(res.x)
                frontier_rows.append({"ret_pct": r * 100, "vol_pct": v * 100, "sharpe": s})

    return min_info, max_info, pd.DataFrame(frontier_rows)


# ---------------------------------------------------------------------------
# Load Data & Sidebar Navigation
# ---------------------------------------------------------------------------
try:
    DATA = load_data()
except Exception as exc:
    st.error(f"Failed to load data: {exc}")
    st.stop()

nav_wide = build_nav_wide(DATA["nav"])
bench_wide = build_bench_wide(DATA["bench"])

perf_df = DATA["perf"]
code_to_name = dict(zip(perf_df["amfi_code"], perf_df["scheme_name"]))

st.sidebar.title("📊 Bluestock MF")
st.sidebar.caption("Mutual Fund Analytics • Streamlit App (B2 + B3 + B4)")

PAGES = [
    "1. Industry Overview",
    "2. Fund Performance",
    "3. Investor Analytics",
    "4. SIP & Market Trends",
    "5. Quant Lab (B3 & B4)",
    "6. Recommender & Holdings",
]
page = st.sidebar.radio("Navigate", PAGES)

st.sidebar.divider()
st.sidebar.markdown(
    f"**Dataset Coverage**\n"
    f"- Schemes: **{perf_df['amfi_code'].nunique()}**\n"
    f"- NAV Range: `{DATA['nav']['date'].min().date()}` → `{DATA['nav']['date'].max().date()}`\n"
    f"- AUM Range: `{DATA['aum']['date'].min().date()}` → `{DATA['aum']['date'].max().date()}`\n"
    f"- Annualization: **252 trading days**"
)

# ---------------------------------------------------------------------------
# PAGE 1: INDUSTRY OVERVIEW
# ---------------------------------------------------------------------------
if page == PAGES[0]:
    st.title("Industry Overview")
    st.caption("Tracks AUM across Asset Management Companies (AMCs), SIP momentum, and folio expansion.")

    aum = DATA["aum"].dropna(subset=["date"]).copy()
    sip = DATA["sip"].dropna(subset=["month_dt"]).sort_values("month_dt")
    folios = DATA["folios"].dropna(subset=["month_dt"]).sort_values("month_dt")

    fcol1, fcol2 = st.columns([2, 1.5])
    all_amcs = sorted(aum["fund_house"].dropna().unique().tolist())
    sel_amcs = fcol1.multiselect("Filter Fund House (AMC)", all_amcs, default=all_amcs)

    all_dates = sorted(aum["date"].dt.strftime("%Y-%m-%d").unique().tolist())
    if len(all_dates) >= 2:
        start_str, end_str = fcol2.select_slider(
            "AUM Date Range", options=all_dates, value=(all_dates[0], all_dates[-1])
        )
    else:
        start_str = end_str = all_dates[0]

    if not sel_amcs:
        st.warning("Select at least one Fund House to view Industry Overview.")
        st.stop()

    start_dt, end_dt = pd.to_datetime(start_str), pd.to_datetime(end_str)
    aum_f = aum[(aum["fund_house"].isin(sel_amcs)) & (aum["date"].between(start_dt, end_dt))].copy()
    if aum_f.empty:
        st.info("No AUM records match the selected filters.")
        st.stop()

    latest_date = aum_f["date"].max()
    aum_latest = aum_f[aum_f["date"] == latest_date]

    total_aum_lcr = aum_latest["aum_lakh_crore"].sum()
    latest_sip_cr = sip.iloc[-1]["sip_inflow_crore"] if not sip.empty else np.nan
    latest_sip_mo = sip.iloc[-1]["month"] if not sip.empty else "N/A"
    latest_folios_cr = folios.iloc[-1]["total_folios_crore"] if not folios.empty else np.nan
    latest_folios_mo = folios.iloc[-1]["month"] if not folios.empty else "N/A"
    schemes_in_sample = perf_df[perf_df["fund_house"].isin(sel_amcs)]["amfi_code"].nunique()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Total AUM (as of {latest_date.strftime('%b %Y')})", f"₹{total_aum_lcr:,.2f} L Cr")
    k2.metric(f"Latest SIP Inflow ({latest_sip_mo})", f"₹{latest_sip_cr:,.0f} Cr" if pd.notna(latest_sip_cr) else "—")
    k3.metric(f"Latest Folios ({latest_folios_mo})", f"{latest_folios_cr:,.2f} Cr" if pd.notna(latest_folios_cr) else "—")
    k4.metric("Schemes in Sample", f"{schemes_in_sample}")

    c1, c2 = st.columns([1.25, 1])
    aum_trend = aum_f.groupby("date", as_index=False)["aum_lakh_crore"].sum()
    fig_trend = px.line(
        aum_trend,
        x="date",
        y="aum_lakh_crore",
        markers=True,
        labels={"date": "Date", "aum_lakh_crore": "AUM (₹ Lakh Crore)"},
    )
    fig_trend.update_traces(line=dict(color="#22d3ee", width=3), marker=dict(size=7))
    c1.plotly_chart(style_fig(fig_trend, 380, "Total Industry AUM Trend (₹ Lakh Crore)"), width="stretch")

    amc_bar = aum_latest.sort_values("aum_lakh_crore", ascending=True)
    fig_amc = px.bar(
        amc_bar,
        x="aum_lakh_crore",
        y="fund_house",
        orientation="h",
        color="aum_lakh_crore",
        color_continuous_scale="Tealgrn",
        labels={"aum_lakh_crore": "AUM (₹ Lakh Crore)", "fund_house": "Fund House"},
    )
    fig_amc.update_layout(coloraxis_showscale=False)
    c2.plotly_chart(
        style_fig(fig_amc, 380, f"AUM by Fund House ({latest_date.strftime('%Y-%m-%d')})"),
        width="stretch",
    )

    fig_stack = px.area(
        aum_f.sort_values("date"),
        x="date",
        y="aum_lakh_crore",
        color="fund_house",
        labels={"date": "Date", "aum_lakh_crore": "AUM (₹ Lakh Crore)", "fund_house": "Fund House"},
    )
    st.plotly_chart(style_fig(fig_stack, 370, "AUM Evolution by Fund House (₹ Lakh Crore)"), width="stretch")
    st.caption(
        "Note: KPI cards reflect the processed CSV dataset loaded in this app "
        f"(₹{aum[aum['date'] == aum['date'].max()]['aum_lakh_crore'].sum():.2f} L Cr total AUM; "
        f"{perf_df['amfi_code'].nunique()} analyzed schemes)."
    )

# ---------------------------------------------------------------------------
# PAGE 2: FUND PERFORMANCE
# ---------------------------------------------------------------------------
elif page == PAGES[1]:
    st.title("Fund Performance & Risk Metrics")
    st.caption("Compare risk-adjusted returns, Alpha/Beta/Sharpe scorecards, and rebased NAV vs benchmark.")

    f1, f2, f3 = st.columns(3)
    all_fh = sorted(perf_df["fund_house"].dropna().unique().tolist())
    all_cat = sorted(perf_df["category"].dropna().unique().tolist())
    all_plan = sorted(perf_df["plan"].dropna().unique().tolist())

    sel_fh = f1.multiselect("Fund House", all_fh, default=all_fh)
    sel_cat = f2.multiselect("Sub-Category", all_cat, default=all_cat)
    sel_plan = f3.multiselect("Plan", all_plan, default=all_plan)

    if not sel_fh or not sel_cat or not sel_plan:
        st.warning("Select at least one Fund House, Sub-Category, and Plan.")
        st.stop()

    pf = perf_df[
        perf_df["fund_house"].isin(sel_fh)
        & perf_df["category"].isin(sel_cat)
        & perf_df["plan"].isin(sel_plan)
    ].copy()

    if pf.empty:
        st.info("No schemes match the selected filters.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg 3Y Return", f"{pf['return_3yr_pct'].mean():.2f}%")
    k2.metric("Avg Sharpe Ratio", f"{pf['sharpe_ratio'].mean():.2f}")
    k3.metric("Avg Alpha", f"{pf['alpha'].mean():.2f}%")
    k4.metric("Avg Expense Ratio", f"{pf['expense_ratio_pct'].mean():.2f}%")

    c1, c2 = st.columns([1.1, 1.1])
    pf_plot = pf.copy()
    pf_plot["bubble_aum"] = pf_plot["aum_crore"].fillna(0).clip(lower=1)
    fig_scatter = px.scatter(
        pf_plot,
        x="std_dev_ann_pct",
        y="return_3yr_pct",
        size="bubble_aum",
        color="category",
        hover_name="scheme_name",
        hover_data={
            "sharpe_ratio": ":.2f",
            "alpha": ":.2f",
            "beta": ":.2f",
            "aum_crore": ":,.0f",
            "bubble_aum": False,
        },
        labels={
            "std_dev_ann_pct": "Annualized Volatility (%)",
            "return_3yr_pct": "3Y Return (%)",
            "category": "Category",
        },
    )
    fig_scatter = style_fig(fig_scatter, 430, "Risk vs Return (Bubble = AUM ₹ Cr)")
    fig_scatter.update_layout(margin=dict(l=30, r=25, t=52, b=110), legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, title=None))
    c1.plotly_chart(fig_scatter, width="stretch")

    with c2:
        bcol1, bcol2 = st.columns([1.6, 1])
        avail_codes = [c for c in pf["amfi_code"].tolist() if c in nav_wide.columns]
        sel_codes = bcol1.multiselect(
            "Compare Schemes (max 4)",
            avail_codes,
            default=avail_codes[:2],
            max_selections=4,
            format_func=lambda c: code_to_name.get(c, c)[:42],
        )
        bm_opts = sorted(bench_wide.columns.tolist())
        bm_idx = bm_opts.index("NIFTY50") if "NIFTY50" in bm_opts else 0
        bm_name = bcol2.selectbox("Benchmark", bm_opts, index=bm_idx)

        if sel_codes:
            comp = nav_wide[sel_codes].copy()
            comp[bm_name] = bench_wide[bm_name]
            comp = comp.dropna()
            if not comp.empty:
                rebased = (comp / comp.iloc[0]) * 100.0
                fig_nav = go.Figure()
                for code in sel_codes:
                    fig_nav.add_trace(
                        go.Scatter(
                            x=rebased.index,
                            y=rebased[code],
                            mode="lines",
                            name=code_to_name.get(code, code)[:28],
                            line=dict(width=2.2),
                        )
                    )
                fig_nav.add_trace(
                    go.Scatter(
                        x=rebased.index,
                        y=rebased[bm_name],
                        mode="lines",
                        name=f"{bm_name} (Benchmark)",
                        line=dict(color="#f59e0b", width=2.4, dash="dash"),
                    )
                )
                fig_nav.update_yaxes(title_text="Indexed Value (Start = 100)")
                fig_nav.update_xaxes(title_text="Date")
                st.plotly_chart(
                    style_fig(fig_nav, 345, f"Rebased NAV vs {bm_name} (Base = 100)"),
                    width="stretch",
                )
            else:
                st.info("No overlapping dates found between selected schemes and benchmark.")
        else:
            st.info("Select at least one scheme above to plot against the benchmark.")

    table_df = pf.copy()
    if not DATA["var_cvar"].empty:
        table_df = table_df.merge(
            DATA["var_cvar"][["amfi_code", "var_95_daily_pct", "cvar_95_daily_pct"]],
            on="amfi_code",
            how="left",
        )
    if not DATA["scorecard"].empty:
        table_df = table_df.merge(
            DATA["scorecard"][["amfi_code", "composite_score", "overall_rank"]],
            on="amfi_code",
            how="left",
        )

    show_cols = [
        c
        for c in [
            "scheme_name",
            "fund_house",
            "category",
            "plan",
            "return_1yr_pct",
            "return_3yr_pct",
            "return_5yr_pct",
            "std_dev_ann_pct",
            "sharpe_ratio",
            "sortino_ratio",
            "alpha",
            "beta",
            "max_drawdown_pct",
            "var_95_daily_pct",
            "expense_ratio_pct",
            "aum_crore",
            "composite_score",
            "overall_rank",
        ]
        if c in table_df.columns
    ]
    st.subheader("Fund Scorecard")
    st.dataframe(
        table_df[show_cols].sort_values("sharpe_ratio", ascending=False),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Data transparency note: Scorecard columns (`return_*`, `alpha`, `beta`, `sharpe_ratio`, `aum_crore`) come from "
        "`scheme_performance_clean.csv`; `var_95_daily_pct` and `overall_rank` join from `reports/`. "
        "Note that `reports/alpha_beta.csv` reports regression betas near 0 (`r_squared ≈ 0`), which differs from "
        "`scheme_performance_clean.csv` — worth verifying in `performance_analytics.py`."
    )

# ---------------------------------------------------------------------------
# PAGE 3: INVESTOR ANALYTICS
# ---------------------------------------------------------------------------
elif page == PAGES[2]:
    st.title("Investor Analytics")
    st.caption("Demographic, geographic, payment-mode, and transaction-type breakdown.")

    tx = DATA["tx"].dropna(subset=["transaction_date"]).copy()

    f1, f2, f3, f4 = st.columns(4)
    tiers = sorted(tx["city_tier"].dropna().unique().tolist())
    states = sorted(tx["state"].dropna().unique().tolist())
    tx_types = sorted(tx["transaction_type"].dropna().unique().tolist())
    ages = [a for a in AGE_ORDER if a in tx["age_group"].unique()]

    sel_tiers = f1.multiselect("City Tier", tiers, default=tiers)
    sel_states = f2.multiselect("State", states, default=states)
    sel_types = f3.multiselect("Transaction Type", tx_types, default=tx_types)
    sel_ages = f4.multiselect("Age Group", ages, default=ages)

    if not sel_tiers or not sel_states or not sel_types or not sel_ages:
        st.warning("Select at least one value in every filter to view Investor Analytics.")
        st.stop()

    txf = tx[
        tx["city_tier"].isin(sel_tiers)
        & tx["state"].isin(sel_states)
        & tx["transaction_type"].isin(sel_types)
        & tx["age_group"].isin(sel_ages)
    ].copy()

    if txf.empty:
        st.info("No transactions match the selected filters.")
        st.stop()

    txf["amount_cr"] = txf["amount_inr"] / 1e7
    txf["month_str"] = txf["transaction_date"].dt.to_period("M").astype(str)

    sip_only = txf[txf["transaction_type"].str.upper() == "SIP"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Tx Value", f"₹{txf['amount_cr'].sum():,.2f} Cr")
    k2.metric("Unique Investors", f"{txf['investor_id'].nunique():,}")
    k3.metric("Transactions", f"{len(txf):,}")
    k4.metric("Avg SIP Ticket", f"₹{sip_only['amount_inr'].mean():,.0f}" if not sip_only.empty else "—")

    c1, c2 = st.columns([1.2, 0.9])
    by_state = (
        txf.groupby("state", as_index=False)["amount_cr"]
        .sum()
        .sort_values("amount_cr", ascending=False)
        .head(12)
        .sort_values("amount_cr", ascending=True)
    )
    fig_state = px.bar(
        by_state,
        x="amount_cr",
        y="state",
        orientation="h",
        color="amount_cr",
        color_continuous_scale="Blues",
        labels={"amount_cr": "Transaction Value (₹ Cr)", "state": "State"},
    )
    fig_state.update_layout(coloraxis_showscale=False)
    c1.plotly_chart(style_fig(fig_state, 370, "Top 12 States by Transaction Value (₹ Cr)"), width="stretch")

    by_type = txf.groupby("transaction_type", as_index=False)["amount_cr"].sum()
    fig_type = px.pie(
        by_type,
        names="transaction_type",
        values="amount_cr",
        hole=0.52,
        color_discrete_sequence=["#22d3ee", "#818cf8", "#34d399", "#f59e0b"],
    )
    fig_type.update_traces(textposition="inside", textinfo="percent+label")
    c2.plotly_chart(style_fig(fig_type, 370, "Transaction Value Split by Type"), width="stretch")

    c3, c4 = st.columns(2)
    by_age = txf.groupby("age_group", as_index=False)["amount_cr"].sum()
    by_age["age_group"] = pd.Categorical(by_age["age_group"], categories=AGE_ORDER, ordered=True)
    by_age = by_age.sort_values("age_group")
    fig_age = px.bar(
        by_age,
        x="age_group",
        y="amount_cr",
        color="age_group",
        color_discrete_sequence=px.colors.qualitative.Prism,
        labels={"age_group": "Age Group", "amount_cr": "Transaction Value (₹ Cr)"},
    )
    fig_age.update_layout(showlegend=False)
    c3.plotly_chart(style_fig(fig_age, 350, "Transaction Value by Age Group (₹ Cr)"), width="stretch")

    by_month = txf.groupby("month_str", as_index=False)["amount_cr"].sum().sort_values("month_str")
    fig_mo = px.line(
        by_month,
        x="month_str",
        y="amount_cr",
        markers=True,
        labels={"month_str": "Month", "amount_cr": "Transaction Value (₹ Cr)"},
    )
    fig_mo.update_traces(line=dict(color="#34d399", width=2.8))
    c4.plotly_chart(style_fig(fig_mo, 350, "Monthly Transaction Volume (₹ Cr)"), width="stretch")

    c5, c6 = st.columns(2)
    by_pay = txf.groupby("payment_mode", as_index=False)["amount_cr"].sum().sort_values("amount_cr", ascending=False)
    fig_pay = px.bar(
        by_pay,
        x="payment_mode",
        y="amount_cr",
        color="payment_mode",
        labels={"payment_mode": "Payment Mode", "amount_cr": "Value (₹ Cr)"},
    )
    fig_pay.update_layout(showlegend=False)
    c5.plotly_chart(style_fig(fig_pay, 310, "Payment Mode Distribution (₹ Cr)"), width="stretch")

    by_gender = txf.groupby("gender", as_index=False)["amount_cr"].sum()
    fig_gender = px.pie(by_gender, names="gender", values="amount_cr", hole=0.45)
    c6.plotly_chart(style_fig(fig_gender, 310, "Transaction Value by Gender"), width="stretch")

    if not DATA["cohorts"].empty:
        st.subheader("Investor Cohort Summary (Precomputed)")
        st.dataframe(DATA["cohorts"], width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 4: SIP & MARKET TRENDS
# ---------------------------------------------------------------------------
elif page == PAGES[3]:
    st.title("SIP & Market Trends")
    st.caption("Monthly SIP inflows, active accounts, folio growth, Nifty 50 overlay, and category net inflows.")

    sip = DATA["sip"].dropna(subset=["month_dt"]).sort_values("month_dt").copy()
    folios = DATA["folios"].dropna(subset=["month_dt"]).sort_values("month_dt").copy()
    cats = DATA["cat_inflows"].dropna(subset=["month_dt"]).copy()

    f1, f2, f3 = st.columns([1.4, 1.8, 0.8])
    sip_months = sip["month"].tolist()
    m_start, m_end = f1.select_slider(
        "SIP Month Range", options=sip_months, value=(sip_months[0], sip_months[-1])
    )
    all_cats = sorted(cats["category"].dropna().unique().tolist())
    sel_cats = f2.multiselect("Filter Categories (Inflows)", all_cats, default=all_cats)
    top_n = f3.slider("Top N Categories", min_value=3, max_value=max(3, len(all_cats)), value=min(5, len(all_cats)))

    if not sel_cats:
        st.warning("Select at least one category for the inflow charts.")
        st.stop()

    s_dt = pd.to_datetime(m_start, format="%Y-%m")
    e_dt = pd.to_datetime(m_end, format="%Y-%m")
    sip_f = sip[sip["month_dt"].between(s_dt, e_dt)].copy()
    if sip_f.empty:
        st.info("No SIP records fall inside the selected month range.")
        st.stop()

    fol_f = folios[folios["month_dt"].between(s_dt, e_dt)].copy()
    cat_f = cats[(cats["category"].isin(sel_cats)) & (cats["month_dt"].between(s_dt, e_dt))].copy()

    latest_sip = sip_f.iloc[-1]
    yoy_val = latest_sip["yoy_growth_pct"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"SIP Inflow ({latest_sip['month']})", f"₹{latest_sip['sip_inflow_crore']:,.0f} Cr")
    k2.metric("Active SIP Accounts", f"{latest_sip['active_sip_accounts_crore']:.2f} Cr")
    k3.metric("SIP YoY Growth", f"{yoy_val:.1f}%" if pd.notna(yoy_val) else "—")
    k4.metric(
        "Total Folios",
        f"{fol_f.iloc[-1]['total_folios_crore']:.2f} Cr" if not fol_f.empty else "—",
    )

    c1, c2 = st.columns(2)
    fig_sip = px.line(
        sip_f,
        x="month",
        y="sip_inflow_crore",
        markers=True,
        labels={"month": "Month", "sip_inflow_crore": "SIP Inflow (₹ Cr)"},
    )
    fig_sip.update_traces(line=dict(color="#22d3ee", width=3))
    c1.plotly_chart(style_fig(fig_sip, 340, "Monthly SIP Inflows (₹ Cr)"), width="stretch")

    fig_acc = px.area(
        sip_f,
        x="month",
        y="active_sip_accounts_crore",
        labels={"month": "Month", "active_sip_accounts_crore": "Active SIP Accounts (Cr)"},
    )
    fig_acc.update_traces(line=dict(color="#818cf8", width=2.5))
    c2.plotly_chart(style_fig(fig_acc, 340, "Active SIP Accounts Growth (Cr)"), width="stretch")

    c3, c4 = st.columns([1.25, 1])
    nifty = DATA["bench"][DATA["bench"]["index_name"] == "NIFTY50"].copy()
    nifty["month"] = nifty["date"].dt.strftime("%Y-%m")
    nifty_m = nifty.groupby("month", as_index=False)["close_value"].mean().rename(
        columns={"close_value": "nifty_avg_close"}
    )
    merged_dual = sip_f.merge(nifty_m, on="month", how="inner")

    if not merged_dual.empty:
        fig_dual = go.Figure()
        fig_dual.add_trace(
            go.Bar(
                x=merged_dual["month"],
                y=merged_dual["sip_inflow_crore"],
                name="SIP Inflow (₹ Cr)",
                marker_color="rgba(34,211,238,0.65)",
                yaxis="y1",
            )
        )
        fig_dual.add_trace(
            go.Scatter(
                x=merged_dual["month"],
                y=merged_dual["nifty_avg_close"],
                name="NIFTY 50 (Avg Close)",
                mode="lines+markers",
                line=dict(color="#f59e0b", width=2.8),
                yaxis="y2",
            )
        )
        fig_dual.update_layout(
            template="plotly_dark",
            height=370,
            title=dict(text="Monthly SIP Inflows vs NIFTY 50 (Dual Axis)", font=dict(size=15)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            yaxis=dict(title="SIP Inflow (₹ Cr)", showgrid=True, gridcolor="rgba(148,163,184,0.12)"),
            yaxis2=dict(title="NIFTY 50 Avg Close", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=30, r=40, t=48, b=35),
        )
        c3.plotly_chart(fig_dual, width="stretch")
    else:
        c3.info("No overlapping NIFTY 50 dates in selected month range.")

    if not fol_f.empty:
        fig_fol = go.Figure()
        for col, label, color in [
            ("equity_folios_crore", "Equity", "#22d3ee"),
            ("debt_folios_crore", "Debt", "#818cf8"),
            ("hybrid_folios_crore", "Hybrid", "#34d399"),
            ("others_folios_crore", "Others", "#f59e0b"),
        ]:
            fig_fol.add_trace(go.Bar(x=fol_f["month"], y=fol_f[col], name=label, marker_color=color))
        fig_fol.update_layout(barmode="stack", yaxis_title="Folios (Crore)")
        c4.plotly_chart(style_fig(fig_fol, 370, "Industry Folios Breakdown (Cr)"), width="stretch")
    else:
        c4.info("No folio records fall inside the selected month range.")

    if cat_f.empty:
        st.info("Category inflow data starts in 2024-04 — widen the month range to view the heatmap.")
    else:
        c5, c6 = st.columns([1.35, 0.95])
        piv = (
            cat_f.pivot_table(
                index="category", columns="month", values="net_inflow_crore", aggfunc="sum"
            )
            .sort_index()
        )
        fig_hm = px.imshow(
            piv,
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            aspect="auto",
            labels={"x": "Month", "y": "Category", "color": "Net Inflow (₹ Cr)"},
        )
        c5.plotly_chart(style_fig(fig_hm, 390, "Category Net Inflow Heatmap (₹ Cr)"), width="stretch")

        top_df = (
            cat_f.groupby("category", as_index=False)["net_inflow_crore"]
            .sum()
            .sort_values("net_inflow_crore", ascending=False)
            .head(top_n)
            .sort_values("net_inflow_crore", ascending=True)
        )
        fig_top = px.bar(
            top_df,
            x="net_inflow_crore",
            y="category",
            orientation="h",
            color="net_inflow_crore",
            color_continuous_scale="Tealgrn",
            labels={"net_inflow_crore": "Total Net Inflow (₹ Cr)", "category": "Category"},
        )
        fig_top.update_layout(coloraxis_showscale=False)
        c6.plotly_chart(style_fig(fig_top, 390, f"Top {top_n} Categories by Net Inflow (₹ Cr)"), width="stretch")

# ---------------------------------------------------------------------------
# PAGE 5: QUANT LAB — MONTE CARLO (B3) & MARKOWITZ EFFICIENT FRONTIER (B4)
# ---------------------------------------------------------------------------
elif page == PAGES[4]:
    st.title("Quant Lab — Bonus Challenges B3 & B4")
    tab_mc, tab_mk = st.tabs(
        ["🎲 B3: Monte Carlo Simulation (5-Year NAV)", "📈 B4: Markowitz Efficient Frontier (5 Funds)"]
    )

    with tab_mc:
        st.caption(
            "Projects future portfolio/NAV growth via Geometric Brownian Motion using historical daily log returns "
            "on holiday-aligned business days (252 trading days/year). Educational estimate — not investment advice."
        )
        m1, m2, m3, m4 = st.columns([2, 1, 1, 1])
        avail_codes = [c for c in perf_df["amfi_code"].tolist() if c in nav_wide.columns]
        mc_code = m1.selectbox(
            "Select Scheme", avail_codes, format_func=lambda c: code_to_name.get(c, c)
        )
        init_inv = m2.number_input("Initial Investment (₹)", min_value=5000, max_value=10_000_000, value=100000, step=5000)
        horizon_yrs = m3.slider("Horizon (Years)", min_value=1, max_value=10, value=5)
        n_sims = m4.selectbox("Simulations", [500, 1000, 2000, 3000, 5000], index=1)
        seed = st.number_input("Random Seed (reproducibility)", min_value=0, max_value=99999, value=42, step=1)

        s = nav_wide[mc_code].dropna()
        log_ret = np.log(s / s.shift(1)).dropna()
        if len(log_ret) < 60:
            st.warning("Not enough historical NAV points for simulation (need ≥ 60 trading days).")
        else:
            mu_log = float(log_ret.mean())
            sigma_log = float(log_ret.std(ddof=1))
            n_steps = TRADING_DAYS * horizon_yrs
            rng = np.random.default_rng(int(seed))
            Z = rng.standard_normal((n_steps, n_sims))
            daily_log = mu_log + sigma_log * Z
            cum_log = np.vstack([np.zeros((1, n_sims)), np.cumsum(daily_log, axis=0)])
            paths = init_inv * np.exp(cum_log)

            p5, p25, p50, p75, p95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
            terminal = paths[-1, :]
            future_dates = pd.bdate_range(start=s.index.max(), periods=n_steps + 1)

            ann_drift_pct = (np.exp(mu_log * TRADING_DAYS) - 1) * 100
            ann_vol_pct = sigma_log * np.sqrt(TRADING_DAYS) * 100
            prob_loss = float((terminal < init_inv).mean() * 100)
            prob_2x = float((terminal >= 2 * init_inv).mean() * 100)

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Median End Value (P50)", f"₹{np.median(terminal):,.0f}")
            k2.metric("Optimistic (P95)", f"₹{np.percentile(terminal, 95):,.0f}")
            k3.metric("Conservative (P5)", f"₹{np.percentile(terminal, 5):,.0f}")
            k4.metric("Prob. of Loss", f"{prob_loss:.1f}%")
            k5.metric("Prob. of ≥ 2x", f"{prob_2x:.1f}%")

            fig_mc = go.Figure()
            fig_mc.add_trace(go.Scatter(x=future_dates, y=p95, mode="lines", line=dict(width=0), showlegend=False))
            fig_mc.add_trace(
                go.Scatter(
                    x=future_dates,
                    y=p5,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(34,211,238,0.14)",
                    name="P5–P95 Band",
                )
            )
            fig_mc.add_trace(go.Scatter(x=future_dates, y=p75, mode="lines", line=dict(width=0), showlegend=False))
            fig_mc.add_trace(
                go.Scatter(
                    x=future_dates,
                    y=p25,
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(34,211,238,0.32)",
                    name="P25–P75 Band",
                )
            )
            fig_mc.add_trace(
                go.Scatter(
                    x=future_dates,
                    y=p50,
                    mode="lines",
                    line=dict(color="#22d3ee", width=3),
                    name="Median (P50)",
                )
            )
            fig_mc.add_hline(y=init_inv, line_dash="dash", line_color="#f59e0b", annotation_text="Initial Capital")
            fig_mc.update_yaxes(title_text="Projected Value (₹)")
            fig_mc.update_xaxes(title_text="Projected Date")
            st.plotly_chart(
                style_fig(
                    fig_mc,
                    420,
                    f"{horizon_yrs}-Year Monte Carlo Fan Chart — {code_to_name.get(mc_code, mc_code)}",
                ),
                width="stretch",
            )

            fig_hist = px.histogram(
                x=terminal,
                nbins=45,
                labels={"x": f"Terminal Value After {horizon_yrs} Years (₹)", "y": "Simulation Count"},
                color_discrete_sequence=["#818cf8"],
            )
            fig_hist.add_vline(x=float(np.median(terminal)), line_dash="dash", line_color="#22d3ee")
            fig_hist.update_yaxes(title_text="Simulation Count")
            st.plotly_chart(style_fig(fig_hist, 290, "Terminal Value Distribution"), width="stretch")
            st.caption(
                f"Historical inputs ({len(log_ret)} trading days): compound annualized drift = "
                f"**{ann_drift_pct:.2f}%**, annualized volatility = **{ann_vol_pct:.2f}%**. "
                "Past returns do not guarantee future results; fat tails and regime shifts are not captured by GBM."
            )

    with tab_mk:
        st.caption(
            "Long-only portfolio optimization (weights ≥ 0, sum = 100%) using SLSQP & Dirichlet simulation. "
            "Pick 5 funds (default) to match Bonus Challenge B4. Historical mean returns are annualized by 252 trading days."
        )
        valid_codes = set(nav_wide.columns[nav_wide.notna().sum() >= 100])
        default_5 = pick_default_markowitz_codes(perf_df, valid_codes)

        mk1, mk2, mk3 = st.columns([2.2, 0.9, 0.9])
        sel_mk = mk1.multiselect(
            "Select Funds (recommended: 5)",
            sorted(valid_codes),
            default=default_5,
            format_func=lambda c: code_to_name.get(c, c)[:45],
        )
        rf_pct = mk2.slider("Risk-Free Rate (%)", min_value=4.0, max_value=9.0, value=6.5, step=0.25)
        n_port = mk3.selectbox("Random Portfolios", [1500, 3000, 5000], index=1)

        if len(sel_mk) < 2:
            st.warning("Select at least 2 funds to build the Efficient Frontier.")
        else:
            rets = nav_wide[sel_mk].pct_change().dropna()
            if len(rets) < 60:
                st.warning("Insufficient overlapping trading days across selected funds (need ≥ 60).")
            else:
                mu = (rets.mean() * TRADING_DAYS).values
                cov = (rets.cov() * TRADING_DAYS).values
                rf = rf_pct / 100.0

                rng = np.random.default_rng(42)
                w_rand = rng.dirichlet(np.ones(len(sel_mk)), size=n_port)
                r_rand = w_rand @ mu
                v_rand = np.sqrt(np.einsum("ij,jk,ik->i", w_rand, cov, w_rand))
                s_rand = (r_rand - rf) / np.where(v_rand > 0, v_rand, np.nan)

                min_info, max_info, frontier_df = run_markowitz_optimization(mu, cov, rf)

                if max_info and min_info:
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Max Sharpe Ratio", f"{max_info['sharpe']:.2f}")
                    k2.metric("Tangency Return (Ann.)", f"{max_info['ret'] * 100:.2f}%")
                    k3.metric("Tangency Volatility", f"{max_info['vol'] * 100:.2f}%")
                    k4.metric("Min-Vol Volatility", f"{min_info['vol'] * 100:.2f}%")

                fig_ef = go.Figure()
                fig_ef.add_trace(
                    go.Scatter(
                        x=v_rand * 100,
                        y=r_rand * 100,
                        mode="markers",
                        name="Random Portfolios",
                        marker=dict(
                            color=s_rand,
                            colorscale="Viridis",
                            size=5,
                            opacity=0.65,
                            colorbar=dict(title="Sharpe"),
                        ),
                    )
                )
                if not frontier_df.empty:
                    fig_ef.add_trace(
                        go.Scatter(
                            x=frontier_df["vol_pct"],
                            y=frontier_df["ret_pct"],
                            mode="lines",
                            name="Efficient Frontier",
                            line=dict(color="#22d3ee", width=3),
                        )
                    )
                ind_vols = np.sqrt(np.diag(cov)) * 100
                ind_rets = mu * 100
                fig_ef.add_trace(
                    go.Scatter(
                        x=ind_vols,
                        y=ind_rets,
                        mode="markers+text",
                        name="Individual Funds",
                        text=[code_to_name.get(c, c)[:18] for c in sel_mk],
                        textposition="top center",
                        marker=dict(color="#f8fafc", size=9, line=dict(color="#0f172a", width=1)),
                    )
                )
                if max_info:
                    fig_ef.add_trace(
                        go.Scatter(
                            x=[max_info["vol"] * 100],
                            y=[max_info["ret"] * 100],
                            mode="markers",
                            name="Max Sharpe",
                            marker=dict(symbol="star", size=17, color="#ef4444", line=dict(color="#fff", width=1)),
                        )
                    )
                if min_info:
                    fig_ef.add_trace(
                        go.Scatter(
                            x=[min_info["vol"] * 100],
                            y=[min_info["ret"] * 100],
                            mode="markers",
                            name="Min Volatility",
                            marker=dict(symbol="diamond", size=14, color="#34d399", line=dict(color="#fff", width=1)),
                        )
                    )
                fig_ef.update_xaxes(title_text="Annualized Volatility (%)")
                fig_ef.update_yaxes(title_text="Annualized Expected Return (%)")
                st.plotly_chart(
                    style_fig(fig_ef, 460, f"Markowitz Efficient Frontier ({len(sel_mk)} Funds, {len(rets)} Days)"),
                    width="stretch",
                )

                if max_info and min_info:
                    w_df = pd.DataFrame(
                        {
                            "Scheme": [code_to_name.get(c, c) for c in sel_mk],
                            "Max Sharpe Weight (%)": np.round(max_info["weights"] * 100, 2),
                            "Min Volatility Weight (%)": np.round(min_info["weights"] * 100, 2),
                            "Hist. Ann. Return (%)": np.round(mu * 100, 2),
                            "Hist. Ann. Vol (%)": np.round(np.sqrt(np.diag(cov)) * 100, 2),
                        }
                    )
                    c1, c2 = st.columns([1.25, 1])
                    c1.dataframe(w_df, width="stretch", hide_index=True)
                    fig_w = px.bar(
                        w_df.sort_values("Max Sharpe Weight (%)", ascending=True),
                        x="Max Sharpe Weight (%)",
                        y="Scheme",
                        orientation="h",
                        color="Max Sharpe Weight (%)",
                        color_continuous_scale="Tealgrn",
                    )
                    fig_w.update_layout(coloraxis_showscale=False)
                    c2.plotly_chart(style_fig(fig_w, 300, "Max-Sharpe Allocation (%)"), width="stretch")

# ---------------------------------------------------------------------------
# PAGE 6: FUND RECOMMENDER & PORTFOLIO HOLDINGS
# ---------------------------------------------------------------------------
elif page == PAGES[5]:
    st.title("Fund Recommender & Portfolio Holdings")
    st.caption("CSV-backed equivalent of `recommender.py` plus underlying equity holdings and sector concentration (HHI).")

    r1, r2, r3 = st.columns(3)
    risk = r1.selectbox("Risk Appetite", ["Low", "Moderate", "High"], index=1)
    plan_choice = r2.selectbox("Plan Filter", ["All", "Direct", "Regular"], index=0)
    top_k = r3.slider("Top N Recommendations", min_value=1, max_value=10, value=3)

    grade_map = {
        "Low": ["Low", "Low to Moderate", "Moderately Low"],
        "Moderate": ["Moderate", "Moderately High"],
        "High": ["High", "Very High"],
    }
    rec_df = perf_df[perf_df["risk_grade"].isin(grade_map[risk])].copy()
    if rec_df.empty:
        rec_df = perf_df[perf_df["risk_grade"].str.contains(risk, case=False, na=False)].copy()
    if plan_choice != "All":
        rec_df = rec_df[rec_df["plan"] == plan_choice]

    rec_df = rec_df.sort_values("sharpe_ratio", ascending=False).head(top_k)
    st.subheader(f"Top {len(rec_df)} Funds — {risk} Risk")
    st.dataframe(
        rec_df[
            [
                "scheme_name",
                "fund_house",
                "category",
                "plan",
                "risk_grade",
                "return_3yr_pct",
                "sharpe_ratio",
                "alpha",
                "max_drawdown_pct",
                "expense_ratio_pct",
                "morningstar_rating",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Underlying Holdings & Sector Concentration (HHI)")
    holdings = DATA["holdings"]
    h_codes = sorted(holdings["amfi_code"].dropna().unique().tolist())
    if not h_codes:
        st.info("No holdings data available.")
    else:
        sel_h_code = st.selectbox(
            "Inspect Scheme Holdings", h_codes, format_func=lambda c: code_to_name.get(c, c)
        )
        hdf = holdings[holdings["amfi_code"] == sel_h_code].sort_values("weight_pct", ascending=False)
        hhi_row = (
            DATA["hhi"][DATA["hhi"]["amfi_code"] == sel_h_code]
            if not DATA["hhi"].empty
            else pd.DataFrame()
        )

        if not hhi_row.empty:
            hhi_val = float(hhi_row.iloc[0]["sector_hhi"])
            tag = "Diversified" if hhi_val < 1500 else ("Moderate" if hhi_val <= 2500 else "Concentrated")
            st.metric("Sector HHI Score", f"{hhi_val:,.1f}", delta=tag, delta_color="off")

        c1, c2 = st.columns([1.25, 1])
        c1.dataframe(
            hdf[["stock_symbol", "stock_name", "sector", "weight_pct", "market_value_cr", "portfolio_date"]],
            width="stretch",
            hide_index=True,
        )
        sec_df = hdf.groupby("sector", as_index=False)["weight_pct"].sum().sort_values("weight_pct", ascending=False)
        fig_sec = px.pie(sec_df, names="sector", values="weight_pct", hole=0.5)
        fig_sec.update_traces(textposition="inside", textinfo="percent+label")
        c2.plotly_chart(style_fig(fig_sec, 350, "Sector Weight Distribution (%)"), width="stretch")