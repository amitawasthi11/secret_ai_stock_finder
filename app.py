import sys
import subprocess
import base64
import streamlit as st
import pandas as pd
import plotly.express as px

from src.config import BASE_DIR, RESULTS_DIR


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        subprocess.run([
            sys.executable,
            "-m",
            "streamlit",
            "run",
            __file__
        ])
        sys.exit()
# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AlphaMatrix | Quantitative Research",
    page_icon="📈",
    layout="wide"
)

# ==========================================
# 2. TOP NAVIGATION PANEL
# ==========================================

left, right = st.columns(
    [3, 1],
    vertical_alignment="center"
)

with left:

    logo_path = BASE_DIR / "logo.png"

    with open(logo_path, "rb") as image_file:
        logo = base64.b64encode(
            image_file.read()
        ).decode()

    st.html(f"""
    <div style="
        display:flex;
        align-items:center;
        gap:18px;
        padding:8px 0;
    ">

        <div style="
            width:68px;
            height:68px;
            background:white;
            border-radius:14px;
            overflow:hidden;
            display:flex;
            align-items:center;
            justify-content:center;
            flex-shrink:0;
            box-shadow:0 4px 20px rgba(0,120,255,0.15);
        ">

            <img
                src="data:image/png;base64,{logo}"
                alt=""
                style="
                    width:270%;
                    max-width:none;
                    flex-shrink:0;
                "
            />

        </div>

        <div>

            <div style="
                font-size:36px;
                font-weight:800;
                letter-spacing:-1.5px;
                line-height:1.15;
            ">
                Alpha<span style="
                    background:linear-gradient(
                        90deg,#1684F8,#00B4E6
                    );
                    -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;
                ">Matrix</span>
            </div>

            <div style="
                font-size:11px;
                font-weight:600;
                letter-spacing:3px;
                opacity:0.75;
                margin-top:6px;
            ">
                QUANTITATIVE RESEARCH TERMINAL
            </div>

        </div>

    </div>
    """)

with right:

    market = st.segmented_control(
        "Select Market",
        options=["India", "USA"],
        format_func=lambda x: (
            "🇮🇳 India" if x == "India" else "🇺🇸 USA"
        ),
        default="India",
        required=True,
        label_visibility="collapsed",
        width="stretch"
    )

st.divider()

page = st.segmented_control(
    "Navigation",
    options=[
        "Overview",
        "Stock Discovery",
        "Strategy Comparison",
        "Risk Analysis"
    ],
    default="Overview",
    required=True,
    label_visibility="collapsed",
    width="stretch"
)

# ==========================================
# 3. LOAD MARKET DATA
# ==========================================

if market == "India":

    equity_file = (
        RESULTS_DIR / "indian_benchmark_comparison.csv"
    )

    stocks_file = (
        RESULTS_DIR / "indian_hidden_ai_stocks.csv"
    )

    benchmark = "NIFTY 50"
    currency = "₹"
    capital = 100000

else:

    equity_file = BASE_DIR / "research" / "equity.csv"

    stocks_file = (
        RESULTS_DIR / "hidden_ai_stocks_new.csv"
    )

    benchmark = "SPY"
    currency = "$"
    capital = 10000


if not equity_file.exists() or not stocks_file.exists():

    st.error("Required data files are missing.")
    st.stop()


equity = pd.read_csv(
    equity_file,
    index_col=0,
    parse_dates=True
).sort_index()

stocks = pd.read_csv(stocks_file)

# ==========================================
# 4. STRATEGY SELECTION
# ==========================================

strategies = [
    column for column in equity.columns
    if column != benchmark
]

strategy = st.selectbox(
    "Select Strategy",
    strategies,
    index=strategies.index("PCA")
)

values = equity[strategy]

daily_returns = values.pct_change().dropna()

total_return = (
    values.iloc[-1] / capital - 1
) * 100

benchmark_return = (
    equity[benchmark].iloc[-1] / capital - 1
) * 100

volatility = (
    daily_returns.std() * (252 ** 0.5) * 100
)

drawdown = (
    values / values.cummax().clip(lower=capital) - 1
) * 100


# ==========================================
# 5. OVERVIEW
# ==========================================

if page == "Overview":

    st.header(f"{market} Market Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Portfolio Value",
        f"{currency}{values.iloc[-1]:,.2f}"
    )

    col2.metric(
        "Total Return",
        f"{total_return:.2f}%"
    )

    col3.metric(
        "Benchmark Return",
        f"{benchmark_return:.2f}%"
    )

    col4.metric(
        "Maximum Drawdown",
        f"{drawdown.min():.2f}%"
    )

    fig = px.line(
        equity,
        y=[strategy, benchmark],
        title="Portfolio vs Benchmark",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Top 10 AI Candidates")

    st.dataframe(
        stocks.head(10),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 6. STOCK DISCOVERY
# ==========================================

elif page == "Stock Discovery":

    st.header("Hidden AI Stock Discovery")

    search = st.text_input(
        "Search ticker or company"
    )

    sectors = st.multiselect(
        "Filter by sector",
        sorted(stocks["GICS Sector"].dropna().unique())
    )

    filtered = stocks.copy()

    if search:

        filtered = filtered[
            filtered["Ticker"].str.contains(
                search, case=False, na=False, regex=False
            )
            |
            filtered["Security"].str.contains(
                search, case=False, na=False, regex=False
            )
        ]

    if sectors:

        filtered = filtered[
            filtered["GICS Sector"].isin(sectors)
        ]

    st.metric("Candidates", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        filtered.head(20),
        x="Ticker",
        y="AI_Score",
        color="GICS Sector",
        title="Top AI Factor Scores"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.download_button(
        "Download CSV",
        filtered.to_csv(index=False),
        file_name=f"{market}_stocks.csv",
        mime="text/csv"
    )


# ==========================================
# 7. STRATEGY COMPARISON
# ==========================================

elif page == "Strategy Comparison":

    st.header("Strategy Comparison")

    returns = (
        equity.iloc[-1] / capital - 1
    ) * 100

    comparison = pd.DataFrame({
        "Strategy": returns.index,
        "Return": returns.values,
        "Final Capital": equity.iloc[-1].values
    })

    comparison = comparison.sort_values(
        "Return",
        ascending=False
    )

    fig = px.bar(
        comparison,
        x="Strategy",
        y="Return",
        color="Return",
        color_continuous_scale="RdYlGn",
        title="Strategy Returns (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig = px.line(
        equity,
        title="All Portfolio Equity Curves"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 8. RISK ANALYSIS
# ==========================================

elif page == "Risk Analysis":

    st.header("Portfolio Risk Analysis")

    sharpe = (
        daily_returns.mean()
        / daily_returns.std()
        * (252 ** 0.5)
        if daily_returns.std() > 0
        else float("nan")
    )

    win_rate = (
        daily_returns > 0
    ).mean() * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Sharpe Ratio", f"{sharpe:.2f}")

    col2.metric("Volatility", f"{volatility:.2f}%")

    col3.metric("Win Rate", f"{win_rate:.2f}%")

    col4.metric(
        "Maximum Drawdown",
        f"{drawdown.min():.2f}%"
    )

    fig = px.area(
        x=drawdown.index,
        y=drawdown.values,
        title="Portfolio Drawdown (%)",
        labels={"x": "Date", "y": "Drawdown (%)"}
    )

    fig.update_traces(
        line_color="red"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    fig = px.histogram(
        x=daily_returns * 100,
        nbins=40,
        title="Daily Return Distribution",
        labels={"x": "Daily Return (%)"}
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "Historical research simulation. "
    "Sharpe ratio assumes zero risk-free rate. "
    "Past performance does not guarantee future returns."
)