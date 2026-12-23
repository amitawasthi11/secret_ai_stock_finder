import sys
import subprocess
import base64
import yfinance as yf
import plotly.graph_objects as go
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
        "Market Selection",
        options=["India", "USA"],
        format_func=lambda x: (
        "India  |  INR"
       if x == "India"
       else "USA  |  USD"
       ),
        default="India",
        required=True,
        label_visibility="collapsed",
        width="stretch"
    )

    if market == "India":
        market_name = "NIFTY 50"
        market_currency = "INR"
        exchange = "NSE"
    else:
        market_name = "S&P 500 (SPY)"
        market_currency = "USD"
        exchange = "US EQUITIES"

    st.html(f"""
    <div style="
        display:flex;
        justify-content:space-between;
        align-items:center;
        margin-top:5px;
        font-size:11px;
        font-weight:600;
        letter-spacing:1px;
        opacity:0.8;
    ">
        <span>{exchange}</span>
        <span>{market_name}</span>
        <span>{market_currency}</span>
    </div>
    """)

navigation_items = {
    "Overview": ":material/dashboard: Overview",
    "Stock Discovery": ":material/search: Stock Screener",
    "Strategy Comparison": ":material/monitoring: Strategies",
    "Risk Analysis": ":material/shield: Risk Analytics"
}

page = st.segmented_control(
    "Navigation",
    options=list(navigation_items.keys()),
    format_func=lambda x: navigation_items[x],
    default="Overview",
    required=True,
    label_visibility="collapsed",
    width="stretch"
)

# ==========================================
# 3. LOAD MARKET DATA
# ==========================================

from src.daily import MARKETS, snapshot, target
from threadpoolctl import threadpool_limits

_, _, _, benchmark, capital = MARKETS[market]
currency = "₹" if market == "India" else "$"


@st.cache_data(max_entries=4, show_spinner=False)
def load_session(exchange, session):
    with threadpool_limits(limits=1):
        return snapshot(exchange, session)


session = target(market)


@st.fragment(run_every="60s")
def watch_close(displayed_session):
    if target(market) != displayed_session:
        st.rerun()


try:
    with st.spinner("Checking the latest close and preparing seven strategies…"):
        equity, stocks, prices = load_session(market, session)
except Exception:
    import logging
    logging.exception("Daily market update failed for %s", market)
    st.warning(f"No verified {market} close for {session.date()}. The exchange may be closed "
               "or prices may be delayed. Results are hidden. Retrying in five minutes.")
    @st.fragment(run_every="300s")
    def retry():
        if st.session_state.get("retry_started"):
            st.session_state.retry_started = False
            st.rerun()
        st.session_state.retry_started = True
    retry()
    st.stop()

st.session_state.retry_started = False
watch_close(session)
st.caption(f"{market} · Daily adjusted prices through {session.date()} · "
           f"Simulation starts {equity.index[0].date()} · Rolling three-year input window")

# ==========================================
# 4. STRATEGY SELECTION
# ==========================================

strategies = [
    column for column in equity.columns
    if column != benchmark
]


title_col, strategy_col = st.columns(
    [3, 1],
    vertical_alignment="center"
)

with title_col:

    page_titles = {
        "Overview": "Market Overview",
        "Stock Discovery": "Stock Screener",
        "Strategy Comparison": "Strategy Comparison",
        "Risk Analysis": "Risk Analytics"
    }

    st.html(f"""
    <div style="
        font-size:26px;
        font-weight:700;
        letter-spacing:-0.5px;
        margin-bottom:4px;
    ">
        {market} {page_titles[page]}
    </div>

    <div style="
        font-size:12px;
        font-weight:500;
        letter-spacing:1px;
        opacity:0.75;
    ">
        {benchmark} &nbsp; • &nbsp;
        {currency} &nbsp; • &nbsp;
        {len(stocks)} COMPANIES
    </div>
    """)

with strategy_col:

    strategy = st.selectbox(
        "Active Strategy",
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

      # ==========================================
    # PROFESSIONAL KPI CARDS
    # ==========================================

    col1, col2, col3, col4 = st.columns(4)

    # Calculate additional metrics
    profit_loss = values.iloc[-1] - capital

    excess_return = total_return - benchmark_return

    cumulative_returns = (
        values / capital - 1
    ) * 100

    benchmark_curve = (
        equity[benchmark] / capital - 1
    ) * 100

    # Card 1: Portfolio Value
    with col1:

        st.metric(
            label="Portfolio Value",
            value=f"{currency}{values.iloc[-1]:,.2f}",
            delta=f"{profit_loss:+,.2f} {market_currency}",
            border=True,
            chart_data=values.tolist(),
            chart_type="area"
        )

    # Card 2: Total Return
    with col2:

        st.metric(
            label="Total Return",
            value=f"{total_return:+.2f}%",
            delta=f"{excess_return:+.2f} pp vs benchmark",
            border=True,
            chart_data=cumulative_returns.tolist(),
            chart_type="line"
        )

    # Card 3: Benchmark Return
    with col3:

        st.metric(
            label=f"{benchmark} Return",
            value=f"{benchmark_return:+.2f}%",
            border=True,
            chart_data=benchmark_curve.tolist(),
            chart_type="area"
        )

    # Card 4: Maximum Drawdown
    with col4:

        st.metric(
            label="Maximum Drawdown",
            value=f"{drawdown.min():.2f}%",
            delta=f"{drawdown.iloc[-1]:.2f}% current",
            border=True,
            chart_data=drawdown.tolist(),
            chart_type="area"
        )
   
    fig = px.line(
    equity,
    y=[strategy, benchmark],
    title="Portfolio vs Benchmark"
)

    st.plotly_chart(
        fig,
        width="stretch"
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
    # ==========================================
    # INDIVIDUAL STOCK RESEARCH
    # ==========================================

    from src.config import RAW_DIR

    with st.container(border=True):

        st.subheader("Security Analysis")

        # Select stock
        selected_stock = st.selectbox(
            "Search Security",
            options=stocks["Ticker"].tolist(),
            format_func=lambda ticker: (
                f"{ticker} — "
                f"{stocks.loc[stocks['Ticker'] == ticker, 'Security'].iloc[0]}"
            )
        )

        if selected_stock not in prices.columns:
            st.warning("Price history unavailable.")
            st.stop()

        stock_prices = prices[selected_stock].dropna()

        if len(stock_prices) < 2:
            st.warning("Insufficient price history.")
            st.stop()

        # Calculate stock metrics
        latest_price = stock_prices.iloc[-1]

        previous_price = stock_prices.iloc[-2]

        daily_change = (
            latest_price / previous_price - 1
        ) * 100

        # Calculate 52-week range
        yearly_prices = stock_prices.loc[
            stock_prices.index[-1] - pd.Timedelta(weeks=52):
        ]

        high_52 = yearly_prices.max()

        low_52 = yearly_prices.min()

        # Moving averages
        ma20 = stock_prices.rolling(20).mean()

        ma50 = stock_prices.rolling(50).mean()
                # Bollinger Bands
        std20 = stock_prices.rolling(20).std()

        upper_band = ma20 + (2 * std20)

        lower_band = ma20 - (2 * std20)
        # Display metrics
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Last Adjusted Close",
            f"{currency}{latest_price:,.2f}",
            delta=f"{daily_change:+.2f}%",
            border=True
        )

        c2.metric(
            "52-Week High",
            f"{currency}{high_52:,.2f}",
            border=True
        )

        c3.metric(
            "52-Week Low",
            f"{currency}{low_52:,.2f}",
            border=True
        )

        c4.metric(
            "50-Day Average",
            f"{currency}{ma50.iloc[-1]:,.2f}",
            border=True
        )

        # Historical chart
              # ==========================================
        # ADVANCED PRICE CHART
        # ==========================================

      
        chart_type_col, show_ma, show_bb = st.columns(
            [2, 1, 1],
            vertical_alignment="center"
        )

        with chart_type_col:

            chart_type = st.segmented_control(
                "Chart Type",
                ["Candlestick", "Line"],
                default="Line",
                required=True,
                label_visibility="collapsed"
            )
        with show_ma:
            enable_ma = st.toggle(
                "Moving Averages",
                value=True
            )

        with show_bb:
            enable_bb = st.toggle(
                "Bollinger Bands",
                value=True
            )

          # Download candlestick data
        @st.cache_data(ttl=3600)
        def fetch_ohlc(ticker, start, end):

            data = yf.download(
                ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=True,
                progress=False
            )

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            return data.dropna(
                subset=["Open", "High", "Low", "Close"]
            )

        ohlc = pd.DataFrame()

        if chart_type == "Candlestick":

            try:
                with st.spinner("Loading price history..."):

                    ohlc = fetch_ohlc(
                        selected_stock,
                        stock_prices.index.min().date(),
                        (
                            stock_prices.index.max()
                            + pd.Timedelta(days=1)
                        ).date()
                    )

                if ohlc.empty or ohlc.index[-1].date() != session.date():
                    ohlc = pd.DataFrame()
                    st.warning("Latest candle unavailable. Showing verified closing prices.")

            except Exception as error:
                st.warning(f"Download failed: {error}")

        fig = go.Figure()

        # Upper Bollinger Band
        if enable_bb:

            fig.add_trace(
                go.Scatter(
                    x=upper_band.index,
                    y=upper_band,
                    name="Upper Band",
                    mode="lines",
                    line=dict(
                        color="rgba(59,130,246,0.5)",
                        width=1
                    )
                )
            )

            # Lower Bollinger Band
            fig.add_trace(
                go.Scatter(
                    x=lower_band.index,
                    y=lower_band,
                    name="Lower Band",
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(59,130,246,0.10)",
                    line=dict(
                        color="rgba(59,130,246,0.5)",
                        width=1
                    )
                )
            )

        # Stock price
                # Candlestick or line chart
        if chart_type == "Candlestick" and not ohlc.empty:

            fig.add_trace(
                go.Candlestick(
                    x=ohlc.index,
                    open=ohlc["Open"],
                    high=ohlc["High"],
                    low=ohlc["Low"],
                    close=ohlc["Close"],
                    name=selected_stock,
                    increasing_line_color="#10B981",
                    increasing_fillcolor="#10B981",
                    decreasing_line_color="#EF4444",
                    decreasing_fillcolor="#EF4444"
                )
            )

        else:

            fig.add_trace(
                go.Scatter(
                    x=stock_prices.index,
                    y=stock_prices,
                    name="Price",
                    mode="lines",
                    line=dict(
                        color="#1684F8",
                        width=2
                    )
                )
            )

        # Moving averages
        if enable_ma:

            fig.add_trace(
                go.Scatter(
                    x=ma20.index,
                    y=ma20,
                    name="MA 20",
                    mode="lines",
                    line=dict(
                        color="#F59E0B",
                        width=1.5
                    )
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=ma50.index,
                    y=ma50,
                    name="MA 50",
                    mode="lines",
                    line=dict(
                        color="#14B8A6",
                        width=1.5
                    )
                )
            )

        # Chart styling
        fig.update_layout(
            title=f"{selected_stock} — Price Analysis",
            height=480,
            hovermode="x unified",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",

            legend=dict(
                orientation="h",
                y=1.02,
                x=0
            ),

            margin=dict(
                l=10,
                r=10,
                t=90,
                b=10
            )
        )

        fig.update_xaxes(
            showgrid=False,
            rangeslider_visible=False
        )

        fig.update_yaxes(
            side="right",
            tickprefix=currency,
            gridcolor="rgba(128,128,128,0.15)"
        )

        # st.plotly_chart(
        #     fig,
        #     width="stretch",
        #     config={"displaylogo": False}
        # )

        st.plotly_chart(
            fig,
            width="stretch",
            theme="streamlit"
        )

        st.caption(
            f"Historical adjusted prices • "
            f"Last available date: "
            f"{stock_prices.index[-1]:%d %b %Y}"
        )
                # ==========================================
        # RELATIVE STRENGTH INDEX (RSI)
        # ==========================================

        st.divider()

        st.subheader("Momentum Analysis")

        # Calculate daily price changes
        delta = stock_prices.diff()

        # Separate gains and losses
        gain = delta.clip(lower=0)

        loss = -delta.clip(upper=0)

        # Exponentially smoothed averages
        avg_gain = gain.ewm(
            alpha=1/14,
            adjust=False,
            min_periods=14
        ).mean()

        avg_loss = loss.ewm(
            alpha=1/14,
            adjust=False,
            min_periods=14
        ).mean()

        # Calculate RSI
        rs = avg_gain / avg_loss

        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.mask(
            (avg_gain == 0) & (avg_loss == 0),
            50
        )

        latest_rsi = rsi.iloc[-1]

        # Determine momentum condition
        if pd.isna(latest_rsi):
            condition = "Insufficient data"

        elif latest_rsi >= 70:
            condition = "Overbought"

        elif latest_rsi <= 30:
            condition = "Oversold"

        else:
            condition = "Neutral"

        # Display indicator metrics
        r1, r2, r3 = st.columns(3)

        r1.metric(
            "RSI (14)",
            f"{latest_rsi:.2f}",
            border=True
        )

        r2.metric(
            "Momentum State",
            condition,
            border=True
        )

        r3.metric(
            "RSI Change",
            f"{rsi.diff().iloc[-1]:+.2f}",
            border=True
        )

        # Create RSI chart
        fig_rsi = px.line(
            x=rsi.index,
            y=rsi.values
        )

        fig_rsi.update_traces(
            line=dict(
                color="#8B5CF6",
                width=2
            )
        )

        # Overbought zone
        fig_rsi.add_hrect(
            y0=70,
            y1=100,
            fillcolor="red",
            opacity=0.08,
            line_width=0
        )

        # Oversold zone
        fig_rsi.add_hrect(
            y0=0,
            y1=30,
            fillcolor="green",
            opacity=0.08,
            line_width=0
        )

        fig_rsi.add_hline(
            y=70,
            line_dash="dash",
            line_color="#EF4444"
        )

        fig_rsi.add_hline(
            y=30,
            line_dash="dash",
            line_color="#10B981"
        )

        fig_rsi.add_hline(
            y=50,
            line_dash="dot",
            line_color="gray"
        )

        fig_rsi.update_layout(
            height=300,
            hovermode="x unified",
            xaxis_title=None,
            yaxis_title=None,
            yaxis_range=[0, 100],
            margin=dict(
                l=10,
                r=10,
                t=20,
                b=10
            ),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )

        fig_rsi.update_yaxes(
            side="right",
            gridcolor="rgba(128,128,128,0.12)"
        )

        fig_rsi.update_xaxes(
            showgrid=False
        )

        st.plotly_chart(
            fig_rsi,
            width="stretch"
        )
                # ==========================================
        # MACD INDICATOR
        # ==========================================

        st.divider()

        st.subheader("Trend & Momentum")

        # Calculate exponential moving averages
        ema12 = stock_prices.ewm(
            span=12,
            adjust=False
        ).mean()

        ema26 = stock_prices.ewm(
            span=26,
            adjust=False
        ).mean()

        # Calculate MACD line
        macd = ema12 - ema26

        # Calculate signal line
        signal = macd.ewm(
            span=9,
            adjust=False
        ).mean()

        # Calculate histogram
        histogram = macd - signal

        # Determine momentum direction
        if macd.iloc[-1] > signal.iloc[-1]:
            trend = "Bullish"

        elif macd.iloc[-1] < signal.iloc[-1]:
            trend = "Bearish"

        else:
            trend = "Neutral"

        # Display MACD metrics
        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "MACD",
            f"{macd.iloc[-1]:.2f}",
            border=True
        )

        m2.metric(
            "Signal Line",
            f"{signal.iloc[-1]:.2f}",
            border=True
        )

        m3.metric(
            "Histogram",
            f"{histogram.iloc[-1]:+.2f}",
            border=True
        )

        m4.metric(
            "Momentum",
            trend,
            border=True
        )

        # Histogram colors
        colors = [
            "#10B981" if value >= 0 else "#EF4444"
            for value in histogram
        ]

        # Create MACD chart
        fig_macd = go.Figure()

        # Histogram bars
        fig_macd.add_trace(
            go.Bar(
                x=histogram.index,
                y=histogram,
                name="Histogram",
                marker_color=colors,
                opacity=0.75
            )
        )

        # MACD line
        fig_macd.add_trace(
            go.Scatter(
                x=macd.index,
                y=macd,
                name="MACD",
                mode="lines",
                line=dict(
                    color="#1684F8",
                    width=2
                )
            )
        )

        # Signal line
        fig_macd.add_trace(
            go.Scatter(
                x=signal.index,
                y=signal,
                name="Signal",
                mode="lines",
                line=dict(
                    color="#F59E0B",
                    width=2
                )
            )
        )

        # Zero reference line
        fig_macd.add_hline(
            y=0,
            line_dash="dot",
            line_color="gray"
        )

        # Professional chart styling
        fig_macd.update_layout(
            height=340,
            hovermode="x unified",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",

            legend=dict(
                orientation="h",
                y=1.05,
                x=0
            ),

            margin=dict(
                l=10,
                r=10,
                t=40,
                b=10
            )
        )

        fig_macd.update_xaxes(
            showgrid=False
        )

        fig_macd.update_yaxes(
            side="right",
            gridcolor="rgba(128,128,128,0.15)"
        )

        st.plotly_chart(
            fig_macd,
            width="stretch",
            config={"displaylogo": False}
        )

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

        # ==========================================
    # PORTFOLIO PERFORMANCE CHART
    # ==========================================

    with st.container(border=True):

        chart_title, chart_mode, chart_range = st.columns(
            [2, 1.3, 1.5],
            vertical_alignment="center"
        )

        with chart_title:
            st.subheader("Portfolio Performance")

        with chart_mode:

            display_mode = st.segmented_control(
                "Display Mode",
                ["Value", "Return %"],
                default="Value",
                required=True,
                label_visibility="collapsed",
                width="stretch"
            )

        with chart_range:

            period = st.segmented_control(
                "Time Range",
                ["1M", "3M", "6M", "ALL"],
                default="ALL",
                required=True,
                label_visibility="collapsed",
                width="stretch"
            )

        # Select strategy and benchmark
        chart_data = equity[
            [strategy, benchmark]
        ].copy()

        # Filter historical period
        months = {
            "1M": 1,
            "3M": 3,
            "6M": 6
        }

        if period != "ALL":

            start_date = (
                chart_data.index.max()
                - pd.DateOffset(months=months[period])
            )

            chart_data = chart_data.loc[start_date:]

        # Switch between value and returns
        if display_mode == "Return %":

            base = (
                capital
                if period == "ALL"
                else chart_data.iloc[0]
            )

            chart_data = (
                chart_data / base - 1
            ) * 100

        # Create interactive chart
        fig = px.line(
            chart_data,
            color_discrete_map={
                strategy: "#1684F8",
                benchmark: "#D97706"
            }
        )

        fig.update_traces(
            line=dict(width=2.5),
            hovertemplate=(
                "%{y:.2f}%"
                if display_mode == "Return %"
                else currency + "%{y:,.2f}"
            )
        )

        # Professional chart layout
        fig.update_layout(
            height=440,
            hovermode="x unified",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",

            margin=dict(
                l=10,
                r=10,
                t=45,
                b=10
            ),

            legend=dict(
                title=None,
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0
            ),

            xaxis_title=None,
            yaxis_title=None,

            font=dict(
                size=12
            )
        )

        fig.update_xaxes(
            showgrid=False,
            tickformat="%d %b",
            showline=False,
            zeroline=False
        )

        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(128,128,128,0.15)",
            side="right",
            tickprefix=(
                currency if display_mode == "Value"
                else ""
            ),
            ticksuffix=(
                "%" if display_mode == "Return %"
                else ""
            ),
            tickformat=",.2f"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            theme="streamlit",
            config={
                "displaylogo": False,
                "scrollZoom": False
            }
        )

        st.caption(
            f"{chart_data.index.min():%d %b %Y} — "
            f"{chart_data.index.max():%d %b %Y}  •  "
            f"{len(chart_data)} observations"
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