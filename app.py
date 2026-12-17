#!/usr/bin/env python3

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from Data_Fetching import (build_rolling_ratings, clean_market_data, get_market_data, get_company_name,)


# Set up the main page layout and title
st.set_page_config(page_title="Stocks and Shares Dashboard", layout="wide")
st.title("Stocks and Shares Dashboard")

# Default tickers
DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "JPM",
    "V",
    "JNJ",
]


# Sidebar controls for navigation and data settings
st.sidebar.header("Navigation")
selected_view = st.sidebar.radio(
    "Select a view",
    ["Average Overall", "Lowest Risk", "Highest Profit", "High Risk"],
)

st.sidebar.header("Data & Chart Settings")
period = st.sidebar.selectbox("Historical period", ["1mo", "3mo", "6mo", "1y"], index=1)
rolling_window = st.sidebar.slider("Rolling window (days)", min_value=5, max_value=60, value=20)
zoom_days = st.sidebar.slider("Zoom range (last N days)", min_value=5, max_value=180, value=30)


@st.cache_data(ttl=300)
def load_dashboard_data(tickers: list[str], selected_period: str, window: int):
    # Pull raw data and company names per ticker so we can reuse across views
    raw_by_ticker = {}
    cleaned_by_ticker = {}
    names_by_ticker = {}

    for ticker in tickers:
        raw_df = get_market_data(ticker, period=selected_period, interval="1d")
        raw_by_ticker[ticker] = raw_df
        cleaned_by_ticker[ticker] = clean_market_data(raw_df)
        names_by_ticker[ticker] = get_company_name(ticker)

    ratings = build_rolling_ratings(
        tickers=tickers,
        market_data_by_ticker=raw_by_ticker,
        window=window,
        max_stocks=100,
    )
    return cleaned_by_ticker, ratings, names_by_ticker


def build_ratings_table(
    cleaned_map: dict[str, pd.DataFrame],
    ratings_map: dict[str, dict],
    names_map: dict[str, str],
) -> pd.DataFrame:
    # Combine rolling risk metrics, company names, and overall return
    table_rows = []

    for ticker, metrics in ratings_map.items():
        df = cleaned_map.get(ticker, pd.DataFrame())
        period_return = 0.0

        if not df.empty and len(df) > 1 and "Close" in df.columns:
            start_close = float(df["Close"].iloc[0])
            end_close = float(df["Close"].iloc[-1])
            if start_close > 0:
                period_return = round(((end_close - start_close) / start_close) * 100, 2)

        row = {
            "Ticker": ticker,
            "Company": names_map.get(ticker, ticker),
            "Period Return (%)": period_return,
            "Last Close": metrics.get("last_close", 0.0),
            "Rolling Volatility": metrics.get("rolling_volatility", 0.0),
            "Downside Risk": metrics.get("downside_risk", 0.0),
            "Max Drawdown": metrics.get("max_drawdown", 0.0),
            "Risk Score": metrics.get("risk_score", 0.0),
        }
        table_rows.append(row)

    return pd.DataFrame(table_rows)


def render_zoom_chart(df: pd.DataFrame, ticker: str, days: int):
    # Plot a zoomed slice of recent closing prices with Matplotlib
    if df.empty or "Date" not in df.columns or "Close" not in df.columns:
        st.info("No price history available for this ticker.")
        return

    zoomed = df.tail(days).copy()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(zoomed["Date"], zoomed["Close"], linewidth=2)
    ax.set_title(f"{ticker} Closing Price (Last {len(zoomed)} Days)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.autofmt_xdate()

    st.pyplot(fig)
    plt.close(fig)


cleaned_data, ratings_dict, names_dict = load_dashboard_data(DEFAULT_TICKERS, period, rolling_window)

if not ratings_dict:
    st.warning("No ticker ratings could be generated. Check the ticker list or connection.")
    st.stop()

ratings_df = build_ratings_table(cleaned_data, ratings_dict, names_dict)


# Render the chosen view
if selected_view == "Lowest Risk":
    st.subheader("Lowest Risk")
    st.caption("Sorted from lowest to highest composite risk score.")
    filtered_df = ratings_df.sort_values("Risk Score", ascending=True).reset_index(drop=True)

elif selected_view == "Highest Profit":
    st.subheader("Highest Profit")
    st.caption("Sorted from highest to lowest return over the selected period.")
    filtered_df = ratings_df.sort_values("Period Return (%)", ascending=False).reset_index(drop=True)

elif selected_view == "High Risk":
    st.subheader("High Risk")
    st.caption("Sorted from highest to lowest composite risk score.")
    filtered_df = ratings_df.sort_values("Risk Score", ascending=False).reset_index(drop=True)

else:
    st.subheader("Average Overall")
    st.caption("Summary averages across evaluated tickers.")
    filtered_df = ratings_df.sort_values("Ticker", ascending=True).reset_index(drop=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Average Return (%)", f"{filtered_df['Period Return (%)'].mean():.2f}%")
    c2.metric("Average Volatility", f"{filtered_df['Rolling Volatility'].mean():.4f}")
    c3.metric("Average Risk Score", f"{filtered_df['Risk Score'].mean():.4f}")


# Display the ranked or overview table
st.dataframe(filtered_df, use_container_width=True, hide_index=True)


# Zoomable chart section for inspecting individual tickers
st.divider()
st.subheader("Zoomed Price View")
available_tickers = filtered_df["Ticker"].tolist()
chosen_ticker = st.selectbox("Choose a ticker to inspect", available_tickers)
render_zoom_chart(cleaned_data.get(chosen_ticker, pd.DataFrame()), chosen_ticker, zoom_days)