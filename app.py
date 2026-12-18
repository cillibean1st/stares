#!/usr/bin/env python3

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from Data_Fetching import (
    build_rolling_ratings,
    clean_market_data,
    get_company_name,
    get_dynamic_top_tickers,
    get_market_data,
    recommend_stocks,
)

BASE_DIR = Path(__file__).resolve().parent
CLOCK_SCRIPT = BASE_DIR / "ticker_clock.py"
TICK_FILE = BASE_DIR / "clock_tick.json"
PID_FILE = BASE_DIR / "ticker_clock.pid"

st.set_page_config(
    page_title="Dynamic Top-50 Stock Evaluator",
    layout="wide",
)


def is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def ensure_clock_running(interval_sec: float = 0.2) -> None:
    if not CLOCK_SCRIPT.exists():
        return

    if PID_FILE.exists():
        try:
            existing_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            if is_pid_running(existing_pid):
                return
        except ValueError:
            pass

    proc = subprocess.Popen(
        [sys.executable, str(CLOCK_SCRIPT), "--interval", str(interval_sec)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    except OSError:
        pass


def read_clock_tick() -> dict:
    if not TICK_FILE.exists():
        return {}
    try:
        return json.loads(TICK_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(ttl=300, show_spinner="Fetching live top-50 market tickers...")
def load_top_50_tickers() -> list[str]:
    fetched = get_dynamic_top_tickers(limit=50)
    if not fetched:
        return []
    cleaned = [str(sym).strip().upper() for sym in fetched if sym]
    return list(dict.fromkeys(cleaned))[:50]


@st.cache_data(ttl=300, show_spinner="Loading market data and rolling ratings...")
def load_dashboard_data(
    tickers: tuple[str, ...],
    period: str,
    rolling_window: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict], dict[str, str]]:
    cleaned_data: dict[str, pd.DataFrame] = {}
    names_dict: dict[str, str] = {}

    for ticker in tickers:
        raw_df = get_market_data(ticker, period=period)
        clean_df = clean_market_data(raw_df)
        if clean_df.empty:
            continue

        cleaned_data[ticker] = clean_df
        names_dict[ticker] = get_company_name(ticker)

    ratings_dict = (
        build_rolling_ratings(
            tickers=list(cleaned_data.keys()),
            market_data_by_ticker=cleaned_data,
            window=rolling_window,
            max_stocks=50,
        )
        if cleaned_data
        else {}
    )

    return cleaned_data, ratings_dict, names_dict


def build_ratings_table(
    ratings_dict: dict[str, dict],
    names_dict: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for ticker, metrics in ratings_dict.items():
        rows.append(
            {
                "Ticker": ticker,
                "Company": names_dict.get(ticker, ticker),
                "Period Return (%)": round(float(metrics.get("Period Return (%)", 0.0)), 2),
                "Risk Score": round(float(metrics.get("Risk Score", 0.0)), 4),
                "Last Close": round(float(metrics.get("Last Close", 0.0)), 2),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["Ticker", "Company", "Period Return (%)", "Risk Score", "Last Close"]
        )

    return pd.DataFrame(rows)


def filter_by_view(ratings_df: pd.DataFrame, view_mode: str) -> pd.DataFrame:
    if ratings_df.empty:
        return ratings_df

    if view_mode == "Lowest Risk":
        return ratings_df.sort_values(
            ["Risk Score", "Period Return (%)"], ascending=[True, False]
        ).reset_index(drop=True)
    if view_mode == "Highest Profit":
        return ratings_df.sort_values(
            ["Period Return (%)", "Risk Score"], ascending=[False, True]
        ).reset_index(drop=True)
    if view_mode == "High Risk":
        high_cutoff = ratings_df["Risk Score"].median()
        subset = ratings_df[ratings_df["Risk Score"] >= high_cutoff]
        return subset.sort_values("Period Return (%)", ascending=False).reset_index(drop=True)

    ranked = ratings_df.copy()
    safe_risk = ranked["Risk Score"].clip(lower=0.05)
    ranked["Opportunity Score"] = np.round(ranked["Period Return (%)"] / safe_risk, 4)
    return ranked.sort_values("Opportunity Score", ascending=False).reset_index(drop=True)


# Start clock automatically in the background
ensure_clock_running(interval_sec=0.2)

st.sidebar.title("Scanner Controls")

if st.sidebar.button("Refresh Top-50 Universe", width="stretch"):
    load_top_50_tickers.clear()
    load_dashboard_data.clear()
    st.rerun()

view_mode = st.sidebar.selectbox(
    "Strategy View",
    ["Average Overall", "Lowest Risk", "Highest Profit", "High Risk"],
)
period = st.sidebar.selectbox("Lookback Period", ["1mo", "3mo", "6mo", "1y"], index=0)
rolling_window = st.sidebar.slider("Rolling Window (days)", min_value=5, max_value=30, value=14)
top_n_recs = st.sidebar.slider("Recommendations Shown", min_value=3, max_value=15, value=5)
ui_refresh_sec = st.sidebar.slider("UI Auto-Refresh Interval (s)", min_value=2, max_value=60, value=10)

tick_info = read_clock_tick()
st.sidebar.caption(
    f"Clock Status: Active (Tick #{tick_info.get('tick', 0)} @ {tick_info.get('interval', 0.2)}s)"
)

TOP_50_TICKERS: list[str] = load_top_50_tickers()

st.title("Dynamic Top-50 Stock Evaluator")

if not TOP_50_TICKERS:
    st.error(
        "TOP_50_TICKERS is currently empty. Check `get_dynamic_top_tickers` in `Data_Fetching.py` "
        "and click **Refresh Top-50 Universe**."
    )
    st.stop()

st.caption(
    f"Active dynamic pool: **{len(TOP_50_TICKERS)}** live tickers — "
    f"{', '.join(TOP_50_TICKERS[:12])}{'...' if len(TOP_50_TICKERS) > 12 else ''}"
)


@st.fragment(run_every=ui_refresh_sec)
def render_live_evaluation(
    tickers: tuple[str, ...],
    selected_period: str,
    window: int,
    active_view: str,
    n_recs: int,
) -> None:
    latest_tick = read_clock_tick()
    if latest_tick:
        st.caption(
            f"Last clock tick: **#{latest_tick.get('tick', 0)}** "
            f"({latest_tick.get('timestamp', 'n/a')}) — auto-refreshing every {ui_refresh_sec}s"
        )

    cleaned_data, ratings_dict, names_dict = load_dashboard_data(
        tickers, selected_period, window
    )
    ratings_df = build_ratings_table(ratings_dict, names_dict)

    if ratings_df.empty:
        st.warning("No valid rating rows could be built from the current top-50 tickers.")
        return

    st.subheader("Top Stock Recommendations")
    st.caption(
        "Generated from the live top-50 universe using return relative to risk score. "
        "For research and screening only, not financial advice."
    )

    recs_df = recommend_stocks(ratings_df, top_n=n_recs)
    rec_cols = [
        c
        for c in [
            "Ticker",
            "Company",
            "Recommendation",
            "Opportunity Score",
            "Period Return (%)",
            "Risk Score",
            "Last Close",
        ]
        if c in recs_df.columns
    ]
    st.dataframe(recs_df[rec_cols], width="stretch", hide_index=True)

    st.divider()

    st.subheader(f"View: {active_view}")
    view_df = filter_by_view(ratings_df, active_view)
    st.dataframe(view_df, width="stretch", hide_index=True)

    available_tickers = [t for t in view_df["Ticker"].tolist() if t in cleaned_data]
    if available_tickers:
        selected_ticker = st.selectbox("Inspect Ticker Price History", available_tickers)
        hist_df = cleaned_data[selected_ticker]

        zoom_points = st.slider(
            "Zoom Window (recent data points)",
            min_value=min(10, len(hist_df)),
            max_value=len(hist_df),
            value=min(60, len(hist_df)),
        )
        zoomed = hist_df.tail(zoom_points)

        close_col = "Close" if "Close" in zoomed.columns else zoomed.columns[0]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(zoomed.index, zoomed[close_col], linewidth=2)
        ax.set_title(
            f"{selected_ticker} ({names_dict.get(selected_ticker, selected_ticker)}) — {close_col}"
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


render_live_evaluation(
    tuple(TOP_50_TICKERS),
    period,
    rolling_window,
    view_mode,
    top_n_recs,
)