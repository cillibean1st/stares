#!/bin/usr/env python3


import pandas as pd
import yfinance as yf
import numpy as np

# --- 1. Get market data ---
def get_market_data(ticker: str, period: str = "1mo", interval: str = "1d") -> pd.DataFrame:
    # Fetch historical market data for the given ticker symbol
    asset = yf.Ticker(ticker)
    data = asset.history(period=period, interval=interval)

    # Return an empty DataFrame if nothing came back
    if data.empty:
        return pd.DataFrame()

    # Keep dates easy to work with in charts and tables
    data = data.reset_index()
    return data


# --- 2. Clean Data ---
def clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    # Return an empty frame if there is nothing to clean
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy()

    # Move the date index into a standard column if needed
    if "Date" not in cleaned.columns and "Datetime" in cleaned.columns:
        cleaned = cleaned.rename(columns={"Datetime": "Date"})
    elif "Date" not in cleaned.columns and isinstance(cleaned.index, pd.DatetimeIndex):
        cleaned = cleaned.reset_index()
        if "index" in cleaned.columns:
            cleaned = cleaned.rename(columns={"index": "Date"})

    # Normalize timestamps and drop timezone offsets for easier plotting
    if "Date" in cleaned.columns:
        cleaned["Date"] = pd.to_datetime(cleaned["Date"], utc=True).dt.tz_localize(None)
        cleaned = cleaned.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

    # Ensure numeric price and volume columns are clean
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Drop rows missing a closing price, then forward-fill minor gaps
    if "Close" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["Close"])
        cleaned = cleaned.ffill()

    # Calculate daily returns for volatility and risk metrics
    if "Close" in cleaned.columns:
        cleaned["Return"] = cleaned["Close"].pct_change()

    return cleaned.reset_index(drop=True)

def clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    # Return an empty frame if there is nothing to clean
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy()

    # Move the date index into a standard column if needed
    if "Date" not in cleaned.columns and "Datetime" in cleaned.columns:
        cleaned = cleaned.rename(columns={"Datetime": "Date"})
    elif "Date" not in cleaned.columns and isinstance(cleaned.index, pd.DatetimeIndex):
        cleaned = cleaned.reset_index()
        if "index" in cleaned.columns:
            cleaned = cleaned.rename(columns={"index": "Date"})

    # Normalize timestamps and drop timezone offsets for easier plotting
    if "Date" in cleaned.columns:
        cleaned["Date"] = pd.to_datetime(cleaned["Date"], utc=True).dt.tz_localize(None)
        cleaned = cleaned.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

    # Ensure numeric price and volume columns are clean
    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Drop rows missing a closing price, then forward-fill minor gaps
    if "Close" in cleaned.columns:
        cleaned = cleaned.dropna(subset=["Close"])
        cleaned = cleaned.ffill()

    # Calculate daily returns for volatility and risk metrics
    if "Close" in cleaned.columns:
        cleaned["Return"] = cleaned["Close"].pct_change()

    return cleaned.reset_index(drop=True)



# --- 3. Ticker Evaluating ---

def evaluate_ticker(df: pd.DataFrame, window: int = 20, trading_days: int = 252) -> dict:
    # Need enough rows to compute a rolling window cleanly
    if df.empty or "Return" not in df.columns or len(df) < window:
        return {}

    returns = df["Return"].dropna().tail(window)
    if returns.empty:
        return {}

    # Annualized volatility from rolling daily return standard deviation
    rolling_vol = float(returns.std() * np.sqrt(trading_days))

    # Downside deviation focuses only on negative returns (riskier swings)
    downside_returns = returns[returns < 0]
    downside_risk = (
        float(downside_returns.std() * np.sqrt(trading_days))
        if len(downside_returns) > 1
        else 0.0
    )

    # Max drawdown over the rolling window
    close_window = df["Close"].tail(window)
    rolling_peak = close_window.cummax()
    drawdown = (close_window - rolling_peak) / rolling_peak
    max_drawdown = float(abs(drawdown.min()))

    # Simple composite risk score (higher means higher volatility and drawdown risk)
    risk_score = round((rolling_vol * 0.5) + (downside_risk * 0.3) + (max_drawdown * 0.2), 4)

    return {
        "last_close": round(float(df["Close"].iloc[-1]), 4),
        "rolling_volatility": round(rolling_vol, 4),
        "downside_risk": round(downside_risk, 4),
        "max_drawdown": round(max_drawdown, 4),
        "risk_score": risk_score,
    }


def build_rolling_ratings(
    tickers: list[str],
    market_data_by_ticker: dict[str, pd.DataFrame],
    window: int = 20,
    max_stocks: int = 100,
) -> dict[str, dict]:
    # Keep the list capped at the top N tickers
    selected_tickers = tickers[:max_stocks]
    rolling_ratings: dict[str, dict] = {}

    for ticker in selected_tickers:
        raw_df = market_data_by_ticker.get(ticker, pd.DataFrame())
        cleaned_df = clean_market_data(raw_df)
        metrics = evaluate_ticker(cleaned_df, window=window)

        if metrics:
            rolling_ratings[ticker] = metrics

    return rolling_ratings

# --- COMPANIES REAL NAMES ---
def get_company_name(ticker: str) -> str:
    # Look up the company's full or short name from Yahoo Finance
    try:
        info = yf.Ticker(ticker).info
        return info.get("longName") or info.get("shortName") or ticker
    except Exception:
        return ticker


# --- 4. live rating all stocks and shares brands to make it a wider data frame

