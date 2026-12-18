#!/usr/bin/env python3

import numpy as np
import pandas as pd
import requests
import yfinance as yf


def get_dynamic_top_tickers(limit: int = 50) -> list[str]:
    tickers: list[str] = []

    if hasattr(yf, "screen"):
        for screener_name in (
            "most_actives",
            "day_gainers",
            "growth_technology_stocks",
            "undervalued_growth_stocks",
        ):
            try:
                result = yf.screen(screener_name)
                quotes = result.get("quotes", []) if isinstance(result, dict) else []
                for item in quotes:
                    symbol = item.get("symbol")
                    if symbol:
                        sym = str(symbol).strip().upper()
                        if sym and sym not in tickers:
                            tickers.append(sym)
                    if len(tickers) >= limit:
                        return tickers[:limit]
            except Exception as exc:
                print(f"Screener '{screener_name}' failed: {exc}")

    if len(tickers) < limit:
        try:
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            tables = pd.read_html(response.text)
            if tables and "Symbol" in tables[0].columns:
                for raw_sym in tables[0]["Symbol"].dropna().astype(str):
                    sym = raw_sym.strip().upper().replace(".", "-")
                    if sym and sym not in tickers:
                        tickers.append(sym)
                    if len(tickers) >= limit:
                        return tickers[:limit]
        except Exception as exc:
            print(f"Index fallback failed: {exc}")

    return tickers[:limit]


def get_market_data(ticker: str, period: str = "1mo", interval: str = "1d") -> pd.DataFrame:
    if not ticker:
        return pd.DataFrame()
    try:
        asset = yf.Ticker(ticker)
        data = asset.history(period=period, interval=interval)
        if data is None or data.empty:
            return pd.DataFrame()
        return data.reset_index()
    except Exception as exc:
        print(f"Failed to fetch data for {ticker}: {exc}")
        return pd.DataFrame()


def clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    cleaned = df.copy()

    if "Date" not in cleaned.columns and "Datetime" in cleaned.columns:
        cleaned = cleaned.rename(columns={"Datetime": "Date"})
    elif "Date" not in cleaned.columns and isinstance(cleaned.index, pd.DatetimeIndex):
        cleaned = cleaned.reset_index()
        if "index" in cleaned.columns:
            cleaned = cleaned.rename(columns={"index": "Date"})

    if "Date" in cleaned.columns:
        cleaned["Date"] = pd.to_datetime(cleaned["Date"], utc=True).dt.tz_localize(None)
        cleaned = cleaned.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "Close" not in cleaned.columns:
        return pd.DataFrame()

    cleaned = cleaned.dropna(subset=["Close"]).ffill()
    cleaned["Return"] = cleaned["Close"].pct_change()
    return cleaned.reset_index(drop=True)


def evaluate_ticker(df: pd.DataFrame, window: int = 20, trading_days: int = 252) -> dict:
    if df is None or df.empty or "Close" not in df.columns or len(df) < 2:
        return {}

    close = df["Close"].dropna()
    if len(close) < 2:
        return {}

    first_close = float(close.iloc[0])
    last_close = float(close.iloc[-1])
    if first_close <= 0:
        return {}

    period_return_pct = ((last_close - first_close) / first_close) * 100.0

    returns = df["Return"].dropna().tail(window) if "Return" in df.columns else close.pct_change().dropna().tail(window)
    if returns.empty:
        rolling_vol = 0.0
        downside_risk = 0.0
    else:
        rolling_vol = float(returns.std() * np.sqrt(trading_days))
        downside_returns = returns[returns < 0]
        downside_risk = (
            float(downside_returns.std() * np.sqrt(trading_days))
            if len(downside_returns) > 1
            else 0.0
        )

    close_window = close.tail(max(2, min(int(window), len(close))))
    rolling_peak = close_window.cummax()
    drawdown = (close_window - rolling_peak) / rolling_peak
    max_drawdown = float(abs(drawdown.min()))

    risk_score = round((rolling_vol * 0.5) + (downside_risk * 0.3) + (max_drawdown * 0.2), 4)

    return {
        "Period Return (%)": round(period_return_pct, 2),
        "Risk Score": risk_score,
        "Last Close": round(last_close, 4),
        "rolling_volatility": round(rolling_vol, 4),
        "downside_risk": round(downside_risk, 4),
        "max_drawdown": round(max_drawdown, 4),
    }


def build_rolling_ratings(
    tickers: list[str],
    market_data_by_ticker: dict[str, pd.DataFrame],
    window: int = 20,
    max_stocks: int = 100,
) -> dict[str, dict]:
    selected_tickers = list(tickers)[:max_stocks]
    rolling_ratings: dict[str, dict] = {}

    for ticker in selected_tickers:
        raw_df = market_data_by_ticker.get(ticker, pd.DataFrame())
        cleaned_df = clean_market_data(raw_df)
        metrics = evaluate_ticker(cleaned_df, window=window)
        if metrics:
            rolling_ratings[ticker] = metrics

    return rolling_ratings


def get_company_name(ticker: str) -> str:
    if not ticker:
        return ""
    try:
        asset = yf.Ticker(ticker)
        info = asset.info
        if isinstance(info, dict):
            for key in ("longName", "shortName", "displayName"):
                val = info.get(key)
                if val and str(val).strip():
                    return str(val).strip()
    except Exception:
        pass

    try:
        fast = getattr(yf.Ticker(ticker), "fast_info", None)
        if fast is not None:
            for attr in ("long_name", "short_name"):
                val = getattr(fast, attr, None)
                if val and str(val).strip():
                    return str(val).strip()
    except Exception:
        pass

    return ticker


def recommend_stocks(ratings_df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    if ratings_df is None or ratings_df.empty:
        return pd.DataFrame()

    df = ratings_df.copy()
    safe_risk = df["Risk Score"].clip(lower=0.05)
    df["Opportunity Score"] = (df["Period Return (%)"] / safe_risk).round(4)

    avg_return = df["Period Return (%)"].mean()
    avg_risk = df["Risk Score"].mean()

    def classify_row(row):
        if row["Period Return (%)"] > 0 and row["Risk Score"] <= avg_risk:
            if row["Period Return (%)"] >= max(avg_return, 0.0):
                return "Strong Pick"
            return "Steady Pick"
        if row["Period Return (%)"] > 0 and row["Risk Score"] > avg_risk:
            return "High Risk Watch"
        return "Avoid / Weak Trend"

    df["Recommendation"] = df.apply(classify_row, axis=1)
    return (
        df.sort_values("Opportunity Score", ascending=False)
        .reset_index(drop=True)
        .head(top_n)
    )