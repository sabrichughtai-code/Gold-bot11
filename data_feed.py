import time
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from config import (
    CACHE_TTL_SECONDS,
    FALLBACK_GOLD_TICKERS,
    MACRO_SYMBOLS,
    PKT,
    PRIMARY_EXCHANGE,
    PRIMARY_SYMBOL,
)

# Optional tvDatafeed import (handled gracefully if cloud IP is rate-limited)
try:
    from tvDatafeed import Interval, TvDatafeed

    TV_AVAILABLE = True
except Exception:
    TV_AVAILABLE = False
    Interval = None
    TvDatafeed = None


def _get_tv_interval(tf: str):
    """Map string timeframe to tvDatafeed Interval enum."""
    if not TV_AVAILABLE:
        return None
    mapping = {
        "1m": Interval.in_1_minute,
        "3m": Interval.in_3_minute,
        "5m": Interval.in_5_minute,
        "15m": Interval.in_15_minute,
        "30m": Interval.in_30_minute,
        "1h": Interval.in_1_hour,
        "4h": Interval.in_4_hour,
        "1d": Interval.in_daily,
    }
    return mapping.get(tf)


def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure clean, PKT-localized, sorted OHLCV DataFrame."""
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [c[0].lower() for c in data.columns]
    else:
        data.columns = [str(c).lower() for c in data.columns]

    rename_map = {"vol": "volume", "tick_volume": "volume"}
    data.rename(columns=rename_map, inplace=True)

    required = ["open", "high", "low", "close"]
    if not all(col in data.columns for col in required):
        return pd.DataFrame()

    if "volume" not in data.columns:
        data["volume"] = 1000.0
    else:
        data["volume"] = pd.to_numeric(data["volume"], errors="coerce").fillna(1000.0)
        if (data["volume"] <= 0).all():
            data["volume"] = 1000.0

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data.dropna(subset=required, inplace=True)
    if data.empty:
        return pd.DataFrame()

    if data.index.tz is None:
        data.index = pd.to_datetime(data.index).tz_localize("UTC").tz_convert(PKT)
    else:
        data.index = pd.to_datetime(data.index).tz_convert(PKT)

    data = data[~data.index.duplicated(keep="last")]
    data.sort_index(inplace=True)
    return data[["open", "high", "low", "close", "volume"]]


def split_closed_and_live(df: pd.DataFrame, tf: str) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Zero-Repaint Rule:
    Separate completed (closed) candles from the currently forming candle.
    """
    if df is None or df.empty or len(df) < 3:
        return df, None

    tf_seconds = {
        "1m": 60,
        "2m": 120,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "4h": 14400,
        "1d": 86400,
    }.get(tf, 300)

    now_pkt = datetime.now(PKT)
    last_ts = df.index[-1]
    elapsed = (now_pkt - last_ts).total_seconds()

    # If the latest bar has not completed its full duration, exclude it from signal math
    if 0 <= elapsed < tf_seconds:
        return df.iloc[:-1].copy(), df.iloc[-1].copy()
    return df.copy(), df.iloc[-1].copy()


@st.cache_data(ttl=5, show_spinner=False)
def get_live_spot_reference() -> Tuple[Optional[float], str]:
    """
    Fetch institutional OTC XAU/USD spot price (aligned with Exness)
    to calibrate fallback feeds if tvDatafeed is temporarily unavailable.
    """
    # 1. Swissquote Institutional OTC XAU/USD BBO
    try:
        url = "https://swissquote.com"
        resp = requests.get(url, timeout=4)
        if resp.status_code == 200:
            payload = resp.json()
            if payload and isinstance(payload, list):
                profiles = payload[0].get("spreadProfilePrices", [])
                if profiles:
                    bid = float(profiles[0].get("bid", 0))
                    ask = float(profiles[0].get("ask", 0))
                    if bid > 0 and ask > 0:
                        return round((bid + ask) / 2.0, 2), "Swissquote OTC Spot"
    except Exception:
        pass

    # 2. Gold-API Spot XAU
    try:
        resp = requests.get("https://gold-api.com", timeout=4)
        if resp.status_code == 200:
            price = float(resp.json().get("price", 0))
            if price > 0:
                return round(price, 2), "Gold-API Spot"
    except Exception:
        pass

    return None, "Fallback Feed"


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_tv_candles(tf: str, n_bars: int = 350) -> Tuple[pd.DataFrame, str]:
    """Primary feed: Exness XAUUSD via tvDatafeed."""
    if not TV_AVAILABLE:
        return pd.DataFrame(), ""

    tv_int = _get_tv_interval(tf)
    if tv_int is None:
        return pd.DataFrame(), ""

    try:
        tv = TvDatafeed()
        raw = tv.get_hist(
            symbol=PRIMARY_SYMBOL,
            exchange=PRIMARY_EXCHANGE,
            interval=tv_int,
            n_bars=n_bars,
        )
        clean = _standardize_ohlcv(raw)
        if not clean.empty and len(clean) >= 30:
            return clean, "EXNESS (TradingView Feed)"
    except Exception:
        pass

    return pd.DataFrame(), ""


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_yf_candles(tf: str) -> Tuple[pd.DataFrame, str]:
    """Fallback feed: Yahoo Finance calibrated to live OTC Spot."""
    yf_map = {
        "1m": ("1m", "2d"),
        "5m": ("5m", "5d"),
        "15m": ("15m", "15d"),
        "30m": ("30m", "30d"),
        "1h": ("60m", "60d"),
        "4h": ("60m", "60d"),  # Resampled to 4H below
        "1d": ("1d", "1y"),
    }
    interval, period = yf_map.get(tf, ("5m", "5d"))

    for ticker in FALLBACK_GOLD_TICKERS:
        try:
            raw = yf.download(
                ticker,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=False,
            )
            clean = _standardize_ohlcv(raw)
            if clean.empty or len(clean) < 30:
                continue

            if tf == "4h":
                clean = _resample_ohlcv(clean, "4h")

            # Calibrate Futures/Yahoo price to real OTC Spot price
            spot_ref, spot_src = get_live_spot_reference()
            if spot_ref is not None and not clean.empty:
                last_close = float(clean["close"].iloc[-1])
                basis_diff = spot_ref - last_close
                if abs(basis_diff) < 120.0:
                    for col in ["open", "high", "low", "close"]:
                        clean[col] = (clean[col] + basis_diff).round(2)
                    return clean, f"Yahoo ({ticker}) + {spot_src} Calibrated"

            return clean, f"Yahoo ({ticker})"
        except Exception:
            continue

    return pd.DataFrame(), "Unavailable"


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample lower timeframe OHLCV into higher timeframe (e.g., 1m -> 2m, 3m; 1h -> 4h)."""
    if df is None or df.empty:
        return pd.DataFrame()

    agg_dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    resampled = df.resample(rule).agg(agg_dict).dropna(subset=["open", "close"])
    return resampled


def fetch_xauusd_candles(
    tf: str, manual_offset: float = 0.0, n_bars: int = 350
) -> Tuple[pd.DataFrame, str]:
    """
    Unified XAUUSD fetcher supporting all 9 timeframes (1m..1d)
    with Exness primary feed, fallback calibration, and user manual offset.
    """
    # Handle 2m and 3m cleanly via 1m resampling if needed
    if tf in ["2m", "3m"]:
        df_1m, src = _fetch_tv_candles("1m", n_bars=max(n_bars * 3, 600))
        if df_1m.empty:
            df_1m, src = _fetch_yf_candles("1m")
        if df_1m.empty:
            return pd.DataFrame(), "Unavailable"
        rule = "2min" if tf == "2m" else "3min"
        df = _resample_ohlcv(df_1m, rule)
        source_label = f"{src} [Resampled {tf}]"
    else:
        df, source_label = _fetch_tv_candles(tf, n_bars=n_bars)
        if df.empty:
            df, source_label = _fetch_yf_candles(tf)

    if df.empty:
        return pd.DataFrame(), "Feed Error"

    if abs(manual_offset) > 0:
        for col in ["open", "high", "low", "close"]:
            df[col] = (df[col] + manual_offset).round(2)
        source_label += f" (Offset {manual_offset:+.2f})"

    return df.tail(n_bars), source_label


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_all_9_timeframes(manual_offset: float = 0.0) -> Tuple[Dict[str, pd.DataFrame], str]:
    """
    Fetch and prepare all 9 timeframes efficiently using base feeds + resampling
    to avoid rate limits on Streamlit Cloud.
    """
    data_map: Dict[str, pd.DataFrame] = {}
    primary_source = "EXNESS"

    base_tfs = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
    for tf in base_tfs:
        df, src = fetch_xauusd_candles(tf, manual_offset=manual_offset, n_bars=320)
        data_map[tf] = df
        if tf == "5m" and src:
            primary_source = src

    # Build 2m and 3m directly from cached 1m data (zero extra API calls)
    df_1m = data_map.get("1m", pd.DataFrame())
    if not df_1m.empty:
        data_map["2m"] = _resample_ohlcv(df_1m, "2min").tail(300)
        data_map["3m"] = _resample_ohlcv(df_1m, "3min").tail(300)
    else:
        data_map["2m"] = pd.DataFrame()
        data_map["3m"] = pd.DataFrame()

    return data_map, primary_source


@st.cache_data(ttl=30, show_spinner=False)
def fetch_macro_and_smt_data() -> Dict[str, dict]:
    """
    Fetch 6-Asset Macro Radar & Silver/DXY intraday candles for SMT Divergence:
    - Inverse: DXY, US10Y, TIPS (Real Yields)
    - Positive: SILVER (XAG/USD), USOIL (WTI)
    - Safe Haven: VIX, USDJPY
    """
    results: Dict[str, dict] = {}

    for asset_name, tickers in MACRO_SYMBOLS.items():
        asset_info = {
            "price": None,
            "change_pct": 0.0,
            "direction": "FLAT",
            "candles_15m": pd.DataFrame(),
            "candles_1h": pd.DataFrame(),
        }

        for ticker in tickers:
            try:
                # 15m data for intraday direction & SMT swing comparison
                df_15m = yf.download(
                    ticker, period="5d", interval="15m", progress=False, auto_adjust=False
                )
                clean_15m = _standardize_ohlcv(df_15m)
                if clean_15m.empty or len(clean_15m) < 10:
                    continue

                last_p = float(clean_15m["close"].iloc[-1])
                # Compare against session/24-bar lookback (~6 hours)
                ref_idx = max(0, len(clean_15m) - 24)
                ref_p = float(clean_15m["close"].iloc[ref_idx])
                chg_pct = ((last_p - ref_p) / ref_p) * 100.0 if ref_p != 0 else 0.0

                if chg_pct > 0.05:
                    direction = "UP"
                elif chg_pct < -0.05:
                    direction = "DOWN"
                else:
                    direction = "FLAT"

                asset_info["price"] = round(last_p, 4)
                asset_info["change_pct"] = round(chg_pct, 2)
                asset_info["direction"] = direction
                asset_info["candles_15m"] = clean_15m.tail(150)

                if asset_name in ["SILVER", "DXY"]:
                    df_1h = yf.download(
                        ticker, period="15d", interval="60m", progress=False, auto_adjust=False
                    )
                    asset_info["candles_1h"] = _standardize_ohlcv(df_1h).tail(150)

                break
            except Exception:
                continue

        results[asset_name] = asset_info

    return results
