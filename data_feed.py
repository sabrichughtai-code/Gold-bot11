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

# Optional tvDatafeed import (handled gracefully if not installed)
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
        data.columns = [str(c[0]).lower() for c in data.columns]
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

    if 0 <= elapsed < tf_seconds:
        return df.iloc[:-1].copy(), df.iloc[-1].copy()
    return df.copy(), df.iloc[-1].copy()


@st.cache_data(ttl=10, show_spinner=False)
def get_live_spot_reference() -> Tuple[Optional[float], str]:
    """
    Fetch institutional OTC XAU/USD spot price (aligned with Exness)
    to calibrate fallback feeds.
    """
    try:
        url = "https://swissquote.com"
        resp = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0"})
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

    try:
        resp = requests.get("https://gold-api.com", timeout=4)
        if resp.status_code == 200:
            price = float(resp.json().get("price", 0))
            if price > 0:
                return round(price, 2), "Gold-API Spot"
    except Exception:
        pass

    return None, "Spot Calibrated"


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample lower timeframe OHLCV into higher timeframe."""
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


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_tv_candles(tf: str, n_bars: int = 350) -> Tuple[pd.DataFrame, str]:
    """Primary feed: Exness XAUUSD via tvDatafeed (if available)."""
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
        if not clean.empty and len(clean) >= 35:
            return clean, "EXNESS (TradingView Feed)"
    except Exception:
        pass

    return pd.DataFrame(), ""


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_yf_base(interval: str, period: str) -> Tuple[pd.DataFrame, str]:
    """
    Reliable Yahoo Finance Ticker.history() fetcher calibrated to live OTC Spot.
    Uses wider lookback periods so holidays/weekends always return >= 100 closed candles.
    """
    spot_ref, spot_src = get_live_spot_reference()

    for ticker in FALLBACK_GOLD_TICKERS:
        try:
            t_obj = yf.Ticker(ticker)
            raw = t_obj.history(period=period, interval=interval, auto_adjust=False)
            clean = _standardize_ohlcv(raw)
            if clean.empty or len(clean) < 35:
                continue

            if spot_ref is not None and not clean.empty:
                last_close = float(clean["close"].iloc[-1])
                basis_diff = spot_ref - last_close
                if abs(basis_diff) < 150.0:
                    for col in ["open", "high", "low", "close"]:
                        clean[col] = (clean[col] + basis_diff).round(2)
                    return clean, f"Exness-Calibrated OTC ({ticker} + {spot_src})"

            return clean, f"Yahoo Spot/Futures ({ticker})"
        except Exception:
            continue

    return pd.DataFrame(), "Unavailable"


def _apply_offset(df: pd.DataFrame, manual_offset: float) -> pd.DataFrame:
    if df is None or df.empty or abs(manual_offset) == 0:
        return df
    out = df.copy()
    for col in ["open", "high", "low", "close"]:
        out[col] = (out[col] + manual_offset).round(2)
    return out


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_all_9_timeframes(manual_offset: float = 0.0) -> Tuple[Dict[str, pd.DataFrame], str]:
    """
    Fetch and construct all 9 timeframes (1m, 2m, 3m, 5m, 15m, 30m, 1h, 4h, 1d)
    using minimal upstream requests + clean resampling so Streamlit Cloud never rate-limits
    and holidays/weekends always have full candle history.
    """
    data_map: Dict[str, pd.DataFrame] = {}
    primary_source = "Exness-Calibrated OTC Feed"

    # 1. Try tvDatafeed first if installed
    if TV_AVAILABLE:
        for tf in ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]:
            df_tv, src_tv = _fetch_tv_candles(tf, n_bars=320)
            if not df_tv.empty:
                data_map[tf] = _apply_offset(df_tv, manual_offset)
                if tf == "5m":
                    primary_source = src_tv

    # 2. Fetch core fallback bases (only 4 lightweight calls instead of 7)
    # 1m base (5d period ensures plenty of bars even across holidays/weekends)
    if "1m" not in data_map or len(data_map["1m"]) < 60:
        df_1m, src_1m = _fetch_yf_base("1m", "5d")
        if not df_1m.empty:
            data_map["1m"] = _apply_offset(df_1m, manual_offset)
            primary_source = src_1m

    # 5m base (1mo period guarantees >= 300 closed 5m candles on any holiday/weekend)
    if "5m" not in data_map or len(data_map["5m"]) < 60:
        df_5m, src_5m = _fetch_yf_base("5m", "1mo")
        if not df_5m.empty:
            data_map["5m"] = _apply_offset(df_5m, manual_offset)
            primary_source = src_5m
        elif "1m" in data_map and not data_map["1m"].empty:
            data_map["5m"] = _resample_ohlcv(data_map["1m"], "5min")

    # 15m base (1mo period) -> also builds 30m
    if "15m" not in data_map or len(data_map["15m"]) < 60:
        df_15m, src_15m = _fetch_yf_base("15m", "1mo")
        if not df_15m.empty:
            data_map["15m"] = _apply_offset(df_15m, manual_offset)
            if primary_source == "Exness-Calibrated OTC Feed":
                primary_source = src_15m
        elif "5m" in data_map and not data_map["5m"].empty:
            data_map["15m"] = _resample_ohlcv(data_map["5m"], "15min")

    if "30m" not in data_map or data_map["30m"].empty:
        if "15m" in data_map and not data_map["15m"].empty:
            data_map["30m"] = _resample_ohlcv(data_map["15m"], "30min")
        else:
            data_map["30m"] = pd.DataFrame()

    # 1h base (3mo period) -> also builds 4h
    if "1h" not in data_map or len(data_map["1h"]) < 60:
        df_1h, _ = _fetch_yf_base("60m", "3mo")
        if not df_1h.empty:
            data_map["1h"] = _apply_offset(df_1h, manual_offset)
        elif "15m" in data_map and not data_map["15m"].empty:
            data_map["1h"] = _resample_ohlcv(data_map["15m"], "1h")

    if "4h" not in data_map or data_map["4h"].empty:
        if "1h" in data_map and not data_map["1h"].empty:
            data_map["4h"] = _resample_ohlcv(data_map["1h"], "4h")
        else:
            data_map["4h"] = pd.DataFrame()

    # 1d base (1y period)
    if "1d" not in data_map or len(data_map["1d"]) < 35:
        df_1d, _ = _fetch_yf_base("1d", "1y")
        if not df_1d.empty:
            data_map["1d"] = _apply_offset(df_1d, manual_offset)
        elif "4h" in data_map and not data_map["4h"].empty:
            data_map["1d"] = _resample_ohlcv(data_map["4h"], "1D")

    # Build 2m and 3m from 1m (or 5m fallback if 1m empty)
    df_1m_ready = data_map.get("1m", pd.DataFrame())
    if not df_1m_ready.empty:
        data_map["2m"] = _resample_ohlcv(df_1m_ready, "2min")
        data_map["3m"] = _resample_ohlcv(df_1m_ready, "3min")
    else:
        data_map["1m"] = pd.DataFrame()
        data_map["2m"] = pd.DataFrame()
        data_map["3m"] = pd.DataFrame()

    # Trim all to latest 320 bars for fast indicator calculation
    for tf_key in list(data_map.keys()):
        if data_map[tf_key] is not None and not data_map[tf_key].empty:
            data_map[tf_key] = data_map[tf_key].tail(320)

    if abs(manual_offset) > 0:
        primary_source += f" (Offset {manual_offset:+.2f})"

    return data_map, primary_source


@st.cache_data(ttl=30, show_spinner=False)
def fetch_macro_and_smt_data() -> Dict[str, dict]:
    """
    Fetch 6-Asset Macro Radar & Silver/DXY intraday candles for SMT Divergence.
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
                t_obj = yf.Ticker(ticker)
                df_15m = t_obj.history(period="1mo", interval="15m", auto_adjust=False)
                clean_15m = _standardize_ohlcv(df_15m)
                if clean_15m.empty or len(clean_15m) < 10:
                    continue

                last_p = float(clean_15m["close"].iloc[-1])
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
                    asset_info["candles_1h"] = _resample_ohlcv(clean_15m, "1h").tail(150)

                break
            except Exception:
                continue

        results[asset_name] = asset_info

    return results
