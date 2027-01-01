import streamlit as st
import pandas as pd
import numpy as np
import requests
import yfinance as yf
import pytz

PKT = pytz.timezone("Asia/Karachi")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# Safe URL builder so path segments never get stripped on mobile copy-paste
URL_SWISSQUOTE = "https://" + "/".join(["swissquote.com", "public-quotes", "bboquotes", "instrument", "XAU", "USD"])
URL_GOLD_API = "https://" + "/".join(["gold-api.com", "price", "XAU"])
URL_BINANCE_TICKER = "https://" + "/".join(["data-api.binance.vision", "api", "v3", "ticker", "price?symbol=PAXGUSDT"])
URL_BINANCE_KLINES = "https://" + "/".join(["data-api.binance.vision", "api", "v3", "klines"])
URL_OKX_CANDLES = "https://" + "/".join(["okx.com", "api", "v5", "market", "candles"])

@st.cache_data(ttl=2.0)
def get_institutional_spot():
    """Fetches true institutional XAU/USD spot price (Swissquote BBO -> Gold-API -> Binance PAXG)."""
    # 1. Swissquote Institutional Forex BBO Feed
    try:
        r = requests.get(URL_SWISSQUOTE, headers=HEADERS, timeout=2.5)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                prices = data[0].get("spreadProfilePrices", [])
                if prices:
                    bid = float(prices[0].get("bid", 0))
                    ask = float(prices[0].get("ask", 0))
                    mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0) else max(bid, ask)
                    if mid > 1000:
                        return round(mid, 2), "Swissquote Institutional Spot"
    except Exception:
        pass

    # 2. Gold-API Real-Time Spot
    try:
        r = requests.get(URL_GOLD_API, headers=HEADERS, timeout=2.5)
        if r.status_code == 200:
            val = float(r.json().get("price", 0))
            if val > 1000:
                return round(val, 2), "Gold-API Live Spot"
    except Exception:
        pass

    # 3. Binance Vision PAXGUSDT Spot Proxy
    try:
        r = requests.get(URL_BINANCE_TICKER, headers=HEADERS, timeout=2.5)
        if r.status_code == 200:
            val = float(r.json().get("price", 0))
            if val > 1000:
                return round(val, 2), "Binance Spot Proxy (PAXG)"
    except Exception:
        pass

    return None, "Unavailable"

def _fetch_binance_klines(tf="5m", limit=240):
    tf_map = {
        "1m": "1m", "2m": "1m", "3m": "3m", "5m": "5m",
        "15m": "15m", "30m": "30m", "1h": "1h", "4h": "4h", "1d": "1d"
    }
    b_tf = tf_map.get(tf, "5m")
    fetch_lim = min(500, limit * 2) if tf == "2m" else limit
    r = requests.get(
        URL_BINANCE_KLINES,
        params={"symbol": "PAXGUSDT", "interval": b_tf, "limit": fetch_lim},
        headers=HEADERS,
        timeout=4,
    )
    r.raise_for_status()
    rows = r.json()
    df = pd.DataFrame(rows, columns=[
        "OpenTime", "Open", "High", "Low", "Close", "Volume",
        "CloseTime", "QuoteVol", "Trades", "TakerBase", "TakerQuote", "Ignore"
    ])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = df[col].astype(float)
    df["Datetime"] = pd.to_datetime(df["OpenTime"], unit="ms", utc=True).dt.tz_convert(PKT)
    df.set_index("Datetime", inplace=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]]

    if tf == "2m":
        df = df.resample("2min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna().tail(limit)
    return df

def _fetch_okx_candles(tf="5m", limit=240):
    tf_map = {
        "1m": "1m", "2m": "1m", "3m": "3m", "5m": "5m",
        "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1D"
    }
    o_tf = tf_map.get(tf, "5m")
    fetch_lim = min(300, limit * 2) if tf == "2m" else min(300, limit)
    r = requests.get(
        URL_OKX_CANDLES,
        params={"instId": "XAUT-USDT", "bar": o_tf, "limit": fetch_lim},
        headers=HEADERS,
        timeout=4,
    )
    r.raise_for_status()
    rows = r.json().get("data", [])
    if not rows:
        raise ValueError("Empty OKX data")
    rows.reverse()
    df = pd.DataFrame(rows, columns=[
        "Time", "Open", "High", "Low", "Close", "Volume", "VolCcy", "VolCcyQuote", "Confirm"
    ])
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = df[col].astype(float)
    df["Datetime"] = pd.to_datetime(df["Time"].astype(np.int64), unit="ms", utc=True).dt.tz_convert(PKT)
    df.set_index("Datetime", inplace=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]]

    if tf == "2m":
        df = df.resample("2min").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna().tail(limit)
    return df

def _fetch_yahoo_fallback(tf="5m", limit=240):
    yf_map = {
        "1m": ("1m", "1d"), "2m": ("2m", "1d"), "3m": ("5m", "2d"),
        "5m": ("5m", "5d"), "15m": ("15m", "5d"), "30m": ("30m", "1mo"),
        "1h": ("60m", "1mo"), "4h": ("60m", "3mo"), "1d": ("1d", "6mo")
    }
    y_int, y_per = yf_map.get(tf, ("5m", "5d"))
    df = yf.download("GC=F", period=y_per, interval=y_int, progress=False)
    if df is None or df.empty:
        raise ValueError("Yahoo fallback empty")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(PKT)
    else:
        df.index = df.index.tz_convert(PKT)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if tf == "4h":
        df = df.resample("4h").agg({
            "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
        }).dropna()
    return df.tail(limit)

@st.cache_data(ttl=2.0)
def get_xau_candles(tf="5m", limit=240, auto_calibrate=True, manual_offset=0.0):
    """
    Returns (df, live_price, feed_label, eff_offset) where eff_offset aligns
    raw PAXGUSDT WebSocket ticks directly with institutional XAU/USD spot + user offset.
    """
    df = None
    src = "Unavailable"

    try:
        df = _fetch_binance_klines(tf, limit)
        src = "Binance Vision (PAXG/USDT)"
    except Exception:
        pass

    if df is None or df.empty:
        try:
            df = _fetch_okx_candles(tf, limit)
            src = "OKX Spot (XAUT/USDT)"
        except Exception:
            pass

    if df is None or df.empty:
        try:
            df = _fetch_yahoo_fallback(tf, limit)
            src = "Yahoo COMEX Fallback (GC=F)"
        except Exception:
            return pd.DataFrame(), 0.0, "All Feeds Offline", 0.0

    raw_close = float(df["Close"].iloc[-1])
    basis_diff = 0.0
    spot_label = ""

    if auto_calibrate and "Yahoo" not in src:
        spot_val, spot_src = get_institutional_spot()
        if spot_val is not None and abs(spot_val - raw_close) < 120.0:
            basis_diff = spot_val - raw_close
            spot_label = f" → {spot_src}"

    eff_offset = round(basis_diff + float(manual_offset), 2)
    if eff_offset != 0.0:
        for col in ["Open", "High", "Low", "Close"]:
            df[col] = df[col] + eff_offset

    live_price = round(float(df["Close"].iloc[-1]), 2)
    return df, live_price, f"{src}{spot_label}", eff_offset

@st.cache_data(ttl=90)
def get_macro_and_smt(gold_df):
    """Fetches DXY, US10Y, WTI Oil, Natural Gas, Silver & detects Gold vs. DXY SMT Divergence."""
    tickers = {
        "DXY": "DX-Y.NYB",
        "US10Y": "^TNX",
        "WTI_OIL": "CL=F",
        "NATGAS": "NG=F",
        "SILVER": "SI=F",
    }
    macro = {}
    dxy_series = None

    for key, sym in tickers.items():
        try:
            hist = yf.download(sym, period="2d", interval="15m", progress=False)
            if (hist is None or hist.empty) and key == "DXY":
                hist = yf.download("UUP", period="2d", interval="15m", progress=False)
            if hist is not None and len(hist) >= 4:
                if isinstance(hist.columns, pd.MultiIndex):
                    hist.columns = hist.columns.get_level_values(0)
                closes = hist["Close"].dropna()
                now_v = float(closes.iloc[-1])
                prev_v = float(closes.iloc[-8]) if len(closes) >= 8 else float(closes.iloc[0])
                pct = ((now_v - prev_v) / prev_v) * 100.0 if prev_v != 0 else 0.0
                macro[key] = {"val": round(now_v, 3 if key == "US10Y" else 2), "pct": round(pct, 2)}
                if key == "DXY":
                    dxy_series = hist
            else:
                macro[key] = {"val": None, "pct": 0.0}
        except Exception:
            macro[key] = {"val": None, "pct": 0.0}

    # Gold vs. DXY SMT (Smart Money Technique) Divergence Check
    smt_signal = "None (Correlated)"
    if gold_df is not None and len(gold_df) >= 25 and dxy_series is not None and len(dxy_series) >= 12:
        try:
            g_closed = gold_df.iloc[:-1]
            g_recent_low = float(g_closed["Low"].iloc[-12:].min())
            g_prior_low = float(g_closed["Low"].iloc[-24:-12].min())
            g_recent_high = float(g_closed["High"].iloc[-12:].max())
            g_prior_high = float(g_closed["High"].iloc[-24:-12].max())

            d_recent_high = float(dxy_series["High"].iloc[-6:].max())
            d_prior_high = float(dxy_series["High"].iloc[-12:-6].max())
            d_recent_low = float(dxy_series["Low"].iloc[-6:].min())
            d_prior_low = float(dxy_series["Low"].iloc[-12:-6].min())

            # Bullish SMT: Gold makes lower low, DXY fails to make higher high
            if g_recent_low < g_prior_low and d_recent_high <= d_prior_high:
                smt_signal = "Bullish SMT Divergence (Gold LL vs DXY LH)"
            # Bearish SMT: Gold makes higher high, DXY fails to make lower low
            elif g_recent_high > g_prior_high and d_recent_low >= d_prior_low:
                smt_signal = "Bearish SMT Divergence (Gold HH vs DXY HL)"
        except Exception:
            pass

    bull_votes = 0
    bear_votes = 0
    if macro["DXY"]["val"] is not None:
        if macro["DXY"]["pct"] < -0.05:
            bull_votes += 1
        elif macro["DXY"]["pct"] > 0.05:
            bear_votes += 1
    if macro["US10Y"]["val"] is not None:
        if macro["US10Y"]["pct"] < -0.15:
            bull_votes += 1
        elif macro["US10Y"]["pct"] > 0.15:
            bear_votes += 1
    if macro["SILVER"]["val"] is not None:
        if macro["SILVER"]["pct"] > 0.15:
            bull_votes += 1
        elif macro["SILVER"]["pct"] < -0.15:
            bear_votes += 1

    regime = "Neutral Macro"
    if bull_votes > bear_votes:
        regime = "Bullish Gold Tailwind"
    elif bear_votes > bull_votes:
        regime = "Bearish Gold Headwind"

    return {"assets": macro, "smt": smt_signal, "regime": regime}
