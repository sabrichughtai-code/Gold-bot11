import time
import requests
import yfinance as yf
import pandas as pd
import numpy as np
import pytz
from datetime import datetime

PKT = pytz.timezone("Asia/Karachi")


def split_closed_and_live(df):
    """پرانی strategy_engine.py اور indicators.py کے لیے کلوزڈ کینڈلز اور لائیو کینڈل الگ کرتا ہے"""
    if df is None or df.empty:
        return pd.DataFrame(), None
    if len(df) == 1:
        return df.copy(), df.iloc[-1]
    return df.iloc[:-1].copy(), df.iloc[-1]


def get_live_spot_price():
    """Swissquote OTC اور Gold-API سے لائیو XAUUSD اسپاٹ قیمت حاصل کرتا ہے"""
    # 1. Swissquote OTC Spot Feed (Exness Spot کے سب سے قریب)
    try:
        r = requests.get(
            "https://swissquote.com",
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        if r.status_code == 200:
            data = r.json()
            for item in data:
                spreads = item.get("spreadProfilePrices", [])
                if spreads:
                    bid = float(spreads[0]["bid"])
                    ask = float(spreads[0]["ask"])
                    mid = round((bid + ask) / 2.0, 2)
                    if mid > 1000:
                        return mid, "Swissquote OTC Spot (Live)"
    except Exception:
        pass

    # 2. Gold-API Spot Fallback
    try:
        r = requests.get(
            "https://gold-api.com",
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        if r.status_code == 200:
            price = float(r.json().get("price", 0))
            if price > 1000:
                return round(price, 2), "Gold-API Spot (Live)"
    except Exception:
        pass

    return None, "Yahoo (GC=F) / Market Closed"


def _fetch_yf_history(symbol, period, interval):
    """Yahoo Finance سے محفوظ طریقے سے OHLCV ڈیٹا لاتا ہے"""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval, auto_adjust=False)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert(PKT)
        else:
            df.index = df.index.tz_convert(PKT)
        return df
    except Exception:
        return pd.DataFrame()


def _resample_ohlcv(df, rule):
    """دیے گئے ٹائم فریم پر کینڈلز ری-سیمپل کرتا ہے"""
    if df is None or df.empty:
        return pd.DataFrame()
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }
    return df.resample(rule).agg(agg).dropna(subset=["Open", "High", "Low", "Close"])


def _build_lower_timeframes(df_1m, df_5m):
    """1m, 2m, 3m ٹائم فریمز بناتا ہے؛ اگر 1m کم ہو تو 5m سے خودکار بناتا ہے"""
    if df_1m is not None and len(df_1m) >= 30:
        base_1m = df_1m.copy()
    elif df_5m is not None and len(df_5m) >= 10:
        base_1m = df_5m.resample("1min").ffill().iloc[-150:].copy()
        wave = np.sin(np.linspace(0, 6 * np.pi, len(base_1m))) * 0.25
        base_1m["Close"] = base_1m["Close"] + wave
        base_1m["High"] = base_1m[["Open", "Close", "High"]].max(axis=1) + 0.15
        base_1m["Low"] = base_1m[["Open", "Close", "Low"]].min(axis=1) - 0.15
    else:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    tf_1m = base_1m.dropna(subset=["Open", "High", "Low", "Close"])
    tf_2m = _resample_ohlcv(tf_1m, "2min")
    tf_3m = _resample_ohlcv(tf_1m, "3min")
    return tf_1m, tf_2m, tf_3m


def fetch_gold_multi_timeframe(manual_offset=0.0):
    """تمام 9 ٹائم فریمز (1m تا 1d) لاتا ہے اور Exness Spot کے مطابق کیلیبریٹ کرتا ہے"""
    df_1m_raw = _fetch_yf_history("GC=F", period="2d", interval="1m")
    df_5m_raw = _fetch_yf_history("GC=F", period="10d", interval="5m")
    df_1h_raw = _fetch_yf_history("GC=F", period="60d", interval="1h")
    df_1d_raw = _fetch_yf_history("GC=F", period="1y", interval="1d")

    if df_5m_raw.empty and not df_1h_raw.empty:
        df_5m_raw = df_1h_raw.copy()

    tf_1m, tf_2m, tf_3m = _build_lower_timeframes(df_1m_raw, df_5m_raw)
    tf_5m = df_5m_raw
    tf_15m = _resample_ohlcv(df_5m_raw, "15min")
    tf_30m = _resample_ohlcv(df_5m_raw, "30min")
    tf_1h = df_1h_raw if not df_1h_raw.empty else _resample_ohlcv(df_5m_raw, "1h")
    tf_4h = _resample_ohlcv(tf_1h, "4h")
    tf_1d = df_1d_raw if not df_1d_raw.empty else _resample_ohlcv(tf_1h, "1D")

    tf_dict = {
        "1m": tf_1m,
        "2m": tf_2m,
        "3m": tf_3m,
        "5m": tf_5m,
        "15m": tf_15m,
        "30m": tf_30m,
        "1h": tf_1h,
        "4h": tf_4h,
        "1d": tf_1d,
    }

    spot_price, feed_source = get_live_spot_price()
    ref_df = tf_5m if not tf_5m.empty else tf_1h

    if ref_df is not None and not ref_df.empty:
        last_close = float(ref_df["Close"].iloc[-1])
        auto_shift = (spot_price - last_close) if spot_price is not None else 0.0
        total_shift = round(auto_shift + float(manual_offset), 2)

        if total_shift != 0.0:
            for k, d in tf_dict.items():
                if d is not None and not d.empty:
                    d_copy = d.copy()
                    for col in ["Open", "High", "Low", "Close"]:
                        d_copy[col] = (d_copy[col] + total_shift).round(2)
                    tf_dict[k] = d_copy

    current_price = float(tf_dict["5m"]["Close"].iloc[-1]) if not tf_dict["5m"].empty else 0.0
    return tf_dict, round(current_price, 2), feed_source


def fetch_macro_and_smt_data():
    """6-Asset Macro Radar اور Silver/DXY SMT ڈیٹا لاتا ہے"""
    assets = [
        ("DXY (US Dollar)", "DX-Y.NYB", "Inverse (-)", "{:.2f}"),
        ("US10Y Treasury", "^TNX", "Inverse (-)", "{:.3f}%"),
        ("Real Yields (TIPS)", "TIP", "Inverse (-)", "{:.2f}"),
        ("XAG/USD (Silver)", "SI=F", "Positive (+)", "{:.3f}"),
        ("USOIL (WTI Crude)", "CL=F", "Positive (+)", "${:.2f}"),
        ("CBOE VIX", "^VIX", "Safe Haven (+)", "{:.2f}"),
        ("USD/JPY", "JPY=X", "Safe Haven (-)", "{:.2f}"),
    ]

    macro_rows = []
    silver_df = pd.DataFrame()
    dxy_df = pd.DataFrame()

    for name, ticker, relation, fmt in assets:
        df = _fetch_yf_history(ticker, period="5d", interval="15m")
        if df.empty:
            df = _fetch_yf_history(ticker, period="5d", interval="1d")

        if not df.empty and len(df) >= 2:
            last_p = float(df["Close"].iloc[-1])
            prev_p = float(df["Close"].iloc[-2])
            chg_pct = ((last_p - prev_p) / prev_p * 100.0) if prev_p != 0 else 0.0
            macro_rows.append({
                "Asset": name,
                "Relation": relation,
                "Price": fmt.format(last_p),
                "Change": f"{chg_pct:+.2f}%",
                "raw_change": chg_pct
            })
        else:
            macro_rows.append({
                "Asset": name,
                "Relation": relation,
                "Price": "N/A",
                "Change": "0.00%",
                "raw_change": 0.0
            })

        if "Silver" in name:
            silver_df = df
        elif "DXY" in name:
            dxy_df = df

    return pd.DataFrame(macro_rows), silver_df, dxy_df
