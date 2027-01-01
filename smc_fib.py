import pandas as pd
import numpy as np
import pytz

PKT = pytz.timezone("Asia/Karachi")


def get_session_liquidity_levels(df_15m, df_1d):
    """Asian High/Low (05:00-13:00 PKT، آخری ٹریڈنگ ڈے فال بیک سمیت) اور PDH/PDL نکالتا ہے"""
    asian_high, asian_low = None, None
    pdh, pdl = None, None

    # 1. Asian Session Range (05:00 - 13:00 PKT)
    if df_15m is not None and not df_15m.empty:
        df = df_15m.copy()
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert(PKT)
        else:
            df.index = df.index.tz_convert(PKT)

        asian_candles = df[(df.index.hour >= 5) & (df.index.hour < 13)]
        if not asian_candles.empty:
            latest_date = asian_candles.index.date[-1]
            day_asian = asian_candles[asian_candles.index.date == latest_date]
            if not day_asian.empty:
                asian_high = round(float(day_asian["High"].max()), 2)
                asian_low = round(float(day_asian["Low"].min()), 2)

    # 2. Previous Day High / Low (PDH / PDL)
    if df_1d is not None and len(df_1d) >= 2:
        pdh = round(float(df_1d["High"].iloc[-2]), 2)
        pdl = round(float(df_1d["Low"].iloc[-2]), 2)
    elif df_15m is not None and len(df_15m) >= 20:
        pdh = round(float(df_15m["High"].iloc[:-10].max()), 2)
        pdl = round(float(df_15m["Low"].iloc[:-10].min()), 2)

    return {
        "asian_high": asian_high,
        "asian_low": asian_low,
        "pdh": pdh,
        "pdl": pdl
    }


def detect_smc_structures(df):
    """BOS, CHoCH, Bullish/Bearish Order Blocks اور Fair Value Gaps (FVG) نکالتا ہے"""
    if df is None or len(df) < 25:
        return {
            "structure": "NEUTRAL",
            "bos": "None",
            "choch": "None",
            "bullish_obs": [],
            "bearish_obs": [],
            "bullish_fvgs": [],
            "bearish_fvgs": [],
            "smc_bull_score": 25.0,
            "smc_bear_score": 25.0,
        }

    d = df.iloc[-60:].copy()
    highs = d["High"].values
    lows = d["Low"].values
    opens = d["Open"].values
    closes = d["Close"].values

    recent_swing_high = float(np.max(highs[-25:-5]))
    recent_swing_low = float(np.min(lows[-25:-5]))
    last_close = float(closes[-1])

    structure = "RANGING"
    bos = "None"
    choch = "None"
    bull_score = 20.0
    bear_score = 20.0

    if last_close > recent_swing_high:
        structure = "BULLISH"
        bos = f"Bullish BOS > {recent_swing_high:.2f}"
        bull_score += 35.0
    elif last_close < recent_swing_low:
        structure = "BEARISH"
        bos = f"Bearish BOS < {recent_swing_low:.2f}"
        bear_score += 35.0

    # Fair Value Gaps (FVG)
    bull_fvgs = []
    bear_fvgs = []
    for i in range(len(d) - 15, len(d) - 1):
        if i < 2:
            continue
        # Bullish FVG: Candle i-2 High < Candle i Low
        if highs[i - 2] < lows[i] and closes[i - 1] > opens[i - 1]:
            if last_close >= lows[i]:
                bull_fvgs.append((round(float(highs[i - 2]), 2), round(float(lows[i]), 2)))
        # Bearish FVG: Candle i-2 Low > Candle i High
        if lows[i - 2] > highs[i] and closes[i - 1] < opens[i - 1]:
            if last_close <= highs[i]:
                bear_fvgs.append((round(float(highs[i]), 2), round(float(lows[i - 2]), 2)))

    # Order Blocks (OB)
    bull_obs = []
    bear_obs = []
    for i in range(len(d) - 20, len(d) - 2):
        if i < 1:
            continue
        # Bullish OB: Down candle followed by strong up candle
        if closes[i] < opens[i] and closes[i + 1] > highs[i]:
            if last_close >= lows[i]:
                bull_obs.append((round(float(lows[i]), 2), round(float(highs[i]), 2)))
        # Bearish OB: Up candle followed by strong down candle
        if closes[i] > opens[i] and closes[i + 1] < lows[i]:
            if last_close <= highs[i]:
                bear_obs.append((round(float(lows[i]), 2), round(float(highs[i]), 2)))

    if bull_fvgs:
        bull_score += 20.0
    if bull_obs:
        bull_score += 20.0
    if bear_fvgs:
        bear_score += 20.0
    if bear_obs:
        bear_score += 20.0

    return {
        "structure": structure,
        "bos": bos,
        "choch": choch,
        "bullish_obs": bull_obs[-2:],
        "bearish_obs": bear_obs[-2:],
        "bullish_fvgs": bull_fvgs[-2:],
        "bearish_fvgs": bear_fvgs[-2:],
        "smc_bull_score": min(100.0, round(bull_score, 1)),
        "smc_bear_score": min(100.0, round(bear_score, 1)),
    }


def compute_fib_and_volume_profile(df):
    """Auto-Fibonacci OTE (0.618-0.786) اور Volume Profile (POC, VAH, VAL) نکالتا ہے"""
    if df is None or len(df) < 20:
        return {
            "ote_low": 0.0,
            "ote_high": 0.0,
            "impulse": "NEUTRAL",
            "ext_1272": 0.0,
            "ext_1618": 0.0,
            "poc": 0.0,
            "vah": 0.0,
            "val": 0.0,
            "fib_vp_bull": 25.0,
            "fib_vp_bear": 25.0,
        }

    d = df.iloc[-80:].copy()
    swing_high = float(d["High"].max())
    swing_low = float(d["Low"].min())
    high_idx = d["High"].idxmax()
    low_idx = d["Low"].idxmin()
    last_close = float(d["Close"].iloc[-1])

    diff = swing_high - swing_low
    if low_idx < high_idx:
        impulse = "BULLISH_IMPULSE"
        ote_high = round(swing_high - 0.618 * diff, 2)
        ote_low = round(swing_high - 0.786 * diff, 2)
        ext_1272 = round(swing_high + 0.272 * diff, 2)
        ext_1618 = round(swing_high + 0.618 * diff, 2)
    else:
        impulse = "BEARISH_IMPULSE"
        ote_low = round(swing_low + 0.618 * diff, 2)
        ote_high = round(swing_low + 0.786 * diff, 2)
        ext_1272 = round(swing_low - 0.272 * diff, 2)
        ext_1618 = round(swing_low - 0.618 * diff, 2)

    # Volume Profile (POC, VAH, VAL)
    prices = d["Close"].values
    vols = d["Volume"].values if "Volume" in d.columns and d["Volume"].sum() > 0 else np.ones(len(d))
    bins = np.linspace(swing_low, swing_high + 0.01, 25)
    hist, bin_edges = np.histogram(prices, bins=bins, weights=vols)
    poc_idx = int(np.argmax(hist))
    poc = round(float((bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2.0), 2)

    total_vol = np.sum(hist)
    sorted_indices = np.argsort(hist)[::-1]
    cum_vol = 0.0
    va_bins = []
    for idx in sorted_indices:
        cum_vol += hist[idx]
        va_bins.append(idx)
        if cum_vol >= 0.70 * total_vol:
            break

    vah = round(float(bin_edges[max(va_bins) + 1]), 2)
    val = round(float(bin_edges[min(va_bins)]), 2)

    fib_bull = 30.0 if last_close >= poc else 20.0
    fib_bear = 30.0 if last_close <= poc else 20.0

    if ote_low <= last_close <= ote_high:
        if impulse == "BULLISH_IMPULSE":
            fib_bull += 45.0
        else:
            fib_bear += 45.0

    return {
        "ote_low": ote_low,
        "ote_high": ote_high,
        "impulse": impulse,
        "ext_1272": ext_1272,
        "ext_1618": ext_1618,
        "poc": poc,
        "vah": vah,
        "val": val,
        "fib_vp_bull": min(100.0, round(fib_bull, 1)),
        "fib_vp_bear": min(100.0, round(fib_bear, 1)),
    }


def build_9tf_sr_table(tf_dict):
    """تمام 9 ٹائم فریمز (1m تا 1d) کا Support & Resistance میٹرکس بناتا ہے"""
    labels = [
        ("1m", "1 Minute"),
        ("2m", "2 Minutes"),
        ("3m", "3 Minutes"),
        ("5m", "5 Minutes"),
        ("15m", "15 Minutes"),
        ("30m", "30 Minutes"),
        ("1h", "1 Hour"),
        ("4h", "4 Hours"),
        ("1d", "Daily (1D)"),
    ]

    rows = []
    for key, label in labels:
        df = tf_dict.get(key)
        if df is None or len(df) < 3:
            rows.append({
                "Timeframe": label,
                "R2 (Strong)": "-",
                "R1 (Immediate)": "-",
                "Pivot / POC": "-",
                "S1 (Immediate)": "-",
                "S2 (Strong)": "-"
            })
            continue

        window = df.iloc[-30:] if len(df) >= 30 else df
        high_max = float(window["High"].max())
        low_min = float(window["Low"].min())
        prev_high = float(df["High"].iloc[-2])
        prev_low = float(df["Low"].iloc[-2])
        prev_close = float(df["Close"].iloc[-2])

        pivot = (prev_high + prev_low + prev_close) / 3.0
        r1 = (2 * pivot) - prev_low
        s1 = (2 * pivot) - prev_high
        r2 = max(high_max, pivot + (prev_high - prev_low))
        s2 = min(low_min, pivot - (prev_high - prev_low))

        rows.append({
            "Timeframe": label,
            "R2 (Strong)": f"{r2:.2f}",
            "R1 (Immediate)": f"{r1:.2f}",
            "Pivot / POC": f"{pivot:.2f}",
            "S1 (Immediate)": f"{s1:.2f}",
            "S2 (Strong)": f"{s2:.2f}"
        })

    return pd.DataFrame(rows)
