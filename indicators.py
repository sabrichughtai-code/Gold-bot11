from typing import Dict

import numpy as np
import pandas as pd

from config import INDICATOR_PARAMS


def _smma(series: pd.Series, length: int) -> pd.Series:
    """Smoothed Moving Average (Wilder's / Alligator SMMA)."""
    return series.ewm(alpha=1.0 / length, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range (ATR)."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return _smma(tr, period)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = _smma(gain, period)
    avg_loss = _smma(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_supertrend(
    df: pd.DataFrame, period: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """Compute Supertrend line and direction (+1 Bullish, -1 Bearish)."""
    hl2 = (df["high"] + df["low"]) / 2.0
    atr = compute_atr(df, period)

    upper_basic = hl2 + (multiplier * atr)
    lower_basic = hl2 - (multiplier * atr)

    upper_band = upper_basic.copy()
    lower_band = lower_basic.copy()
    direction = pd.Series(1, index=df.index, dtype=int)
    supertrend = pd.Series(np.nan, index=df.index, dtype=float)

    close = df["close"].values
    ub = upper_basic.values
    lb = lower_basic.values
    f_ub = upper_band.values.copy()
    f_lb = lower_band.values.copy()
    dir_arr = np.ones(len(df), dtype=int)
    st_arr = np.full(len(df), np.nan)

    for i in range(1, len(df)):
        # Final upper band
        if ub[i] < f_ub[i - 1] or close[i - 1] > f_ub[i - 1]:
            f_ub[i] = ub[i]
        else:
            f_ub[i] = f_ub[i - 1]

        # Final lower band
        if lb[i] > f_lb[i - 1] or close[i - 1] < f_lb[i - 1]:
            f_lb[i] = lb[i]
        else:
            f_lb[i] = f_lb[i - 1]

        # Trend direction
        if dir_arr[i - 1] == 1:
            dir_arr[i] = -1 if close[i] < f_lb[i] else 1
        else:
            dir_arr[i] = 1 if close[i] > f_ub[i] else -1

        st_arr[i] = f_lb[i] if dir_arr[i] == 1 else f_ub[i]

    out = pd.DataFrame(index=df.index)
    out["supertrend"] = st_arr
    out["st_dir"] = dir_arr
    return out


def compute_ichimoku(
    df: pd.DataFrame, tenkan: int = 9, kijun: int = 26, senkou_b: int = 52
) -> pd.DataFrame:
    """Compute Ichimoku Cloud components (aligned to current closed candle)."""
    high = df["high"]
    low = df["low"]

    tenkan_sen = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2.0
    kijun_sen = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2.0

    # Cloud spans active at the current bar (shifted forward by kijun periods)
    span_a = ((tenkan_sen + kijun_sen) / 2.0).shift(kijun)
    span_b = ((high.rolling(senkou_b).max() + low.rolling(senkou_b).min()) / 2.0).shift(kijun)

    # Unshifted future spans for cloud twist bias
    future_span_a = (tenkan_sen + kijun_sen) / 2.0
    future_span_b = (high.rolling(senkou_b).max() + low.rolling(senkou_b).min()) / 2.0

    out = pd.DataFrame(index=df.index)
    out["ichi_tenkan"] = tenkan_sen
    out["ichi_kijun"] = kijun_sen
    out["ichi_span_a"] = span_a
    out["ichi_span_b"] = span_b
    out["ichi_future_a"] = future_span_a
    out["ichi_future_b"] = future_span_b
    return out


def compute_alligator(
    df: pd.DataFrame, jaw_len: int = 13, teeth_len: int = 8, lips_len: int = 5
) -> pd.DataFrame:
    """Compute Bill Williams Alligator (Jaw, Teeth, Lips with classic shifts)."""
    median_price = (df["high"] + df["low"]) / 2.0
    jaw = _smma(median_price, jaw_len).shift(8)
    teeth = _smma(median_price, teeth_len).shift(5)
    lips = _smma(median_price, lips_len).shift(3)

    out = pd.DataFrame(index=df.index)
    out["alli_jaw"] = jaw
    out["alli_teeth"] = teeth
    out["alli_lips"] = lips
    return out


def compute_ttm_squeeze(
    df: pd.DataFrame,
    bb_len: int = 20,
    bb_mult: float = 2.0,
    kc_len: int = 20,
    kc_mult: float = 1.5,
) -> pd.DataFrame:
    """
    Compute TTM Squeeze:
    - sqz_on: Bollinger Bands are inside Keltner Channels (low-volatility coil)
    - sqz_mom: Linear regression momentum histogram
    """
    close = df["close"]
    basis = close.rolling(bb_len).mean()
    dev = close.rolling(bb_len).std()
    bb_upper = basis + bb_mult * dev
    bb_lower = basis - bb_mult * dev

    atr = compute_atr(df, kc_len)
    kc_mid = close.ewm(span=kc_len, adjust=False).mean()
    kc_upper = kc_mid + kc_mult * atr
    kc_lower = kc_mid - kc_mult * atr

    sqz_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)

    # Momentum oscillator (Close minus midline of Donchian & SMA)
    highest_h = df["high"].rolling(kc_len).max()
    lowest_l = df["low"].rolling(kc_len).min()
    mid_val = (((highest_h + lowest_l) / 2.0) + basis) / 2.0
    delta = close - mid_val

    # Fast linear regression slope approximation over kc_len
    x = np.arange(kc_len)
    x_mean = x.mean()
    denom = ((x - x_mean) ** 2).sum()

    def _linreg_last(vals):
        if np.isnan(vals).any():
            return np.nan
        slope = np.dot(x - x_mean, vals - vals.mean()) / denom
        intercept = vals.mean() - slope * x_mean
        return intercept + slope * (kc_len - 1)

    sqz_mom = delta.rolling(kc_len).apply(_linreg_last, raw=True)

    out = pd.DataFrame(index=df.index)
    out["sqz_on"] = sqz_on.fillna(False)
    out["sqz_mom"] = sqz_mom.fillna(0.0)
    return out


def compute_volume_flow(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Session VWAP, OBV, and Accumulation/Distribution (A/D) Line."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0, 1.0)

    # Session VWAP (resets each PKT calendar day)
    session_date = df.index.date
    tp_vol = typical_price * vol
    cum_tp_vol = tp_vol.groupby(session_date).cumsum()
    cum_vol = vol.groupby(session_date).cumsum()
    session_vwap = cum_tp_vol / cum_vol

    # On-Balance Volume (OBV)
    price_dir = np.sign(df["close"].diff()).fillna(0.0)
    obv = (price_dir * vol).cumsum()
    obv_ema = obv.ewm(span=14, adjust=False).mean()

    # Accumulation / Distribution (A/D) Line
    hl_range = (df["high"] - df["low"]).replace(0, np.nan)
    clv = (((df["close"] - df["low"]) - (df["high"] - df["close"])) / hl_range).fillna(0.0)
    ad_line = (clv * vol).cumsum()
    ad_ema = ad_line.ewm(span=14, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["session_vwap"] = session_vwap
    out["obv"] = obv
    out["obv_ema"] = obv_ema
    out["ad_line"] = ad_line
    out["ad_ema"] = ad_ema
    return out


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master indicator pipeline applied strictly on closed candles.
    Returns enriched DataFrame with all trend, momentum, volatility & volume columns.
    """
    if df is None or df.empty or len(df) < 30:
        return pd.DataFrame()

    out = df.copy()

    # 1. EMA Ribbon (8, 13, 21, 50)
    for period in INDICATOR_PARAMS["ema_ribbon"]:
        out[f"ema_{period}"] = out["close"].ewm(span=period, adjust=False).mean()

    # 2. ATR (14) & RSI (14)
    out["atr"] = compute_atr(out, INDICATOR_PARAMS["atr_period"])
    out["rsi"] = compute_rsi(out["close"], INDICATOR_PARAMS["rsi_period"])

    # 3. Supertrend
    st_df = compute_supertrend(
        out,
        period=INDICATOR_PARAMS["supertrend_period"],
        multiplier=INDICATOR_PARAMS["supertrend_mult"],
    )
    out = pd.concat([out, st_df], axis=1)

    # 4. Ichimoku Cloud
    t_len, k_len, sb_len = INDICATOR_PARAMS["ichimoku"]
    ichi_df = compute_ichimoku(out, t_len, k_len, sb_len)
    out = pd.concat([out, ichi_df], axis=1)

    # 5. Williams Alligator
    j_len, te_len, l_len = INDICATOR_PARAMS["alligator"]
    alli_df = compute_alligator(out, j_len, te_len, l_len)
    out = pd.concat([out, alli_df], axis=1)

    # 6. TTM Squeeze
    sqz_df = compute_ttm_squeeze(
        out,
        bb_len=INDICATOR_PARAMS["bb_period"],
        bb_mult=INDICATOR_PARAMS["bb_mult"],
        kc_len=INDICATOR_PARAMS["kc_period"],
        kc_mult=INDICATOR_PARAMS["kc_mult"],
    )
    out = pd.concat([out, sqz_df], axis=1)

    # 7. Session VWAP, OBV & A/D Line
    vol_df = compute_volume_flow(out)
    out = pd.concat([out, vol_df], axis=1)

    return out


def summarize_indicators(df: pd.DataFrame) -> Dict[str, object]:
    """
    Extract crisp, actionable indicator states from the latest closed candle
    for the 100-Point Confluence Engine & UI Cards.
    """
    if df is None or df.empty or len(df) < 5:
        return {
            "bull_score": 0,
            "bear_score": 0,
            "alligator_state": "SLEEPING",
            "ema_ribbon": "NEUTRAL",
            "ichimoku_state": "IN_CLOUD",
            "supertrend_dir": 0,
            "ttm_state": "NEUTRAL",
            "volume_flow": "NEUTRAL",
            "atr": 2.5,
            "rsi": 50.0,
            "vwap": 0.0,
            "reasons_bull": [],
            "reasons_bear": [],
        }

    last = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(last["close"])
    atr = float(last["atr"]) if pd.notna(last["atr"]) and last["atr"] > 0 else 2.5
    rsi = float(last["rsi"])
    vwap = float(last["session_vwap"])

    bull_pts = 0
    bear_pts = 0
    reasons_bull = []
    reasons_bear = []

    # 1. EMA Ribbon (8, 13, 21) alignment (Max 25 raw pts)
    e8, e13, e21 = float(last["ema_8"]), float(last["ema_13"]), float(last["ema_21"])
    if close > e8 > e13 > e21:
        ema_ribbon = "BULLISH_STACK"
        bull_pts += 25
        reasons_bull.append("EMA 8/13/21 Bullish Stack")
    elif close < e8 < e13 < e21:
        ema_ribbon = "BEARISH_STACK"
        bear_pts += 25
        reasons_bear.append("EMA 8/13/21 Bearish Stack")
    elif close > e21:
        ema_ribbon = "MILD_BULL"
        bull_pts += 12
    elif close < e21:
        ema_ribbon = "MILD_BEAR"
        bear_pts += 12
    else:
        ema_ribbon = "TANGLED"

    # 2. Williams Alligator Awake vs Sleeping Filter (Max 20 raw pts)
    jaw = last["alli_jaw"]
    teeth = last["alli_teeth"]
    lips = last["alli_lips"]
    if pd.notna(jaw) and pd.notna(teeth) and pd.notna(lips):
        spread = abs(float(lips) - float(jaw))
        min_wake = 0.25 * atr
        if close > lips > teeth > jaw and spread >= min_wake:
            alligator_state = "AWAKE_BULL"
            bull_pts += 20
            reasons_bull.append("Alligator Awake (Eating Up)")
        elif close < lips < teeth < jaw and spread >= min_wake:
            alligator_state = "AWAKE_BEAR"
            bear_pts += 20
            reasons_bear.append("Alligator Awake (Eating Down)")
        else:
            alligator_state = "SLEEPING"
    else:
        alligator_state = "SLEEPING"

    # 3. Ichimoku Cloud Breakout & TK Cross (Max 20 raw pts)
    span_a = last["ichi_span_a"]
    span_b = last["ichi_span_b"]
    tenkan = last["ichi_tenkan"]
    kijun = last["ichi_kijun"]
    if pd.notna(span_a) and pd.notna(span_b):
        cloud_top = max(float(span_a), float(span_b))
        cloud_bot = min(float(span_a), float(span_b))
        if close > cloud_top:
            ichimoku_state = "ABOVE_KUMO"
            bull_pts += 15
            if pd.notna(tenkan) and pd.notna(kijun) and float(tenkan) > float(kijun):
                bull_pts += 5
            reasons_bull.append("Price Above Ichimoku Kumo")
        elif close < cloud_bot:
            ichimoku_state = "BELOW_KUMO"
            bear_pts += 15
            if pd.notna(tenkan) and pd.notna(kijun) and float(tenkan) < float(kijun):
                bear_pts += 5
            reasons_bear.append("Price Below Ichimoku Kumo")
        else:
            ichimoku_state = "IN_CLOUD"
    else:
        ichimoku_state = "IN_CLOUD"

    # 4. Supertrend Direction (Max 15 raw pts)
    st_dir = int(last["st_dir"])
    if st_dir == 1:
        bull_pts += 15
        reasons_bull.append("Supertrend Bullish")
    elif st_dir == -1:
        bear_pts += 15
        reasons_bear.append("Supertrend Bearish")

    # 5. Institutional Volume Flow: OBV & A/D Line (Max 10 raw pts)
    obv_bull = float(last["obv"]) > float(last["obv_ema"])
    ad_bull = float(last["ad_line"]) > float(last["ad_ema"])
    if obv_bull and ad_bull:
        volume_flow = "ACCUMULATION"
        bull_pts += 10
        reasons_bull.append("OBV + A/D Institutional Buying")
    elif (not obv_bull) and (not ad_bull):
        volume_flow = "DISTRIBUTION"
        bear_pts += 10
        reasons_bear.append("OBV + A/D Institutional Selling")
    else:
        volume_flow = "MIXED"

    # 6. TTM Squeeze Momentum Fire (Max 10 raw pts)
    sqz_on = bool(last["sqz_on"])
    was_sqz = bool(prev["sqz_on"])
    mom = float(last["sqz_mom"])
    prev_mom = float(prev["sqz_mom"])

    if was_sqz and not sqz_on and mom > 0:
        ttm_state = "FIRE_BULL"
        bull_pts += 10
        reasons_bull.append("TTM Squeeze Fired Bullish")
    elif was_sqz and not sqz_on and mom < 0:
        ttm_state = "FIRE_BEAR"
        bear_pts += 10
        reasons_bear.append("TTM Squeeze Fired Bearish")
    elif sqz_on:
        ttm_state = "SQUEEZE_COIL"
    elif mom > 0 and mom > prev_mom:
        ttm_state = "MOM_BULL"
        bull_pts += 5
    elif mom < 0 and mom < prev_mom:
        ttm_state = "MOM_BEAR"
        bear_pts += 5
    else:
        ttm_state = "NEUTRAL"

    return {
        "bull_score": min(100, bull_pts),
        "bear_score": min(100, bear_pts),
        "alligator_state": alligator_state,
        "ema_ribbon": ema_ribbon,
        "ichimoku_state": ichimoku_state,
        "supertrend_dir": st_dir,
        "ttm_state": ttm_state,
        "volume_flow": volume_flow,
        "atr": round(atr, 2),
        "rsi": round(rsi, 1),
        "vwap": round(vwap, 2),
        "reasons_bull": reasons_bull,
        "reasons_bear": reasons_bear,
    }
