import numpy as np
import pandas as pd


def compute_indicators(df):
    """Computes full v9/v10/v11 indicator suite including Ichimoku Cloud & Williams Alligator."""
    d = df.copy()
    close = d["Close"]
    high = d["High"]
    low = d["Low"]
    vol = d["Volume"].replace(0, np.nan).fillna(1.0)

    # EMAs & VWMA
    d["EMA8"] = close.ewm(span=8, adjust=False).mean()
    d["EMA13"] = close.ewm(span=13, adjust=False).mean()
    d["EMA21"] = close.ewm(span=21, adjust=False).mean()
    d["EMA50"] = close.ewm(span=50, adjust=False).mean()
    d["VWMA20"] = (close * vol).rolling(20, min_periods=1).sum() / vol.rolling(20, min_periods=1).sum()

    # Session VWAP (resets daily at 00:00 PKT)
    tp = (high + low + close) / 3.0
    day_key = d.index.date
    d["VWAP"] = (tp * vol).groupby(day_key).cumsum() / vol.groupby(day_key).cumsum()

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI"] = (100 - (100 / (1 + rs))).fillna(50.0)

    # ATR 14
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean().bfill()

    # Williams Alligator (Smoothed MAs shifted forward)
    median_p = (high + low) / 2.0
    d["Jaw"] = median_p.ewm(alpha=1 / 13, adjust=False).mean().shift(8).bfill()
    d["Teeth"] = median_p.ewm(alpha=1 / 8, adjust=False).mean().shift(5).bfill()
    d["Lips"] = median_p.ewm(alpha=1 / 5, adjust=False).mean().shift(3).bfill()

    # Ichimoku Cloud (9, 26, 52)
    tenkan = (high.rolling(9, min_periods=1).max() + low.rolling(9, min_periods=1).min()) / 2.0
    kijun = (high.rolling(26, min_periods=1).max() + low.rolling(26, min_periods=1).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26).bfill()
    span_b = ((high.rolling(52, min_periods=1).max() + low.rolling(52, min_periods=1).min()) / 2.0).shift(26).bfill()
    d["Tenkan"] = tenkan
    d["Kijun"] = kijun
    d["SpanA"] = span_a
    d["SpanB"] = span_b

    # Supertrend (10, 3.0)
    atr_st = tr.ewm(alpha=1 / 10, adjust=False).mean().bfill()
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + 3.0 * atr_st
    lower_basic = hl2 - 3.0 * atr_st
    st_dir = np.ones(len(d), dtype=int)
    st_line = np.zeros(len(d), dtype=float)
    upper_band = upper_basic.values.copy()
    lower_band = lower_basic.values.copy()
    c_vals = close.values

    for i in range(1, len(d)):
        if upper_basic.iloc[i] < upper_band[i - 1] or c_vals[i - 1] > upper_band[i - 1]:
            upper_band[i] = upper_basic.iloc[i]
        else:
            upper_band[i] = upper_band[i - 1]

        if lower_basic.iloc[i] > lower_band[i - 1] or c_vals[i - 1] < lower_band[i - 1]:
            lower_band[i] = lower_basic.iloc[i]
        else:
            lower_band[i] = lower_band[i - 1]

        if st_dir[i - 1] == 1:
            if c_vals[i] < lower_band[i]:
                st_dir[i] = -1
                st_line[i] = upper_band[i]
            else:
                st_dir[i] = 1
                st_line[i] = lower_band[i]
        else:
            if c_vals[i] > upper_band[i]:
                st_dir[i] = 1
                st_line[i] = lower_band[i]
            else:
                st_dir[i] = -1
                st_line[i] = upper_band[i]

    st_line[0] = lower_band[0]
    d["Supertrend"] = st_line
    d["ST_Dir"] = st_dir

    # OBV & Accumulation/Distribution Line
    obv_step = np.where(close > close.shift(1), vol, np.where(close < close.shift(1), -vol, 0.0))
    d["OBV"] = pd.Series(obv_step, index=d.index).cumsum()
    clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    d["AD_Line"] = (clv.fillna(0.0) * vol).cumsum()

    return d


def compute_volume_profile(df, mode="VRVP", bins=36):
    """Computes Visible Range (VRVP) or Fixed Range (FRVP) Volume Profile with POC, VAH, VAL."""
    if df is None or len(df) < 10:
        return {"poc": 0.0, "vah": 0.0, "val": 0.0, "prices": [], "volumes": [], "mode": mode}

    sub = df.iloc[-120:] if mode == "VRVP" else df.iloc[-60:]
    p_min = float(sub["Low"].min())
    p_max = float(sub["High"].max())
    if p_max <= p_min:
        p_max = p_min + 1.0

    edges = np.linspace(p_min, p_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    vol_hist = np.zeros(bins, dtype=float)

    typical = ((sub["High"] + sub["Low"] + sub["Close"]) / 3.0).values
    vols = sub["Volume"].replace(0, 1.0).values
    bin_idx = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
    for b, v in zip(bin_idx, vols):
        vol_hist[b] += float(v)

    poc_idx = int(np.argmax(vol_hist))
    poc = round(float(centers[poc_idx]), 2)

    total_vol = float(np.sum(vol_hist))
    target_vol = total_vol * 0.70
    cum_vol = float(vol_hist[poc_idx])
    lo_i = poc_idx
    hi_i = poc_idx

    while cum_vol < target_vol and (lo_i > 0 or hi_i < bins - 1):
        left_v = vol_hist[lo_i - 1] if lo_i > 0 else -1.0
        right_v = vol_hist[hi_i + 1] if hi_i < bins - 1 else -1.0
        if right_v >= left_v and hi_i < bins - 1:
            hi_i += 1
            cum_vol += float(vol_hist[hi_i])
        elif lo_i > 0:
            lo_i -= 1
            cum_vol += float(vol_hist[lo_i])
        else:
            break

    val = round(float(centers[lo_i]), 2)
    vah = round(float(centers[hi_i]), 2)
    return {
        "poc": poc,
        "vah": vah,
        "val": val,
        "prices": [round(float(x), 2) for x in centers],
        "volumes": [round(float(v), 2) for v in vol_hist],
        "mode": mode,
    }


def detect_ict_smc_pa(df):
    """Detects Order Blocks, FVGs, OTE, PDH/PDL, Asian Sweep (05-13 PKT), Liquidity Sweeps, BOS/MSS & PA."""
    closed = df.iloc[:-1] if len(df) > 15 else df
    c_last = closed.iloc[-1]
    c_prev = closed.iloc[-2]
    curr_close = float(c_last["Close"])
    atr = float(c_last["ATR"]) if "ATR" in c_last else 2.5

    # Previous Day High / Low (PDH / PDL)
    dates = sorted(list(set(closed.index.date)))
    if len(dates) >= 2:
        prev_day = closed[closed.index.date == dates[-2]]
        pdh = round(float(prev_day["High"].max()), 2)
        pdl = round(float(prev_day["Low"].min()), 2)
    else:
        pdh = round(float(closed["High"].iloc[:-10].max()), 2)
        pdl = round(float(closed["Low"].iloc[:-10].min()), 2)

    # Asian Session Range Sweep (05:00 - 13:00 PKT)
    today_df = closed[closed.index.date == dates[-1]]
    asian_df = today_df[(today_df.index.hour >= 5) & (today_df.index.hour < 13)]
    asian_high = round(float(asian_df["High"].max()), 2) if not asian_df.empty else None
    asian_low = round(float(asian_df["Low"].min()), 2) if not asian_df.empty else None
    asian_sweep = "Inside / Forming"
    if asian_high and asian_low and not today_df.empty:
        post_asian = today_df[today_df.index.hour >= 13]
        if not post_asian.empty:
            if float(post_asian["High"].max()) > asian_high and curr_close < asian_high:
                asian_sweep = f"Bearish Asian High Sweep ({asian_high})"
            elif float(post_asian["Low"].min()) < asian_low and curr_close > asian_low:
                asian_sweep = f"Bullish Asian Low Sweep ({asian_low})"
            elif curr_close > asian_high:
                asian_sweep = f"Bullish Breakout Above Asian High ({asian_high})"
            elif curr_close < asian_low:
                asian_sweep = f"Bearish Breakdown Below Asian Low ({asian_low})"

    # Fair Value Gaps (FVG) in last 20 closed candles
    bull_fvg = None
    bear_fvg = None
    recent = closed.iloc[-22:]
    for i in range(2, len(recent)):
        c1_h = float(recent["High"].iloc[i - 2])
        c3_l = float(recent["Low"].iloc[i])
        c1_l = float(recent["Low"].iloc[i - 2])
        c3_h = float(recent["High"].iloc[i])
        if c3_l > c1_h and (c3_l - c1_h) >= 0.15 * atr:
            bull_fvg = (round(c1_h, 2), round(c3_l, 2))
        if c3_h < c1_l and (c1_l - c3_h) >= 0.15 * atr:
            bear_fvg = (round(c3_h, 2), round(c1_l, 2))

    # Order Blocks (last opposite candle before ATR displacement move)
    bull_ob = None
    bear_ob = None
    for i in range(len(recent) - 2, 1, -1):
        body = float(recent["Close"].iloc[i]) - float(recent["Open"].iloc[i])
        next_body = float(recent["Close"].iloc[i + 1]) - float(recent["Open"].iloc[i + 1])
        if bull_ob is None and body < 0 and next_body > 1.1 * atr:
            bull_ob = (round(float(recent["Low"].iloc[i]), 2), round(float(recent["High"].iloc[i]), 2))
        if bear_ob is None and body > 0 and next_body < -1.1 * atr:
            bear_ob = (round(float(recent["Low"].iloc[i]), 2), round(float(recent["High"].iloc[i]), 2))
        if bull_ob and bear_ob:
            break

    # BSL / SSL Liquidity Sweeps & BOS / MSS
    swing_hi = float(closed["High"].iloc[-35:-3].max())
    swing_lo = float(closed["Low"].iloc[-35:-3].min())
    liq_sweep = "None"
    if float(closed["High"].iloc[-3:].max()) > swing_hi and curr_close < swing_hi:
        liq_sweep = f"BSL Sweep Reject ({swing_hi:.2f})"
    elif float(closed["Low"].iloc[-3:].min()) < swing_lo and curr_close > swing_lo:
        liq_sweep = f"SSL Sweep Reclaim ({swing_lo:.2f})"

    structure = "Range / Neutral"
    if curr_close > swing_hi:
        structure = "Bullish BOS / MSS"
    elif curr_close < swing_lo:
        structure = "Bearish BOS / MSS"

    # Premium / Discount & OTE (0.618 - 0.786)
    eq = (swing_hi + swing_lo) / 2.0
    zone = "Discount (Bullish Value)" if curr_close < eq else "Premium (Bearish Value)"
    ote_bull_lo = round(swing_hi - 0.786 * (swing_hi - swing_lo), 2)
    ote_bull_hi = round(swing_hi - 0.618 * (swing_hi - swing_lo), 2)
    in_ote = "Bullish OTE" if ote_bull_lo <= curr_close <= ote_bull_hi else (
        "Bearish OTE" if (swing_lo + 0.618 * (swing_hi - swing_lo)) <= curr_close <= (swing_lo + 0.786 * (swing_hi - swing_lo)) else "Outside OTE"
    )

    # Price Action Patterns & ATR Displacement
    o0, h0, l0, c0 = float(c_last["Open"]), float(c_last["High"]), float(c_last["Low"]), float(c_last["Close"])
    o1, c1 = float(c_prev["Open"]), float(c_prev["Close"])
    body0 = abs(c0 - o0)
    upper_wick = h0 - max(o0, c0)
    lower_wick = min(o0, c0) - l0

    pa_pattern = "Standard Bar"
    if c1 < o1 and c0 > o0 and c0 >= o1 and o0 <= c1:
        pa_pattern = "Bullish Engulfing"
    elif c1 > o1 and c0 < o0 and c0 <= o1 and o0 >= c1:
        pa_pattern = "Bearish Engulfing"
    elif lower_wick > 2.0 * max(body0, 0.1) and upper_wick < body0:
        pa_pattern = "Bullish Pin Bar"
    elif upper_wick > 2.0 * max(body0, 0.1) and lower_wick < body0:
        pa_pattern = "Bearish Pin Bar"

    displacement = "Bullish Displacement" if (c0 - o0) > 1.3 * atr else (
        "Bearish Displacement" if (o0 - c0) > 1.3 * atr else "Normal"
    )

    return {
        "pdh": pdh,
        "pdl": pdl,
        "asian_high": asian_high,
        "asian_low": asian_low,
        "asian_sweep": asian_sweep,
        "bull_fvg": bull_fvg,
        "bear_fvg": bear_fvg,
        "bull_ob": bull_ob,
        "bear_ob": bear_ob,
        "liq_sweep": liq_sweep,
        "structure": structure,
        "zone": zone,
        "in_ote": in_ote,
        "pa_pattern": pa_pattern,
        "displacement": displacement,
        "swing_hi": round(swing_hi, 2),
        "swing_lo": round(swing_lo, 2),
    }


def evaluate_confluence(df, vp, smc, fib_ew, macro, weights, lot_oz=0.05, news_shield=False):
    """
    100-point weighted multi-factor confluence engine combining Trend/Ichimoku,
    VWAP/Volume Profile, ICT/SMC, Liquidity/SMT, Momentum/PA, and Fib/Elliott Wave.
    """
    closed = df.iloc[:-1]
    row = closed.iloc[-1]
    price = float(df["Close"].iloc[-1])
    atr = max(float(row["ATR"]), 0.80)

    w = {
        "trend": float(weights.get("trend", 22.0)),
        "vwap_vp": float(weights.get("vwap_vp", 18.0)),
        "ict_ob_fvg": float(weights.get("ict_ob_fvg", 20.0)),
        "liquidity_smt": float(weights.get("liquidity_smt", 15.0)),
        "momentum_pa": float(weights.get("momentum_pa", 13.0)),
        "fib_elliott": float(weights.get("fib_elliott", 12.0)),
    }
    total_w = sum(w.values()) or 100.0
    for k in w:
        w[k] = (w[k] / total_w) * 100.0

    bull_score = 0.0
    bear_score = 0.0
    reasons_bull = []
    reasons_bear = []

    # 1. Trend & Ichimoku Cloud
    kumo_top = max(float(row["SpanA"]), float(row["SpanB"]))
    kumo_bot = min(float(row["SpanA"]), float(row["SpanB"]))
    ema_bull = row["EMA8"] > row["EMA21"] > row["EMA50"]
    ema_bear = row["EMA8"] < row["EMA21"] < row["EMA50"]
    ichimoku_bull = price > kumo_top and row["Tenkan"] >= row["Kijun"]
    ichimoku_bear = price < kumo_bot and row["Tenkan"] <= row["Kijun"]

    if ema_bull or ichimoku_bull or row["ST_Dir"] == 1:
        pts = w["trend"] * (1.0 if (ema_bull and ichimoku_bull) else 0.72)
        bull_score += pts
        reasons_bull.append("EMA/Ichimoku Kumo & Supertrend Bullish")
    if ema_bear or ichimoku_bear or row["ST_Dir"] == -1:
        pts = w["trend"] * (1.0 if (ema_bear and ichimoku_bear) else 0.72)
        bear_score += pts
        reasons_bear.append("EMA/Ichimoku Kumo & Supertrend Bearish")

    # 2. VWAP & Volume Profile (POC / VAH / VAL)
    if price > float(row["VWAP"]) and price >= vp["poc"]:
        bull_score += w["vwap_vp"]
        reasons_bull.append(f"Above VWAP & VP POC ({vp['poc']})")
    elif price < float(row["VWAP"]) and price <= vp["poc"]:
        bear_score += w["vwap_vp"]
        reasons_bear.append(f"Below VWAP & VP POC ({vp['poc']})")
    elif price <= vp["val"] * 1.001:
        bull_score += w["vwap_vp"] * 0.75
        reasons_bull.append(f"Volume Profile VAL Support ({vp['val']})")
    elif price >= vp["vah"] * 0.999:
        bear_score += w["vwap_vp"] * 0.75
        reasons_bear.append(f"Volume Profile VAH Resistance ({vp['vah']})")

    # 3. ICT / SMC (Order Blocks, FVG, Structure, OTE)
    if smc["bull_ob"] or smc["bull_fvg"] or "Bullish" in smc["structure"] or smc["in_ote"] == "Bullish OTE":
        bull_score += w["ict_ob_fvg"] * (1.0 if (smc["bull_ob"] and smc["bull_fvg"]) else 0.78)
        reasons_bull.append(f"ICT Bullish ({smc['structure']} / {smc['in_ote']})")
    if smc["bear_ob"] or smc["bear_fvg"] or "Bearish" in smc["structure"] or smc["in_ote"] == "Bearish OTE":
        bear_score += w["ict_ob_fvg"] * (1.0 if (smc["bear_ob"] and smc["bear_fvg"]) else 0.78)
        reasons_bear.append(f"ICT Bearish ({smc['structure']} / {smc['in_ote']})")

    # 4. Liquidity Sweeps, Asian Range & DXY SMT Divergence
    smt = macro.get("smt", "")
    if "SSL" in smc["liq_sweep"] or "Bullish" in smc["asian_sweep"] or "Bullish SMT" in smt:
        bull_score += w["liquidity_smt"]
        reasons_bull.append("Liquidity Sweep / Bullish DXY SMT")
    if "BSL" in smc["liq_sweep"] or "Bearish" in smc["asian_sweep"] or "Bearish SMT" in smt:
        bear_score += w["liquidity_smt"]
        reasons_bear.append("Liquidity Sweep / Bearish DXY SMT")

    # 5. Momentum (RSI / OBV) & Price Action
    rsi = float(row["RSI"])
    if (48 <= rsi <= 68 and "Bullish" in smc["pa_pattern"]) or "Bullish" in smc["displacement"] or rsi < 32:
        bull_score += w["momentum_pa"]
        reasons_bull.append(f"Momentum & PA ({smc['pa_pattern']}, RSI {rsi:.1f})")
    if (32 <= rsi <= 52 and "Bearish" in smc["pa_pattern"]) or "Bearish" in smc["displacement"] or rsi > 68:
        bear_score += w["momentum_pa"]
        reasons_bear.append(f"Momentum & PA ({smc['pa_pattern']}, RSI {rsi:.1f})")

    # 6. Auto Fibonacci & Elliott Wave
    if fib_ew["fib_bias"] == "LONG" or fib_ew["wave_bias"] == "LONG":
        pts = w["fib_elliott"] * (1.0 if (fib_ew["fib_bias"] == "LONG" and fib_ew["wave_bias"] == "LONG") else 0.75)
        bull_score += pts
        reasons_bull.append(f"Fib/Elliott Bull ({fib_ew['fib_zone']})")
    if fib_ew["fib_bias"] == "SHORT" or fib_ew["wave_bias"] == "SHORT":
        pts = w["fib_elliott"] * (1.0 if (fib_ew["fib_bias"] == "SHORT" and fib_ew["wave_bias"] == "SHORT") else 0.75)
        bear_score += pts
        reasons_bear.append(f"Fib/Elliott Bear ({fib_ew['fib_zone']})")

    if news_shield:
        bull_score *= 0.80
        bear_score *= 0.80

    bull_score = round(min(99.0, bull_score), 1)
    bear_score = round(min(99.0, bear_score), 1)

    # Always-on Instant LONG & SHORT setups with pure-dollar P&L
    sl_dist = max(1.4 * atr, 1.50)
    long_setup = {
        "direction": "LONG",
        "score": bull_score,
        "entry": round(price, 2),
        "sl": round(price - sl_dist, 2),
        "be": round(price + 0.6 * sl_dist, 2),
        "tp1": round(price + 1.5 * sl_dist, 2),
        "tp2": round(price + 2.5 * sl_dist, 2),
        "risk_usd": round(sl_dist * lot_oz, 2),
        "tp1_usd": round(1.5 * sl_dist * lot_oz, 2),
        "tp2_usd": round(2.5 * sl_dist * lot_oz, 2),
        "reasons": reasons_bull or ["Baseline Discount / Mean-Reversion Long"],
    }
    short_setup = {
        "direction": "SHORT",
        "score": bear_score,
        "entry": round(price, 2),
        "sl": round(price + sl_dist, 2),
        "be": round(price - 0.6 * sl_dist, 2),
        "tp1": round(price - 1.5 * sl_dist, 2),
        "tp2": round(price - 2.5 * sl_dist, 2),
        "risk_usd": round(sl_dist * lot_oz, 2),
        "tp1_usd": round(1.5 * sl_dist * lot_oz, 2),
        "tp2_usd": round(2.5 * sl_dist * lot_oz, 2),
        "reasons": reasons_bear or ["Baseline Premium / Mean-Reversion Short"],
    }

    best = long_setup if bull_score >= bear_score else short_setup
    return {
        "best": best,
        "long": long_setup,
        "short": short_setup,
        "bull_score": bull_score,
        "bear_score": bear_score,
        "atr": round(atr, 2),
    }
