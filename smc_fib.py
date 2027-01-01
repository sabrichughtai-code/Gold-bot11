from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import FIB_LEVELS, PKT, SESSIONS_PKT, SR_TIMEFRAMES
from data_feed import split_closed_and_live


def detect_swing_points(df: pd.DataFrame, left: int = 3, right: int = 3) -> pd.DataFrame:
    """Identify confirmed swing highs and swing lows on closed candles."""
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)

    swing_high = np.full(n, np.nan)
    swing_low = np.full(n, np.nan)

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) == 1:
            swing_high[i] = highs[i]
        if lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) == 1:
            swing_low[i] = lows[i]

    out = df.copy()
    out["swing_high"] = swing_high
    out["swing_low"] = swing_low
    return out


def compute_session_and_pd_levels(df: pd.DataFrame) -> Dict[str, Optional[float]]:
    """
    Calculate Asian Session High/Low (05:00 - 13:00 PKT)
    and Previous Day High/Low (PDH / PDL).
    """
    levels = {
        "asian_high": None,
        "asian_low": None,
        "pdh": None,
        "pdl": None,
    }
    if df is None or df.empty:
        return levels

    last_ts = df.index[-1]
    today_date = last_ts.date()

    # Asian Session: 05:00 to 13:00 PKT on current trading day
    start_h, end_h = SESSIONS_PKT["ASIAN_RANGE"]
    asian_df = df[
        (df.index.date == today_date)
        & (df.index.hour >= start_h)
        & (df.index.hour < end_h)
    ]
    if not asian_df.empty:
        levels["asian_high"] = round(float(asian_df["high"].max()), 2)
        levels["asian_low"] = round(float(asian_df["low"].min()), 2)

    # Previous Trading Day High / Low
    unique_dates = sorted(list(set(df.index.date)))
    prev_dates = [d for d in unique_dates if d < today_date]
    if prev_dates:
        prev_day = prev_dates[-1]
        prev_df = df[df.index.date == prev_day]
        if not prev_df.empty:
            levels["pdh"] = round(float(prev_df["high"].max()), 2)
            levels["pdl"] = round(float(prev_df["low"].min()), 2)

    return levels


def detect_liquidity_sweeps(
    df: pd.DataFrame, session_levels: Dict[str, Optional[float]], lookback: int = 8
) -> Dict[str, object]:
    """
    Detect BSL (Buy-Side Liquidity) & SSL (Sell-Side Liquidity) Sweeps:
    Price wicks beyond Asian High/Low, PDH/PDL, or recent swing level
    and closes back inside.
    """
    sweep_bull = False
    sweep_bear = False
    sweep_notes: List[str] = []

    if df is None or len(df) < lookback + 5:
        return {"sweep_bull": False, "sweep_bear": False, "notes": []}

    recent = df.tail(lookback)
    last_close = float(df["close"].iloc[-1])

    key_highs = {}
    key_lows = {}

    if session_levels.get("asian_high"):
        key_highs["Asian High"] = session_levels["asian_high"]
    if session_levels.get("pdh"):
        key_highs["PDH"] = session_levels["pdh"]
    if session_levels.get("asian_low"):
        key_lows["Asian Low"] = session_levels["asian_low"]
    if session_levels.get("pdl"):
        key_lows["PDL"] = session_levels["pdl"]

    # Also check prior 30-bar swing extreme
    prior = df.iloc[-(lookback + 30) : -lookback]
    if not prior.empty:
        key_highs["Swing High"] = float(prior["high"].max())
        key_lows["Swing Low"] = float(prior["low"].min())

    for label, lvl in key_highs.items():
        if recent["high"].max() > lvl and last_close < lvl:
            sweep_bear = True
            sweep_notes.append(f"Bearish BSL Sweep above {label} ({lvl:.2f})")

    for label, lvl in key_lows.items():
        if recent["low"].min() < lvl and last_close > lvl:
            sweep_bull = True
            sweep_notes.append(f"Bullish SSL Sweep below {label} ({lvl:.2f})")

    return {
        "sweep_bull": sweep_bull,
        "sweep_bear": sweep_bear,
        "notes": sweep_notes,
    }


def detect_order_blocks_and_fvg(df: pd.DataFrame, lookback: int = 60) -> Dict[str, object]:
    """
    Detect active unmitigated Bullish/Bearish Order Blocks (OB)
    and Fair Value Gaps (FVG) on closed candles.
    """
    sub = df.tail(lookback).copy()
    bull_obs: List[Tuple[float, float]] = []
    bear_obs: List[Tuple[float, float]] = []
    bull_fvgs: List[Tuple[float, float]] = []
    bear_fvgs: List[Tuple[float, float]] = []

    if len(sub) < 10:
        return {
            "bull_obs": bull_obs,
            "bear_obs": bear_obs,
            "bull_fvgs": bull_fvgs,
            "bear_fvgs": bear_fvgs,
        }

    atr_val = float(sub["atr"].iloc[-1]) if "atr" in sub.columns and pd.notna(sub["atr"].iloc[-1]) else 2.5

    for i in range(2, len(sub) - 1):
        c0 = sub.iloc[i - 2]
        c1 = sub.iloc[i - 1]
        c2 = sub.iloc[i]

        # 1. Fair Value Gaps (3-candle imbalance)
        if float(c2["low"]) > float(c0["high"]) and (float(c2["low"]) - float(c0["high"])) >= 0.15 * atr_val:
            gap_low, gap_high = round(float(c0["high"]), 2), round(float(c2["low"]), 2)
            # Check if still unmitigated by subsequent closes
            later_low = float(sub.iloc[i + 1 :]["low"].min())
            if later_low > gap_low:
                bull_fvgs.append((gap_low, gap_high))

        if float(c2["high"]) < float(c0["low"]) and (float(c0["low"]) - float(c2["high"])) >= 0.15 * atr_val:
            gap_low, gap_high = round(float(c2["high"]), 2), round(float(c0["low"]), 2)
            later_high = float(sub.iloc[i + 1 :]["high"].max())
            if later_high < gap_high:
                bear_fvgs.append((gap_low, gap_high))

        # 2. Order Blocks (last opposite candle before strong impulse displacement)
        body_c2 = abs(float(c2["close"]) - float(c2["open"]))
        if float(c1["close"]) < float(c1["open"]) and float(c2["close"]) > float(c2["open"]) and body_c2 >= 0.8 * atr_val:
            ob_low, ob_high = round(float(c1["low"]), 2), round(float(c1["high"]), 2)
            later_close_min = float(sub.iloc[i + 1 :]["close"].min())
            if later_close_min >= ob_low:
                bull_obs.append((ob_low, ob_high))

        if float(c1["close"]) > float(c1["open"]) and float(c2["close"]) < float(c2["open"]) and body_c2 >= 0.8 * atr_val:
            ob_low, ob_high = round(float(c1["low"]), 2), round(float(c1["high"]), 2)
            later_close_max = float(sub.iloc[i + 1 :]["close"].max())
            if later_close_max <= ob_high:
                bear_obs.append((ob_low, ob_high))

    return {
        "bull_obs": bull_obs[-3:],
        "bear_obs": bear_obs[-3:],
        "bull_fvgs": bull_fvgs[-3:],
        "bear_fvgs": bear_fvgs[-3:],
    }


def compute_auto_fib(df: pd.DataFrame, lookback: int = 80) -> Dict[str, object]:
    """
    Compute Auto-Fibonacci Retracement (including 0.618-0.786 OTE Golden Pocket)
    and -0.272 / -0.618 Extensions from the latest major impulse swing.
    """
    sub = df.tail(lookback)
    if sub.empty:
        return {}

    high_idx = sub["high"].idxmax()
    low_idx = sub["low"].idxmin()
    swing_high = float(sub.loc[high_idx, "high"])
    swing_low = float(sub.loc[low_idx, "low"])
    diff = swing_high - swing_low

    if diff <= 0.5:
        return {}

    # If swing low happened before swing high -> Bullish impulse (measure pullback down from high)
    if low_idx < high_idx:
        direction = "BULLISH_IMPULSE"
        levels = {
            k: round(swing_high - diff * ratio, 2)
            for k, ratio in FIB_LEVELS.items()
        }
        ote_zone = (levels["0.786"], levels["0.618"])  # (lower_bound, upper_bound)
    else:
        direction = "BEARISH_IMPULSE"
        levels = {
            k: round(swing_low + diff * ratio, 2)
            for k, ratio in FIB_LEVELS.items()
        }
        ote_zone = (levels["0.618"], levels["0.786"])  # (lower_bound, upper_bound)

    return {
        "direction": direction,
        "swing_high": round(swing_high, 2),
        "swing_low": round(swing_low, 2),
        "levels": levels,
        "ote_zone": ote_zone,
    }


def compute_volume_profile(df: pd.DataFrame, bins: int = 36, lookback: int = 120) -> Dict[str, float]:
    """
    Compute Visible/Fixed Range Volume Profile (VRVP / FRVP):
    - POC: Point of Control (highest volume price node)
    - VAH: Value Area High (70% volume upper boundary)
    - VAL: Value Area Low (70% volume lower boundary)
    """
    sub = df.tail(lookback)
    if sub.empty or len(sub) < 10:
        return {"poc": 0.0, "vah": 0.0, "val": 0.0}

    p_min = float(sub["low"].min())
    p_max = float(sub["high"].max())
    if p_max <= p_min:
        mid = round(p_min, 2)
        return {"poc": mid, "vah": mid, "val": mid}

    edges = np.linspace(p_min, p_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    vol_hist = np.zeros(bins)

    typical = ((sub["high"] + sub["low"] + sub["close"]) / 3.0).values
    vols = sub["volume"].values

    bin_indices = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
    for b_idx, v in zip(bin_indices, vols):
        vol_hist[b_idx] += v

    poc_idx = int(np.argmax(vol_hist))
    poc_price = float(centers[poc_idx])

    # Expand outward from POC until 70% of total volume is captured
    total_vol = float(np.sum(vol_hist))
    target_vol = 0.70 * total_vol
    cum_vol = float(vol_hist[poc_idx])
    low_i = poc_idx
    high_i = poc_idx

    while cum_vol < target_vol and (low_i > 0 or high_i < bins - 1):
        vol_down = vol_hist[low_i - 1] if low_i > 0 else -1.0
        vol_up = vol_hist[high_i + 1] if high_i < bins - 1 else -1.0
        if vol_up >= vol_down and high_i < bins - 1:
            high_i += 1
            cum_vol += float(vol_hist[high_i])
        elif low_i > 0:
            low_i -= 1
            cum_vol += float(vol_hist[low_i])
        else:
            break

    return {
        "poc": round(poc_price, 2),
        "vah": round(float(centers[high_i]), 2),
        "val": round(float(centers[low_i]), 2),
    }


def analyze_smc_and_fib(df: pd.DataFrame) -> Dict[str, object]:
    """
    Master SMC/ICT + Fibonacci + Volume Profile analyzer on closed candles.
    Produces structured zones and raw confluence scores (0-100) for Bull and Bear.
    """
    if df is None or df.empty or len(df) < 30:
        return {
            "structure": "RANGING",
            "smc_bull_score": 0,
            "smc_bear_score": 0,
            "fib_vp_bull_score": 0,
            "fib_vp_bear_score": 0,
            "session_levels": {},
            "sweeps": {"sweep_bull": False, "sweep_bear": False, "notes": []},
            "zones": {"bull_obs": [], "bear_obs": [], "bull_fvgs": [], "bear_fvgs": []},
            "fib": {},
            "vp": {"poc": 0.0, "vah": 0.0, "val": 0.0},
            "reasons_bull": [],
            "reasons_bear": [],
        }

    sw_df = detect_swing_points(df, left=3, right=3)
    close = float(df["close"].iloc[-1])
    atr = float(df["atr"].iloc[-1]) if "atr" in df.columns and pd.notna(df["atr"].iloc[-1]) else 2.5

    # Recent confirmed swings
    sh_series = sw_df["swing_high"].dropna()
    sl_series = sw_df["swing_low"].dropna()

    structure = "RANGING"
    smc_bull = 0
    smc_bear = 0
    reasons_bull: List[str] = []
    reasons_bear: List[str] = []

    if len(sh_series) >= 2 and len(sl_series) >= 2:
        last_sh, prev_sh = float(sh_series.iloc[-1]), float(sh_series.iloc[-2])
        last_sl, prev_sl = float(sl_series.iloc[-1]), float(sl_series.iloc[-2])

        if close > last_sh and last_sl > prev_sl:
            structure = "BULLISH_BOS"
            smc_bull += 35
            reasons_bull.append(f"Bullish BOS above {last_sh:.2f}")
        elif close > last_sh and last_sl <= prev_sl:
            structure = "BULLISH_CHOCH"
            smc_bull += 40
            reasons_bull.append(f"Bullish CHoCH/MSS above {last_sh:.2f}")
        elif close < last_sl and last_sh < prev_sh:
            structure = "BEARISH_BOS"
            smc_bear += 35
            reasons_bear.append(f"Bearish BOS below {last_sl:.2f}")
        elif close < last_sl and last_sh >= prev_sh:
            structure = "BEARISH_CHOCH"
            smc_bear += 40
            reasons_bear.append(f"Bearish CHoCH/MSS below {last_sl:.2f}")
        elif last_sh > prev_sh and last_sl > prev_sl:
            structure = "UPTREND_HH_HL"
            smc_bull += 25
            reasons_bull.append("Bullish Structure (HH + HL)")
        elif last_sh < prev_sh and last_sl < prev_sl:
            structure = "DOWNTREND_LH_LL"
            smc_bear += 25
            reasons_bear.append("Bearish Structure (LH + LL)")

    # Liquidity Sweeps (Asian High/Low, PDH/PDL)
    session_levels = compute_session_and_pd_levels(df)
    sweeps = detect_liquidity_sweeps(df, session_levels, lookback=8)
    if sweeps["sweep_bull"]:
        smc_bull += 30
        reasons_bull.extend(sweeps["notes"])
    if sweeps["sweep_bear"]:
        smc_bear += 30
        reasons_bear.extend(sweeps["notes"])

    # Order Blocks & Fair Value Gaps proximity
    zones = detect_order_blocks_and_fvg(df, lookback=60)
    tol = 0.6 * atr

    in_bull_ob = any((low - tol) <= close <= (high + tol) for low, high in zones["bull_obs"])
    in_bear_ob = any((low - tol) <= close <= (high + tol) for low, high in zones["bear_obs"])
    in_bull_fvg = any((low - tol) <= close <= (high + tol) for low, high in zones["bull_fvgs"])
    in_bear_fvg = any((low - tol) <= close <= (high + tol) for low, high in zones["bear_fvgs"])

    if in_bull_ob:
        smc_bull += 20
        reasons_bull.append("Price Tapping Bullish Order Block")
    elif zones["bull_obs"]:
        smc_bull += 8

    if in_bear_ob:
        smc_bear += 20
        reasons_bear.append("Price Tapping Bearish Order Block")
    elif zones["bear_obs"]:
        smc_bear += 8

    if in_bull_fvg:
        smc_bull += 15
        reasons_bull.append("Price Inside Bullish FVG")
    if in_bear_fvg:
        smc_bear += 15
        reasons_bear.append("Price Inside Bearish FVG")

    # Fibonacci OTE (0.618 - 0.786) & Volume Profile + Session VWAP
    fib = compute_auto_fib(df, lookback=80)
    vp = compute_volume_profile(df, bins=36, lookback=120)
    vwap = float(df["session_vwap"].iloc[-1]) if "session_vwap" in df.columns else close

    fib_vp_bull = 0
    fib_vp_bear = 0

    if fib and "ote_zone" in fib:
        ote_low, ote_high = fib["ote_zone"]
        if fib["direction"] == "BULLISH_IMPULSE" and (ote_low - tol) <= close <= (ote_high + tol):
            fib_vp_bull += 45
            reasons_bull.append(f"In Bullish Fib OTE ({ote_low:.2f}-{ote_high:.2f})")
        elif fib["direction"] == "BEARISH_IMPULSE" and (ote_low - tol) <= close <= (ote_high + tol):
            fib_vp_bear += 45
            reasons_bear.append(f"In Bearish Fib OTE ({ote_low:.2f}-{ote_high:.2f})")

    # Volume Profile (POC / VAL / VAH) Confluence
    poc, vah, val = vp["poc"], vp["vah"], vp["val"]
    if poc > 0:
        if abs(close - val) <= tol or (close > poc and close >= val):
            fib_vp_bull += 30
            reasons_bull.append(f"Above VP POC/VAL ({poc:.2f} / {val:.2f})")
        if abs(close - vah) <= tol or (close < poc and close <= vah):
            fib_vp_bear += 30
            reasons_bear.append(f"Below VP POC/VAH ({poc:.2f} / {vah:.2f})")

    # Session VWAP Confluence
    if close > vwap:
        fib_vp_bull += 25
        reasons_bull.append(f"Price Above Session VWAP ({vwap:.2f})")
    elif close < vwap:
        fib_vp_bear += 25
        reasons_bear.append(f"Price Below Session VWAP ({vwap:.2f})")

    return {
        "structure": structure,
        "smc_bull_score": min(100, smc_bull),
        "smc_bear_score": min(100, smc_bear),
        "fib_vp_bull_score": min(100, fib_vp_bull),
        "fib_vp_bear_score": min(100, fib_vp_bear),
        "session_levels": session_levels,
        "sweeps": sweeps,
        "zones": zones,
        "fib": fib,
        "vp": vp,
        "reasons_bull": reasons_bull,
        "reasons_bear": reasons_bear,
    }


def compute_9tf_sr_levels(data_map: Dict[str, pd.DataFrame], live_price: float) -> pd.DataFrame:
    """
    Compute fresh Support & Resistance levels across all 9 timeframes
    (1m, 2m, 3m, 5m, 15m, 30m, 1h, 4h, 1d) using closed candles only.
    """
    rows = []
    tf_labels = {
        "1m": "1 Minute",
        "2m": "2 Minutes",
        "3m": "3 Minutes",
        "5m": "5 Minutes",
        "15m": "15 Minutes",
        "30m": "30 Minutes",
        "1h": "1 Hour",
        "4h": "4 Hours",
        "1d": "Daily (1D)",
    }

    for tf in SR_TIMEFRAMES:
        raw_df = data_map.get(tf, pd.DataFrame())
        closed_df, _ = split_closed_and_live(raw_df, tf)
        if closed_df is None or closed_df.empty or len(closed_df) < 15:
            rows.append(
                {
                    "Timeframe": tf_labels.get(tf, tf),
                    "R2 (Strong)": "-",
                    "R1 (Immediate)": "-",
                    "Pivot / POC": "-",
                    "S1 (Immediate)": "-",
                    "S2 (Strong)": "-",
                    "Bias": "N/A",
                }
            )
            continue

        sub = closed_df.tail(80)
        sw = detect_swing_points(sub, left=2, right=2)
        shs = sorted(sw["swing_high"].dropna().tolist())
        sls = sorted(sw["swing_low"].dropna().tolist())

        above_res = [p for p in shs if p > live_price]
        below_sup = [p for p in sls if p < live_price]

        r1 = above_res[0] if len(above_res) >= 1 else float(sub.tail(25)["high"].max())
        r2 = above_res[1] if len(above_res) >= 2 else float(sub["high"].max())

        s1 = below_sup[-1] if len(below_sup) >= 1 else float(sub.tail(25)["low"].min())
        s2 = below_sup[-2] if len(below_sup) >= 2 else float(sub["low"].min())

        vp = compute_volume_profile(sub, bins=24, lookback=60)
        poc = vp["poc"] if vp["poc"] > 0 else round((r1 + s1) / 2.0, 2)

        ema20 = float(sub["close"].ewm(span=20, adjust=False).mean().iloc[-1])
        bias = "🟢 Bullish" if live_price >= ema20 else "🔴 Bearish"

        rows.append(
            {
                "Timeframe": tf_labels.get(tf, tf),
                "R2 (Strong)": f"{r2:.2f}",
                "R1 (Immediate)": f"{r1:.2f}",
                "Pivot / POC": f"{poc:.2f}",
                "S1 (Immediate)": f"{s1:.2f}",
                "S2 (Strong)": f"{s2:.2f}",
                "Bias": bias,
            }
        )

    return pd.DataFrame(rows)
