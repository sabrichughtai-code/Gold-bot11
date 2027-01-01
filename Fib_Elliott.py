import numpy as np
import pandas as pd


def _find_zigzag_pivots(df, order=4):
    """Extracts alternating confirmed swing highs and swing lows on closed candles."""
    closed = df.iloc[:-1] if len(df) > 10 else df
    highs = closed["High"].values
    lows = closed["Low"].values
    times = closed.index
    n = len(closed)

    raw_pivots = []
    for i in range(order, n - order):
        win_h = highs[i - order : i + order + 1]
        win_l = lows[i - order : i + order + 1]
        if highs[i] == np.max(win_h) and highs[i] > highs[i - 1]:
            raw_pivots.append({"idx": i, "time": times[i], "price": float(highs[i]), "type": "H"})
        elif lows[i] == np.min(win_l) and lows[i] < lows[i - 1]:
            raw_pivots.append({"idx": i, "time": times[i], "price": float(lows[i]), "type": "L"})

    # Enforce strict alternation (H -> L -> H -> L)
    pivots = []
    for p in raw_pivots:
        if not pivots:
            pivots.append(p)
        elif pivots[-1]["type"] == p["type"]:
            if p["type"] == "H" and p["price"] > pivots[-1]["price"]:
                pivots[-1] = p
            elif p["type"] == "L" and p["price"] < pivots[-1]["price"]:
                pivots[-1] = p
        else:
            pivots.append(p)
    return pivots


def analyze_fib_and_elliott(df):
    """
    Computes Auto Fibonacci Retracements (0.0 - 1.0) & Extensions (1.272, 1.618)
    plus ZigZag Elliott Wave Impulse (W0-W5) & Correction (W-A/B/C) structure.
    """
    default_out = {
        "trend": "Neutral",
        "swing_high": 0.0,
        "swing_low": 0.0,
        "levels": {},
        "fib_zone": "Neutral",
        "fib_bias": "Neutral",
        "wave_pattern": "Consolidating / Wave Forming",
        "wave_bias": "Neutral",
        "wave_target": None,
        "wave_points": [],
    }
    if df is None or len(df) < 35:
        return default_out

    closed = df.iloc[:-1]
    curr_price = float(closed["Close"].iloc[-1])
    pivots = _find_zigzag_pivots(df, order=4)

    # Anchor Fibonacci on dominant recent swing range (last 85 closed candles)
    lookback = closed.iloc[-85:]
    sh_idx = lookback["High"].idxmax()
    sl_idx = lookback["Low"].idxmin()
    sh = float(lookback.loc[sh_idx, "High"])
    sl = float(lookback.loc[sl_idx, "Low"])
    rng = max(sh - sl, 0.50)

    # Determine primary swing impulse direction (Low came before High = Bullish impulse)
    is_bull_swing = sl_idx < sh_idx
    if is_bull_swing:
        levels = {
            "0.000 (High)": round(sh, 2),
            "0.236": round(sh - 0.236 * rng, 2),
            "0.382": round(sh - 0.382 * rng, 2),
            "0.500": round(sh - 0.500 * rng, 2),
            "0.618 (Golden)": round(sh - 0.618 * rng, 2),
            "0.786 (Deep OTE)": round(sh - 0.786 * rng, 2),
            "1.000 (Low)": round(sl, 2),
            "1.272 Ext": round(sh + 0.272 * rng, 2),
            "1.618 Ext": round(sh + 0.618 * rng, 2),
        }
        retracement = (sh - curr_price) / rng
        if 0.50 <= retracement <= 0.786:
            fib_zone = f"Golden Pocket Retracement ({retracement*100:.1f}%)"
            fib_bias = "LONG"
        elif 0.35 <= retracement < 0.50:
            fib_zone = f"Shallow 0.382 Pullback ({retracement*100:.1f}%)"
            fib_bias = "LONG"
        elif curr_price > sh:
            fib_zone = "Bullish Extension Breakout (>0.0)"
            fib_bias = "LONG"
        else:
            fib_zone = f"Retracing ({retracement*100:.1f}%)"
            fib_bias = "Neutral"
    else:
        levels = {
            "0.000 (Low)": round(sl, 2),
            "0.236": round(sl + 0.236 * rng, 2),
            "0.382": round(sl + 0.382 * rng, 2),
            "0.500": round(sl + 0.500 * rng, 2),
            "0.618 (Golden)": round(sl + 0.618 * rng, 2),
            "0.786 (Deep OTE)": round(sl + 0.786 * rng, 2),
            "1.000 (High)": round(sh, 2),
            "1.272 Ext": round(sl - 0.272 * rng, 2),
            "1.618 Ext": round(sl - 0.618 * rng, 2),
        }
        retracement = (curr_price - sl) / rng
        if 0.50 <= retracement <= 0.786:
            fib_zone = f"Golden Pocket Rally ({retracement*100:.1f}%)"
            fib_bias = "SHORT"
        elif 0.35 <= retracement < 0.50:
            fib_zone = f"Shallow 0.382 Bounce ({retracement*100:.1f}%)"
            fib_bias = "SHORT"
        elif curr_price < sl:
            fib_zone = "Bearish Extension Breakdown (<0.0)"
            fib_bias = "SHORT"
        else:
            fib_zone = f"Bouncing ({retracement*100:.1f}%)"
            fib_bias = "Neutral"

    # Elliott Wave Pattern Recognition from last 4 to 6 ZigZag Pivots
    wave_pattern = "Developing Wave Structure"
    wave_bias = "Neutral"
    wave_target = None
    wave_points = []

    if len(pivots) >= 6:
        w = pivots[-6:]
        p0, p1, p2, p3, p4, p5 = [x["price"] for x in w]
        # Bullish 5-Wave Impulse Check (L -> H -> L -> H -> L -> H)
        if w[0]["type"] == "L" and p1 > p0 and p2 > p0 and p3 > p1 and p4 > p2 and p5 > p3:
            w1_len = p1 - p0
            w3_len = p3 - p2
            if w3_len >= 0.9 * w1_len:
                wave_pattern = "Bullish 5-Wave Impulse Complete (W5 Exhaustion → ABC Pullback)"
                wave_bias = "SHORT"
                wave_target = round(p5 - 0.382 * (p5 - p0), 2)
                labels = ["W0", "W1", "W2", "W3", "W4", "W5"]
                wave_points = [{"label": labels[i], "time": w[i]["time"], "price": w[i]["price"]} for i in range(6)]
        # Bearish 5-Wave Impulse Check (H -> L -> H -> L -> H -> L)
        elif w[0]["type"] == "H" and p1 < p0 and p2 < p0 and p3 < p1 and p4 < p2 and p5 < p3:
            w1_len = p0 - p1
            w3_len = p2 - p3
            if w3_len >= 0.9 * w1_len:
                wave_pattern = "Bearish 5-Wave Impulse Complete (W5 Exhaustion → ABC Bounce)"
                wave_bias = "LONG"
                wave_target = round(p5 + 0.382 * (p0 - p5), 2)
                labels = ["W0", "W1", "W2", "W3", "W4", "W5"]
                wave_points = [{"label": labels[i], "time": w[i]["time"], "price": w[i]["price"]} for i in range(6)]

    if not wave_points and len(pivots) >= 5:
        w = pivots[-5:]
        p0, p1, p2, p3, p4 = [x["price"] for x in w]
        # Bullish Wave 4 Pullback Complete -> Entering Wave 5 Rally
        if w[0]["type"] == "L" and p1 > p0 and p2 > p0 and p3 > p1 and p4 > p2 and curr_price > p4:
            wave_pattern = "Bullish Wave 5 Expansion Active (Post-W4 Higher Low)"
            wave_bias = "LONG"
            wave_target = round(p4 + (p1 - p0), 2)
            labels = ["W0", "W1", "W2", "W3", "W4"]
            wave_points = [{"label": labels[i], "time": w[i]["time"], "price": w[i]["price"]} for i in range(5)]
        # Bearish Wave 4 Bounce Complete -> Entering Wave 5 Drop
        elif w[0]["type"] == "H" and p1 < p0 and p2 < p0 and p3 < p1 and p4 < p2 and curr_price < p4:
            wave_pattern = "Bearish Wave 5 Drop Active (Post-W4 Lower High)"
            wave_bias = "SHORT"
            wave_target = round(p4 - (p0 - p1), 2)
            labels = ["W0", "W1", "W2", "W3", "W4"]
            wave_points = [{"label": labels[i], "time": w[i]["time"], "price": w[i]["price"]} for i in range(5)]

    if not wave_points and len(pivots) >= 4:
        w = pivots[-4:]
        p0, p1, p2, p3 = [x["price"] for x in w]
        # ABC Correction Check
        if w[0]["type"] == "H" and p1 < p0 and p2 > p1 and p2 < p0 and p3 < p1:
            wave_pattern = "Bullish W-A/B/C Correction Complete (Reversal Zone)"
            wave_bias = "LONG"
            wave_target = round(p2, 2)
            labels = ["Top", "W-A", "W-B", "W-C"]
            wave_points = [{"label": labels[i], "time": w[i]["time"], "price": w[i]["price"]} for i in range(4)]
        elif w[0]["type"] == "L" and p1 > p0 and p2 < p1 and p2 > p0 and p3 > p1:
            wave_pattern = "Bearish W-A/B/C Rally Complete (Resistance Zone)"
            wave_bias = "SHORT"
            wave_target = round(p2, 2)
            labels = ["Bot", "W-A", "W-B", "W-C"]
            wave_points = [{"label": labels[i], "time": w[i]["time"], "price": w[i]["price"]} for i in range(4)]

    return {
        "trend": "Bullish Swing" if is_bull_swing else "Bearish Swing",
        "swing_high": round(sh, 2),
        "swing_low": round(sl, 2),
        "levels": levels,
        "fib_zone": fib_zone,
        "fib_bias": fib_bias,
        "wave_pattern": wave_pattern,
        "wave_bias": wave_bias,
        "wave_target": wave_target,
        "wave_points": wave_points,
    }
