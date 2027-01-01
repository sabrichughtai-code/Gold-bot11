from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    CONTRACT_SIZE_OZ,
    DEFAULT_WEIGHTS,
    MIN_AUTO_SIGNAL_SCORE,
    MODE_TIMEFRAMES,
    PKT,
    SESSIONS_PKT,
)
from data_feed import split_closed_and_live
from indicators import add_all_indicators, summarize_indicators
from smc_fib import analyze_smc_and_fib


def get_pkt_session_status(now_pkt: Optional[datetime] = None) -> Dict[str, object]:
    """
    Evaluate current Asia/Karachi (PKT) trading window:
    - 05:00 to 13:00 PKT: Asian Range Marking Only (No Trades)
    - 13:00 to 16:00 PKT: London Killzone (Prime)
    - 18:00 to 22:00 PKT: New York + London Overlap Killzone (Best Window)
    """
    if now_pkt is None:
        now_pkt = datetime.now(PKT)

    hour = now_pkt.hour
    weekday = now_pkt.weekday()  # 5 = Saturday, 6 = Sunday

    if weekday in [5, 6]:
        return {
            "session_name": "Weekend Market Closed",
            "is_tradable": False,
            "is_killzone": False,
            "score": 0,
            "note": "Forex/Gold market is closed on weekends.",
        }

    asian_start, asian_end = SESSIONS_PKT["ASIAN_RANGE"]
    lon_start, lon_end = SESSIONS_PKT["LONDON_KZ"]
    ny_start, ny_end = SESSIONS_PKT["NY_KZ"]

    if asian_start <= hour < asian_end:
        return {
            "session_name": "Asian Session (Range Marking Only)",
            "is_tradable": False,
            "is_killzone": False,
            "score": 20,
            "note": "05:00-13:00 PKT: Marking Asian High/Low liquidity only. Auto-Signals paused.",
        }
    elif lon_start <= hour < lon_end:
        return {
            "session_name": "London Killzone (Active)",
            "is_tradable": True,
            "is_killzone": True,
            "score": 90,
            "note": "01:00-04:00 PM PKT: Prime London liquidity sweep & expansion window.",
        }
    elif ny_start <= hour < ny_end:
        return {
            "session_name": "NY + London Overlap Killzone (Peak)",
            "is_tradable": True,
            "is_killzone": True,
            "score": 100,
            "note": "06:00-10:00 PM PKT: Highest institutional volume & cleanest Gold trends.",
        }
    else:
        return {
            "session_name": "Off-Killzone Transition",
            "is_tradable": True,
            "is_killzone": False,
            "score": 55,
            "note": "Outside primary Killzones; trade only on high-confluence setups.",
        }


def analyze_6_asset_macro(macro_data: Dict[str, dict]) -> Dict[str, object]:
    """
    Evaluate 6-Asset Macro Radar correlations for Gold (XAUUSD):
    - Inverse (-): DXY, US10Y, Real Yields (TIPS up = Real Yields down = Gold Bullish)
    - Positive (+): SILVER (XAG/USD), USOIL (WTI)
    - Safe Haven: VIX up or USDJPY down = Gold Bullish
    """
    bull_pts = 0
    bear_pts = 0
    reasons_bull: List[str] = []
    reasons_bear: List[str] = []
    radar_rows: List[dict] = []

    if not macro_data:
        return {
            "bull_score": 50,
            "bear_score": 50,
            "reasons_bull": [],
            "reasons_bear": [],
            "radar_rows": [],
        }

    # 1. DXY (Inverse, Max 25 pts)
    dxy = macro_data.get("DXY", {})
    if dxy.get("price") is not None:
        d_dir = dxy["direction"]
        if d_dir == "DOWN":
            bull_pts += 25
            impact = "🟢 Gold Bullish (Inverse)"
            reasons_bull.append(f"DXY Falling ({dxy['change_pct']:+.2f}%)")
        elif d_dir == "UP":
            bear_pts += 25
            impact = "🔴 Gold Bearish (Inverse)"
            reasons_bear.append(f"DXY Rising ({dxy['change_pct']:+.2f}%)")
        else:
            impact = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "DXY (US Dollar)",
                "Relation": "Inverse (-)",
                "Price": f"{dxy['price']:.2f}",
                "Change": f"{dxy['change_pct']:+.2f}%",
                "Gold Impact": impact,
            }
        )

    # 2. US10Y Yield (Inverse, Max 20 pts)
    us10y = macro_data.get("US10Y", {})
    if us10y.get("price") is not None:
        y_dir = us10y["direction"]
        if y_dir == "DOWN":
            bull_pts += 20
            impact = "🟢 Gold Bullish (Yields Down)"
            reasons_bull.append(f"US10Y Yield Falling ({us10y['change_pct']:+.2f}%)")
        elif y_dir == "UP":
            bear_pts += 20
            impact = "🔴 Gold Bearish (Yields Up)"
            reasons_bear.append(f"US10Y Yield Rising ({us10y['change_pct']:+.2f}%)")
        else:
            impact = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "US10Y Treasury",
                "Relation": "Inverse (-)",
                "Price": f"{us10y['price']:.3f}%",
                "Change": f"{us10y['change_pct']:+.2f}%",
                "Gold Impact": impact,
            }
        )

    # 3. Real Yields Proxy via TIPS (TIP UP = Real Yields DOWN = Gold Bullish, Max 15 pts)
    tips = macro_data.get("TIPS_REAL", {})
    if tips.get("price") is not None:
        t_dir = tips["direction"]
        if t_dir == "UP":
            bull_pts += 15
            impact = "🟢 Real Yields Falling"
            reasons_bull.append("Real Yields Dropping (TIPS Up)")
        elif t_dir == "DOWN":
            bear_pts += 15
            impact = "🔴 Real Yields Rising"
            reasons_bear.append("Real Yields Rising (TIPS Down)")
        else:
            impact = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "Real Yields (TIPS)",
                "Relation": "Inverse (-)",
                "Price": f"{tips['price']:.2f}",
                "Change": f"{tips['change_pct']:+.2f}%",
                "Gold Impact": impact,
            }
        )

    # 4. Silver XAG/USD (Positive, Max 15 pts)
    silver = macro_data.get("SILVER", {})
    if silver.get("price") is not None:
        s_dir = silver["direction"]
        if s_dir == "UP":
            bull_pts += 15
            impact = "🟢 Gold Bullish (Confirmed)"
            reasons_bull.append(f"Silver XAG Rising ({silver['change_pct']:+.2f}%)")
        elif s_dir == "DOWN":
            bear_pts += 15
            impact = "🔴 Gold Bearish (Confirmed)"
            reasons_bear.append(f"Silver XAG Falling ({silver['change_pct']:+.2f}%)")
        else:
            impact = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "XAG/USD (Silver)",
                "Relation": "Positive (+)",
                "Price": f"{silver['price']:.3f}",
                "Change": f"{silver['change_pct']:+.2f}%",
                "Gold Impact": impact,
            }
        )

    # 5. USOIL / WTI Crude (Positive, Max 10 pts)
    oil = macro_data.get("USOIL", {})
    if oil.get("price") is not None:
        o_dir = oil["direction"]
        if o_dir == "UP":
            bull_pts += 10
            impact = "🟢 Inflation/Geo Support"
            reasons_bull.append(f"WTI Oil Rising ({oil['change_pct']:+.2f}%)")
        elif o_dir == "DOWN":
            bear_pts += 10
            impact = "🔴 Disinflation Pressure"
            reasons_bear.append(f"WTI Oil Falling ({oil['change_pct']:+.2f}%)")
        else:
            impact = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "USOIL (WTI Crude)",
                "Relation": "Positive (+)",
                "Price": f"${oil['price']:.2f}",
                "Change": f"{oil['change_pct']:+.2f}%",
                "Gold Impact": impact,
            }
        )

    # 6. Safe Haven Flow: VIX & USDJPY (Max 15 pts combined)
    vix = macro_data.get("VIX", {})
    usdjpy = macro_data.get("USDJPY", {})
    if vix.get("price") is not None:
        if vix["direction"] == "UP":
            bull_pts += 8
            reasons_bull.append(f"VIX Fear Rising ({vix['change_pct']:+.2f}%)")
            v_imp = "🟢 Safe-Haven Bid"
        elif vix["direction"] == "DOWN":
            bear_pts += 8
            v_imp = "🔴 Risk-On Calm"
        else:
            v_imp = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "CBOE VIX",
                "Relation": "Safe Haven (+)",
                "Price": f"{vix['price']:.2f}",
                "Change": f"{vix['change_pct']:+.2f}%",
                "Gold Impact": v_imp,
            }
        )

    if usdjpy.get("price") is not None:
        if usdjpy["direction"] == "DOWN":
            bull_pts += 7
            reasons_bull.append(f"USDJPY Dropping ({usdjpy['change_pct']:+.2f}%)")
            j_imp = "🟢 Yen Safe-Haven Bid"
        elif usdjpy["direction"] == "UP":
            bear_pts += 7
            j_imp = "🔴 Dollar/Yield Strength"
        else:
            j_imp = "⚪ Neutral"
        radar_rows.append(
            {
                "Asset": "USD/JPY",
                "Relation": "Safe Haven (-)",
                "Price": f"{usdjpy['price']:.2f}",
                "Change": f"{usdjpy['change_pct']:+.2f}%",
                "Gold Impact": j_imp,
            }
        )

    return {
        "bull_score": min(100, bull_pts),
        "bear_score": min(100, bear_pts),
        "reasons_bull": reasons_bull,
        "reasons_bear": reasons_bear,
        "radar_rows": radar_rows,
    }


def detect_smt_divergence(
    gold_df: pd.DataFrame, macro_data: Dict[str, dict], lookback: int = 24
) -> Dict[str, object]:
    """
    Detect Smart Money Technique (SMT) Divergence on closed candles:
    1. Bearish SMT: Gold makes HH, Silver (XAG/USD) fails to make HH (makes LH).
    2. Bullish SMT: Gold makes LL, Silver (XAG/USD) fails to make LL (makes HL).
    3. DXY Inverse SMT: DXY makes HH, Gold fails to make LL (makes HL) -> Buy confluence.
    """
    smt_bull = False
    smt_bear = False
    notes: List[str] = []

    if gold_df is None or len(gold_df) < lookback * 2:
        return {"smt_bull": False, "smt_bear": False, "notes": []}

    g_recent = gold_df.iloc[-lookback:]
    g_prior = gold_df.iloc[-(lookback * 2) : -lookback]

    g_hh = float(g_recent["high"].max()) > float(g_prior["high"].max())
    g_ll = float(g_recent["low"].min()) < float(g_prior["low"].min())

    # Compare against Silver (Positive Correlated Asset)
    silver_df = macro_data.get("SILVER", {}).get("candles_15m", pd.DataFrame())
    if silver_df is not None and len(silver_df) >= lookback * 2:
        s_recent = silver_df.iloc[-lookback:]
        s_prior = silver_df.iloc[-(lookback * 2) : -lookback]
        s_hh = float(s_recent["high"].max()) > float(s_prior["high"].max())
        s_ll = float(s_recent["low"].min()) < float(s_prior["low"].min())

        if g_hh and not s_hh:
            smt_bear = True
            notes.append("Bearish SMT: Gold HH vs Silver LH (Distribution)")
        if g_ll and not s_ll:
            smt_bull = True
            notes.append("Bullish SMT: Gold LL vs Silver HL (Accumulation)")

    # Compare against DXY (Inverse Correlated Asset)
    dxy_df = macro_data.get("DXY", {}).get("candles_15m", pd.DataFrame())
    if dxy_df is not None and len(dxy_df) >= lookback * 2:
        d_recent = dxy_df.iloc[-lookback:]
        d_prior = dxy_df.iloc[-(lookback * 2) : -lookback]
        d_hh = float(d_recent["high"].max()) > float(d_prior["high"].max())

        if d_hh and not g_ll:
            smt_bull = True
            notes.append("Bullish DXY Inverse SMT: DXY HH while Gold holds HL")

    return {
        "smt_bull": smt_bull,
        "smt_bear": smt_bear,
        "notes": notes,
    }


def calculate_dollar_pnl(
    direction: str, entry: float, sl: float, tp1: float, tp2: float, lot_size: float
) -> Dict[str, float]:
    """
    Calculate exact Dollar ($) Loss at SL and Dollar ($) Profit at TP1 / TP2
    for XAUUSD (1.00 Standard Lot = 100 oz -> $1 move = $100).
    """
    multiplier = CONTRACT_SIZE_OZ * float(lot_size)
    if direction == "LONG":
        sl_pts = max(0.0, entry - sl)
        tp1_pts = max(0.0, tp1 - entry)
        tp2_pts = max(0.0, tp2 - entry)
    else:
        sl_pts = max(0.0, sl - entry)
        tp1_pts = max(0.0, entry - tp1)
        tp2_pts = max(0.0, entry - tp2)

    return {
        "sl_points": round(sl_pts, 2),
        "tp1_points": round(tp1_pts, 2),
        "tp2_points": round(tp2_pts, 2),
        "sl_usd": round(-sl_pts * multiplier, 2),
        "tp1_usd": round(tp1_pts * multiplier, 2),
        "tp2_usd": round(tp2_pts * multiplier, 2),
    }


def _build_instant_setups(
    live_price: float, atr: float, mode: str, lot_size: float
) -> Dict[str, dict]:
    """
    Signal System 2 — Instant Execution Setup (CMP):
    Always-ready Instant LONG and Instant SHORT cards from current market price.
    """
    cfg = MODE_TIMEFRAMES[mode]
    sl_dist = max(1.5, round(atr * cfg["atr_sl_mult"], 2))
    tp1_dist = round(sl_dist * cfg["tp1_rr"], 2)
    tp2_dist = round(sl_dist * cfg["tp2_rr"], 2)

    # Instant LONG
    l_entry = round(live_price, 2)
    l_sl = round(l_entry - sl_dist, 2)
    l_tp1 = round(l_entry + tp1_dist, 2)
    l_tp2 = round(l_entry + tp2_dist, 2)
    l_pnl = calculate_dollar_pnl("LONG", l_entry, l_sl, l_tp1, l_tp2, lot_size)

    # Instant SHORT
    s_entry = round(live_price, 2)
    s_sl = round(s_entry + sl_dist, 2)
    s_tp1 = round(s_entry - tp1_dist, 2)
    s_tp2 = round(s_entry - tp2_dist, 2)
    s_pnl = calculate_dollar_pnl("SHORT", s_entry, s_sl, s_tp1, s_tp2, lot_size)

    return {
        "LONG": {
            "direction": "LONG",
            "entry": l_entry,
            "sl": l_sl,
            "tp1": l_tp1,
            "tp2": l_tp2,
            "pnl": l_pnl,
        },
        "SHORT": {
            "direction": "SHORT",
            "entry": s_entry,
            "sl": s_sl,
            "tp1": s_tp1,
            "tp2": s_tp2,
            "pnl": s_pnl,
        },
    }


def _build_auto_signal(
    direction: str,
    live_price: float,
    atr: float,
    mode: str,
    lot_size: float,
    smc_res: dict,
    probability: int,
    reasons: List[str],
) -> dict:
    """
    Signal System 1 — Bot Auto-Signal (A+ Trade Plan >= 75%):
    Places technical Entry at nearest OB/FVG/OTE zone (or CMP if already inside zone),
    and aligns TP1/TP2 with Fib extensions (-0.272 / -0.618) or ATR R:R multiples.
    """
    cfg = MODE_TIMEFRAMES[mode]
    sl_dist = max(1.8, round(atr * cfg["atr_sl_mult"], 2))
    zones = smc_res.get("zones", {})
    fib = smc_res.get("fib", {})
    fib_lvls = fib.get("levels", {}) if fib else {}

    entry = round(live_price, 2)

    if direction == "LONG":
        # Check for nearby Bullish OB or FVG within 1.2 * ATR below live price
        candidate_entries = []
        for low, high in zones.get("bull_obs", []) + zones.get("bull_fvgs", []):
            if (live_price - 1.5 * atr) <= high <= (live_price + 0.3 * atr):
                candidate_entries.append(round((low + high) / 2.0, 2))
        if candidate_entries:
            # Pick closest institutional zone to current price
            entry = min(candidate_entries, key=lambda x: abs(live_price - x))

        sl = round(entry - sl_dist, 2)
        tp1 = round(entry + sl_dist * cfg["tp1_rr"], 2)
        tp2 = round(entry + sl_dist * cfg["tp2_rr"], 2)

        # Snap TP2 toward Fib -0.272 extension if higher and realistic
        ext_272 = fib_lvls.get("-0.272")
        if ext_272 and ext_272 > tp1 and (ext_272 - entry) <= sl_dist * 4.0:
            tp2 = round(ext_272, 2)

    else:  # SHORT
        candidate_entries = []
        for low, high in zones.get("bear_obs", []) + zones.get("bear_fvgs", []):
            if (live_price - 0.3 * atr) <= low <= (live_price + 1.5 * atr):
                candidate_entries.append(round((low + high) / 2.0, 2))
        if candidate_entries:
            entry = min(candidate_entries, key=lambda x: abs(live_price - x))

        sl = round(entry + sl_dist, 2)
        tp1 = round(entry - sl_dist * cfg["tp1_rr"], 2)
        tp2 = round(entry - sl_dist * cfg["tp2_rr"], 2)

        ext_272 = fib_lvls.get("-0.272")
        if ext_272 and ext_272 < tp1 and (entry - ext_272) <= sl_dist * 4.0:
            tp2 = round(ext_272, 2)

    entry_type = "LIMIT (OB/FVG Zone)" if abs(entry - live_price) >= 0.40 else "MARKET / NOW"
    pnl = calculate_dollar_pnl(direction, entry, sl, tp1, tp2, lot_size)

    return {
        "active": True,
        "mode": mode,
        "direction": direction,
        "probability": probability,
        "entry_type": entry_type,
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "pnl": pnl,
        "reasons": reasons[:6],
        "timestamp_pkt": datetime.now(PKT).strftime("%Y-%m-%d %H:%M:%S PKT"),
    }


def evaluate_full_strategy(
    data_map: Dict[str, pd.DataFrame],
    macro_data: Dict[str, dict],
    mode: str = "Scalping",
    lot_size: float = 0.05,
    weights_override: Optional[dict] = None,
    news_shield_active: bool = False,
    news_shield_reason: str = "",
) -> Dict[str, object]:
    """
    Master 100-Point Confluence & Dual Signal Engine:
    - Scalping: HTF=M15, LTF=M5 | Weights: SMC 40%, Trend 30%, Fib/VP 20%, Session/Macro/SMT 10%
    - Intraday: HTF=H1, LTF=M15 | Weights: SMC 30%, Trend 25%, Fib/VP 25%, Session/Macro/SMT 20%
    """
    cfg = MODE_TIMEFRAMES[mode]
    htf_name = cfg["htf"]
    ltf_name = cfg["ltf"]

    weights = (weights_override or DEFAULT_WEIGHTS).get(mode, DEFAULT_WEIGHTS[mode])

    # Split closed vs live forming candles (Zero-Repaint Rule)
    htf_closed, _ = split_closed_and_live(data_map.get(htf_name, pd.DataFrame()), htf_name)
    ltf_closed, ltf_live = split_closed_and_live(data_map.get(ltf_name, pd.DataFrame()), ltf_name)

    if ltf_closed is None or ltf_closed.empty or len(ltf_closed) < 30:
        return {"error": f"Insufficient {ltf_name} candle data to compute signals."}

    # Live price from latest tick/bar
    if ltf_live is not None:
        live_price = round(float(ltf_live["close"]), 2)
    else:
        live_price = round(float(ltf_closed["close"].iloc[-1]), 2)

    # Enrich closed candles with all indicators
    ltf_ind_df = add_all_indicators(ltf_closed)
    htf_ind_df = add_all_indicators(htf_closed) if (htf_closed is not None and len(htf_closed) >= 30) else ltf_ind_df

    ltf_ind = summarize_indicators(ltf_ind_df)
    htf_ind = summarize_indicators(htf_ind_df)

    # SMC/ICT + Auto-Fib + Volume Profile on both HTF and LTF
    ltf_smc = analyze_smc_and_fib(ltf_ind_df)
    htf_smc = analyze_smc_and_fib(htf_ind_df)

    # PKT Session, 6-Asset Macro, and SMT Divergence
    session_info = get_pkt_session_status()
    macro_info = analyze_6_asset_macro(macro_data)
    smt_info = detect_smt_divergence(ltf_ind_df, macro_data, lookback=24)

    # ------------------------------------------------------------------
    # 1. Combine HTF (40%) + LTF (60%) Pillar Sub-Scores (each 0..100)
    # ------------------------------------------------------------------
    smc_bull = 0.4 * htf_smc["smc_bull_score"] + 0.6 * ltf_smc["smc_bull_score"]
    smc_bear = 0.4 * htf_smc["smc_bear_score"] + 0.6 * ltf_smc["smc_bear_score"]

    trend_bull = 0.4 * htf_ind["bull_score"] + 0.6 * ltf_ind["bull_score"]
    trend_bear = 0.4 * htf_ind["bear_score"] + 0.6 * ltf_ind["bear_score"]

    fib_vp_bull = 0.4 * htf_smc["fib_vp_bull_score"] + 0.6 * ltf_smc["fib_vp_bull_score"]
    fib_vp_bear = 0.4 * htf_smc["fib_vp_bear_score"] + 0.6 * ltf_smc["fib_vp_bear_score"]

    # Session + Macro + SMT Pillar (0..100)
    sess_score = float(session_info["score"])
    smt_bull_bonus = 35.0 if smt_info["smt_bull"] else 0.0
    smt_bear_bonus = 35.0 if smt_info["smt_bear"] else 0.0

    sms_bull = min(100.0, 0.30 * sess_score + 0.45 * macro_info["bull_score"] + smt_bull_bonus)
    sms_bear = min(100.0, 0.30 * sess_score + 0.45 * macro_info["bear_score"] + smt_bear_bonus)

    # ------------------------------------------------------------------
    # 2. Apply Mode-Specific Weights (100-Point Matrix)
    # ------------------------------------------------------------------
    w_smc = weights["smc_ict"] / 100.0
    w_trd = weights["trend_momentum"] / 100.0
    w_fib = weights["fib_vp"] / 100.0
    w_sms = weights["session_macro_smt"] / 100.0

    raw_long = (smc_bull * w_smc) + (trend_bull * w_trd) + (fib_vp_bull * w_fib) + (sms_bull * w_sms)
    raw_short = (smc_bear * w_smc) + (trend_bear * w_trd) + (fib_vp_bear * w_fib) + (sms_bear * w_sms)

    # Normalize into Long % vs Short % (summing to 100%)
    total_raw = raw_long + raw_short
    if total_raw > 0:
        long_prob = int(round((raw_long / total_raw) * 100))
        long_prob = max(5, min(95, long_prob))
        short_prob = 100 - long_prob
    else:
        long_prob, short_prob = 50, 50

    atr_val = float(ltf_ind["atr"])
    instant_setups = _build_instant_setups(live_price, atr_val, mode, lot_size)

    # Collect Confluence Reasons
    bull_reasons = (
        ltf_smc["reasons_bull"]
        + ltf_ind["reasons_bull"]
        + macro_info["reasons_bull"]
        + ([n for n in smt_info["notes"] if "Bullish" in n])
    )
    bear_reasons = (
        ltf_smc["reasons_bear"]
        + ltf_ind["reasons_bear"]
        + macro_info["reasons_bear"]
        + ([n for n in smt_info["notes"] if "Bearish" in n])
    )

    # ------------------------------------------------------------------
    # 3. Bot Auto-Signal Gate (>= 75%, Tradable PKT Window, News Clear)
    # ------------------------------------------------------------------
    auto_signal = {
        "active": False,
        "status_msg": "",
        "direction": "WAIT",
        "probability": max(long_prob, short_prob),
    }

    if news_shield_active:
        auto_signal["status_msg"] = f"🛡️ News Shield Active: {news_shield_reason}"
    elif not session_info["is_tradable"]:
        auto_signal["status_msg"] = f"⏳ {session_info['session_name']} — Waiting for Killzone"
    elif ltf_ind["alligator_state"] == "SLEEPING" and max(long_prob, short_prob) < 82:
        auto_signal["status_msg"] = "🐊 Alligator Sleeping (Sideways Chop) — Waiting for Breakout"
    elif long_prob >= MIN_AUTO_SIGNAL_SCORE:
        auto_signal = _build_auto_signal(
            "LONG", live_price, atr_val, mode, lot_size, ltf_smc, long_prob, bull_reasons
        )
    elif short_prob >= MIN_AUTO_SIGNAL_SCORE:
        auto_signal = _build_auto_signal(
            "SHORT", live_price, atr_val, mode, lot_size, ltf_smc, short_prob, bear_reasons
        )
    else:
        auto_signal["status_msg"] = (
            f"Scanning A+ Setup (Current: Long {long_prob}% | Short {short_prob}% — Need ≥ {MIN_AUTO_SIGNAL_SCORE}%)"
        )

    return {
        "live_price": live_price,
        "mode": mode,
        "htf_name": htf_name,
        "ltf_name": ltf_name,
        "long_prob": long_prob,
        "short_prob": short_prob,
        "pillar_scores": {
            "SMC/ICT": (round(smc_bull, 1), round(smc_bear, 1)),
            "Trend/Momentum": (round(trend_bull, 1), round(trend_bear, 1)),
            "Fib/Volume Profile": (round(fib_vp_bull, 1), round(fib_vp_bear, 1)),
            "Session/Macro/SMT": (round(sms_bull, 1), round(sms_bear, 1)),
        },
        "session_info": session_info,
        "ltf_ind": ltf_ind,
        "htf_ind": htf_ind,
        "ltf_smc": ltf_smc,
        "htf_smc": htf_smc,
        "macro_info": macro_info,
        "smt_info": smt_info,
        "auto_signal": auto_signal,
        "instant_setups": instant_setups,
        "ltf_chart_df": ltf_ind_df.tail(120),
    }


def diagnose_loss_reason(row: dict) -> str:
    """
    Analyze a failed (SL) signal from trade_history.csv and explain
    the exact root cause in clear Urdu/English diagnostic phrasing.
    """
    notes = str(row.get("notes", "")).lower()
    session = str(row.get("session", "")).lower()
    prob = float(row.get("probability", 75))

    if "sleeping" in notes or "tangled" in notes:
        return "غلطی کی وجہ: Alligator سویا ہوا تھا اور مارکیٹ سائیڈ ویز (Chop) میں پھنسی تھی۔"
    if "dxy" in notes or "smt" in notes:
        return "غلطی کی وجہ: DXY اور Silver (SMT) مخالف سمت میں موو کر گئے تھے۔"
    if "asian" in session or "off-killzone" in session:
        return "غلطی کی وجہ: Killzone سے باہر کم والیوم سیشن میں فیک بریک آؤٹ ہوا۔"
    if prob < 80:
        return "غلطی کی وجہ: بارڈر لائن کنفلوئنس (75–79%) پر انٹری لی گئی؛ HTF سپورٹ/ریزسٹنس نے قیمت روک دی۔"
    return "غلطی کی وجہ: اچانک انسٹیٹیوشنل لیکویڈیٹی سویپ (Stop Hunt) نے SL ہٹ کیا۔"


def generate_weight_recommendation(
    history_df: pd.DataFrame, current_weights: dict, mode: str
) -> Optional[dict]:
    """
    Human-in-the-Loop Self-Improvement:
    Analyzes closed trade outcomes and proposes adjusted weights for user approval.
    Never modifies weights automatically.
    """
    if history_df is None or history_df.empty:
        return None

    mode_df = history_df[
        (history_df["mode"] == mode) & (history_df["status"].isin(["TP1_HIT", "TP2_HIT", "SL_HIT"]))
    ]
    if len(mode_df) < 5:
        return None

    losses = mode_df[mode_df["status"] == "SL_HIT"]
    win_rate = ((len(mode_df) - len(losses)) / len(mode_df)) * 100.0

    if win_rate >= 72.0:
        return None  # Current weights are performing strongly

    w = current_weights[mode].copy()
    # Shift 5% weight from Trend/Momentum toward SMC/ICT & Macro/SMT confirmation
    if w["trend_momentum"] >= 15:
        w["trend_momentum"] -= 5
        w["smc_ict"] += 3
        w["session_macro_smt"] += 2

    return {
        "mode": mode,
        "current_win_rate": round(win_rate, 1),
        "sample_size": len(mode_df),
        "proposed_weights": w,
        "rationale": (
            f"حالیہ {len(mode_df)} مکمل سگنلز میں Win Rate {win_rate:.1f}% رہی۔ "
            "فیک بریک آؤٹس کم کرنے کے لیے SMC/ICT اور Macro/SMT ویٹیج بڑھانے کی تجویز ہے۔"
        ),
    }
