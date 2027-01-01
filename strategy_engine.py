import os
import json
from datetime import datetime
import pytz
import pandas as pd
import numpy as np

PKT = pytz.timezone("Asia/Karachi")


def log_auto_signal(mode, direction, entry, sl, tp1, tp2, confidence, lot_size):
    """جب بوٹ کا Auto-Signal ≥75% کنفلوئنس پر ایکٹیو ہو تو اسے trade_history.csv میں محفوظ کرتا ہے"""
    file_path = "trade_history.csv"
    now_str = datetime.now(PKT).strftime("%Y-%m-%d %H:%M:%S PKT")

    new_row = {
        "Timestamp": now_str,
        "Mode": mode,
        "Direction": direction,
        "Entry": round(float(entry), 2),
        "SL": round(float(sl), 2),
        "TP1": round(float(tp1), 2),
        "TP2": round(float(tp2), 2),
        "Confidence": f"{confidence}%",
        "Lot": lot_size,
        "Status": "OPEN"
    }

    try:
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            # ایک ہی قیمت اور سمت کا ڈپلیکیٹ سگنل بار بار لاگ ہونے سے روکیں
            if not df.empty:
                last = df.iloc[-1]
                if str(last.get("Direction")) == direction and abs(float(last.get("Entry", 0)) - entry) < 1.5:
                    return
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        else:
            df = pd.DataFrame([new_row])
        df.to_csv(file_path, index=False)
    except Exception:
        pass


def evaluate_confluence_and_signals(
    mode,
    cmp_price,
    atr_val,
    lot_size,
    smc_data,
    fib_vp,
    trend_bull,
    trend_bear,
    smt_bull,
    smt_bear,
    weights,
    alligator_sleeping=False
):
    """100-Point Confluence Matrix اور Dual Signal System کا حساب لگاتا ہے"""
    smc_b = float(smc_data.get("smc_bull_score", 25.0))
    smc_s = float(smc_data.get("smc_bear_score", 25.0))
    fib_b = float(fib_vp.get("fib_vp_bull", 25.0))
    fib_s = float(fib_vp.get("fib_vp_bear", 25.0))

    raw_bull = (
        smc_b * weights["smc_ict"]
        + trend_bull * weights["trend_momentum"]
        + fib_b * weights["fib_vp"]
        + smt_bull * weights["session_macro_smt"]
    ) / 100.0

    raw_bear = (
        smc_s * weights["smc_ict"]
        + trend_bear * weights["trend_momentum"]
        + fib_s * weights["fib_vp"]
        + smt_bear * weights["session_macro_smt"]
    ) / 100.0

    total = raw_bull + raw_bear if (raw_bull + raw_bear) > 0 else 100.0
    long_prob = int(round((raw_bull / total) * 100))
    short_prob = 100 - long_prob

    sl_dist = round(max(1.80, atr_val * 1.3), 2)
    tp1_dist = round(sl_dist * 1.5, 2)
    tp2_dist = round(sl_dist * 2.5, 2)

    if alligator_sleeping:
        status = "STANDBY"
        direction = "WAIT"
        reason = "Alligator Sleeping (Sideways market)"
    elif long_prob >= 75:
        status = "ACTIVE"
        direction = "LONG"
        reason = f"High-confluence LONG ({long_prob}%)"
        log_auto_signal(
            mode, "LONG", cmp_price,
            cmp_price - sl_dist, cmp_price + tp1_dist, cmp_price + tp2_dist,
            long_prob, lot_size
        )
    elif short_prob >= 75:
        status = "ACTIVE"
        direction = "SHORT"
        reason = f"High-confluence SHORT ({short_prob}%)"
        log_auto_signal(
            mode, "SHORT", cmp_price,
            cmp_price + sl_dist, cmp_price - tp1_dist, cmp_price - tp2_dist,
            short_prob, lot_size
        )
    else:
        status = "STANDBY"
        direction = "FILTERING"
        reason = f"Confluence at {max(long_prob, short_prob)}% (< 75%)"

    return {
        "long_prob": long_prob,
        "short_prob": short_prob,
        "status": status,
        "direction": direction,
        "reason": reason,
        "sl_dist": sl_dist,
        "tp1_dist": tp1_dist,
        "tp2_dist": tp2_dist,
    }
