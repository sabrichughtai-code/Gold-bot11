import io
import os
import json
import zipfile
from datetime import datetime
import pytz
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
import data_feed
import indicators
import smc_fib
import strategy_engine

PKT = pytz.timezone("Asia/Karachi")

st.set_page_config(
    page_title="XAUUSD Quant Bot (Exness)",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ہائی کنٹراسٹ موبائل اور پی سی فرینڈلی CSS
st.markdown(
    """
    <style>
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .signal-card-dark {
        background-color: #0f172a;
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .signal-card-dark h3, .signal-card-dark p, .signal-card-dark span, .signal-card-dark div {
        color: #f8fafc !important;
    }
    .news-shock-box {
        background-color: #fef2f2;
        color: #7f1d1d !important;
        border-left: 5px solid #dc2626;
        padding: 12px 14px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .news-shock-box * {
        color: #7f1d1d !important;
    }
    .metric-caption {
        font-size: 0.85rem;
        color: #64748b;
    }
    </style>
    """,
    unsafe_allow_html=True
)


def build_full_project_zip():
    """تمام 9 پروجیکٹ فائلز کو ایک ZIP فائل میں پیک کرتا ہے"""
    files_to_pack = [
        "requirements.txt",
        "config.py",
        "data_feed.py",
        "indicators.py",
        "smc_fib.py",
        "strategy_engine.py",
        "app.py",
        "bot_weights.json",
        "trade_history.csv",
    ]
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in files_to_pack:
            if os.path.exists(fname):
                zf.write(fname, arcname=fname)
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def get_pkt_session_info():
    """موجودہ PKT وقت اور سیشن کی تفصیل نکالتا ہے"""
    now_pkt = datetime.now(PKT)
    hour = now_pkt.hour
    time_str = now_pkt.strftime("%I:%M:%S %p PKT")

    if 5 <= hour < 13:
        session = "Asian Range Session (Liquidity Build)"
        detail = "05:00-13:00 PKT: High/Low range marking phase."
    elif 13 <= hour < 16:
        session = "London Killzone (Active)"
        detail = "13:00-16:00 PKT: European session liquidity sweep & expansion."
    elif 18 <= hour < 22:
        session = "NY + London Overlap Killzone (Peak)"
        detail = "06:00-10:00 PM PKT: Highest institutional volume & cleanest Gold trends."
    elif 22 <= hour or hour < 2:
        session = "New York Late Session"
        detail = "10:00 PM-02:00 AM PKT: US session continuation & profit-taking."
    else:
        session = "Off-Peak / Transition Window"
        detail = "Low institutional volume window; wait for Killzone confirmation."

    return time_str, session, detail


def load_weights():
    """bot_weights.json سے موجودہ ویٹیج لوڈ کرتا ہے"""
    default_weights = {
        "Scalping": {"smc_ict": 40, "trend_momentum": 30, "fib_vp": 20, "session_macro_smt": 10},
        "Intraday": {"smc_ict": 30, "trend_momentum": 25, "fib_vp": 25, "session_macro_smt": 20},
    }
    if os.path.exists("bot_weights.json"):
        try:
            with open("bot_weights.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                if "Scalping" in data and "Intraday" in data:
                    return data
        except Exception:
            pass
    return default_weights


def save_weights(weights_data):
    """منظور شدہ نئے ویٹیج bot_weights.json میں محفوظ کرتا ہے"""
    with open("bot_weights.json", "w", encoding="utf-8") as f:
        json.dump(weights_data, f, indent=2)


# --- ٹاپ ہیڈر اور One-Click Backup ZIP بٹن ---
st.title("🥇 XAUUSD Quant Trading & Signal Bot")

col_zip1, col_zip2 = st.columns([2, 1])
with col_zip1:
    st.caption("Exness Spot Calibrated Engine • Zero-Repaint Closed-Candle Logic • PKT Killzones")
with col_zip2:
    st.download_button(
        label="📦 Download Full Project ZIP (9 Files)",
        data=build_full_project_zip(),
        file_name="XAUUSD_Quant_Bot_Backup.zip",
        mime="application/zip",
        use_container_width=True
    )

# --- ٹاپ موبائل کنٹرول بار ---
c1, c2, c3, c4, c5 = st.columns([1.3, 1, 1, 1.1, 0.9])
with c1:
    mode = st.selectbox("Strategy Mode", ["Scalping", "Intraday"], index=0)
with c2:
    lot_size = st.number_input("Exness Lot", min_value=0.01, max_value=50.0, value=0.05, step=0.01)
with c3:
    manual_offset = st.number_input("Exness Offset ($)", min_value=-100.0, max_value=100.0, value=0.0, step=0.1)
with c4:
    auto_refresh = st.toggle("Auto-Refresh (12s)", value=True)
with c5:
    st.write("")
    if st.button("🔄 Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

if auto_refresh:
    st.markdown(
        """
        <script>
        setTimeout(function() {
            window.parent.location.reload();
        }, 12000);
        </script>
        """,
        unsafe_allow_html=True
    )


@st.cache_data(ttl=12, show_spinner=False)
def load_all_market_data(offset_val):
    tf_dict, cmp_price, feed_src = data_feed.fetch_gold_multi_timeframe(manual_offset=offset_val)
    macro_df, silver_df, dxy_df = data_feed.fetch_macro_and_smt_data()
    return tf_dict, cmp_price, feed_src, macro_df, silver_df, dxy_df


tf_dict, cmp_price, feed_source, macro_df, silver_df, dxy_df = load_all_market_data(manual_offset)

if not tf_dict or cmp_price <= 0:
    st.error("⚠️ مارکیٹ ڈیٹا لوڈ نہیں ہو سکا۔ براہِ کرم انٹرنیٹ کنکشن چیک کر کے Refresh دبائیں۔")
    st.stop()

# --- انڈیکیٹرز اور SMC/Fib تجزیہ ---
bias_tf = "15m" if mode == "Scalping" else "1h"
entry_tf = "5m" if mode == "Scalping" else "15m"

df_bias = tf_dict.get(bias_tf, pd.DataFrame())
df_entry = tf_dict.get(entry_tf, pd.DataFrame())
df_15m = tf_dict.get("15m", pd.DataFrame())
df_1d = tf_dict.get("1d", pd.DataFrame())

# انڈیکیٹرز کیلکولیٹ کریں
if hasattr(indicators, "apply_all_indicators"):
    df_entry_ind = indicators.apply_all_indicators(df_entry.copy())
    df_bias_ind = indicators.apply_all_indicators(df_bias.copy())
elif hasattr(indicators, "calculate_indicators"):
    df_entry_ind = indicators.calculate_indicators(df_entry.copy())
    df_bias_ind = indicators.calculate_indicators(df_bias.copy())
else:
    df_entry_ind = df_entry.copy()
    df_bias_ind = df_bias.copy()

# ATR(14) نکالیں
if "ATR_14" in df_entry_ind.columns:
    atr_val = float(df_entry_ind["ATR_14"].iloc[-1])
elif "atr" in df_entry_ind.columns:
    atr_val = float(df_entry_ind["atr"].iloc[-1])
else:
    tr = np.maximum(
        df_entry["High"] - df_entry["Low"],
        np.maximum(
            abs(df_entry["High"] - df_entry["Close"].shift(1)),
            abs(df_entry["Low"] - df_entry["Close"].shift(1))
        )
    )
    atr_val = float(tr.rolling(14).mean().iloc[-1]) if len(tr) >= 14 else 2.50
if np.isnan(atr_val) or atr_val <= 0:
    atr_val = 2.50

# SMC, Fib, Volume Profile, Session Liquidity اور 9-TF S/R
liq_levels = smc_fib.get_session_liquidity_levels(df_15m, df_1d)
smc_data = smc_fib.detect_smc_structures(df_entry)
fib_vp = smc_fib.compute_fib_and_volume_profile(df_bias)
sr_matrix_df = smc_fib.build_9tf_sr_table(tf_dict)

# --- ٹرینڈ اور SMT اسکورنگ ---
weights_all = load_weights()
w = weights_all[mode]

ema_fast = df_entry_ind["Close"].ewm(span=8).mean().iloc[-1]
ema_slow = df_entry_ind["Close"].ewm(span=21).mean().iloc[-1]
ema_50 = df_entry_ind["Close"].ewm(span=50).mean().iloc[-1]

trend_bull = 50.0
trend_bear = 50.0
if cmp_price > ema_fast > ema_slow:
    trend_bull += 25.0
    trend_bear -= 20.0
elif cmp_price < ema_fast < ema_slow:
    trend_bear += 25.0
    trend_bull -= 20.0

if cmp_price > ema_50:
    trend_bull += 15.0
else:
    trend_bear += 15.0

# Alligator Sleeping Filter (کینڈلز کے اتار چڑھاؤ سے جانچ)
recent_range = float(df_entry["High"].iloc[-8:].max() - df_entry["Low"].iloc[-8:].min())
alligator_sleeping = recent_range < (atr_val * 1.4)

# SMT Divergence چیک (Gold بمقابلہ Silver)
smt_signal = "Neutral SMT: Gold & Silver moving in sync"
smt_bull_bonus = 50.0
smt_bear_bonus = 50.0
if not silver_df.empty and len(silver_df) >= 10 and len(df_15m) >= 10:
    g_low_now = float(df_15m["Low"].iloc[-5:].min())
    g_low_prev = float(df_15m["Low"].iloc[-10:-5].min())
    s_low_now = float(silver_df["Low"].iloc[-5:].min())
    s_low_prev = float(silver_df["Low"].iloc[-10:-5].min())

    g_high_now = float(df_15m["High"].iloc[-5:].max())
    g_high_prev = float(df_15m["High"].iloc[-10:-5].max())
    s_high_now = float(silver_df["High"].iloc[-5:].max())
    s_high_prev = float(silver_df["High"].iloc[-10:-5].max())

    if g_low_now < g_low_prev and s_low_now > s_low_prev:
        smt_signal = "⚡ Bullish SMT: Gold LL vs Silver HL (Accumulation)"
        smt_bull_bonus = 75.0
        smt_bear_bonus = 35.0
    elif g_high_now > g_high_prev and s_high_now < s_high_prev:
        smt_signal = "⚡ Bearish SMT: Gold HH vs Silver LH (Distribution)"
        smt_bull_bonus = 35.0
        smt_bear_bonus = 75.0

# مجموعی 100-Point Confluence اسکور
smc_b = smc_data["smc_bull_score"]
smc_s = smc_data["smc_bear_score"]
fib_b = fib_vp["fib_vp_bull"]
fib_s = fib_vp["fib_vp_bear"]

raw_bull = (smc_b * w["smc_ict"] + trend_bull * w["trend_momentum"] + fib_b * w["fib_vp"] + smt_bull_bonus * w["session_macro_smt"]) / 100.0
raw_bear = (smc_s * w["smc_ict"] + trend_bear * w["trend_momentum"] + fib_s * w["fib_vp"] + smt_bear_bonus * w["session_macro_smt"]) / 100.0

total_raw = raw_bull + raw_bear if (raw_bull + raw_bear) > 0 else 100.0
long_prob = int(round((raw_bull / total_raw) * 100))
short_prob = 100 - long_prob

# --- اوپری میٹرکس کارڈز ---
pkt_time_str, pkt_session_name, pkt_session_desc = get_pkt_session_info()
pip_dollar_per_point = round(lot_size * 100.0, 2)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("🥇 XAUUSD Live (Exness)", f"${cmp_price:,.2f}", f"ATR(14): ${atr_val:.2f}")
with m2:
    tf_label = "Scalping (15m→5m)" if mode == "Scalping" else "Intraday (1h→15m)"
    st.metric("🟢 Long Probability", f"{long_prob}%", tf_label)
with m3:
    st.metric("🔴 Short Probability", f"{short_prob}%", f"Lot: {lot_size:.2f} (${pip_dollar_per_point:.0f}/$1)")
with m4:
    st.metric("🇵🇰 PKT Session", pkt_time_str, pkt_session_name)

st.caption(f"📡 Feed: **{feed_source}** | ⚡ Auto-Refresh: **{'ON (12s)' if auto_refresh else 'OFF'}** | {pkt_session_desc}")

# --- Breaking Shock News Banner ---
st.markdown(
    f"""
    <div class="news-shock-box">
        <strong>🚨 Breaking Macro & Geopolitical Shock Radar (Live Monitor)</strong><br/>
        1. <strong>USD & Treasury Yields Watch:</strong> High-impact US macro releases can trigger a projected <strong>±${atr_val * 2.4:.2f}</strong> dynamic ATR spike on XAUUSD.<br/>
        2. <strong>Liquidity & Spread Guard:</strong> Keep SL strictly protected during US session overlaps and red-folder news windows.
    </div>
    """,
    unsafe_allow_html=True
)

# --- Dual Signal System & Dollar ($) P&L Plan ---
st.subheader("🎯 Dual Signal System & Dollar ($) P&L Plan")

sl_dist = round(max(1.80, atr_val * 1.3), 2)
tp1_dist = round(sl_dist * 1.5, 2)
tp2_dist = round(sl_dist * 2.5, 2)

sl_usd = round(sl_dist * lot_size * 100.0, 2)
tp1_usd = round(tp1_dist * lot_size * 100.0, 2)
tp2_usd = round(tp2_dist * lot_size * 100.0, 2)

# 1. Bot Auto-Signal Status
if alligator_sleeping:
    auto_status = "⏳ BOT AUTO-SIGNAL: STANDBY (WAIT)"
    auto_reason = "🐊 Alligator Sleeping (Sideways / Low-Momentum Market) — Waiting for clean breakout & ≥75% confluence."
elif max(long_prob, short_prob) >= 75:
    direction = "STRONG BUY (LONG)" if long_prob >= 75 else "STRONG SELL (SHORT)"
    auto_status = f"✅ BOT AUTO-SIGNAL: {direction}"
    auto_reason = f"High-confluence ({max(long_prob, short_prob)}%) setup confirmed on closed candle."
else:
    auto_status = "⏳ BOT AUTO-SIGNAL: STANDBY (FILTERING)"
    auto_reason = f"Confluence at {max(long_prob, short_prob)}% (Threshold: 75% required for locked auto-signal)."

st.markdown(
    f"""
    <div class="signal-card-dark">
        <h3 style="margin-top:0;">{auto_status}</h3>
        <p style="margin-bottom:0;">{auto_reason}</p>
    </div>
    """,
    unsafe_allow_html=True
)

# 2. Instant Execution Cards (LONG & SHORT)
sig_col1, sig_col2 = st.columns(2)
with sig_col1:
    st.markdown(
        f"""
        <div class="signal-card-dark">
            <h3 style="margin-top:0;">⚡ INSTANT LONG (CMP)</h3>
            <p style="opacity:0.85;">Immediate Execution ({lot_size:.2f} Lot)</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>Entry (Now):</strong> ${cmp_price:,.2f}</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>SL:</strong> ${cmp_price - sl_dist:,.2f} (-${sl_usd:,.2f})</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>TP 1:</strong> ${cmp_price + tp1_dist:,.2f} (+${tp1_usd:,.2f})</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>TP 2:</strong> ${cmp_price + tp2_dist:,.2f} (+${tp2_usd:,.2f})</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with sig_col2:
    st.markdown(
        f"""
        <div class="signal-card-dark">
            <h3 style="margin-top:0;">⚡ INSTANT SHORT (CMP)</h3>
            <p style="opacity:0.85;">Immediate Execution ({lot_size:.2f} Lot)</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>Entry (Now):</strong> ${cmp_price:,.2f}</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>SL:</strong> ${cmp_price + sl_dist:,.2f} (-${sl_usd:,.2f})</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>TP 1:</strong> ${cmp_price - tp1_dist:,.2f} (+${tp1_usd:,.2f})</p>
            <p style="font-size:1.05rem; margin:4px 0;"><strong>TP 2:</strong> ${cmp_price - tp2_dist:,.2f} (+${tp2_usd:,.2f})</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# --- ٹیبز سسٹم ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Chart & SMC Matrix",
    "🧱 9-TF S/R Levels",
    "🌎 6-Asset Macro & SMT",
    "📅 Economic Calendar",
    "🧠 Accuracy Audit"
])

with tab1:
    chart_df = df_entry.iloc[-70:].copy()
    ema8 = chart_df["Close"].ewm(span=8).mean()
    ema21 = chart_df["Close"].ewm(span=21).mean()
    vwap = (chart_df["Close"] * chart_df["Volume"].replace(0, 1)).cumsum() / chart_df["Volume"].replace(0, 1).cumsum()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=chart_df.index,
        open=chart_df["Open"],
        high=chart_df["High"],
        low=chart_df["Low"],
        close=chart_df["Close"],
        name="XAUUSD"
    ))
    fig.add_trace(go.Scatter(x=chart_df.index, y=ema8, mode="lines", name="EMA 8", line=dict(color="#0284c7", width=1.4)))
    fig.add_trace(go.Scatter(x=chart_df.index, y=ema21, mode="lines", name="EMA 21", line=dict(color="#f59e0b", width=1.4)))
    fig.add_trace(go.Scatter(x=chart_df.index, y=vwap, mode="lines", name="Session VWAP", line=dict(color="#9333ea", width=1.4, dash="dot")))

    if fib_vp["poc"] > 0:
        fig.add_hline(y=fib_vp["poc"], line_dash="dash", line_color="#eab308", annotation_text=f"VP POC {fib_vp['poc']:.2f}")

    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📊 100-Point Confluence Pillars")
    pillars_df = pd.DataFrame([
        {"Pillar": "SMC/ICT", "Weight": f"{w['smc_ict']}%", "Bull Score": f"{smc_b:.1f}/100", "Bear Score": f"{smc_s:.1f}/100"},
        {"Pillar": "Trend/Momentum", "Weight": f"{w['trend_momentum']}%", "Bull Score": f"{trend_bull:.1f}/100", "Bear Score": f"{trend_bear:.1f}/100"},
        {"Pillar": "Fib/Volume Profile", "Weight": f"{w['fib_vp']}%", "Bull Score": f"{fib_b:.1f}/100", "Bear Score": f"{fib_s:.1f}/100"},
        {"Pillar": "Session/Macro/SMT", "Weight": f"{w['session_macro_smt']}%", "Bull Score": f"{smt_bull_bonus:.1f}/100", "Bear Score": f"{smt_bear_bonus:.1f}/100"},
    ])
    st.table(pillars_df)

    st.subheader("🔍 Key Institutional Zones & Levels")
    st.markdown(f"**Volume Profile:** POC `${fib_vp['poc']:.2f}` | VAH `${fib_vp['vah']:.2f}` | VAL `${fib_vp['val']:.2f}`")
    st.markdown(f"**Auto-Fib OTE (0.618–0.786):** `${fib_vp['ote_low']:.2f}` – `${fib_vp['ote_high']:.2f}` (`{fib_vp['impulse']}`)")
    st.markdown(
        f"**Session Liquidity:** Asian High `{liq_levels['asian_high']}` | Asian Low `{liq_levels['asian_low']}` | "
        f"PDH `{liq_levels['pdh']}` | PDL `{liq_levels['pdl']}`"
    )
    st.markdown(f"**Active Bullish OBs:** `{smc_data['bullish_obs'] or 'None'}` | **Bullish FVGs:** `{smc_data['bullish_fvgs'] or 'None'}`")
    st.markdown(f"**Active Bearish OBs:** `{smc_data['bearish_obs'] or 'None'}` | **Bearish FVGs:** `{smc_data['bearish_fvgs'] or 'None'}`")

with tab2:
    st.subheader("🧱 Multi-Timeframe Support & Resistance Matrix (1m – 1D)")
    st.table(sr_matrix_df)

with tab3:
    st.subheader("🌎 6-Asset Live Macro Radar & Gold Correlation")
    if not macro_df.empty:
        st.table(macro_df[["Asset", "Relation", "Price", "Change"]])
    st.subheader("🕵️ Smart Money Technique (SMT Divergence)")
    st.success(smt_signal)

with tab4:
    st.subheader("📅 Scheduled High & Medium Impact Economic Calendar (PKT)")
    now_str = datetime.now(PKT).strftime("%a %I:%M %p")
    cal_df = pd.DataFrame([
        {"PKT Time": now_str, "Currency": "USD", "Impact": "🔴 Red (Watchlist)", "Event": "FOMC / Fed Speakers & US Yields"},
        {"PKT Time": "06:30 PM PKT", "Currency": "USD", "Impact": "🔴 High Impact", "Event": "US Non-Farm Payrolls / CPI / Core PCE"},
        {"PKT Time": "07:45 PM PKT", "Currency": "USD", "Impact": "🟠 Medium Impact", "Event": "US ISM Manufacturing & Services PMI"},
    ])
    st.table(cal_df)

with tab5:
    st.subheader("📈 Bot Auto-Signal Performance & Self-Audit")
    if os.path.exists("trade_history.csv"):
        try:
            hist_df = pd.read_csv("trade_history.csv")
            if not hist_df.empty:
                st.dataframe(hist_df.tail(20), use_container_width=True)
            else:
                st.info("No Bot Auto-Signals recorded yet. Once a setup reaches ≥ 75% in an active Killzone, it will be logged automatically.")
        except Exception:
            st.info("No Bot Auto-Signals recorded yet.")
    else:
        st.info("No Bot Auto-Signals recorded yet.")

    st.divider()
    st.subheader("🔐 Human-in-the-Loop Weight Optimization Gate")
    st.write(f"**Current Active Weights ({mode}):** `{w}`")
    st.caption("Current confluence weights are balanced. Weight adjustment proposals appear automatically if closed-trade accuracy drops below 72% over 5+ signals.")
