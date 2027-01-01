import base64
import io
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from config import (
    AUTO_REFRESH_SECONDS,
    BREAKING_SHOCK_KEYWORDS,
    DEFAULT_LOT_SIZES,
    DEFAULT_WEIGHTS,
    GITHUB_HISTORY_PATH,
    GITHUB_WEIGHTS_PATH,
    HIGH_IMPACT_KEYWORDS,
    NEWS_SHIELD_MINUTES,
    PKT,
)
from data_feed import fetch_all_9_timeframes, fetch_macro_and_smt_data
from smc_fib import compute_9tf_sr_levels
from strategy_engine import (
    diagnose_loss_reason,
    evaluate_full_strategy,
    generate_weight_recommendation,
)

# ==============================================================================
# 1. PAGE CONFIG & MOBILE/DESKTOP RESPONSIVE STYLING
# ==============================================================================
st.set_page_config(
    page_title="XAUUSD Quant Bot | Exness Pro",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1400px; }
    .metric-card {
        background: #11161f; border: 1px solid #263042; border-radius: 12px;
        padding: 14px 16px; margin-bottom: 10px;
    }
    .signal-long {
        background: linear-gradient(135deg, #0d2818 0%, #111c24 100%);
        border: 1.5px solid #22c55e; border-radius: 12px; padding: 16px;
    }
    .signal-short {
        background: linear-gradient(135deg, #2d0f14 0%, #111c24 100%);
        border: 1.5px solid #ef4444; border-radius: 12px; padding: 16px;
    }
    .signal-wait {
        background: #131923; border: 1.5px solid #3b475e;
        border-radius: 12px; padding: 16px;
    }
    .shock-banner {
        background: #2b1111; border-left: 5px solid #ef4444;
        border-radius: 8px; padding: 12px 16px; margin-bottom: 12px;
    }
    .pill-bull { color: #22c55e; font-weight: 700; }
    .pill-bear { color: #ef4444; font-weight: 700; }
    .pill-neut { color: #eab308; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. GITHUB REST API STORAGE (trade_history.csv & bot_weights.json)
# ==============================================================================
def _get_github_config() -> Optional[dict]:
    """Read optional GitHub credentials from Streamlit Secrets."""
    try:
        token = st.secrets.get("GITHUB_TOKEN", "")
        repo = st.secrets.get("GITHUB_REPO", "")  # Format: "username/repo"
        branch = st.secrets.get("GITHUB_BRANCH", "main")
        if token and repo:
            return {"token": token, "repo": repo, "branch": branch}
    except Exception:
        pass
    return None


def github_read_file(path: str) -> Tuple[Optional[str], Optional[str]]:
    """Fetch file text and SHA from GitHub repository via REST API."""
    cfg = _get_github_config()
    if not cfg:
        return None, None

    url = f"https://github.com{cfg['repo']}/contents/{path}?ref={cfg['branch']}"
    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            content = base64.b64decode(data["content"]).decode("utf-8")
            return content, data.get("sha")
    except Exception:
        pass
    return None, None


def github_write_file(path: str, content_str: str, message: str, sha: Optional[str] = None) -> bool:
    """Create or update a file in GitHub repository via REST API."""
    cfg = _get_github_config()
    if not cfg:
        return False

    url = f"https://github.com{cfg['repo']}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
    }
    encoded = base64.b64encode(content_str.encode("utf-8")).decode("utf-8")
    payload = {
        "message": message,
        "content": encoded,
        "branch": cfg["branch"],
    }
    if sha:
        payload["sha"] = sha

    try:
        resp = requests.put(url, headers=headers, json=payload, timeout=8)
        return resp.status_code in [200, 201]
    except Exception:
        return False


def load_bot_weights() -> dict:
    """Load approved custom weights from GitHub bot_weights.json or fallback to defaults."""
    if "weights_cache" in st.session_state:
        return st.session_state["weights_cache"]

    raw_json, _ = github_read_file(GITHUB_WEIGHTS_PATH)
    if raw_json:
        try:
            loaded = json.loads(raw_json)
            if "Scalping" in loaded and "Intraday" in loaded:
                st.session_state["weights_cache"] = loaded
                return loaded
        except Exception:
            pass

    st.session_state["weights_cache"] = DEFAULT_WEIGHTS.copy()
    return st.session_state["weights_cache"]


def save_bot_weights(new_weights: dict) -> bool:
    """Save user-approved weights to GitHub bot_weights.json."""
    st.session_state["weights_cache"] = new_weights
    _, sha = github_read_file(GITHUB_WEIGHTS_PATH)
    content = json.dumps(new_weights, indent=2)
    return github_write_file(
        GITHUB_WEIGHTS_PATH, content, "Approve & apply updated confluence weights", sha=sha
    )


HISTORY_COLS = [
    "signal_id",
    "timestamp_pkt",
    "mode",
    "direction",
    "probability",
    "entry",
    "sl",
    "tp1",
    "tp2",
    "session",
    "status",
    "notes",
]


def load_trade_history() -> Tuple[pd.DataFrame, Optional[str]]:
    """Load Bot Auto-Signal history from GitHub CSV (or local session fallback)."""
    raw_csv, sha = github_read_file(GITHUB_HISTORY_PATH)
    if raw_csv:
        try:
            df = pd.read_csv(io.StringIO(raw_csv))
            for col in HISTORY_COLS:
                if col not in df.columns:
                    df[col] = ""
            return df[HISTORY_COLS], sha
        except Exception:
            pass

    if "local_history" not in st.session_state:
        st.session_state["local_history"] = pd.DataFrame(columns=HISTORY_COLS)
    return st.session_state["local_history"], None


def sync_and_audit_history(
    auto_sig: dict, session_name: str, recent_m5_df: pd.DataFrame
) -> pd.DataFrame:
    """
    1. Automatically log new A+ Bot Auto-Signals (avoiding duplicate entries within 30 mins).
    2. Audit OPEN signals against subsequent closed candles to mark TP1_HIT, TP2_HIT, or SL_HIT.
    """
    hist_df, sha = load_trade_history()
    changed = False

    # Audit existing OPEN signals using M5 candle highs/lows after signal timestamp
    if not hist_df.empty and recent_m5_df is not None and not recent_m5_df.empty:
        for idx, row in hist_df.iterrows():
            if row["status"] != "OPEN":
                continue
            try:
                sig_dt = PKT.localize(
                    datetime.strptime(str(row["timestamp_pkt"]).replace(" PKT", ""), "%Y-%m-%d %H:%M:%S")
                )
                after_df = recent_m5_df[recent_m5_df.index >= sig_dt]
                if after_df.empty:
                    continue

                direction = row["direction"]
                sl = float(row["sl"])
                tp1 = float(row["tp1"])
                tp2 = float(row["tp2"])

                if direction == "LONG":
                    if float(after_df["low"].min()) <= sl:
                        hist_df.at[idx, "status"] = "SL_HIT"
                        changed = True
                    elif float(after_df["high"].max()) >= tp2:
                        hist_df.at[idx, "status"] = "TP2_HIT"
                        changed = True
                    elif float(after_df["high"].max()) >= tp1:
                        hist_df.at[idx, "status"] = "TP1_HIT"
                        changed = True
                elif direction == "SHORT":
                    if float(after_df["high"].max()) >= sl:
                        hist_df.at[idx, "status"] = "SL_HIT"
                        changed = True
                    elif float(after_df["low"].min()) <= tp2:
                        hist_df.at[idx, "status"] = "TP2_HIT"
                        changed = True
                    elif float(after_df["low"].min()) <= tp1:
                        hist_df.at[idx, "status"] = "TP1_HIT"
                        changed = True
            except Exception:
                continue

    # Record new active Bot Auto-Signal if not already logged recently
    if auto_sig.get("active"):
        now_pkt = datetime.now(PKT)
        sig_id = f"{auto_sig['mode'][:3].upper()}-{auto_sig['direction']}-{now_pkt.strftime('%Y%m%d-%H')}"
        already_logged = (
            not hist_df.empty and (hist_df["signal_id"] == sig_id).any()
        )
        if not already_logged:
            new_row = pd.DataFrame(
                [
                    {
                        "signal_id": sig_id,
                        "timestamp_pkt": auto_sig["timestamp_pkt"],
                        "mode": auto_sig["mode"],
                        "direction": auto_sig["direction"],
                        "probability": auto_sig["probability"],
                        "entry": auto_sig["entry"],
                        "sl": auto_sig["sl"],
                        "tp1": auto_sig["tp1"],
                        "tp2": auto_sig["tp2"],
                        "session": session_name,
                        "status": "OPEN",
                        "notes": " | ".join(auto_sig.get("reasons", [])),
                    }
                ]
            )
            hist_df = pd.concat([hist_df, new_row], ignore_index=True)
            changed = True

    if changed:
        st.session_state["local_history"] = hist_df
        csv_text = hist_df.to_csv(index=False)
        github_write_file(
            GITHUB_HISTORY_PATH, csv_text, "Auto-sync XAUUSD signal log & TP/SL audit", sha=sha
        )

    return hist_df


# ==============================================================================
# 3. DUAL NEWS SYSTEM (BREAKING SHOCK ALERTS + SCHEDULED ECONOMIC CALENDAR)
# ==============================================================================
@st.cache_data(ttl=120, show_spinner=False)
def fetch_breaking_shock_news(live_atr: float) -> List[dict]:
    """
    Section 1: Fetch real-time geopolitical / macro shock headlines
    and compute dynamic ATR-scaled Gold move estimates ($10 to $150+).
    """
    alerts: List[dict] = []
    rss_urls = [
        "https://yahoo.com",
        "https://cnbc.com",
    ]

    bull_words = ["war", "missile", "airstrike", "attack", "crisis", "emergency cut", "rate cut", "collapse", "sanctions", "oil shock", "invasion"]
    bear_words = ["rate hike", "hawkish", "ceasefire", "peace deal", "strong payrolls", "hot inflation"]

    seen_titles = set()
    for url in rss_urls:
        try:
            resp = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:20]:
                title = (item.findtext("title") or "").strip()
                if not title or title in seen_titles:
                    continue
                t_low = title.lower()
                if any(k in t_low for k in BREAKING_SHOCK_KEYWORDS):
                    seen_titles.add(title)
                    if any(b in t_low for b in bull_words):
                        bias = "Bullish (+)"
                    elif any(s in t_low for s in bear_words):
                        bias = "Bearish (-)"
                    else:
                        bias = "High Volatility (±)"

                    # Dynamic ATR-based shock projection (not capped at $10-$20)
                    est_low = max(12, int(round(live_atr * 4.5)))
                    est_high = max(45, int(round(live_atr * 18.0)))
                    alerts.append(
                        {
                            "headline": title,
                            "impact_bias": bias,
                            "dynamic_range": f"${est_low} – ${est_high}+",
                        }
                    )
        except Exception:
            continue

    return alerts[:5]


@st.cache_data(ttl=300, show_spinner=False)
def fetch_scheduled_calendar(live_atr: float) -> Tuple[pd.DataFrame, bool, str]:
    """
    Section 2: Fetch scheduled USD / Global high-impact economic calendar events
    converted to PKT (Asia/Karachi) and check if News Shield should pause auto-signals.
    """
    events: List[dict] = []
    shield_active = False
    shield_reason = ""
    now_pkt = datetime.now(PKT)

    # Dynamic ATR-calibrated event impact scale
    high_move = f"${max(15, int(round(live_atr * 5)))} – ${max(60, int(round(live_atr * 22)))}+"
    med_move = f"${max(8, int(round(live_atr * 2.5)))} – ${max(25, int(round(live_atr * 9)))}"

    try:
        resp = requests.get(
            "https://faireconomy.media",
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        if resp.status_code == 200:
            data = resp.json()
            for ev in data:
                country = str(ev.get("country", "")).upper()
                impact = str(ev.get("impact", "")).capitalize()
                title = str(ev.get("title", "")).strip()
                date_str = str(ev.get("date", ""))

                if country not in ["USD", "EUR", "GBP", "JPY", "CNY"]:
                    continue
                if impact not in ["High", "Medium"]:
                    continue

                try:
                    ev_dt = datetime.fromisoformat(date_str).astimezone(PKT)
                except Exception:
                    continue

                # Only show today & upcoming 48 hours
                if ev_dt.date() < now_pkt.date() or ev_dt > now_pkt + timedelta(days=2):
                    continue

                is_usd_high = country == "USD" and (
                    impact == "High" or any(k.lower() in title.lower() for k in HIGH_IMPACT_KEYWORDS)
                )

                # News Shield check: within +/- NEWS_SHIELD_MINUTES of a Red USD event
                mins_diff = abs((ev_dt - now_pkt).total_seconds()) / 60.0
                if is_usd_high and mins_diff <= NEWS_SHIELD_MINUTES:
                    shield_active = True
                    shield_reason = f"{title} ({ev_dt.strftime('%I:%M %p PKT')})"

                badge = "🔴 Red (High)" if is_usd_high else ("🟠 Orange (Medium)" if impact == "High" else "🟡 Yellow (Moderate)")
                est_move = high_move if is_usd_high else med_move

                events.append(
                    {
                        "PKT Time": ev_dt.strftime("%a %I:%M %p"),
                        "Currency": country,
                        "Impact": badge,
                        "Event": title,
                        "Forecast": ev.get("forecast") or "-",
                        "Previous": ev.get("previous") or "-",
                        "Dynamic Gold Move": est_move,
                        "Gold Direction Rule": "Actual < Forecast = Bullish (+) | Actual > Forecast = Bearish (-)"
                        if country == "USD"
                        else "Indirect USD/DXY Volatility",
                    }
                )
    except Exception:
        pass

    if not events:
        events.append(
            {
                "PKT Time": now_pkt.strftime("%a %I:%M %p"),
                "Currency": "USD",
                "Impact": "🔴 Red (Watchlist)",
                "Event": "FOMC / Powell / CPI / Core PCE / NFP / GDP / ISM PMI / Jobless Claims",
                "Forecast": "-",
                "Previous": "-",
                "Dynamic Gold Move": high_move,
                "Gold Direction Rule": "Cooler US Data / Dovish Fed = Gold Bullish (+) | Hot Data = Bearish (-)",
            }
        )

    return pd.DataFrame(events), shield_active, shield_reason


# ==============================================================================
# 4. INTERACTIVE PLOTLY CHART (CANDLES + EMA RIBBON + VWAP + OB/FVG + LEVELS)
# ==============================================================================
def build_quant_chart(df: pd.DataFrame, res: dict) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="XAUUSD",
            increasing_line_color="#22c55e",
            decreasing_line_color="#ef4444",
        )
    )

    # EMA 8, 21 & Session VWAP
    if "ema_8" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["ema_8"], name="EMA 8", line=dict(color="#38bdf8", width=1.2)))
    if "ema_21" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["ema_21"], name="EMA 21", line=dict(color="#f59e0b", width=1.4)))
    if "session_vwap" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["session_vwap"],
                name="Session VWAP",
                line=dict(color="#c084fc", width=1.6, dash="dot"),
            )
        )

    # Plot Volume Profile POC & Session High/Low
    vp = res["ltf_smc"].get("vp", {})
    if vp.get("poc", 0) > 0:
        fig.add_hline(y=vp["poc"], line_dash="dash", line_color="#eab308", annotation_text=f"VP POC {vp['poc']:.2f}")

    sess_lvls = res["ltf_smc"].get("session_levels", {})
    if sess_lvls.get("asian_high"):
        fig.add_hline(y=sess_lvls["asian_high"], line_dash="dot", line_color="#64748b", annotation_text="Asian High")
    if sess_lvls.get("asian_low"):
        fig.add_hline(y=sess_lvls["asian_low"], line_dash="dot", line_color="#64748b", annotation_text="Asian Low")

    # Plot Active Bot Auto-Signal Entry / SL / TP1 / TP2
    auto_sig = res["auto_signal"]
    if auto_sig.get("active"):
        fig.add_hline(y=auto_sig["entry"], line_color="#38bdf8", line_width=1.5, annotation_text=f"ENTRY {auto_sig['entry']:.2f}")
        fig.add_hline(y=auto_sig["sl"], line_color="#ef4444", line_width=1.5, annotation_text=f"SL {auto_sig['sl']:.2f}")
        fig.add_hline(y=auto_sig["tp1"], line_color="#22c55e", line_width=1.5, annotation_text=f"TP1 {auto_sig['tp1']:.2f}")
        fig.add_hline(y=auto_sig["tp2"], line_color="#10b981", line_width=1.5, annotation_text=f"TP2 {auto_sig['tp2']:.2f}")

    fig.update_layout(
        template="plotly_dark",
        height=470,
        margin=dict(l=10, r=15, t=25, b=15),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


# ==============================================================================
# 5. MAIN DASHBOARD APPLICATION
# ==============================================================================
def main():
    # Sidebar Settings
    with st.sidebar:
        st.header("⚙️ Bot Controls")
        mode = st.radio("Trading Mode", ["Scalping", "Intraday"], index=0)
        st.caption("Scalping: M15 Bias + M5 Entry | Intraday: H1 Bias + M15 Entry")

        lot_size = st.selectbox("Exness Lot Size", DEFAULT_LOT_SIZES, index=2)
        manual_offset = st.number_input(
            "Exness Price Offset ($)",
            min_value=-50.0,
            max_value=50.0,
            value=0.0,
            step=0.10,
            help="Adjust if fallback feed differs slightly from your Exness terminal.",
        )
        if st.button("🔄 Force Refresh Live Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        auto_refresh = st.toggle(
            f"⚡ Live Auto-Refresh ({AUTO_REFRESH_SECONDS}s)",
            value=True,
            help="12s is the fastest safe interval to prevent Exness/Yahoo IP rate-limits.",
        )

    # Load Weights & Fetch Multi-Timeframe + Macro Data
    weights = load_bot_weights()
    with st.spinner("Fetching Exness XAUUSD & 6-Asset Macro Data..."):
        data_map, feed_source = fetch_all_9_timeframes(manual_offset=manual_offset)
        macro_data = fetch_macro_and_smt_data()

    # Preliminary ATR from 5m/15m for News ATR scaling
    ref_df = data_map.get("5m", pd.DataFrame())
    approx_atr = float((ref_df["high"] - ref_df["low"]).tail(14).mean()) if not ref_df.empty else 2.5

    # Fetch Dual News Systems
    shock_alerts = fetch_breaking_shock_news(approx_atr)
    cal_df, shield_active, shield_reason = fetch_scheduled_calendar(approx_atr)

    # Run Master 100-Point Confluence & Dual Signal Engine
    res = evaluate_full_strategy(
        data_map=data_map,
        macro_data=macro_data,
        mode=mode,
        lot_size=lot_size,
        weights_override=weights,
        news_shield_active=shield_active,
        news_shield_reason=shield_reason,
    )

    if "error" in res:
        st.error(res["error"])
        return

    # Sync & Audit GitHub Trade History
    hist_df = sync_and_audit_history(
        res["auto_signal"], res["session_info"]["session_name"], data_map.get("5m", pd.DataFrame())
    )

    # --------------------------------------------------------------------------
    # TOP HEADER: LIVE PRICE, PKT CLOCK & PROBABILITY GAUGE
    # --------------------------------------------------------------------------
    now_pkt_str = datetime.now(PKT).strftime("%I:%M:%S %p PKT")
    h1, h2, h3, h4 = st.columns([1.4, 1.3, 1.3, 1.4])
    with h1:
        st.metric("🥇 XAUUSD Live (Exness)", f"${res['live_price']:,.2f}", f"ATR(14): ${res['ltf_ind']['atr']:.2f}")
    with h2:
        st.metric("🟢 Long Probability", f"{res['long_prob']}%", f"Mode: {mode} ({res['htf_name']}→{res['ltf_name']})")
    with h3:
        st.metric("🔴 Short Probability", f"{res['short_prob']}%", f"Lot: {lot_size:.2f} (${lot_size*100:.0f}/$1)")
    with h4:
        st.metric("🇵🇰 PKT Session", now_pkt_str, res["session_info"]["session_name"])

    refresh_badge = f"⚡ Auto-Refresh: ON ({AUTO_REFRESH_SECONDS}s)" if auto_refresh else "⏸️ Auto-Refresh: PAUSED"
    st.caption(f"📡 Data Feed: **{feed_source}** | {refresh_badge} | {res['session_info']['note']}")

    # --------------------------------------------------------------------------
    # SECTION 1 (TOP): 🚨 BREAKING NEWS & SHOCK ALERTS (NUMBERED + DYNAMIC ATR)
    # --------------------------------------------------------------------------
    if shock_alerts:
        lines = []
        for idx, item in enumerate(shock_alerts, start=1):
            lines.append(
                f"**{idx}.** {item['headline']} — **{item['impact_bias']}** | Est. Move: **{item['dynamic_range']}**"
            )
        st.markdown(
            f"""
            <div class="shock-banner">
                <strong>🚨 BREAKING NEWS & MARKET SHOCK ALERTS (Dynamic ATR Impact)</strong><br/>
                {"<br/>".join(lines)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # DUAL SIGNAL SYSTEM (BOT AUTO-SIGNAL + INSTANT CMP EXECUTION CARDS)
    # --------------------------------------------------------------------------
    st.subheader("🎯 Dual Signal System & Dollar ($) P&L Plan")
    col_auto, col_inst_l, col_inst_s = st.columns([1.35, 1.0, 1.0])

    # Card 1: Bot Auto-Signal (A+ >= 75%)
    auto_sig = res["auto_signal"]
    with col_auto:
        if auto_sig.get("active"):
            is_long = auto_sig["direction"] == "LONG"
            card_cls = "signal-long" if is_long else "signal-short"
            badge_txt = "🟢 BOT AUTO-SIGNAL: LONG" if is_long else "🔴 BOT AUTO-SIGNAL: SHORT"
            pnl = auto_sig["pnl"]
            reasons_html = "<br/>".join([f"• {r}" for r in auto_sig["reasons"]])
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div style="font-size:1.1rem;font-weight:800;">{badge_txt} ({auto_sig['probability']}%)</div>
                    <div style="font-size:0.85rem;opacity:0.85;">{auto_sig['entry_type']} | Locked: {auto_sig['timestamp_pkt']}</div>
                    <hr style="margin:8px 0;border-color:#2d3748;"/>
                    <div><b>Entry:</b> ${auto_sig['entry']:,.2f}</div>
                    <div><b>Stop Loss:</b> ${auto_sig['sl']:,.2f} (<span class="pill-bear">-${abs(pnl['sl_usd']):,.2f}</span> / {pnl['sl_points']} pts)</div>
                    <div><b>TP 1:</b> ${auto_sig['tp1']:,.2f} (<span class="pill-bull">+${pnl['tp1_usd']:,.2f}</span> / {pnl['tp1_points']} pts)</div>
                    <div><b>TP 2:</b> ${auto_sig['tp2']:,.2f} (<span class="pill-bull">+${pnl['tp2_usd']:,.2f}</span> / {pnl['tp2_points']} pts)</div>
                    <hr style="margin:8px 0;border-color:#2d3748;"/>
                    <div style="font-size:0.82rem;"><b>Confluence Triggers:</b><br/>{reasons_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="signal-wait">
                    <div style="font-size:1.05rem;font-weight:700;">⏳ BOT AUTO-SIGNAL: STANDBY</div>
                    <p style="margin-top:8px;">{auto_sig.get('status_msg', 'Waiting for A+ confluence >= 75%')}</p>
                    <div style="font-size:0.85rem;opacity:0.8;">
                        • Structure ({res['ltf_name']}): <b>{res['ltf_smc']['structure']}</b><br/>
                        • Alligator: <b>{res['ltf_ind']['alligator_state']}</b> | Ichimoku: <b>{res['ltf_ind']['ichimoku_state']}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Card 2: Instant Execution LONG (From CMP)
    inst_l = res["instant_setups"]["LONG"]
    lp = inst_l["pnl"]
    with col_inst_l:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-weight:800;color:#22c55e;">⚡ INSTANT LONG (CMP)</div>
                <div style="font-size:0.8rem;opacity:0.75;">Immediate Market Execution ({lot_size:.2f} Lot)</div>
                <hr style="margin:8px 0;border-color:#263042;"/>
                <div><b>Entry (Now):</b> ${inst_l['entry']:,.2f}</div>
                <div><b>SL:</b> ${inst_l['sl']:,.2f} (<span class="pill-bear">-${abs(lp['sl_usd']):,.2f}</span>)</div>
                <div><b>TP 1:</b> ${inst_l['tp1']:,.2f} (<span class="pill-bull">+${lp['tp1_usd']:,.2f}</span>)</div>
                <div><b>TP 2:</b> ${inst_l['tp2']:,.2f} (<span class="pill-bull">+${lp['tp2_usd']:,.2f}</span>)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Card 3: Instant Execution SHORT (From CMP)
    inst_s = res["instant_setups"]["SHORT"]
    sp = inst_s["pnl"]
    with col_inst_s:
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="font-weight:800;color:#ef4444;">⚡ INSTANT SHORT (CMP)</div>
                <div style="font-size:0.8rem;opacity:0.75;">Immediate Market Execution ({lot_size:.2f} Lot)</div>
                <hr style="margin:8px 0;border-color:#263042;"/>
                <div><b>Entry (Now):</b> ${inst_s['entry']:,.2f}</div>
                <div><b>SL:</b> ${inst_s['sl']:,.2f} (<span class="pill-bear">-${abs(sp['sl_usd']):,.2f}</span>)</div>
                <div><b>TP 1:</b> ${inst_s['tp1']:,.2f} (<span class="pill-bull">+${sp['tp1_usd']:,.2f}</span>)</div>
                <div><b>TP 2:</b> ${inst_s['tp2']:,.2f} (<span class="pill-bull">+${sp['tp2_usd']:,.2f}</span>)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # NAVIGATION TABS
    # --------------------------------------------------------------------------
    tab_chart, tab_sr, tab_macro, tab_cal, tab_audit = st.tabs(
        [
            "📈 Chart & SMC/Indicator Matrix",
            "🧱 9-Timeframe S/R Levels",
            "🌍 6-Asset Macro & SMT Radar",
            "📅 Scheduled Economic Calendar",
            "🧠 Accuracy Audit & Weight Gate",
        ]
    )

    # TAB 1: Chart & 100-Point Pillar Breakdown
    with tab_chart:
        st.plotly_chart(build_quant_chart(res["ltf_chart_df"], res), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 📊 100-Point Confluence Pillars")
            pillar_rows = []
            active_w = weights[mode]
            w_map = {
                "SMC/ICT": active_w["smc_ict"],
                "Trend/Momentum": active_w["trend_momentum"],
                "Fib/Volume Profile": active_w["fib_vp"],
                "Session/Macro/SMT": active_w["session_macro_smt"],
            }
            for p_name, (b_s, s_s) in res["pillar_scores"].items():
                pillar_rows.append(
                    {
                        "Pillar": p_name,
                        "Weight": f"{w_map[p_name]}%",
                        "Bull Score": f"{b_s}/100",
                        "Bear Score": f"{s_s}/100",
                    }
                )
            st.dataframe(pd.DataFrame(pillar_rows), use_container_width=True, hide_index=True)

        with c2:
            st.markdown("#### 🔍 Key Institutional Zones & Levels")
            vp = res["ltf_smc"]["vp"]
            fib = res["ltf_smc"].get("fib", {})
            ote = fib.get("ote_zone", (0, 0))
            sess = res["ltf_smc"]["session_levels"]
            zones = res["ltf_smc"]["zones"]

            st.write(f"**Volume Profile:** POC `${vp['poc']:.2f}` | VAH `${vp['vah']:.2f}` | VAL `${vp['val']:.2f}`")
            if ote != (0, 0):
                st.write(f"**Auto-Fib OTE (0.618–0.786):** `${ote[0]:.2f}` – `${ote[1]:.2f}` ({fib.get('direction', '')})")
            st.write(
                f"**Session Liquidity:** Asian High `{sess.get('asian_high')}` | Asian Low `{sess.get('asian_low')}` | PDH `{sess.get('pdh')}` | PDL `{sess.get('pdl')}`"
            )
            st.write(f"**Active Bullish OBs:** {zones['bull_obs'] or 'None'} | **Bullish FVGs:** {zones['bull_fvgs'] or 'None'}")
            st.write(f"**Active Bearish OBs:** {zones['bear_obs'] or 'None'} | **Bearish FVGs:** {zones['bear_fvgs'] or 'None'}")

    # TAB 2: 9-Timeframe Support & Resistance Levels
    with tab_sr:
        st.markdown("#### 🧱 Multi-Timeframe Support & Resistance Matrix (1m to 1D)")
        st.caption("Calculated strictly from closed candles across 1m, 2m, 3m, 5m, 15m, 30m, 1h, 4h, and 1D.")
        sr_table = compute_9tf_sr_levels(data_map, res["live_price"])
        st.dataframe(sr_table, use_container_width=True, hide_index=True)

    # TAB 3: 6-Asset Macro Radar & SMT Divergence
    with tab_macro:
        st.markdown("#### 🌍 6-Asset Live Macro Radar & Gold Correlation")
        radar_rows = res["macro_info"].get("radar_rows", [])
        if radar_rows:
            st.dataframe(pd.DataFrame(radar_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Macro quotes temporarily refreshing...")

        st.markdown("#### 🕵️ Smart Money Technique (SMT Divergence)")
        smt_notes = res["smt_info"].get("notes", [])
        if smt_notes:
            for n in smt_notes:
                st.success(f"⚡ {n}")
        else:
            st.write("No active Gold vs Silver (XAG/USD) or DXY SMT divergence detected on current swing.")

    # TAB 4: Scheduled Economic Calendar
    with tab_cal:
        st.markdown("#### 📅 Scheduled High & Medium Impact Economic Calendar (PKT)")
        if shield_active:
            st.warning(f"🛡️ **News Shield Active:** Auto-Signals paused due to imminent {shield_reason}.")
        st.dataframe(cal_df, use_container_width=True, hide_index=True)

    # TAB 5: Automated Accuracy Audit & Human-in-the-Loop Weight Permission Gate
    with tab_audit:
        st.markdown("#### 📈 Bot Auto-Signal Performance & Self-Audit")
        if hist_df.empty:
            st.info("No Bot Auto-Signals recorded yet. Once a setup reaches ≥ 75% in an active Killzone, it will be logged automatically.")
        else:
            today_str = datetime.now(PKT).strftime("%Y-%m-%d")
            closed_all = hist_df[hist_df["status"].isin(["TP1_HIT", "TP2_HIT", "SL_HIT"])]
            wins_all = closed_all[closed_all["status"].isin(["TP1_HIT", "TP2_HIT"])]
            overall_acc = (len(wins_all) / len(closed_all) * 100.0) if len(closed_all) > 0 else 0.0

            today_closed = closed_all[closed_all["timestamp_pkt"].astype(str).str.startswith(today_str)]
            today_wins = today_closed[today_closed["status"].isin(["TP1_HIT", "TP2_HIT"])]
            today_acc = (len(today_wins) / len(today_closed) * 100.0) if len(today_closed) > 0 else 0.0

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Overall Accuracy", f"{overall_acc:.1f}%", f"{len(wins_all)}/{len(closed_all)} Closed")
            a2.metric("Today's Accuracy", f"{today_acc:.1f}%", f"{len(today_wins)}/{len(today_closed)} Today")
            a3.metric("Open Signals", int((hist_df["status"] == "OPEN").sum()))
            a4.metric("Total Logged", len(hist_df))

            # Loss Diagnosis Section
            losses_df = hist_df[hist_df["status"] == "SL_HIT"].copy()
            if not losses_df.empty:
                st.markdown("##### 🩺 Failed Signal Diagnosis (اسبابِ نقصان)")
                for _, l_row in losses_df.tail(5).iterrows():
                    reason_ur = diagnose_loss_reason(l_row.to_dict())
                    st.error(
                        f"**{l_row['signal_id']}** ({l_row['timestamp_pkt']}) | Entry: {l_row['entry']} | SL: {l_row['sl']} → {reason_ur}"
                    )

            st.dataframe(hist_df.tail(25), use_container_width=True, hide_index=True)

        # Human-in-the-Loop Permission Gate for Weight Optimization
        st.divider()
        st.markdown("#### 🔐 Human-in-the-Loop Weight Optimization Gate")
        st.write(f"**Current Active Weights ({mode}):** `{weights[mode]}`")

        rec = generate_weight_recommendation(hist_df, weights, mode)
        if rec:
            st.warning(f"💡 **AI Weight Proposal:** {rec['rationale']}")
            st.json(rec["proposed_weights"])
            if st.button("✅ Approve & Apply New Weights", type="primary"):
                updated = weights.copy()
                updated[mode] = rec["proposed_weights"]
                ok = save_bot_weights(updated)
                if ok:
                    st.success("New weights approved and saved to GitHub `bot_weights.json`!")
                else:
                    st.success("New weights applied to active session! (Add `GITHUB_TOKEN` & `GITHUB_REPO` in Streamlit Secrets for permanent repo sync.)")
                st.rerun()
        else:
            st.caption("Current confluence weights are balanced. Weight adjustment proposals appear automatically if closed-trade accuracy drops below 72% over 5+ signals.")

    # Safe 12-second Auto-Refresh Loop
    if auto_refresh:
        time.sleep(AUTO_REFRESH_SECONDS)
        st.rerun()


if __name__ == "__main__":
    main()
