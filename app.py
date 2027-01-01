import json
import base64
import time
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET

import streamlit as st
import pandas as pd
import numpy as np
import requests
import pytz

from data_feed import get_xau_candles, get_macro_and_smt, PKT
from fib_elliott import analyze_fib_and_elliott
from smc_vp import compute_indicators, compute_volume_profile, detect_ict_smc_pa, evaluate_confluence
from ui_charts import render_live_ticker_banner, build_quant_chart

st.set_page_config(page_title="XAU/USD Quant Gold Bot v11", page_icon="🥇", layout="wide")

DEFAULT_WEIGHTS = {
    "trend": 22.0,
    "vwap_vp": 18.0,
    "ict_ob_fvg": 20.0,
    "liquidity_smt": 15.0,
    "momentum_pa": 13.0,
    "fib_elliott": 12.0,
}


# ==========================================
# GITHUB REST API DATABASE PERSISTENCE
# ==========================================
def _gh_config():
    tok = st.secrets.get("GITHUB_TOKEN", "")
    repo = st.secrets.get("GITHUB_REPO", "")
    branch = st.secrets.get("GITHUB_BRANCH", "main")
    return tok, repo, branch


def github_read_file(path):
    tok, repo, branch = _gh_config()
    if not tok or not repo:
        return None, None
    url = f"https://github.com{repo}/contents/{path}?ref={branch}"
    headers = {"Authorization": f"token {tok}", "Accept": "application/vnd.github.v3+json"}
    try:
        r = requests.get(url, headers=headers, timeout=5)
        if r.status_code == 200:
            js = r.json()
            raw = base64.b64decode(js["content"]).decode("utf-8")
            return raw, js["sha"]
    except Exception:
        pass
    return None, None


def github_write_file(path, content_str, message):
    tok, repo, branch = _gh_config()
    if not tok or not repo:
        return False, "GitHub Secrets (GITHUB_TOKEN / GITHUB_REPO) not configured."
    _, sha = github_read_file(path)
    url = f"https://github.com{repo}/contents/{path}"
    headers = {"Authorization": f"token {tok}", "Accept": "application/vnd.github.v3+json"}
    payload = {
        "message": message,
        "content": base64.b64encode(content_str.encode("utf-8")).decode("utf-8"),
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha
    try:
        r = requests.put(url, headers=headers, json=payload, timeout=6)
        if r.status_code in (200, 201):
            return True, "Synced to GitHub Database"
        return False, f"GitHub Error {r.status_code}: {r.text[:120]}"
    except Exception as e:
        return False, str(e)


def load_weights_db():
    if "bot_weights" not in st.session_state:
        raw, _ = github_read_file("bot_weights.json")
        if raw:
            try:
                loaded = json.loads(raw)
                st.session_state["bot_weights"] = {**DEFAULT_WEIGHTS, **loaded}
            except Exception:
                st.session_state["bot_weights"] = DEFAULT_WEIGHTS.copy()
        else:
            st.session_state["bot_weights"] = DEFAULT_WEIGHTS.copy()
    return st.session_state["bot_weights"]


def load_trades_db():
    if "trade_history" not in st.session_state:
        raw, _ = github_read_file("trade_history.csv")
        if raw and raw.strip():
            try:
                from io import StringIO
                st.session_state["trade_history"] = pd.read_csv(StringIO(raw))
            except Exception:
                st.session_state["trade_history"] = pd.DataFrame(
                    columns=["Timestamp_PKT", "TF", "Direction", "Score", "Entry", "SL", "TP1", "TP2", "Lot_Oz", "Outcome", "PnL_USD"]
                )
        else:
            st.session_state["trade_history"] = pd.DataFrame(
                columns=["Timestamp_PKT", "TF", "Direction", "Score", "Entry", "SL", "TP1", "TP2", "Lot_Oz", "Outcome", "PnL_USD"]
            )
    return st.session_state["trade_history"]


# ==========================================
# NEWS & FOREXFACTORY ±25m USD SHIELD
# ==========================================
@st.cache_data(ttl=300)
def fetch_gold_news_and_calendar():
    news_items = []
    try:
        r = requests.get(
            "https://google.com",
            timeout=5,
        )
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:10]:
                title = item.findtext("title", "")
                link = item.findtext("link", "")
                pub = item.findtext("pubDate", "")
                news_items.append({"title": title, "link": link, "pub": pub})
    except Exception:
        pass

    ff_events = []
    shield_active = False
    shield_msg = "Clear — No High-Impact USD Event Within ±25 Mins"
    now_pkt = datetime.now(PKT)

    try:
        r = requests.get("https://faireconomy.media", timeout=5)
        if r.status_code == 200:
            for ev in r.json():
                if ev.get("country") == "USD" and ev.get("impact") in ("High", "Medium"):
                    dt_str = ev.get("date", "")
                    try:
                        ev_dt = datetime.fromisoformat(dt_str).astimezone(PKT)
                        diff_min = (ev_dt - now_pkt).total_seconds() / 60.0
                        ff_events.append({
                            "Time (PKT)": ev_dt.strftime("%a %I:%M %p"),
                            "Impact": ev.get("impact"),
                            "Event": ev.get("title"),
                            "Forecast": ev.get("forecast", "-"),
                            "Previous": ev.get("previous", "-"),
                            "Mins Away": round(diff_min, 1),
                        })
                        if ev.get("impact") == "High" and abs(diff_min) <= 25:
                            shield_active = True
                            shield_msg = f"⚠️ USD NEWS SHIELD ACTIVE: {ev.get('title')} ({diff_min:+.0f}m)"
                    except Exception:
                        pass
    except Exception:
        pass

    return news_items, ff_events, shield_active, shield_msg


# ==========================================
# SESSION STATE & SIDEBAR CONTROLS
# ==========================================
if "manual_offset" not in st.session_state:
    st.session_state["manual_offset"] = 0.0
if "locked_signal" not in st.session_state:
    st.session_state["locked_signal"] = None
if "lock_expiry" not in st.session_state:
    st.session_state["lock_expiry"] = 0.0

weights = load_weights_db()
trades_df = load_trades_db()

with st.sidebar:
    st.header("⚙️ Gold Quant Controls (PKT)")
    tf = st.selectbox("Primary Timeframe", ["1m", "2m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"], index=3)
    lot_oz = st.number_input("Position Size (Troy Oz | 0.01 lot = 1 oz)", min_value=0.01, max_value=100.0, value=1.00, step=0.05)
    min_conf = st.slider("Anti-Repaint Lock Threshold (%)", 60, 95, 75, 1)
    lock_mins = st.slider("Signal Lock Duration (Mins)", 3, 45, 12, 1)

    st.divider()
    st.subheader("🎯 Exness / Broker Spot Sync")
    auto_cal = st.checkbox("Auto-Calibrate Institutional Spot", value=True)
    st.session_state["manual_offset"] = st.number_input(
        "Manual Price Offset ($)", value=float(st.session_state["manual_offset"]), step=0.10, format="%.2f"
    )
    ex_live = st.number_input("Exness Live Bid/Ask ($)", min_value=0.0, value=0.0, step=0.10, format="%.2f")
    if st.button("⚡ One-Click Exness Chart Sync", use_container_width=True):
        _, cur_lp, _, _ = get_xau_candles(tf=tf, limit=60, auto_calibrate=auto_cal, manual_offset=0.0)
        if ex_live > 1000 and cur_lp > 1000:
            st.session_state["manual_offset"] = round(ex_live - cur_lp, 2)
            st.cache_data.clear()
            st.rerun()

    st.divider()
    st.subheader("📊 Chart Overlays")
    vp_mode = st.radio("Volume Profile Mode", ["VRVP", "FRVP"], horizontal=True)
    toggles = {
        "ema": st.checkbox("EMA 8 / 21 / 50", value=True),
        "vwap": st.checkbox("Session VWAP", value=True),
        "ichimoku": st.checkbox("Ichimoku Cloud (Kumo)", value=True),
        "vp": st.checkbox("Volume Profile (POC/VAH/VAL)", value=True),
        "ict": st.checkbox("ICT OB / PDH / PDL", value=True),
        "fib": st.checkbox("Auto Fibonacci Levels", value=True),
        "ew": st.checkbox("Elliott Wave Overlay", value=True),
        "alligator": st.checkbox("Williams Alligator", value=False),
        "supertrend": st.checkbox("Supertrend (10, 3.0)", value=False),
    }


# ==========================================
# LIVE FRAGMENT ENGINE (1.5s REFRESH)
# ==========================================
@st.fragment(run_every=1.5)
def render_live_dashboard():
    now_pkt = datetime.now(PKT)
    pkt_str = now_pkt.strftime("%d %b %Y %I:%M:%S %p PKT")

    df, live_price, feed_label, eff_offset = get_xau_candles(
        tf=tf, limit=240, auto_calibrate=auto_cal, manual_offset=st.session_state["manual_offset"]
    )
    if df.empty:
        st.error("Unable to fetch XAU/USD feed. Retrying automatically...")
        return

    df = compute_indicators(df)
    vp = compute_volume_profile(df, mode=vp_mode)
    smc = detect_ict_smc_pa(df)
    fib_ew = analyze_fib_and_elliott(df)
    macro = get_macro_and_smt(df)
    news_items, ff_events, news_shield, shield_msg = fetch_gold_news_and_calendar()

    eval_res = evaluate_confluence(
        df=df,
        vp=vp,
        smc=smc,
        fib_ew=fib_ew,
        macro=macro,
        weights=weights,
        lot_oz=lot_oz,
        news_shield=news_shield,
    )

    # Top Responsive WebSocket Banner (height=112, zero clipping)
    render_live_ticker_banner(live_price, eff_offset, feed_label, pkt_str)

    if news_shield:
        st.warning(shield_msg)

    # Anti-Repaint Signal Lock Management
    now_ts = time.time()
    best = eval_res["best"]
    locked = st.session_state["locked_signal"]

    if locked and now_ts >= st.session_state["lock_expiry"]:
        st.session_state["locked_signal"] = None
        locked = None

    if locked is None and best["score"] >= min_conf and not news_shield:
        st.session_state["locked_signal"] = {**best, "locked_at": now_pkt.strftime("%I:%M:%S %p PKT"), "tf": tf}
        st.session_state["lock_expiry"] = now_ts + (lock_mins * 60)
        locked = st.session_state["locked_signal"]

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Live Trade & Chart",
        "📰 News & USD Shield",
        "🧭 9-TF Pivots & Macro",
        "🧠 AI Self-Audit & Database",
    ])

    # ------------------------------------------
    # TAB 1: LIVE TRADE & CHART
    # ------------------------------------------
    with tab1:
        if locked:
            rem_sec = max(0, int(st.session_state["lock_expiry"] - now_ts))
            mins, secs = divmod(rem_sec, 60)
            c1, c2 = st.columns([4, 1])
            with c1:
                st.success(
                    f"🔒 **ANTI-REPAINT LOCKED {locked['direction']} ({locked['score']}%)** | "
                    f"Entry: **${locked['entry']}** | SL: **${locked['sl']}** (-${locked['risk_usd']}) | "
                    f"Safe BE: **${locked['be']}** | TP1: **${locked['tp1']}** (+${locked['tp1_usd']}) | "
                    f"TP2: **${locked['tp2']}** (+${locked['tp2_usd']}) | Lock Remaining: **{mins}m {secs}s**"
                )
            with c2:
                if st.button("🔓 Unlock Signal", use_container_width=True):
                    st.session_state["locked_signal"] = None
                    st.rerun()
        else:
            st.info(
                f"⏳ **Scanning for ≥{min_conf}% Anti-Repaint Lock** — Current Top Bias: "
                f"**{best['direction']} ({best['score']}%)** | ATR(14): **${eval_res['atr']}** | "
                f"Elliott: **{fib_ew['wave_pattern']}**"
            )

        # Always-On Dual Execution Cards (Instant LONG & SHORT)
        col_l, col_s = st.columns(2)
        lg = eval_res["long"]
        sh = eval_res["short"]
        with col_l:
            st.markdown(f"#### 🟢 Instant LONG Setup — `{lg['score']}%` Confluence")
            st.write(
                f"**Entry:** `${lg['entry']}` | **SL:** `${lg['sl']}` (`-${lg['risk_usd']}`) | **Safe BE:** `${lg['be']}`\n\n"
                f"**TP1 (1:1.5):** `${lg['tp1']}` (`+${lg['tp1_usd']}`) | **TP2 (1:2.5):** `${lg['tp2']}` (`+${lg['tp2_usd']}`)\n\n"
                f"**Drivers:** {' • '.join(lg['reasons'][:3])}"
            )
        with col_s:
            st.markdown(f"#### 🔴 Instant SHORT Setup — `{sh['score']}%` Confluence")
            st.write(
                f"**Entry:** `${sh['entry']}` | **SL:** `${sh['sl']}` (`-${sh['risk_usd']}`) | **Safe BE:** `${sh['be']}`\n\n"
                f"**TP1 (1:1.5):** `${sh['tp1']}` (`+${sh['tp1_usd']}`) | **TP2 (1:2.5):** `${sh['tp2']}` (`+${sh['tp2_usd']}`)\n\n"
                f"**Drivers:** {' • '.join(sh['reasons'][:3])}"
            )

        fig = build_quant_chart(df, tf, vp, smc, fib_ew, active_trade=locked, toggles=toggles)
        st.plotly_chart(fig, use_container_width=True)

        # Quick Technical / ICT / Fib Snapshot Bar
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("VP POC / VAH / VAL", f"${vp['poc']}", f"H:{vp['vah']} L:{vp['val']}")
        m2.metric("ICT Structure / OTE", smc["structure"], smc["in_ote"])
        m3.metric("Fib Zone", fib_ew["fib_bias"], fib_ew["fib_zone"])
        m4.metric("Asian Range (05-13 PKT)", f"{smc['asian_high'] or '-'} / {smc['asian_low'] or '-'}", smc["asian_sweep"])

    # ------------------------------------------
    # TAB 2: NEWS & FOREXFACTORY USD SHIELD
    # ------------------------------------------
    with tab2:
        st.subheader("🛡️ ForexFactory High/Medium Impact USD Calendar (±25m Shield)")
        st.write(f"**Shield Status:** {shield_msg}")
        if ff_events:
            st.dataframe(pd.DataFrame(ff_events), use_container_width=True, hide_index=True)
        else:
            st.info("No upcoming USD High/Medium impact events found in the current window.")

        st.divider()
        st.subheader("📰 Live Gold & Fed Breaking Headlines")
        if news_items:
            for n in news_items:
                st.markdown(f"- [{n['title']}]({n['link']}) — *{n['pub']}*")
        else:
            st.write("Headlines feed temporarily unavailable.")

    # ------------------------------------------
    # TAB 3: 9-TIMEFRAME PIVOTS & MACRO RADAR
    # ------------------------------------------
    with tab3:
        st.subheader("🧭 9-Timeframe S/R Pivots & Trend Matrix")
        tfs = ["1m", "2m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"]
        pivot_rows = []
        for t_item in tfs:
            t_df, t_lp, _, _ = get_xau_candles(
                tf=t_item, limit=80, auto_calibrate=auto_cal, manual_offset=st.session_state["manual_offset"]
            )
            if not t_df.empty and len(t_df) >= 15:
                t_ind = compute_indicators(t_df)
                prev_bar = t_ind.iloc[-2]
                pp = (float(prev_bar["High"]) + float(prev_bar["Low"]) + float(prev_bar["Close"])) / 3.0
                r1 = 2 * pp - float(prev_bar["Low"])
                s1 = 2 * pp - float(prev_bar["High"])
                bias = "🟢 BULL" if t_lp > float(prev_bar["EMA21"]) else "🔴 BEAR"
                pivot_rows.append({
                    "TF": t_item,
                    "Bias": bias,
                    "S1 Support": round(s1, 2),
                    "Pivot (PP)": round(pp, 2),
                    "R1 Resistance": round(r1, 2),
                    "RSI (14)": round(float(prev_bar["RSI"]), 1),
                    "ATR (14)": round(float(prev_bar["ATR"]), 2),
                })
        if pivot_rows:
            st.dataframe(pd.DataFrame(pivot_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader(f"🌐 Macro Radar & Gold vs. DXY SMT — `{macro['regime']}`")
        st.write(f"**SMT Divergence Detector:** `{macro['smt']}`")
        assets = macro["assets"]
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("DXY Dollar", assets["DXY"]["val"] or "N/A", f"{assets['DXY']['pct']:+.2f}%")
        mc2.metric("US 10Y Yield", assets["US10Y"]["val"] or "N/A", f"{assets['US10Y']['pct']:+.2f}%")
        mc3.metric("WTI Crude Oil", assets["WTI_OIL"]["val"] or "N/A", f"{assets['WTI_OIL']['pct']:+.2f}%")
        mc4.metric("Natural Gas", assets["NATGAS"]["val"] or "N/A", f"{assets['NATGAS']['pct']:+.2f}%")
        mc5.metric("Silver (XAG)", assets["SILVER"]["val"] or "N/A", f"{assets['SILVER']['pct']:+.2f}%")

    # ------------------------------------------
    # TAB 4: AI SELF-AUDIT & GITHUB DATABASE
    # ------------------------------------------
    with tab4:
        st.subheader("🧠 Trade Logger & GitHub REST API Database (`trade_history.csv` & `bot_weights.json`)")
        tok, repo, branch = _gh_config()
        if tok and repo:
            st.success(f"Connected to GitHub Database: `{repo}` (branch: `{branch}`)")
        else:
            st.warning("GitHub Secrets not detected — running in local session mode until `GITHUB_TOKEN` & `GITHUB_REPO` are added.")

        log_src = locked if locked else best
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("✅ Log TP1 Win (+$)", use_container_width=True):
                new_row = pd.DataFrame([{
                    "Timestamp_PKT": pkt_str,
                    "TF": tf,
                    "Direction": log_src["direction"],
                    "Score": log_src["score"],
                    "Entry": log_src["entry"],
                    "SL": log_src["sl"],
                    "TP1": log_src["tp1"],
                    "TP2": log_src["tp2"],
                    "Lot_Oz": lot_oz,
                    "Outcome": "TP1_WIN",
                    "PnL_USD": log_src["tp1_usd"],
                }])
                st.session_state["trade_history"] = pd.concat([st.session_state["trade_history"], new_row], ignore_index=True)
                ok, msg = github_write_file(
                    "trade_history.csv",
                    st.session_state["trade_history"].to_csv(index=False),
                    f"Log TP1 Win ({log_src['direction']} @ {log_src['entry']})",
                )
                st.toast(msg)

        with col_b:
            if st.button("🏆 Log TP2 Jackpot (+$)", use_container_width=True):
                new_row = pd.DataFrame([{
                    "Timestamp_PKT": pkt_str,
                    "TF": tf,
                    "Direction": log_src["direction"],
                    "Score": log_src["score"],
                    "Entry": log_src["entry"],
                    "SL": log_src["sl"],
                    "TP1": log_src["tp1"],
                    "TP2": log_src["tp2"],
                    "Lot_Oz": lot_oz,
                    "Outcome": "TP2_WIN",
                    "PnL_USD": log_src["tp2_usd"],
                }])
                st.session_state["trade_history"] = pd.concat([st.session_state["trade_history"], new_row], ignore_index=True)
                ok, msg = github_write_file(
                    "trade_history.csv",
                    st.session_state["trade_history"].to_csv(index=False),
                    f"Log TP2 Win ({log_src['direction']} @ {log_src['entry']})",
                )
                st.toast(msg)

        with col_c:
            if st.button("❌ Log SL Loss (-$)", use_container_width=True):
                new_row = pd.DataFrame([{
                    "Timestamp_PKT": pkt_str,
                    "TF": tf,
                    "Direction": log_src["direction"],
                    "Score": log_src["score"],
                    "Entry": log_src["entry"],
                    "SL": log_src["sl"],
                    "TP1": log_src["tp1"],
                    "TP2": log_src["tp2"],
                    "Lot_Oz": lot_oz,
                    "Outcome": "SL_LOSS",
                    "PnL_USD": -abs(log_src["risk_usd"]),
                }])
                st.session_state["trade_history"] = pd.concat([st.session_state["trade_history"], new_row], ignore_index=True)
                ok, msg = github_write_file(
                    "trade_history.csv",
                    st.session_state["trade_history"].to_csv(index=False),
                    f"Log SL Loss ({log_src['direction']} @ {log_src['entry']})",
                )
                st.toast(msg)

        hist = st.session_state["trade_history"]
        if not hist.empty:
            total_pnl = round(float(hist["PnL_USD"].sum()), 2)
            wins = int((hist["PnL_USD"] > 0).sum())
            win_rate = round((wins / len(hist)) * 100.0, 1)
            k1, k2, k3 = st.columns(3)
            k1.metric("Total Logged Trades", len(hist))
            k2.metric("Win Rate", f"{win_rate}%")
            k3.metric("Net Dollar P&L", f"${total_pnl:+.2f}")
            st.dataframe(hist.tail(25), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("⚖️ Confluence Engine Factor Weights (`bot_weights.json`)")
        w_cols = st.columns(3)
        updated_w = {}
        keys = list(DEFAULT_WEIGHTS.keys())
        for idx, k in enumerate(keys):
            with w_cols[idx % 3]:
                updated_w[k] = st.number_input(f"Weight: {k}", min_value=0.0, max_value=100.0, value=float(weights[k]), step=1.0)

        if st.button("💾 Approve & Save Weights to GitHub DB", use_container_width=True):
            st.session_state["bot_weights"] = updated_w
            ok, msg = github_write_file(
                "bot_weights.json",
                json.dumps(updated_w, indent=2),
                "Update AI confluence weights from Streamlit UI",
            )
            if ok:
                st.success(msg)
            else:
                st.warning(msg)


render_live_dashboard()
