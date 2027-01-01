# 🥇 XAU/USD Hybrid Quant Gold Bot (v11 — Institutional Spot + Fib & Elliott Wave)

Broker-independent, pure-dollar **XAU/USD (Spot Gold)** scalping and intraday dashboard built for **Streamlit Cloud** in the **Asia/Karachi (PKT)** timezone.

## ✨ Key Capabilities
- **Exness-Matched Live Spot Engine:** Institutional Swissquote BBO + Gold-API spot calibration layered onto 0.3s browser WebSocket ticks (`PAXGUSDT`) with One-Click Exness Chart Price Sync.
- **Full Technical & Ichimoku Suite:** EMA 8/13/21/50, VWMA 20, Session VWAP, RSI 14, ATR 14, Williams Alligator, Supertrend (10, 3.0), OBV, A/D Line, and full **Ichimoku Cloud** (`Tenkan`, `Kijun`, `Senkou Span A/B` Kumo fill).
- **Volume Profile & ICT/SMC Engine:** Visible Range (`VRVP`) & Fixed Range (`FRVP`) Volume Profile (`POC`, `VAH`, `VAL`), Order Blocks, Fair Value Gaps (`FVG`), `OTE` (`0.618–0.786`), `PDH/PDL`, Asian Session Sweep (`05:00–13:00 PKT`), BSL/SSL Sweeps, BOS/MSS, Engulfing/Pin Bar patterns, and Gold vs. DXY `SMT` Divergence.
- **Auto Fibonacci & Elliott Wave:** Swing-detected Fibonacci Retracements (`0.236–0.786`) & Extensions (`1.272`, `1.618`) plus ZigZag Elliott Wave impulse (`W0–W5`) and correction (`W-A/B/C`) tracking.
- **Anti-Repaint Execution & Self-Audit:** Locked high-confluence signal card + always-on instant LONG/SHORT levels, ±25m ForexFactory USD High-Impact Shield, 9-Timeframe S/R Pivots, and GitHub REST API persistence (`trade_history.csv` & `bot_weights.json`).

## ⚙️ Streamlit Cloud Secrets Setup
1. Create a GitHub **Personal Access Token (Classic)** with **`repo`** scope.
2. In Streamlit Cloud → **App Settings → Secrets**, add:

```toml
GITHUB_TOKEN = "ghp_your_personal_access_token_here"
GITHUB_REPO = "your-username/your-repo-name"
GITHUB_BRANCH = "main"
