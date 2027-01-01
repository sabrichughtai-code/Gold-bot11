import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def render_live_ticker_banner(initial_price, eff_offset, feed_label, pkt_time_str):
    """
    Renders a responsive, non-clipping (height=112) live 0.3s WebSocket XAU/USD banner
    that applies eff_offset directly to Binance PAXGUSDT ticks so it matches Exness/Spot.
    """
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
      body {{ background: transparent; color: #f0f6fc; overflow: hidden; }}
      .banner {{
        background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 10px 14px;
        min-height: 98px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
      }}
      .left {{ display: flex; flex-direction: column; gap: 3px; }}
      .title {{ font-size: 12px; color: #94a3b8; font-weight: 600; letter-spacing: 0.4px; }}
      .price-row {{ display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }}
      .price {{ font-size: 26px; font-weight: 800; color: #fbbf24; transition: color 0.15s ease; }}
      .badge {{
        font-size: 11px; padding: 2px 7px; border-radius: 999px;
        background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.35);
      }}
      .right {{ display: flex; flex-direction: column; align-items: flex-end; gap: 3px; font-size: 11px; color: #cbd5e1; }}
      @media (max-width: 520px) {{
        .price {{ font-size: 22px; }}
        .right {{ align-items: flex-start; }}
      }}
    </style>
    </head>
    <body>
      <div class="banner">
        <div class="left">
          <div class="title">🥇 XAU/USD LIVE CALIBRATED SPOT (0.3s STREAM)</div>
          <div class="price-row">
            <span id="live-price" class="price">${initial_price:,.2f}</span>
            <span id="ws-status" class="badge">● LIVE TICK</span>
          </div>
        </div>
        <div class="right">
          <div>Offset Applied: <b>{eff_offset:+.2f}$</b></div>
          <div>Feed: <b>{feed_label}</b></div>
          <div>PKT: <b>{pkt_time_str}</b></div>
        </div>
      </div>
      <script>
        const offset = {float(eff_offset)};
        let lastVal = {float(initial_price)};
        const priceEl = document.getElementById("live-price");
        const statusEl = document.getElementById("ws-status");

        function connectWS() {{
          try {{
            const ws = new WebSocket("wss://binance.com");
            ws.onopen = () => {{
              statusEl.textContent = "● 0.3s WS CONNECTED";
            }};
            ws.onmessage = (evt) => {{
              const d = JSON.parse(evt.data);
              const bid = parseFloat(d.b || 0);
              const ask = parseFloat(d.a || 0);
              if (bid > 1000 && ask > 1000) {{
                const mid = ((bid + ask) / 2.0) + offset;
                priceEl.textContent = "$" + mid.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
                priceEl.style.color = mid > lastVal ? "#34d399" : (mid < lastVal ? "#f87171" : "#fbbf24");
                lastVal = mid;
              }}
            }};
            ws.onclose = () => {{
              statusEl.textContent = "● RECONNECTING...";
              setTimeout(connectWS, 2000);
            }};
          }} catch (e) {{
            statusEl.textContent = "● REST SYNC";
          }}
        }}
        connectWS();
      </script>
    </body>
    </html>
    """
    components.html(html, height=112)


def build_quant_chart(
    df,
    tf,
    vp,
    smc,
    fib_ew,
    active_trade=None,
    toggles=None,
):
    """
    Builds the main Plotly dark candlestick chart with Volume Profile, Ichimoku Cloud,
    EMAs/VWAP/Alligator/Supertrend, ICT OB/PDH/PDL, Auto Fibonacci, Elliott Wave & RSI.
    """
    toggles = toggles or {}
    show_ema = toggles.get("ema", True)
    show_vwap = toggles.get("vwap", True)
    show_ichimoku = toggles.get("ichimoku", True)
    show_alligator = toggles.get("alligator", False)
    show_supertrend = toggles.get("supertrend", False)
    show_vp = toggles.get("vp", True)
    show_ict = toggles.get("ict", True)
    show_fib = toggles.get("fib", True)
    show_ew = toggles.get("ew", True)

    plot_df = df.tail(110).copy()

    fig = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        shared_yaxes=True,
        column_widths=[0.84, 0.16],
        row_heights=[0.76, 0.24],
        horizontal_spacing=0.01,
        vertical_spacing=0.04,
    )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=plot_df.index,
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="XAU/USD",
            increasing_line_color="#22c55e",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    # EMAs
    if show_ema:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA8"], line=dict(color="#38bdf8", width=1.1), name="EMA 8"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA21"], line=dict(color="#f59e0b", width=1.3), name="EMA 21"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["EMA50"], line=dict(color="#a855f7", width=1.5), name="EMA 50"), row=1, col=1)

    # Session VWAP
    if show_vwap:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["VWAP"], line=dict(color="#e879f9", width=1.6, dash="dot"), name="VWAP"),
            row=1,
            col=1,
        )

    # Ichimoku Cloud (Tenkan, Kijun, Senkou Span A/B Kumo Fill)
    if show_ichimoku and "SpanA" in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Tenkan"], line=dict(color="#06b6d4", width=1.0), name="Tenkan (9)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Kijun"], line=dict(color="#f43f5e", width=1.1), name="Kijun (26)"), row=1, col=1)
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["SpanA"],
                line=dict(color="rgba(34,197,94,0.45)", width=0.8),
                name="Senkou A",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["SpanB"],
                line=dict(color="rgba(239,68,68,0.45)", width=0.8),
                fill="tonexty",
                fillcolor="rgba(34, 197, 94, 0.10)",
                name="Kumo Cloud",
            ),
            row=1,
            col=1,
        )

    # Williams Alligator
    if show_alligator and "Jaw" in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Jaw"], line=dict(color="#3b82f6", width=1.0), name="Alligator Jaw"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Teeth"], line=dict(color="#ef4444", width=1.0), name="Alligator Teeth"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Lips"], line=dict(color="#22c55e", width=1.0), name="Alligator Lips"), row=1, col=1)

    # Supertrend
    if show_supertrend and "Supertrend" in plot_df.columns:
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["Supertrend"],
                mode="markers+lines",
                line=dict(color="#14b8a6", width=1.3),
                marker=dict(size=3),
                name="Supertrend",
            ),
            row=1,
            col=1,
        )

    # Volume Profile Horizontal Histogram (Row 1, Col 2)
    if show_vp and vp and vp.get("prices"):
        fig.add_trace(
            go.Bar(
                x=vp["volumes"],
                y=vp["prices"],
                orientation="h",
                marker=dict(color="rgba(56, 189, 248, 0.35)"),
                name=f"{vp['mode']} Profile",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_hline(y=vp["poc"], line_color="#facc15", line_width=1.4, annotation_text=f"POC {vp['poc']}", row=1, col=1)
        fig.add_hline(y=vp["vah"], line_color="#64748b", line_dash="dot", line_width=1.0, row=1, col=1)
        fig.add_hline(y=vp["val"], line_color="#64748b", line_dash="dot", line_width=1.0, row=1, col=1)

    # ICT / SMC Levels (PDH, PDL, Order Blocks)
    if show_ict and smc:
        fig.add_hline(y=smc["pdh"], line_color="#fb7185", line_dash="dash", line_width=1.0, annotation_text=f"PDH {smc['pdh']}", row=1, col=1)
        fig.add_hline(y=smc["pdl"], line_color="#34d399", line_dash="dash", line_width=1.0, annotation_text=f"PDL {smc['pdl']}", row=1, col=1)
        x0, x1 = plot_df.index[0], plot_df.index[-1]
        if smc.get("bull_ob"):
            lo, hi = smc["bull_ob"]
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=lo, y1=hi, fillcolor="rgba(34,197,94,0.12)", line=dict(width=0), row=1, col=1)
        if smc.get("bear_ob"):
            lo, hi = smc["bear_ob"]
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=lo, y1=hi, fillcolor="rgba(239,68,68,0.12)", line=dict(width=0), row=1, col=1)

    # Auto Fibonacci Retracement & Extensions
    if show_fib and fib_ew and fib_ew.get("levels"):
        key_fibs = ["0.382", "0.500", "0.618 (Golden)", "0.786 (Deep OTE)", "1.272 Ext"]
        for lbl in key_fibs:
            if lbl in fib_ew["levels"]:
                lvl_val = fib_ew["levels"][lbl]
                fig.add_hline(
                    y=lvl_val,
                    line_color="rgba(251, 191, 36, 0.45)",
                    line_dash="dot",
                    line_width=1.0,
                    annotation_text=f"Fib {lbl.split(' ')[0]}: {lvl_val}",
                    annotation_position="bottom left",
                    row=1,
                    col=1,
                )

    # Elliott Wave Overlay
    if show_ew and fib_ew and fib_ew.get("wave_points"):
        pts = fib_ew["wave_points"]
        fig.add_trace(
            go.Scatter(
                x=[p["time"] for p in pts],
                y=[p["price"] for p in pts],
                mode="lines+markers+text",
                text=[p["label"] for p in pts],
                textposition="top center",
                textfont=dict(color="#fde047", size=11),
                line=dict(color="#fde047", width=1.8, dash="dashdot"),
                marker=dict(size=7, color="#fde047"),
                name="Elliott Wave",
            ),
            row=1,
            col=1,
        )

    # Active Locked Trade Levels
    if active_trade:
        fig.add_hline(y=active_trade["entry"], line_color="#ffffff", line_width=1.5, annotation_text=f"ENTRY ${active_trade['entry']}", row=1, col=1)
        fig.add_hline(y=active_trade["sl"], line_color="#ef4444", line_dash="dash", line_width=1.4, annotation_text=f"SL ${active_trade['sl']}", row=1, col=1)
        fig.add_hline(y=active_trade["tp1"], line_color="#4ade80", line_dash="dash", line_width=1.4, annotation_text=f"TP1 ${active_trade['tp1']}", row=1, col=1)
        fig.add_hline(y=active_trade["tp2"], line_color="#2dd4bf", line_dash="dash", line_width=1.4, annotation_text=f"TP2 ${active_trade['tp2']}", row=1, col=1)

    # RSI 14 Subplot (Row 2, Col 1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["RSI"], line=dict(color="#c084fc", width=1.5), name="RSI 14"), row=2, col=1)
    fig.add_hline(y=70, line_color="#ef4444", line_dash="dot", line_width=1.0, row=2, col=1)
    fig.add_hline(y=30, line_color="#22c55e", line_dash="dot", line_width=1.0, row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=560,
        xaxis_rangeslider_visible=False,
        xaxis2_rangeslider_visible=False,
        margin=dict(l=8, r=8, t=28, b=8),
        legend=dict(orientation="h", y=1.03, font=dict(size=10)),
        barmode="overlay",
    )
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    return fig
