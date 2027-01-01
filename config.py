import pytz

# ==============================================================================
# 1. TIMEZONE & TRADING SESSIONS (Asia/Karachi - PKT)
# ==============================================================================
PKT = pytz.timezone("Asia/Karachi")

# Hours in 24-hour PKT format: (start_hour, end_hour)
SESSIONS_PKT = {
    "ASIAN_RANGE": (5, 13),       # 05:00 AM - 01:00 PM PKT (Range marking only, no trades)
    "LONDON_KZ": (13, 16),        # 01:00 PM - 04:00 PM PKT (London Killzone)
    "NY_KZ": (18, 22),            # 06:00 PM - 10:00 PM PKT (NY + London Overlap Killzone)
}

# ==============================================================================
# 2. DATA FEED, AUTO-REFRESH & EXNESS INSTRUMENT SETTINGS
# ==============================================================================
PRIMARY_SYMBOL = "XAUUSD"
PRIMARY_EXCHANGE = "EXNESS"
CACHE_TTL_SECONDS = 12
AUTO_REFRESH_SECONDS = 12

# Fallback tickers for spot/futures & macro correlation
FALLBACK_GOLD_TICKERS = ["GC=F", "XAUUSD=X"]

MACRO_SYMBOLS = {
    "DXY": ["DX-Y.NYB", "UUP"],       # Inverse correlation with Gold
    "US10Y": ["^TNX"],                # Inverse correlation with Gold
    "TIPS_REAL": ["TIP"],             # Proxy for Real Yields (TIP up = Real Yields down = Gold Bullish)
    "SILVER": ["SI=F", "SLV"],        # Positive correlation & SMT Divergence pair
    "USOIL": ["CL=F", "USO"],         # Positive correlation (Inflation/Geopolitical proxy)
    "VIX": ["^VIX"],                  # Safe-haven volatility (VIX up = Gold Bullish)
    "USDJPY": ["JPY=X"],              # Safe-haven FX proxy (USDJPY down = Gold Bullish)
}

# 9 Timeframes required for Multi-Timeframe Support & Resistance Matrix
SR_TIMEFRAMES = ["1m", "2m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"]

# ==============================================================================
# 3. STRATEGY MODES & TIMEFRAME ROUTING (No signals below M5)
# ==============================================================================
MODE_TIMEFRAMES = {
    "Scalping": {
        "htf": "15m",
        "ltf": "5m",
        "atr_sl_mult": 1.3,
        "tp1_rr": 1.5,
        "tp2_rr": 2.5,
        "lock_minutes": 20,
    },
    "Intraday": {
        "htf": "1h",
        "ltf": "15m",
        "atr_sl_mult": 1.5,
        "tp1_rr": 1.8,
        "tp2_rr": 3.0,
        "lock_minutes": 60,
    },
}

# ==============================================================================
# 4. DEFAULT 100-POINT CONFLUENCE WEIGHTS (Overridable via bot_weights.json)
# ==============================================================================
DEFAULT_WEIGHTS = {
    "Scalping": {
        "smc_ict": 40,
        "trend_momentum": 30,
        "fib_vp": 20,
        "session_macro_smt": 10,
    },
    "Intraday": {
        "smc_ict": 30,
        "trend_momentum": 25,
        "fib_vp": 25,
        "session_macro_smt": 20,
    },
}

MIN_AUTO_SIGNAL_SCORE = 75

# ==============================================================================
# 5. TECHNICAL INDICATOR & SMC/FIB PARAMETERS
# ==============================================================================
INDICATOR_PARAMS = {
    "ema_ribbon": [8, 13, 21, 50],
    "atr_period": 14,
    "rsi_period": 14,
    "supertrend_period": 10,
    "supertrend_mult": 3.0,
    "ichimoku": (9, 26, 52),
    "alligator": (13, 8, 5),         # Jaw, Teeth, Lips
    "bb_period": 20,
    "bb_mult": 2.0,
    "kc_period": 20,
    "kc_mult": 1.5,
}

FIB_LEVELS = {
    "0.0": 0.0,
    "0.236": 0.236,
    "0.382": 0.382,
    "0.500": 0.500,
    "0.618": 0.618,
    "0.705": 0.705,
    "0.786": 0.786,
    "1.0": 1.0,
    "-0.272": -0.272,
    "-0.618": -0.618,
}

# ==============================================================================
# 6. LOT SIZE, P&L & NEWS FILTER SETTINGS
# ==============================================================================
CONTRACT_SIZE_OZ = 100.0  # Standard XAUUSD contract: 1.00 lot = 100 oz ($1 move = $100)
DEFAULT_LOT_SIZES = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]

NEWS_SHIELD_MINUTES = 25

HIGH_IMPACT_KEYWORDS = [
    "FOMC", "Powell", "CPI", "Core PCE", "Non-Farm", "NFP",
    "Unemployment Rate", "GDP", "PPI", "Retail Sales", "ADP",
    "Jobless Claims", "ISM", "JOLTS", "Consumer Confidence",
    "Home Sales", "Durable Goods", "Trade Balance", "Interest Rate"
]

BREAKING_SHOCK_KEYWORDS = [
    "war", "missile", "airstrike", "attack", "emergency rate",
    "fed emergency", "bank collapse", "banking crisis", "oil shock",
    "opec emergency", "nuclear", "sanctions", "invasion", "default"
]

# ==============================================================================
# 7. GITHUB REST API PERSISTENCE PATHS
# ==============================================================================
GITHUB_HISTORY_PATH = "trade_history.csv"
GITHUB_WEIGHTS_PATH = "bot_weights.json"
