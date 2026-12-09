import os
import threading
from http.server import HTTPServer, SimpleHTTPRequestHandler
import requests
import ccxt
import pandas as pd
import numpy as np
import ta
import time
import schedule
import hashlib
import hmac
import json
from datetime import datetime
from xgboost import XGBClassifier
from flask import Flask
from trade_guard import TradeGuardAndExitManager

# ==================== CONFIGURATION ====================
API_KEY = os.environ.get('GATE_API_KEY', 'a9c34f7d3ce1bdfb7d80ae11e8d69f73')
SECRET_KEY = os.environ.get('GATE_SECRET_KEY', '4782ce9313e6961419fd3f2bc8988d5d67d6000ec3b1aff817068fa410b8a5c7')

BOT_TOKEN = os.environ.get('TELEGRAM_BOT_TOKEN', '9052673855:AAGoX5xAiwah6EJaJHxbFgDNtoKMlOLsyhQ')
SIGNAL_CHAT_ID = os.environ.get('SIGNAL_CHAT_ID', '5461610444')   # Signal Chat / Group ID
TRADE_CHAT_ID = os.environ.get('TRADE_CHAT_ID', '-5394519129')    # Profit / Trade Update Group ID

# True করলে <70% কনফিডেন্স বা ব্লকড/স্কিপড প্রেডিকশনও SIGNAL_CHAT_ID-তে যাবে
SEND_ALL_PREDICTIONS_TO_TELEGRAM = True

GATE_HOST = "https://api.gateio.ws"
GATE_PREFIX = "/api/v4"
SYMBOLS = ['SOL/USDT']

exchange_config = {
    'apiKey': API_KEY,
    'secret': SECRET_KEY,
    'enableRateLimit': True,
    'options': {
        'defaultType': 'swap'   # USDT Perpetual Futures
    }
}

guard = TradeGuardAndExitManager(
    max_loss_pct=0.15,
    floor_4_7_pct=0.047,
    floor_15_pct=0.15,
    trail_start_pct=0.22,
    trail_gap_pct=0.05,
    tp_stages=(
        (0.30, 0.30, 0.15),
        (0.60, 0.30, 0.45),
        (0.90, 0.30, 0.70),
    ),
    cooldown_seconds=300,
)

MAX_MARGIN_RATIO = 0.70
MAX_CONTRACTS = 10
LEVERAGE = 15
MIN_CONFIDENCE = 70.0
LAST_PREDICTED_CANDLE_TS = None


def get_contracts_from_margin_ratio(
    available_usdt: float,
    mark_price: float,
    contract_size: float,
    leverage: int = LEVERAGE,
    ratio: float = MAX_MARGIN_RATIO,
    max_contracts: int = MAX_CONTRACTS,
) -> int:
    if available_usdt <= 0 or mark_price <= 0 or contract_size <= 0 or leverage <= 0:
        return 0

    usable_margin = available_usdt * ratio
    notional_value = usable_margin * leverage
    contracts = int(notional_value // (mark_price * contract_size))
    return max(0, min(contracts, max_contracts))


exchange = ccxt.gate(exchange_config)
exchange.load_markets()

app = Flask(__name__)


@app.route('/')
def home():
    return "SOL AI Trading Bot is Running 24/7", 200


def self_ping_loop():
    url = "https://crypto-ai-indicator.onrender.com"
    while True:
        try:
            time.sleep(300)
            res = requests.get(url, timeout=10)
            print(f"🔄 Self-ping sent successfully. Status: {res.status_code}", flush=True)
        except Exception as e:
            print(f"⚠️ Self-ping error: {e}", flush=True)


def send_daily_profit_summary():
    try:
        print("📊 Generating daily profit summary...", flush=True)
    except Exception as e:
        print(f"❌ Error in daily summary: {e}", flush=True)


schedule.every().day.at("23:58").do(send_daily_profit_summary)


def start_dummy_server():
    try:
        port = int(os.environ.get("PORT", 10000))
        server = HTTPServer(("0.0.0.0", port), SimpleHTTPRequestHandler)
        print(f"✅ Dummy web server successfully bound to port {port}", flush=True)
        server.serve_forever()
    except Exception as e:
        print(f"❌ Dummy server bind error: {e}", flush=True)


def send_telegram_alert(message, chat_id):
    if not BOT_TOKEN or not chat_id:
        print("⚠️ Telegram skipped: BOT_TOKEN or chat_id missing.", flush=True)
        return False

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": str(chat_id), "text": message, "parse_mode": "Markdown"}
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            print(f"📲 Telegram alert sent to {chat_id}", flush=True)
            return True
        else:
            print(f"⚠️ Telegram API error [{resp.status_code}]: {resp.text}", flush=True)
            return False
    except Exception as e:
        print(f"❌ Telegram Error: {e}", flush=True)
        return False


def emit_separate_prediction(
    symbol: str,
    candle_ts: int,
    side: str,
    confidence: float,
    htf_trend: str,
    h1_confirmed: bool,
    trade_status: str,
):
    global LAST_PREDICTED_CANDLE_TS
    if LAST_PREDICTED_CANDLE_TS == candle_ts:
        return
    LAST_PREDICTED_CANDLE_TS = candle_ts

    tier = "HIGH_CONF_SIGNAL" if (confidence >= MIN_CONFIDENCE and h1_confirmed) else "RADAR_PREDICTION"
    candle_dt = datetime.fromtimestamp(candle_ts).strftime("%Y-%m-%d %H:%M:%S")

    print(
        f"🔮 [{tier}] {symbol} | Candle: {candle_dt} | "
        f"Pred: {side.upper()} ({confidence:.2f}%) | 1h: {htf_trend} (Conf: {h1_confirmed}) | "
        f"Trade Status: {trade_status}",
        flush=True,
    )

    if tier == "HIGH_CONF_SIGNAL" or SEND_ALL_PREDICTIONS_TO_TELEGRAM:
        send_telegram_alert(
            f"🔮 *{tier}*\n"
            f"Symbol: `{symbol}`\n"
            f"Candle: `{candle_dt}`\n"
            f"Prediction: *{side.upper()}* (`{confidence:.2f}%`)\n"
            f"1h Trend: `{htf_trend}` (`Confirmed: {h1_confirmed}`)\n"
            f"Trade Status: `{trade_status}`",
            SIGNAL_CHAT_ID,
        )


def fetch_crypto_data(symbol='SOL/USDT', timeframe='15m', limit=500):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df


def prepare_features(df):
    df['RSI'] = ta.momentum.rsi(df['close'], window=14)
    df['EMA_20'] = ta.trend.ema_indicator(df['close'], window=20)
    df['EMA_50'] = ta.trend.ema_indicator(df['close'], window=50)

    macd = ta.trend.MACD(df['close'])
    df['MACD'] = macd.macd()
    df['MACD_Signal'] = macd.macd_signal()

    bollinger = ta.volatility.BollingerBands(df['close'])
    df['BB_High'] = bollinger.bollinger_hband()
    df['BB_Low'] = bollinger.bollinger_lband()
    df['BB_Width'] = df['BB_High'] - df['BB_Low']

    df['ATR'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
    df['Body_Size'] = (df['close'] - df['open']).abs()
    df['Upper_Shadow'] = df['high'] - df[['open', 'close']].max(axis=1)
    df['Lower_Shadow'] = df[['open', 'close']].min(axis=1) - df['low']
    df['Return'] = df['close'].pct_change()

    df['Target'] = np.where(df['close'].shift(-1) > df['close'], 1, 0)
    df = df.dropna()
    return df


def train_and_predict(df):
    features = [
        'RSI', 'EMA_20', 'EMA_50', 'MACD', 'MACD_Signal',
        'BB_Width', 'ATR', 'Body_Size', 'Upper_Shadow', 'Lower_Shadow', 'Return'
    ]
    X = df[features]
    y = df['Target']

    X_train, y_train = X.iloc[:-1], y.iloc[:-1]

    model = XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
        eval_metric='logloss',
    )
    model.fit(X_train, y_train)

    latest_features = X.iloc[[-1]]
    prediction = model.predict(latest_features)[0]
    probabilities = model.predict_proba(latest_features)[0]
    confidence = max(probabilities) * 100

    return prediction, confidence


# ==================== LEVERAGE & MARGIN SETUP ====================
def set_isolated_leverage(symbol='SOL/USDT', leverage=LEVERAGE):
    endpoint = f"/futures/usdt/positions/{symbol.replace('/', '_')}/leverage"
    url = GATE_HOST + GATE_PREFIX + endpoint + f"?leverage={leverage}"

    timestamp = str(int(time.time()))
    hashed_payload = hashlib.sha512("".encode('utf-8')).hexdigest()
    s = f"POST\n{GATE_PREFIX + endpoint}\nleverage={leverage}\n{hashed_payload}\n{timestamp}"
    signature = hmac.new(SECRET_KEY.encode('utf-8'), s.encode('utf-8'), hashlib.sha512).hexdigest()

    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'KEY': API_KEY,
        'Timestamp': timestamp,
        'SIGN': signature
    }
    try:
        resp = requests.post(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            print(f"✅ Isolated Margin & {leverage}x Leverage successfully enforced for {symbol}", flush=True)
        else:
            print(f"❌ Leverage setting failed [{resp.status_code}]: {resp.text}", flush=True)
    except Exception as e:
        print(f"⚠️ Leverage setting error: {e}", flush=True)


# ==================== POSITION CHECK FUNCTION ====================
def check_existing_position(symbol):
    endpoint = f"/futures/usdt/positions/{symbol.replace('/', '_')}"
    url = GATE_HOST + GATE_PREFIX + endpoint

    timestamp = str(int(time.time()))
    hashed_payload = hashlib.sha512("".encode('utf-8')).hexdigest()
    s = f"GET\n{GATE_PREFIX + endpoint}\n\n{hashed_payload}\n{timestamp}"
    signature = hmac.new(SECRET_KEY.encode('utf-8'), s.encode('utf-8'), hashlib.sha512).hexdigest()

    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'KEY': API_KEY,
        'Timestamp': timestamp,
        'SIGN': signature
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list):
                for pos_item in data:
                    if float(pos_item.get('size', 0)) != 0:
                        return True, pos_item
            elif isinstance(data, dict):
                if float(data.get('size', 0)) != 0:
                    return True, data
        return False, None
    except Exception as e:
        print(f"⚠️ Error checking position: {e}", flush=True)
        return False, None


# ==================== ORDER PLACEMENT (MAINNET) ====================
def send_gate_mainnet_order(symbol, side, contracts, mark_price=None, is_closing=False, candle_ts=None):
    settle_symbol = symbol.replace('/', '_')
    target_leverage = LEVERAGE

    if not is_closing:
        try:
            lev_path = f"/futures/usdt/positions/{settle_symbol}/leverage"
            lev_query = f"leverage={target_leverage}"
            lev_url = f"{GATE_HOST}{GATE_PREFIX}{lev_path}?{lev_query}"

            lev_timestamp = str(int(time.time()))
            lev_hashed_payload = hashlib.sha512("".encode('utf-8')).hexdigest()
            lev_s = f"POST\n{GATE_PREFIX}{lev_path}\n{lev_query}\n{lev_hashed_payload}\n{lev_timestamp}"
            lev_signature = hmac.new(
                SECRET_KEY.encode('utf-8'),
                lev_s.encode('utf-8'),
                hashlib.sha512
            ).hexdigest()

            lev_headers = {
                'Accept': 'application/json',
                'Content-Type': 'application/json',
                'KEY': API_KEY,
                'Timestamp': lev_timestamp,
                'SIGN': lev_signature
            }

            lev_response = requests.post(lev_url, headers=lev_headers, timeout=10)
            if lev_response.status_code in [200, 201]:
                print(f"✅ Leverage successfully set to {target_leverage}x for {symbol}", flush=True)
            else:
                print(f"⚠️ Failed to set leverage (Status {lev_response.status_code}): {lev_response.text}", flush=True)
        except Exception as e:
            print(f"⚠️ Leverage Request Exception: {e}", flush=True)

    endpoint = "/futures/usdt/orders"
    url = GATE_HOST + GATE_PREFIX + endpoint

    qty = abs(int(contracts))
    if qty <= 0:
        print("❌ Invalid contracts count (<= 0). Order aborted.", flush=True)
        return None

    size = qty if side == 'buy' else -qty

    body = {
        "contract": settle_symbol,
        "size": size,
        "price": "0",
        "tif": "ioc",
        "text": "t-ai-bot"
    }

    payload_str = json.dumps(body, separators=(',', ':'))
    timestamp = str(int(time.time()))

    hashed_payload = hashlib.sha512(payload_str.encode('utf-8')).hexdigest()
    s = f"POST\n{GATE_PREFIX + endpoint}\n\n{hashed_payload}\n{timestamp}"
    signature = hmac.new(SECRET_KEY.encode('utf-8'), s.encode('utf-8'), hashlib.sha512).hexdigest()

    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'KEY': API_KEY,
        'Timestamp': timestamp,
        'SIGN': signature
    }

    try:
        response = requests.post(url, headers=headers, data=payload_str, timeout=10)
        try:
            result = response.json()
        except ValueError:
            print(f"❌ Non-JSON response [{response.status_code}]: {response.text}", flush=True)
            return None

        if response.status_code in [200, 201] and 'id' in result:
            order_id = result.get('id')
            print(f"✅ Mainnet Order Placed Successfully! ID: {order_id}", flush=True)

            if not is_closing:
                send_telegram_alert(
                    f"🟢 *Mainnet Live Order Executed ({target_leverage}x)*\nSymbol: `{symbol}`\nSide: *{side.upper()}*\nID: `{order_id}`",
                    SIGNAL_CHAT_ID
                )

                raw_price = result.get("fill_price") or result.get("price") or mark_price
                entry_p = float(raw_price) if raw_price is not None else 0.0
                guard.on_trade_opened(
                    entry_price=entry_p if entry_p > 0 else None,
                    contracts=qty,
                    candle_ts=candle_ts,
                )
                print(f"🛡️ Dynamic Trailing Floor Guard Active | Entry: {entry_p} | Qty: {qty}", flush=True)

            return result
        else:
            print(f"❌ API Error [{response.status_code}]: {result}", flush=True)
            return None
    except Exception as e:
        print(f"❌ Request Exception: {e}", flush=True)
        return None


def process_symbol(symbol='SOL/USDT'):
    print(f"Checking 2-Timeframe (15m, 1h) Confluence for {symbol} (Min Confidence: {MIN_CONFIDENCE:.0f}%)...", flush=True)

    try:
        has_position, _ = check_existing_position(symbol)

        if has_position:
            print("🔒 Position already active. Skipping new trade execution.", flush=True)
            return

        df_1h = fetch_crypto_data(symbol, timeframe='1h', limit=100)
        df_15m = fetch_crypto_data(symbol, timeframe='15m', limit=500)

        closed_candle = df_15m.iloc[-2] if len(df_15m) >= 2 else df_15m.iloc[-1]
        raw_ts = closed_candle['timestamp'] if 'timestamp' in df_15m.columns else closed_candle.name

        if hasattr(raw_ts, "timestamp"):
            current_candle_ts = int(raw_ts.timestamp())
        elif raw_ts is not None:
            current_candle_ts = int(float(raw_ts))
        else:
            current_candle_ts = int(time.time() // 900) * 900

        is_candle_closed = len(df_15m) >= 2

        df_15m_feat = prepare_features(df_15m.iloc[:-1] if len(df_15m) >= 2 else df_15m)
        prediction, confidence = train_and_predict(df_15m_feat)
        signal_side = 'buy' if prediction == 1 else 'sell'

        df_1h_feat = prepare_features(df_1h.iloc[:-1] if len(df_1h) >= 2 else df_1h)
        close_1h = float(df_1h_feat['close'].iloc[-1])
        ema20_1h = float(df_1h_feat['EMA_20'].iloc[-1])

        if close_1h >= ema20_1h:
            htf_1h_trend = "BULLISH"
        elif close_1h < ema20_1h:
            htf_1h_trend = "BEARISH"
        else:
            htf_1h_trend = "NEUTRAL"

        h1_confirmed = (signal_side == 'buy' and htf_1h_trend == "BULLISH") or (
            signal_side == 'sell' and htf_1h_trend == "BEARISH"
        )

        print(
            f"📊 15m Signal: {signal_side.upper()} ({confidence:.2f}%) | "
            f"1h Trend: {htf_1h_trend} (Confirmed: {h1_confirmed})",
            flush=True,
        )

        allowed = guard.can_enter_trade(
            signal=signal_side,
            htf_1h_trend=htf_1h_trend,
            current_candle_ts=current_candle_ts,
            is_candle_closed=is_candle_closed,
            ai_confidence=float(confidence),
            min_conf=MIN_CONFIDENCE,
        )

        if allowed:
            balance_info = exchange.fetch_balance()
            available_usdt = float(
                (balance_info.get('USDT') or {}).get('free')
                or (balance_info.get('free') or {}).get('USDT')
                or 0.0
            )

            ticker = exchange.fetch_ticker(symbol)
            info_dict = ticker.get('info') or {}
            mark_price = float(
                info_dict.get('mark_price')
                or info_dict.get('index_price')
                or ticker.get('last')
                or 0.0
            )

            market_info = exchange.market(symbol)
            contract_size = float(market_info.get('contractSize') or 1.0)

            contracts = get_contracts_from_margin_ratio(
                available_usdt=available_usdt,
                mark_price=mark_price,
                contract_size=contract_size,
                leverage=LEVERAGE,
                ratio=MAX_MARGIN_RATIO,
                max_contracts=MAX_CONTRACTS,
            )

            if contracts <= 0:
                status_msg = f"SKIPPED_0_CONTRACTS (Bal: {available_usdt:.2f})"
                emit_separate_prediction(
                    symbol=symbol,
                    candle_ts=current_candle_ts,
                    side=signal_side,
                    confidence=float(confidence),
                    htf_trend=htf_1h_trend,
                    h1_confirmed=h1_confirmed,
                    trade_status=status_msg,
                )
                print(
                    f"⚠️ Calculated 0 contracts (Available USDT: {available_usdt:.2f}, "
                    f"Mark Price: {mark_price:.4f}, Contract Size: {contract_size}). Skipping order.",
                    flush=True,
                )
                return

            emit_separate_prediction(
                symbol=symbol,
                candle_ts=current_candle_ts,
                side=signal_side,
                confidence=float(confidence),
                htf_trend=htf_1h_trend,
                h1_confirmed=h1_confirmed,
                trade_status=f"EXECUTING_{contracts}_CONTRACTS",
            )

            print(
                f"✅ Executing Signal: {signal_side.upper()} | Contracts: {contracts} | "
                f"Confidence: {confidence:.2f}% ({LEVERAGE}x, {MAX_MARGIN_RATIO * 100:.0f}% margin).",
                flush=True,
            )
            send_gate_mainnet_order(
                symbol=symbol,
                side=signal_side,
                contracts=contracts,
                mark_price=mark_price,
                is_closing=False,
                candle_ts=current_candle_ts,
            )
        else:
            emit_separate_prediction(
                symbol=symbol,
                candle_ts=current_candle_ts,
                side=signal_side,
                confidence=float(confidence),
                htf_trend=htf_1h_trend,
                h1_confirmed=h1_confirmed,
                trade_status="BLOCKED_BY_TRADEGUARD",
            )
            print("⚠️ Entry blocked by TradeGuard (Cooldown / Candle Lock / 1h Trend / Confidence).", flush=True)

    except Exception as e:
        print(f"❌ Error in process_symbol: {e}", flush=True)


# ==================== MAIN TRADING LOOP ====================
def run_trading_bot():
    print("🚀 SOL-Focused AI Mainnet Trading Bot [Active with Daily Summary]...", flush=True)
    symbol = 'SOL/USDT'

    set_isolated_leverage(symbol, leverage=LEVERAGE)

    while True:
        try:
            schedule.run_pending()

            is_active, pos_data = check_existing_position(symbol)

            if is_active:
                pos_item = pos_data[0] if isinstance(pos_data, list) and len(pos_data) > 0 else pos_data
                unrealised_pnl = float(pos_item.get('unrealised_pnl', 0.0))
                size = float(pos_item.get('size', 0.0))
                mark_price = float(pos_item.get('mark_price', 0.0))
                entry_price = float(pos_item.get('entry_price') or mark_price or 0.0)
                used_margin = float(pos_item.get('margin') or pos_item.get('initial_margin') or 0.0)
                position_side = 'buy' if size > 0 else 'sell'

                total_contracts = abs(int(size))

                if not guard.state.get("in_position"):
                    guard.on_trade_opened(entry_price=entry_price, contracts=total_contracts)
                elif not guard.state.get("initial_contracts"):
                    guard.state["initial_contracts"] = total_contracts
                    guard._save_state()

                roi_display = (unrealised_pnl / used_margin * 100) if used_margin > 0 else 0.0
                floor_val = guard.state.get("floor_roi")
                floor_display = f"{floor_val * 100:+.1f}%" if floor_val is not None else "None"

                print(
                    f"📊 Active Position Live PnL: ${unrealised_pnl:.2f} USDT ({roi_display:+.2f}% ROI) | "
                    f"Floor: {floor_display} | Mark Price: ${mark_price}",
                    flush=True,
                )

                close_side = 'sell' if size > 0 else 'buy'

                action, payload = guard.evaluate_open_position(
                    side=position_side,
                    entry_price=entry_price,
                    current_price=mark_price,
                    unrealised_pnl=unrealised_pnl,
                    used_margin=used_margin,
                    atr_15m=0.0,
                )

                if isinstance(action, str) and action.startswith("PARTIAL_CLOSE_"):
                    stage_info = payload if isinstance(payload, dict) else {}
                    stage_roi = float(stage_info.get("stage_roi") or 0.0)
                    close_ratio = float(stage_info.get("close_ratio") or 0.30)
                    hard_floor = float(stage_info.get("hard_floor") or 0.0)

                    base_qty = int(guard.state.get("initial_contracts") or total_contracts)
                    partial_qty = int(round(base_qty * close_ratio))
                    if partial_qty <= 0:
                        partial_qty = 1

                    if partial_qty >= total_contracts:
                        partial_qty = total_contracts - 1

                    if partial_qty > 0:
                        print(
                            f"✂️ {action} triggered at {roi_display:+.2f}% ROI! Closing {partial_qty}/{total_contracts} contracts...",
                            flush=True,
                        )
                        result = send_gate_mainnet_order(
                            symbol=symbol,
                            side=close_side,
                            contracts=partial_qty,
                            mark_price=mark_price,
                            is_closing=True,
                        )
                        if result:
                            guard.on_stage_completed(
                                stage_roi=stage_roi,
                                locked_floor=hard_floor,
                                reason=f"{action} ({partial_qty}/{total_contracts}) @ {mark_price}",
                            )
                            send_telegram_alert(
                                f"✂️ *Partial Profit Booked ({action})!*\nSymbol: `{symbol}`\nClosed: `{partial_qty}/{total_contracts}` contracts\nHard Floor: `+{hard_floor * 100:.1f}%` ROI",
                                TRADE_CHAT_ID,
                            )
                    else:
                        guard.on_stage_completed(
                            stage_roi=stage_roi,
                            locked_floor=hard_floor,
                            reason=f"{action}_FLOOR_ONLY",
                        )
                        print(
                            f"ℹ️ {action} reached with {total_contracts} contract(s); locked floor +{hard_floor * 100:.1f}% ROI.",
                            flush=True,
                        )

                    time.sleep(2)
                    continue

                if action != "HOLD":
                    print(f"🛑 {action} triggered at mark ${mark_price} (trigger: {payload}). Closing...", flush=True)
                    result = send_gate_mainnet_order(
                        symbol=symbol,
                        side=close_side,
                        contracts=total_contracts,
                        mark_price=mark_price,
                        is_closing=True,
                    )
                    if result:
                        guard.on_trade_closed(reason=f"{action} @ {mark_price}")
                        send_telegram_alert(
                            f"📌 *Position Closed ({action})!*\nSymbol: `{symbol}`\nPnL: `${unrealised_pnl:.2f}` (`{roi_display:+.2f}%`)",
                            TRADE_CHAT_ID,
                        )
                    time.sleep(2)
                    continue

                time.sleep(2)
                continue
            else:
                if guard.state.get("in_position"):
                    print("ℹ️ Position closed externally or manually. Resetting guard state.", flush=True)
                    guard.on_trade_closed(reason="EXTERNAL_OR_MANUAL_CLOSE")

            if guard.is_in_cooldown():
                print(f"[{datetime.now()}] Cooldown active. Skipping signal check...", flush=True)
                time.sleep(60)
                continue

            print(f"[{datetime.now()}] No open position. Running AI Signal Check...", flush=True)
            process_symbol(symbol)

            time.sleep(60)

        except Exception as e:
            print(f"Error in main loop: {e}", flush=True)
            time.sleep(10)


if __name__ == "__main__":
    threading.Thread(target=start_dummy_server, daemon=True).start()
    threading.Thread(target=self_ping_loop, daemon=True).start()
    run_trading_bot()