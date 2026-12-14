import os
import json
import time
import ccxt
import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------
# 1. CONFIGURATION (50% Entry + 25%/25% DCA + TP/Trailing)
# ---------------------------------------------------------
DRY_RUN = True                        # Set False ONLY after verifying logs & balance
SIMULATED_DRY_RUN_USDT = 100.0        # Simulated USDT balance when DRY_RUN=True (e.g. 100.0 or 300.0)

SYMBOL = "SOL/USDT"
TIMEFRAME_ENTRY = "15m"
TIMEFRAME_TREND = "1h"

MIN_BUY_CONFIDENCE = 70.0
INITIAL_ALLOCATION_PCT = 0.50         # 50% of cycle USDT budget for initial entry
DCA_ALLOCATION_PCTS = [0.25, 0.25]    # 25% + 25% = 50% DCA reserve
DCA_DROP_TRIGGERS_PCT = [5.0, 10.0]   # Drop % below current avg_entry_price
MAX_CYCLE_CAPITAL_USDT = 1000.0       # Safety cap per trade cycle as balance grows

MIN_ORDER_USDT = 5.0                  # Fallback minimum order value in USDT (verify Gate.io minCost)
TAKER_FEE_PCT = 0.20                  # Maker 0.2% / Taker 0.2% (market orders use taker rate)

FIXED_TP_PCT = 2.5                    # Fixed profit target above avg_entry_price (%)
USE_TRAILING_TP = True
TRAILING_START_PCT = 2.0              # Activate trailing once gross gain reaches +2.0%
TRAILING_CALLBACK_PCT = 0.8           # Sell if price pulls back 0.8% from peak_price

POLL_INTERVAL_SEC = 30
STATE_FILE = "spot_bot_state.json"
PROFIT_LOG_FILE = "spot_profit_history.json"

GATEIO_API_KEY = (os.getenv("GATEIO_API_KEY") or os.getenv("GATE_API_KEY") or "").strip()
GATEIO_API_SECRET = (os.getenv("GATEIO_API_SECRET") or os.getenv("GATE_SECRET_KEY") or "").strip()

TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("SIGNAL_CHAT_ID") or "").strip()
TELEGRAM_PROFIT_CHAT_ID = (os.getenv("TELEGRAM_PROFIT_CHAT_ID") or os.getenv("TRADE_CHAT_ID") or "").strip()


# ---------------------------------------------------------
# 2. GATE.IO CCXT EXCHANGE CLIENT
# ---------------------------------------------------------
exchange = ccxt.gate({
    "apiKey": GATEIO_API_KEY,
    "secret": GATEIO_API_SECRET,
    "enableRateLimit": True,
    "timeout": 15000,
    "options": {
        "defaultType": "spot",
        "createMarketBuyOrderRequiresPrice": False,
    },
})


def ensure_markets_loaded() -> None:
    if not exchange.markets:
        exchange.load_markets()


def get_min_cost_usdt() -> float:
    ensure_markets_loaded()
    market = exchange.market(SYMBOL)
    exchange_min = float(((market.get("limits") or {}).get("cost") or {}).get("min") or 0.0)
    return max(MIN_ORDER_USDT, exchange_min)


# ---------------------------------------------------------
# 3. STATE & PROFIT LOG PERSISTENCE
# ---------------------------------------------------------
def load_state() -> dict:
    default_state = {
        "in_position": False,
        "qty": 0.0,
        "avg_entry_price": 0.0,
        "peak_price": 0.0,
        "trailing_active": False,
        "dca_count": 0,
        "dca_amounts": [],
        "last_candle_ts": 0,
    }
    if not os.path.exists(STATE_FILE):
        return default_state
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    default_state.update(loaded)
    return default_state


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def record_profit_trade(entry: dict) -> None:
    history = []
    if os.path.exists(PROFIT_LOG_FILE):
        with open(PROFIT_LOG_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
    history.append(entry)
    with open(PROFIT_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ---------------------------------------------------------
# 4. INDICATORS, SIGNAL & TELEGRAM HOOKS
# ---------------------------------------------------------
def _calc_ema(values: list[float], period: int) -> float:
    if not values:
        return 0.0
    if len(values) < period:
        return sum(values) / len(values)
    k = 2.0 / (period + 1.0)
    ema = sum(values[:period]) / period
    for v in values[period:]:
        ema = (v * k) + (ema * (1.0 - k))
    return ema


def _calc_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) <= period:
        return 50.0
    gains = []
    losses = []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = ((avg_gain * (period - 1)) + gains[i]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[i]) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_signal(ohlcv_15m: list, ohlcv_1h: list) -> tuple[str, float, str]:
    if len(ohlcv_1h) < 25 or len(ohlcv_15m) < 26:
        return "hold", 0.0, "NEUTRAL"

    closed_1h = ohlcv_1h[:-1]
    closes_1h = [float(c[4]) for c in closed_1h]
    ema20_1h = _calc_ema(closes_1h, 20)
    last_close_1h = closes_1h[-1]

    if last_close_1h > ema20_1h * 1.001:
        htf_trend = "BULLISH"
    elif last_close_1h < ema20_1h * 0.999:
        htf_trend = "BEARISH"
    else:
        htf_trend = "NEUTRAL"

    if htf_trend != "BULLISH":
        return "hold", 20.0, htf_trend

    closed_15m = ohlcv_15m[:-1]
    closes_15m = [float(c[4]) for c in closed_15m]
    ema9_15m = _calc_ema(closes_15m, 9)
    ema21_15m = _calc_ema(closes_15m, 21)
    rsi_15m = _calc_rsi(closes_15m, 14)

    c_curr = closed_15m[-1]
    c_prev = closed_15m[-2]
    open_p, close_p = float(c_curr[1]), float(c_curr[4])
    prev_close = float(c_prev[4])

    bullish_candle = close_p > open_p
    above_ema9 = close_p >= ema9_15m
    ema_aligned = ema9_15m >= ema21_15m
    bouncing = prev_close <= ema9_15m and close_p > ema9_15m
    not_overbought = rsi_15m <= 72.0

    score = 35.0
    if ema_aligned:
        score += 15.0
    if above_ema9:
        score += 15.0
    if bullish_candle:
        score += 10.0
    if bouncing:
        score += 15.0
    if not_overbought:
        score += 10.0

    confidence = min(95.0, score)
    side = "buy" if (above_ema9 and bullish_candle and not_overbought and confidence >= MIN_BUY_CONFIDENCE) else "hold"
    return side, confidence, htf_trend


def fetch_market_and_signal() -> dict:
    ensure_markets_loaded()

    ohlcv_15m = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME_ENTRY, limit=100)
    ohlcv_1h = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME_TREND, limit=100)

    closed_candle_15m = ohlcv_15m[-2]
    live_candle_15m = ohlcv_15m[-1]

    candle_ts = int(closed_candle_15m[0])
    current_price = float(live_candle_15m[4])

    free_usdt = 0.0
    free_base_qty = 0.0
    if not DRY_RUN:
        balance = exchange.fetch_balance()
        free_usdt = float((balance.get("USDT") or {}).get("free", 0.0))
        free_base_qty = float((balance.get("SOL") or {}).get("free", 0.0))
    else:
        free_usdt = float(SIMULATED_DRY_RUN_USDT)

    side, confidence, htf_trend = compute_signal(ohlcv_15m, ohlcv_1h)

    return {
        "candle_ts": candle_ts,
        "price": current_price,
        "side": side,
        "confidence": confidence,
        "htf_trend": htf_trend,
        "free_usdt": free_usdt,
        "free_base_qty": free_base_qty,
    }


def place_spot_order(side: str, price: float, usdt_amount: float = 0.0, base_qty: float = 0.0) -> dict:
    if DRY_RUN:
        if side == "buy":
            net_qty = (usdt_amount / price) * (1.0 - TAKER_FEE_PCT / 100.0)
            return {"filled_qty": net_qty, "avg_price": price}
        return {"filled_qty": base_qty, "avg_price": price}

    min_cost = get_min_cost_usdt()
    market = exchange.market(SYMBOL)
    min_amount = float(((market.get("limits") or {}).get("amount") or {}).get("min") or 0.0)

    if side == "buy":
        if usdt_amount < min_cost:
            print(f"[SKIP] Gate.io buy {usdt_amount:.2f} < minCost {min_cost:.2f}", flush=True)
            return {"filled_qty": 0.0, "avg_price": 0.0}

        raw_qty = usdt_amount / price
        precise_qty = float(exchange.amount_to_precision(SYMBOL, raw_qty))
        if precise_qty <= 0 or (min_amount > 0 and precise_qty < min_amount):
            print(f"[SKIP] Gate.io buy qty {precise_qty} below minAmount {min_amount}", flush=True)
            return {"filled_qty": 0.0, "avg_price": 0.0}

        order = exchange.create_market_buy_order(SYMBOL, precise_qty)

    elif side == "sell":
        precise_qty = float(exchange.amount_to_precision(SYMBOL, base_qty))
        if precise_qty <= 0 or (precise_qty * price) < min_cost:
            print(f"[SKIP] Gate.io sell value {(precise_qty * price):.2f} < minCost {min_cost:.2f}", flush=True)
            return {"filled_qty": 0.0, "avg_price": 0.0}

        order = exchange.create_market_sell_order(SYMBOL, precise_qty)
    else:
        return {"filled_qty": 0.0, "avg_price": 0.0}

    filled = float(order.get("filled") or precise_qty)
    avg_price = float(order.get("average") or order.get("price") or price)

    fee = order.get("fee") or {}
    if side == "buy":
        if fee.get("currency") == SYMBOL.split("/")[0]:
            filled = max(0.0, filled - float(fee.get("cost", 0.0)))
        else:
            filled = filled * (1.0 - TAKER_FEE_PCT / 100.0)

    return {"filled_qty": filled, "avg_price": avg_price}


def _post_telegram(chat_id: str, message: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not chat_id:
        print(f"[TG-SKIP] ({chat_id}) {message}", flush=True)
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=10)
        if not resp.ok:
            print(f"[TG-ERR] HTTP {resp.status_code}: {resp.text}", flush=True)
    except Exception as e:
        print(f"[TG-ERR] Failed to send Telegram message: {e}", flush=True)


def send_telegram(message: str) -> None:
    _post_telegram(TELEGRAM_CHAT_ID, message)


def send_profit_telegram(message: str) -> None:
    target_chat = TELEGRAM_PROFIT_CHAT_ID or TELEGRAM_CHAT_ID
    _post_telegram(target_chat, message)


# ---------------------------------------------------------
# 5. BUDGET, ENTRY, DCA & EXIT RULES (No hard stop-loss)
# ---------------------------------------------------------
def build_cycle_plan(free_usdt: float) -> tuple[float, list[float]]:
    usable_usdt = min(free_usdt, MAX_CYCLE_CAPITAL_USDT)
    initial_usdt = round(usable_usdt * INITIAL_ALLOCATION_PCT, 2)
    dca_amounts = [round(usable_usdt * pct, 2) for pct in DCA_ALLOCATION_PCTS]
    return initial_usdt, dca_amounts


def can_enter_spot(state: dict, side: str, confidence: float, htf_trend: str, free_usdt: float) -> bool:
    if state["in_position"]:
        return False
    if side.lower() != "buy":
        return False
    if confidence < MIN_BUY_CONFIDENCE:
        return False
    if htf_trend != "BULLISH":
        return False
    min_cost = get_min_cost_usdt()
    initial_usdt, _ = build_cycle_plan(free_usdt)
    if free_usdt < initial_usdt or initial_usdt < min_cost:
        return False
    return True


def can_dca_spot(state: dict, current_price: float, free_usdt: float) -> tuple[bool, float]:
    if not state["in_position"] or state["avg_entry_price"] <= 0:
        return False, 0.0

    dca_amounts = state.get("dca_amounts") or []
    step_idx = state.get("dca_count", 0)
    if step_idx >= len(dca_amounts) or step_idx >= len(DCA_DROP_TRIGGERS_PCT):
        return False, 0.0

    min_cost = get_min_cost_usdt()
    needed_usdt = float(dca_amounts[step_idx])
    required_drop_pct = float(DCA_DROP_TRIGGERS_PCT[step_idx])
    drop_pct = ((state["avg_entry_price"] - current_price) / state["avg_entry_price"]) * 100.0

    if drop_pct >= required_drop_pct and free_usdt >= needed_usdt and needed_usdt >= min_cost:
        return True, needed_usdt
    return False, 0.0


def estimate_net_pct(entry_price: float, exit_price: float) -> float:
    if entry_price <= 0:
        return 0.0
    gross_pct = ((exit_price - entry_price) / entry_price) * 100.0
    round_trip_fee_pct = TAKER_FEE_PCT * 2.0
    return gross_pct - round_trip_fee_pct


def should_exit_spot(state: dict, current_price: float) -> tuple[bool, str]:
    if not state["in_position"] or state["avg_entry_price"] <= 0:
        return False, ""

    avg_entry = state["avg_entry_price"]
    gross_gain_pct = ((current_price - avg_entry) / avg_entry) * 100.0
    net_gain_pct = estimate_net_pct(avg_entry, current_price)

    if gross_gain_pct >= FIXED_TP_PCT and net_gain_pct > 0:
        return True, f"FIXED_TP (gross={gross_gain_pct:+.2f}%, net~={net_gain_pct:+.2f}%)"

    if USE_TRAILING_TP:
        if not state["trailing_active"] and gross_gain_pct >= TRAILING_START_PCT:
            state["trailing_active"] = True
            state["peak_price"] = current_price

        if state["trailing_active"]:
            if current_price > state["peak_price"]:
                state["peak_price"] = current_price

            drop_from_peak_pct = ((state["peak_price"] - current_price) / state["peak_price"]) * 100.0
            if drop_from_peak_pct >= TRAILING_CALLBACK_PCT and net_gain_pct > 0:
                return (
                    True,
                    f"TRAILING_TP (peak={state['peak_price']:.4f}, pull={drop_from_peak_pct:.2f}%, net~={net_gain_pct:+.2f}%)",
                )

    return False, ""


# ---------------------------------------------------------
# 6. ORDER EXECUTION & MAIN LOOP
# ---------------------------------------------------------
def run_initial_buy(state: dict, data: dict) -> None:
    price = float(data["price"])
    free_usdt = float(data["free_usdt"])
    spend_usdt, dca_amounts = build_cycle_plan(free_usdt)

    order = place_spot_order(side="buy", price=price, usdt_amount=spend_usdt)
    qty = float(order.get("filled_qty", 0.0))
    fill_price = float(order.get("avg_price", price))

    if qty <= 0 or fill_price <= 0:
        print("[WARN] Initial buy returned zero quantity; state unchanged.", flush=True)
        return

    state["in_position"] = True
    state["qty"] = qty
    state["avg_entry_price"] = fill_price
    state["peak_price"] = fill_price
    state["trailing_active"] = False
    state["dca_count"] = 0
    state["dca_amounts"] = dca_amounts
    state["last_candle_ts"] = int(data["candle_ts"])
    save_state(state)

    msg = f"[SPOT BUY] {SYMBOL} @ {fill_price:.4f} | Qty: {qty:.4f} | Spent: {spend_usdt:.2f} USDT (DRY_RUN={DRY_RUN})"
    print(msg, flush=True)
    send_telegram(msg)


def run_dca_buy(state: dict, data: dict, spend_usdt: float) -> None:
    price = float(data["price"])
    order = place_spot_order(side="buy", price=price, usdt_amount=spend_usdt)
    added_qty = float(order.get("filled_qty", 0.0))
    fill_price = float(order.get("avg_price", price))

    if added_qty <= 0 or fill_price <= 0:
        print("[WARN] DCA buy returned zero quantity; state unchanged.", flush=True)
        return

    old_qty = state["qty"]
    old_cost = old_qty * state["avg_entry_price"]
    new_total_qty = old_qty + added_qty

    state["qty"] = new_total_qty
    state["avg_entry_price"] = (old_cost + spend_usdt) / new_total_qty
    state["dca_count"] = state.get("dca_count", 0) + 1
    state["trailing_active"] = False
    state["peak_price"] = fill_price
    state["last_candle_ts"] = int(data["candle_ts"])
    save_state(state)

    msg = (
        f"[SPOT DCA #{state['dca_count']}] {SYMBOL} @ {fill_price:.4f} | "
        f"+{added_qty:.4f} SOL ({spend_usdt:.2f} USDT) | New Avg: {state['avg_entry_price']:.4f} (DRY_RUN={DRY_RUN})"
    )
    print(msg, flush=True)
    send_telegram(msg)


def run_sell(state: dict, data: dict, reason: str) -> None:
    price = float(data["price"])
    available_base = float(data.get("free_base_qty", state["qty"]))
    sell_qty = min(state["qty"], available_base) if (not DRY_RUN and available_base > 0) else state["qty"]

    if sell_qty <= 0:
        print("[WARN] No base asset available to sell; resetting state.", flush=True)
        state["in_position"] = False
        state["qty"] = 0.0
        state["avg_entry_price"] = 0.0
        state["peak_price"] = 0.0
        state["trailing_active"] = False
        state["dca_count"] = 0
        state["dca_amounts"] = []
        state["last_candle_ts"] = int(data["candle_ts"])
        save_state(state)
        return

    avg_entry = state["avg_entry_price"]
    order = place_spot_order(side="sell", price=price, base_qty=sell_qty)
    fill_price = float(order.get("avg_price", price))

    gross_pct = ((fill_price - avg_entry) / avg_entry) * 100.0 if avg_entry > 0 else 0.0
    net_pct = estimate_net_pct(avg_entry, fill_price)
    gross_value = fill_price * sell_qty
    cost_value = avg_entry * sell_qty
    # Note: buy fee already reduced net `qty`; sell fee applies on exit proceeds
    est_net_profit_usdt = (gross_value * (1.0 - TAKER_FEE_PCT / 100.0)) - cost_value

    record_profit_trade({
        "symbol": SYMBOL,
        "avg_entry": avg_entry,
        "exit_price": fill_price,
        "qty_sold": sell_qty,
        "gross_pct": round(gross_pct, 4),
        "est_net_pct": round(net_pct, 4),
        "est_net_profit_usdt": round(est_net_profit_usdt, 4),
        "reason": reason,
    })

    state["in_position"] = False
    state["qty"] = 0.0
    state["avg_entry_price"] = 0.0
    state["peak_price"] = 0.0
    state["trailing_active"] = False
    state["dca_count"] = 0
    state["dca_amounts"] = []
    state["last_candle_ts"] = int(data["candle_ts"])
    save_state(state)

    profit_msg = (
        f"[SPOT PROFIT ALERT] {SYMBOL}\n"
        f"Reason: {reason}\n"
        f"Avg Entry: {avg_entry:.4f} -> Exit: {fill_price:.4f}\n"
        f"Qty Sold: {sell_qty:.4f} SOL\n"
        f"Gross: {gross_pct:+.2f}% | Est. Net: {net_pct:+.2f}% (~{est_net_profit_usdt:+.2f} USDT)"
    )
    print(profit_msg, flush=True)
    send_profit_telegram(profit_msg)


def main_loop() -> None:
    print(f"Starting Gate.io {SYMBOL} Spot Bot (DRY_RUN={DRY_RUN}, Fee={TAKER_FEE_PCT}%)...", flush=True)
    while True:
        try:
            data = fetch_market_and_signal()
            state = load_state()

            candle_ts = int(data["candle_ts"])
            price = float(data["price"])
            free_usdt = float(data["free_usdt"])
            side = str(data["side"]).upper()
            conf = float(data["confidence"])
            htf = str(data["htf_trend"])

            print(
                f"[{time.strftime('%H:%M:%S')}] {SYMBOL} Price: {price:.4f} | "
                f"1h Trend: {htf} | 15m Signal: {side} ({conf:.1f}%) | "
                f"InPos: {state['in_position']} | USDT: {free_usdt:.2f}",
                flush=True,
            )

            if state["in_position"]:
                should_sell, reason = should_exit_spot(state, price)
                save_state(state)
                if should_sell:
                    run_sell(state, data, reason)
                else:
                    if candle_ts != state.get("last_candle_ts"):
                        should_dca, dca_usdt = can_dca_spot(state, price, free_usdt)
                        if should_dca:
                            run_dca_buy(state, data, dca_usdt)
                        else:
                            state["last_candle_ts"] = candle_ts
                            save_state(state)
            else:
                if candle_ts != state.get("last_candle_ts"):
                    if can_enter_spot(
                        state=state,
                        side=str(data["side"]),
                        confidence=conf,
                        htf_trend=htf,
                        free_usdt=free_usdt,
                    ):
                        run_initial_buy(state, data)
                    else:
                        state["last_candle_ts"] = candle_ts
                        save_state(state)

        except Exception as e:
            print(f"[ERROR] Loop exception: {e}", flush=True)

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    main_loop()