import json
import os
import time

STATE_FILE = "bot_trade_state.json"
COOLDOWN_SECONDS = 900  # 15m ক্যান্ডেল (৯০০ সেকেন্ড) বিরতি


def _normalize_ts(ts):
    if ts is None:
        return None
    if hasattr(ts, "timestamp"):
        return int(ts.timestamp())
    return int(float(ts))


class TradeGuardAndExitManager:
    def __init__(
        self,
        target_profit_pct=0.45,
        breakeven_trigger_pct=0.22,
        max_loss_pct=0.15,
        base_tsl_gap=1.25,
        cooldown_seconds=900,
        state_file="trade_guard_state.json",
    ):
        self.target_profit_pct = target_profit_pct
        self.breakeven_trigger_pct = breakeven_trigger_pct
        self.max_loss_pct = max_loss_pct
        self.base_tsl_gap = base_tsl_gap
        self.cooldown_seconds = cooldown_seconds
        self.state_file = state_file

        self.state = {
            "peak_price": None,
            "breakeven_locked": False,
            "last_trade_closed_at": 0.0,
            "last_reason": None,
        }
        self._load_state()

    def _load_state(self):
        if self.state_file and os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        self.state.update(loaded)
            except Exception:
                pass

    def _save_state(self):
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)

    def is_in_cooldown(self, current_candle_ts=None):
        if time.time() - self.state.get("last_close_time", 0) < COOLDOWN_SECONDS:
            return True
        norm_ts = _normalize_ts(current_candle_ts)
        if (
            norm_ts is not None
            and self.state.get("last_closed_candle_ts") == norm_ts
        ):
            return True
        return False

    def on_trade_closed(self, candle_ts=None, reason=""):
        self.state["last_close_time"] = time.time()
        norm_ts = _normalize_ts(candle_ts)
        if norm_ts is not None:
            self.state["last_closed_candle_ts"] = norm_ts
        self.state["breakeven_locked"] = False
        self.state["peak_price"] = None
        self._save_state()
        print(f"[GUARD] Closed ({reason}). Cooldown {COOLDOWN_SECONDS}s started.", flush=True)

    def can_enter_trade(
        self,
        signal,
        htf_1h_trend,
        current_candle_ts,
        is_candle_closed,
        ai_confidence,
        min_conf=65.0,
    ):
        if not is_candle_closed:
            return False

        if self.is_in_cooldown(current_candle_ts):
            return False

        if float(ai_confidence) < float(min_conf):
            return False

        sig = (signal or "").upper()
        trend = (htf_1h_trend or "").upper()

        if sig in ("LONG", "BUY") and trend != "BULLISH":
            return False

        if sig in ("SHORT", "SELL") and trend != "BEARISH":
            return False

        return True

    def evaluate_open_position(
        self, side, entry_price, current_price, unrealised_pnl, used_margin, atr_15m=0.0
    ):
        if used_margin is None or used_margin <= 0:
            return "HOLD", None

        roi_pct = float(unrealised_pnl) / float(used_margin)

        # ১. হার্ড ম্যাক্স লস (-15% ROI)
        if roi_pct <= -abs(self.max_loss_pct):
            return "CLOSE_SL", current_price

        # ২. টেক প্রফিট (+45% ROI)
        if roi_pct >= self.target_profit_pct:
            return "CLOSE_TP", current_price

        dynamic_gap = max(self.base_tsl_gap, float(atr_15m or 0.0) * 1.2)
        side_norm = (side or "").lower()

        if side_norm in ("buy", "long"):
            if self.state["peak_price"] is None or current_price > self.state["peak_price"]:
                self.state["peak_price"] = current_price

            stop_price = self.state["peak_price"] - dynamic_gap

            # ৩. ব্রেক-ইভেন লক (+22% ROI)
            if roi_pct >= self.breakeven_trigger_pct:
                self.state["breakeven_locked"] = True
                stop_price = max(stop_price, entry_price * 1.001)

            # ৪. পার্সিয়াল প্রফিট লক (+33.75% ROI)
            if roi_pct >= (self.target_profit_pct * 0.75):
                stop_price = max(stop_price, entry_price * 1.003)

            self._save_state()
            if current_price <= stop_price:
                return "CLOSE_SL", stop_price

        elif side_norm in ("sell", "short"):
            if self.state["peak_price"] is None or current_price < self.state["peak_price"]:
                self.state["peak_price"] = current_price

            stop_price = self.state["peak_price"] + dynamic_gap

            if roi_pct >= self.breakeven_trigger_pct:
                self.state["breakeven_locked"] = True
                stop_price = min(stop_price, entry_price * 0.999)

            if roi_pct >= (self.target_profit_pct * 0.75):
                stop_price = min(stop_price, entry_price * 0.997)

            self._save_state()
            if current_price >= stop_price:
                return "CLOSE_SL", stop_price

        return "HOLD", None