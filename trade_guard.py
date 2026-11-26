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
        target_net_profit_usd=0.50,
        estimated_roundtrip_fee_usd=0.08,
        max_loss_pct=0.15,
        cooldown_seconds=COOLDOWN_SECONDS,
        state_file=STATE_FILE,
    ):
        self.target_net_profit_usd = float(target_net_profit_usd)
        self.estimated_roundtrip_fee_usd = float(estimated_roundtrip_fee_usd)
        self.max_loss_pct = float(max_loss_pct)
        self.cooldown_seconds = int(cooldown_seconds)
        self.state_file = state_file or STATE_FILE

        self.state = {
            "in_position": False,
            "entry_price": None,
            "peak_price": None,
            "peak_pnl": 0.0,
            "profit_armed": False,
            "last_close_time": 0.0,
            "last_closed_candle_ts": None,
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
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception:
            pass

    def on_trade_opened(self, entry_price, candle_ts=None):
        """নতুন ট্রেড ওপেন হওয়ার সাথে সাথে পুরনো সব স্টেট রিসেট করবে।"""
        self.state["in_position"] = True
        self.state["entry_price"] = float(entry_price) if entry_price else None
        self.state["peak_price"] = float(entry_price) if entry_price else None
        self.state["peak_pnl"] = 0.0
        self.state["profit_armed"] = False
        norm_ts = _normalize_ts(candle_ts)
        if norm_ts is not None:
            self.state["last_opened_candle_ts"] = norm_ts
        self._save_state()

    def is_in_cooldown(self, current_candle_ts=None):
        last_close = float(self.state.get("last_close_time") or 0.0)
        if last_close > 0 and (time.time() - last_close) < self.cooldown_seconds:
            return True

        norm_ts = _normalize_ts(current_candle_ts)
        last_candle = self.state.get("last_closed_candle_ts")
        if norm_ts is not None and last_candle is not None and int(last_candle) == norm_ts:
            return True

        return False

    def on_trade_closed(self, candle_ts=None, reason=""):
        self.state["in_position"] = False
        self.state["entry_price"] = None
        self.state["peak_price"] = None
        self.state["peak_pnl"] = 0.0
        self.state["profit_armed"] = False
        self.state["last_close_time"] = time.time()
        norm_ts = _normalize_ts(candle_ts)
        if norm_ts is not None:
            self.state["last_closed_candle_ts"] = norm_ts
        self.state["last_reason"] = reason
        self._save_state()
        print(f"[GUARD] Closed ({reason}). Cooldown {self.cooldown_seconds}s started.", flush=True)

    def can_enter_trade(
        self,
        signal,
        htf_1h_trend,
        current_candle_ts,
        is_candle_closed,
        ai_confidence,
        min_conf=65.0,
    ):
        if self.state.get("in_position"):
            return False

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
        if used_margin is None or float(used_margin) <= 0:
            return "HOLD", None

        pnl = float(unrealised_pnl or 0.0)
        margin = float(used_margin)
        price = float(current_price or 0.0)
        roi_pct = pnl / margin

        # ১. হার্ড ম্যাক্স লস (-15% ROI)
        if roi_pct <= -abs(self.max_loss_pct):
            return "CLOSE_SL", price

        # ২. ফি বাদ দিয়ে নেট ~$0.50 প্রফিট টার্গেট (Gross PnL >= 0.50 + roundtrip fee)
        gross_target_for_net_50c = self.target_net_profit_usd + self.estimated_roundtrip_fee_usd
        if pnl >= gross_target_for_net_50c:
            return "CLOSE_TP", price

        # ৩. প্রফিট আর্মড হলে (যেমন Gross PnL >= $0.45 ছুঁলে) নিচে নেমে গেলে লাভ ধরে রাখা
        if pnl > self.state.get("peak_pnl", 0.0):
            self.state["peak_pnl"] = pnl
        if pnl >= 0.45:
            self.state["profit_armed"] = True

        self._save_state()

        # লাভ $0.45+ ছোঁয়ার পর যদি কমে $0.15-এর নিচে নেমে আসে, তবে লসে না গিয়ে প্রফিটে ক্লোজ
        if self.state.get("profit_armed") and pnl <= 0.15:
            return "CLOSE_TP", price

        return "HOLD", None