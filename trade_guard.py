import json
import os
import time

STATE_FILE = "bot_trade_state.json"
COOLDOWN_SECONDS = 300  # ৫ মিনিট (৩০০ সেকেন্ড) বিরতি


def _normalize_ts(ts):
    if ts is None:
        return None
    if hasattr(ts, "timestamp"):
        return int(ts.timestamp())
    return int(float(ts))


class TradeGuardAndExitManager:
    def __init__(
        self,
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
        cooldown_seconds=COOLDOWN_SECONDS,
        state_file=STATE_FILE,
    ):
        self.max_loss_pct = float(max_loss_pct)
        self.floor_4_7_pct = float(floor_4_7_pct)
        self.floor_15_pct = float(floor_15_pct)
        self.trail_start_pct = float(trail_start_pct)
        self.trail_gap_pct = float(trail_gap_pct)
        self.tp_stages = list(tp_stages)
        self.cooldown_seconds = int(cooldown_seconds)
        self.state_file = state_file or STATE_FILE

        self.state = {
            "in_position": False,
            "entry_price": None,
            "initial_contracts": 0,
            "opened_at": None,
            "last_opened_candle_ts": None,
            "peak_roi": None,
            "floor_roi": None,
            "completed_stages": [],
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

    def on_trade_opened(self, entry_price, contracts=0, candle_ts=None):
        """নতুন ট্রেড ওপেন হওয়ার সাথে সাথে পুরনো সব স্টেট রিসেট করবে।"""
        qty = abs(int(contracts or 0))
        self.state["in_position"] = True
        self.state["entry_price"] = float(entry_price) if entry_price else None
        self.state["initial_contracts"] = qty
        self.state["opened_at"] = time.time()
        self.state["peak_roi"] = None
        self.state["floor_roi"] = None
        self.state["completed_stages"] = []
        norm_ts = _normalize_ts(candle_ts)
        if norm_ts is not None:
            self.state["last_opened_candle_ts"] = norm_ts
        self._save_state()

    def on_stage_completed(self, stage_roi, locked_floor=None, reason=""):
        completed = list(self.state.get("completed_stages") or [])
        key = round(float(stage_roi), 4)
        if key not in completed:
            completed.append(key)
        self.state["completed_stages"] = completed

        if locked_floor is not None:
            current_floor = self.state.get("floor_roi")
            if current_floor is None or float(locked_floor) > float(current_floor):
                self.state["floor_roi"] = float(locked_floor)

        if reason:
            self.state["last_reason"] = reason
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
        self.state["initial_contracts"] = 0
        self.state["opened_at"] = None
        self.state["peak_roi"] = None
        self.state["floor_roi"] = None
        self.state["completed_stages"] = []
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
            self._save_state()
            return "CLOSE_SL", price

        # ২. সর্বোচ্চ ROI আপডেট
        prev_peak = self.state.get("peak_roi")
        if prev_peak is None or roi_pct > float(prev_peak):
            self.state["peak_roi"] = roi_pct
            prev_peak = roi_pct

        # ৩. Dynamic Trailing Floor হিসাব (ফ্লোর কখনো নিচে নামবে না)
        candidate_floor = None
        if float(prev_peak) >= self.trail_start_pct:
            candidate_floor = float(prev_peak) - self.trail_gap_pct
        elif float(prev_peak) >= self.floor_15_pct:
            candidate_floor = self.floor_15_pct
        elif float(prev_peak) >= self.floor_4_7_pct:
            candidate_floor = self.floor_4_7_pct

        current_floor = self.state.get("floor_roi")
        if candidate_floor is not None:
            if current_floor is None or candidate_floor > float(current_floor):
                self.state["floor_roi"] = candidate_floor
                current_floor = candidate_floor

        self._save_state()

        # ৪. লক করা ফ্লোরের নিচে নেমে গেলে বাকি পজিশন ক্লোজ
        if current_floor is not None and roi_pct <= float(current_floor):
            reason = f"CLOSE_FLOOR_{round(float(current_floor) * 100, 1)}%"
            return reason, price

        # ৫. ৩ ধাপের Partial Close (+30%, +60%, +90% ROI)
        completed = set(self.state.get("completed_stages") or [])
        for stage_roi, close_ratio, hard_floor in self.tp_stages:
            stage_key = round(float(stage_roi), 4)
            if stage_key not in completed and roi_pct >= float(stage_roi):
                action_name = f"PARTIAL_CLOSE_{int(round(float(stage_roi) * 100))}%"
                return action_name, {
                    "price": price,
                    "stage_roi": float(stage_roi),
                    "close_ratio": float(close_ratio),
                    "hard_floor": float(hard_floor),
                }

        return "HOLD", None