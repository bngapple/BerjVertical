from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Optional

import pandas as pd

from engine import Signal, Strategy


FEATURE_COLUMNS = [
    "ib_range_ticks",
    "ib_ratio",
    "ib_position_in_prev_va",
    "gap_ticks",
    "gap_type_encoded",
    "gap_vs_value_encoded",
    "true_gap",
    "volume_pace",
    "relative_volume",
    "first_hour_volume_ratio",
    "prev_profile_shape_encoded",
    "prev_poc_position",
    "prev_va_width_ticks",
    "prev_excess_high",
    "prev_excess_low",
    "nearest_npoc_direction",
    "nearest_npoc_distance_ticks",
    "nearest_npoc_age_days",
    "npoc_count_above",
    "npoc_count_below",
    "npoc_alignment",
    "trend_day_probability",
    "market_state_encoded",
    "value_migration_encoded",
    "composite_poc_distance_ticks",
    "prev_close_vs_vwap",
    "prev_vwap_slope",
    "day_of_week",
    "month",
    "atr_20",
    "range_expansion",
    "candidate_direction",
    "prev_session_delta_pct",
    "prev_buy_volume_pct",
    "prev_large_trade_delta",
    "prev_absorption_count",
    "prev_early_delta_direction",
    "prev_delta_divergence",
]


@dataclass
class Candidate:
    direction: str
    entry_price: float
    stop_price: float
    target_price: float
    entry_bar_time: pd.Timestamp
    ib_high: float
    ib_low: float
    ib_range: float
    ib_range_ticks: float


class LabelStrategy(Strategy):
    def name(self) -> str:
        return "IBNPOCLabel"

    def get_params(self) -> dict:
        return {}

    def evaluate(self, date, session_bars, context):
        return None


def extract_features(date, session_bars: pd.DataFrame, context: dict, naked_pocs: list[dict], candidate: Candidate) -> Optional[dict]:
    if session_bars.empty or candidate is None:
        return None
    current_date = pd.Timestamp(date)
    if current_date.dayofweek == 0:
        return None

    daily_bars = context.get("daily_bars")
    session = context.get("session", {})
    profile = context.get("volume_profile", {})
    market = context.get("market_profile", {})
    vwap = context.get("vwap", {})
    composite = context.get("composite_profile", {})
    orderflow = context.get("orderflow", {})
    tick_size = float(context.get("tick_size", 0.25))
    if daily_bars is None or len(daily_bars) < 20:
        return None

    prev_vah = session.get("prev_vah")
    prev_val = session.get("prev_val")
    prev_poc = session.get("prev_poc") or profile.get("poc")
    prev_high = session.get("prev_high")
    prev_low = session.get("prev_low")
    if any(value is None for value in (prev_vah, prev_val, prev_poc, prev_high, prev_low)):
        return None

    ib_avg = pd.to_numeric(daily_bars.get("ib_range_ticks"), errors="coerce").dropna().tail(20).mean()
    if pd.isna(ib_avg) or ib_avg <= 0:
        return None

    entry_open = float(session_bars.iloc[0]["open"])
    ib_mid = (candidate.ib_high + candidate.ib_low) / 2
    va_width = max(float(prev_vah) - float(prev_val), tick_size)
    first_hour = session_bars[(session_bars["time"] >= time(9, 30)) & (session_bars["time"] < time(10, 30))]
    first_hour_volume = float(first_hour["volume"].sum()) if not first_hour.empty else 0.0
    avg_session_volume = pd.to_numeric(daily_bars["volume"], errors="coerce").dropna().tail(20).mean()
    prev_range_ticks = (float(prev_high) - float(prev_low)) / tick_size if float(prev_high) > float(prev_low) else 0.0
    prev_shape = market.get("profile_shape")
    prev_close_vs_vwap = {"below": -1, "at": 0, "above": 1}.get(vwap.get("close_vs_vwap"), 0)
    required_orderflow = [
        orderflow.get("prev_session_delta_pct"),
        orderflow.get("prev_buy_volume_pct"),
        orderflow.get("prev_large_trade_delta"),
        orderflow.get("prev_absorption_count"),
        orderflow.get("prev_early_session_delta"),
        orderflow.get("prev_delta_divergence"),
    ]
    if any(value is None for value in required_orderflow):
        return None
    npoc = nearest_npoc(naked_pocs, entry_open, tick_size)
    direction_encoded = 1 if candidate.direction == "long" else -1
    npoc_direction = int(npoc["direction"]) if npoc else 0
    trend_prob = trend_probability_predecision(candidate, session, first_hour_volume, avg_session_volume)

    features = {
        "ib_range_ticks": candidate.ib_range_ticks,
        "ib_ratio": candidate.ib_range_ticks / float(ib_avg),
        "ib_position_in_prev_va": (ib_mid - float(prev_val)) / va_width,
        "gap_ticks": float(session.get("gap_ticks", 0.0)),
        "gap_type_encoded": {"gap_up": 1, "gap_down": -1, "flat": 0}.get(session.get("gap_type"), 0),
        "gap_vs_value_encoded": {"above_va": 1, "below_va": -1, "in_va": 0}.get(session.get("gap_vs_value"), 0),
        "true_gap": 1.0 if session.get("true_gap") else 0.0,
        "volume_pace": (first_hour_volume / (avg_session_volume / 6.5)) if avg_session_volume and avg_session_volume > 0 else 0.0,
        "relative_volume": (first_hour_volume / (avg_session_volume / 6.5)) if avg_session_volume and avg_session_volume > 0 else 0.0,
        "first_hour_volume_ratio": first_hour_volume / avg_session_volume if avg_session_volume and avg_session_volume > 0 else 0.0,
        "prev_profile_shape_encoded": {"D": 0, "P": 1, "b": 2, "B": 3}.get(prev_shape, 0),
        "prev_poc_position": (float(prev_poc) - float(prev_low)) / max(float(prev_high) - float(prev_low), tick_size),
        "prev_va_width_ticks": (float(prev_vah) - float(prev_val)) / tick_size,
        "prev_excess_high": 1.0 if market.get("excess_high") else 0.0,
        "prev_excess_low": 1.0 if market.get("excess_low") else 0.0,
        "nearest_npoc_direction": npoc_direction,
        "nearest_npoc_distance_ticks": float(npoc["distance_ticks"]) if npoc else 0.0,
        "nearest_npoc_age_days": float(npoc["age_days"]) if npoc else 0.0,
        "npoc_count_above": float(sum(1 for item in naked_pocs if item["poc"] > entry_open and item["distance_ticks"] <= 300)),
        "npoc_count_below": float(sum(1 for item in naked_pocs if item["poc"] < entry_open and item["distance_ticks"] <= 300)),
        "npoc_alignment": float(npoc_direction * direction_encoded) if npoc_direction else 0.0,
        "trend_day_probability": trend_prob,
        "market_state_encoded": 1.0,
        "value_migration_encoded": {"up": 1, "down": -1, "overlapping": 0}.get(context.get("auction", {}).get("value_migration"), 0),
        "composite_poc_distance_ticks": (entry_open - float(composite.get("poc"))) / tick_size if composite.get("poc") is not None else 0.0,
        "prev_close_vs_vwap": float(prev_close_vs_vwap),
        "prev_vwap_slope": float(vwap.get("vwap_slope") or 0.0),
        "day_of_week": float(current_date.dayofweek),
        "month": float(current_date.month),
        "atr_20": float(pd.to_numeric(daily_bars["range_ticks"], errors="coerce").dropna().tail(20).mean()),
        "range_expansion": candidate.ib_range_ticks / prev_range_ticks if prev_range_ticks > 0 else 0.0,
        "candidate_direction": float(direction_encoded),
        "prev_session_delta_pct": float(orderflow["prev_session_delta_pct"]),
        "prev_buy_volume_pct": float(orderflow["prev_buy_volume_pct"]),
        "prev_large_trade_delta": float(orderflow["prev_large_trade_delta"]),
        "prev_absorption_count": float(orderflow["prev_absorption_count"]),
        "prev_early_delta_direction": 1.0 if float(orderflow["prev_early_session_delta"]) > 0 else -1.0 if float(orderflow["prev_early_session_delta"]) < 0 else 0.0,
        "prev_delta_divergence": 1.0 if orderflow["prev_delta_divergence"] else 0.0,
    }
    if any(pd.isna(value) for value in features.values()):
        return None
    return {key: float(features[key]) for key in FEATURE_COLUMNS}


def generate_ib_candidate(
    session_bars: pd.DataFrame,
    context: dict,
    max_ib_ratio: float = 0.80,
    target_ib_multiple: float = 1.5,
    min_ib_range_ticks: int = 30,
    max_entry_hour: int = 15,
) -> Optional[Candidate]:
    tick_size = float(context.get("tick_size", 0.25))
    daily_bars = context.get("daily_bars")
    if session_bars.empty or daily_bars is None or "ib_range_ticks" not in daily_bars.columns:
        return None
    ib_bars = session_bars[(session_bars["time"] >= time(9, 30)) & (session_bars["time"] < time(10, 30))]
    if ib_bars.empty:
        return None
    ib_high = float(ib_bars["high"].max())
    ib_low = float(ib_bars["low"].min())
    ib_range = ib_high - ib_low
    ib_range_ticks = ib_range / tick_size
    if ib_range_ticks < min_ib_range_ticks:
        return None
    avg_ib = pd.to_numeric(daily_bars["ib_range_ticks"], errors="coerce").dropna().tail(20).mean()
    if pd.isna(avg_ib) or avg_ib <= 0 or ib_range_ticks / float(avg_ib) >= max_ib_ratio:
        return None
    ib_mid = (ib_high + ib_low) / 2
    scan = session_bars[(session_bars["time"] >= time(10, 30)) & (session_bars["timestamp"].dt.hour < max_entry_hour)]
    for _, bar in scan.iterrows():
        long_breakout = float(bar["high"]) > ib_high
        short_breakout = float(bar["low"]) < ib_low
        if not long_breakout and not short_breakout:
            continue
        if long_breakout and short_breakout:
            long_breakout = float(bar["close"]) >= float(bar["open"])
            short_breakout = not long_breakout
        if long_breakout:
            return Candidate("long", ib_high, ib_mid, ib_high + ib_range * target_ib_multiple, bar["timestamp"], ib_high, ib_low, ib_range, ib_range_ticks)
        if short_breakout:
            return Candidate("short", ib_low, ib_mid, ib_low - ib_range * target_ib_multiple, bar["timestamp"], ib_high, ib_low, ib_range, ib_range_ticks)
    return None


def find_naked_pocs(daily_bars: pd.DataFrame, entry: float, tick_size: float, lookback_days: int = 20, max_distance_ticks: int = 300) -> list[dict]:
    if daily_bars is None or daily_bars.empty or "poc" not in daily_bars.columns:
        return []
    out = []
    all_dates = list(daily_bars.index)
    for poc_date, row in daily_bars.tail(lookback_days).iterrows():
        poc = row.get("poc")
        if pd.isna(poc):
            continue
        poc = float(poc)
        distance_ticks = abs(poc - entry) / tick_size
        if distance_ticks > max_distance_ticks:
            continue
        subsequent = daily_bars.loc[daily_bars.index > poc_date]
        if ((subsequent["low"] <= poc) & (subsequent["high"] >= poc)).any():
            continue
        out.append({
            "date": pd.Timestamp(poc_date).date().isoformat(),
            "poc": poc,
            "age_days": len([date for date in all_dates if date > poc_date]),
            "distance_ticks": distance_ticks,
            "direction": 1 if poc > entry else -1 if poc < entry else 0,
        })
    return out


def nearest_npoc(naked_pocs: list[dict], entry: float, tick_size: float) -> Optional[dict]:
    if not naked_pocs:
        return None
    return min(naked_pocs, key=lambda item: abs(float(item["poc"]) - entry) / tick_size)


def trend_probability_predecision(candidate: Candidate, session: dict, first_hour_volume: float, avg_session_volume: float) -> float:
    probability = 15.0
    if session.get("gap_vs_value") in {"above_va", "below_va"}:
        probability += 20.0
    if avg_session_volume and avg_session_volume > 0 and first_hour_volume / (avg_session_volume / 6.5) > 1.3:
        probability += 20.0
    if candidate.ib_range_ticks > 0:
        probability += 10.0
    return min(probability, 95.0) / 100.0


def build_context(engine, current_date, index: int) -> dict:
    return {
        "prev_close": float(engine.daily_bars.iloc[index - 1]["close"]),
        "daily_bars": engine.daily_bars.loc[engine.daily_bars.index < current_date].copy(),
        "vix": engine.vix,
        "tick_size": engine.spec["tick_size"],
        "point_value": engine.spec["point_value"],
        **engine.microstructure_contexts.get(current_date, {}),
        "orderflow": engine.orderflow_contexts.get(current_date, engine._empty_orderflow_context()),
    }


def build_feature_matrix(engine, start_date=None, end_date=None) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp(start_date).tz_localize("America/New_York").normalize() if start_date else None
    end = pd.Timestamp(end_date).tz_localize("America/New_York").normalize() if end_date else None
    dates = list(engine.daily_bars.index)
    label_strategy = LabelStrategy()
    for index, current_date in enumerate(dates):
        if index == 0 or (start is not None and current_date < start) or (end is not None and current_date > end):
            continue
        if current_date.dayofweek == 0:
            continue
        session_bars = engine._session_bars(current_date)
        if session_bars.empty:
            continue
        context = build_context(engine, current_date, index)
        candidate = generate_ib_candidate(session_bars, context)
        if candidate is None:
            continue
        entry = float(session_bars.iloc[0]["open"])
        naked_pocs = find_naked_pocs(context.get("daily_bars"), entry, engine.spec["tick_size"])
        features = extract_features(current_date, session_bars, context, naked_pocs, candidate)
        if features is None:
            continue
        signal = Signal(
            direction=candidate.direction,
            entry_price=candidate.entry_price,
            stop_price=candidate.stop_price,
            target_price=candidate.target_price,
            metadata={"entry_bar_time": candidate.entry_bar_time},
        )
        trade = engine._simulate_trade(current_date, signal, session_bars, label_strategy)
        rows.append({
            "date": current_date.date().isoformat(),
            "year": current_date.year,
            "label": 1 if trade.pnl_dollars > 0 else 0,
            "label_pnl": trade.pnl_dollars,
            "candidate_entry_time": str(candidate.entry_bar_time),
            **features,
        })
    return pd.DataFrame(rows)
