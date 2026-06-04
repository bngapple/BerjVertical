from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from datetime import time
from itertools import product
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine, Signal, Strategy  # noqa: E402
from microstructure import spline_profile_levels  # noqa: E402


TRAIN_START = "2019-05-05"
TRAIN_END = "2023-12-31"
HOLDOUT_START = "2024-01-01"
HOLDOUT_END = "2026-06-02"
OVERLAY_PARAM_DEFAULTS = {
    "use_trailing_stop": False,
    "trail_activation_ticks": 60,
    "trail_distance_ticks": 40,
    "use_time_tighten": False,
    "time_tighten_hours": 2.0,
    "breakeven_buffer_ticks": 8,
    "use_daily_loss_limit": False,
    "daily_loss_limit_dollars": -250.0,
    "use_partial_target": False,
    "partial_target_ib_multiple": 1.0,
}


class InitialBalanceBreakout(Strategy):
    def __init__(
        self,
        max_ib_ratio: float = 0.80,
        min_volume_pace: float = 1.0,
        target_ib_multiple: float = 2.0,
        stop_type: str = "ib_mid",
        stop_fixed_ticks: int = 300,
        entry_buffer_ticks: int = 0,
        min_ib_range_ticks: int = 30,
        max_entry_hour: int = 15,
        require_lvn_confluence: bool = False,
        lvn_proximity_ticks: int = 40,
        min_atr_multiple: float = 0.0,
        confirm_bars: int = 0,
        smoothing_param: float = 0.5,
        contracts: int = 1,
        use_trailing_stop: bool = False,
        trail_activation_ticks: int = 60,
        trail_distance_ticks: int = 40,
        use_time_tighten: bool = False,
        time_tighten_hours: float = 2.0,
        breakeven_buffer_ticks: int = 8,
        use_daily_loss_limit: bool = False,
        daily_loss_limit_dollars: float = -250.0,
        use_partial_target: bool = False,
        partial_target_ib_multiple: float = 1.0,
        skip_high_va_width: bool = False,
        va_width_threshold: float = 418.98,
        skip_on_orderflow: bool = False,
        orderflow_filter_type: str = "none",
        orderflow_threshold: float = 0.0,
    ):
        self.max_ib_ratio = max_ib_ratio
        self.min_volume_pace = min_volume_pace
        self.target_ib_multiple = target_ib_multiple
        self.stop_type = stop_type
        self.stop_fixed_ticks = stop_fixed_ticks
        self.entry_buffer_ticks = entry_buffer_ticks
        self.min_ib_range_ticks = min_ib_range_ticks
        self.max_entry_hour = max_entry_hour
        self.require_lvn_confluence = require_lvn_confluence
        self.lvn_proximity_ticks = lvn_proximity_ticks
        self.min_atr_multiple = min_atr_multiple
        self.confirm_bars = confirm_bars
        self.smoothing_param = smoothing_param
        self.contracts = contracts
        self.use_trailing_stop = use_trailing_stop
        self.trail_activation_ticks = trail_activation_ticks
        self.trail_distance_ticks = trail_distance_ticks
        self.use_time_tighten = use_time_tighten
        self.time_tighten_hours = time_tighten_hours
        self.breakeven_buffer_ticks = breakeven_buffer_ticks
        self.use_daily_loss_limit = use_daily_loss_limit
        self.daily_loss_limit_dollars = daily_loss_limit_dollars
        self.use_partial_target = use_partial_target
        self.partial_target_ib_multiple = partial_target_ib_multiple
        self.skip_high_va_width = skip_high_va_width
        self.va_width_threshold = va_width_threshold
        self.skip_on_orderflow = skip_on_orderflow
        self.orderflow_filter_type = orderflow_filter_type
        self.orderflow_threshold = orderflow_threshold

    def name(self) -> str:
        return "InitialBalanceBreakout"

    def get_params(self) -> dict:
        return {
            "max_ib_ratio": self.max_ib_ratio,
            "min_volume_pace": self.min_volume_pace,
            "target_ib_multiple": self.target_ib_multiple,
            "stop_type": self.stop_type,
            "stop_fixed_ticks": self.stop_fixed_ticks,
            "entry_buffer_ticks": self.entry_buffer_ticks,
            "min_ib_range_ticks": self.min_ib_range_ticks,
            "max_entry_hour": self.max_entry_hour,
            "require_lvn_confluence": self.require_lvn_confluence,
            "lvn_proximity_ticks": self.lvn_proximity_ticks,
            "min_atr_multiple": self.min_atr_multiple,
            "confirm_bars": self.confirm_bars,
            "smoothing_param": self.smoothing_param,
            "contracts": self.contracts,
            "use_trailing_stop": self.use_trailing_stop,
            "trail_activation_ticks": self.trail_activation_ticks,
            "trail_distance_ticks": self.trail_distance_ticks,
            "use_time_tighten": self.use_time_tighten,
            "time_tighten_hours": self.time_tighten_hours,
            "breakeven_buffer_ticks": self.breakeven_buffer_ticks,
            "use_daily_loss_limit": self.use_daily_loss_limit,
            "daily_loss_limit_dollars": self.daily_loss_limit_dollars,
            "use_partial_target": self.use_partial_target,
            "partial_target_ib_multiple": self.partial_target_ib_multiple,
            "skip_high_va_width": self.skip_high_va_width,
            "va_width_threshold": self.va_width_threshold,
            "skip_on_orderflow": self.skip_on_orderflow,
            "orderflow_filter_type": self.orderflow_filter_type,
            "orderflow_threshold": self.orderflow_threshold,
        }

    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        # Monday belongs to H5; this strategy only trades Tuesday-Friday.
        if pd.Timestamp(date).dayofweek not in {1, 2, 3, 4} or session_bars.empty:
            return None
        daily_pnl = context.get("daily_pnl")
        if self.use_daily_loss_limit and daily_pnl is not None and float(daily_pnl) <= self.daily_loss_limit_dollars:
            return None
        if self._skip_context(context):
            return None
        tick_size = float(context.get("tick_size", 0.25))
        ib_bars = session_bars[(session_bars["time"] >= time(9, 30)) & (session_bars["time"] < time(10, 30))]
        if ib_bars.empty:
            return None

        ib_high = float(ib_bars["high"].max())
        ib_low = float(ib_bars["low"].min())
        ib_range = ib_high - ib_low
        ib_range_ticks = ib_range / tick_size
        if ib_range_ticks < self.min_ib_range_ticks:
            return None

        avg_ib_ticks = self._avg_ib_range_ticks(context.get("daily_bars"))
        if avg_ib_ticks is None or avg_ib_ticks <= 0 or ib_range_ticks / avg_ib_ticks >= self.max_ib_ratio:
            return None

        volume_pace = float(context.get("volume", {}).get("volume_pace", 0.0))
        if volume_pace < self.min_volume_pace:
            return None

        scan_bars = session_bars[(session_bars["time"] >= time(10, 30)) & (session_bars["timestamp"].dt.hour < self.max_entry_hour)]
        ib_midpoint = (ib_high + ib_low) / 2
        for pos, (_, bar) in enumerate(scan_bars.iterrows()):
            long_level = ib_high + self.entry_buffer_ticks * tick_size
            short_level = ib_low - self.entry_buffer_ticks * tick_size
            long_breakout = float(bar["high"]) > long_level
            short_breakout = float(bar["low"]) < short_level
            if not long_breakout and not short_breakout:
                continue
            if self.min_atr_multiple > 0 and not self._passes_atr_filter(session_bars, bar, self.min_atr_multiple):
                continue
            if long_breakout and short_breakout:
                long_breakout = float(bar["close"]) >= float(bar["open"])
                short_breakout = not long_breakout

            if long_breakout:
                if self.require_lvn_confluence and not self._has_lvn_confluence(context, ib_high, tick_size):
                    continue
                entry_bar = self._confirmation_bar(scan_bars, pos, "long", long_level)
                if entry_bar is None:
                    continue
                entry_price = float(entry_bar["close"]) if self.confirm_bars else long_level
                return Signal(
                    direction="long",
                    entry_price=entry_price,
                    stop_price=self._stop_price("long", entry_price, ib_high, ib_low, ib_midpoint, tick_size),
                    target_price=entry_price + (ib_range * self.target_ib_multiple),
                    contracts=self.contracts,
                    metadata=self._metadata("long", entry_bar["timestamp"], tick_size),
                )
            if short_breakout:
                if self.require_lvn_confluence and not self._has_lvn_confluence(context, ib_low, tick_size):
                    continue
                entry_bar = self._confirmation_bar(scan_bars, pos, "short", short_level)
                if entry_bar is None:
                    continue
                entry_price = float(entry_bar["close"]) if self.confirm_bars else short_level
                return Signal(
                    direction="short",
                    entry_price=entry_price,
                    stop_price=self._stop_price("short", entry_price, ib_high, ib_low, ib_midpoint, tick_size),
                    target_price=entry_price - (ib_range * self.target_ib_multiple),
                    contracts=self.contracts,
                    metadata=self._metadata("short", entry_bar["timestamp"], tick_size),
                )
        return None

    def _skip_context(self, context: dict) -> bool:
        if self.skip_high_va_width and self._prev_va_width_ticks(context) >= self.va_width_threshold:
            return True
        return self.skip_on_orderflow and self._orderflow_skip(context)

    def _prev_va_width_ticks(self, context: dict) -> float:
        session = context.get("session", {})
        tick_size = float(context.get("tick_size", 0.25))
        vah = session.get("prev_vah")
        val = session.get("prev_val")
        if vah is None or val is None:
            return 0.0
        return float(vah - val) / tick_size

    def _orderflow_skip(self, context: dict) -> bool:
        orderflow = context.get("orderflow", {})
        filter_type = self.orderflow_filter_type
        threshold = self.orderflow_threshold
        value_by_filter = {
            "prev_early_delta_gte": orderflow.get("prev_early_session_delta"),
            "prev_early_delta_lte": orderflow.get("prev_early_session_delta"),
            "prev_session_delta_gte": orderflow.get("prev_session_delta"),
            "prev_session_delta_lte": orderflow.get("prev_session_delta"),
            "prev_session_delta_pct_gte": orderflow.get("prev_session_delta_pct"),
            "prev_session_delta_pct_lte": orderflow.get("prev_session_delta_pct"),
            "prev_absorption_count_gte": orderflow.get("prev_absorption_count"),
            "prev_absorption_count_lte": orderflow.get("prev_absorption_count"),
            "prev_large_trade_delta_gte": orderflow.get("prev_large_trade_delta"),
            "prev_large_trade_delta_lte": orderflow.get("prev_large_trade_delta"),
        }
        value = value_by_filter.get(filter_type)
        if value is None or pd.isna(value):
            return False
        if filter_type.endswith("_gte"):
            return float(value) >= threshold
        if filter_type.endswith("_lte"):
            return float(value) <= threshold
        return False

    def _metadata(self, direction: str, entry_bar_time, tick_size: float) -> dict:
        metadata = {"entry_bar_time": entry_bar_time}
        if self.use_trailing_stop or self.use_time_tighten:
            metadata["stop_manager"] = self._stop_manager(direction, tick_size)
        if self.use_partial_target and self.contracts >= 2:
            metadata["partial_target_ib_multiple"] = self.partial_target_ib_multiple
        return metadata

    def _stop_manager(self, direction: str, tick_size: float):
        def manage(stop_price: float, entry_price: float, bar: pd.Series, entry_time) -> float:
            current_stop = float(stop_price)
            if self.use_trailing_stop:
                if direction == "long":
                    if float(bar["high"]) - entry_price >= self.trail_activation_ticks * tick_size:
                        current_stop = max(current_stop, float(bar["high"]) - self.trail_distance_ticks * tick_size)
                elif entry_price - float(bar["low"]) >= self.trail_activation_ticks * tick_size:
                    current_stop = min(current_stop, float(bar["low"]) + self.trail_distance_ticks * tick_size)

            if self.use_time_tighten:
                elapsed_hours = (pd.Timestamp(bar["timestamp"]) - pd.Timestamp(entry_time)).total_seconds() / 3600
                if elapsed_hours >= self.time_tighten_hours:
                    buffer = self.breakeven_buffer_ticks * tick_size
                    if direction == "long":
                        new_stop = entry_price + buffer
                        if float(bar["high"]) >= new_stop:
                            current_stop = max(current_stop, new_stop)
                    else:
                        new_stop = entry_price - buffer
                        if float(bar["low"]) <= new_stop:
                            current_stop = min(current_stop, new_stop)
            return current_stop

        return manage

    def _avg_ib_range_ticks(self, daily_bars: pd.DataFrame | None) -> Optional[float]:
        if daily_bars is None or daily_bars.empty or "ib_range_ticks" not in daily_bars.columns:
            return None
        values = pd.to_numeric(daily_bars["ib_range_ticks"], errors="coerce").dropna().tail(20)
        return float(values.mean()) if not values.empty else None

    def _has_lvn_confluence(self, context: dict, edge: float, tick_size: float) -> bool:
        levels = self._spline_levels(context).get("lvn_levels", [])
        proximity = self.lvn_proximity_ticks * tick_size
        return any(abs(float(level) - edge) <= proximity for level in levels)

    def _spline_levels(self, context: dict) -> dict:
        if self.smoothing_param == 0.5:
            return context.get("spline_levels", {})
        return spline_profile_levels(context.get("composite_profile", {}), smoothing_param=self.smoothing_param)

    def _passes_atr_filter(self, session_bars: pd.DataFrame, bar: pd.Series, multiple: float) -> bool:
        prior = session_bars[session_bars["timestamp"] < bar["timestamp"]].tail(20)
        if prior.empty:
            return False
        atr = (prior["high"] - prior["low"]).mean()
        return float(bar["high"] - bar["low"]) >= float(atr) * multiple

    def _confirmation_bar(self, scan_bars: pd.DataFrame, pos: int, direction: str, level: float) -> Optional[pd.Series]:
        rows = list(scan_bars.iloc[pos : pos + self.confirm_bars + 1].iterrows())
        if len(rows) < self.confirm_bars + 1:
            return None
        for _, confirm in rows[1:]:
            if direction == "long" and float(confirm["close"]) <= level:
                return None
            if direction == "short" and float(confirm["close"]) >= level:
                return None
        return rows[-1][1]

    def _stop_price(self, direction: str, entry: float, ib_high: float, ib_low: float, ib_midpoint: float, tick_size: float) -> float:
        if self.stop_type == "ib_opposite":
            return ib_low if direction == "long" else ib_high
        if self.stop_type == "fixed_ticks":
            return entry - self.stop_fixed_ticks * tick_size if direction == "long" else entry + self.stop_fixed_ticks * tick_size
        return ib_midpoint


@dataclass
class ConfigResult:
    params: dict
    report: dict
    trades: list


def run_config(engine: BacktestEngine, params: dict, start_date: str, end_date: str) -> ConfigResult:
    params = json_safe(params)
    strategy = InitialBalanceBreakout(**params)
    trades = engine.run(strategy, start_date=start_date, end_date=end_date)
    return ConfigResult(params=params, report=engine.report(), trades=list(trades))


def result_row(result: ConfigResult) -> dict:
    return {**result.params, **{k: v for k, v in result.report.items() if not isinstance(v, dict)}}


def run_many(engine: BacktestEngine, configs: list[dict], start_date: str, end_date: str, label: str) -> pd.DataFrame:
    rows = []
    for idx, params in enumerate(configs, start=1):
        rows.append(result_row(run_config(engine, params, start_date, end_date)))
        if idx % 25 == 0 or idx == len(configs):
            print(f"{label}: completed {idx}/{len(configs)}", flush=True)
    return pd.DataFrame(rows).sort_values(["total_pnl", "pnl_per_dd"], ascending=[False, False]).reset_index(drop=True)


def run_overlay_configs(engine: BacktestEngine, configs: list[dict], start_date: str, end_date: str, label: str) -> pd.DataFrame:
    rows = []
    for idx, params in enumerate(configs, start=1):
        rows.append(result_row(run_config(engine, params, start_date, end_date)))
        if idx % 10 == 0 or idx == len(configs):
            print(f"{label}: completed {idx}/{len(configs)}", flush=True)
    return pd.DataFrame(rows).sort_values(["pnl_per_dd", "total_pnl", "max_drawdown"], ascending=[False, False, True]).reset_index(drop=True)


def expand_grid(base: dict, grid: dict) -> list[dict]:
    keys = list(grid)
    out = []
    for values in product(*(grid[key] for key in keys)):
        params = {**base, **dict(zip(keys, values))}
        if params.get("stop_type") != "fixed_ticks":
            params["stop_fixed_ticks"] = 300
        if not params.get("require_lvn_confluence", False):
            params["lvn_proximity_ticks"] = 40
        out.append(params)
    return out


def run_full_optimization(args: argparse.Namespace) -> None:
    output = Path("output")
    output.mkdir(exist_ok=True)
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix, tick_data_dir=None)

    fixed = {
        "stop_type": "ib_mid",
        "stop_fixed_ticks": 300,
        "entry_buffer_ticks": 0,
        "confirm_bars": 0,
        "require_lvn_confluence": False,
        "lvn_proximity_ticks": 40,
        "min_atr_multiple": 0.0,
        "min_volume_pace": 1.0,
        "min_ib_range_ticks": 30,
        "max_entry_hour": 15,
        "contracts": 1,
    }
    phase1_path = output / "ib_phase1_sweep.csv"
    if phase1_path.exists():
        phase1 = pd.read_csv(phase1_path)
        print(f"phase1: loaded {len(phase1)} existing rows", flush=True)
    else:
        phase1 = run_many(engine, expand_grid(fixed, {"max_ib_ratio": [0.50, 0.60, 0.70, 0.80, 0.90], "target_ib_multiple": [1.0, 1.5, 2.0, 2.5, 3.0]}), TRAIN_START, TRAIN_END, "phase1")
        phase1.to_csv(phase1_path, index=False)

    phase2_configs = []
    for _, row in phase1.head(3).iterrows():
        base = extract_params(row)
        for stop_type in ["ib_mid", "ib_opposite", "fixed_ticks"]:
            fixed_ticks_values = [200, 300, 400] if stop_type == "fixed_ticks" else [300]
            phase2_configs.extend(expand_grid({**base, "stop_type": stop_type}, {"stop_fixed_ticks": fixed_ticks_values, "entry_buffer_ticks": [0, 4, 8, 16], "min_volume_pace": [0.8, 1.0, 1.2], "min_atr_multiple": [0.0, 0.5, 1.0]}))
    phase2_path = output / "ib_phase2_sweep.csv"
    if phase2_path.exists():
        phase2 = pd.read_csv(phase2_path)
        print(f"phase2: loaded {len(phase2)} existing rows", flush=True)
    else:
        phase2 = run_many(engine, phase2_configs, TRAIN_START, TRAIN_END, "phase2")
        phase2.to_csv(phase2_path, index=False)

    phase3_configs = []
    for _, row in phase2.head(5).iterrows():
        base = extract_params(row)
        for require_lvn in [False, True]:
            prox_values = [40] if not require_lvn else [20, 40, 80]
            phase3_configs.extend(expand_grid({**base, "require_lvn_confluence": require_lvn}, {"lvn_proximity_ticks": prox_values, "confirm_bars": [0, 1, 2, 3]}))
    phase3_path = output / "ib_phase3_sweep.csv"
    if phase3_path.exists():
        phase3 = pd.read_csv(phase3_path)
        print(f"phase3: loaded {len(phase3)} existing rows", flush=True)
    else:
        phase3 = run_many(engine, phase3_configs, TRAIN_START, TRAIN_END, "phase3")
        phase3.to_csv(phase3_path, index=False)

    phase4_configs = []
    for _, row in phase3.head(5).iterrows():
        phase4_configs.extend(expand_grid(extract_params(row), {"min_ib_range_ticks": [20, 30, 50], "max_entry_hour": [13, 14, 15]}))
    phase4_path = output / "ib_phase4_sweep.csv"
    if phase4_path.exists():
        phase4 = pd.read_csv(phase4_path)
        print(f"phase4: loaded {len(phase4)} existing rows", flush=True)
    else:
        phase4 = run_many(engine, phase4_configs, TRAIN_START, TRAIN_END, "phase4")
        phase4.to_csv(phase4_path, index=False)

    top_results = [run_config(engine, extract_params(row), TRAIN_START, TRAIN_END) for _, row in phase4.head(5).iterrows()]
    mc = monte_carlo_results(top_results)
    mc.to_csv(output / "ib_monte_carlo.csv", index=False)
    survivors = mc[mc["survived"]].sort_values("train_total_pnl", ascending=False).head(3)
    holdout_rows = []
    holdout_trade_frames = []
    for idx, (_, row) in enumerate(survivors.iterrows(), start=1):
        params = json.loads(row["params_json"])
        holdout = run_config(engine, params, HOLDOUT_START, HOLDOUT_END)
        holdout_report = {f"holdout_{k}": v for k, v in holdout.report.items() if not isinstance(v, dict)}
        holdout_rows.append({
            "config": f"Config {idx}",
            **params,
            "train_total_pnl": row["train_total_pnl"],
            "train_max_drawdown": row["train_max_drawdown"],
            **holdout_report,
            "verdict": verdict_for(holdout_report),
        })
        holdout_trade_frames.append(pd.DataFrame([asdict(t) for t in holdout.trades]))
    holdout_df = pd.DataFrame(holdout_rows)
    if holdout_trade_frames:
        pd.concat(holdout_trade_frames, ignore_index=True).to_csv(output / "ib_holdout_trades.csv", index=False)
    else:
        pd.DataFrame().to_csv(output / "ib_holdout_trades.csv", index=False)
    with (output / "ib_final_configs.json").open("w") as fh:
        json.dump([json.loads(row["params_json"]) for _, row in survivors.iterrows()], fh, indent=2)
    write_report(output, phase1, phase2, phase3, phase4, mc, holdout_df)


def run_dd_tightening(args: argparse.Namespace) -> None:
    output = Path("output")
    output.mkdir(exist_ok=True)
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix, tick_data_dir=None)
    base_params = load_best_ib_config(output / "ib_final_configs.json")
    base_result = run_config(engine, base_params, TRAIN_START, TRAIN_END)

    trailing_configs = [base_params]
    trailing_configs.extend(
        expand_grid(
            {**base_params, "use_trailing_stop": True},
            {"trail_activation_ticks": [40, 60, 80, 100], "trail_distance_ticks": [20, 30, 40, 60]},
        )
    )
    trailing_df = run_overlay_configs(engine, trailing_configs, TRAIN_START, TRAIN_END, "trailing")
    trailing_df.to_csv(output / "ib_trailing_sweep.csv", index=False)
    trailing_params = choose_overlay_params(trailing_df, base_params, base_result.report)
    trailing_result = run_config(engine, trailing_params, TRAIN_START, TRAIN_END)

    tighten_configs = [trailing_params]
    tighten_configs.extend(
        expand_grid(
            {**trailing_params, "use_time_tighten": True},
            {"time_tighten_hours": [1.0, 1.5, 2.0, 3.0], "breakeven_buffer_ticks": [0, 4, 8, 16]},
        )
    )
    tighten_df = run_overlay_configs(engine, tighten_configs, TRAIN_START, TRAIN_END, "tighten")
    tighten_df.to_csv(output / "ib_tighten_sweep.csv", index=False)
    final_params = choose_overlay_params(tighten_df, trailing_params, trailing_result.report)
    final_result = run_config(engine, final_params, TRAIN_START, TRAIN_END)

    if final_params.get("use_partial_target") and final_params.get("contracts", 1) < 2:
        final_params = {**final_params, "use_partial_target": False}
        final_result = run_config(engine, final_params, TRAIN_START, TRAIN_END)

    mc = monte_carlo_results([base_result, final_result])
    mc.insert(0, "config", ["base", "overlay"])
    mc.to_csv(output / "ib_dd_monte_carlo.csv", index=False)

    base_holdout = run_config(engine, base_params, HOLDOUT_START, HOLDOUT_END)
    overlay_holdout = run_config(engine, final_params, HOLDOUT_START, HOLDOUT_END)
    write_dd_report(output, base_params, base_result, trailing_params, trailing_result, final_params, final_result, mc, base_holdout, overlay_holdout, trailing_df, tighten_df)


def load_best_ib_config(path: Path) -> dict:
    with path.open() as fh:
        configs = json.load(fh)
    if not configs:
        raise ValueError(f"No configs found in {path}")
    return {**configs[0], **{key: configs[0].get(key, value) for key, value in OVERLAY_PARAM_DEFAULTS.items()}}


def choose_overlay_params(results: pd.DataFrame, fallback_params: dict, fallback_report: dict) -> dict:
    candidates = results[results["total_pnl"] > 0]
    if candidates.empty:
        return fallback_params
    best = candidates.sort_values(["pnl_per_dd", "total_pnl", "max_drawdown"], ascending=[False, False, True]).iloc[0]
    if float(best["pnl_per_dd"]) <= float(fallback_report.get("pnl_per_dd", 0.0)):
        return fallback_params
    return extract_params(best)


def extract_params(row) -> dict:
    keys = ["max_ib_ratio", "min_volume_pace", "target_ib_multiple", "stop_type", "stop_fixed_ticks", "entry_buffer_ticks", "min_ib_range_ticks", "max_entry_hour", "require_lvn_confluence", "lvn_proximity_ticks", "min_atr_multiple", "confirm_bars", "smoothing_param", "contracts", "use_trailing_stop", "trail_activation_ticks", "trail_distance_ticks", "use_time_tighten", "time_tighten_hours", "breakeven_buffer_ticks", "use_daily_loss_limit", "daily_loss_limit_dollars", "use_partial_target", "partial_target_ib_multiple", "skip_high_va_width", "va_width_threshold", "skip_on_orderflow", "orderflow_filter_type", "orderflow_threshold"]
    defaults = InitialBalanceBreakout().get_params()
    params = {}
    for key in keys:
        value = row[key] if key in row else defaults[key]
        if key in {"stop_fixed_ticks", "entry_buffer_ticks", "min_ib_range_ticks", "max_entry_hour", "confirm_bars", "contracts", "trail_activation_ticks", "trail_distance_ticks", "breakeven_buffer_ticks"}:
            value = int(value)
        if key in {"require_lvn_confluence", "use_trailing_stop", "use_time_tighten", "use_daily_loss_limit", "use_partial_target", "skip_high_va_width", "skip_on_orderflow"}:
            value = to_bool(value)
        params[key] = value
    return params


def to_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    cumulative = np.cumsum(values)
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative))


def monte_carlo_results(results: list[ConfigResult], shuffle_iters: int = 10_000, subset_iters: int = 5_000) -> pd.DataFrame:
    rng = random.Random(42)
    rows = []
    for idx, result in enumerate(results, start=1):
        pnl = np.array([trade.pnl_dollars for trade in result.trades], dtype=float)
        actual_dd = result.report["max_drawdown"]
        shuffled_dd = []
        subset_pnl = []
        for _ in range(shuffle_iters):
            shuffled = pnl.copy()
            rng.shuffle(shuffled)
            shuffled_dd.append(max_drawdown(shuffled))
        keep_count = max(1, int(len(pnl) * 0.8)) if len(pnl) else 0
        for _ in range(subset_iters):
            if keep_count:
                subset_pnl.append(float(np.sum(rng.sample(list(pnl), keep_count))))
            else:
                subset_pnl.append(0.0)
        dd95 = float(np.percentile(shuffled_dd, 95)) if shuffled_dd else 0.0
        dd25 = float(np.percentile(shuffled_dd, 25)) if shuffled_dd else 0.0
        stability = float(np.mean(np.array(subset_pnl) > 0) * 100) if subset_pnl else 0.0
        rows.append({
            "rank": idx,
            "params_json": json.dumps(json_safe(result.params), sort_keys=True),
            "train_total_trades": result.report["total_trades"],
            "train_total_pnl": result.report["total_pnl"],
            "train_max_drawdown": actual_dd,
            "mc_median_dd": float(np.median(shuffled_dd)) if shuffled_dd else 0.0,
            "mc_95th_dd": dd95,
            "lucky_flag": actual_dd < dd25,
            "subset_stability_pct": stability,
            "subset_median_pnl": float(np.median(subset_pnl)) if subset_pnl else 0.0,
            "subset_5th_pnl": float(np.percentile(subset_pnl, 5)) if subset_pnl else 0.0,
            "survived": bool(actual_dd > 0 and dd95 < 2 * actual_dd and stability > 80),
        })
    return pd.DataFrame(rows)


def verdict_for(report: dict) -> str:
    total_pnl = float(report.get("holdout_total_pnl", 0.0))
    pnl_per_dd = float(report.get("holdout_pnl_per_dd", 0.0))
    if total_pnl <= 0:
        return "REJECT"
    if pnl_per_dd > 2:
        return "DEPLOY"
    return "PARK"


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return tuple(json_safe(item) for item in value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def md_table(df: pd.DataFrame, columns: list[str], n: int = 5) -> str:
    subset = df.head(n)[columns].copy() if not df.empty else pd.DataFrame(columns=columns)
    rows = []
    for _, row in subset.iterrows():
        rows.append([format_cell(row[col]) for col in columns])
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_cell(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def write_report(output: Path, phase1: pd.DataFrame, phase2: pd.DataFrame, phase3: pd.DataFrame, phase4: pd.DataFrame, mc: pd.DataFrame, holdout: pd.DataFrame) -> None:
    lvn = phase3[phase3["require_lvn_confluence"] == True]
    no_lvn = phase3[phase3["require_lvn_confluence"] == False]
    report = ["# IB Breakout + LVN Confluence - Optimization Report", ""]
    report += ["## Phase 1: Core Structure", md_table(phase1, ["max_ib_ratio", "target_ib_multiple", "total_trades", "total_pnl", "win_rate", "max_drawdown", "pnl_per_dd"]), ""]
    report += ["## Phase 2: Stop & Entry", md_table(phase2, ["max_ib_ratio", "target_ib_multiple", "stop_type", "entry_buffer_ticks", "min_volume_pace", "min_atr_multiple", "total_trades", "total_pnl", "pnl_per_dd"]), ""]
    report += ["## Phase 3: LVN Confluence + Confirmation", md_table(phase3, ["require_lvn_confluence", "lvn_proximity_ticks", "confirm_bars", "total_trades", "total_pnl", "win_rate", "max_drawdown", "pnl_per_dd"]), ""]
    report += [f"Key finding: best with LVN P&L = ${lvn['total_pnl'].max() if not lvn.empty else 0:,.2f}; best without LVN P&L = ${no_lvn['total_pnl'].max() if not no_lvn.empty else 0:,.2f}.", ""]
    report += ["## Phase 4: Edge Parameters", md_table(phase4, ["min_ib_range_ticks", "max_entry_hour", "total_trades", "total_pnl", "win_rate", "max_drawdown", "pnl_per_dd"]), ""]
    report += ["## Monte Carlo", md_table(mc, ["rank", "train_total_trades", "train_total_pnl", "train_max_drawdown", "mc_median_dd", "mc_95th_dd", "lucky_flag", "subset_stability_pct", "survived"], n=10), ""]
    report += ["## Holdout Validation", md_table(holdout, ["config", "train_total_pnl", "train_max_drawdown", "holdout_total_trades", "holdout_total_pnl", "holdout_max_drawdown", "holdout_pnl_per_dd", "verdict"], n=10), ""]
    lvn_compare = pd.concat([best_row(lvn, "Best with LVN"), best_row(no_lvn, "Best without LVN")], ignore_index=True)
    report += ["## LVN Confluence Impact", md_table(lvn_compare, ["config", "require_lvn_confluence", "lvn_proximity_ticks", "confirm_bars", "total_trades", "total_pnl", "win_rate", "max_drawdown", "pnl_per_dd"], n=2), ""]
    report += [f"Best LVN confluence result was {'better' if (not lvn.empty and not no_lvn.empty and lvn['total_pnl'].max() > no_lvn['total_pnl'].max()) else 'not better'} than the best non-LVN result in Phase 3.", ""]
    verdict_summary = "REJECT" if holdout.empty else ", ".join(f"{row['config']}: {row['verdict']}" for _, row in holdout.iterrows())
    report += ["## Verdict", verdict_summary, ""]
    (output / "ib_optimization_report.md").write_text("\n".join(report))


def write_dd_report(
    output: Path,
    base_params: dict,
    base_result: ConfigResult,
    trailing_params: dict,
    trailing_result: ConfigResult,
    final_params: dict,
    final_result: ConfigResult,
    mc: pd.DataFrame,
    base_holdout: ConfigResult,
    overlay_holdout: ConfigResult,
    trailing_df: pd.DataFrame,
    tighten_df: pd.DataFrame,
) -> None:
    base = base_result.report
    trailing = trailing_result.report
    final = final_result.report
    best_time = tighten_df[tighten_df["use_time_tighten"] == True].head(1)
    if best_time.empty:
        best_time = pd.DataFrame([result_row(final_result)])

    mc_table = mc[["config", "train_max_drawdown", "mc_95th_dd", "subset_stability_pct"]].rename(
        columns={"train_max_drawdown": "Actual DD", "mc_95th_dd": "MC 95th pct DD", "subset_stability_pct": "Subset stability"}
    )
    holdout_table = pd.DataFrame([
        {"config": "Base Config", "P&L": base_holdout.report["total_pnl"], "DD": base_holdout.report["max_drawdown"], "P&L/DD": base_holdout.report["pnl_per_dd"]},
        {"config": "With Overlays", "P&L": overlay_holdout.report["total_pnl"], "DD": overlay_holdout.report["max_drawdown"], "P&L/DD": overlay_holdout.report["pnl_per_dd"]},
    ])
    improved = overlay_holdout.report["pnl_per_dd"] > base_holdout.report["pnl_per_dd"] and overlay_holdout.report["max_drawdown"] <= base_holdout.report["max_drawdown"]
    retained_base = final_params == base_params

    report = ["# IB Breakout - Drawdown Tightening Report", ""]
    report += ["## Base Config (from previous optimization)", f"P&L: {money(base['total_pnl'])} | DD: {money(base['max_drawdown'])} | P&L/DD: {base['pnl_per_dd']:.2f}", ""]
    report += ["Base parameters:", "```json", json.dumps(json_safe(base_params), indent=2, sort_keys=True), "```", ""]
    report += ["## Trailing Stop Results", f"Best config: activation={trailing_params.get('trail_activation_ticks')}, distance={trailing_params.get('trail_distance_ticks')}, enabled={trailing_params.get('use_trailing_stop')}", f"Original DD: {money(base['max_drawdown'])} -> New DD: {money(trailing['max_drawdown'])} ({dd_reduction(base['max_drawdown'], trailing['max_drawdown']):.1f}% reduction)", f"P&L impact: {money(base['total_pnl'])} -> {money(trailing['total_pnl'])} ({pct_change(base['total_pnl'], trailing['total_pnl']):.1f}% change)", ""]
    report += ["Top trailing sweep rows:", md_table(trailing_df, ["use_trailing_stop", "trail_activation_ticks", "trail_distance_ticks", "total_trades", "total_pnl", "max_drawdown", "pnl_per_dd"], n=5), ""]
    time_row = best_time.iloc[0]
    report += ["## Time Tightening Results", f"Best config: hours={time_row['time_tighten_hours']}, buffer={time_row['breakeven_buffer_ticks']}, enabled={time_row['use_time_tighten']}", f"DD reduction vs selected trailing/base: {dd_reduction(trailing['max_drawdown'], final['max_drawdown']):.1f}%", f"P&L impact vs selected trailing/base: {pct_change(trailing['total_pnl'], final['total_pnl']):.1f}%", ""]
    report += ["Top time-tightening sweep rows:", md_table(tighten_df, ["use_trailing_stop", "trail_activation_ticks", "trail_distance_ticks", "use_time_tighten", "time_tighten_hours", "breakeven_buffer_ticks", "total_pnl", "max_drawdown", "pnl_per_dd"], n=5), ""]
    report += ["## Combined Overlay", f"DD: {money(final['max_drawdown'])} ({dd_reduction(base['max_drawdown'], final['max_drawdown']):.1f}% reduction from base)", f"P&L: {money(final['total_pnl'])} ({pct_change(base['total_pnl'], final['total_pnl']):.1f}% change from base)", f"P&L/DD: {final['pnl_per_dd']:.2f} (vs base {base['pnl_per_dd']:.2f})", ""]
    report += ["Final overlay parameters:", "```json", json.dumps(json_safe(final_params), indent=2, sort_keys=True), "```", ""]
    if int(base_params.get("contracts", 1)) < 2:
        report += ["Partial target note: skipped because the base config uses 1 contract, so the position cannot be split.", ""]
    report += ["## Monte Carlo Comparison", md_table(mc_table, ["config", "Actual DD", "MC 95th pct DD", "Subset stability"], n=2), ""]
    report += ["## Holdout Comparison", md_table(holdout_table, ["config", "P&L", "DD", "P&L/DD"], n=2), ""]
    if retained_base:
        verdict = "No overlay improved the training risk-adjusted result enough to replace the base config; base config retained."
    else:
        verdict = "Overlays improved holdout risk-adjusted returns." if improved else "Overlays did not improve holdout risk-adjusted returns."
    report += ["## Verdict", verdict, ""]
    (output / "ib_dd_tightening_report.md").write_text("\n".join(report))


def money(value: float) -> str:
    return f"${float(value):,.2f}"


def pct_change(old: float, new: float) -> float:
    return float((new - old) / old * 100) if old else 0.0


def dd_reduction(old: float, new: float) -> float:
    return float((old - new) / old * 100) if old else 0.0


def best_row(df: pd.DataFrame, label: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame([{"config": label}])
    row = df.sort_values("total_pnl", ascending=False).head(1).copy()
    row.insert(0, "config", label)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Initial Balance Breakout.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--full-optimization", action="store_true")
    parser.add_argument("--dd-tightening", action="store_true")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.full_optimization:
        run_full_optimization(args)
        return
    if args.dd_tightening:
        run_dd_tightening(args)
        return
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix, tick_data_dir=None)
    if args.sweep:
        configs = expand_grid({"contracts": args.contracts}, {"max_ib_ratio": [0.50, 0.60, 0.70, 0.80], "target_ib_multiple": [1.0, 1.5, 2.0, 2.5], "min_volume_pace": [1.0, 1.2, 1.4]})
        results = run_many(engine, configs, args.start_date, args.end_date, "sweep")
        output_path = Path("output/ib_breakout_sweep.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(results.head(10).to_string(index=False))
        return
    strategy = InitialBalanceBreakout(contracts=args.contracts)
    engine.run(strategy, start_date=args.start_date, end_date=args.end_date)
    engine.print_report()
    export_path = args.export or "output/ib_breakout_trades.csv"
    engine.export_trades(export_path)
    print(f"Saved trades to {export_path}")


if __name__ == "__main__":
    main()
