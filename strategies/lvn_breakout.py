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


class LVNBreakout(Strategy):
    def __init__(
        self,
        min_atr_multiple: float = 0.8,
        confirm_bars: int = 1,
        stop_buffer_ticks: int = 20,
        max_stop_ticks: int = 400,
        min_target_ticks: int = 40,
        max_entry_hour: int = 14,
        earliest_entry_minutes: int = 15,
        smoothing_param: float = 0.5,
        concavity_threshold: float = 0.1,
        contracts: int = 1,
    ):
        self.min_atr_multiple = min_atr_multiple
        self.confirm_bars = confirm_bars
        self.stop_buffer_ticks = stop_buffer_ticks
        self.max_stop_ticks = max_stop_ticks
        self.min_target_ticks = min_target_ticks
        self.max_entry_hour = max_entry_hour
        self.earliest_entry_minutes = earliest_entry_minutes
        self.smoothing_param = smoothing_param
        self.concavity_threshold = concavity_threshold
        self.contracts = contracts

    def name(self) -> str:
        return "LVNBreakout"

    def get_params(self) -> dict:
        return {
            "min_atr_multiple": self.min_atr_multiple,
            "confirm_bars": self.confirm_bars,
            "stop_buffer_ticks": self.stop_buffer_ticks,
            "max_stop_ticks": self.max_stop_ticks,
            "min_target_ticks": self.min_target_ticks,
            "max_entry_hour": self.max_entry_hour,
            "earliest_entry_minutes": self.earliest_entry_minutes,
            "smoothing_param": self.smoothing_param,
            "concavity_threshold": self.concavity_threshold,
            "contracts": self.contracts,
        }

    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        current_date = pd.Timestamp(date)
        if current_date.dayofweek not in {1, 2, 3, 4} or session_bars.empty:
            return None

        tick_size = float(context.get("tick_size", 0.25))
        spline = self._spline_levels(context)
        lvn_levels = sorted(float(level) for level in spline.get("lvn_levels", []))
        hvn_levels = sorted(float(level) for level in spline.get("hvn_levels", []))
        if not lvn_levels or not hvn_levels:
            return None

        earliest_time = self._earliest_entry_time()
        scan_bars = session_bars[
            (session_bars["time"] >= earliest_time) & (session_bars["timestamp"].dt.hour < self.max_entry_hour)
        ]
        if scan_bars.empty:
            return None
        previous_closes = session_bars["close"].shift(1)
        prior_atr = (session_bars["high"] - session_bars["low"]).rolling(20).mean().shift(1)

        for pos, (idx, bar) in enumerate(scan_bars.iterrows()):
            previous_close = previous_closes.loc[idx]
            if pd.isna(previous_close):
                continue
            close = float(bar["close"])
            crossed = self._crossed_levels(float(previous_close), close, lvn_levels)
            if not crossed:
                continue
            atr = prior_atr.loc[idx]
            if pd.isna(atr) or not self._passes_atr_filter(bar, float(atr)):
                continue

            for direction, lvn_level in crossed:
                entry_bar = self._confirmation_bar(scan_bars, pos, direction, lvn_level)
                if entry_bar is None:
                    continue
                entry_price = float(entry_bar["close"])
                target = self._target_price(direction, lvn_level, hvn_levels)
                if target is None:
                    continue
                target_ticks = abs(target - entry_price) / tick_size
                if target_ticks < self.min_target_ticks:
                    continue
                stop = self._stop_price(direction, lvn_level, tick_size)
                stop_ticks = abs(entry_price - stop) / tick_size
                if stop_ticks > self.max_stop_ticks:
                    continue
                if direction == "long" and not stop < entry_price < target:
                    continue
                if direction == "short" and not target < entry_price < stop:
                    continue
                return Signal(
                    direction=direction,
                    entry_price=entry_price,
                    stop_price=stop,
                    target_price=target,
                    contracts=self.contracts,
                    metadata={
                        "entry_bar_time": entry_bar["timestamp"],
                        "lvn_level": lvn_level,
                        "hvn_target": target,
                    },
                )
        return None

    def count_raw_crosses(self, date, session_bars: pd.DataFrame, context: dict) -> int:
        current_date = pd.Timestamp(date)
        if current_date.dayofweek not in {1, 2, 3, 4} or session_bars.empty:
            return 0
        spline = self._spline_levels(context)
        lvn_levels = sorted(float(level) for level in spline.get("lvn_levels", []))
        if not lvn_levels:
            return 0
        scan_bars = session_bars[
            (session_bars["time"] >= self._earliest_entry_time())
            & (session_bars["timestamp"].dt.hour < self.max_entry_hour)
        ]
        crosses = 0
        previous_closes = session_bars["close"].shift(1)
        for idx, bar in scan_bars.iterrows():
            previous_close = previous_closes.loc[idx]
            if pd.isna(previous_close):
                continue
            crosses += len(self._crossed_levels(float(previous_close), float(bar["close"]), lvn_levels))
        return crosses

    def _spline_levels(self, context: dict) -> dict:
        if self.smoothing_param == 0.5 and self.concavity_threshold == 0.1:
            return context.get("spline_levels", {}) or {}
        return spline_profile_levels(
            context.get("composite_profile", {}),
            smoothing_param=self.smoothing_param,
            concavity_threshold=self.concavity_threshold,
        )

    def _earliest_entry_time(self) -> time:
        minutes = 9 * 60 + 30 + int(self.earliest_entry_minutes)
        return time(minutes // 60, minutes % 60)

    def _crossed_levels(self, previous_close: float, close: float, lvn_levels: list[float]) -> list[tuple[str, float]]:
        crossed = []
        for level in lvn_levels:
            if previous_close < level < close:
                crossed.append(("long", level))
            elif previous_close > level > close:
                crossed.append(("short", level))
        if len(crossed) <= 1:
            return crossed
        return sorted(crossed, key=lambda item: abs(close - item[1]))

    def _passes_atr_filter(self, bar: pd.Series, atr: float) -> bool:
        return float(bar["high"] - bar["low"]) >= float(atr) * self.min_atr_multiple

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

    def _target_price(self, direction: str, lvn_level: float, hvn_levels: list[float]) -> Optional[float]:
        if direction == "long":
            candidates = [level for level in hvn_levels if level > lvn_level]
            return min(candidates) if candidates else None
        candidates = [level for level in hvn_levels if level < lvn_level]
        return max(candidates) if candidates else None

    def _stop_price(self, direction: str, lvn_level: float, tick_size: float) -> float:
        buffer_points = self.stop_buffer_ticks * tick_size
        return lvn_level - buffer_points if direction == "long" else lvn_level + buffer_points


@dataclass
class ConfigResult:
    params: dict
    report: dict
    trades: list


def run_config(engine: BacktestEngine, params: dict, start_date: str | None, end_date: str | None) -> ConfigResult:
    strategy = LVNBreakout(**params)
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


def expand_grid(base: dict, grid: dict) -> list[dict]:
    keys = list(grid)
    out = []
    for values in product(*(grid[key] for key in keys)):
        out.append({**base, **dict(zip(keys, values))})
    return out


def run_full_optimization(args: argparse.Namespace) -> None:
    output = Path("output")
    output.mkdir(exist_ok=True)
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix, tick_data_dir=None)

    fixed = {
        "max_stop_ticks": 400,
        "min_target_ticks": 40,
        "max_entry_hour": 14,
        "earliest_entry_minutes": 15,
        "concavity_threshold": 0.1,
        "contracts": args.contracts,
    }
    phase1_configs = expand_grid(
        fixed,
        {
            "min_atr_multiple": [0.5, 0.8, 1.0, 1.5],
            "confirm_bars": [0, 1, 2, 3],
            "stop_buffer_ticks": [10, 20, 40],
            "smoothing_param": [0.3, 0.5],
        },
    )
    phase1_path = output / "lvn_phase1_sweep.csv"
    if phase1_path.exists():
        phase1 = pd.read_csv(phase1_path)
        print(f"phase1: loaded {len(phase1)} existing rows", flush=True)
    else:
        phase1 = run_many(engine, phase1_configs, TRAIN_START, TRAIN_END, "phase1")
        phase1.to_csv(phase1_path, index=False)

    phase2_configs = []
    for _, row in phase1.head(5).iterrows():
        base = extract_params(row)
        phase2_configs.extend(
            expand_grid(
                base,
                {
                    "max_stop_ticks": [200, 300, 400, 500],
                    "min_target_ticks": [20, 40, 80],
                    "max_entry_hour": [13, 14, 15],
                },
            )
        )
    phase2_path = output / "lvn_phase2_sweep.csv"
    if phase2_path.exists():
        phase2 = pd.read_csv(phase2_path)
        print(f"phase2: loaded {len(phase2)} existing rows", flush=True)
    else:
        phase2 = run_many(engine, phase2_configs, TRAIN_START, TRAIN_END, "phase2")
        phase2.to_csv(phase2_path, index=False)

    top_results = [run_config(engine, extract_params(row), TRAIN_START, TRAIN_END) for _, row in phase2.head(5).iterrows()]
    mc = monte_carlo_results(top_results)
    mc.to_csv(output / "lvn_monte_carlo.csv", index=False)

    survivors = mc[mc["survived"]].sort_values("train_total_pnl", ascending=False).head(3)
    holdout_rows = []
    holdout_trade_frames = []
    for idx, (_, row) in enumerate(survivors.iterrows(), start=1):
        params = json.loads(row["params_json"])
        holdout = run_config(engine, params, HOLDOUT_START, HOLDOUT_END)
        holdout_report = {f"holdout_{k}": v for k, v in holdout.report.items() if not isinstance(v, dict)}
        holdout_rows.append(
            {
                "config": f"Config {idx}",
                **params,
                "train_total_trades": row["train_total_trades"],
                "train_total_pnl": row["train_total_pnl"],
                "train_max_drawdown": row["train_max_drawdown"],
                **holdout_report,
                "verdict": verdict_for(holdout_report),
            }
        )
        if holdout.trades:
            frame = pd.DataFrame([asdict(trade) for trade in holdout.trades])
            frame.insert(0, "config", f"Config {idx}")
            holdout_trade_frames.append(frame)
    holdout_df = pd.DataFrame(holdout_rows)
    if holdout_trade_frames:
        pd.concat(holdout_trade_frames, ignore_index=True).to_csv(output / "lvn_holdout_trades.csv", index=False)
    else:
        pd.DataFrame().to_csv(output / "lvn_holdout_trades.csv", index=False)

    best_params = extract_params(phase2.iloc[0]) if not phase2.empty else LVNBreakout().get_params()
    training_best = run_config(engine, best_params, TRAIN_START, TRAIN_END)
    write_report(output, engine, best_params, phase1, phase2, mc, holdout_df, training_best)


def extract_params(row) -> dict:
    defaults = LVNBreakout().get_params()
    params = {}
    for key in defaults:
        value = row[key] if key in row else defaults[key]
        if key in {"confirm_bars", "stop_buffer_ticks", "max_stop_ticks", "min_target_ticks", "max_entry_hour", "earliest_entry_minutes", "contracts"}:
            value = int(value)
        else:
            value = float(value)
        params[key] = value
    return params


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
        rows.append(
            {
                "rank": idx,
                "params_json": json.dumps(result.params, sort_keys=True),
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
            }
        )
    return pd.DataFrame(rows)


def verdict_for(report: dict) -> str:
    total_pnl = float(report.get("holdout_total_pnl", 0.0))
    pnl_per_dd = float(report.get("holdout_pnl_per_dd", 0.0))
    trades = int(report.get("holdout_total_trades", 0))
    if total_pnl <= 0 or trades < 20:
        return "REJECT"
    if pnl_per_dd > 2:
        return "DEPLOY"
    return "PARK"


def write_report(
    output: Path,
    engine: BacktestEngine,
    best_params: dict,
    phase1: pd.DataFrame,
    phase2: pd.DataFrame,
    mc: pd.DataFrame,
    holdout: pd.DataFrame,
    training_best: ConfigResult,
) -> None:
    cross_stats = lvn_cross_stats(engine, best_params, TRAIN_START, TRAIN_END)
    train_trades = pd.DataFrame([asdict(trade) for trade in training_best.trades])
    holdout_trades_path = output / "lvn_holdout_trades.csv"
    holdout_trades = pd.read_csv(holdout_trades_path) if holdout_trades_path.exists() and holdout_trades_path.stat().st_size else pd.DataFrame()
    diagnostic_trades = first_config_trades(holdout_trades) if not holdout_trades.empty else train_trades
    verdict_summary = "REJECT" if holdout.empty else ", ".join(f"{row['config']}: {row['verdict']}" for _, row in holdout.iterrows())

    report = ["# LVN Breakout - Optimization Report", ""]
    report += ["## Setup", f"Training: {TRAIN_START} to {TRAIN_END}. Holdout: {HOLDOUT_START} to {HOLDOUT_END}.", ""]
    report += [
        "## LVN Cross Frequency",
        f"Average raw LVN crosses per Tuesday-Friday session: {cross_stats['avg_crosses_per_day']:.2f} across {cross_stats['eligible_days']} eligible sessions.",
        f"Total raw crosses counted with best Phase 2 settings: {cross_stats['total_crosses']}.",
        "",
    ]
    report += ["## Phase 1: Core Parameters", md_table(phase1, ["min_atr_multiple", "confirm_bars", "stop_buffer_ticks", "smoothing_param", "total_trades", "total_pnl", "win_rate", "max_drawdown", "pnl_per_dd"]), ""]
    report += ["## Phase 2: Risk and Timing Refinement", md_table(phase2, ["max_stop_ticks", "min_target_ticks", "max_entry_hour", "total_trades", "total_pnl", "win_rate", "max_drawdown", "pnl_per_dd"]), ""]
    report += ["## Monte Carlo Survival", md_table(mc, ["rank", "train_total_trades", "train_total_pnl", "train_max_drawdown", "mc_median_dd", "mc_95th_dd", "subset_stability_pct", "survived"], n=10), ""]
    report += ["## Holdout Validation", md_table(holdout, ["config", "train_total_trades", "train_total_pnl", "train_max_drawdown", "holdout_total_trades", "holdout_total_pnl", "holdout_max_drawdown", "holdout_pnl_per_dd", "verdict"], n=10), ""]
    report += ["## Training vs Holdout", training_comparison(training_best, holdout), ""]
    report += ["## Day-of-Week Breakdown", md_table(day_of_week_breakdown(diagnostic_trades), ["day", "trades", "total_pnl", "win_rate", "avg_pnl"], n=10), ""]
    report += ["## Trade Diagnostics", trade_diagnostics(diagnostic_trades), ""]
    report += ["## Best Parameters", "```json", json.dumps(best_params, indent=2, sort_keys=True), "```", ""]
    report += ["## Verdict", verdict_summary, ""]
    (output / "lvn_optimization_report.md").write_text("\n".join(report))


def lvn_cross_stats(engine: BacktestEngine, params: dict, start_date: str, end_date: str) -> dict:
    strategy = LVNBreakout(**params)
    start = engine._normalize_run_date(start_date)
    end = engine._normalize_run_date(end_date)
    total_crosses = 0
    eligible_days = 0
    for current_date in engine.daily_bars.index:
        if current_date < start or current_date > end or current_date.dayofweek not in {1, 2, 3, 4}:
            continue
        session_bars = engine.session_bars_by_date.get(current_date, pd.DataFrame())
        if session_bars.empty:
            continue
        context = {
            "tick_size": engine.spec["tick_size"],
            **engine.microstructure_contexts.get(current_date, {}),
        }
        total_crosses += strategy.count_raw_crosses(current_date, session_bars, context)
        eligible_days += 1
    return {
        "total_crosses": total_crosses,
        "eligible_days": eligible_days,
        "avg_crosses_per_day": float(total_crosses / eligible_days) if eligible_days else 0.0,
    }


def first_config_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty or "config" not in trades.columns:
        return trades
    first_config = trades.iloc[0]["config"]
    return trades[trades["config"] == first_config].copy()


def training_comparison(training_best: ConfigResult, holdout: pd.DataFrame) -> str:
    train = training_best.report
    if holdout.empty:
        return f"Best training config made ${train['total_pnl']:,.2f} over {train['total_trades']} trades. No Monte Carlo survivor reached holdout."
    first = holdout.iloc[0]
    return (
        f"Best survivor training P&L was ${first['train_total_pnl']:,.2f} over {int(first['train_total_trades'])} trades; "
        f"holdout P&L was ${first['holdout_total_pnl']:,.2f} over {int(first['holdout_total_trades'])} trades."
    )


def day_of_week_breakdown(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["day", "trades", "total_pnl", "win_rate", "avg_pnl"])
    df = trades.copy()
    df["day"] = pd.to_datetime(df["date"]).dt.day_name()
    grouped = df.groupby("day", sort=False)["pnl_dollars"]
    out = grouped.agg(trades="count", total_pnl="sum", avg_pnl="mean").reset_index()
    wins = df.assign(win=df["pnl_dollars"].astype(float) > 0).groupby("day", sort=False)["win"].mean() * 100
    out["win_rate"] = out["day"].map(wins)
    order = {"Tuesday": 0, "Wednesday": 1, "Thursday": 2, "Friday": 3}
    return out.sort_values("day", key=lambda s: s.map(order)).reset_index(drop=True)


def trade_diagnostics(trades: pd.DataFrame) -> str:
    if trades.empty:
        return "No trades available for diagnostics."
    df = trades.copy()
    entry = pd.to_datetime(df["entry_time"], utc=True)
    exit_ = pd.to_datetime(df["exit_time"], utc=True)
    avg_minutes = float((exit_ - entry).dt.total_seconds().mean() / 60)
    target_hit_rate = float((df["exit_reason"] == "target").mean() * 100)
    stop_rate = float((df["exit_reason"] == "stop").mean() * 100)
    return (
        f"Average trade duration: {avg_minutes:.1f} minutes. "
        f"Edge-to-edge HVN target hit rate: {target_hit_rate:.2f}%. Stop hit rate: {stop_rate:.2f}%."
    )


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LVN breakout strategy.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--full-optimization", action="store_true")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.full_optimization:
        run_full_optimization(args)
        return
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix, tick_data_dir=None)
    strategy = LVNBreakout(contracts=args.contracts)
    engine.run(strategy, start_date=args.start_date, end_date=args.end_date)
    engine.print_report()
    export_path = args.export or "output/lvn_trades.csv"
    engine.export_trades(export_path)
    print(f"Saved trades to {export_path}")


if __name__ == "__main__":
    main()
