from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine, Signal, Strategy, sweep  # noqa: E402


class NakedPocMagnet(Strategy):
    def __init__(
        self,
        stop_ticks: int = 400,
        lookback_days: int = 20,
        max_distance_ticks: int = 150,
        min_distance_ticks: int = 20,
        max_trend_prob: float = 0.55,
        min_poc_age_days: int = 2,
        contracts: int = 1,
    ):
        self.stop_ticks = stop_ticks
        self.lookback_days = lookback_days
        self.max_distance_ticks = max_distance_ticks
        self.min_distance_ticks = min_distance_ticks
        self.max_trend_prob = max_trend_prob
        self.min_poc_age_days = min_poc_age_days
        self.contracts = contracts

    def name(self) -> str:
        return "NakedPocMagnet"

    def get_params(self) -> dict:
        return {
            "stop_ticks": self.stop_ticks,
            "lookback_days": self.lookback_days,
            "max_distance_ticks": self.max_distance_ticks,
            "min_distance_ticks": self.min_distance_ticks,
            "max_trend_prob": self.max_trend_prob,
            "min_poc_age_days": self.min_poc_age_days,
            "contracts": self.contracts,
        }

    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        if session_bars.empty:
            return None

        daily_bars = context.get("daily_bars")
        if daily_bars is None or daily_bars.empty or "poc" not in daily_bars.columns:
            return None

        trend_prob = _normalize_probability(context.get("auction", {}).get("trend_day_probability", 1.0))
        if trend_prob > self.max_trend_prob:
            return None

        tick_size = float(context.get("tick_size", 0.25))
        entry = float(session_bars.iloc[0]["open"])
        candidates = self._naked_pocs(daily_bars, entry, tick_size)
        if not candidates:
            return None

        nearest = min(candidates, key=lambda item: item["distance_ticks"])
        target = float(nearest["poc"])
        if target > entry:
            return Signal(
                direction="long",
                entry_price=entry,
                stop_price=entry - (self.stop_ticks * tick_size),
                target_price=target,
                contracts=self.contracts,
                metadata={"naked_poc_date": nearest["date"], "naked_poc_age_days": nearest["age_days"]},
            )
        if target < entry:
            return Signal(
                direction="short",
                entry_price=entry,
                stop_price=entry + (self.stop_ticks * tick_size),
                target_price=target,
                contracts=self.contracts,
                metadata={"naked_poc_date": nearest["date"], "naked_poc_age_days": nearest["age_days"]},
            )
        return None

    def _naked_pocs(self, daily_bars: pd.DataFrame, entry: float, tick_size: float) -> list[dict]:
        candidates = []
        lookback = daily_bars.tail(self.lookback_days)
        all_dates = list(daily_bars.index)
        for poc_date, row in lookback.iterrows():
            poc = row.get("poc")
            if pd.isna(poc):
                continue
            poc = float(poc)
            age_days = len([date for date in all_dates if date > poc_date])
            if age_days < self.min_poc_age_days:
                continue
            distance_ticks = abs(poc - entry) / tick_size
            if distance_ticks < self.min_distance_ticks or distance_ticks > self.max_distance_ticks:
                continue
            subsequent = daily_bars.loc[daily_bars.index > poc_date]
            filled = ((subsequent["low"] <= poc) & (subsequent["high"] >= poc)).any()
            if filled:
                continue
            candidates.append({
                "date": pd.Timestamp(poc_date).date().isoformat(),
                "poc": poc,
                "age_days": age_days,
                "distance_ticks": distance_ticks,
            })
        return candidates


def _normalize_probability(value: float) -> float:
    value = float(value)
    return value / 100.0 if value > 1.0 else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Naked POC Magnet strategy.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--export")
    parser.add_argument("--stop-ticks", type=int, default=400)
    parser.add_argument("--lookback-days", type=int, default=20)
    parser.add_argument("--max-distance-ticks", type=int, default=150)
    parser.add_argument("--min-distance-ticks", type=int, default=20)
    parser.add_argument("--max-trend-prob", type=float, default=0.55)
    parser.add_argument("--min-poc-age-days", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix)

    if args.sweep:
        results = sweep(
            DateFilteredEngine(engine, args.start_date, args.end_date),
            NakedPocMagnet,
            {
                "stop_ticks": [200, 300, 400, 500, 600],
                "max_distance_ticks": [100, 150, 200, 300],
                "min_poc_age_days": [1, 2, 3, 5],
                "max_trend_prob": [0.45, 0.55, 0.65],
            },
            fixed_params={"contracts": args.contracts, "lookback_days": 20, "min_distance_ticks": 20},
        )
        output_path = Path("output/naked_poc_sweep_train.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(results.head(10).to_string(index=False))
        print(f"Saved sweep results to {output_path}")
        return

    strategy = NakedPocMagnet(
        stop_ticks=args.stop_ticks,
        lookback_days=args.lookback_days,
        max_distance_ticks=args.max_distance_ticks,
        min_distance_ticks=args.min_distance_ticks,
        max_trend_prob=args.max_trend_prob,
        min_poc_age_days=args.min_poc_age_days,
        contracts=args.contracts,
    )
    engine.run(strategy, start_date=args.start_date, end_date=args.end_date)
    engine.print_report()
    if args.export:
        engine.export_trades(args.export)
        print(f"Saved trades to {args.export}")


class DateFilteredEngine:
    def __init__(self, engine: BacktestEngine, start_date, end_date):
        self.engine = engine
        self.start_date = start_date
        self.end_date = end_date

    def run(self, strategy):
        return self.engine.run(strategy, start_date=self.start_date, end_date=self.end_date)

    def report(self):
        return self.engine.report()


if __name__ == "__main__":
    main()
