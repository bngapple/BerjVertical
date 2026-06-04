from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine, Signal, Strategy, sweep  # noqa: E402


class ValueAreaMeanReversion(Strategy):
    def __init__(
        self,
        stop_ticks: int = 400,
        min_va_distance_ticks: int = 20,
        min_poc_distance_ticks: int = 40,
        max_trend_prob: float = 0.45,
        contracts: int = 1,
    ):
        self.stop_ticks = stop_ticks
        self.min_va_distance_ticks = min_va_distance_ticks
        self.min_poc_distance_ticks = min_poc_distance_ticks
        self.max_trend_prob = max_trend_prob
        self.contracts = contracts

    def name(self) -> str:
        return "ValueAreaMeanReversion"

    def get_params(self) -> dict:
        return {
            "stop_ticks": self.stop_ticks,
            "min_va_distance_ticks": self.min_va_distance_ticks,
            "min_poc_distance_ticks": self.min_poc_distance_ticks,
            "max_trend_prob": self.max_trend_prob,
            "contracts": self.contracts,
        }

    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        if session_bars.empty:
            return None

        session = context.get("session", {})
        profile = context.get("volume_profile", {})
        auction = context.get("auction", {})
        tick_size = float(context.get("tick_size", 0.25))

        prev_vah = session.get("prev_vah")
        prev_val = session.get("prev_val")
        prev_poc = profile.get("poc") or session.get("prev_poc")
        trend_prob = _normalize_probability(auction.get("trend_day_probability", 1.0))
        if any(value is None for value in (prev_vah, prev_val, prev_poc)):
            return None
        if trend_prob >= self.max_trend_prob:
            return None

        entry = float(session_bars.iloc[0]["open"])
        prev_vah = float(prev_vah)
        prev_val = float(prev_val)
        prev_poc = float(prev_poc)

        if entry < prev_val:
            va_distance = (prev_val - entry) / tick_size
            poc_distance = (prev_poc - entry) / tick_size
            if va_distance < self.min_va_distance_ticks or poc_distance < self.min_poc_distance_ticks:
                return None
            return Signal(
                direction="long",
                entry_price=entry,
                stop_price=entry - (self.stop_ticks * tick_size),
                target_price=prev_poc,
                contracts=self.contracts,
            )

        if entry > prev_vah:
            va_distance = (entry - prev_vah) / tick_size
            poc_distance = (entry - prev_poc) / tick_size
            if va_distance < self.min_va_distance_ticks or poc_distance < self.min_poc_distance_ticks:
                return None
            return Signal(
                direction="short",
                entry_price=entry,
                stop_price=entry + (self.stop_ticks * tick_size),
                target_price=prev_poc,
                contracts=self.contracts,
            )

        return None


def _normalize_probability(value: float) -> float:
    value = float(value)
    return value / 100.0 if value > 1.0 else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Value Area Mean Reversion.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--export")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix)

    if args.sweep:
        results = sweep(
            engine,
            ValueAreaMeanReversion,
            {
                "stop_ticks": [200, 300, 400, 500, 600],
                "min_va_distance_ticks": [10, 20, 40, 60],
                "max_trend_prob": [0.35, 0.45, 0.55, 0.65],
            },
            fixed_params={"contracts": args.contracts},
        )
        output_path = Path("output/va_reversion_sweep.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(results.head(10).to_string(index=False))
        print(f"Saved sweep results to {output_path}")
        return

    strategy = ValueAreaMeanReversion(contracts=args.contracts)
    engine.run(strategy)
    engine.print_report()
    export_path = args.export or "output/va_reversion_trades.csv"
    engine.export_trades(export_path)
    print(f"Saved trades to {export_path}")


if __name__ == "__main__":
    main()
