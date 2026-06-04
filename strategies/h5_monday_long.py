from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine, Signal, Strategy, sweep  # noqa: E402


class H5MondayLong(Strategy):
    def __init__(
        self,
        stop_ticks: int = 500,
        gap_skip_ticks: float = 227.0,
        range_threshold: float = 1002.35,
        vix_threshold: float = 23.44,
        range_lookback: int = 20,
        vix_lookback: int = 5,
        contracts: int = 1,
    ):
        self.stop_ticks = stop_ticks
        self.gap_skip_ticks = gap_skip_ticks
        self.range_threshold = range_threshold
        self.vix_threshold = vix_threshold
        self.range_lookback = range_lookback
        self.vix_lookback = vix_lookback
        self.contracts = contracts

    def name(self) -> str:
        return "H5MondayLong"

    def get_params(self) -> dict:
        return {
            "stop_ticks": self.stop_ticks,
            "gap_skip_ticks": self.gap_skip_ticks,
            "range_threshold": self.range_threshold,
            "vix_threshold": self.vix_threshold,
            "range_lookback": self.range_lookback,
            "vix_lookback": self.vix_lookback,
            "contracts": self.contracts,
        }

    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        current_date = pd.Timestamp(date)
        if current_date.dayofweek != 0 or session_bars.empty:
            return None

        tick_size = float(context["tick_size"])
        entry_price = float(session_bars.iloc[0]["open"])
        gap_ticks = (entry_price - float(context["prev_close"])) / tick_size
        if gap_ticks >= self.gap_skip_ticks:
            return None

        if self._high_volatility_regime(current_date, context):
            return None

        return Signal(
            direction="long",
            entry_price=entry_price,
            stop_price=entry_price - (self.stop_ticks * tick_size),
            target_price=None,
            contracts=self.contracts,
            metadata={"gap_ticks": gap_ticks},
        )

    def _high_volatility_regime(self, date: pd.Timestamp, context: dict) -> bool:
        daily_bars = context["daily_bars"]
        vix = context.get("vix")
        if daily_bars is None or len(daily_bars) < self.range_lookback or vix is None or vix.empty:
            return False

        avg_range = daily_bars["range_ticks"].tail(self.range_lookback).mean()
        vix_to_date = vix.loc[vix.index <= date.tz_localize(None)].tail(self.vix_lookback)
        if len(vix_to_date) < self.vix_lookback:
            return False

        avg_vix = vix_to_date["Close"].mean()
        return bool(avg_range >= self.range_threshold and avg_vix >= self.vix_threshold)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the H5 Monday Long strategy.")
    parser.add_argument("--bars", default="data/mnq_1m.csv", help="Path to 1-minute bars CSV.")
    parser.add_argument("--vix", default="data/vix_daily.csv", help="Path to VIX daily CSV.")
    parser.add_argument("--instrument", default="MNQ", help="Instrument code: MNQ, NQ, M2K, MES.")
    parser.add_argument("--contracts", type=int, default=1, help="Number of contracts.")
    parser.add_argument("--sweep", action="store_true", help="Run parameter sweep instead of a single backtest.")
    parser.add_argument("--export", help="Optional trade CSV export path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix)

    if args.sweep:
        results = sweep(
            engine,
            H5MondayLong,
            {
                "stop_ticks": [300, 400, 500, 600, 700, 800],
                "gap_skip_ticks": [150, 200, 227, 250, 300, 350],
            },
            fixed_params={"contracts": args.contracts},
        )
        output_path = Path("output/h5_sweep_results.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print("\nTop 10 configurations")
        print(results.head(10).to_string(index=False))
        print(f"\nSaved sweep results to {output_path}")
        return

    strategy = H5MondayLong(contracts=args.contracts)
    engine.run(strategy)
    engine.print_report()
    if args.export:
        engine.export_trades(args.export)
        print(f"\nSaved trades to {args.export}")


if __name__ == "__main__":
    main()
