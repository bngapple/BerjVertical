from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine, Signal, Strategy, sweep  # noqa: E402


class CompositePocGravity(Strategy):
    def __init__(
        self,
        stop_ticks: int = 500,
        min_distance_ticks: int = 200,
        target_pct: float = 0.50,
        require_balanced_profile: bool = True,
        max_trend_prob: float = 0.50,
        contracts: int = 1,
    ):
        self.stop_ticks = stop_ticks
        self.min_distance_ticks = min_distance_ticks
        self.target_pct = target_pct
        self.require_balanced_profile = require_balanced_profile
        self.max_trend_prob = max_trend_prob
        self.contracts = contracts

    def name(self) -> str:
        return "CompositePocGravity"

    def get_params(self) -> dict:
        return {
            "stop_ticks": self.stop_ticks,
            "min_distance_ticks": self.min_distance_ticks,
            "target_pct": self.target_pct,
            "require_balanced_profile": self.require_balanced_profile,
            "max_trend_prob": self.max_trend_prob,
            "contracts": self.contracts,
        }

    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        if session_bars.empty:
            return None

        composite = context.get("composite_profile", {})
        market = context.get("market_profile", {})
        auction = context.get("auction", {})
        composite_poc = composite.get("poc")
        profile_shape = market.get("profile_shape")
        trend_prob = _normalize_probability(auction.get("trend_day_probability", 1.0))
        tick_size = float(context.get("tick_size", 0.25))
        if composite_poc is None or profile_shape is None:
            return None
        if trend_prob >= self.max_trend_prob:
            return None
        if self.require_balanced_profile and profile_shape not in {"D", "B"}:
            return None

        entry = float(session_bars.iloc[0]["open"])
        composite_poc = float(composite_poc)
        distance_ticks = abs(composite_poc - entry) / tick_size
        if distance_ticks < self.min_distance_ticks:
            return None

        if entry < composite_poc:
            if profile_shape == "P":
                return None
            return Signal(
                direction="long",
                entry_price=entry,
                stop_price=entry - (self.stop_ticks * tick_size),
                target_price=entry + ((composite_poc - entry) * self.target_pct),
                contracts=self.contracts,
            )

        if entry > composite_poc:
            if profile_shape == "b":
                return None
            return Signal(
                direction="short",
                entry_price=entry,
                stop_price=entry + (self.stop_ticks * tick_size),
                target_price=entry - ((entry - composite_poc) * self.target_pct),
                contracts=self.contracts,
            )

        return None


def _normalize_probability(value: float) -> float:
    value = float(value)
    return value / 100.0 if value > 1.0 else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Composite POC Gravity.")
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
            CompositePocGravity,
            {
                "stop_ticks": [300, 400, 500, 600, 700],
                "min_distance_ticks": [100, 150, 200, 250, 300],
                "target_pct": [0.30, 0.50, 0.70, 1.00],
            },
            fixed_params={"contracts": args.contracts, "require_balanced_profile": True},
        )
        output_path = Path("output/composite_poc_sweep.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)
        print(results.head(10).to_string(index=False))
        print(f"Saved sweep results to {output_path}")
        return

    strategy = CompositePocGravity(contracts=args.contracts)
    engine.run(strategy)
    engine.print_report()
    export_path = args.export or "output/composite_poc_trades.csv"
    engine.export_trades(export_path)
    print(f"Saved trades to {export_path}")


if __name__ == "__main__":
    main()
