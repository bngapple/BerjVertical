import unittest

import pandas as pd

from engine import BacktestEngine, Signal, Strategy


class DummyStrategy(Strategy):
    def name(self):
        return "Dummy"

    def get_params(self):
        return {}

    def evaluate(self, date, session_bars, context):
        return None


def session_bars():
    rows = [
        {"timestamp": pd.Timestamp("2024-01-02 10:30", tz="America/New_York"), "open": 100.0, "high": 103.0, "low": 99.0, "close": 102.0},
        {"timestamp": pd.Timestamp("2024-01-02 10:31", tz="America/New_York"), "open": 102.0, "high": 102.5, "low": 100.5, "close": 101.0},
    ]
    return pd.DataFrame(rows)


class TestEngineStopManager(unittest.TestCase):
    def test_stop_manager_can_tighten_stop_during_simulation(self):
        def stop_manager(stop_price, entry_price, bar, entry_time):
            if float(bar["high"]) >= entry_price + 2:
                return max(stop_price, entry_price + 1)
            return stop_price

        engine = BacktestEngine("MNQ")
        signal = Signal(
            direction="long",
            entry_price=100.0,
            stop_price=95.0,
            target_price=None,
            metadata={"entry_bar_time": pd.Timestamp("2024-01-02 10:30", tz="America/New_York"), "stop_manager": stop_manager},
        )

        trade = engine._simulate_trade(pd.Timestamp("2024-01-02", tz="America/New_York"), signal, session_bars(), DummyStrategy())

        self.assertEqual(trade.exit_reason, "stop")
        self.assertEqual(trade.exit_price, 101.0)
        self.assertEqual(trade.pnl_ticks, 4.0)


if __name__ == "__main__":
    unittest.main()
