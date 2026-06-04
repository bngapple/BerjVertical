import unittest

import pandas as pd

from microstructure import MicrostructureCache


def sample_bars():
    rows = []
    for day, base, volume in [("2024-01-02", 100.0, 100), ("2024-01-03", 102.0, 200), ("2024-01-04", 101.0, 150)]:
        for minute, offset in [("09:30", 0.0), ("09:45", 0.5), ("10:00", 1.0), ("10:30", -0.25), ("16:29", 0.75), ("16:30", 0.25)]:
            price = base + offset
            rows.append(
                {
                    "timestamp": pd.Timestamp(f"{day} {minute}", tz="America/New_York"),
                    "open": price,
                    "high": price + 0.5,
                    "low": price - 0.5,
                    "close": price + 0.25,
                    "volume": volume,
                }
            )
    return pd.DataFrame(rows)


class TestMicrostructureCache(unittest.TestCase):
    def setUp(self):
        self.cache = MicrostructureCache(sample_bars(), tick_size=0.25)
        self.date = pd.Timestamp("2024-01-03", tz="America/New_York").normalize()
        self.bars = self.cache.session_bars[self.date]

    def test_volume_profile_sanity(self):
        profile = self.cache.daily_profile(self.date)
        self.assertGreaterEqual(profile["poc"], float(self.bars["low"].min()))
        self.assertLessEqual(profile["poc"], float(self.bars["high"].max()))
        self.assertGreaterEqual(profile["vah"], profile["poc"])
        self.assertGreaterEqual(profile["poc"], profile["val"])
        self.assertGreaterEqual(profile["va_volume_pct"], 70.0)

    def test_market_profile_sanity(self):
        market = self.cache.daily_market[self.date]
        ib = market["initial_balance"]
        self.assertLessEqual(ib["high"], float(self.bars["high"].max()))
        self.assertGreaterEqual(ib["low"], float(self.bars["low"].min()))
        self.assertEqual(
            sum(market["tpo_counts"].values()),
            sum(len(letters) for letters in market["letters"].values()),
        )

    def test_vwap_sanity(self):
        vwap = self.cache.daily_vwap[self.date]
        self.assertGreaterEqual(vwap["vwap"], float(self.bars["low"].min()))
        self.assertLessEqual(vwap["vwap"], float(self.bars["high"].max()))
        self.assertEqual(len(vwap["vwap_series"]), len(self.bars))

    def test_gap_sanity(self):
        session = self.cache.daily_session[self.date]
        if session["gap"] > 0:
            self.assertEqual(session["gap_type"], "gap_up")
        elif session["gap"] < 0:
            self.assertEqual(session["gap_type"], "gap_down")

    def test_developing_profile_matches_daily_at_close(self):
        daily = self.cache.daily_profile(self.date)
        developing = self.cache.developing_profile(self.date, "16:30")
        self.assertEqual(developing["profile"], daily["profile"])
        self.assertEqual(developing["poc"], daily["poc"])
        self.assertEqual(developing["vah"], daily["vah"])
        self.assertEqual(developing["val"], daily["val"])

    def test_context_contains_expected_keys(self):
        context = self.cache.get_context(self.date)
        for key in ["volume_profile", "market_profile", "vwap", "session", "volume", "auction", "composite_profile"]:
            self.assertIn(key, context)


if __name__ == "__main__":
    unittest.main()
