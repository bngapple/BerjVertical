from __future__ import annotations

from collections import defaultdict
from datetime import time
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd


PERIOD_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class MicrostructureCache:
    def __init__(self, bars_df: pd.DataFrame, tick_size: float = 0.25, rth_start: time = time(9, 30), rth_end: time = time(16, 30)):
        self.tick_size = tick_size
        self.rth_start = rth_start
        self.rth_end = rth_end
        self.daily_profiles: dict[pd.Timestamp, dict[str, Any]] = {}
        self.daily_market: dict[pd.Timestamp, dict[str, Any]] = {}
        self.daily_vwap: dict[pd.Timestamp, dict[str, Any]] = {}
        self.daily_session: dict[pd.Timestamp, dict[str, Any]] = {}
        self.daily_volume: dict[pd.Timestamp, dict[str, Any]] = {}
        self.daily_auction: dict[pd.Timestamp, dict[str, Any]] = {}

        bars = self._prepare_bars(bars_df)
        self.bars = bars
        self.dates = list(bars.groupby("date", sort=True).groups.keys()) if not bars.empty else []
        self.session_bars = {date: group.copy() for date, group in bars.groupby("date", sort=True)}
        self._precompute()

    def daily_profile(self, date) -> dict[str, Any]:
        return self.daily_profiles.get(self._normalize_date(date), _empty_volume_profile())

    def weekly_profile(self, date) -> dict[str, Any]:
        current = self._normalize_date(date)
        if current not in self.session_bars:
            return _empty_volume_profile()
        week_start = current - pd.Timedelta(days=current.weekday())
        week_end = week_start + pd.Timedelta(days=4)
        dates = [d for d in self.dates if week_start <= d <= week_end]
        return self._volume_profile_from_dates(dates)

    def composite_profile(self, date, lookback_days: int = 5) -> dict[str, Any]:
        current = self._normalize_date(date)
        prior_dates = [d for d in self.dates if d < current][-lookback_days:]
        return self._volume_profile_from_dates(prior_dates)

    def developing_profile(self, date, through_time) -> dict[str, Any]:
        current = self._normalize_date(date)
        bars = self.session_bars.get(current)
        if bars is None or bars.empty:
            return _empty_volume_profile()
        cutoff = pd.to_datetime(str(through_time)).time() if not isinstance(through_time, time) else through_time
        return self._volume_profile_from_bars(bars[bars["time"] <= cutoff])

    def get_context(self, date, lookback_days: int = 5) -> dict[str, Any]:
        current = self._normalize_date(date)
        prev = self._previous_date(current)
        prev_profile = self.daily_profiles.get(prev, _empty_volume_profile())
        prev_market = self.daily_market.get(prev, _empty_market_profile())
        prev_vwap = self.daily_vwap.get(prev, _empty_vwap())
        composite = self.composite_profile(current, lookback_days)

        return {
            "volume_profile": _compact_profile(prev_profile),
            "market_profile": _compact_market(prev_market),
            "vwap": _compact_vwap(prev_vwap),
            "session": self.daily_session.get(current, _empty_session()),
            "volume": self.daily_volume.get(current, _empty_volume_analytics()),
            "auction": self.daily_auction.get(current, _empty_auction()),
            "composite_profile": _compact_profile(composite),
            "spline_levels": spline_profile_levels(composite),
        }

    def _prepare_bars(self, bars_df: pd.DataFrame) -> pd.DataFrame:
        if bars_df.empty:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "date", "time"])
        bars = bars_df.copy()
        bars["timestamp"] = pd.to_datetime(bars["timestamp"])
        if bars["timestamp"].dt.tz is None:
            bars["timestamp"] = bars["timestamp"].dt.tz_localize("America/New_York")
        if "date" not in bars.columns:
            bars["date"] = bars["timestamp"].dt.normalize()
        if "time" not in bars.columns:
            bars["time"] = bars["timestamp"].dt.time
        bars = bars[(bars["time"] >= self.rth_start) & (bars["time"] <= self.rth_end)].copy()
        return bars.sort_values("timestamp").reset_index(drop=True)

    def _precompute(self) -> None:
        ib_ranges: list[float] = []
        daily_volumes: list[float] = []
        for current in self.dates:
            bars = self.session_bars[current]
            self.daily_profiles[current] = self._volume_profile_from_bars(bars)
            self.daily_market[current] = self._market_profile_from_bars(bars)
            self.daily_vwap[current] = self._vwap_from_bars(bars)
            self.daily_session[current] = self._session_structure(current)
            self.daily_volume[current] = self._volume_analytics(current, ib_ranges, daily_volumes)

            ib_range = self.daily_market[current]["initial_balance"]["range"]
            avg_ib = float(np.mean(ib_ranges[-20:])) if ib_ranges else 0.0
            self.daily_market[current]["initial_balance"]["ib_width_vs_avg"] = ib_range / avg_ib if avg_ib else None
            ib_ranges.append(ib_range)
            daily_volumes.append(float(bars["volume"].sum()))

        self._add_anchored_vwaps()
        for current in self.dates:
            self.daily_auction[current] = self._auction_metrics(current)

    def _volume_profile_from_dates(self, dates: list[pd.Timestamp]) -> dict[str, Any]:
        if not dates:
            return _empty_volume_profile()
        bars = pd.concat([self.session_bars[d] for d in dates if d in self.session_bars], ignore_index=True)
        return self._volume_profile_from_bars(bars)

    def _volume_profile_from_bars(self, bars: pd.DataFrame) -> dict[str, Any]:
        if bars.empty:
            return _empty_volume_profile()

        volume_by_tick: dict[int, float] = defaultdict(float)
        total_volume = 0.0
        for low, high, volume in bars[["low", "high", "volume"]].itertuples(index=False, name=None):
            low_tick = self._price_to_tick(float(low))
            high_tick = self._price_to_tick(float(high))
            if high_tick < low_tick:
                low_tick, high_tick = high_tick, low_tick
            volume = float(volume)
            total_volume += volume
            tick_count = high_tick - low_tick + 1
            bucket_volume = volume / tick_count if tick_count else volume
            for tick in range(low_tick, high_tick + 1):
                volume_by_tick[tick] += bucket_volume

        return self._profile_from_tick_volume(volume_by_tick, total_volume)

    def _profile_from_tick_volume(self, volume_by_tick: dict[int, float], total_volume: float | None = None) -> dict[str, Any]:
        if not volume_by_tick:
            return _empty_volume_profile()
        total = float(total_volume if total_volume is not None else sum(volume_by_tick.values()))
        sorted_ticks = sorted(volume_by_tick)
        poc_tick = max(sorted_ticks, key=lambda tick: volume_by_tick[tick])
        value_ticks, va_pct = self._value_area(volume_by_tick, sorted_ticks, poc_tick, total)
        volumes = np.array([volume_by_tick[tick] for tick in sorted_ticks], dtype=float)
        median_volume = float(np.median(volumes)) if len(volumes) else 0.0

        return {
            "profile": {self._tick_to_price(tick): float(volume_by_tick[tick]) for tick in sorted_ticks},
            "poc": self._tick_to_price(poc_tick),
            "poc_volume": float(volume_by_tick[poc_tick]),
            "vah": self._tick_to_price(max(value_ticks)),
            "val": self._tick_to_price(min(value_ticks)),
            "va_volume_pct": va_pct,
            "hvn": [self._tick_to_price(tick) for tick in sorted_ticks if median_volume and volume_by_tick[tick] > 1.5 * median_volume],
            "lvn": [self._tick_to_price(tick) for tick in sorted_ticks if median_volume and volume_by_tick[tick] < 0.5 * median_volume],
            "total_volume": total,
        }

    def _value_area(self, volume_by_tick: dict[int, float], sorted_ticks: list[int], poc_tick: int, total_volume: float) -> tuple[set[int], float]:
        if total_volume <= 0:
            return {poc_tick}, 0.0
        included = {poc_tick}
        cumulative = float(volume_by_tick[poc_tick])
        poc_idx = sorted_ticks.index(poc_tick)
        lower_idx = poc_idx - 1
        upper_idx = poc_idx + 1
        target = total_volume * 0.70

        while cumulative < target and (lower_idx >= 0 or upper_idx < len(sorted_ticks)):
            lower_volume = volume_by_tick[sorted_ticks[lower_idx]] if lower_idx >= 0 else -1.0
            upper_volume = volume_by_tick[sorted_ticks[upper_idx]] if upper_idx < len(sorted_ticks) else -1.0
            if upper_volume >= lower_volume:
                tick = sorted_ticks[upper_idx]
                upper_idx += 1
            else:
                tick = sorted_ticks[lower_idx]
                lower_idx -= 1
            included.add(tick)
            cumulative += float(volume_by_tick[tick])

        return included, float(cumulative / total_volume * 100)

    def _market_profile_from_bars(self, bars: pd.DataFrame) -> dict[str, Any]:
        if bars.empty:
            return _empty_market_profile()
        period_stats = self._period_stats(bars)
        letters_by_tick: dict[int, list[str]] = defaultdict(list)
        for idx, stats in period_stats.items():
            label = PERIOD_LABELS[idx]
            low_tick = self._price_to_tick(stats["low"])
            high_tick = self._price_to_tick(stats["high"])
            for tick in range(low_tick, high_tick + 1):
                letters_by_tick[tick].append(label)

        tpo_counts = {tick: len(letters) for tick, letters in letters_by_tick.items()}
        if not tpo_counts:
            return _empty_market_profile()

        tpo_poc_tick = max(tpo_counts, key=lambda tick: tpo_counts[tick])
        session_high_tick = self._price_to_tick(float(bars["high"].max()))
        session_low_tick = self._price_to_tick(float(bars["low"].min()))
        ib = self._initial_balance(period_stats)
        extension = self._range_extension(period_stats, ib)

        return {
            "tpo_counts": {self._tick_to_price(tick): int(count) for tick, count in sorted(tpo_counts.items())},
            "tpo_poc": self._tick_to_price(tpo_poc_tick),
            "letters": {self._tick_to_price(tick): letters for tick, letters in sorted(letters_by_tick.items())},
            "initial_balance": ib,
            "range_extension": extension,
            "profile_shape": self._profile_shape(tpo_counts, tpo_poc_tick),
            "single_prints": [self._tick_to_price(tick) for tick, count in sorted(tpo_counts.items()) if count == 1],
            "poor_high": tpo_counts.get(session_high_tick, 0) >= 3,
            "poor_low": tpo_counts.get(session_low_tick, 0) >= 3,
            "excess_high": tpo_counts.get(session_high_tick, 0) == 1,
            "excess_low": tpo_counts.get(session_low_tick, 0) == 1,
            "rotation_factor": self._rotation_factor(period_stats),
        }

    def _period_stats(self, bars: pd.DataFrame) -> dict[int, dict[str, float]]:
        stats: dict[int, dict[str, float]] = {}
        start_minutes = self.rth_start.hour * 60 + self.rth_start.minute
        for row in bars.itertuples(index=False):
            minutes = row.timestamp.hour * 60 + row.timestamp.minute
            idx = int((minutes - start_minutes) // 30)
            if idx < 0:
                continue
            idx = min(idx, 13)
            if idx not in stats:
                stats[idx] = {"high": float(row.high), "low": float(row.low), "volume": 0.0}
            stats[idx]["high"] = max(stats[idx]["high"], float(row.high))
            stats[idx]["low"] = min(stats[idx]["low"], float(row.low))
            stats[idx]["volume"] += float(row.volume)
        return stats

    def _initial_balance(self, period_stats: dict[int, dict[str, float]]) -> dict[str, float | None]:
        ib_periods = [period_stats[idx] for idx in (0, 1) if idx in period_stats]
        if not ib_periods:
            return {"high": None, "low": None, "range": 0.0, "range_ticks": 0.0, "ib_width_vs_avg": None}
        high = max(period["high"] for period in ib_periods)
        low = min(period["low"] for period in ib_periods)
        ib_range = high - low
        return {"high": high, "low": low, "range": ib_range, "range_ticks": ib_range / self.tick_size, "ib_width_vs_avg": None}

    def _range_extension(self, period_stats: dict[int, dict[str, float]], ib: dict[str, float | None]) -> dict[str, Any]:
        if ib["high"] is None or ib["low"] is None:
            return {"above_ib": False, "below_ib": False, "direction": "none"}
        later = [stats for idx, stats in period_stats.items() if idx >= 2]
        above = any(period["high"] > ib["high"] for period in later)
        below = any(period["low"] < ib["low"] for period in later)
        direction = "both" if above and below else "up" if above else "down" if below else "none"
        return {"above_ib": above, "below_ib": below, "direction": direction}

    def _profile_shape(self, tpo_counts: dict[int, int], poc_tick: int) -> str:
        ticks = sorted(tpo_counts)
        if len(ticks) < 3:
            return "D"
        if self._has_double_distribution(ticks, tpo_counts):
            return "B"
        low, high = ticks[0], ticks[-1]
        width = high - low or 1
        lower_cut = low + width / 3
        upper_cut = low + 2 * width / 3
        lower = sum(count for tick, count in tpo_counts.items() if tick <= lower_cut)
        middle = sum(count for tick, count in tpo_counts.items() if lower_cut < tick < upper_cut)
        upper = sum(count for tick, count in tpo_counts.items() if tick >= upper_cut)
        total = lower + middle + upper or 1

        if poc_tick >= upper_cut and lower / total < 0.25:
            return "P"
        if poc_tick <= lower_cut and upper / total < 0.25:
            return "b"
        if lower_cut < poc_tick < upper_cut and min(lower, middle, upper) / max(lower, middle, upper, 1) >= 0.45:
            return "D"
        return "D"

    def _has_double_distribution(self, ticks: list[int], tpo_counts: dict[int, int]) -> bool:
        peaks = []
        for i in range(1, len(ticks) - 1):
            tick = ticks[i]
            if tpo_counts[tick] >= tpo_counts[ticks[i - 1]] and tpo_counts[tick] >= tpo_counts[ticks[i + 1]]:
                peaks.append(tick)
        peaks = sorted(peaks, key=lambda tick: tpo_counts[tick], reverse=True)[:4]
        for i, first in enumerate(peaks):
            for second in peaks[i + 1 :]:
                low, high = sorted((first, second))
                if high - low < 4:
                    continue
                trough = min(tpo_counts[tick] for tick in ticks if low < tick < high)
                if trough < 0.5 * min(tpo_counts[first], tpo_counts[second]):
                    return True
        return False

    def _rotation_factor(self, period_stats: dict[int, dict[str, float]]) -> int:
        factor = 0
        prior_high = None
        prior_low = None
        for idx in sorted(period_stats):
            current = period_stats[idx]
            if prior_high is not None and current["high"] > prior_high:
                factor += 1
            if prior_low is not None and current["low"] < prior_low:
                factor -= 1
            prior_high = current["high"]
            prior_low = current["low"]
        return factor

    def _vwap_from_bars(self, bars: pd.DataFrame) -> dict[str, Any]:
        if bars.empty or bars["volume"].sum() <= 0:
            return _empty_vwap()
        typical = (bars["high"].astype(float) + bars["low"].astype(float) + bars["close"].astype(float)) / 3
        volume = bars["volume"].astype(float)
        cumulative_volume = volume.cumsum()
        vwap_series = (typical * volume).cumsum() / cumulative_volume.replace(0, np.nan)
        vwap = float(vwap_series.iloc[-1])
        stdev = sqrt(float((volume * (typical - vwap) ** 2).sum() / volume.sum()))
        close = float(bars.iloc[-1]["close"])
        if abs(close - vwap) <= self.tick_size:
            close_vs_vwap = "at"
        else:
            close_vs_vwap = "above" if close > vwap else "below"
        return {
            "vwap": vwap,
            "vwap_upper_1": vwap + stdev,
            "vwap_lower_1": vwap - stdev,
            "vwap_upper_2": vwap + 2 * stdev,
            "vwap_lower_2": vwap - 2 * stdev,
            "close_vs_vwap": close_vs_vwap,
            "vwap_slope": float(vwap_series.iloc[-1] - vwap_series.iloc[0]) if len(vwap_series) > 1 else 0.0,
            "vwap_series": [float(value) for value in vwap_series.ffill().fillna(0.0)],
            "weekly_vwap": None,
            "monthly_vwap": None,
        }

    def _add_anchored_vwaps(self) -> None:
        if self.bars.empty:
            return
        bars = self.bars.copy()
        typical = (bars["high"].astype(float) + bars["low"].astype(float) + bars["close"].astype(float)) / 3
        bars["tpv"] = typical * bars["volume"].astype(float)
        bars["week"] = bars["timestamp"].dt.strftime("%Y-%W")
        bars["month"] = bars["timestamp"].dt.strftime("%Y-%m")
        for key, out_key in (("week", "weekly_vwap"), ("month", "monthly_vwap")):
            bars[f"{out_key}_series"] = bars.groupby(key)["tpv"].cumsum() / bars.groupby(key)["volume"].cumsum().replace(0, np.nan)
            last_by_date = bars.groupby("date")[f"{out_key}_series"].last()
            for date, value in last_by_date.items():
                if date in self.daily_vwap:
                    self.daily_vwap[date][out_key] = float(value)

    def _session_structure(self, current: pd.Timestamp) -> dict[str, Any]:
        prev = self._previous_date(current)
        if prev is None or current not in self.session_bars:
            return _empty_session()
        current_bars = self.session_bars[current]
        prev_bars = self.session_bars[prev]
        prev_profile = self.daily_profiles.get(prev, _empty_volume_profile())
        prev_market = self.daily_market.get(prev, _empty_market_profile())
        prev_vwap = self.daily_vwap.get(prev, _empty_vwap())
        open_price = float(current_bars.iloc[0]["open"])
        prev_close = float(prev_bars.iloc[-1]["close"])
        gap = open_price - prev_close
        gap_ticks = gap / self.tick_size
        flat_threshold = 2 * self.tick_size
        if gap > flat_threshold:
            gap_type = "gap_up"
        elif gap < -flat_threshold:
            gap_type = "gap_down"
        else:
            gap_type = "flat"
        if prev_profile["vah"] is not None and open_price > prev_profile["vah"]:
            gap_vs_value = "above_va"
        elif prev_profile["val"] is not None and open_price < prev_profile["val"]:
            gap_vs_value = "below_va"
        else:
            gap_vs_value = "in_va"

        return {
            "prev_high": float(prev_bars["high"].max()),
            "prev_low": float(prev_bars["low"].min()),
            "prev_close": prev_close,
            "prev_poc": prev_profile["poc"],
            "prev_vah": prev_profile["vah"],
            "prev_val": prev_profile["val"],
            "prev_vwap": prev_vwap["vwap"],
            "prev_ib_high": prev_market["initial_balance"]["high"],
            "prev_ib_low": prev_market["initial_balance"]["low"],
            "gap": gap,
            "gap_ticks": gap_ticks,
            "gap_type": gap_type,
            "gap_vs_value": gap_vs_value,
            "true_gap": open_price > float(prev_bars["high"].max()) or open_price < float(prev_bars["low"].min()),
            "opening_range_15": self._opening_range(current_bars, 15),
            "opening_range_30": self._opening_range(current_bars, 30),
        }

    def _opening_range(self, bars: pd.DataFrame, minutes: int) -> dict[str, float | None]:
        start = bars.iloc[0]["timestamp"]
        window = bars[bars["timestamp"] < start + pd.Timedelta(minutes=minutes)]
        if window.empty:
            return {"high": None, "low": None, "range": 0.0}
        high = float(window["high"].max())
        low = float(window["low"].min())
        return {"high": high, "low": low, "range": high - low}

    def _volume_analytics(self, current: pd.Timestamp, _ib_ranges: list[float], daily_volumes: list[float]) -> dict[str, Any]:
        bars = self.session_bars[current]
        total_volume = float(bars["volume"].sum())
        avg_volume = float(np.mean(daily_volumes[-20:])) if daily_volumes else 0.0
        relative_volume = total_volume / avg_volume if avg_volume else 0.0
        rolling = bars["volume"].rolling(20, min_periods=5).mean().shift(1)
        spikes = bars.loc[bars["volume"] > 3 * rolling.fillna(np.inf), "timestamp"]
        up_down_volume = np.where(bars["close"] > bars["open"], bars["volume"], np.where(bars["close"] < bars["open"], -bars["volume"], 0))
        obv_series = pd.Series(up_down_volume, index=bars.index).cumsum()
        if len(obv_series) >= 2:
            start_idx = max(0, len(obv_series) - 20)
            obv_slope = float((obv_series.iloc[-1] - obv_series.iloc[start_idx]) / (len(obv_series) - start_idx))
        else:
            obv_slope = 0.0
        period_stats = self._period_stats(bars)
        threshold = float(bars["volume"].quantile(0.95)) if len(bars) else 0.0
        high_volume_bars = bars.loc[bars["volume"] >= threshold, "timestamp"]

        return {
            "relative_volume": relative_volume,
            "volume_spike_bars": [str(ts) for ts in spikes],
            "cumulative_volume": total_volume,
            "volume_pace": relative_volume,
            "obv": float(obv_series.iloc[-1]) if len(obv_series) else 0.0,
            "obv_slope": obv_slope,
            "volume_by_period": {PERIOD_LABELS[idx]: stats["volume"] for idx, stats in period_stats.items()},
            "high_volume_bars": [str(ts) for ts in high_volume_bars],
        }

    def _auction_metrics(self, current: pd.Timestamp) -> dict[str, Any]:
        market = self.daily_market.get(current, _empty_market_profile())
        session = self.daily_session.get(current, _empty_session())
        volume = self.daily_volume.get(current, _empty_volume_analytics())
        profile = self.daily_profiles.get(current, _empty_volume_profile())
        prev = self._previous_date(current)
        prev_profile = self.daily_profiles.get(prev, _empty_volume_profile())
        composite = self.composite_profile(current, 5)
        close = float(self.session_bars[current].iloc[-1]["close"]) if current in self.session_bars else 0.0

        ib_vs_avg = market["initial_balance"].get("ib_width_vs_avg")
        extension_direction = market["range_extension"].get("direction", "none")
        shape = market.get("profile_shape", "D")
        outside_va = session.get("gap_vs_value") in {"above_va", "below_va"}
        market_state = self._market_state(ib_vs_avg, extension_direction, shape, outside_va, session, close)
        trend_probability = self._trend_day_probability(ib_vs_avg, outside_va, volume["volume_pace"], extension_direction, shape)

        return {
            "market_state": market_state,
            "trend_day_probability": trend_probability,
            "rotation_factor": int(market.get("rotation_factor", 0)),
            "value_migration": self._value_migration(profile, prev_profile),
            "composite_poc_distance": (close - composite["poc"]) / self.tick_size if composite["poc"] is not None else 0.0,
        }

    def _market_state(self, ib_vs_avg, extension_direction: str, shape: str, outside_va: bool, session: dict[str, Any], close: float) -> str:
        if ib_vs_avg is not None and ib_vs_avg < 0.6 and extension_direction in {"up", "down"}:
            return "breakout"
        if outside_va and session.get("prev_vah") is not None and session.get("prev_val") is not None:
            if session["prev_val"] <= close <= session["prev_vah"]:
                return "reversal"
        if ib_vs_avg is not None and ib_vs_avg < 0.8 and extension_direction in {"up", "down"} and shape in {"P", "b"}:
            return "trending"
        if extension_direction in {"none", "both"} and shape == "D":
            return "balanced"
        return "balanced"

    def _trend_day_probability(self, ib_vs_avg, outside_va: bool, volume_pace: float, extension_direction: str, shape: str) -> float:
        probability = 15.0
        if ib_vs_avg is not None and ib_vs_avg < 0.8:
            probability += 25.0
        if outside_va:
            probability += 20.0
        if volume_pace > 1.3:
            probability += 20.0
        if extension_direction in {"up", "down"}:
            probability += 25.0
        if shape in {"P", "b"}:
            probability += 10.0
        return min(probability, 95.0)

    def _value_migration(self, profile: dict[str, Any], prev_profile: dict[str, Any]) -> str:
        if profile["vah"] is None or prev_profile["vah"] is None:
            return "overlapping"
        if profile["val"] > prev_profile["vah"]:
            return "up"
        if profile["vah"] < prev_profile["val"]:
            return "down"
        return "overlapping"

    def _previous_date(self, current: pd.Timestamp) -> pd.Timestamp | None:
        try:
            idx = self.dates.index(current)
        except ValueError:
            return None
        return self.dates[idx - 1] if idx > 0 else None

    def _normalize_date(self, date) -> pd.Timestamp:
        ts = pd.Timestamp(date)
        return ts.normalize()

    def _price_to_tick(self, price: float) -> int:
        return int(round(price / self.tick_size))

    def _tick_to_price(self, tick: int) -> float:
        return round(tick * self.tick_size, 10)


def _compact_profile(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "profile": profile.get("profile", {}),
        "poc": profile.get("poc"),
        "poc_volume": profile.get("poc_volume", 0.0),
        "vah": profile.get("vah"),
        "val": profile.get("val"),
        "va_volume_pct": profile.get("va_volume_pct", 0.0),
        "hvn": profile.get("hvn", []),
        "lvn": profile.get("lvn", []),
        "total_volume": profile.get("total_volume", 0.0),
    }


def _compact_market(market: dict[str, Any]) -> dict[str, Any]:
    return {
        "tpo_counts": market.get("tpo_counts", {}),
        "tpo_poc": market.get("tpo_poc"),
        "letters": market.get("letters", {}),
        "initial_balance": market.get("initial_balance", _empty_market_profile()["initial_balance"]),
        "range_extension": market.get("range_extension", _empty_market_profile()["range_extension"]),
        "profile_shape": market.get("profile_shape", "D"),
        "single_prints": market.get("single_prints", []),
        "poor_high": market.get("poor_high", False),
        "poor_low": market.get("poor_low", False),
        "excess_high": market.get("excess_high", False),
        "excess_low": market.get("excess_low", False),
    }


def _compact_vwap(vwap: dict[str, Any]) -> dict[str, Any]:
    return {
        "vwap": vwap.get("vwap"),
        "upper_1": vwap.get("vwap_upper_1"),
        "lower_1": vwap.get("vwap_lower_1"),
        "upper_2": vwap.get("vwap_upper_2"),
        "lower_2": vwap.get("vwap_lower_2"),
        "vwap_upper_1": vwap.get("vwap_upper_1"),
        "vwap_lower_1": vwap.get("vwap_lower_1"),
        "vwap_upper_2": vwap.get("vwap_upper_2"),
        "vwap_lower_2": vwap.get("vwap_lower_2"),
        "close_vs_vwap": vwap.get("close_vs_vwap", "at"),
        "vwap_slope": vwap.get("vwap_slope", 0.0),
        "vwap_series": vwap.get("vwap_series", []),
        "weekly_vwap": vwap.get("weekly_vwap"),
        "monthly_vwap": vwap.get("monthly_vwap"),
    }


def _empty_volume_profile() -> dict[str, Any]:
    return {"profile": {}, "poc": None, "poc_volume": 0.0, "vah": None, "val": None, "va_volume_pct": 0.0, "hvn": [], "lvn": [], "total_volume": 0.0}


def _empty_market_profile() -> dict[str, Any]:
    return {
        "tpo_counts": {},
        "tpo_poc": None,
        "letters": {},
        "initial_balance": {"high": None, "low": None, "range": 0.0, "range_ticks": 0.0, "ib_width_vs_avg": None},
        "range_extension": {"above_ib": False, "below_ib": False, "direction": "none"},
        "profile_shape": "D",
        "single_prints": [],
        "poor_high": False,
        "poor_low": False,
        "excess_high": False,
        "excess_low": False,
        "rotation_factor": 0,
    }


def _empty_vwap() -> dict[str, Any]:
    return {"vwap": None, "vwap_upper_1": None, "vwap_lower_1": None, "vwap_upper_2": None, "vwap_lower_2": None, "close_vs_vwap": "at", "vwap_slope": 0.0, "vwap_series": [], "weekly_vwap": None, "monthly_vwap": None}


def _empty_session() -> dict[str, Any]:
    return {
        "prev_high": None,
        "prev_low": None,
        "prev_close": None,
        "prev_poc": None,
        "prev_vah": None,
        "prev_val": None,
        "prev_vwap": None,
        "prev_ib_high": None,
        "prev_ib_low": None,
        "gap": 0.0,
        "gap_ticks": 0.0,
        "gap_type": "flat",
        "gap_vs_value": "in_va",
        "true_gap": False,
        "opening_range_15": {"high": None, "low": None, "range": 0.0},
        "opening_range_30": {"high": None, "low": None, "range": 0.0},
    }


def _empty_volume_analytics() -> dict[str, Any]:
    return {"relative_volume": 0.0, "volume_spike_bars": [], "cumulative_volume": 0.0, "volume_pace": 0.0, "obv": 0.0, "obv_slope": 0.0, "volume_by_period": {}, "high_volume_bars": []}


def _empty_auction() -> dict[str, Any]:
    return {"market_state": "balanced", "trend_day_probability": 15.0, "rotation_factor": 0, "value_migration": "overlapping", "composite_poc_distance": 0.0}


def spline_profile_levels(profile: dict[str, Any], smoothing_param: float = 0.5, concavity_threshold: float = 0.1) -> dict[str, Any]:
    raw_profile = profile.get("profile", {}) if profile else {}
    if len(raw_profile) < 7:
        return _empty_spline_levels()

    prices = np.array(sorted(float(price) for price in raw_profile), dtype=float)
    volumes = np.array([float(raw_profile[price]) for price in prices], dtype=float)
    if len(prices) < 7 or np.allclose(volumes, volumes[0]):
        return _fallback_profile_levels(prices, volumes)

    try:
        from scipy.interpolate import UnivariateSpline

        smoothing = len(prices) * float(np.var(volumes)) * smoothing_param
        spline = UnivariateSpline(prices, volumes, s=smoothing)
        grid = np.linspace(float(prices.min()), float(prices.max()), max(len(prices) * 4, 50))
        slope = spline.derivative(1)(grid)
        concavity = spline.derivative(2)(grid)
        all_levels = []
        for i in range(1, len(grid)):
            if slope[i - 1] == 0 or slope[i] == 0 or np.sign(slope[i - 1]) == np.sign(slope[i]):
                continue
            level = round(float((grid[i - 1] + grid[i]) / 2) * 4) / 4
            c = float((concavity[i - 1] + concavity[i]) / 2)
            if abs(c) < concavity_threshold:
                continue
            kind = "hvn" if c < 0 else "lvn"
            all_levels.append((level, kind, c))
        return _dedupe_levels(all_levels)
    except Exception:
        return _fallback_profile_levels(prices, volumes)


def _fallback_profile_levels(prices: np.ndarray, volumes: np.ndarray) -> dict[str, Any]:
    if len(prices) < 3:
        return _empty_spline_levels()
    all_levels = []
    median_volume = float(np.median(volumes))
    for i in range(1, len(prices) - 1):
        if volumes[i] > volumes[i - 1] and volumes[i] > volumes[i + 1] and volumes[i] > median_volume:
            all_levels.append((float(prices[i]), "hvn", 1.0))
        if volumes[i] < volumes[i - 1] and volumes[i] < volumes[i + 1] and volumes[i] < median_volume:
            all_levels.append((float(prices[i]), "lvn", 1.0))
    return _dedupe_levels(all_levels)


def _dedupe_levels(levels: list[tuple[float, str, float]]) -> dict[str, Any]:
    deduped = []
    seen = set()
    for price, kind, concavity in sorted(levels, key=lambda item: (item[0], item[1])):
        key = (round(price * 4) / 4, kind)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((key[0], kind, float(concavity)))
    return {
        "hvn_levels": [price for price, kind, _ in deduped if kind == "hvn"],
        "lvn_levels": [price for price, kind, _ in deduped if kind == "lvn"],
        "all_levels": deduped,
    }


def _empty_spline_levels() -> dict[str, Any]:
    return {"hvn_levels": [], "lvn_levels": [], "all_levels": []}
