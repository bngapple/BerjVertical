from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ORDERFLOW_COLUMNS = [
    "buy_volume",
    "sell_volume",
    "delta",
    "trade_count",
    "avg_trade_size",
    "large_trades",
    "large_trade_delta",
    "cumulative_delta",
]


class OrderFlowCache:
    def __init__(
        self,
        tick_data_dir: str | Path = "data",
        tick_size: float = 0.25,
        large_threshold: int = 10,
        absorption_delta_threshold: int = 50,
        absorption_range_threshold: int = 20,
        chunksize: int = 1_000_000,
    ):
        self.tick_data_dir = Path(tick_data_dir)
        self.tick_size = tick_size
        self.large_threshold = large_threshold
        self.absorption_delta_threshold = absorption_delta_threshold
        self.absorption_range_threshold = absorption_range_threshold
        self.chunksize = chunksize
        self.minute_bars = pd.DataFrame()
        self.daily_summaries: dict[pd.Timestamp, dict[str, Any]] = {}
        self.available_dates: list[pd.Timestamp] = []
        self._process_all_files()

    @property
    def has_data(self) -> bool:
        return not self.minute_bars.empty

    def get_context(self, date) -> dict[str, Any]:
        current = self._normalize_date(date)
        empty = self._empty_context()
        if current not in self.available_dates:
            return empty
        idx = self.available_dates.index(current)
        if idx == 0:
            return empty
        summary = self.daily_summaries.get(self.available_dates[idx - 1])
        if summary is None:
            return empty
        return {
            "prev_session_delta": summary["session_delta"],
            "prev_session_delta_pct": summary["session_delta_pct"],
            "prev_buy_volume_pct": summary["buy_volume_pct"],
            "prev_large_trade_delta": summary["large_trade_delta"],
            "prev_absorption_count": summary["absorption_count"],
            "prev_delta_divergence": summary["delta_divergence"],
            "prev_early_session_delta": summary["early_session_delta"],
            "prev_vwap_from_ticks": summary["vwap_from_ticks"],
        }

    def enrich_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        enriched = bars.copy()
        for column in ORDERFLOW_COLUMNS:
            if column not in enriched.columns:
                enriched[column] = np.nan
        if self.minute_bars.empty:
            return enriched

        flow = self.minute_bars[["timestamp", *ORDERFLOW_COLUMNS]].copy()
        merged = enriched.drop(columns=ORDERFLOW_COLUMNS, errors="ignore").merge(flow, on="timestamp", how="left")
        return merged

    def _process_all_files(self) -> None:
        files = sorted(self.tick_data_dir.glob("mnq_ticks_*.csv"))
        if not files:
            return

        aggregates = []
        for path in files:
            aggregates.extend(self._aggregate_file(path))
        if not aggregates:
            return

        minute_bars = pd.concat(aggregates, ignore_index=True).sort_values("timestamp")
        minute_bars = self._collapse_chunk_boundaries(minute_bars)
        minute_bars["avg_trade_size"] = minute_bars["volume"] / minute_bars["trade_count"].replace(0, np.nan)
        minute_bars["date"] = minute_bars["timestamp"].dt.normalize()
        minute_bars["time"] = minute_bars["timestamp"].dt.time
        minute_bars["cumulative_delta"] = minute_bars.groupby("date")["delta"].cumsum()
        self.minute_bars = minute_bars
        self._build_daily_summaries()

    def _aggregate_file(self, path: Path) -> list[pd.DataFrame]:
        chunks = []
        usecols = ["timestamp", "price", "size", "side"]
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=self.chunksize):
            chunk = self._prepare_tick_chunk(chunk)
            if chunk.empty:
                continue
            chunks.append(self._aggregate_chunk(chunk))
        return chunks

    def _prepare_tick_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        chunk = chunk.dropna(subset=["timestamp", "price", "size"]).copy()
        if chunk.empty:
            return chunk
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], utc=True, format="mixed").dt.tz_convert("America/New_York")
        chunk["minute"] = chunk["timestamp"].dt.floor("min")
        chunk["price"] = pd.to_numeric(chunk["price"], errors="coerce")
        chunk["size"] = pd.to_numeric(chunk["size"], errors="coerce").fillna(0).astype("int64")
        chunk["side"] = chunk["side"].fillna("unknown").astype(str).str.lower()
        chunk = chunk.dropna(subset=["price"])
        chunk["buy_size"] = np.where(chunk["side"] == "buy", chunk["size"], 0)
        chunk["sell_size"] = np.where(chunk["side"] == "sell", chunk["size"], 0)
        chunk["large_trade"] = (chunk["size"] >= self.large_threshold).astype("int64")
        chunk["large_buy_size"] = np.where((chunk["side"] == "buy") & (chunk["size"] >= self.large_threshold), chunk["size"], 0)
        chunk["large_sell_size"] = np.where((chunk["side"] == "sell") & (chunk["size"] >= self.large_threshold), chunk["size"], 0)
        chunk["tpv"] = chunk["price"] * chunk["size"]
        return chunk

    def _aggregate_chunk(self, chunk: pd.DataFrame) -> pd.DataFrame:
        grouped = chunk.groupby("minute", sort=True).agg(
            open=("price", "first"),
            high=("price", "max"),
            low=("price", "min"),
            close=("price", "last"),
            volume=("size", "sum"),
            buy_volume=("buy_size", "sum"),
            sell_volume=("sell_size", "sum"),
            trade_count=("size", "size"),
            large_trades=("large_trade", "sum"),
            large_buy_volume=("large_buy_size", "sum"),
            large_sell_volume=("large_sell_size", "sum"),
            tpv=("tpv", "sum"),
        )
        grouped = grouped.reset_index().rename(columns={"minute": "timestamp"})
        grouped["delta"] = grouped["buy_volume"] - grouped["sell_volume"]
        grouped["large_trade_delta"] = grouped["large_buy_volume"] - grouped["large_sell_volume"]
        return grouped

    def _collapse_chunk_boundaries(self, minute_bars: pd.DataFrame) -> pd.DataFrame:
        collapsed = minute_bars.groupby("timestamp", sort=True).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            buy_volume=("buy_volume", "sum"),
            sell_volume=("sell_volume", "sum"),
            trade_count=("trade_count", "sum"),
            large_trades=("large_trades", "sum"),
            large_buy_volume=("large_buy_volume", "sum"),
            large_sell_volume=("large_sell_volume", "sum"),
            tpv=("tpv", "sum"),
        )
        collapsed = collapsed.reset_index()
        collapsed["delta"] = collapsed["buy_volume"] - collapsed["sell_volume"]
        collapsed["large_trade_delta"] = collapsed["large_buy_volume"] - collapsed["large_sell_volume"]
        return collapsed

    def _build_daily_summaries(self) -> None:
        rth = self.minute_bars[(self.minute_bars["time"] >= pd.Timestamp("09:30").time()) & (self.minute_bars["time"] <= pd.Timestamp("16:30").time())].copy()
        if rth.empty:
            return

        rth["bar_range_ticks"] = (rth["high"] - rth["low"]) / self.tick_size
        rth["absorption"] = (rth["delta"].abs() > self.absorption_delta_threshold) & (rth["bar_range_ticks"] < self.absorption_range_threshold)
        rth["cumulative_delta"] = rth.groupby("date")["delta"].cumsum()
        self.minute_bars.loc[rth.index, "cumulative_delta"] = rth["cumulative_delta"]

        for date, session in rth.groupby("date", sort=True):
            total_volume = float(session["volume"].sum())
            buy_volume = float(session["buy_volume"].sum())
            sell_volume = float(session["sell_volume"].sum())
            session_delta = buy_volume - sell_volume
            early = session[session["time"] <= pd.Timestamp("10:30").time()]
            early_delta = float(early["delta"].sum()) if not early.empty else 0.0
            divergence = self._detect_delta_divergence(session)
            self.daily_summaries[date] = {
                "session_delta": session_delta,
                "session_delta_pct": session_delta / total_volume * 100 if total_volume else None,
                "max_cumulative_delta": float(session["cumulative_delta"].max()) if not session.empty else None,
                "min_cumulative_delta": float(session["cumulative_delta"].min()) if not session.empty else None,
                "delta_range": float(session["cumulative_delta"].max() - session["cumulative_delta"].min()) if not session.empty else None,
                "delta_at_close": float(session["cumulative_delta"].iloc[-1]) if not session.empty else None,
                "buy_volume_pct": buy_volume / total_volume * 100 if total_volume else None,
                "large_trade_count": int(session["large_trades"].sum()),
                "large_trade_delta": float(session["large_trade_delta"].sum()),
                "absorption_count": int(session["absorption"].sum()),
                "early_session_delta": early_delta,
                "vwap_from_ticks": float(session["tpv"].sum() / total_volume) if total_volume else None,
                "delta_divergence": divergence,
            }
        self.available_dates = sorted(self.daily_summaries)

    def _detect_delta_divergence(self, session: pd.DataFrame) -> bool:
        high_price = None
        high_delta = None
        low_price = None
        low_delta = None
        for row in session.itertuples(index=False):
            if high_price is None or row.high > high_price:
                if high_delta is not None and row.cumulative_delta < high_delta:
                    return True
                high_price = row.high
                high_delta = row.cumulative_delta
            if low_price is None or row.low < low_price:
                if low_delta is not None and row.cumulative_delta > low_delta:
                    return True
                low_price = row.low
                low_delta = row.cumulative_delta
        return False

    def _normalize_date(self, date) -> pd.Timestamp:
        ts = pd.Timestamp(date)
        if ts.tzinfo is None:
            ts = ts.tz_localize("America/New_York")
        else:
            ts = ts.tz_convert("America/New_York")
        return ts.normalize()

    def _empty_context(self) -> dict[str, Any]:
        return {
            "prev_session_delta": None,
            "prev_session_delta_pct": None,
            "prev_buy_volume_pct": None,
            "prev_large_trade_delta": None,
            "prev_absorption_count": None,
            "prev_delta_divergence": None,
            "prev_early_session_delta": None,
            "prev_vwap_from_ticks": None,
        }
