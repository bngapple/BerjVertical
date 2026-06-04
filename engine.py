from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import time
from itertools import product
from pathlib import Path
from typing import Optional

import pandas as pd

from microstructure import MicrostructureCache
from orderflow import OrderFlowCache


INSTRUMENTS = {
    "MNQ": {"tick_size": 0.25, "tick_value": 0.50, "point_value": 2.00},
    "NQ": {"tick_size": 0.25, "tick_value": 5.00, "point_value": 20.00},
    "M2K": {"tick_size": 0.10, "tick_value": 0.50, "point_value": 5.00},
    "MES": {"tick_size": 0.25, "tick_value": 1.25, "point_value": 5.00},
}


@dataclass
class Trade:
    date: str
    direction: str
    entry_time: str
    entry_price: float
    exit_time: str
    exit_price: float
    exit_reason: str
    pnl_ticks: float
    pnl_dollars: float
    contracts: int
    strategy: str
    params: dict = field(default_factory=dict)


@dataclass
class Signal:
    direction: str
    entry_price: float
    stop_price: float
    target_price: Optional[float] = None
    contracts: int = 1
    metadata: dict = field(default_factory=dict)


class Strategy(ABC):
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_params(self) -> dict:
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, date, session_bars: pd.DataFrame, context: dict) -> Optional[Signal]:
        raise NotImplementedError


class BacktestEngine:
    def __init__(self, instrument: str = "MNQ", rth_start: time = time(9, 30), rth_end: time = time(16, 30)):
        instrument = instrument.upper()
        if instrument not in INSTRUMENTS:
            raise ValueError(f"Unknown instrument {instrument}. Supported: {', '.join(INSTRUMENTS)}")
        self.instrument = instrument
        self.spec = INSTRUMENTS[instrument]
        self.rth_start = rth_start
        self.rth_end = rth_end
        self.bars: pd.DataFrame = pd.DataFrame()
        self.daily_bars: pd.DataFrame = pd.DataFrame()
        self.vix: Optional[pd.DataFrame] = None
        self.trades: list[Trade] = []
        self.microstructure: Optional[MicrostructureCache] = None
        self.microstructure_contexts: dict[pd.Timestamp, dict] = {}
        self.orderflow: Optional[OrderFlowCache] = None
        self.orderflow_contexts: dict[pd.Timestamp, dict] = {}
        self.session_bars_by_date: dict[pd.Timestamp, pd.DataFrame] = {}

    def load_data(self, bars_path: str | Path, vix_path: str | Path | None = None, tick_data_dir: str | Path | None = "data") -> None:
        bars = pd.read_csv(bars_path)
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        missing = required - set(bars.columns)
        if missing:
            raise ValueError(f"Bars file missing required columns: {sorted(missing)}")

        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_convert("America/New_York")
        bars = bars.sort_values("timestamp").reset_index(drop=True)
        bars["date"] = bars["timestamp"].dt.normalize()
        bars["time"] = bars["timestamp"].dt.time
        self.bars = bars
        self.daily_bars = self._build_daily_bars(bars)
        rth = bars[(bars["time"] >= self.rth_start) & (bars["time"] <= self.rth_end)].copy()
        self.session_bars_by_date = {date: group for date, group in rth.groupby("date", sort=True)}
        self.vix = self._load_vix(vix_path) if vix_path else None
        self.microstructure = MicrostructureCache(
            self.bars,
            tick_size=self.spec["tick_size"],
            rth_start=self.rth_start,
            rth_end=self.rth_end,
        )
        self._add_microstructure_daily_fields()
        self.microstructure_contexts = {
            date: self.microstructure.get_context(date)
            for date in self.daily_bars.index
        }
        self._load_orderflow(tick_data_dir)

    def _load_orderflow(self, tick_data_dir: str | Path | None) -> None:
        if tick_data_dir is None:
            self.orderflow = None
            self.orderflow_contexts = {}
            return
        tick_dir = Path(tick_data_dir)
        if not tick_dir.exists() or not list(tick_dir.glob("mnq_ticks_*.csv")):
            self.orderflow = OrderFlowCache(tick_dir, tick_size=self.spec["tick_size"])
            self.orderflow_contexts = {}
            return
        self.orderflow = OrderFlowCache(tick_dir, tick_size=self.spec["tick_size"])
        if not self.orderflow.has_data:
            self.orderflow_contexts = {}
            return
        self.bars = self.orderflow.enrich_bars(self.bars)
        rth = self.bars[(self.bars["time"] >= self.rth_start) & (self.bars["time"] <= self.rth_end)].copy()
        self.session_bars_by_date = {date: group for date, group in rth.groupby("date", sort=True)}
        self.orderflow_contexts = {
            date: self.orderflow.get_context(date)
            for date in self.daily_bars.index
        }

    def _add_microstructure_daily_fields(self) -> None:
        if self.microstructure is None or self.daily_bars.empty:
            return
        ib_range_ticks = {}
        ib_range_points = {}
        poc_by_date = {}
        for date, market in self.microstructure.daily_market.items():
            initial_balance = market.get("initial_balance", {})
            ib_range_ticks[date] = initial_balance.get("range_ticks")
            ib_range_points[date] = initial_balance.get("range")
        for date, profile in self.microstructure.daily_profiles.items():
            poc_by_date[date] = profile.get("poc")
        self.daily_bars["ib_range_ticks"] = pd.Series(ib_range_ticks)
        self.daily_bars["ib_range"] = pd.Series(ib_range_points)
        self.daily_bars["poc"] = pd.Series(poc_by_date)

    def _build_daily_bars(self, bars: pd.DataFrame) -> pd.DataFrame:
        rth = bars[(bars["time"] >= self.rth_start) & (bars["time"] <= self.rth_end)].copy()
        if rth.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "range_ticks"])

        daily = rth.groupby("date").agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        daily["range_ticks"] = (daily["high"] - daily["low"]) / self.spec["tick_size"]
        return daily

    def _load_vix(self, vix_path: str | Path) -> pd.DataFrame:
        vix = pd.read_csv(vix_path)
        if "Date" not in vix.columns or "Close" not in vix.columns:
            raise ValueError("VIX file must contain Date and Close columns")
        vix["Date"] = pd.to_datetime(vix["Date"]).dt.tz_localize(None).dt.normalize()
        vix["Close"] = pd.to_numeric(vix["Close"], errors="coerce")
        return vix.dropna(subset=["Close"]).sort_values("Date").set_index("Date")

    def run(self, strategy: Strategy, start_date=None, end_date=None) -> list[Trade]:
        if self.bars.empty or self.daily_bars.empty:
            raise ValueError("No data loaded. Call load_data() before run().")

        self.trades = []
        dates = list(self.daily_bars.index)
        start = self._normalize_run_date(start_date) if start_date is not None else None
        end = self._normalize_run_date(end_date) if end_date is not None else None
        for i, current_date in enumerate(dates):
            if i == 0:
                continue
            if start is not None and current_date < start:
                continue
            if end is not None and current_date > end:
                continue

            session_bars = self._session_bars(current_date)
            if session_bars.empty:
                continue

            context = {
                "prev_close": float(self.daily_bars.iloc[i - 1]["close"]),
                "daily_bars": self.daily_bars.loc[self.daily_bars.index < current_date].copy(),
                "vix": self.vix,
                "tick_size": self.spec["tick_size"],
                "point_value": self.spec["point_value"],
            }
            if self.microstructure is not None:
                context.update(self.microstructure_contexts.get(current_date, {}))
            context["orderflow"] = self.orderflow_contexts.get(current_date, self._empty_orderflow_context())
            signal = strategy.evaluate(current_date, session_bars, context)
            if signal is None:
                continue
            self.trades.append(self._simulate_trade(current_date, signal, session_bars, strategy))

        return self.trades

    def _normalize_run_date(self, value) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("America/New_York")
        else:
            ts = ts.tz_convert("America/New_York")
        return ts.normalize()

    def _empty_orderflow_context(self) -> dict:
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

    def _session_bars(self, current_date) -> pd.DataFrame:
        return self.session_bars_by_date.get(current_date, pd.DataFrame())

    def _simulate_trade(self, date, signal: Signal, session_bars: pd.DataFrame, strategy: Strategy) -> Trade:
        direction = signal.direction.lower()
        if direction not in {"long", "short"}:
            raise ValueError(f"Unsupported direction: {signal.direction}")

        entry_bar_time = signal.metadata.get("entry_bar_time") if signal.metadata else None
        trade_bars = session_bars
        entry_time = session_bars.iloc[0]["timestamp"]
        if entry_bar_time is not None:
            entry_time = pd.Timestamp(entry_bar_time)
            if entry_time.tzinfo is None:
                entry_time = entry_time.tz_localize(session_bars.iloc[0]["timestamp"].tzinfo)
            trade_bars = session_bars[session_bars["timestamp"] >= entry_time]
            if trade_bars.empty:
                trade_bars = session_bars.iloc[-1:]

        exit_price = float(trade_bars.iloc[-1]["close"])
        exit_time = trade_bars.iloc[-1]["timestamp"]
        exit_reason = "close"
        stop_price = float(signal.stop_price)
        stop_manager = signal.metadata.get("stop_manager") if signal.metadata else None

        for _, bar in trade_bars.iterrows():
            if callable(stop_manager):
                adjusted_stop = stop_manager(stop_price, float(signal.entry_price), bar, entry_time)
                if adjusted_stop is not None:
                    stop_price = float(adjusted_stop)
            if direction == "long":
                if float(bar["low"]) <= stop_price:
                    exit_price = stop_price
                    exit_time = bar["timestamp"]
                    exit_reason = "stop"
                    break
                if signal.target_price is not None and float(bar["high"]) >= signal.target_price:
                    exit_price = float(signal.target_price)
                    exit_time = bar["timestamp"]
                    exit_reason = "target"
                    break
            else:
                if float(bar["high"]) >= stop_price:
                    exit_price = stop_price
                    exit_time = bar["timestamp"]
                    exit_reason = "stop"
                    break
                if signal.target_price is not None and float(bar["low"]) <= signal.target_price:
                    exit_price = float(signal.target_price)
                    exit_time = bar["timestamp"]
                    exit_reason = "target"
                    break

        point_pnl = exit_price - signal.entry_price if direction == "long" else signal.entry_price - exit_price
        pnl_ticks = point_pnl / self.spec["tick_size"]
        pnl_dollars = point_pnl * self.spec["point_value"] * signal.contracts

        return Trade(
            date=pd.Timestamp(date).date().isoformat(),
            direction=direction,
            entry_time=str(entry_time),
            entry_price=float(signal.entry_price),
            exit_time=str(exit_time),
            exit_price=exit_price,
            exit_reason=exit_reason,
            pnl_ticks=float(pnl_ticks),
            pnl_dollars=float(pnl_dollars),
            contracts=int(signal.contracts),
            strategy=strategy.name(),
            params=strategy.get_params(),
        )

    def report(self) -> dict:
        if not self.trades:
            return {
                "total_trades": 0,
                "total_pnl": 0.0,
                "avg_pnl": 0.0,
                "win_rate": 0.0,
                "max_drawdown": 0.0,
                "pnl_per_dd": 0.0,
                "best_trade": 0.0,
                "worst_trade": 0.0,
                "avg_win": 0.0,
                "avg_loss": 0.0,
                "monthly": {},
                "profitable_months": 0,
                "yearly": {},
                "profitable_years": 0,
            }

        df = pd.DataFrame(asdict(trade) for trade in self.trades)
        pnl = df["pnl_dollars"].astype(float)
        cumulative = pnl.cumsum()
        drawdown = cumulative.cummax() - cumulative
        max_drawdown = float(drawdown.max())
        monthly = df.assign(month=pd.to_datetime(df["date"]).dt.strftime("%Y-%m")).groupby("month")["pnl_dollars"].sum()
        yearly = df.assign(year=pd.to_datetime(df["date"]).dt.strftime("%Y")).groupby("year")["pnl_dollars"].sum()
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        total_pnl = float(pnl.sum())

        return {
            "total_trades": int(len(df)),
            "total_pnl": total_pnl,
            "avg_pnl": float(pnl.mean()),
            "win_rate": float((pnl > 0).mean() * 100),
            "max_drawdown": max_drawdown,
            "pnl_per_dd": float(total_pnl / max_drawdown) if max_drawdown else 0.0,
            "best_trade": float(pnl.max()),
            "worst_trade": float(pnl.min()),
            "avg_win": float(wins.mean()) if not wins.empty else 0.0,
            "avg_loss": float(losses.mean()) if not losses.empty else 0.0,
            "monthly": monthly.to_dict(),
            "profitable_months": int((monthly > 0).sum()),
            "yearly": yearly.to_dict(),
            "profitable_years": int((yearly > 0).sum()),
        }

    def print_report(self) -> None:
        report = self.report()
        print("\nBacktest Report")
        print("===============")
        print(f"Total trades:      {report['total_trades']}")
        print(f"Total P&L:         ${report['total_pnl']:,.2f}")
        print(f"Average P&L:       ${report['avg_pnl']:,.2f}")
        print(f"Win rate:          {report['win_rate']:.2f}%")
        print(f"Max drawdown:      ${report['max_drawdown']:,.2f}")
        print(f"P&L / DD:          {report['pnl_per_dd']:.2f}")
        print(f"Best trade:        ${report['best_trade']:,.2f}")
        print(f"Worst trade:       ${report['worst_trade']:,.2f}")
        print(f"Average win:       ${report['avg_win']:,.2f}")
        print(f"Average loss:      ${report['avg_loss']:,.2f}")
        print(f"Profitable months: {report['profitable_months']} / {len(report['monthly'])}")
        print(f"Profitable years:  {report['profitable_years']} / {len(report['yearly'])}")

    def export_trades(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(asdict(trade) for trade in self.trades).to_csv(path, index=False)


def sweep(engine: BacktestEngine, strategy_class, param_grid: dict, fixed_params: dict | None = None) -> pd.DataFrame:
    fixed_params = fixed_params or {}
    names = list(param_grid.keys())
    combinations = list(product(*(param_grid[name] for name in names)))
    rows = []

    for idx, values in enumerate(combinations, start=1):
        params = {**fixed_params, **dict(zip(names, values))}
        strategy = strategy_class(**params)
        engine.run(strategy)
        report = engine.report()
        rows.append({**params, **{k: v for k, v in report.items() if not isinstance(v, dict)}})
        if idx % 10 == 0 or idx == len(combinations):
            print(f"Completed {idx}/{len(combinations)} combinations")

    return pd.DataFrame(rows).sort_values("total_pnl", ascending=False).reset_index(drop=True)
