from __future__ import annotations

import argparse
import os
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf


PRICE_COLUMNS = ["open", "high", "low", "close"]


def instrument_code(symbol: str) -> str:
    return symbol.split(".", 1)[0].lower().replace("/", "_")


def normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = df.reset_index() if "ts_event" not in df.columns and df.index.name == "ts_event" else df.copy()
    if "ts_event" in df.columns:
        df = df.rename(columns={"ts_event": "timestamp"})
    elif "timestamp" not in df.columns:
        raise ValueError("Databento result does not contain ts_event or timestamp")

    missing = [col for col in ["timestamp", *PRICE_COLUMNS, "volume"] if col not in df.columns]
    if missing:
        raise ValueError(f"Databento result missing required columns: {missing}")

    keep_columns = ["timestamp", *PRICE_COLUMNS, "volume"]
    if "symbol" in df.columns:
        keep_columns.append("symbol")
    df = df[keep_columns].copy()
    for col in PRICE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")

    if df[PRICE_COLUMNS].max(numeric_only=True).max() > 1_000_000:
        df[PRICE_COLUMNS] = df[PRICE_COLUMNS] / 1_000_000_000

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.dropna(subset=PRICE_COLUMNS)

    if "symbol" in df.columns:
        df = df[~df["symbol"].astype(str).str.contains("-", regex=False)].copy()
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        df["_date"] = df["timestamp"].dt.tz_convert("America/New_York").dt.normalize()
        daily_volume = df.groupby(["_date", "symbol"], as_index=False)["volume"].sum()
        active_symbols = daily_volume.loc[daily_volume.groupby("_date")["volume"].idxmax(), ["_date", "symbol"]]
        df = df.merge(active_symbols, on=["_date", "symbol"], how="inner")
        df = df.sort_values(["timestamp", "volume"], ascending=[True, False]).drop_duplicates("timestamp")
        df = df.drop(columns=["symbol", "_date"])

    return df[["timestamp", *PRICE_COLUMNS, "volume"]].sort_values("timestamp")


def fetch_databento_bars(api_key: str, symbol: str, start: str, end: str) -> pd.DataFrame:
    import databento as db

    client = db.Historical(key=api_key)
    data = client.timeseries.get_range(
        dataset="GLBX.MDP3",
        stype_in="parent",
        schema="ohlcv-1m",
        symbols=[symbol],
        start=start,
        end=end,
    )
    return normalize_bars(data.to_df())


def fetch_vix(start: str, end: str) -> pd.DataFrame:
    df = yf.download("^VIX", start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        return pd.DataFrame(columns=["Date", "Close"])
    if "Close" not in df.columns:
        raise ValueError("yfinance VIX result does not contain a Close column")

    out = df[["Close"]].reset_index()
    out["Date"] = pd.to_datetime(out["Date"]).dt.date
    return out[["Date", "Close"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch futures bars from Databento and VIX from yfinance.")
    parser.add_argument("--key", help="Databento API key. Defaults to DATABENTO_KEY env var.")
    parser.add_argument("--symbol", default="MNQ.FUT", help="Databento parent symbol, e.g. MNQ.FUT.")
    parser.add_argument("--start", default="2019-01-01", help="Start date YYYY-MM-DD.")
    parser.add_argument("--end", default=date.today().isoformat(), help="End date YYYY-MM-DD.")
    parser.add_argument("--vix-only", action="store_true", help="Fetch only VIX data; no Databento key needed.")
    parser.add_argument("--output-dir", default="data", help="Directory for output CSV files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching VIX daily closes from {args.start} to {args.end}...")
    vix = fetch_vix(args.start, args.end)
    vix_path = output_dir / "vix_daily.csv"
    vix.to_csv(vix_path, index=False)
    print(f"Saved {len(vix):,} VIX rows to {vix_path}")

    if args.vix_only:
        return

    api_key = args.key or os.environ.get("DATABENTO_KEY")
    if not api_key:
        raise SystemExit(
            "DATABENTO_KEY is not configured. Export it in your shell or pass --key; never hardcode it in code."
        )

    print(f"Fetching {args.symbol} 1-minute bars from Databento from {args.start} to {args.end}...")
    bars = fetch_databento_bars(api_key, args.symbol, args.start, args.end)
    bars_path = output_dir / f"{instrument_code(args.symbol)}_1m.csv"
    bars.to_csv(bars_path, index=False)

    if bars.empty:
        print(f"Saved 0 bars to {bars_path}")
        return

    print(f"Saved {len(bars):,} bars to {bars_path}")
    print(f"Date range: {bars['timestamp'].min()} to {bars['timestamp'].max()}")


if __name__ == "__main__":
    main()
