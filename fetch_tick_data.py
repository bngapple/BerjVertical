from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


DATASET = "GLBX.MDP3"
SCHEMA = "trades"
STYPE_IN = "parent"
DEFAULT_SYMBOL = "MNQ.FUT"
DEFAULT_OUTPUT_DIR = "data"
BUDGET = 95.00


@dataclass(frozen=True)
class Period:
    start: str
    end: str


ESTIMATE_PERIODS = [
    Period("2025-01-01", "2025-06-01"),
    Period("2024-06-01", "2024-12-31"),
    Period("2024-01-01", "2024-06-01"),
    Period("2023-06-01", "2023-12-31"),
    Period("2022-01-01", "2022-06-01"),
    Period("2020-02-01", "2020-04-30"),
]


def databento_client():
    api_key = os.environ.get("DATABENTO_KEY")
    if not api_key:
        raise SystemExit("DATABENTO_KEY is not configured. Export it in your shell before estimating or pulling tick data.")

    import databento as db

    return db.Historical(key=api_key)


def estimate_costs(symbol: str = DEFAULT_SYMBOL) -> list[dict]:
    client = databento_client()
    estimates = []
    print("TICK DATA COST ESTIMATE")
    print("=======================")
    print(f"Dataset: {DATASET}")
    print(f"Symbol:  {symbol}")
    print(f"Schema:  {SCHEMA}")
    print("")

    for period in ESTIMATE_PERIODS:
        cost = float(
            client.metadata.get_cost(
                dataset=DATASET,
                symbols=symbol,
                stype_in=STYPE_IN,
                schema=SCHEMA,
                start=period.start,
                end=period.end,
            )
        )
        estimates.append({"start": period.start, "end": period.end, "cost": cost})
        print(f"  {period.start} to {period.end}: ${cost:.2f}")

    print_recommendation(estimates)
    return estimates


def print_recommendation(estimates: list[dict]) -> None:
    total = 0.0
    selected = []
    for estimate in estimates:
        if total + estimate["cost"] <= BUDGET:
            selected.append(estimate)
            total += estimate["cost"]

    print("")
    print(f"RECOMMENDED PULL (under ${BUDGET:.0f} budget, recent periods first):")
    if not selected:
        print("  No listed period fits under the budget. Try a shorter custom date range.")
        return
    for index, estimate in enumerate(selected, start=1):
        print(f"  Period {index}: {estimate['start']} to {estimate['end']}  (${estimate['cost']:.2f})")
    print(f"  Total estimated cost: ${total:.2f}")
    print(f"  Remaining budget:     ${BUDGET - total:.2f}")
    print("")
    print("Estimate complete. No data was pulled.")


def pull_ticks(symbol: str, start: str, end: str, output_dir: str = DEFAULT_OUTPUT_DIR) -> Path:
    client = databento_client()
    print(f"Fetching {symbol} tick trades from {start} to {end}...")
    data = client.timeseries.get_range(
        dataset=DATASET,
        symbols=symbol,
        stype_in=STYPE_IN,
        schema=SCHEMA,
        start=start,
        end=end,
    )
    df = normalize_trades(data.to_df())
    output_path = Path(output_dir) / f"{instrument_code(symbol)}_ticks_{clean_date(start)}_{clean_date(end)}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} ticks to {output_path}")
    if not df.empty:
        print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    return output_path


def normalize_trades(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "price", "size", "side"])

    df = df.reset_index() if "ts_event" not in df.columns and df.index.name == "ts_event" else df.copy()
    if "ts_event" in df.columns:
        df = df.rename(columns={"ts_event": "timestamp"})
    elif "timestamp" not in df.columns:
        raise ValueError("Databento trades result does not contain ts_event or timestamp")

    required = ["timestamp", "price", "size"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Databento trades result missing required columns: {missing}")

    keep_columns = ["timestamp", "price", "size"]
    if "side" in df.columns:
        keep_columns.append("side")
    if "symbol" in df.columns:
        keep_columns.append("symbol")
    df = df[keep_columns].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0).astype("int64")
    df = df.dropna(subset=["price"])

    if df["price"].max() > 1_000_000:
        df["price"] = df["price"] / 1_000_000_000

    if "symbol" in df.columns:
        df = filter_active_outrights(df)

    if "side" in df.columns:
        df["side"] = df["side"].map(normalize_side).fillna("unknown")
    else:
        df["side"] = "unknown"

    df["timestamp"] = df["timestamp"].dt.tz_convert("America/New_York")
    return df[["timestamp", "price", "size", "side"]].sort_values("timestamp").reset_index(drop=True)


def filter_active_outrights(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["symbol"].astype(str).str.contains("-", regex=False)].copy()
    if df.empty:
        return df

    df["_date"] = df["timestamp"].dt.tz_convert("America/New_York").dt.normalize()
    daily_size = df.groupby(["_date", "symbol"], as_index=False)["size"].sum()
    active_symbols = daily_size.loc[daily_size.groupby("_date")["size"].idxmax(), ["_date", "symbol"]]
    df = df.merge(active_symbols, on=["_date", "symbol"], how="inner")
    return df.drop(columns=["symbol", "_date"])


def normalize_side(value) -> str:
    side = str(value).strip().upper()
    if side in {"A", "ASK", "BUY"}:
        return "buy"
    if side in {"B", "BID", "SELL"}:
        return "sell"
    return "unknown"


def instrument_code(symbol: str) -> str:
    return symbol.split(".", 1)[0].lower().replace("/", "_")


def clean_date(value: str) -> str:
    return pd.Timestamp(value).date().isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate or fetch MNQ tick trade data from Databento.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--estimate", action="store_true", help="Estimate Databento costs only; does not pull data.")
    mode.add_argument("--pull", action="store_true", help="Pull one explicit tick-data period.")
    parser.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Databento parent symbol, e.g. MNQ.FUT.")
    parser.add_argument("--start", help="Pull start date YYYY-MM-DD. Required with --pull.")
    parser.add_argument("--end", help="Pull end date YYYY-MM-DD. Required with --pull.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for tick CSV outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.estimate:
        estimate_costs(args.symbol)
        return

    if args.pull:
        if not args.start or not args.end:
            raise SystemExit("--pull requires --start and --end")
        pull_ticks(args.symbol, args.start, args.end, args.output_dir)


if __name__ == "__main__":
    main()
