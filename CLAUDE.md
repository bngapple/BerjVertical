# Quant Engine

Build and maintain a Python backtest engine for systematic futures strategies.

## Project Rules

- Never hardcode API keys or secrets. Read Databento credentials from `DATABENTO_KEY`.
- Keep raw market data under `data/`; it is intentionally gitignored.
- Keep generated reports and trade exports under `output/`; it is intentionally gitignored.
- Use 1-minute bars for intraday stop and target simulation. Do not simulate stops from daily OHLC.
- Avoid lookahead bias. Strategy context must only include daily bars through the day before the current trade date.

## Core Files

- `fetch_data.py`: downloads MNQ/NQ futures bars from Databento and VIX closes from yfinance.
- `engine.py`: reusable backtest engine, trade/signal dataclasses, reports, and parameter sweeps.
- `strategies/h5_monday_long.py`: H5 Monday Long strategy and CLI runner.

## Instrument Math

- MNQ: tick size `0.25`, tick value `$0.50`, point value `$2.00`.
- NQ: tick size `0.25`, tick value `$5.00`, point value `$20.00`.
- M2K: tick size `0.10`, tick value `$0.50`, point value `$5.00`.
- MES: tick size `0.25`, tick value `$1.25`, point value `$5.00`.
