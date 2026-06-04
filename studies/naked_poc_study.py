from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine  # noqa: E402


TRAIN_START = pd.Timestamp("2019-05-05", tz="America/New_York").normalize()
TRAIN_END = pd.Timestamp("2023-12-31", tz="America/New_York").normalize()
HOLDOUT_START = pd.Timestamp("2024-01-01", tz="America/New_York").normalize()
HOLDOUT_END = pd.Timestamp("2026-06-02", tz="America/New_York").normalize()
FILL_WINDOWS = [1, 2, 3, 5, 10, 20]


def analyze(engine: BacktestEngine, max_days: int = 20) -> pd.DataFrame:
    if engine.microstructure is None:
        raise ValueError("Engine must load data before running the study")

    dates = list(engine.daily_bars.index)
    rows = []
    for idx, date in enumerate(dates[:-1]):
        profile = engine.microstructure.daily_profiles.get(date, {})
        poc = profile.get("poc")
        if poc is None:
            continue

        next_date = dates[idx + 1]
        next_bars = engine.session_bars_by_date.get(next_date)
        if next_bars is None or next_bars.empty:
            continue
        next_open = float(next_bars.iloc[0]["open"])
        distance_ticks = abs(next_open - float(poc)) / engine.spec["tick_size"]
        direction = "above" if float(poc) > next_open else "below" if float(poc) < next_open else "at"

        days_to_fill = None
        fill_date = None
        max_idx = min(idx + max_days, len(dates) - 1)
        for forward_idx in range(idx + 1, max_idx + 1):
            check_date = dates[forward_idx]
            bars = engine.session_bars_by_date.get(check_date)
            if bars is None or bars.empty:
                continue
            if ((bars["low"] <= float(poc)) & (bars["high"] >= float(poc))).any():
                days_to_fill = forward_idx - idx
                fill_date = check_date.date().isoformat()
                break

        row = {
            "date": date.date().isoformat(),
            "poc_price": float(poc),
            "next_open": next_open,
            "distance_ticks": float(distance_ticks),
            "days_to_fill": days_to_fill,
            "fill_date": fill_date,
            "filled_within_1": days_to_fill is not None and days_to_fill <= 1,
            "filled_within_2": days_to_fill is not None and days_to_fill <= 2,
            "filled_within_3": days_to_fill is not None and days_to_fill <= 3,
            "filled_within_5": days_to_fill is not None and days_to_fill <= 5,
            "filled_within_10": days_to_fill is not None and days_to_fill <= 10,
            "filled_within_20": days_to_fill is not None and days_to_fill <= 20,
            "direction_to_poc": direction,
            "period": period_for_date(date),
            "year": date.year,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def period_for_date(date: pd.Timestamp) -> str:
    if TRAIN_START <= date <= TRAIN_END:
        return "training"
    if HOLDOUT_START <= date <= HOLDOUT_END:
        return "holdout"
    return "other"


def fill_count(df: pd.DataFrame, window: int) -> int:
    return int(df[f"filled_within_{window}"].sum()) if not df.empty else 0


def fill_rate(df: pd.DataFrame, window: int) -> float:
    return fill_count(df, window) / len(df) * 100 if len(df) else 0.0


def average_days_to_fill(df: pd.DataFrame) -> float:
    filled = pd.to_numeric(df["days_to_fill"], errors="coerce").dropna()
    return float(filled.mean()) if not filled.empty else 0.0


def median_days_to_fill(df: pd.DataFrame) -> float:
    filled = pd.to_numeric(df["days_to_fill"], errors="coerce").dropna()
    return float(filled.median()) if not filled.empty else 0.0


def distance_bucket(distance_ticks: float) -> str:
    if distance_ticks < 50:
        return "<50"
    if distance_ticks < 100:
        return "50-100"
    if distance_ticks < 200:
        return "100-200"
    return "200+"


def distance_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in ["<50", "50-100", "100-200", "200+"]:
        subset = df[df["distance_bucket"] == label]
        rows.append({"bucket": label, "sessions": len(subset), "fill_5d_pct": fill_rate(subset, 5)})
    return pd.DataFrame(rows)


def age_bucket_table(df: pd.DataFrame) -> pd.DataFrame:
    # Conditional probability: after surviving to bucket start, fill within the next five trading days.
    buckets = [(1, 3, "1-3"), (4, 7, "4-7"), (8, 14, "8-14"), (15, 20, "15-20")]
    rows = []
    days = pd.to_numeric(df["days_to_fill"], errors="coerce")
    for start, _end, label in buckets:
        eligible = df[days.isna() | (days > start)]
        eligible_days = pd.to_numeric(eligible["days_to_fill"], errors="coerce")
        filled = ((eligible_days > start) & (eligible_days <= start + 5)).sum()
        rows.append({
            "age_bucket": label,
            "eligible": len(eligible),
            "fill_next_5d_pct": float(filled / len(eligible) * 100) if len(eligible) else 0.0,
        })
    return pd.DataFrame(rows)


def summary_lines(name: str, df: pd.DataFrame) -> list[str]:
    lines = [f"{name}: {len(df):,} sessions"]
    for window in FILL_WINDOWS:
        lines.append(f"  {window:>2}-day fill: {fill_rate(df, window):5.1f}% ({fill_count(df, window):,} / {len(df):,})")
    unfilled = len(df) - fill_count(df, 20)
    lines.append(f"  Never filled within 20 days: {unfilled / len(df) * 100 if len(df) else 0:5.1f}% ({unfilled:,} / {len(df):,})")
    lines.append(f"  Average days to fill: {average_days_to_fill(df):.2f}")
    lines.append(f"  Median days to fill: {median_days_to_fill(df):.0f}")
    return lines


def markdown_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    headers = list(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def build_report(df: pd.DataFrame) -> tuple[str, str, bool]:
    training = df[df["period"] == "training"].copy()
    holdout = df[df["period"] == "holdout"].copy()
    for part in (training, holdout):
        part["distance_bucket"] = part["distance_ticks"].map(distance_bucket)

    console = ["NAKED POC FILL RATE STUDY", "=========================", ""]
    console.extend(summary_lines("Training (2019-2023)", training))
    console.append("")
    console.extend(summary_lines("Holdout (2024-2026)", holdout))
    console.append("")

    side_by_side_rows = []
    for window in [1, 3, 5, 10, 20]:
        side_by_side_rows.append([
            f"POCs filled within {window} day{'s' if window != 1 else ''}",
            f"{fill_rate(training, window):.1f}% ({fill_count(training, window):,}/{len(training):,})",
            f"{fill_rate(holdout, window):.1f}% ({fill_count(holdout, window):,}/{len(holdout):,})",
        ])
    side_by_side_rows.append([
        "Never filled within 20 days",
        f"{(len(training) - fill_count(training, 20)) / len(training) * 100 if len(training) else 0:.1f}%",
        f"{(len(holdout) - fill_count(holdout, 20)) / len(holdout) * 100 if len(holdout) else 0:.1f}%",
    ])

    console.append("Training vs Holdout")
    console.append(markdown_table(["Metric", "Training", "Holdout"], side_by_side_rows))
    console.append("")

    distance_rows = []
    train_dist = distance_table(training)
    holdout_dist = distance_table(holdout)
    for bucket in ["<50", "50-100", "100-200", "200+"]:
        train_row = train_dist[train_dist["bucket"] == bucket].iloc[0]
        holdout_row = holdout_dist[holdout_dist["bucket"] == bucket].iloc[0]
        distance_rows.append([
            bucket,
            f"{train_row['fill_5d_pct']:.1f}% ({int(train_row['sessions']):,})",
            f"{holdout_row['fill_5d_pct']:.1f}% ({int(holdout_row['sessions']):,})",
        ])
    console.append("Fill rate by distance from next open")
    console.append(markdown_table(["Distance ticks", "Training 5-day", "Holdout 5-day"], distance_rows))
    console.append("")

    age_rows = []
    train_age = age_bucket_table(training)
    holdout_age = age_bucket_table(holdout)
    for bucket in ["1-3", "4-7", "8-14", "15-20"]:
        train_row = train_age[train_age["age_bucket"] == bucket].iloc[0]
        holdout_row = holdout_age[holdout_age["age_bucket"] == bucket].iloc[0]
        age_rows.append([
            bucket,
            f"{train_row['fill_next_5d_pct']:.1f}% ({int(train_row['eligible']):,})",
            f"{holdout_row['fill_next_5d_pct']:.1f}% ({int(holdout_row['eligible']):,})",
        ])
    console.append("Naked POC age vs fill rate (next 5 days)")
    console.append(markdown_table(["POC age days", "Training", "Holdout"], age_rows))
    console.append("")

    year_rows = []
    for year, group in df.groupby("year"):
        year_rows.append([year, len(group), f"{fill_rate(group, 5):.1f}%"])
    console.append("Fill rate by year")
    console.append(markdown_table(["Year", "Sessions", "5-day fill"], year_rows))
    console.append("")

    gate_pass = fill_rate(training, 5) >= 65.0 and fill_rate(holdout, 5) >= 65.0
    console.append("Decision Gate")
    console.append(f"5-day fill >= 65% in both periods: {'PASS' if gate_pass else 'FAIL'}")

    markdown = ["# Naked POC Fill Rate Study", "", *console]
    return "\n".join(console), "\n".join(markdown) + "\n", gate_pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run naked POC fill-rate study.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix)

    df = analyze(engine)
    df["distance_bucket"] = df["distance_ticks"].map(distance_bucket)
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "naked_poc_study.csv", index=False)

    console, markdown, gate_pass = build_report(df)
    (output_dir / "naked_poc_study.md").write_text(markdown)
    print(console)
    raise SystemExit(0 if gate_pass else 2)


if __name__ == "__main__":
    main()
