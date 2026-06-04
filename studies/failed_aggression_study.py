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


def analyze(engine: BacktestEngine) -> pd.DataFrame:
    rows = []
    dates = list(engine.daily_bars.index)
    for idx, date in enumerate(dates[:-1]):
        next_date = dates[idx + 1]
        # Study only outcomes that would be traded Tuesday-Friday.
        if next_date.dayofweek not in {1, 2, 3, 4}:
            continue

        session_bars = engine.session_bars_by_date.get(date)
        next_bars = engine.session_bars_by_date.get(next_date)
        if session_bars is None or next_bars is None or session_bars.empty or next_bars.empty:
            continue

        price_direction = direction(float(session_bars.iloc[-1]["close"]) - float(session_bars.iloc[0]["open"]))
        if price_direction == "flat":
            continue

        up_volume = float(session_bars.loc[session_bars["close"] > session_bars["open"], "volume"].sum())
        down_volume = float(session_bars.loc[session_bars["close"] < session_bars["open"], "volume"].sum())
        flow_direction = "up" if up_volume > down_volume else "down" if down_volume > up_volume else "flat"
        if flow_direction == "flat" or up_volume + down_volume <= 0:
            continue

        flow_ratio = max(up_volume, down_volume) / (up_volume + down_volume)
        real_delta = real_delta_for(engine, date)
        real_delta_direction = direction(real_delta) if real_delta is not None else None
        next_day_return_ticks = (float(next_bars.iloc[-1]["close"]) - float(next_bars.iloc[0]["open"])) / engine.spec["tick_size"]
        next_day_direction = direction(next_day_return_ticks)

        row = {
            "date": date.date().isoformat(),
            "next_date": next_date.date().isoformat(),
            "period": period_for_date(next_date),
            "year": next_date.year,
            "price_direction": price_direction,
            "flow_direction": flow_direction,
            "flow_ratio": flow_ratio,
            "real_delta_direction": real_delta_direction,
            "real_session_delta": real_delta,
            "is_disagreement": price_direction != flow_direction,
            "next_day_return_ticks": next_day_return_ticks,
            "next_day_direction": next_day_direction,
            "next_day_followed_flow": next_day_direction == flow_direction,
            "next_day_followed_price": next_day_direction == price_direction,
            "next_day_followed_real_delta": next_day_direction == real_delta_direction if real_delta_direction in {"up", "down"} else None,
            "strength_bucket": strength_bucket(flow_ratio),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def direction(value: float | None) -> str:
    if value is None:
        return "flat"
    if value > 0:
        return "up"
    if value < 0:
        return "down"
    return "flat"


def real_delta_for(engine: BacktestEngine, date: pd.Timestamp) -> float | None:
    if engine.orderflow is None:
        return None
    summary = engine.orderflow.daily_summaries.get(date)
    if summary is None:
        return None
    return summary.get("session_delta")


def period_for_date(date: pd.Timestamp) -> str:
    if TRAIN_START <= date <= TRAIN_END:
        return "training"
    if HOLDOUT_START <= date <= HOLDOUT_END:
        return "holdout"
    return "other"


def strength_bucket(flow_ratio: float) -> str:
    if flow_ratio < 0.6:
        return "mild"
    if flow_ratio < 0.7:
        return "medium"
    return "strong"


def hit_rate(series: pd.Series) -> float:
    valid = series.dropna()
    return float(valid.mean() * 100) if len(valid) else 0.0


def count_true(series: pd.Series) -> int:
    return int(series.fillna(False).sum())


def avg_signed_move_for_hits(df: pd.DataFrame, flag_column: str) -> float:
    subset = df[df[flag_column].fillna(False)]
    if subset.empty:
        return 0.0
    return float(subset["next_day_return_ticks"].mean())


def abs_avg_move(df: pd.DataFrame) -> float:
    return float(df["next_day_return_ticks"].abs().mean()) if not df.empty else 0.0


def markdown_table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    headers = list(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def build_report(df: pd.DataFrame) -> tuple[str, str]:
    agreement = df[~df["is_disagreement"]]
    disagreement = df[df["is_disagreement"]]
    training = df[df["period"] == "training"]
    holdout = df[df["period"] == "holdout"]
    train_dis = training[training["is_disagreement"]]
    holdout_dis = holdout[holdout["is_disagreement"]]

    lines = ["FAILED AGGRESSION STUDY", "========================", ""]
    lines.append(f"Total sessions: {len(df):,}")
    lines.append(f"Agreement days: {len(agreement):,} ({len(agreement) / len(df) * 100 if len(df) else 0:.1f}%)")
    lines.append(f"Disagreement days: {len(disagreement):,} ({len(disagreement) / len(df) * 100 if len(df) else 0:.1f}%)")
    lines.append("")

    flow_count = count_true(disagreement["next_day_followed_flow"])
    price_count = count_true(disagreement["next_day_followed_price"])
    lines.append("AFTER DISAGREEMENT DAYS (bar-data proxy):")
    lines.append(
        f"  Next day follows FLOW direction:    {hit_rate(disagreement['next_day_followed_flow']):.1f}% "
        f"({flow_count:,} / {len(disagreement):,})  avg move: {avg_signed_move_for_hits(disagreement, 'next_day_followed_flow'):+.1f} ticks"
    )
    lines.append(
        f"  Next day follows PRICE direction:   {hit_rate(disagreement['next_day_followed_price']):.1f}% "
        f"({price_count:,} / {len(disagreement):,})  avg move: {avg_signed_move_for_hits(disagreement, 'next_day_followed_price'):+.1f} ticks"
    )
    lines.append(f"  Average absolute next-day move:     {abs_avg_move(disagreement):.1f} ticks")
    lines.append("")
    lines.append("AFTER AGREEMENT DAYS (control group):")
    lines.append(f"  Average absolute next-day move:     {abs_avg_move(agreement):.1f} ticks")
    lines.append("")

    split_rows = [
        [
            "Disagreement frequency",
            f"{len(train_dis) / len(training) * 100 if len(training) else 0:.1f}%",
            f"{len(holdout_dis) / len(holdout) * 100 if len(holdout) else 0:.1f}%",
        ],
        ["Flow-correct rate", f"{hit_rate(train_dis['next_day_followed_flow']):.1f}%", f"{hit_rate(holdout_dis['next_day_followed_flow']):.1f}%"],
        ["Price-correct rate", f"{hit_rate(train_dis['next_day_followed_price']):.1f}%", f"{hit_rate(holdout_dis['next_day_followed_price']):.1f}%"],
    ]
    lines.append("TRAIN / HOLDOUT SPLIT:")
    lines.append(markdown_table(["Metric", "Training (2019-2023)", "Holdout (2024-2026)"], split_rows))
    lines.append("")

    real = df[df["real_delta_direction"].isin(["up", "down"])].copy()
    real_agree = real[real["real_delta_direction"] == real["flow_direction"]]
    real_disagree = real[real["real_delta_direction"] != real["flow_direction"]]
    lines.append(f"REAL DELTA vs PROXY ({len(real):,} tick-data sessions only):")
    lines.append(
        f"  Proxy and real delta agree on flow direction: {len(real_agree):,} / {len(real):,} "
        f"({len(real_agree) / len(real) * 100 if len(real) else 0:.1f}%)"
    )
    lines.append("  When they disagree, which predicts next day better:")
    lines.append(f"    Proxy correct: {hit_rate(real_disagree['next_day_followed_flow']):.1f}%")
    lines.append(f"    Real delta correct: {hit_rate(real_disagree['next_day_followed_real_delta']):.1f}%")
    lines.append("")

    lines.append("BY STRENGTH OF DISAGREEMENT:")
    for bucket, label in [("mild", "Mild (flow/price ratio 0.5-0.6)"), ("medium", "Medium (flow/price ratio 0.6-0.7)"), ("strong", "Strong (flow/price ratio 0.7+)")]:
        subset = disagreement[disagreement["strength_bucket"] == bucket]
        lines.append(f"  {label}: next day flow-correct {hit_rate(subset['next_day_followed_flow']):.1f}% ({len(subset):,})")

    lines.append("")
    lines.append("DECISION GATE DIAGNOSTICS:")
    lines.append(f"  Disagreement days >= 30%: {'PASS' if len(disagreement) / len(df) >= 0.30 else 'FAIL'}")
    best_train = max(hit_rate(train_dis["next_day_followed_flow"]), hit_rate(train_dis["next_day_followed_price"]))
    best_holdout = max(hit_rate(holdout_dis["next_day_followed_flow"]), hit_rate(holdout_dis["next_day_followed_price"]))
    lines.append(f"  Directional hit >= 55% in both splits: {'PASS' if best_train >= 55 and best_holdout >= 55 else 'FAIL'}")
    lines.append(f"  Proxy/real delta agreement >= 70%: {'PASS' if len(real) and len(real_agree) / len(real) >= 0.70 else 'FAIL'}")

    markdown = ["# Failed Aggression Study", "", *lines]
    return "\n".join(lines), "\n".join(markdown) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run failed aggression statistical study.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix)
    df = analyze(engine)

    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "failed_aggression_study.csv", index=False)
    console, markdown = build_report(df)
    (output_dir / "failed_aggression_study.md").write_text(markdown)
    print(console)


if __name__ == "__main__":
    main()
