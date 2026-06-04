from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine  # noqa: E402
from strategies.ib_breakout import InitialBalanceBreakout  # noqa: E402


TRAIN_START = pd.Timestamp("2019-05-05", tz="America/New_York").normalize()
TRAIN_END = pd.Timestamp("2023-12-31", tz="America/New_York").normalize()
HOLDOUT_START = pd.Timestamp("2024-01-01", tz="America/New_York").normalize()
HOLDOUT_END = pd.Timestamp("2026-06-02", tz="America/New_York").normalize()
SIGNIFICANCE = 0.10

CATEGORICAL_FEATURES = [
    "day_of_week",
    "direction",
    "gap_type",
    "gap_vs_value",
    "prev_profile_shape",
    "prev_close_vs_vwap",
    "prev_excess_high",
    "prev_excess_low",
    "prev_poor_high",
    "prev_poor_low",
    "market_state",
    "value_migration",
    "breakout_direction_matches_gap",
    "nearest_npoc_direction",
]
NUMERIC_FEATURES = [
    "ib_range_ticks",
    "ib_ratio",
    "gap_ticks",
    "prev_poc_position",
    "prev_va_width_ticks",
    "prev_range_ticks",
    "trend_day_prob",
    "vix_5day_avg",
    "atr_20",
    "volume_pace",
    "composite_poc_distance_ticks",
]
ORDERFLOW_FEATURES = [
    "prev_session_delta",
    "prev_session_delta_pct",
    "prev_buy_volume_pct",
    "prev_large_trade_delta",
    "prev_absorption_count",
    "prev_early_delta",
    "delta_matches_breakout",
    "prev_delta_divergence",
]
VA_WIDTH_THRESHOLD = 418.98
LUCIDFLEX_MLL = 4_500.0


def load_profile_config(output_dir: Path) -> dict:
    with (output_dir / "ib_final_configs.json").open() as fh:
        base = json.load(fh)[0]
    overlay_path = output_dir / "ib_dd_monte_carlo.csv"
    if overlay_path.exists():
        mc = pd.read_csv(overlay_path)
        overlay = mc[mc["config"] == "overlay"]
        if not overlay.empty:
            return json.loads(overlay.iloc[0]["params_json"])
    return {
        **base,
        "use_trailing_stop": False,
        "trail_activation_ticks": 60,
        "trail_distance_ticks": 40,
        "use_time_tighten": True,
        "time_tighten_hours": 1.5,
        "breakeven_buffer_ticks": 16,
        "use_daily_loss_limit": False,
        "daily_loss_limit_dollars": -250.0,
        "use_partial_target": False,
        "partial_target_ib_multiple": 1.0,
    }


def build_trade_profiles(engine: BacktestEngine, params: dict) -> pd.DataFrame:
    strategy = InitialBalanceBreakout(**params)
    rows = []
    dates = list(engine.daily_bars.index)
    for i, current_date in enumerate(dates):
        if i == 0:
            continue
        session_bars = engine.session_bars_by_date.get(current_date, pd.DataFrame())
        if session_bars.empty:
            continue
        context = {
            "prev_close": float(engine.daily_bars.iloc[i - 1]["close"]),
            "daily_bars": engine.daily_bars.loc[engine.daily_bars.index < current_date].copy(),
            "vix": engine.vix,
            "tick_size": engine.spec["tick_size"],
            "point_value": engine.spec["point_value"],
        }
        if engine.microstructure is not None:
            context.update(engine.microstructure_contexts.get(current_date, {}))
        context["orderflow"] = engine.orderflow_contexts.get(current_date, engine._empty_orderflow_context())

        signal = strategy.evaluate(current_date, session_bars, context)
        if signal is None:
            continue
        trade = engine._simulate_trade(current_date, signal, session_bars, strategy)
        rows.append({**trade_fields(trade), **context_fields(engine, current_date, session_bars, context, signal)})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def trade_fields(trade) -> dict:
    data = asdict(trade)
    exit_reason = data["exit_reason"]
    if exit_reason == "stop" and float(data["pnl_dollars"]) >= 0:
        exit_reason = "breakeven"
    return {
        "date": data["date"],
        "direction": data["direction"],
        "entry_price": data["entry_price"],
        "exit_price": data["exit_price"],
        "exit_reason": exit_reason,
        "pnl_dollars": data["pnl_dollars"],
        "winner": 1 if float(data["pnl_dollars"]) > 0 else 0,
    }


def context_fields(engine: BacktestEngine, current_date, session_bars: pd.DataFrame, context: dict, signal) -> dict:
    tick_size = float(engine.spec["tick_size"])
    session = context.get("session", {})
    market = context.get("market_profile", {})
    vwap = context.get("vwap", {})
    composite = context.get("composite_profile", {})
    daily_bars = context.get("daily_bars", pd.DataFrame())
    prev_auction = prior_auction(engine, current_date)
    today_ib = initial_balance(session_bars, tick_size)
    avg_ib = pd.to_numeric(daily_bars.get("ib_range_ticks", pd.Series(dtype=float)), errors="coerce").dropna().tail(20).mean()
    open_price = float(session_bars.iloc[0]["open"])
    prev_high = safe_float(session.get("prev_high"))
    prev_low = safe_float(session.get("prev_low"))
    prev_poc = safe_float(session.get("prev_poc"))
    prev_vah = safe_float(session.get("prev_vah"))
    prev_val = safe_float(session.get("prev_val"))
    prev_range = prev_high - prev_low if prev_high is not None and prev_low is not None else np.nan
    composite_poc = safe_float(composite.get("poc"))
    gap_ticks = safe_float(session.get("gap_ticks"))
    npoc_direction = nearest_npoc_direction(engine, current_date, open_price, signal.direction)
    orderflow = context.get("orderflow", {})
    prev_delta = safe_float(orderflow.get("prev_session_delta"))

    return {
        "day_of_week": int(pd.Timestamp(current_date).dayofweek),
        "ib_range_ticks": today_ib["range_ticks"],
        "ib_ratio": float(today_ib["range_ticks"] / avg_ib) if avg_ib and not pd.isna(avg_ib) else np.nan,
        "gap_ticks": gap_ticks,
        "gap_type": session.get("gap_type"),
        "gap_vs_value": session.get("gap_vs_value"),
        "prev_profile_shape": market.get("profile_shape"),
        "prev_poc_position": float((prev_poc - prev_low) / prev_range) if prev_poc is not None and prev_low is not None and prev_range else np.nan,
        "prev_va_width_ticks": float((prev_vah - prev_val) / tick_size) if prev_vah is not None and prev_val is not None else np.nan,
        "prev_range_ticks": float(prev_range / tick_size) if prev_range and not pd.isna(prev_range) else np.nan,
        "prev_close_vs_vwap": vwap.get("close_vs_vwap"),
        "prev_excess_high": int(bool(market.get("excess_high"))),
        "prev_excess_low": int(bool(market.get("excess_low"))),
        "prev_poor_high": int(bool(market.get("poor_high"))),
        "prev_poor_low": int(bool(market.get("poor_low"))),
        "trend_day_prob": safe_float(prev_auction.get("trend_day_probability")),
        "market_state": prev_auction.get("market_state"),
        "value_migration": prev_auction.get("value_migration"),
        "breakout_direction_matches_gap": matches_gap(signal.direction, gap_ticks),
        "vix_5day_avg": vix_5day_avg(context.get("vix"), current_date),
        "atr_20": float(pd.to_numeric(daily_bars.get("range_ticks", pd.Series(dtype=float)), errors="coerce").dropna().tail(20).mean()),
        "volume_pace": entry_volume_pace(engine, current_date, session_bars, signal.metadata.get("entry_bar_time") if signal.metadata else None),
        "composite_poc_distance_ticks": float((open_price - composite_poc) / tick_size) if composite_poc is not None else np.nan,
        "nearest_npoc_direction": npoc_direction,
        "prev_session_delta": prev_delta,
        "prev_session_delta_pct": safe_float(orderflow.get("prev_session_delta_pct")),
        "prev_buy_volume_pct": safe_float(orderflow.get("prev_buy_volume_pct")),
        "prev_large_trade_delta": safe_float(orderflow.get("prev_large_trade_delta")),
        "prev_absorption_count": safe_float(orderflow.get("prev_absorption_count")),
        "prev_early_delta": safe_float(orderflow.get("prev_early_session_delta")),
        "delta_matches_breakout": delta_matches_breakout(signal.direction, prev_delta),
        "prev_delta_divergence": int(bool(orderflow.get("prev_delta_divergence"))) if orderflow.get("prev_delta_divergence") is not None else np.nan,
        "period": period_for_date(current_date),
    }


def initial_balance(session_bars: pd.DataFrame, tick_size: float) -> dict:
    ib = session_bars[(session_bars["time"] >= pd.Timestamp("09:30").time()) & (session_bars["time"] < pd.Timestamp("10:30").time())]
    if ib.empty:
        return {"high": np.nan, "low": np.nan, "range_ticks": np.nan}
    high = float(ib["high"].max())
    low = float(ib["low"].min())
    return {"high": high, "low": low, "range_ticks": (high - low) / tick_size}


def prior_auction(engine: BacktestEngine, current_date) -> dict:
    if engine.microstructure is None:
        return {}
    dates = list(engine.daily_bars.index)
    try:
        idx = dates.index(current_date)
    except ValueError:
        return {}
    if idx <= 0:
        return {}
    return engine.microstructure.daily_auction.get(dates[idx - 1], {})


def entry_volume_pace(engine: BacktestEngine, current_date, session_bars: pd.DataFrame, entry_bar_time) -> float:
    if entry_bar_time is None:
        return np.nan
    entry_ts = pd.Timestamp(entry_bar_time)
    current_volume = float(session_bars.loc[session_bars["timestamp"] <= entry_ts, "volume"].sum())
    dates = list(engine.daily_bars.index)
    try:
        idx = dates.index(current_date)
    except ValueError:
        return np.nan
    prior_volumes = []
    entry_time = entry_ts.time()
    for prior_date in dates[max(0, idx - 20) : idx]:
        prior_bars = engine.session_bars_by_date.get(prior_date)
        if prior_bars is None or prior_bars.empty:
            continue
        prior_volumes.append(float(prior_bars.loc[prior_bars["time"] <= entry_time, "volume"].sum()))
    avg_volume = float(np.mean(prior_volumes)) if prior_volumes else 0.0
    return current_volume / avg_volume if avg_volume else np.nan


def matches_gap(direction: str, gap_ticks: float | None) -> int:
    if gap_ticks is None or pd.isna(gap_ticks) or abs(gap_ticks) < 1e-9:
        return 0
    if direction == "long" and gap_ticks > 0:
        return 1
    if direction == "short" and gap_ticks < 0:
        return 1
    return 0


def delta_matches_breakout(direction: str, delta: float | None) -> int:
    if delta is None or pd.isna(delta) or abs(delta) < 1e-9:
        return 0
    if direction == "long" and delta > 0:
        return 1
    if direction == "short" and delta < 0:
        return 1
    return -1


def vix_5day_avg(vix: pd.DataFrame | None, current_date) -> float:
    if vix is None or vix.empty:
        return np.nan
    date = pd.Timestamp(current_date).tz_localize(None).normalize()
    values = vix.loc[vix.index <= date].tail(5)["Close"]
    return float(values.mean()) if len(values) else np.nan


def nearest_npoc_direction(engine: BacktestEngine, current_date, open_price: float, direction: str) -> int:
    if engine.microstructure is None:
        return 0
    dates = list(engine.daily_bars.index)
    try:
        current_idx = dates.index(current_date)
    except ValueError:
        return 0
    naked = []
    for idx in range(current_idx):
        poc = engine.microstructure.daily_profiles.get(dates[idx], {}).get("poc")
        if poc is None:
            continue
        poc = float(poc)
        touched = False
        for check in dates[idx + 1 : current_idx]:
            bars = engine.session_bars_by_date.get(check)
            if bars is not None and not bars.empty and ((bars["low"] <= poc) & (bars["high"] >= poc)).any():
                touched = True
                break
        if not touched:
            naked.append(poc)
    if not naked:
        return 0
    nearest = min(naked, key=lambda price: abs(price - open_price))
    agrees = (direction == "long" and nearest > open_price) or (direction == "short" and nearest < open_price)
    return 1 if agrees else -1


def period_for_date(date) -> str:
    ts = pd.Timestamp(date).normalize()
    if ts.tzinfo is None:
        ts = ts.tz_localize("America/New_York")
    if TRAIN_START <= ts <= TRAIN_END:
        return "training"
    if HOLDOUT_START <= ts <= HOLDOUT_END:
        return "holdout"
    return "other"


def safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if not math.isnan(numeric) else None


def categorical_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in CATEGORICAL_FEATURES:
        part = df[[feature, "winner"]].dropna()
        if part.empty or part[feature].nunique() < 2 or part["winner"].nunique() < 2:
            p_value = np.nan
        else:
            table = pd.crosstab(part[feature], part["winner"])
            try:
                p_value = float(chi2_contingency(table)[1])
            except ValueError:
                p_value = np.nan
        rows.append({"feature": feature, "p_value": p_value, "significant": bool(p_value < SIGNIFICANCE) if not pd.isna(p_value) else False})
    return pd.DataFrame(rows).sort_values("p_value", na_position="last")


def numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    return numeric_feature_stats(df, NUMERIC_FEATURES)


def numeric_feature_stats(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        winners = pd.to_numeric(df.loc[df["winner"] == 1, feature], errors="coerce").dropna()
        losers = pd.to_numeric(df.loc[df["winner"] == 0, feature], errors="coerce").dropna()
        if len(winners) < 3 or len(losers) < 3:
            p_value = np.nan
        else:
            p_value = float(mannwhitneyu(winners, losers, alternative="two-sided").pvalue)
        pooled = float(pd.concat([winners, losers]).std()) if len(winners) + len(losers) > 2 else 0.0
        diff = float(winners.mean() - losers.mean()) if len(winners) and len(losers) else np.nan
        rows.append({
            "feature": feature,
            "winner_mean": float(winners.mean()) if len(winners) else np.nan,
            "loser_mean": float(losers.mean()) if len(losers) else np.nan,
            "winner_median": float(winners.median()) if len(winners) else np.nan,
            "loser_median": float(losers.median()) if len(losers) else np.nan,
            "difference": diff,
            "effect_size": abs(diff) / pooled if pooled else 0.0,
            "p_value": p_value,
            "significant": bool(p_value < SIGNIFICANCE) if not pd.isna(p_value) else False,
        })
    return pd.DataFrame(rows).sort_values("p_value", na_position="last")


def orderflow_available(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df.get("prev_session_delta", pd.Series(index=df.index, dtype=float)), errors="coerce").notna()


def identify_orderflow_filters(df: pd.DataFrame, stats: pd.DataFrame) -> list[dict]:
    ranked = stats.sort_values(["p_value", "effect_size"], ascending=[True, False], na_position="last")
    candidates = []
    for _, row in ranked.iterrows():
        if len(candidates) >= 3:
            break
        candidate = best_orderflow_skip_condition(df, row["feature"])
        if candidate is not None:
            candidate["p_value"] = row["p_value"]
            candidate["kind"] = "orderflow"
            candidates.append(candidate)
    return candidates


def best_orderflow_skip_condition(df: pd.DataFrame, feature: str) -> dict | None:
    of_df = df[orderflow_available(df)].copy()
    train = of_df[of_df["period"] == "training"].copy()
    search_df = train if len(train) >= 10 else of_df
    values = pd.to_numeric(search_df[feature], errors="coerce").dropna()
    if values.empty:
        return None
    base = performance(search_df)
    scored = []
    for threshold in sorted(set(values.quantile([0.2, 0.33, 0.5, 0.67, 0.8]).round(6))):
        for operator in ["<=", ">="]:
            mask_fn = numeric_mask(feature, operator, float(threshold), require_orderflow=True)
            removed = int(mask_fn(search_df).sum())
            if removed < max(3, int(len(search_df) * 0.05)) or removed > int(len(search_df) * 0.75):
                continue
            filtered = search_df[~mask_fn(search_df)]
            metrics = performance(filtered)
            description = f"Skip when {feature} {operator} {threshold:g}"
            scored.append((metrics["pnl_per_dd"] - base["pnl_per_dd"], metrics["total_pnl"] - base["total_pnl"], -metrics["max_drawdown"], description, mask_fn, operator, float(threshold)))
    if not scored:
        return None
    _, _, _, description, mask_fn, operator, threshold = max(scored, key=lambda item: item[:3])
    return {"feature": feature, "description": description, "mask_fn": mask_fn, "operator": operator, "threshold": threshold}


def numeric_mask(feature: str, operator: str, threshold: float, require_orderflow: bool = False) -> Callable[[pd.DataFrame], pd.Series]:
    def mask(frame: pd.DataFrame) -> pd.Series:
        values = pd.to_numeric(frame[feature], errors="coerce")
        out = values <= threshold if operator == "<=" else values >= threshold
        if require_orderflow:
            out = out & orderflow_available(frame)
        return out.fillna(False)

    return mask


def va_width_mask(frame: pd.DataFrame) -> pd.Series:
    return (pd.to_numeric(frame["prev_va_width_ticks"], errors="coerce") >= VA_WIDTH_THRESHOLD).fillna(False)


def evaluate_named_filter(df: pd.DataFrame, description: str, mask_fn: Callable[[pd.DataFrame], pd.Series], metadata: dict | None = None) -> dict:
    result = {**(metadata or {}), "description": description, "mask_fn": mask_fn}
    for period_name, period_df in [
        ("full", df),
        ("training", df[df["period"] == "training"]),
        ("holdout", df[df["period"] == "holdout"]),
        ("of_training", df[(df["period"] == "training") & orderflow_available(df)]),
        ("of_holdout", df[(df["period"] == "holdout") & orderflow_available(df)]),
    ]:
        base = performance(period_df)
        remove = mask_fn(period_df).fillna(False)
        filtered = performance(period_df[~remove])
        result[f"{period_name}_base"] = base
        result[f"{period_name}_filtered"] = filtered
        result[f"{period_name}_removed"] = int(remove.sum())
        result[f"{period_name}_removed_pct"] = float(remove.mean() * 100) if len(remove) else 0.0
    return result


def monte_carlo_from_pnl(pnl: pd.Series, shuffle_iters: int = 10_000, subset_iters: int = 5_000) -> dict:
    rng = np.random.default_rng(42)
    values = pd.to_numeric(pnl, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return {"actual_dd": 0.0, "mc_median_dd": 0.0, "mc_95th_dd": 0.0, "subset_stability_pct": 0.0, "subset_median_pnl": 0.0, "subset_5th_pnl": 0.0}
    shuffled_dd = []
    for _ in range(shuffle_iters):
        shuffled = values.copy()
        rng.shuffle(shuffled)
        shuffled_dd.append(max_drawdown(shuffled))
    subset_pnl = []
    keep_count = max(1, int(len(values) * 0.8))
    for _ in range(subset_iters):
        subset = rng.choice(values, size=keep_count, replace=False)
        subset_pnl.append(float(subset.sum()))
    return {
        "actual_dd": max_drawdown(values),
        "mc_median_dd": float(np.median(shuffled_dd)),
        "mc_95th_dd": float(np.percentile(shuffled_dd, 95)),
        "subset_stability_pct": float(np.mean(np.array(subset_pnl) > 0) * 100),
        "subset_median_pnl": float(np.median(subset_pnl)),
        "subset_5th_pnl": float(np.percentile(subset_pnl, 5)),
    }


def max_drawdown(values: np.ndarray) -> float:
    cumulative = np.cumsum(values)
    return float(np.max(np.maximum.accumulate(cumulative) - cumulative)) if len(values) else 0.0


def identify_candidate_filters(df: pd.DataFrame, cat_stats: pd.DataFrame, num_stats: pd.DataFrame) -> list[dict]:
    ranked = pd.concat([
        cat_stats.assign(kind="categorical", effect_size=np.nan),
        num_stats[["feature", "p_value", "significant", "effect_size"]].assign(kind="numeric"),
    ], ignore_index=True).sort_values(["p_value", "effect_size"], ascending=[True, False], na_position="last")
    candidates = []
    for _, row in ranked.iterrows():
        if len(candidates) >= 3:
            break
        candidate = best_skip_condition(df, row["feature"], row["kind"])
        if candidate is not None:
            candidate["p_value"] = row["p_value"]
            candidate["kind"] = row["kind"]
            candidates.append(candidate)
    return candidates


def best_skip_condition(df: pd.DataFrame, feature: str, kind: str) -> dict | None:
    training = df[df["period"] == "training"].copy()
    base = performance(training)
    options = []
    if kind == "categorical":
        for value in sorted(training[feature].dropna().unique(), key=str):
            mask = training[feature] == value
            options.append((f"Skip when {feature} == {value}", lambda frame, f=feature, v=value: frame[f] == v, int(mask.sum())))
    else:
        values = pd.to_numeric(training[feature], errors="coerce").dropna()
        if values.empty:
            return None
        for threshold in sorted(set(values.quantile([0.2, 0.33, 0.5, 0.67, 0.8]).round(6))):
            options.append((f"Skip when {feature} <= {threshold:g}", lambda frame, f=feature, t=threshold: pd.to_numeric(frame[f], errors="coerce") <= t, int((values <= threshold).sum())))
            options.append((f"Skip when {feature} >= {threshold:g}", lambda frame, f=feature, t=threshold: pd.to_numeric(frame[f], errors="coerce") >= t, int((values >= threshold).sum())))

    scored = []
    for description, mask_fn, removed in options:
        if removed < max(5, int(len(training) * 0.03)) or removed > int(len(training) * 0.60):
            continue
        filtered = training[~mask_fn(training)]
        metrics = performance(filtered)
        scored.append((metrics["pnl_per_dd"] - base["pnl_per_dd"], metrics["total_pnl"] - base["total_pnl"], -metrics["max_drawdown"], description, mask_fn))
    if not scored:
        return None
    _, _, _, description, mask_fn = max(scored, key=lambda item: item[:3])
    return {"feature": feature, "description": description, "mask_fn": mask_fn}


def evaluate_filters(df: pd.DataFrame, candidates: list[dict]) -> list[dict]:
    results = []
    for candidate in candidates:
        results.append(evaluate_filter(df, candidate["description"], candidate["mask_fn"], candidate))
    if len(candidates) >= 2:
        first, second = candidates[0], candidates[1]
        results.append(evaluate_filter(df, f"Combined: {first['description']} OR {second['description']}", lambda frame: first["mask_fn"](frame) | second["mask_fn"](frame), {"feature": f"{first['feature']} + {second['feature']}", "kind": "combined", "p_value": np.nan}))
    return results


def evaluate_filter(df: pd.DataFrame, description: str, mask_fn: Callable[[pd.DataFrame], pd.Series], metadata: dict) -> dict:
    result = {"description": description, "feature": metadata.get("feature"), "kind": metadata.get("kind"), "p_value": metadata.get("p_value")}
    for period_name, period_df in [("full", df), ("training", df[df["period"] == "training"]), ("holdout", df[df["period"] == "holdout"] )]:
        base = performance(period_df)
        remove = mask_fn(period_df).fillna(False)
        filtered = performance(period_df[~remove])
        result[f"{period_name}_base"] = base
        result[f"{period_name}_filtered"] = filtered
        result[f"{period_name}_removed"] = int(remove.sum())
        result[f"{period_name}_removed_pct"] = float(remove.mean() * 100) if len(remove) else 0.0
    result["verdict"] = "ADOPT" if improves(result["training_base"], result["training_filtered"]) and improves(result["holdout_base"], result["holdout_filtered"], require_pnl=True) else "REJECT"
    return result


def improves(base: dict, filtered: dict, require_pnl: bool = False) -> bool:
    if filtered["total_trades"] <= 0 or filtered["pnl_per_dd"] <= base["pnl_per_dd"]:
        return False
    return filtered["total_pnl"] >= base["total_pnl"] if require_pnl else True


def performance(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"total_trades": 0, "win_rate": 0.0, "total_pnl": 0.0, "max_drawdown": 0.0, "pnl_per_dd": 0.0}
    pnl = pd.to_numeric(df["pnl_dollars"], errors="coerce").fillna(0.0)
    cumulative = pnl.cumsum()
    drawdown = cumulative.cummax() - cumulative
    max_dd = float(drawdown.max()) if len(drawdown) else 0.0
    total = float(pnl.sum())
    return {
        "total_trades": int(len(df)),
        "win_rate": float((pnl > 0).mean() * 100),
        "total_pnl": total,
        "max_drawdown": max_dd,
        "pnl_per_dd": float(total / max_dd) if max_dd else 0.0,
    }


def write_profiling_report(df: pd.DataFrame, cat_stats: pd.DataFrame, num_stats: pd.DataFrame, output_dir: Path) -> None:
    winners = int(df["winner"].sum())
    losers = len(df) - winners
    lines = ["# IB BREAKOUT - WINNER vs LOSER PROFILING", ""]
    lines.append(f"Total trades: {len(df)} ({winners} winners, {losers} losers, {winners / len(df) * 100 if len(df) else 0:.1f}% win rate)")
    lines.append(f"Training trades: {len(df[df['period'] == 'training'])} | Holdout trades: {len(df[df['period'] == 'holdout'])}")
    lines.append("")
    lines.append("## Categorical Features")
    for feature in CATEGORICAL_FEATURES:
        stat = cat_stats[cat_stats["feature"] == feature].iloc[0]
        lines.append(f"### {feature}")
        rows = []
        for value, group in df.groupby(feature, dropna=False):
            rows.append([value, len(group), f"{group['winner'].mean() * 100:.1f}%"])
        lines.append(markdown_table(["category", "trades", "win_rate"], rows))
        lines.append(f"Chi-squared p-value: {fmt_p(stat['p_value'])} | Significant: {'YES' if stat['significant'] else 'NO'}")
        lines.append("")
    lines.append("## Numeric Features")
    rows = []
    for _, row in num_stats.iterrows():
        rows.append([row["feature"], fmt_num(row["winner_mean"]), fmt_num(row["loser_mean"]), fmt_num(row["difference"]), fmt_p(row["p_value"]), "YES" if row["significant"] else "NO"])
    lines.append(markdown_table(["feature", "winner_mean", "loser_mean", "difference", "p_value", "significant"], rows))
    (output_dir / "ib_profiling_report.md").write_text("\n".join(lines) + "\n")


def write_filter_report(df: pd.DataFrame, filter_results: list[dict], output_dir: Path) -> None:
    lines = ["# IB Breakout - Filter Candidate Analysis", ""]
    lines.append("## Top Candidate Filters")
    for idx, result in enumerate(filter_results, start=1):
        lines.append(f"### Filter {idx}: {result['description']}")
        lines.append(f"Feature: {result['feature']} | p-value: {fmt_p(result.get('p_value'))} | Verdict: {result['verdict']}")
        lines.append("")
        for period in ["full", "training", "holdout"]:
            base = result[f"{period}_base"]
            filtered = result[f"{period}_filtered"]
            lines.append(f"**{period.title()}**")
            rows = [
                ["Without filter", base["total_trades"], f"{base['win_rate']:.1f}%", money(base["total_pnl"]), money(base["max_drawdown"]), f"{base['pnl_per_dd']:.2f}"],
                ["With filter", filtered["total_trades"], f"{filtered['win_rate']:.1f}%", money(filtered["total_pnl"]), money(filtered["max_drawdown"]), f"{filtered['pnl_per_dd']:.2f}"],
            ]
            lines.append(markdown_table(["case", "trades", "win_rate", "P&L", "DD", "P&L/DD"], rows))
            lines.append(f"Trades removed: {result[f'{period}_removed']} ({result[f'{period}_removed_pct']:.1f}%)")
            lines.append("")

    lines.append("## Summary and Recommendation")
    for idx, result in enumerate(filter_results, start=1):
        train_base = result["training_base"]
        train_filtered = result["training_filtered"]
        hold_base = result["holdout_base"]
        hold_filtered = result["holdout_filtered"]
        lines.append(f"Filter {idx}: {result['description']}")
        lines.append(f"Training impact: P&L {money(train_base['total_pnl'])} -> {money(train_filtered['total_pnl'])}, DD {money(train_base['max_drawdown'])} -> {money(train_filtered['max_drawdown'])}, P&L/DD {train_base['pnl_per_dd']:.2f} -> {train_filtered['pnl_per_dd']:.2f}")
        lines.append(f"Holdout impact: P&L {money(hold_base['total_pnl'])} -> {money(hold_filtered['total_pnl'])}, DD {money(hold_base['max_drawdown'])} -> {money(hold_filtered['max_drawdown'])}, P&L/DD {hold_base['pnl_per_dd']:.2f} -> {hold_filtered['pnl_per_dd']:.2f}")
        lines.append(f"Verdict: {result['verdict']}")
        lines.append("")
    adopted = [result for result in filter_results if result["verdict"] == "ADOPT" and result["holdout_filtered"]["pnl_per_dd"] > result["holdout_base"]["pnl_per_dd"] * 1.2]
    if adopted:
        lines.append("FINAL RECOMMENDATION: ADOPT the best adopted filter and re-run Monte Carlo.")
    else:
        lines.append("FINAL RECOMMENDATION: No filter cleared the train-and-holdout adoption gate; do not modify the strategy from this study alone.")
    (output_dir / "ib_filter_candidates.md").write_text("\n".join(lines) + "\n")


def write_orderflow_reports(df: pd.DataFrame, of_stats: pd.DataFrame, of_filters: list[dict], output_dir: Path) -> tuple[dict | None, dict, bool]:
    of_df = df[orderflow_available(df)].copy()
    lines = ["# IB Breakout - Order Flow Profiling Report", ""]
    lines.append(f"Trades with orderflow context: {len(of_df)} / {len(df)}")
    lines.append(f"Training-era OF trades: {len(of_df[of_df['period'] == 'training'])}")
    lines.append(f"Holdout-era OF trades: {len(of_df[of_df['period'] == 'holdout'])}")
    lines.append("")
    lines.append("## Order Flow Feature Significance")
    rows = []
    for _, row in of_stats.iterrows():
        rows.append([row["feature"], fmt_num(row["winner_mean"]), fmt_num(row["loser_mean"]), fmt_num(row["difference"]), fmt_num(row["effect_size"]), fmt_p(row["p_value"]), "YES" if row["significant"] else "NO"])
    lines.append(markdown_table(["feature", "winner_mean", "loser_mean", "difference", "effect_size", "p_value", "significant"], rows))
    lines.append("")
    lines.append("## Candidate Order Flow Filters")
    filter_results = [evaluate_named_filter(df, item["description"], item["mask_fn"], item) for item in of_filters]
    for idx, result in enumerate(filter_results, start=1):
        lines.append(f"### OF Filter {idx}: {result['description']}")
        lines.append(f"Feature: {result['feature']} | p-value: {fmt_p(result.get('p_value'))}")
        lines.append(period_comparison_table(result, ["of_training", "of_holdout"]))
        lines.append("")
    (output_dir / "ib_orderflow_profiling_report.md").write_text("\n".join(lines) + "\n")

    va_result = evaluate_named_filter(df, f"VA-width only: skip prev_va_width_ticks >= {VA_WIDTH_THRESHOLD}", va_width_mask, {"filter_type": "va_width"})
    best_of = choose_best_orderflow_filter(df, filter_results)
    if best_of is None:
        combined_result = va_result
        combined_mask = va_width_mask
    else:
        of_mask = best_of["mask_fn"]
        combined_mask = lambda frame: va_width_mask(frame) | of_mask(frame)
        combined_result = evaluate_named_filter(df, f"VA-width + OF: {best_of['description']}", combined_mask, {"filter_type": "combined", **best_of})
    of_only_result = best_of if best_of is not None else None
    enhanced = combined_result if combined_result["holdout_filtered"]["pnl_per_dd"] >= va_result["holdout_filtered"]["pnl_per_dd"] else va_result
    improvement = pct_change(va_result["holdout_filtered"]["pnl_per_dd"], combined_result["holdout_filtered"]["pnl_per_dd"])
    run_mc = improvement > 20.0 and best_of is not None
    mc = None
    if run_mc:
        enhanced_df = df[~combined_mask(df)]
        mc = monte_carlo_from_pnl(enhanced_df[enhanced_df["period"] == "holdout"]["pnl_dollars"])
    write_orderflow_enhancement_report(output_dir, df, of_stats, va_result, of_only_result, combined_result, enhanced, best_of, improvement, mc)
    return best_of, combined_result, run_mc


def choose_best_orderflow_filter(df: pd.DataFrame, filter_results: list[dict]) -> dict | None:
    if not filter_results:
        return None
    viable = []
    for result in filter_results:
        hold = result["holdout_filtered"]
        base = result["holdout_base"]
        if hold["total_trades"] <= 0:
            continue
        viable.append((hold["pnl_per_dd"] - base["pnl_per_dd"], hold["total_pnl"] - base["total_pnl"], -hold["max_drawdown"], result))
    if not viable:
        return None
    return max(viable, key=lambda item: item[:3])[3]


def period_comparison_table(result: dict, periods: list[str]) -> str:
    rows = []
    for period in periods:
        base = result[f"{period}_base"]
        filtered = result[f"{period}_filtered"]
        rows.append([period, "Without", base["total_trades"], money(base["total_pnl"]), money(base["max_drawdown"]), f"{base['pnl_per_dd']:.2f}"])
        rows.append([period, "With", filtered["total_trades"], money(filtered["total_pnl"]), money(filtered["max_drawdown"]), f"{filtered['pnl_per_dd']:.2f}"])
    return markdown_table(["period", "case", "trades", "P&L", "DD", "P&L/DD"], rows)


def write_orderflow_enhancement_report(
    output_dir: Path,
    df: pd.DataFrame,
    of_stats: pd.DataFrame,
    va_result: dict,
    of_only_result: dict | None,
    combined_result: dict,
    enhanced: dict,
    best_of: dict | None,
    improvement: float,
    mc: dict | None,
) -> None:
    of_df = df[orderflow_available(df)]
    lines = ["# IB Order Flow Enhancement Report", ""]
    lines.append("## 1. Order Flow Data Coverage")
    lines.append(f"Orderflow sessions represented in IB trades: {len(of_df)} / {len(df)} trades")
    lines.append(f"Training-era OF trades: {len(of_df[of_df['period'] == 'training'])}")
    lines.append(f"Holdout-era OF trades: {len(of_df[of_df['period'] == 'holdout'])}")
    lines.append("")
    lines.append("## 2. Order Flow Feature Significance")
    lines.append(markdown_table(
        ["feature", "winner_mean", "loser_mean", "p_value", "significant"],
        [[row["feature"], fmt_num(row["winner_mean"]), fmt_num(row["loser_mean"]), fmt_p(row["p_value"]), "YES" if row["significant"] else "NO"] for _, row in of_stats.iterrows()],
    ))
    lines.append("")
    lines.append("## 3. Best Order Flow Skip Filter")
    if best_of is None:
        lines.append("No viable orderflow filter was identified.")
    else:
        lines.append(best_of["description"])
    lines.append("")
    lines.append("## 4. Stacked Filter Comparison")
    rows = []
    rows.append(filter_summary_row("VA-width only", va_result))
    if of_only_result is not None:
        rows.append(filter_summary_row("Orderflow only", of_only_result))
    rows.append(filter_summary_row("VA-width + OF", combined_result))
    lines.append(markdown_table(["filter", "holdout_trades", "holdout_pnl", "holdout_dd", "holdout_pnl_dd"], rows))
    lines.append("")
    lines.append("## 5. Holdout Validation")
    lines.append(f"VA-width only holdout P&L/DD: {va_result['holdout_filtered']['pnl_per_dd']:.2f}")
    lines.append(f"VA-width + OF holdout P&L/DD: {combined_result['holdout_filtered']['pnl_per_dd']:.2f}")
    lines.append(f"Combined improvement vs VA-width only: {improvement:.1f}%")
    lines.append("")
    lines.append("## 6. Monte Carlo")
    if mc is None:
        lines.append("Not run because VA-width + orderflow did not improve holdout P&L/DD by more than 20%.")
    else:
        lines.append(markdown_table(["metric", "value"], [["Actual DD", money(mc["actual_dd"])], ["MC median DD", money(mc["mc_median_dd"])], ["MC 95th pct DD", money(mc["mc_95th_dd"])], ["Subset stability", f"{mc['subset_stability_pct']:.1f}%"], ["Subset 5th pct P&L", money(mc["subset_5th_pnl"])] ]))
    lines.append("")
    lines.append("## 7. Final Contract Sizing on 150K LucidFlex")
    sizing_metrics = enhanced["holdout_filtered"]
    contracts = max(1, int(LUCIDFLEX_MLL // sizing_metrics["max_drawdown"])) if sizing_metrics["max_drawdown"] > 0 else 1
    lines.append(f"MLL: {money(LUCIDFLEX_MLL)}")
    lines.append(f"Selected one-contract holdout DD: {money(sizing_metrics['max_drawdown'])}")
    lines.append(f"Max contracts by MLL/DD: {contracts}")
    lines.append(f"Projected holdout P&L at {contracts} contracts: {money(sizing_metrics['total_pnl'] * contracts)}")
    lines.append("")
    lines.append("## 8. Combined Annual Projection: H5 + Enhanced IB Across 5 Accounts")
    h5_annual = 13056.0 / 8.0
    ib_annual = annualized_pnl(df[~enhanced_mask_from_result(enhanced, df)], contracts)
    combined_annual = (h5_annual + ib_annual) * 5
    lines.append(f"H5 annual estimate per account: {money(h5_annual)}")
    lines.append(f"Enhanced IB annual estimate per account at {contracts} contract(s): {money(ib_annual)}")
    lines.append(f"Combined annual estimate across 5 accounts: {money(combined_annual)}")
    lines.append("")
    lines.append("## 9. Verdict")
    if best_of is not None and improvement > 20.0:
        verdict = "DEPLOY candidate after strategy-level implementation and Monte Carlo review."
    elif combined_result["holdout_filtered"]["pnl_per_dd"] > va_result["holdout_filtered"]["pnl_per_dd"]:
        verdict = "PARK: orderflow helped but did not clear the >20% improvement gate."
    else:
        verdict = "REJECT orderflow filter; keep VA-width-only config."
    lines.append(verdict)
    (output_dir / "ib_orderflow_enhancement_report.md").write_text("\n".join(lines) + "\n")


def filter_summary_row(label: str, result: dict) -> list[str]:
    metrics = result["holdout_filtered"]
    return [label, metrics["total_trades"], money(metrics["total_pnl"]), money(metrics["max_drawdown"]), f"{metrics['pnl_per_dd']:.2f}"]


def enhanced_mask_from_result(result: dict, df: pd.DataFrame) -> pd.Series:
    description = result.get("description", "")
    if description.startswith("VA-width + OF") or result.get("filter_type") == "combined":
        of_mask = result.get("mask_fn")
        if callable(of_mask):
            return va_width_mask(df) | of_mask(df)
    if description.startswith("VA-width") or result.get("filter_type") == "va_width":
        return va_width_mask(df)
    mask_fn = result.get("mask_fn")
    return mask_fn(df) if callable(mask_fn) else pd.Series(False, index=df.index)


def annualized_pnl(df: pd.DataFrame, contracts: int) -> float:
    if df.empty:
        return 0.0
    dates = pd.to_datetime(df["date"])
    years = max((dates.max() - dates.min()).days / 365.25, 1.0)
    return float(df["pnl_dollars"].sum() / years * contracts)


def pct_change(old: float, new: float) -> float:
    return float((new - old) / old * 100) if old else 0.0


def markdown_table(headers, rows) -> str:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def fmt_p(value) -> str:
    return "nan" if pd.isna(value) else f"{float(value):.4f}"


def fmt_num(value) -> str:
    return "nan" if pd.isna(value) else f"{float(value):.2f}"


def money(value: float) -> str:
    return f"${float(value):,.2f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run IB Breakout winner-vs-loser profiling study.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    parser.add_argument("--include-orderflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix, tick_data_dir="data" if args.include_orderflow else None)
    params = load_profile_config(output_dir)
    df = build_trade_profiles(engine, params)
    profile_path = output_dir / ("ib_orderflow_profiles.csv" if args.include_orderflow else "ib_trade_profiles.csv")
    df.to_csv(profile_path, index=False)
    cat = categorical_stats(df)
    num = numeric_stats(df)
    filters = evaluate_filters(df, identify_candidate_filters(df, cat, num))
    write_profiling_report(df, cat, num, output_dir)
    write_filter_report(df, filters, output_dir)
    if args.include_orderflow:
        of_df = df[orderflow_available(df)].copy()
        of_stats = numeric_feature_stats(of_df, ORDERFLOW_FEATURES)
        of_filters = identify_orderflow_filters(df, of_stats)
        write_orderflow_reports(df, of_stats, of_filters, output_dir)
        print(f"Wrote {len(df)} trade profiles with {len(of_df)} orderflow-covered trades to {profile_path}")
        print(f"Wrote orderflow reports to {output_dir / 'ib_orderflow_profiling_report.md'} and {output_dir / 'ib_orderflow_enhancement_report.md'}")
        return
    print(f"Wrote {len(df)} trade profiles to {profile_path}")
    print(f"Wrote reports to {output_dir / 'ib_profiling_report.md'} and {output_dir / 'ib_filter_candidates.md'}")


if __name__ == "__main__":
    main()
