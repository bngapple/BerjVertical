from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import BacktestEngine  # noqa: E402
from ml.feature_extractor import FEATURE_COLUMNS, build_feature_matrix  # noqa: E402


TRAIN_START = "2019-05-05"
TRAIN_END = "2023-12-31"
MODEL_PATH = Path("models/ib_npoc_model.joblib")


def make_model():
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="binary",
            metric="auc",
            max_depth=3,
            num_leaves=8,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.7,
            learning_rate=0.05,
            n_estimators=200,
            reg_alpha=1.0,
            reg_lambda=1.0,
            verbose=-1,
            random_state=42,
        ), "lightgbm"
    except Exception:
        return GradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=20,
            subsample=0.8,
            n_estimators=200,
            learning_rate=0.05,
            random_state=42,
        ), "sklearn_gradient_boosting"


def walk_forward_cv(df: pd.DataFrame) -> tuple[list[dict], dict[str, float], str]:
    folds = [
        (1, [2019, 2020], 2021),
        (2, [2019, 2020, 2021], 2022),
        (3, [2019, 2020, 2021, 2022], 2023),
    ]
    fold_results = []
    importances: dict[str, list[float]] = {feature: [] for feature in FEATURE_COLUMNS}
    model_name = ""

    for fold, train_years, test_year in folds:
        train = df[df["year"].isin(train_years)]
        test = df[df["year"] == test_year]
        if train.empty or test.empty or train["label"].nunique() < 2 or test["label"].nunique() < 2:
            fold_results.append({
                "fold": fold,
                "train_period": f"{min(train_years)}-{max(train_years)}",
                "test_period": str(test_year),
                "auc": 0.5,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "samples": len(test),
            })
            continue

        model, model_name = make_model()
        model.fit(train[FEATURE_COLUMNS], train["label"])
        probabilities = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        fold_results.append({
            "fold": fold,
            "train_period": f"{min(train_years)}-{max(train_years)}",
            "test_period": str(test_year),
            "auc": float(roc_auc_score(test["label"], probabilities)),
            "accuracy": float(accuracy_score(test["label"], predictions)),
            "precision": float(precision_score(test["label"], predictions, zero_division=0)),
            "recall": float(recall_score(test["label"], predictions, zero_division=0)),
            "samples": len(test),
        })
        importance_values = getattr(model, "feature_importances_", None)
        if importance_values is not None:
            for feature, value in zip(FEATURE_COLUMNS, importance_values):
                importances[feature].append(float(value))

    averaged_importance = {
        feature: (sum(values) / len(values) if values else 0.0)
        for feature, values in importances.items()
    }
    return fold_results, averaged_importance, model_name or "unknown"


def train_final(df: pd.DataFrame, model_name: str) -> object:
    model, actual_name = make_model()
    model.fit(df[FEATURE_COLUMNS], df["label"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "model_name": actual_name or model_name,
            "feature_columns": FEATURE_COLUMNS,
            "train_start": TRAIN_START,
            "train_end": TRAIN_END,
        },
        MODEL_PATH,
    )
    return model


def markdown_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_training_report(df: pd.DataFrame, fold_results: list[dict], feature_importance: dict[str, float], model_name: str, gate_pass: bool) -> None:
    output = Path("output")
    output.mkdir(parents=True, exist_ok=True)
    top_features = sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)[:15]
    calendar_warnings = [name for name, _ in top_features[:10] if name in {"day_of_week", "month"}]
    rows = [
        [row["fold"], row["train_period"], row["test_period"], f"{row['auc']:.3f}", f"{row['accuracy']:.2%}", f"{row['precision']:.2%}", f"{row['recall']:.2%}", row["samples"]]
        for row in fold_results
    ]
    mean_auc = sum(row["auc"] for row in fold_results) / len(fold_results)
    report = [
        "# ML Training Report",
        "",
        f"Model: `{model_name}`",
        f"Samples: {len(df):,}",
        f"Positive labels: {int(df['label'].sum()):,} ({df['label'].mean():.2%})",
        f"Mean walk-forward AUC: {mean_auc:.3f}",
        f"AUC gate: {'PASS' if gate_pass else 'FAIL'}",
        "",
        "## Walk-Forward Results",
        markdown_table(["Fold", "Train", "Test", "AUC", "Accuracy", "Precision", "Recall", "Samples"], rows),
        "",
        "## Feature Importance",
        markdown_table(["Rank", "Feature", "Importance"], [[idx, name, f"{value:.3f}"] for idx, (name, value) in enumerate(top_features, start=1)]),
    ]
    if calendar_warnings:
        report.extend(["", f"WARNING: calendar features in top 10: {', '.join(calendar_warnings)}"])
    (output / "ml_training_report.md").write_text("\n".join(report) + "\n")
    df.to_csv(output / "ml_feature_matrix_train.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IB + NPOC ML confidence model.")
    parser.add_argument("--bars", default="data/mnq_1m.csv")
    parser.add_argument("--vix", default="data/vix_daily.csv")
    parser.add_argument("--instrument", default="MNQ")
    parser.add_argument("--start-date", default=TRAIN_START)
    parser.add_argument("--end-date", default=TRAIN_END)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = BacktestEngine(args.instrument)
    engine.load_data(args.bars, args.vix)
    df = build_feature_matrix(engine, start_date=args.start_date, end_date=args.end_date)
    if df.empty:
        raise SystemExit("No ML training samples were generated")

    fold_results, feature_importance, model_name = walk_forward_cv(df)
    mean_auc = sum(row["auc"] for row in fold_results) / len(fold_results)
    top10 = [name for name, _ in sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)[:10]]
    calendar_dominates = any(name in {"day_of_week", "month"} for name in top10[:3])
    gate_pass = mean_auc >= 0.55 and not calendar_dominates
    write_training_report(df, fold_results, feature_importance, model_name, gate_pass)

    print("ML WALK-FORWARD RESULTS")
    print("=======================")
    for row in fold_results:
        print(f"Fold {row['fold']}: train {row['train_period']} test {row['test_period']} AUC={row['auc']:.3f} samples={row['samples']}")
    print(f"Mean AUC: {mean_auc:.3f}")
    print("Top 10 features:")
    for name, value in sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"  {name}: {value:.3f}")

    if not gate_pass:
        print("AUC gate failed; model not saved and strategy should not be built.")
        raise SystemExit(2)

    train_final(df, model_name)
    print(f"AUC gate passed; saved final model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
