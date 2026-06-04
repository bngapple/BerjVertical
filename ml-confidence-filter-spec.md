# ML Confidence Filter — IB Breakout + Naked POC

**Context:** We have a working IB Breakout strategy (Strategy B) that showed profitability in sweep ($3,888 P&L, 2.89 P&L/DD at best config), and a statistically validated naked POC magnetic effect (77-78% fill rate within 5 days, stable across train/holdout). We want to combine them and add an ML confidence filter that learns which microstructure conditions produce winning setups.

**Architecture:** Rule-based strategy generates candidates → ML model scores each candidate → only high-confidence candidates execute.

---

## File Structure

```
ml/
├── __init__.py
├── feature_extractor.py     # Pulls microstructure context into flat feature vectors
├── trainer.py               # Trains the gradient boosting model with walk-forward CV
├── predictor.py             # Loads trained model and scores new trade candidates
└── evaluate.py              # Walk-forward evaluation and feature importance analysis

strategies/
└── ib_npoc_ml.py            # Combined strategy: IB Breakout + Naked POC + ML filter

models/                      # Trained model files (gitignored)
└── ib_npoc_model.joblib
```

---

## Step 1: Feature Extraction

**File:** `ml/feature_extractor.py`

For every trading day in the dataset, extract a flat feature vector from the microstructure context that's available BEFORE any trade decision is made (no lookahead).

### Features to Extract (all available at 10:30 AM from existing microstructure + session bars)

**IB Features (computed from today's session bars, first hour):**
- `ib_range_ticks`: Today's IB range in ticks
- `ib_ratio`: Today's IB range / 20-day avg IB range
- `ib_position_in_prev_va`: Where does IB midpoint sit relative to yesterday's value area? (0 = at VAL, 0.5 = at POC, 1 = at VAH, <0 = below VA, >1 = above VA)

**Gap Features (from session structure):**
- `gap_ticks`: Gap from prev close in ticks (signed: positive = gap up)
- `gap_type_encoded`: 0 = flat, 1 = gap_up, -1 = gap_down
- `gap_vs_value_encoded`: -1 = below_va, 0 = in_va, 1 = above_va
- `true_gap`: 1 if open is outside prev day's entire range, 0 otherwise

**Volume Features:**
- `volume_pace`: Current session volume vs expected (from microstructure)
- `relative_volume`: Today's volume vs 20-day average
- `first_hour_volume_ratio`: Volume in A+B periods vs session average

**Yesterday's Profile Features:**
- `prev_profile_shape_encoded`: D=0, P=1, b=2, B=3 (or one-hot encode)
- `prev_poc_position`: Where POC sat within yesterday's range (0=low, 1=high)
- `prev_va_width_ticks`: Width of yesterday's value area in ticks
- `prev_excess_high`: 1 if yesterday had excess at high, 0 if poor high
- `prev_excess_low`: 1 if yesterday had excess at low, 0 if poor low

**Naked POC Features:**
- `nearest_npoc_direction`: 1 if nearest naked POC is above, -1 if below, 0 if none in range
- `nearest_npoc_distance_ticks`: Distance to nearest naked POC in ticks (0 if none)
- `nearest_npoc_age_days`: How many days the nearest POC has been naked
- `npoc_count_above`: Number of naked POCs above current price within 300 ticks
- `npoc_count_below`: Number of naked POCs below current price within 300 ticks
- `npoc_alignment`: 1 if breakout direction matches nearest NPOC direction, -1 if opposed, 0 if no NPOC

**Auction Features:**
- `trend_day_probability`: From microstructure auction metrics
- `market_state_encoded`: trending=0, balanced=1, breakout=2, reversal=3
- `value_migration_encoded`: up=1, down=-1, overlapping=0
- `composite_poc_distance_ticks`: Distance from open to 5-day composite POC

**VWAP Features:**
- `prev_close_vs_vwap`: Yesterday's close relative to VWAP (-1=below, 0=at, 1=above)
- `prev_vwap_slope`: Direction of yesterday's VWAP

**Calendar Features (use sparingly — these can overfit):**
- `day_of_week`: 0-4 (Monday-Friday)
- `month`: 1-12

**Computed Features:**
- `atr_20`: 20-day average true range in ticks (volatility regime)
- `range_expansion`: Today's IB range vs yesterday's full range (compressed or expanding?)

### Output Format

```python
def extract_features(date, session_bars, context, naked_pocs) -> dict:
    """
    Returns a flat dict of {feature_name: float_value}.
    All values must be numeric (encode categoricals as integers).
    Returns None if critical features are missing.
    """
```

### Feature Matrix Builder

```python
def build_feature_matrix(engine, dates, naked_poc_tracker) -> pd.DataFrame:
    """
    Build feature matrix for all dates.
    Each row = one date, columns = features + label.
    Label = 1 if a hypothetical IB breakout trade on that day was profitable, 0 if not.
    """
```

### Labeling Logic

For each date where the IB qualifies (ib_ratio < threshold):
1. Determine breakout direction: did price break above IB high first, or below IB low first?
2. Simulate the trade with fixed parameters (stop at IB midpoint, target at 1.5x IB range)
3. Label = 1 if trade P&L > 0, label = 0 if P&L <= 0
4. If no breakout occurred, exclude the day from the dataset (no label)

**IMPORTANT:** The label must be computed from the SAME trade simulation logic the engine uses. Don't invent a separate P&L calculation — use the engine's _simulate_trade with a Signal.

---

## Step 2: Model Training with Walk-Forward CV

**File:** `ml/trainer.py`

### Model Choice

**LightGBM** (or XGBoost if LightGBM not available). Gradient boosted decision trees.

Why:
- Handles tabular data with mixed feature types well
- Built-in regularization (max_depth, min_child_samples, subsample)
- Fast training on small datasets
- Feature importance is interpretable
- Handles missing values natively

### Hyperparameters (conservative to prevent overfitting)

```python
params = {
    'objective': 'binary',
    'metric': 'auc',
    'max_depth': 3,              # Shallow trees — forces generalization
    'num_leaves': 8,             # Very restrictive
    'min_child_samples': 20,     # Need 20+ samples per leaf
    'subsample': 0.8,            # Row subsampling
    'colsample_bytree': 0.7,    # Feature subsampling
    'learning_rate': 0.05,
    'n_estimators': 200,
    'reg_alpha': 1.0,            # L1 regularization
    'reg_lambda': 1.0,           # L2 regularization
    'verbose': -1,
}
```

**These are intentionally conservative.** With a small dataset, we want the model to capture only the strongest patterns, not subtle ones that might be noise.

### Walk-Forward Cross-Validation (TRAINING DATA ONLY: 2019-2023)

Do NOT use random K-fold — time series data has temporal structure. Use walk-forward:

```
Fold 1: Train on 2019-2020, test on 2021
Fold 2: Train on 2019-2021, test on 2022
Fold 3: Train on 2019-2022, test on 2023
```

For each fold:
1. Train the model on the training portion
2. Score the test portion
3. Record AUC, accuracy, precision, recall
4. Record feature importance

### Outputs

```python
{
    'fold_results': [
        {'fold': 1, 'train_years': '2019-2020', 'test_year': '2021',
         'auc': 0.XX, 'accuracy': 0.XX, 'precision': 0.XX, 'recall': 0.XX},
        ...
    ],
    'mean_auc': 0.XX,
    'feature_importance': {feature_name: importance_score, ...},  # averaged across folds
}
```

### Decision Gate

**PROCEED if:**
- Mean AUC across folds > 0.58 (meaningfully better than random 0.50)
- AUC is consistent across folds (no single fold driving the average)
- Top features make structural sense (IB ratio, NPOC direction, volume pace — not month or day_of_week)

**STOP if:**
- Mean AUC < 0.55 (model isn't learning anything useful)
- Top features are calendar-based (overfitting to temporal patterns)
- Huge variance across folds (unstable)

### Final Model Training

If gate passes, train the final model on ALL training data (2019-2023) with the same hyperparameters. Save to `models/ib_npoc_model.joblib`.

---

## Step 3: Combined Strategy

**File:** `strategies/ib_npoc_ml.py`

### How It Works

1. **IB Breakout candidate generation** (same as Strategy B):
   - Wait for 10:30 (IB complete)
   - Check if IB is narrow (ib_ratio < max_ib_ratio)
   - Detect breakout direction

2. **Naked POC directional bias:**
   - Find nearest naked POC
   - Determine if breakout direction aligns with NPOC direction
   - `npoc_alignment` feature feeds into the ML model

3. **ML confidence filter:**
   - Extract feature vector for today
   - Score with trained model → probability (0.0 to 1.0)
   - Only take trade if probability >= `min_confidence` (default 0.60)

4. **Execute trade:**
   - Entry at IB high (long breakout) or IB low (short breakout)
   - Stop at IB midpoint
   - Target at IB range × target_ib_multiple
   - Time exit at 16:30

### Constructor Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| max_ib_ratio | 0.80 | Max IB width ratio to qualify |
| target_ib_multiple | 2.0 | Target as multiple of IB range |
| min_confidence | 0.60 | Min ML model confidence to take trade |
| model_path | models/ib_npoc_model.joblib | Path to trained model |
| lookback_days | 20 | Naked POC lookback |
| contracts | 1 | Number of contracts |

### Training vs Holdout Workflow

```bash
# 1. Build feature matrix from training data
python ml/trainer.py --bars data/mnq_1m.csv --vix data/vix_daily.csv \
  --start-date 2019-05-05 --end-date 2023-12-31

# 2. If gate passes, model is saved to models/ib_npoc_model.joblib

# 3. Run combined strategy on training data
python strategies/ib_npoc_ml.py --bars data/mnq_1m.csv --vix data/vix_daily.csv \
  --start-date 2019-05-05 --end-date 2023-12-31

# 4. Run on holdout (ONE SHOT — no retraining, no parameter changes)
python strategies/ib_npoc_ml.py --bars data/mnq_1m.csv --vix data/vix_daily.csv \
  --start-date 2024-01-01 --end-date 2026-06-02

# 5. Compare with plain IB Breakout (no ML) on holdout to measure ML value-add
python strategies/ib_breakout.py --bars data/mnq_1m.csv --vix data/vix_daily.csv \
  --start-date 2024-01-01 --end-date 2026-06-02
```

### Sweep

The sweep for this strategy is narrower — the ML model handles most of the filtering. Sweep only:

```python
param_grid = {
    'min_confidence': [0.50, 0.55, 0.60, 0.65, 0.70, 0.75],
    'target_ib_multiple': [1.5, 2.0, 2.5],
    'max_ib_ratio': [0.70, 0.80],
}
```

Run sweep on TRAINING ONLY. Take best config to holdout.

---

## Step 4: Evaluation Report

**File:** `output/ml_strategy_report.md`

### Contents

**Section 1: Feature Importance**
```
Top 10 Features (averaged across walk-forward folds):
1. ib_ratio:                0.XXX
2. nearest_npoc_direction:  0.XXX
3. volume_pace:             0.XXX
...
```

Flag any calendar features (day_of_week, month) in the top 10 as WARNING.

**Section 2: Walk-Forward Results**
```
| Fold | Train Period | Test Period | AUC  | Accuracy | Samples |
|------|-------------|-------------|------|----------|---------|
| 1    | 2019-2020   | 2021        | 0.XX | XX.X%    | XX      |
| 2    | 2019-2021   | 2022        | 0.XX | XX.X%    | XX      |
| 3    | 2019-2022   | 2023        | 0.XX | XX.X%    | XX      |
```

**Section 3: Strategy Results — Training vs Holdout**
```
                         Training (2019-2023)    Holdout (2024-2026)
Trades:                  XX                      XX
P&L:                     $X,XXX.XX               $X,XXX.XX
Win Rate:                XX.X%                   XX.X%
Max Drawdown:            $X,XXX.XX               $X,XXX.XX
P&L / DD:                X.XX                    X.XX
```

**Section 4: ML Value-Add Comparison**
```
                         IB Breakout (no ML)     IB + NPOC + ML
Trades (holdout):        XX                      XX
P&L (holdout):           $X,XXX.XX               $X,XXX.XX
Win Rate (holdout):      XX.X%                   XX.X%
P&L/DD (holdout):        X.XX                    X.XX
```

If the ML version doesn't improve on plain IB Breakout in holdout, the ML isn't adding value.

**Section 5: Verdict**
- DEPLOY: ML filter improves holdout performance, features make structural sense, consistent across folds
- PARK: ML shows improvement but sample size too small to trust
- REJECT: ML doesn't improve holdout performance or relies on spurious features

---

## Dependencies

Add to requirements.txt:
```
lightgbm
scikit-learn
joblib
```

If LightGBM fails to install on Mac (can happen with ARM), fall back to:
```python
from sklearn.ensemble import GradientBoostingClassifier
```
Use the same conservative hyperparameters (max_depth=3, min_samples_leaf=20, subsample=0.8, n_estimators=200).

---

## Critical Rules

- NEVER train on holdout data (2024-2026)
- NEVER use future data in features (all features must be available at time of trade decision)
- Walk-forward CV only — no random shuffled folds
- Keep the model simple: max_depth=3, few leaves, heavy regularization
- Feature importance must be inspected and reported — if calendar features dominate, reject
- If walk-forward AUC < 0.55, do NOT proceed with the strategy — the model isn't learning
- The ML model is a FILTER, not a signal generator — it says "skip this" or "take this", it doesn't invent trades
- Do not modify microstructure.py or engine.py (beyond the date filtering already added)
- H5 must still produce 211 trades / $13,056 after all changes
- Compare ML-filtered results against plain IB Breakout on holdout to measure actual value-add
