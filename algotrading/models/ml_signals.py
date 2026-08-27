"""ML-based direction classifier used to confirm the rule-based signal.

Predicts whether a ticker's close price will be higher `horizon_days` of
trading later ("up") or not ("down"), trained on rows pooled across the
whole universe. Deliberately conservative hyperparameters and an explicit
train/test diagnostics report are used so overfitting is visible rather than
silently trusted - see `evaluate`.

`extract_features` is the single source of truth for the feature set, used
both when building the training dataset (vectorized over a DataFrame) and at
inference time (a single row), so training and live inference can never
drift apart.
"""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support

FEATURE_COLUMNS = [
    "rsi_14",
    "macd_diff_norm",
    "sma_20_gap",
    "sma_50_gap",
    "bb_position",
    "atr_norm",
    "momentum_63d",
    "log_avg_dollar_volume_20",
]


@dataclass
class MLBundle:
    model: RandomForestClassifier
    feature_columns: list[str]
    metadata: dict


@dataclass
class EvaluationReport:
    train_accuracy: float
    test_accuracy: float
    baseline_accuracy: float
    balanced_accuracy: float
    train_test_gap: float
    confusion: np.ndarray
    precision_recall_f1: tuple


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds the scale-free feature set from an indicator-augmented OHLCV frame.

    Works on a full DataFrame (training) or a one-row DataFrame (inference).
    """
    close = df["close"]
    features = pd.DataFrame(index=df.index)
    features["rsi_14"] = df["rsi_14"]
    features["macd_diff_norm"] = df["macd_diff"] / close
    features["sma_20_gap"] = close / df["sma_20"] - 1
    features["sma_50_gap"] = close / df["sma_50"] - 1
    features["bb_position"] = (close - df["bb_low"]) / (df["bb_high"] - df["bb_low"])
    features["atr_norm"] = df["atr_14"] / close
    features["momentum_63d"] = df["momentum_63d"]
    features["log_avg_dollar_volume_20"] = np.log1p(df["avg_dollar_volume_20"])
    return features[FEATURE_COLUMNS]


def build_dataset(
    indicator_frames: dict[str, pd.DataFrame], horizon_days: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Pools (features, label) rows across every ticker. label = 1 if close is
    higher `horizon_days` trading days later, else 0."""
    x_parts = []
    y_parts = []

    for _, df in indicator_frames.items():
        features = extract_features(df)
        label = (df["close"].shift(-horizon_days) > df["close"]).astype(float)
        label[df["close"].shift(-horizon_days).isna()] = np.nan

        valid = features.notna().all(axis=1) & label.notna()
        if valid.sum() == 0:
            continue
        x_parts.append(features[valid])
        y_parts.append(label[valid])

    if not x_parts:
        return pd.DataFrame(columns=FEATURE_COLUMNS), pd.Series(dtype=float)

    return pd.concat(x_parts, ignore_index=True), pd.concat(y_parts, ignore_index=True)


def chronological_split(
    indicator_frames: dict[str, pd.DataFrame], horizon_days: int, test_frac: float
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Splits each ticker's frame by position (earliest rows -> train, latest
    -> test), dropping a horizon_days buffer immediately before the cutoff so
    no training label's forward-looking window reaches into the test period.
    """
    train_frames = {}
    test_frames = {}

    for ticker, df in indicator_frames.items():
        n = len(df)
        test_size = int(n * test_frac)
        if test_size < 1 or n - test_size - horizon_days < 1:
            continue
        cutoff = n - test_size
        train_frames[ticker] = df.iloc[: max(cutoff - horizon_days, 0)]
        test_frames[ticker] = df.iloc[cutoff:]

    return train_frames, test_frames


def train_model(x_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=20,
        min_samples_split=40,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def evaluate(
    model: RandomForestClassifier,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> EvaluationReport:
    train_accuracy = float(model.score(x_train, y_train))
    test_accuracy = float(model.score(x_test, y_test))
    baseline_accuracy = float(max(y_test.mean(), 1 - y_test.mean()))
    y_pred = model.predict(x_test)
    balanced = float(balanced_accuracy_score(y_test, y_pred))
    precision_recall_f1 = precision_recall_fscore_support(y_test, y_pred, zero_division=0)

    return EvaluationReport(
        train_accuracy=train_accuracy,
        test_accuracy=test_accuracy,
        baseline_accuracy=baseline_accuracy,
        balanced_accuracy=balanced,
        train_test_gap=train_accuracy - test_accuracy,
        confusion=confusion_matrix(y_test, y_pred),
        precision_recall_f1=precision_recall_f1,
    )


def save_model(path: str, model: RandomForestClassifier, metadata: dict) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS, "metadata": metadata}, out_path)


def load_model(path: str) -> MLBundle | None:
    p = Path(path)
    if not p.exists():
        return None
    data = joblib.load(p)
    return MLBundle(model=data["model"], feature_columns=data["feature_columns"], metadata=data["metadata"])


def predict_direction(bundle: MLBundle, row: pd.Series) -> tuple[str | None, float | None]:
    """Returns (None, None) if the row's features can't be computed (e.g. not
    enough history yet) - callers should treat that the same as "no model"."""
    row_df = row.to_frame().T
    features = extract_features(row_df)[bundle.feature_columns]
    if features.isna().any(axis=None):
        return None, None
    proba_up = float(bundle.model.predict_proba(features)[0][1])
    direction = "up" if proba_up >= 0.5 else "down"
    confidence = proba_up if direction == "up" else 1 - proba_up
    return direction, confidence
