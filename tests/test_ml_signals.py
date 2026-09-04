import numpy as np
import pandas as pd

from algotrading.models import ml_signals
from algotrading.models.ml_signals import FEATURE_COLUMNS, MLBundle
from algotrading.models.signals import combine_with_ml


def _frame(n, close, extra=None):
    close = np.asarray(close, dtype=float)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    data = {
        "close": close,
        "sma_20": close,
        "sma_50": close,
        "bb_high": close * 1.02,
        "bb_low": close * 0.98,
        "atr_14": close * 0.01,
        "rsi_14": [50.0] * n,
        "avg_dollar_volume_20": [5_000_000.0] * n,
        "macd_diff": [0.0] * n,
        "momentum_63d": [0.0] * n,
    }
    if extra:
        data.update(extra)
    return pd.DataFrame(data, index=idx)


def _learnable_frame(n, horizon, seed):
    """Builds a frame where momentum_63d cleanly predicts the horizon-day-ahead
    direction of close, so a classifier trained on it should clearly beat a
    coin flip - used to sanity check the train/evaluate/predict plumbing."""
    rng = np.random.default_rng(seed)
    base_label = rng.integers(0, 2, size=n).astype(float)

    close = np.empty(n)
    close[:horizon] = 100.0
    for i in range(horizon, n):
        j = i - horizon
        close[i] = close[j] * (1.05 if base_label[j] == 1 else 0.95)

    momentum = np.where(base_label == 1, 0.15, -0.15) + rng.normal(0, 0.01, size=n)

    return _frame(n, close, extra={"momentum_63d": momentum})


def test_extract_features_returns_expected_columns_no_nan():
    df = _frame(30, close=np.linspace(100, 110, 30))
    features = ml_signals.extract_features(df)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == 30
    assert not features.isna().any(axis=None)


def test_chronological_split_has_no_date_overlap_and_buffers_horizon():
    horizon = 5
    n = 120
    test_frac = 0.25
    original = _learnable_frame(n, horizon, seed=1)
    frames = {"AAPL": original}

    train_frames, test_frames = ml_signals.chronological_split(frames, horizon_days=horizon, test_frac=test_frac)

    train_df = train_frames["AAPL"]
    test_df = test_frames["AAPL"]

    test_size = int(n * test_frac)
    cutoff = n - test_size

    assert len(train_df) == cutoff - horizon
    assert len(test_df) == test_size
    assert train_df.index[-1] == original.index[cutoff - horizon - 1]
    assert test_df.index[0] == original.index[cutoff]
    assert train_df.index.max() < test_df.index.min()


def test_build_dataset_drops_unlabelable_tail_rows():
    horizon = 5
    n = 50
    frames = {"AAPL": _learnable_frame(n, horizon, seed=2)}
    x, y = ml_signals.build_dataset(frames, horizon)
    assert len(x) == n - horizon
    assert set(y.unique()) <= {0.0, 1.0}


def test_train_evaluate_and_predict_roundtrip_beats_baseline():
    horizon = 5
    frames = {
        "AAPL": _learnable_frame(300, horizon, seed=10),
        "MSFT": _learnable_frame(300, horizon, seed=11),
    }

    train_frames, test_frames = ml_signals.chronological_split(frames, horizon_days=horizon, test_frac=0.3)
    x_train, y_train = ml_signals.build_dataset(train_frames, horizon)
    x_test, y_test = ml_signals.build_dataset(test_frames, horizon)

    model = ml_signals.train_model(x_train, y_train)
    report = ml_signals.evaluate(model, x_train, y_train, x_test, y_test)

    assert report.test_accuracy > report.baseline_accuracy
    assert 0.0 <= report.balanced_accuracy <= 1.0

    bundle = MLBundle(model=model, feature_columns=FEATURE_COLUMNS, metadata={})
    sample_row = test_frames["AAPL"].iloc[0]
    direction, confidence = ml_signals.predict_direction(bundle, sample_row)
    assert direction in {"up", "down"}
    assert 0.5 <= confidence <= 1.0


def test_predict_direction_returns_none_when_features_missing():
    model_bundle = MLBundle(model=None, feature_columns=FEATURE_COLUMNS, metadata={})
    row = _frame(1, close=[100.0]).iloc[0].copy()
    row["sma_50"] = float("nan")
    direction, confidence = ml_signals.predict_direction(model_bundle, row)
    assert direction is None
    assert confidence is None


def test_walk_forward_splits_produces_expanding_non_overlapping_folds():
    horizon = 5
    n = 200
    n_windows = 4
    fold_test_frac = 0.2
    original = _learnable_frame(n, horizon, seed=3)
    frames = {"AAPL": original}

    splits = ml_signals.walk_forward_splits(
        frames, horizon_days=horizon, n_windows=n_windows, fold_test_frac=fold_test_frac
    )
    assert len(splits) == n_windows

    prev_test_end = None
    for train_frames, test_frames in splits:
        train_df = train_frames["AAPL"]
        test_df = test_frames["AAPL"]
        assert train_df.index.max() < test_df.index.min()
        if prev_test_end is not None:
            assert test_df.index[0] > prev_test_end  # folds move forward in time, never overlap
        prev_test_end = test_df.index[-1]

    # Each successive fold trains on at least as much history as the last.
    train_lengths = [len(train_frames["AAPL"]) for train_frames, _ in splits]
    assert train_lengths == sorted(train_lengths)


def test_evaluate_walk_forward_returns_per_fold_and_aggregate_stats():
    horizon = 5
    frames = {
        "AAPL": _learnable_frame(300, horizon, seed=20),
        "MSFT": _learnable_frame(300, horizon, seed=21),
    }

    report = ml_signals.evaluate_walk_forward(frames, horizon_days=horizon, n_windows=4, fold_test_frac=0.15)

    assert len(report.fold_reports) == 4
    assert report.mean_test_accuracy > report.mean_baseline_accuracy
    assert 0.0 <= report.mean_balanced_accuracy <= 1.0
    assert report.std_test_accuracy >= 0.0


def test_evaluate_walk_forward_raises_when_no_fold_has_enough_data():
    frames = {"AAPL": _learnable_frame(10, horizon=5, seed=4)}
    try:
        ml_signals.evaluate_walk_forward(frames, horizon_days=5, n_windows=4, fold_test_frac=0.2)
        assert False, "expected a ValueError"
    except ValueError:
        pass


def test_combine_with_ml_requires_agreement():
    assert combine_with_ml("buy", "up") == "buy"
    assert combine_with_ml("buy", "down") == "hold"
    assert combine_with_ml("sell", "down") == "sell"
    assert combine_with_ml("sell", "up") == "hold"
    assert combine_with_ml("hold", "up") == "hold"
    assert combine_with_ml("hold", "down") == "hold"
    # No trained model (or insufficient history for this row) -> passthrough rule signal.
    assert combine_with_ml("buy", None) == "buy"
    assert combine_with_ml("sell", None) == "sell"
    assert combine_with_ml("hold", None) == "hold"
