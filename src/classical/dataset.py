"""
Dataset builders for classical supervised baselines.

The main baseline task is binary classification:

* label ``1`` if the next-day open-to-open return is positive
* label ``0`` otherwise

This uses the same feature family as the DRL environment to keep the
comparison defensible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from src.data.preprocess import preprocess_from_config

BASE_FEATURES = ("adjvolume", "ret_5", "ret_10", "ret_21", "rsi", "macd", "atr")


@dataclass(frozen=True)
class ClassicalDataset:
    """Chronological train/test split for a supervised baseline task."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_returns: pd.Series
    test_returns: pd.Series
    feature_columns: Tuple[str, ...]
    ticker: str


def build_binary_classification_dataset(
    df: pd.DataFrame,
    ticker: str,
    cfg: dict,
    threshold: float = 0.0,
) -> ClassicalDataset:
    """
    Create a chronological binary classification dataset from raw ticker data.

    Parameters
    ----------
    df:
        Raw combined dataframe from ``DataSource``.
    ticker:
        Target ticker symbol.
    cfg:
        Project config dictionary.
    threshold:
        Positive-return threshold for the ``up`` label.
    """
    _, _, df_train_norm, df_test_norm = preprocess_from_config(df.copy(), ticker, cfg)
    feature_columns = _select_feature_columns(df_train_norm, ticker)

    X_train, y_train, train_returns = _build_split(
        df_train_norm, ticker, feature_columns, threshold,
    )
    X_test, y_test, test_returns = _build_split(
        df_test_norm, ticker, feature_columns, threshold,
    )

    return ClassicalDataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_returns=train_returns,
        test_returns=test_returns,
        feature_columns=feature_columns,
        ticker=ticker,
    )


def _select_feature_columns(df_norm: pd.DataFrame, ticker: str) -> Tuple[str, ...]:
    feature_columns = []
    for feat in BASE_FEATURES:
        norm_col = f"{feat}_{ticker}_norm"
        raw_col = f"{feat}_{ticker}"
        if norm_col in df_norm.columns:
            feature_columns.append(norm_col)
        elif raw_col in df_norm.columns:
            feature_columns.append(raw_col)

    if not feature_columns:
        raise ValueError(f"No usable features found for ticker {ticker!r}")

    return tuple(feature_columns)


def _build_split(
    df_norm: pd.DataFrame,
    ticker: str,
    feature_columns: Tuple[str, ...],
    threshold: float,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    open_col = f"adjopen_{ticker}"
    if open_col not in df_norm.columns:
        raise KeyError(f"Required raw open column missing: {open_col}")

    next_open_return = df_norm[open_col].shift(-1) / df_norm[open_col] - 1.0
    valid_mask = next_open_return.notna()

    X = df_norm.loc[valid_mask, list(feature_columns)].copy()
    y = (next_open_return.loc[valid_mask] > threshold).astype(int)
    returns = next_open_return.loc[valid_mask].copy()

    if X.empty or y.empty:
        raise ValueError("Train/test split is empty after target alignment")
    if X.isna().any().any():
        raise ValueError("NaN values remain in feature matrix after preprocessing")

    return X, y, returns

