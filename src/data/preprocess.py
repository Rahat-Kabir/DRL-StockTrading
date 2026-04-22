"""
Data preprocessing: train/test split and rolling z-score normalisation.

Usage (from train.py)::

    df_train, df_test, df_train_norm, df_test_norm = preprocess_from_config(
        ds.data.copy(), ticker, cfg,
    )
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("deeprl_trade.data")


def preprocess_from_config(
    df: pd.DataFrame,
    ticker: str,
    cfg: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split into train/test, apply rolling z-score normalisation, and attach
    raw price columns needed by the trading environment.

    Returns
    -------
    df_train, df_test, df_train_norm, df_test_norm
    """
    data_cfg = cfg["data"]
    train_ratio = data_cfg.get("train_ratio", 0.8)
    norm_cfg = data_cfg.get("normalization", {})
    norm_window = norm_cfg.get("window", 30)

    # --- Train / Test split ------------------------------------------------
    split_idx = int(train_ratio * len(df))
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()

    # --- Rolling z-score normalisation -------------------------------------
    close_col = f"adjclose_{ticker}"
    open_col = f"adjopen_{ticker}"

    df_train_norm = _rolling_zscore(df_train, norm_window)
    df_test_norm = _rolling_zscore(df_test, norm_window)

    # Rename normalised columns: col -> col_norm
    df_train_norm.columns = [c + "_norm" for c in df_train_norm.columns]
    df_test_norm.columns = [c + "_norm" for c in df_test_norm.columns]

    # Attach raw price columns (env needs these for trading simulation)
    df_train_norm[close_col] = df_train[close_col].iloc[norm_window:].values
    df_train_norm[open_col] = df_train[open_col].iloc[norm_window:].values
    df_test_norm[close_col] = df_test[close_col].iloc[norm_window:].values
    df_test_norm[open_col] = df_test[open_col].iloc[norm_window:].values

    log.info(
        "Preprocessing done — train: %d rows, test: %d rows (norm_window=%d)",
        len(df_train_norm), len(df_test_norm), norm_window,
    )

    return df_train, df_test, df_train_norm, df_test_norm


def _rolling_zscore(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Apply rolling z-score with shifted mean/std to avoid look-ahead bias."""
    eps = np.finfo(np.float32).eps
    mu = df.rolling(window).mean().shift(1)
    sigma = df.rolling(window).std().shift(1)
    normalised = (df - mu) / (sigma + eps)
    return normalised.dropna()
