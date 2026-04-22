"""Training and evaluation helpers for classical supervised baselines."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.classical.dataset import ClassicalDataset


def build_models(random_state: int = 42) -> Dict[str, object]:
    """Return the classical baseline models used in the report."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=random_state),
        ),
        "svm": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf"),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def run_baseline_experiment(
    dataset: ClassicalDataset,
    random_state: int = 42,
) -> tuple[pd.DataFrame, Dict[str, dict]]:
    """Train all baseline models and return summary + detailed results."""
    models = build_models(random_state=random_state)
    rows = []
    detailed: Dict[str, dict] = {}

    for name, model in models.items():
        model.fit(dataset.X_train, dataset.y_train)
        y_pred = pd.Series(model.predict(dataset.X_test), index=dataset.y_test.index)

        strategy_returns = compute_strategy_returns(y_pred, dataset.test_returns)
        buy_hold_returns = dataset.test_returns

        row = {
            "model": name,
            "accuracy": accuracy_score(dataset.y_test, y_pred),
            "precision": precision_score(dataset.y_test, y_pred, zero_division=0),
            "recall": recall_score(dataset.y_test, y_pred, zero_division=0),
            "f1": f1_score(dataset.y_test, y_pred, zero_division=0),
            "strategy_total_return": compound_return(strategy_returns),
            "buy_and_hold_total_return": compound_return(buy_hold_returns),
            "test_samples": int(len(dataset.y_test)),
        }
        rows.append(row)
        detailed[name] = {
            **row,
            "confusion_matrix": confusion_matrix(dataset.y_test, y_pred).tolist(),
        }

    summary = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
    return summary, detailed


def compute_strategy_returns(
    predictions: pd.Series,
    next_open_returns: pd.Series,
) -> pd.Series:
    """Simple long-or-cash strategy: long when predicted label is 1."""
    aligned = predictions.astype(int).reindex(next_open_returns.index)
    return next_open_returns * aligned


def compound_return(returns: pd.Series) -> float:
    """Compound a sequence of simple returns into a total return."""
    if len(returns) == 0:
        return 0.0
    return float(np.prod(1.0 + returns.to_numpy(dtype=float)) - 1.0)

