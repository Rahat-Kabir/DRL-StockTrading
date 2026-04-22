from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.classical.dataset import build_binary_classification_dataset


def _make_cfg() -> dict:
    return {
        "data": {
            "train_ratio": 0.7,
            "normalization": {"window": 5},
        }
    }


def _make_df(rows: int = 120, ticker: str = "TEST") -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=rows, freq="D")
    trend = np.linspace(100.0, 120.0, rows)
    cycle = np.sin(np.arange(rows) / 3.0) * 2.5
    base = trend + cycle
    return pd.DataFrame(
        {
            f"adjclose_{ticker}": base + np.cos(np.arange(rows) / 4.0) * 0.3,
            f"adjopen_{ticker}": base,
            f"adjvolume_{ticker}": 1000 + np.arange(rows) * 3.0,
            f"ret_5_{ticker}": np.sin(np.arange(rows) / 10.0),
            f"ret_10_{ticker}": np.cos(np.arange(rows) / 12.0),
            f"ret_21_{ticker}": np.sin(np.arange(rows) / 7.0),
            f"rsi_{ticker}": 40 + np.sin(np.arange(rows) / 8.0) * 10,
            f"macd_{ticker}": np.cos(np.arange(rows) / 9.0),
            f"atr_{ticker}": 1.5 + np.sin(np.arange(rows) / 11.0) * 0.2,
        },
        index=idx,
    )


class ClassicalDatasetTests(unittest.TestCase):
    def test_binary_dataset_has_expected_shape_and_columns(self) -> None:
        dataset = build_binary_classification_dataset(_make_df(), "TEST", _make_cfg())

        self.assertEqual(
            dataset.feature_columns,
            (
                "adjvolume_TEST_norm",
                "ret_5_TEST_norm",
                "ret_10_TEST_norm",
                "ret_21_TEST_norm",
                "rsi_TEST_norm",
                "macd_TEST_norm",
                "atr_TEST_norm",
            ),
        )
        self.assertGreater(len(dataset.X_train), 0)
        self.assertGreater(len(dataset.X_test), 0)
        self.assertFalse(dataset.X_train.isna().any().any())
        self.assertFalse(dataset.X_test.isna().any().any())
        self.assertTrue(set(dataset.y_train.unique()).issubset({0, 1}))
        self.assertTrue(set(dataset.y_test.unique()).issubset({0, 1}))

    def test_dataset_is_chronological_and_target_has_no_future_feature_leakage(self) -> None:
        dataset = build_binary_classification_dataset(_make_df(), "TEST", _make_cfg())

        self.assertLess(dataset.X_train.index.max(), dataset.X_test.index.min())
        self.assertNotIn("adjopen_TEST", dataset.X_train.columns)
        self.assertNotIn("adjclose_TEST", dataset.X_train.columns)
        self.assertEqual(len(dataset.X_train), len(dataset.y_train))
        self.assertEqual(len(dataset.X_test), len(dataset.y_test))
        self.assertEqual(len(dataset.test_returns), len(dataset.y_test))


if __name__ == "__main__":
    unittest.main()
