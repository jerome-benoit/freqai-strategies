"""Edge-case tests for the inner validation split helpers."""

import unittest

import numpy as np
import pandas as pd
from qa_support import QaTestCase

import quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 as MODULE
from quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 import (
    QuickAdapterRegressorV3,
)


def weights_config():
    return {
        "strategy": "label",
        "support_policy": "fallback",
        "min_pivot_equivalent_count": 1,
        "min_positive_label_weight_fraction": 0.1,
        "min_effective_sample_size": 2,
    }


def split_model(test_size=5):
    model = object.__new__(QuickAdapterRegressorV3)
    model._causal_mode = False
    model.data_split_parameters = {
        "train_size": 0.8,
        "test_size": test_size,
        "shuffle": False,
    }
    model.ft_params = {
        "shuffle_after_split": False,
        "reverse_train_test_order": False,
        "support_policy": "fallback",
    }
    return model


def split_data(rows=20):
    index = pd.date_range("2024-01-01", periods=rows, freq="1h", tz="UTC")
    frame = pd.DataFrame({"f0": np.arange(rows, dtype=float)})
    return {
        "train_features": frame.copy(),
        "train_labels": pd.Series(np.arange(rows, dtype=float), index=index),
        "train_weights": np.ones(rows),
        "test_features": frame.iloc[: rows // 4].copy(),
        "test_labels": pd.Series(np.arange(rows // 4, dtype=float), index=index[: rows // 4]),
        "test_weights": np.ones(rows // 4),
    }


class TestValidationSplitEdges(QaTestCase):
    def test_missing_sample_weight_rows_are_reported(self):
        model = split_model(test_size=5)
        dictionary = split_data(rows=20)
        features = dictionary["train_features"].copy()
        weights = MODULE.SampleWeightInputs(
            base=np.ones(len(features.index)),
            label=None,
            label_weighting_config=weights_config(),
        )
        with self.assertRaisesRegex(ValueError, "unable to align split rows"):
            QuickAdapterRegressorV3._add_validation_split(
                model, dictionary, features.iloc[:10], weights, None, "BTC/USDT"
            )

    def test_causal_keep_mask_without_lookahead_uses_horizon(self):
        index = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
        train_features = pd.DataFrame({"f0": np.arange(10)}, index=index)
        validation_features = pd.DataFrame({"f0": [9.0]}, index=index[9:10])
        row_positions = pd.Series(np.arange(10), index=index)
        keep = QuickAdapterRegressorV3._causal_validation_keep_mask(
            train_features, validation_features, row_positions, None, 2
        )
        expected = np.arange(10) < 9 - 2
        np.testing.assert_array_equal(keep, expected)

    def test_causal_keep_mask_callable_horizon_resolved_on_fallback(self):
        index = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
        train_features = pd.DataFrame({"f0": np.arange(10)}, index=index)
        validation_features = pd.DataFrame({"f0": [9.0]}, index=index[9:10])
        row_positions = pd.Series(np.arange(10), index=index)
        calls = []

        def horizon():
            calls.append(1)
            return 2

        keep = QuickAdapterRegressorV3._causal_validation_keep_mask(
            train_features, validation_features, row_positions, None, horizon
        )
        expected = np.arange(10) < 9 - 2
        np.testing.assert_array_equal(keep, expected)
        self.assertEqual(len(calls), 1)

    def test_causal_keep_mask_lookahead_skips_horizon_resolution(self):
        index = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
        train_features = pd.DataFrame({"f0": np.arange(10)}, index=index)
        validation_features = pd.DataFrame({"f0": [9.0]}, index=index[9:10])
        row_positions = pd.Series(np.arange(10), index=index)
        known = pd.Series([0, 1, 2, 3, 4, 4, 4, 7, 8, 9], index=index)

        def horizon():
            raise AssertionError("horizon must not be resolved when lookahead is present")

        keep = QuickAdapterRegressorV3._causal_validation_keep_mask(
            train_features, validation_features, row_positions, known, horizon
        )
        expected = known.to_numpy() < (9 - row_positions.to_numpy())
        np.testing.assert_array_equal(keep, expected)

    def test_causal_keep_mask_with_lookahead_uses_positions(self):
        index = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC")
        train_features = pd.DataFrame({"f0": np.arange(10)}, index=index)
        validation_features = pd.DataFrame({"f0": [9.0]}, index=index[9:10])
        row_positions = pd.Series(np.arange(10), index=index)
        # Integer candle offsets: each row becomes available after this many candles.
        known = pd.Series([0, 1, 2, 3, 4, 4, 4, 7, 8, 9], index=index)
        keep = QuickAdapterRegressorV3._causal_validation_keep_mask(
            train_features, validation_features, row_positions, known, 3
        )
        expected = known.to_numpy() < (9 - row_positions.to_numpy())
        np.testing.assert_array_equal(keep, expected)
        self.assertEqual(keep.dtype, np.dtype("bool"))

    def test_oversized_validation_size_message_is_preserved(self):
        model = split_model(test_size=20)
        dictionary = split_data(rows=20)
        features = dictionary["train_features"]
        weights = MODULE.SampleWeightInputs(
            base=np.ones(len(features.index)),
            label=None,
            label_weighting_config=weights_config(),
        )
        with self.assertRaisesRegex(Exception, "inner validation count test_size=20"):
            QuickAdapterRegressorV3._add_validation_split(
                model, dictionary, features, weights, None, "BTC/USDT"
            )


if __name__ == "__main__":
    unittest.main()
