"""Focused tests for the label weight, label method and candle helpers.

They pin the branches that the integration suites reach only partially:
weight validation modes, label method category dispatch and the Optuna
label candle release/replenish cycle.
"""

import types
import unittest
from unittest import mock

import numpy as np

import quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 as MODULE
from quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 import (
    QuickAdapterRegressorV3,
)


class RecordingLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.debugs: list[str] = []

    def warning(self, template: str, *args: object) -> None:
        self.warnings.append(template % args if args else template)

    def debug(self, template: str, *args: object) -> None:
        self.debugs.append(template % args if args else template)


def _stub(**ft_params: object) -> QuickAdapterRegressorV3:
    """Model instance carrying only the parameters the label config needs."""
    model = QuickAdapterRegressorV3.__new__(QuickAdapterRegressorV3)
    model.ft_params = ft_params
    return model


class TestLabelWeightsValidation(unittest.TestCase):
    def test_none_and_valid_weights(self) -> None:
        np.testing.assert_array_equal(
            QuickAdapterRegressorV3._validate_label_weights(None, 3, ctx="label_weights"),
            np.full(3, 1.0 / 3.0),
        )
        np.testing.assert_array_equal(
            QuickAdapterRegressorV3._validate_label_weights([1.0, 3.0], 2, ctx="label_weights"),
            np.array([0.25, 0.75]),
        )
        source = np.array([2.0, 6.0])
        result = QuickAdapterRegressorV3._validate_label_weights(source, 2, ctx="label_weights")
        np.testing.assert_array_equal(source, np.array([2.0, 6.0]))
        np.testing.assert_array_equal(result, np.array([0.25, 0.75]))

    def test_invalid_weights_raise(self) -> None:
        cases = [
            "x",
            {"a": 1.0},
            [1.0, float("nan")],
            [-1.0, 2.0],
            [0.0, 0.0],
            [[1.0, 2.0]],
            [1.0, 2.0, 3.0],
            ["a", "b"],
        ]
        for weights in cases:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                QuickAdapterRegressorV3._validate_label_weights(weights, 2, ctx="label_weights")

    def test_warn_mode_falls_back_to_uniform(self) -> None:
        logger = RecordingLogger()
        with mock.patch.object(MODULE, "logger", logger):
            result = QuickAdapterRegressorV3._validate_label_weights(
                [0.0, 0.0], 2, ctx="label_weights", mode="warn"
            )
        np.testing.assert_array_equal(result, np.array([0.5, 0.5]))
        self.assertTrue(any("sum is zero" in row for row in logger.warnings))
        with mock.patch.object(MODULE, "logger", logger):
            result = QuickAdapterRegressorV3._validate_label_weights(
                [1.0, 2.0, 3.0], 2, ctx="label_weights", mode="none"
            )
        np.testing.assert_array_equal(result, np.array([0.5, 0.5]))
        self.assertEqual(len(logger.warnings), 1)


class TestLabelMethodConfigDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.by_category: dict[str, str] = {}
        for method in QuickAdapterRegressorV3._SELECTION_METHODS:
            category = QuickAdapterRegressorV3._get_selection_category(method)
            cls.by_category.setdefault(category, method)

    def test_every_category_returns_its_method(self) -> None:
        for category, method in self.by_category.items():
            with self.subTest(category=category):
                config = _stub(label_method=method)._resolve_label_method_config(method)
                self.assertEqual(config["category"], category)
                self.assertEqual(config["method"], method)

    def test_density_aggregation_params(self) -> None:
        density = self.by_category.get(QuickAdapterRegressorV3._CATEGORY_DENSITY)
        if density is None:
            self.skipTest("no density label method in this build")
        knn = QuickAdapterRegressorV3._DENSITY_KNN
        for aggregation, param in (
            (QuickAdapterRegressorV3._DENSITY_AGG_QUANTILE, 0.25),
            (QuickAdapterRegressorV3._DENSITY_AGG_POWER_MEAN, 2.0),
        ):
            with self.subTest(aggregation=aggregation):
                config = _stub(
                    label_method=density,
                    label_density_aggregation=aggregation,
                    label_density_n_neighbors=4,
                    label_density_aggregation_param=param,
                )._resolve_label_method_config(density)
                self.assertEqual(config["aggregation"], aggregation)
                self.assertEqual(config["n_neighbors"], 4)
                self.assertEqual(config["aggregation_param"], param)
        self.assertEqual(knn, QuickAdapterRegressorV3._DENSITY_KNN)

    def test_invalid_density_inputs(self) -> None:
        density = self.by_category.get(QuickAdapterRegressorV3._CATEGORY_DENSITY)
        if density is None:
            self.skipTest("no density label method in this build")
        with self.assertRaisesRegex(ValueError, "label_density_n_neighbors"):
            _stub(
                label_method=density,
                label_density_aggregation=QuickAdapterRegressorV3._DENSITY_AGG_QUANTILE,
                label_density_n_neighbors=0,
            )._resolve_label_method_config(density)
        with self.assertRaisesRegex(ValueError, "label_density_aggregation"):
            _stub(
                label_method=density,
                label_density_aggregation="not-an-aggregation",
                label_density_n_neighbors=4,
            )._resolve_label_method_config(density)


class TestOptunaLabelCandleCycle(unittest.TestCase):
    def _model(self, rng_seed: int = 7) -> QuickAdapterRegressorV3:
        model = QuickAdapterRegressorV3.__new__(QuickAdapterRegressorV3)
        model.pairs = ["ETH/USDT", "BTC/USDT", "XRP/USDT"]
        model._label_frequency_candles = 6
        model._optuna_label_candle_pool_full_cache = {}
        model._optuna_label_shuffle_rng = np.random.default_rng(rng_seed)
        model._optuna_label_candle_pool = []
        model._optuna_label_candle = {}
        model._optuna_label_candles = {}
        model._optuna_label_incremented_pairs = set()

        def fake_init(self: QuickAdapterRegressorV3) -> None:
            self._optuna_label_candle_pool = list(self._optuna_label_candle_pool_full)

        model.init_optuna_label_candle_pool = types.MethodType(fake_init, model)
        return model

    def test_empty_pool_reinitializes_and_assigns(self) -> None:
        model = self._model()
        logger = RecordingLogger()
        with mock.patch.object(MODULE, "logger", logger):
            model.set_optuna_label_candle("ETH/USDT")
        self.assertTrue(any("candle pool is empty" in row for row in logger.warnings))
        self.assertTrue(logger.debugs)
        self.assertIn("ETH/USDT", model._optuna_label_candle)
        self.assertNotIn(model._optuna_label_candle["ETH/USDT"], model._optuna_label_candle_pool)

    def test_other_pairs_release_leftovers(self) -> None:
        model = self._model()
        model._optuna_label_candle["ETH/USDT"] = 3.0
        model._optuna_label_candles["ETH/USDT"] = 1.0
        model._optuna_label_candle["BTC/USDT"] = 4.0
        model._optuna_label_candles["BTC/USDT"] = 0.0
        model._optuna_label_incremented_pairs = {"ETH/USDT"}
        model.set_optuna_label_candle("XRP/USDT")
        full = set(model._optuna_label_candle_pool_full)
        self.assertTrue(set(model._optuna_label_candle_pool) <= full)
        self.assertIn("XRP/USDT", model._optuna_label_candle)
        self.assertNotIn(model._optuna_label_candle["XRP/USDT"], model._optuna_label_candle_pool)

    def test_current_pair_keeps_its_leftovers(self) -> None:
        model = self._model()
        model._optuna_label_candle["ETH/USDT"] = 3.0
        model._optuna_label_candles["ETH/USDT"] = 1.0
        model._optuna_label_candle["BTC/USDT"] = 4.0
        model._optuna_label_candles["BTC/USDT"] = 0.0
        model.set_optuna_label_candle("ETH/USDT")
        self.assertEqual(model._optuna_label_candles["ETH/USDT"], 1.0)
        full = set(model._optuna_label_candle_pool_full)
        self.assertTrue(set(model._optuna_label_candle_pool) <= full)
        self.assertIn("ETH/USDT", model._optuna_label_candle)
        self.assertNotIn(model._optuna_label_candle["ETH/USDT"], model._optuna_label_candle_pool)


if __name__ == "__main__":
    unittest.main()
