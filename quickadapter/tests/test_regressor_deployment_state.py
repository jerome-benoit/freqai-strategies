"""Edge-case tests for the deployment-state helpers of QuickAdapterRegressorV3."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 as MODULE
from quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 import (
    QuickAdapterRegressorV3,
)

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


class DummyRegressor:
    """Fallback when the optional regressor is unavailable."""


PAIR = "BTC/USDT"


class FakeDataKitchen:
    def __init__(self, root, *, features=None, labels=None, context=None):
        self.root = Path(root)
        self.data = (
            {} if context is None else {QuickAdapterRegressorV3._BACKTEST_CONTEXT_KEY: context}
        )
        self.full_path = self.root
        self.training_features_list = features or ["f0"]
        self.label_list = labels or ["target"]
        self.feature_pipeline = mock.Mock(features_in=list(self.training_features_list))
        self.label_pipeline = mock.Mock(features_in=list(self.label_list))
        self.data_path = self.root
        self.model_filename = None
        self.live = False


class FakeDrawer:
    def __init__(self, root):
        self.root = Path(root)
        self.model_dictionary = {}
        self.pair_dict = {}
        self.meta_data_dictionary = {}
        self.full_path = self.root

    def load_data(self, pair, dk):
        raise OSError("no persisted artifact in test")


def deployment_model(
    *,
    regressor="xgboost",
    task_type="CPU",
    continual=True,
    live=False,
    model=None,
    cached=None,
    pair_dict=None,
    context=None,
    as_of_ts=None,
    features=None,
    labels=None,
    root=None,
):
    instance = object.__new__(QuickAdapterRegressorV3)
    instance.continual_learning = continual
    instance.regressor = regressor
    instance.model_training_parameters = {"task_type": task_type}
    instance.live = live
    instance.dd = FakeDrawer(root)
    instance.dd.model_dictionary = {PAIR: model} if model is not None else {}
    instance.dd.pair_dict = pair_dict or {}
    instance.dd.meta_data_dictionary = {PAIR: cached} if cached is not None else {}
    dk = FakeDataKitchen(root, context=context, features=features, labels=labels)
    return instance, dk


def cached_metadata(*, features=None, labels=None):
    metadata = {
        QuickAdapterRegressorV3._DEPLOYMENT_COORDINATE_MARKER_KEY: QuickAdapterRegressorV3._DEPLOYMENT_COORDINATE_GENERATION,
        "training_features_list": features or ["f0"],
        "label_list": labels or ["target"],
    }
    return {
        MODULE.METADATA: metadata,
        MODULE.FEATURE_PIPELINE: mock.Mock(features_in=list(features or ["f0"])),
        MODULE.LABEL_PIPELINE: mock.Mock(features_in=list(labels or ["target"])),
    }


class TestDeploymentRegressorClass(unittest.TestCase):
    def test_supported_regressors_resolve(self):
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        from xgboost import XGBRegressor

        expected = {
            "xgboost": XGBRegressor,
            "lightgbm": LGBMRegressor,
            "catboost": CatBoostRegressor,
        }
        for regressor, expected_class in expected.items():
            with self.subTest(regressor=regressor):
                instance, _dk = deployment_model(regressor=regressor, root=".")
                self.assertIs(instance._deployment_regressor_class(), expected_class)

    def test_catboost_gpu_is_not_supported(self):
        instance, _dk = deployment_model(regressor="catboost", task_type="GPU", root=".")
        self.assertIsNone(instance._deployment_regressor_class())

    def test_unknown_regressor_is_not_supported(self):
        instance, _dk = deployment_model(regressor="unknown", root=".")
        self.assertIsNone(instance._deployment_regressor_class())


class TestDeploymentArtifactStaleness(unittest.TestCase):
    def test_each_guard_returns_stale(self):
        previous = {
            "model_filename": "cb_btc_1700000000",
            "trained_timestamp": 1700000000,
        }
        self.assertTrue(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(previous, PAIR, None)
        )
        self.assertTrue(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(
                dict(previous, trained_timestamp=""), PAIR, 1700000001
            )
        )
        self.assertTrue(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(
                dict(previous, model_filename="cb_btc"), PAIR, 1700000001
            )
        )
        self.assertTrue(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(
                dict(previous, model_filename="cb_eth_1700000000"), PAIR, 1700000001
            )
        )
        self.assertTrue(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(
                dict(previous, model_filename="cb_btc_abc"), PAIR, 1700000001
            )
        )
        self.assertTrue(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(previous, PAIR, 1700000000)
        )

    def test_covered_artifact_is_not_stale(self):
        previous = {
            "model_filename": "cb_btc_1700000000",
            "trained_timestamp": 1700000000,
        }
        self.assertFalse(
            QuickAdapterRegressorV3._deployment_artifact_is_ineligible(previous, PAIR, 1700000001)
        )


class TestDeploymentLoadingAndValidation(unittest.TestCase):
    def test_cached_entry_is_used_when_available(self):
        with tempfile.TemporaryDirectory() as root:
            model = XGBRegressor() if XGBRegressor else DummyRegressor()
            instance, dk = deployment_model(
                live=True, model=model, cached=cached_metadata(), root=root
            )
            with mock.patch.object(MODULE, "logger", mock.Mock(), create=True):
                state = instance._resolve_deployment_state(dk, PAIR)
            self.assertIsNotNone(state)
            self.assertIsNot(state[1], dk.feature_pipeline)
            self.assertIsNot(state[2], dk.label_pipeline)

    def test_coordinate_generation_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            model = XGBRegressor() if XGBRegressor else DummyRegressor()
            cached = cached_metadata()
            cached[MODULE.METADATA][QuickAdapterRegressorV3._DEPLOYMENT_COORDINATE_MARKER_KEY] = (
                "stale"
            )
            instance, dk = deployment_model(live=True, model=model, cached=cached, root=root)
            with (
                mock.patch.object(MODULE, "logger", mock.Mock(), create=True),
                self.assertRaises(Exception) as raised,
            ):
                instance._resolve_deployment_state(dk, PAIR)
            self.assertIn("persisted deployment coordinate generation", str(raised.exception))

    def test_regressor_type_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            instance, dk = deployment_model(
                live=True,
                model=DummyRegressor(),
                cached=cached_metadata(),
                root=root,
            )
            with (
                mock.patch.object(MODULE, "logger", mock.Mock(), create=True),
                self.assertRaises(Exception) as raised,
            ):
                instance._resolve_deployment_state(dk, PAIR)
            self.assertIn("persisted regressor type differs", str(raised.exception))

    def test_feature_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            model = XGBRegressor() if XGBRegressor else DummyRegressor()
            instance, dk = deployment_model(
                live=True,
                model=model,
                cached=cached_metadata(features=["other"]),
                root=root,
            )
            with (
                mock.patch.object(MODULE, "logger", mock.Mock(), create=True),
                self.assertRaises(Exception) as raised,
            ):
                instance._resolve_deployment_state(dk, PAIR)
            self.assertIn("persisted features differ", str(raised.exception))

    def test_label_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            model = XGBRegressor() if XGBRegressor else DummyRegressor()
            instance, dk = deployment_model(
                live=True,
                model=model,
                cached=cached_metadata(labels=["other"]),
                root=root,
            )
            with (
                mock.patch.object(MODULE, "logger", mock.Mock(), create=True),
                self.assertRaises(Exception) as raised,
            ):
                instance._resolve_deployment_state(dk, PAIR)
            self.assertIn("persisted labels differ", str(raised.exception))

    def test_feature_pipeline_input_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            model = XGBRegressor() if XGBRegressor else DummyRegressor()
            instance, dk = deployment_model(
                live=True, model=model, cached=cached_metadata(), root=root
            )
            instance.dd.meta_data_dictionary[PAIR][MODULE.FEATURE_PIPELINE].features_in = ["other"]
            with (
                mock.patch.object(MODULE, "logger", mock.Mock(), create=True),
                self.assertRaises(Exception) as raised,
            ):
                instance._resolve_deployment_state(dk, PAIR)
            self.assertIn("feature pipeline inputs", str(raised.exception))

    def test_disabled_continual_learning_returns_none(self):
        with tempfile.TemporaryDirectory() as root:
            instance, dk = deployment_model(continual=False, root=root)
            self.assertIsNone(instance._resolve_deployment_state(dk, PAIR))

    def test_backtest_context_with_foreign_path_returns_none(self):
        with tempfile.TemporaryDirectory() as root:
            previous = {
                "model_filename": "cb_btc_1700000000",
                "trained_timestamp": 1700000000,
                "data_path": "/outside",
            }
            instance, dk = deployment_model(
                context={"window": 1}, pair_dict={PAIR: previous}, root=root
            )
            with mock.patch.object(QuickAdapterRegressorV3, "_load_deployment_artifacts") as loader:
                result = instance._resolve_deployment_state(dk, PAIR, as_of_ts=1700000001)
            self.assertIsNone(result)
            loader.assert_not_called()

    def test_missing_model_filename_returns_none(self):
        with tempfile.TemporaryDirectory() as root:
            instance, dk = deployment_model(root=root)
            self.assertIsNone(instance._resolve_deployment_state(dk, PAIR))

    def test_missing_cutoff_returns_none(self):
        with tempfile.TemporaryDirectory() as root:
            previous = {
                "model_filename": "cb_btc_1700000000",
                "trained_timestamp": 1700000000,
            }
            instance, dk = deployment_model(pair_dict={PAIR: previous}, root=root)
            self.assertIsNone(instance._resolve_deployment_state(dk, PAIR))

    def test_backtest_load_failure_is_wrapped(self):
        with tempfile.TemporaryDirectory() as root:
            previous = {
                "model_filename": "cb_btc_1700000000",
                "trained_timestamp": 1700000000,
                "data_path": ".",
            }
            instance, dk = deployment_model(pair_dict={PAIR: previous}, root=root)
            with (
                mock.patch.object(MODULE, "logger", mock.Mock(), create=True),
                self.assertRaises(Exception) as raised,
            ):
                instance._resolve_deployment_state(dk, PAIR, as_of_ts=1700000001)
            self.assertIn("Cannot continue training", str(raised.exception))


class TestDeploymentPipelineVerification(unittest.TestCase):
    def test_pipeline_verification_accepts_matching_columns(self):
        dk = FakeDataKitchen(".")
        result = QuickAdapterRegressorV3._verify_deployment_pipelines(
            dk,
            {"training_features_list": ["f0"], "label_list": ["target"]},
            dk.feature_pipeline,
            dk.label_pipeline,
        )
        self.assertIsNone(result)

    def test_pipeline_verification_rejects_label_order_changes(self):
        dk = FakeDataKitchen(".")
        with self.assertRaisesRegex(ValueError, "persisted labels differ"):
            QuickAdapterRegressorV3._verify_deployment_pipelines(
                dk,
                {"training_features_list": ["f0"], "label_list": ["other"]},
                dk.feature_pipeline,
                dk.label_pipeline,
            )


if __name__ == "__main__":
    unittest.main()
