"""Unit tests for the pure helpers extracted during the complexity sweep.

Each test pins one guard, boundary, or regime so the extracted helpers stay
covered without leaning on the higher-level integration paths.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import optuna
import Utils
from qa_support import RecordingLogger


class TestDistributionGuards(unittest.TestCase):
    def test_insufficient_and_constant_samples_use_the_fallback(self) -> None:
        small = Utils.finite_sample(np.array([1.0]), positive_only=False)
        self.assertEqual(
            Utils.safe_distribution_fit(
                small,
                lambda values: (0.0, 1.0),
                fallback=[1.0, 2.0],
                context="small",
            ),
            (1.0, 2.0),
        )
        constant = Utils.finite_sample(np.array([2.0, 2.0, 2.0]), positive_only=False)
        self.assertEqual(
            Utils.safe_distribution_fit(
                constant,
                lambda values: (0.0, 1.0),
                fallback=[3.0, 4.0],
                context="constant",
            ),
            (3.0, 4.0),
        )
        self.assertTrue(Utils._insufficient_finite_sample(small, min_count=2))
        self.assertFalse(Utils._insufficient_finite_sample(constant, min_count=2))
        self.assertTrue(Utils._constant_finite_sample(constant, require_variance=True))
        self.assertFalse(Utils._constant_finite_sample(constant, require_variance=False))

    def test_fit_errors_and_invalid_parameters_use_the_fallback(self) -> None:
        sample = Utils.finite_sample(np.array([1.0, 2.0, 3.0, 4.0]), positive_only=False)

        def fail(_values: np.ndarray) -> tuple[float, ...]:
            raise ValueError("boom")

        self.assertEqual(
            Utils.safe_distribution_fit(sample, fail, fallback=[1.0, 2.0], context="fail"),
            (1.0, 2.0),
        )
        self.assertTrue(Utils._invalid_distribution_params((1.0,), (1.0, 2.0)))
        self.assertTrue(Utils._invalid_distribution_params((float("nan"), 2.0), (1.0, 2.0)))
        self.assertFalse(Utils._invalid_distribution_params((1.0, 2.0), (1.0, 2.0)))
        self.assertEqual(
            Utils.safe_distribution_fit(
                sample,
                lambda values: (float("nan"), 2.0),
                fallback=[1.0, 2.0],
                context="nan",
            ),
            (1.0, 2.0),
        )

    def test_dropped_rows_are_reported_at_debug_level(self) -> None:
        sample = Utils.finite_sample(np.array([1.0, np.nan, 3.0, 4.0, 5.0]), positive_only=False)
        logger = RecordingLogger()
        result = Utils.safe_distribution_fit(
            sample,
            lambda values: (1.0, 2.0),
            fallback=[0.0, 0.0],
            context="dropped",
            logger=logger,
        )
        self.assertEqual(result, (1.0, 2.0))
        self.assertTrue(any("Dropped 1/5" in message for message in logger.debugs))


class TestRangeHelpers(unittest.TestCase):
    def test_default_validation_rejects_bad_intervals(self) -> None:
        cases = [
            ("a", 1.0, False, None, "defaults must be numeric"),
            (2.0, 1.0, False, None, "defaults ordering"),
            (1.0, 1.0, False, None, "defaults ordering"),
            (1.0, 8.0, False, 5.0, "defaults must be <="),
        ]
        for default_min, default_max, allow_equal, max_value, message in cases:
            with (
                self.subTest(
                    default_min=default_min,
                    default_max=default_max,
                ),
                self.assertRaisesRegex(ValueError, message),
            ):
                Utils._validate_range_defaults(
                    "x", default_min, default_max, allow_equal, max_value
                )

    def test_constraint_labels_and_ordering(self) -> None:
        self.assertEqual(
            Utils._range_constraint_labels(True, True, 5.0),
            "finite non-negative numeric <= 5.0",
        )
        self.assertEqual(Utils._range_constraint_labels(False, False, None), "numeric")
        self.assertTrue(Utils._range_ordering_ok(1.0, 1.0, allow_equal=True))
        self.assertFalse(Utils._range_ordering_ok(1.0, 1.0, allow_equal=False))

    def test_component_predicates(self) -> None:
        self.assertFalse(
            Utils._is_valid_range_component(
                "x", finite_only=True, non_negative=True, max_value=None
            )
        )
        self.assertFalse(
            Utils._is_valid_range_component(
                True, finite_only=True, non_negative=True, max_value=None
            )
        )
        self.assertFalse(
            Utils._is_valid_range_component(
                float("nan"), finite_only=True, non_negative=True, max_value=None
            )
        )
        self.assertFalse(
            Utils._is_valid_range_component(
                -1.0, finite_only=False, non_negative=True, max_value=None
            )
        )
        self.assertFalse(
            Utils._is_valid_range_component(
                6.0, finite_only=False, non_negative=False, max_value=5.0
            )
        )
        self.assertTrue(
            Utils._is_valid_range_component(
                5.0, finite_only=False, non_negative=False, max_value=5.0
            )
        )
        validator = Utils._NumericValidator()
        self.assertFalse(validator._below_minimum(0.0))
        self.assertFalse(validator._above_maximum(1.0))

    def test_component_boundaries_are_inclusive_by_default(self) -> None:
        validator = Utils._NumericValidator(min_value=0, max_value=1)
        self.assertTrue(validator(0))
        self.assertTrue(validator(1))
        strict_low = Utils._NumericValidator(min_value=0, min_exclusive=True)
        strict_high = Utils._NumericValidator(max_value=1, max_exclusive=True)
        self.assertFalse(strict_low(0))
        self.assertFalse(strict_high(1))
        self.assertTrue(Utils._NumericValidator(min_value=0)(0))
        self.assertTrue(Utils._NumericValidator(max_value=1)(1))


class TestWeightHelpers(unittest.TestCase):
    def test_drop_mask_validation(self) -> None:
        safe = np.array([1.0, 2.0])
        self.assertIs(Utils._apply_drop_mask(safe, None, safe.shape, "ctx"), safe)
        self.assertEqual(
            Utils._apply_drop_mask(safe, np.array([True, False]), safe.shape, "ctx").tolist(),
            [0.0, 2.0],
        )
        with self.assertRaisesRegex(ValueError, "drop_mask shape"):
            Utils._apply_drop_mask(safe, np.array([True]), safe.shape, "ctx")
        with self.assertRaisesRegex(ValueError, "drop_mask dtype"):
            Utils._apply_drop_mask(safe, np.array([1, 0]), safe.shape, "ctx")

    def test_rescale_factor_and_uniform_fallback(self) -> None:
        self.assertEqual(Utils._finite_rescale_factor(4, 2.0), 2.0)
        self.assertIsNone(Utils._finite_rescale_factor(4, 0.0))
        self.assertIsNone(Utils._finite_rescale_factor(4, float("inf")))
        fallback, total = Utils._uniform_fallback_with_mask(3, None)
        self.assertEqual(total, 3.0)
        np.testing.assert_array_equal(fallback, np.ones(3))
        masked, total = Utils._uniform_fallback_with_mask(3, np.array([True, False, False]))
        self.assertEqual(total, 2.0)
        np.testing.assert_array_equal(masked, np.array([0.0, 1.0, 1.0]))
        full, total = Utils._uniform_fallback_with_mask(2, np.array([True, True]))
        self.assertEqual(total, 0.0)
        np.testing.assert_array_equal(full, np.ones(2))


class TestOptunaRangeHelpers(unittest.TestCase):
    def test_center_value_falls_back_to_the_midpoint(self) -> None:
        self.assertEqual(Utils._range_center_value("lr", 0.0, 1.0, set(), {"lr": None}), 0.5)
        self.assertEqual(Utils._range_center_value("lr", 0.01, 1.0, {"lr"}, {"lr": None}), 0.1)
        self.assertIsNone(Utils._range_center_value("lr", 0.0, 1.0, set(), {"lr": "x"}))
        self.assertIsNone(Utils._range_center_value("lr", 0.0, 1.0, set(), {"lr": float("nan")}))
        self.assertEqual(Utils._range_center_value("lr", 0.0, 1.0, set(), {"lr": 0.25}), 0.25)

    def test_reduced_bounds_log_and_linear(self) -> None:
        log_low, log_high = Utils._reduced_bounds("lr", 0.1, 0.01, 1.0, {"lr"}, 1.0)
        self.assertAlmostEqual(log_low, 0.01)
        self.assertAlmostEqual(log_high, 1.0)
        low, high = Utils._reduced_bounds("depth", 5.0, 3.0, 10.0, set(), 0.5)
        self.assertEqual((low, high), (3.25, 6.75))

    def test_reduction_skips_unusable_and_inverted_ranges(self) -> None:
        defaults = {"lr": (0.01, 1.0), "depth": (3.0, 10.0), "gamma": (1e-8, 1.0)}
        reduced = Utils._reduce_parameter_ranges(
            defaults,
            {"lr", "depth", "gamma"},
            space_reduction=True,
            model_training_best_parameters={"lr": 0.05, "depth": 4.0, "gamma": 1e-9},
            space_fraction=1.0,
        )
        self.assertEqual(reduced["depth"][0], 3.0)
        self.assertAlmostEqual(reduced["depth"][1], 4.0 * math.sqrt(10.0 / 3.0))
        self.assertLess(reduced["lr"][0], 0.05)
        self.assertGreater(reduced["lr"][1], 0.05)
        self.assertEqual(
            Utils._reduce_parameter_ranges(
                defaults,
                set(),
                space_reduction=False,
                model_training_best_parameters={},
                space_fraction=1.0,
            ),
            defaults,
        )
        skipped = Utils._reduce_parameter_ranges(
            {"lr": (0.01, 1.0)},
            {"lr"},
            space_reduction=True,
            model_training_best_parameters={"lr": 0.0},
            space_fraction=1.0,
        )
        self.assertEqual(skipped, {"lr": (0.01, 1.0)})

    def test_kth_neighbour_distance_matches_a_bruteforce_computation(self) -> None:
        positions = np.array([0.0, 3.0, 7.0, 12.0])
        for index, position in enumerate(positions):
            expected = sorted(
                abs(float(other - position)) for other in positions if other != position
            )[2]
            self.assertAlmostEqual(
                Utils._kth_neighbor_distance(position, positions, index, 4, 3),
                expected,
            )


class TestOptunaStudyParameters(unittest.TestCase):
    def test_every_regressor_suggests_a_parameter_set(self) -> None:
        expected = {
            "xgboost": {
                "booster": "gbtree",
                "n_estimators": 50,
                "learning_rate": 0.005,
                "grow_policy": "depthwise",
                "max_depth": 3,
                "min_child_weight": 1.0,
                "subsample": 0.5,
                "colsample_bytree": 0.5,
                "colsample_bylevel": 0.5,
                "colsample_bynode": 0.5,
                "reg_alpha": 1e-8,
                "reg_lambda": 1e-8,
                "gamma": 1e-8,
                "max_bin": 63,
            },
            "lightgbm": {
                "boosting_type": "gbdt",
                "n_estimators": 50,
                "learning_rate": 0.005,
                "num_leaves": 8,
                "min_child_weight": 1e-5,
                "min_child_samples": 1,
                "min_split_gain": 1e-8,
                "subsample": 0.4,
                "subsample_freq": 1,
                "colsample_bytree": 0.4,
                "reg_alpha": 1e-8,
                "reg_lambda": 1e-8,
                "max_bin": 63,
            },
            "histgradientboostingregressor": {
                "max_iter": 100,
                "learning_rate": 0.01,
                "max_depth": None,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 5,
                "max_features": 0.5,
                "l2_regularization": 1e-8,
                "max_bins": 63,
                "n_iter_no_change": 5,
                "tol": 1e-7,
            },
            "ngboost": {
                "n_estimators": 200,
                "learning_rate": 0.001,
                "max_depth": 2,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "ccp_alpha": 0.0,
                "minibatch_frac": 0.6,
                "col_sample": 0.4,
                "tol": 1e-5,
                "dist": "normal",
            },
            "catboost": {
                "boosting_type": "Plain",
                "iterations": 100,
                "learning_rate": 0.001,
                "depth": 4,
                "min_data_in_leaf": 1,
                "grow_policy": "SymmetricTree",
                "l2_leaf_reg": 1.0,
                "model_size_reg": 0.0,
                "bootstrap_type": "Bayesian",
                "leaf_estimation_method": "Newton",
                "random_strength": 1.0,
                "rsm": 0.5,
                "bagging_temperature": 0.0,
            },
        }
        for regressor in Utils.REGRESSORS:
            with self.subTest(regressor=regressor):
                params = Utils.get_optuna_study_model_parameters(
                    FakeTrial(),
                    regressor,
                    {},
                    {},
                    space_reduction=False,
                    space_fraction=0.5,
                )
                self.assertEqual(params, expected[regressor])

    def test_pruned_trial_is_propagated(self) -> None:
        trial = mock.Mock()
        for suggest in ("suggest_categorical", "suggest_float", "suggest_int"):
            getattr(trial, suggest).side_effect = optuna.exceptions.TrialPruned()
        with self.assertRaises(optuna.exceptions.TrialPruned):
            Utils.get_optuna_study_model_parameters(
                trial,
                "xgboost",
                {},
                {},
                space_reduction=False,
                space_fraction=0.5,
            )

    def test_space_reduction_uses_the_best_parameters(self) -> None:
        trial = FakeTrial()
        params = Utils.get_optuna_study_model_parameters(
            trial,
            "xgboost",
            {"n_estimators": 120, "learning_rate": 0.02, "max_depth": 4},
            {},
            space_reduction=True,
            space_fraction=0.5,
        )
        factor = 60**0.25
        self.assertEqual(
            trial.ranges["n_estimators"],
            (max(50, math.ceil(120 / factor)), math.floor(120 * factor)),
        )
        self.assertEqual(
            trial.ranges["learning_rate"],
            (0.02 / factor, 0.02 * factor),
        )
        self.assertEqual(trial.ranges["max_depth"], (3, 5))
        self.assertEqual(params["n_estimators"], max(50, math.ceil(120 / factor)))

    def test_reduction_short_circuits_and_skips_inverted_ranges(self) -> None:
        defaults = {"depth": (3.0, 10.0)}
        self.assertEqual(
            Utils._reduce_parameter_ranges(
                defaults,
                set(),
                space_reduction=True,
                model_training_best_parameters={},
                space_fraction=0.5,
            ),
            defaults,
        )
        self.assertEqual(
            Utils._reduce_parameter_ranges(
                defaults,
                set(),
                space_reduction=True,
                model_training_best_parameters={"depth": 100.0},
                space_fraction=1.0,
            ),
            defaults,
        )


class TestCollapseLogging(unittest.TestCase):
    def test_non_finite_rescale_factor_reports_and_falls_back(self) -> None:
        logger = RecordingLogger()
        result = Utils.sanitize_and_renormalize(
            np.array([5e-324]), logger=logger, context="overflow"
        )
        np.testing.assert_array_equal(result, np.array([1.0]))
        self.assertTrue(any("Rescale factor non-finite" in message for message in logger.warnings))

    def test_non_finite_total_skips_rescale_and_falls_back(self) -> None:
        logger = RecordingLogger()
        result = Utils.sanitize_and_renormalize(
            np.array([1e308, 1e308]), logger=logger, context="overflow-total"
        )
        np.testing.assert_array_equal(result, np.ones(2))
        self.assertTrue(any("Weights collapsed" in message for message in logger.warnings))

    def test_collapsed_weights_report_before_ignoring_the_mask(self) -> None:
        logger = RecordingLogger()
        result = Utils.sanitize_and_renormalize(
            np.array([0.0, 0.0]),
            np.array([True, True]),
            logger=logger,
            context="collapse",
        )
        np.testing.assert_array_equal(result, np.ones(2))
        self.assertTrue(any("Weights collapsed" in message for message in logger.warnings))


def _label_payload(
    selection_metadata: object = None,
    params: object = None,
) -> dict:
    """Build a label best-params payload with the current schema versions."""
    return {
        "schema_version": Utils._OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION,
        "selection_metadata": (
            {"schema_version": Utils._OPTUNA_LABEL_SELECTION_SCHEMA_VERSION}
            if selection_metadata is None
            else selection_metadata
        ),
        "params": (
            {"label_period_candles": 10, "label_natr_multiplier": 1.0} if params is None else params
        ),
    }


class TestLabelBestParamsRejections(unittest.TestCase):
    def test_top_level_rejections(self) -> None:
        logger = RecordingLogger()
        cases = [
            (None, "not a dict"),
            ([], "not a dict"),
            ({}, "missing schema_version"),
            ({"schema_version": None}, "missing schema_version"),
            ({"schema_version": True}, "invalid schema_version=True type (must be int)"),
            ({"schema_version": "2"}, "invalid schema_version='2' type (must be int)"),
            (
                {"schema_version": 999},
                "incompatible schema_version=999 (expected 2)",
            ),
        ]
        for payload, reason in cases:
            with self.subTest(reason=reason):
                self.assertIsNone(Utils._validate_optuna_label_best_params(payload, "pair", logger))
                self.assertEqual(
                    logger.warnings[-1],
                    f"[pair] Ignoring Optuna label best params: {reason}",
                )

    def test_selection_rejections(self) -> None:
        logger = RecordingLogger()
        cases = [
            ("absent", "missing or invalid selection_metadata"),
            ({}, "invalid selection_metadata.schema_version=None (must be int)"),
            (
                {"schema_version": True},
                "invalid selection_metadata.schema_version=True (must be int)",
            ),
            (
                {"schema_version": "3"},
                "invalid selection_metadata.schema_version='3' (must be int)",
            ),
            (
                {"schema_version": 99},
                "incompatible selection_metadata.schema_version=99 (expected 3)",
            ),
        ]
        for metadata, reason in cases:
            with self.subTest(reason=reason):
                payload = _label_payload()
                if metadata == "absent":
                    payload.pop("selection_metadata")
                else:
                    payload["selection_metadata"] = metadata
                self.assertIsNone(Utils._validate_optuna_label_best_params(payload, "pair", logger))
                self.assertEqual(
                    logger.warnings[-1],
                    f"[pair] Ignoring Optuna label best params: {reason}",
                )

    def test_params_rejections_and_success(self) -> None:
        logger = RecordingLogger()
        cases = [
            (
                "nope",
                "[pair] Ignoring Optuna label best params without params",
            ),
            (
                {"label_period_candles": True, "label_natr_multiplier": 1.0},
                "[pair] Ignoring Optuna label best params: invalid label_period_candles=True (must be int >= 1)",
            ),
            (
                {"label_period_candles": 0, "label_natr_multiplier": 1.0},
                "[pair] Ignoring Optuna label best params: invalid label_period_candles=0 (must be int >= 1)",
            ),
            (
                {"label_period_candles": 10, "label_natr_multiplier": float("nan")},
                "[pair] Ignoring Optuna label best params: invalid label_natr_multiplier=nan (must be finite number > 0)",
            ),
            (
                {
                    "label_period_candles": 10,
                    "label_natr_multiplier": 1.0,
                    "label_horizon_candles": 0,
                },
                "[pair] Ignoring Optuna label best params: invalid label_horizon_candles=0 (must be int >= 1)",
            ),
            (
                {
                    "label_period_candles": 10,
                    "label_natr_multiplier": 1.0,
                    "label_horizon_candles": True,
                },
                "[pair] Ignoring Optuna label best params: invalid label_horizon_candles=True (must be int >= 1)",
            ),
        ]
        for params, reason in cases:
            with self.subTest(reason=reason):
                self.assertIsNone(
                    Utils._validate_optuna_label_best_params(
                        _label_payload(params=params), "pair", logger
                    )
                )
                self.assertEqual(logger.warnings[-1], reason)
        payload = _label_payload()
        payload["params"]["label_horizon_candles"] = 3
        self.assertEqual(
            Utils._validate_optuna_label_best_params(payload, "pair", logger),
            payload["params"],
        )
        self.assertEqual(
            Utils._validate_optuna_label_best_params(payload, "pair", None),
            payload["params"],
        )

    def test_rejection_without_logger(self) -> None:
        self.assertIsNone(Utils._validate_optuna_label_best_params({}, "pair", None))
        self.assertIsNone(
            Utils._validate_optuna_label_best_params({"schema_version": 1}, "pair", None)
        )

    def test_selection_metadata_drift(self) -> None:
        logger = RecordingLogger()
        self.assertIsNone(
            Utils._validate_optuna_label_best_params(
                _label_payload(),
                "pair",
                logger,
                expected_selection_metadata={"schema_version": 99},
            )
        )
        self.assertIn("selection_metadata drift", logger.warnings[-1])
        self.assertEqual(
            Utils._validate_optuna_label_best_params(
                _label_payload(),
                "pair",
                logger,
                expected_selection_metadata={
                    "schema_version": Utils._OPTUNA_LABEL_SELECTION_SCHEMA_VERSION
                },
            )["label_period_candles"],
            10,
        )


_LABEL_DEFAULTS = {"strategy": 0.5, "weight_cap": 5.0, "epsilon": 1e-6}


def _validate_label_params(params: object, logger: object, context: str) -> dict:
    """Minimal validator used by the label-config helper tests."""
    if not isinstance(params, dict):
        raise ValueError(f"{context}: not a mapping")
    out: dict = {}
    for key, value in params.items():
        if key not in _LABEL_DEFAULTS:
            raise ValueError(f"{context}: unknown key {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{context}: {key} must be a non-negative number")
        out[key] = value
    return out


class TestLabelConfigHelpers(unittest.TestCase):
    def test_invalid_default_falls_back_to_empty(self) -> None:
        logger = RecordingLogger()
        self.assertEqual(
            Utils._label_default_config({"default": "bad"}, "label_weighting", logger), {}
        )
        self.assertEqual(
            logger.warnings[-1],
            "Invalid label_weighting default value 'bad': must be a mapping, using defaults",
        )
        self.assertEqual(
            Utils._label_default_config({"default": {"strategy": 0.5}}, "x", logger),
            {"strategy": 0.5},
        )

    def test_invalid_columns_are_ignored_with_a_warning(self) -> None:
        logger = RecordingLogger()
        self.assertEqual(
            Utils._validated_label_columns(
                "bad", "label_weighting", _validate_label_params, _LABEL_DEFAULTS, logger
            ),
            {},
        )
        self.assertEqual(
            logger.warnings[-1],
            "Invalid label_weighting columns value 'bad': must be a mapping, ignoring",
        )
        self.assertEqual(
            Utils._validated_label_columns(
                {"m": "bad"}, "label_weighting", _validate_label_params, _LABEL_DEFAULTS, logger
            ),
            {},
        )
        self.assertIn("columns['m'] value", logger.warnings[-1])

    def test_known_and_unknown_column_keys(self) -> None:
        logger = RecordingLogger()
        columns = Utils._validated_label_columns(
            {"m": {"strategy": 0.5, "weight_cap": 2.0, "unknown": 1.0}},
            "label_weighting",
            _validate_label_params,
            _LABEL_DEFAULTS,
            logger,
        )
        self.assertEqual(columns, {"m": {"strategy": 0.5, "weight_cap": 2.0}})
        self.assertEqual(
            logger.warnings[-1],
            "Unknown label_weighting.columns['m'] key 'unknown', ignoring",
        )
        self.assertEqual(
            Utils._validated_label_columns(
                {"m": {}}, "label_weighting", _validate_label_params, _LABEL_DEFAULTS, logger
            ),
            {},
        )

    def test_per_label_and_flat_configs(self) -> None:
        logger = RecordingLogger()
        per_label = Utils._get_label_config(
            {"default": {"strategy": 0.5}, "columns": {"m": {"weight_cap": 2.0}}, "extra": 1},
            logger,
            "label_weighting",
            _validate_label_params,
            _LABEL_DEFAULTS,
        )
        self.assertEqual(
            per_label,
            {
                "default": {"strategy": 0.5},
                "columns": {"m": {"weight_cap": 2.0}},
            },
        )
        self.assertIn("uses per-label format", logger.warnings[-1])
        self.assertEqual(
            Utils._get_label_config(
                {"strategy": 0.5},
                logger,
                "label_weighting",
                _validate_label_params,
                _LABEL_DEFAULTS,
            ),
            {"default": {"strategy": 0.5}, "columns": {}},
        )
        self.assertEqual(
            Utils._get_label_config(
                {"default": {"strategy": 0.5}, "columns": {"m": "bad"}},
                logger,
                "label_weighting",
                _validate_label_params,
                _LABEL_DEFAULTS,
            )["columns"],
            {},
        )
        with self.assertRaises(ValueError):
            Utils._get_label_config(
                {"default": {"unknown": 1.0}},
                logger,
                "label_weighting",
                _validate_label_params,
                _LABEL_DEFAULTS,
            )


class TestBestParamsLoadingPaths(unittest.TestCase):
    def test_missing_directory_and_valid_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            self.assertIsNone(Utils.optuna_load_best_params(base, "pair", "label"))
            path = Utils._optuna_best_params_path(base, "pair", "label")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = _label_payload()
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                Utils.optuna_load_best_params(base, "pair", "label"),
                payload["params"],
            )

    def test_load_missing_file_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            base.mkdir(parents=True, exist_ok=True)
            self.assertIsNone(Utils.optuna_load_best_params(base, "pair", "label"))

    def test_read_falls_back_to_legacy_file(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "BTC/USDT", "label")
            legacy = base / "optuna-label-best-params-BTC.json"
            payload = _label_payload()
            legacy.write_text(json.dumps(payload), encoding="utf-8")
            returned, decoded, status = Utils._read_optuna_best_params(
                base, "BTC/USDT", "label", path, ["BTC/USDT"], None
            )
            self.assertEqual(status, "ok")
            self.assertEqual(returned, legacy)
            self.assertEqual(decoded, payload)

    def test_repair_decoded_null_is_marked_for_validation(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "pair", "label")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("null", encoding="utf-8")
            repaired = Utils._repair_optuna_best_params(path, "pair", "label", None)
            self.assertIs(repaired, Utils._OPTUNA_DECODED_NULL)

    def test_repair_decoded_null_reaches_label_validation(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "pair", "label")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{not json", encoding="utf-8")
            logger = RecordingLogger()
            calls = {"count": 0}

            def flaky_load(fp, *args, **kwargs):
                calls["count"] += 1
                if calls["count"] == 1:
                    raise json.JSONDecodeError("bad", "{not json", 0)
                return None

            with mock.patch.object(Utils.json, "load", side_effect=flaky_load):
                result = Utils.optuna_load_best_params(base, "pair", "label", logger)
            self.assertIsNone(result)
            self.assertTrue(any("not a dict" in warning for warning in logger.warnings))

    def test_corrupt_payload_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "pair", "label")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{not json", encoding="utf-8")
            self.assertIsNone(Utils.optuna_load_best_params(base, "pair", "label"))
            self.assertFalse(path.exists())
            quarantined = list(path.parent.glob(f"{path.name}.*"))
            self.assertEqual(len(quarantined), 1)
            self.assertEqual(quarantined[0].read_text(encoding="utf-8"), "{not json")

    def test_decode_error_reraises_when_quarantine_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "pair", "label")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{not json", encoding="utf-8")
            with (
                mock.patch.object(
                    Utils, "_quarantine_corrupt_optuna_best_params", return_value=None
                ),
                self.assertRaises(json.JSONDecodeError),
            ):
                Utils.optuna_load_best_params(base, "pair", "label")

    def test_objective_identity_mismatch_and_match(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "pair", "hp")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"objective_identity": "abc", "params": {"learning_rate": 0.1}}
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                Utils.optuna_load_best_params(
                    base, "pair", "hp", expected_objective_identity="abc"
                ),
                payload["params"],
            )
            self.assertIsNone(
                Utils.optuna_load_best_params(base, "pair", "hp", expected_objective_identity="xyz")
            )
            path.write_text(json.dumps({"params": {}}), encoding="utf-8")
            self.assertIsNone(
                Utils.optuna_load_best_params(base, "pair", "hp", expected_objective_identity="abc")
            )

    def test_read_and_repair_helpers_report_status(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            path = Utils._optuna_best_params_path(base, "pair", "label")
            _, payload, status = Utils._read_optuna_best_params(
                base, "pair", "label", path, None, None
            )
            self.assertEqual(status, "missing")
            self.assertIsNone(payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{bad", encoding="utf-8")
            _, payload, status = Utils._read_optuna_best_params(
                base, "pair", "label", path, None, None
            )
            self.assertEqual(status, "malformed")
            self.assertIsNone(payload)
            self.assertIsNone(Utils._repair_optuna_best_params(path, "pair", "label", None))
            self.assertFalse(path.exists())
            self.assertIsNone(
                Utils._repair_optuna_best_params(base / "absent.json", "pair", "label", None)
            )


class FakeTrial:
    def __init__(self, values=None):
        self.values = values or {}
        self.ranges = {}

    def suggest_categorical(self, name, choices):
        return self.values.get(name, choices[0])

    def suggest_float(self, name, low, high, log=False):
        self.ranges[name] = (low, high)
        return float(self.values.get(name, low))

    def suggest_int(self, name, low, high, log=False):
        self.ranges[name] = (low, high)
        return int(self.values.get(name, low))


class TestLabelWeightAvailabilityHelpers(unittest.TestCase):
    def test_weight_availability_uses_next_pivot_and_terminal_n(self) -> None:
        idx = np.array([0, 2, 3])
        known_at_positions = np.array([1, 5, 2, 9], dtype=np.int64)
        availability = Utils._pivot_weight_availability(idx, known_at_positions, 4)
        self.assertEqual(availability.tolist(), [2, 9, 4])

    def test_leading_stable_release_requires_identity_prefix(self) -> None:
        mask = np.array([True, True, False])
        availability = np.array([2, 7, 1], dtype=np.int64)
        release = Utils._leading_stable_release(mask, np.array([0, 1, 2]), 3, 1, availability)
        self.assertEqual(release, 7)
        self.assertIsNone(
            Utils._leading_stable_release(mask, np.array([1, 0, 2]), 3, 1, availability)
        )
        self.assertIsNone(
            Utils._leading_stable_release(mask, np.array([0, 1, 2]), 2, 1, availability)
        )

    def test_pivot_mask_validation_rejects_bad_shape_and_dtype(self) -> None:
        raw_idx = np.array([0, 1])
        with self.assertRaises(ValueError):
            Utils._validate_pivot_mask(
                np.ones(3, dtype=bool), "imputation_dependency_mask", raw_idx
            )
        with self.assertRaises(ValueError):
            Utils._validate_pivot_mask(np.ones(2), "imputation_dependency_mask", raw_idx)
        self.assertEqual(
            Utils._validate_pivot_mask(None, "imputation_dependency_mask", raw_idx).tolist(),
            [False, False],
        )

    def test_adaptive_band_settings_requires_matching_gaussian_config(self) -> None:
        label_weighting = {
            "strategy": "uniform",
            "fill_method": "gaussian",
            "fill_bandwidth": "knn",
            "fill_sigma_min_candles": 1.0,
            "fill_sigma_candles": 4.0,
        }
        adaptive_knn, uniform_gaussian = Utils._adaptive_band_settings(label_weighting, 3)
        self.assertTrue(adaptive_knn)
        self.assertTrue(uniform_gaussian)
        adaptive_knn, _uniform = Utils._adaptive_band_settings(label_weighting, 0)
        self.assertFalse(adaptive_knn)


class TestWeightAndParameterBranches(unittest.TestCase):
    def test_rolling_pivot_base_widens_availability(self) -> None:
        known = np.array([1, 5, 2, 4, 3], dtype=np.int64)
        self.assertEqual(Utils._rolling_pivot_base(known, 0, 5).tolist(), known.tolist())
        self.assertEqual(Utils._rolling_pivot_base(known, 2, 5).tolist(), [5, 5, 5, 5, 4])

    def test_sanitize_pivot_masks_defaults_to_empty(self) -> None:
        raw_idx = np.array([0, 2])
        dependency, leading = Utils._sanitize_pivot_masks(None, None, raw_idx)
        self.assertEqual(dependency.tolist(), [False, False])
        self.assertEqual(leading.tolist(), [False, False])
        dependency, _leading = Utils._sanitize_pivot_masks([True, False], None, raw_idx)
        self.assertEqual(dependency.tolist(), [True, False])
        with self.assertRaisesRegex(ValueError, "Invalid imputation_leading_stable_mask"):
            Utils._sanitize_pivot_masks(None, np.ones(3, dtype=bool), raw_idx)

    def test_pivot_availability_folds_sigma_dependencies_and_release(self) -> None:
        band = np.array([2, 7, 1], dtype=np.int64)
        weight_avail = np.array([2, 7, 1], dtype=np.int64)
        dependency = np.array([False, True, False])
        no_leading = np.array([False, False, False])
        folded = Utils._pivot_availability_with_dependencies(
            band, weight_avail, dependency, no_leading, None, np.arange(3), 3, -1, 3
        )
        self.assertEqual(folded.tolist(), [2, 3, 1])
        folded = Utils._pivot_availability_with_dependencies(
            band,
            weight_avail,
            dependency,
            no_leading,
            np.array([0, 1, 5]),
            np.arange(3),
            3,
            -1,
            3,
        )
        self.assertEqual(folded.tolist(), [2, 3, 5])
        leading = np.array([True, True, False])
        folded = Utils._pivot_availability_with_dependencies(
            band,
            weight_avail,
            np.zeros(3, dtype=bool),
            leading,
            None,
            np.arange(3),
            3,
            1,
            3,
        )
        self.assertEqual(folded.tolist(), [7, 7, 1])

    def test_gaussian_bands_spread_only_causal_pivots(self) -> None:
        idx = np.array([1, 3], dtype=np.int64)
        avail = np.array([4, 6])
        band = np.array([4, 6])
        none_mask = np.array([False, False])
        base = np.zeros(6, dtype=np.int64)
        Utils._apply_gaussian_bands(base, idx, avail, band, none_mask, none_mask, 1, 6)
        self.assertEqual(base.tolist(), [4, 4, 4, 0, 0, 0])
        base.fill(0)
        Utils._apply_gaussian_bands(
            base, idx, avail, band, np.array([False, True]), none_mask, 1, 6
        )
        self.assertEqual(base.tolist(), [4, 4, 6, 6, 6, 0])
        base.fill(0)
        Utils._apply_gaussian_bands(
            base, idx, avail, band, none_mask, np.array([False, True]), 1, 6
        )
        self.assertEqual(base.tolist(), [4, 4, 4, 0, 0, 0])
        base.fill(0)
        Utils._apply_gaussian_bands(base, idx, avail, band, none_mask, none_mask, 0, 6)
        self.assertEqual(base.tolist(), [0, 0, 0, 0, 0, 0])

    def test_catboost_gpu_parameters_extend_ranges(self) -> None:
        gpu_trial = FakeTrial()
        gpu_params = Utils._catboost_trial_parameters(
            gpu_trial,
            {},
            {"task_type": "GPU", "loss_function": "RMSE", "gpu_vram_gb": 100},
            False,
            1.0,
        )
        cpu_trial = FakeTrial()
        Utils._catboost_trial_parameters(cpu_trial, {}, {}, False, 1.0)
        self.assertEqual(gpu_trial.ranges["depth"], (4, 12))
        self.assertEqual(cpu_trial.ranges["depth"], (4, 10))
        self.assertGreater(gpu_trial.ranges["depth"][1], cpu_trial.ranges["depth"][1])
        self.assertEqual(gpu_trial.ranges["border_count"], (32, 255))
        self.assertEqual(gpu_trial.ranges["max_ctr_complexity"], (1, 6))
        self.assertNotIn("border_count", cpu_trial.ranges)
        self.assertNotIn("max_ctr_complexity", cpu_trial.ranges)
        self.assertEqual(gpu_params["border_count"], 32)
        self.assertEqual(gpu_params["max_ctr_complexity"], 1)
        self.assertIn("bagging_temperature", gpu_params)
        self.assertNotIn("rsm", gpu_params)
        params = Utils._catboost_trial_parameters(
            FakeTrial({"bootstrap_type": "Bernoulli"}),
            {},
            {"task_type": "GPU", "loss_function": "PairLogitPairwise", "gpu_vram_gb": 100},
            True,
            0.5,
        )
        self.assertIn("subsample", params)
        self.assertIn("rsm", params)

    def test_catboost_cpu_sampling_and_pruning(self) -> None:
        params = Utils._catboost_trial_parameters(
            FakeTrial({"bootstrap_type": "Bernoulli"}),
            {},
            {"task_type": "CPU", "loss_function": "RMSE"},
            False,
            1.0,
        )
        self.assertIn("subsample", params)
        self.assertIn("rsm", params)
        self.assertNotIn("border_count", params)
        ordered = FakeTrial({"boosting_type": "Ordered", "grow_policy": "Lossguide"})
        with self.assertRaises(optuna.TrialPruned):
            Utils._catboost_trial_parameters(ordered, {}, {}, False, 1.0)

    def test_histogram_gradient_boosting_suggests_l2_when_nonzero(self) -> None:
        params = Utils._histgradientboosting_trial_parameters(
            FakeTrial({"l2_regularization_zero": False}),
            "HistGradientBoostingRegressor",
            {},
            False,
            1.0,
        )
        self.assertEqual(params["l2_regularization"], 1e-8)
        self.assertGreater(params["l2_regularization"], 0.0)


if __name__ == "__main__":
    unittest.main()
