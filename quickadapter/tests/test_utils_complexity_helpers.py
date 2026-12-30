"""Unit tests for the pure helpers extracted during the complexity sweep.

Each test pins one guard, boundary, or regime so the extracted helpers stay
covered without leaning on the higher-level integration paths.
"""

import functools
import math
import unittest

import numpy as np
import optuna
import Utils


class RecordingLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.debugs: list[str] = []

    def warning(self, template: str, *args: object) -> None:
        self.warnings.append(template % args if args else template)

    def debug(self, template: str, *args: object) -> None:
        self.debugs.append(template % args if args else template)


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


def _record_suggested_parameters(
    trial: optuna.trial.Trial,
    regressor: str,
    sink: list[dict],
    best_parameters: dict,
    space_reduction: bool,
) -> int:
    """Suggest one trial's parameters and store the resulting mapping."""
    sink.append(
        Utils.get_optuna_study_model_parameters(
            trial,
            regressor,
            best_parameters,
            {},
            space_reduction=space_reduction,
            space_fraction=0.5,
        )
    )
    return len(sink[-1])


class TestOptunaStudyParameters(unittest.TestCase):
    def test_every_regressor_suggests_a_parameter_set(self) -> None:
        for regressor in Utils.REGRESSORS:
            with self.subTest(regressor=regressor):
                study = optuna.create_study()
                captured: list[dict] = []
                study.optimize(
                    functools.partial(
                        _record_suggested_parameters,
                        regressor=regressor,
                        sink=captured,
                        best_parameters={},
                        space_reduction=False,
                    ),
                    n_trials=1,
                )
                self.assertGreater(len(captured[0]), 0)

    def test_space_reduction_uses_the_best_parameters(self) -> None:
        study = optuna.create_study()
        captured: list[dict] = []
        study.optimize(
            functools.partial(
                _record_suggested_parameters,
                regressor="xgboost",
                sink=captured,
                best_parameters={"n_estimators": 120, "learning_rate": 0.02, "max_depth": 4},
                space_reduction=True,
            ),
            n_trials=1,
        )
        self.assertGreater(len(captured[0]), 5)
        self.assertIn("n_estimators", captured[0])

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


if __name__ == "__main__":
    unittest.main()
