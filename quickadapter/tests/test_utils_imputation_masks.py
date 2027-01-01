"""Unit tests for the extracted imputation-mask helpers.

They pin the causal release rules (leading non-finite runs, combined
components, empty selections) independently of the higher-level backtest
paths that usually reach them.
"""

import unittest

import numpy as np
import Utils
from qa_support import QaTestCase

NAN = float("nan")
COEFFICIENTS = {"m1": 1.0, "m2": -1.0}


def _masks(
    strategy: str,
    metrics: dict,
    n_indices: int = 3,
    coefficients: dict | None = None,
):
    """Compute masks with an explicit, valid weighting configuration."""
    weighting = {
        **Utils.DEFAULTS_LABEL_WEIGHTING,
        "strategy": strategy,
        "metric_coefficients": COEFFICIENTS if coefficients is None else coefficients,
    }
    return Utils.compute_label_weight_imputation_dependency_mask(n_indices, metrics, weighting)


def _combined_metrics(**overrides: list[float]) -> dict[str, list[float]]:
    """Two components, both non-finite on the leading pivot."""
    metrics = {key: [1.0, NAN, 3.0] for key in COEFFICIENTS}
    metrics.update(overrides)
    return metrics


class TestSingleMetricImputationMasks(QaTestCase):
    def test_empty_and_invalid_metric_shapes(self) -> None:
        empty = _masks("zscore", {"zscore": []})
        np.testing.assert_array_equal(empty.dependency_mask, np.zeros(3, dtype=bool))
        np.testing.assert_array_equal(empty.leading_stable_mask, np.zeros(3, dtype=bool))
        self.assertEqual(empty.stable_release_index, -1)
        with self.assertRaisesRegex(ValueError, "Invalid metric 'zscore' shape"):
            _masks("zscore", {"zscore": [1.0, 2.0]}, n_indices=3)

    def test_leading_non_finite_run_is_released(self) -> None:
        masks = _masks("zscore", {"zscore": [NAN, NAN, 3.0]})
        np.testing.assert_array_equal(masks.dependency_mask, np.array([True, True, False]))
        np.testing.assert_array_equal(masks.leading_stable_mask, np.array([True, True, False]))
        self.assertEqual(masks.stable_release_index, 2)

    def test_interior_and_terminal_non_finite_pivots_stay_deferred(self) -> None:
        interior = _masks("zscore", {"zscore": [1.0, NAN, 3.0]})
        np.testing.assert_array_equal(interior.dependency_mask, np.array([False, True, False]))
        np.testing.assert_array_equal(interior.leading_stable_mask, np.zeros(3, dtype=bool))
        self.assertEqual(interior.stable_release_index, -1)
        terminal = _masks("zscore", {"zscore": [1.0, 2.0, NAN]})
        np.testing.assert_array_equal(terminal.dependency_mask, np.array([False, False, True]))
        np.testing.assert_array_equal(terminal.leading_stable_mask, np.zeros(3, dtype=bool))
        self.assertEqual(terminal.stable_release_index, -1)

    def test_all_finite_and_all_non_finite_metrics(self) -> None:
        finite = _masks("zscore", {"zscore": [1.0, 2.0, 3.0]})
        np.testing.assert_array_equal(finite.dependency_mask, np.zeros(3, dtype=bool))
        self.assertEqual(finite.stable_release_index, -1)
        missing = _masks("zscore", {"zscore": [NAN, NAN, NAN]})
        np.testing.assert_array_equal(missing.dependency_mask, np.ones(3, dtype=bool))
        np.testing.assert_array_equal(missing.leading_stable_mask, np.zeros(3, dtype=bool))
        self.assertEqual(missing.stable_release_index, -1)

    def test_dispatches_and_validates_strategies(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be called"):
            _masks("none", {"zscore": [1.0, 2.0, 3.0]})
        uniform = _masks("uniform", {"zscore": [1.0, 2.0, 3.0]})
        np.testing.assert_array_equal(uniform.dependency_mask, np.zeros(3, dtype=bool))
        self.assertEqual(uniform.stable_release_index, -1)
        with self.assertRaises(ValueError):
            _masks("bogus", {"zscore": [1.0, 2.0, 3.0]})
        single = _masks("zscore", {"zscore": [NAN, NAN, 3.0]})
        self.assertEqual(single.stable_release_index, 2)


class TestCombinedImputationMasks(QaTestCase):
    def test_leading_non_finite_components_release_together(self) -> None:
        masks = _masks("combined", _combined_metrics(m1=[NAN, NAN, 3.0], m2=[NAN, NAN, 3.0]))
        np.testing.assert_array_equal(masks.dependency_mask, np.array([True, True, False]))
        np.testing.assert_array_equal(masks.leading_stable_mask, np.array([True, True, False]))
        self.assertEqual(masks.stable_release_index, 2)

    def test_earlier_component_finite_pivot_blocks_the_release(self) -> None:
        masks = _masks("combined", _combined_metrics())
        np.testing.assert_array_equal(masks.dependency_mask, np.array([False, True, False]))
        np.testing.assert_array_equal(masks.leading_stable_mask, np.zeros(3, dtype=bool))
        self.assertEqual(masks.stable_release_index, -1)

    def test_all_non_finite_component_blocks_the_release(self) -> None:
        masks = _masks("combined", _combined_metrics(m1=[NAN, NAN, NAN]))
        self.assertEqual(masks.stable_release_index, -1)
        np.testing.assert_array_equal(masks.leading_stable_mask, np.zeros(3, dtype=bool))

    def test_short_leading_run_does_not_release(self) -> None:
        masks = _masks("combined", _combined_metrics(m1=[NAN, 2.0, 3.0]))
        self.assertEqual(masks.stable_release_index, -1)
        np.testing.assert_array_equal(masks.leading_stable_mask, np.zeros(3, dtype=bool))

    def test_zero_and_empty_combined_selections(self) -> None:
        masks = _masks("combined", {"unrelated": [1.0, 2.0, 3.0]})
        np.testing.assert_array_equal(masks.dependency_mask, np.zeros(3, dtype=bool))
        self.assertEqual(masks.stable_release_index, -1)
        zero = _masks("combined", {key: [0.0, 0.0, 0.0] for key in COEFFICIENTS})
        np.testing.assert_array_equal(zero.dependency_mask, np.zeros(3, dtype=bool))
        np.testing.assert_array_equal(zero.leading_stable_mask, np.zeros(3, dtype=bool))
        self.assertEqual(zero.stable_release_index, -1)

    def test_combined_aggregate_drives_dependency(self) -> None:
        masks = _masks("combined", _combined_metrics(m1=[1.0, 2.0, 3.0]))
        np.testing.assert_array_equal(masks.dependency_mask, np.array([False, True, False]))
        self.assertEqual(masks.stable_release_index, -1)


class TestMaskHelperObjects(QaTestCase):
    def test_empty_masks_use_independent_arrays(self) -> None:
        masks = Utils._empty_imputation_masks(2)
        np.testing.assert_array_equal(masks.dependency_mask, np.zeros(2, dtype=bool))
        np.testing.assert_array_equal(masks.leading_stable_mask, np.zeros(2, dtype=bool))
        self.assertFalse(np.shares_memory(masks.dependency_mask, masks.leading_stable_mask))
        self.assertEqual(masks.stable_release_index, -1)


if __name__ == "__main__":
    unittest.main()
