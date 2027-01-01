"""Regression tests for the decomposed k-NN pivot availability computation.

The expected arrays were cross-checked against the pre-decomposition
implementation over 1200 randomized inputs, so they pin behavior instead of
restating the helper formulas.
"""

import unittest

import numpy as np
import Utils
from qa_support import QaTestCase


class TestLargestRadiusBelowCap(QaTestCase):
    def test_strict_and_non_strict_boundaries(self) -> None:
        self.assertEqual(Utils._largest_radius_below_cap(0.5, 10.0, 100, strict=True), 19)
        self.assertEqual(Utils._largest_radius_below_cap(0.5, 10.0, 100, strict=False), 20)

    def test_frame_length_caps_the_radius(self) -> None:
        self.assertEqual(Utils._largest_radius_below_cap(0.5, 100.0, 10, strict=True), 9)


class TestPivotRadiusWindow(QaTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.positions = np.array([0, 5, 20, 40], dtype=np.int64)

    def test_capped_sigma_uses_the_strict_radius(self) -> None:
        window = Utils._pivot_radius_window(1.0, 10.0, 0.0, 10.0, self.positions, 5, 10.0, 50)
        self.assertEqual(window.within_radius, 9)
        self.assertEqual(window.closer_radius, 9)
        self.assertEqual((window.closer_left, window.closer_right), (0, 2))
        self.assertEqual(window.future_closer_end, 14)
        self.assertEqual(window.future_within_end, 14)

    def test_floored_sigma_uses_the_non_strict_radius(self) -> None:
        window = Utils._pivot_radius_window(1.0, 0.0, 0.0, 10.0, self.positions, 5, 0.0, 50)
        self.assertEqual(window.within_radius, 0)
        self.assertEqual(window.closer_radius, 0)
        self.assertEqual((window.within_left, window.within_right), (1, 2))
        self.assertEqual(window.future_closer_end, 5)
        self.assertEqual(window.future_within_end, 5)

    def test_intermediate_sigma_keeps_the_kth_distance(self) -> None:
        window = Utils._pivot_radius_window(1.0, 5.0, 0.0, 10.0, self.positions, 5, 10.0, 50)
        self.assertEqual(window.within_radius, 10)
        self.assertEqual(window.closer_radius, 9)
        self.assertEqual(window.future_closer_end, 14)
        self.assertEqual(window.future_within_end, 15)


class TestAvailabilityGoldenCases(QaTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.pivots = np.array([0, 2, 16, 19, 27, 28, 30], dtype=np.int64)
        self.known = np.arange(36, dtype=np.int64)

    def check(self, neighbors, alpha, sigma_min, sigma_max, expected) -> None:
        actual = Utils._compute_knn_pivot_sigma_availability(
            self.pivots,
            self.known,
            neighbors,
            alpha,
            sigma_min,
            sigma_max,
            36,
        )
        self.assertEqual(actual.tolist(), expected)

    def test_intermediate_sigma_regime(self) -> None:
        self.check(1, 0.5, 0.0, 10.0, [2, 16, 19, 27, 28, 28, 30])

    def test_floored_sigma_regime(self) -> None:
        self.check(1, 0.5, 5.0, 10.0, [2, 2, 19, 19, 27, 28, 30])

    def test_capped_sigma_regime(self) -> None:
        self.check(1, 0.5, 0.0, 1.0, [0, 16, 19, 27, 28, 28, 30])

    def test_three_neighbors(self) -> None:
        self.check(3, 0.5, 0.0, 10.0, [19, 19, 28, 28, 30, 30, 30])

    def test_no_pivots_returns_empty(self) -> None:
        actual = Utils._compute_knn_pivot_sigma_availability(
            np.array([], dtype=np.int64),
            self.known,
            1,
            0.5,
            0.0,
            10.0,
            36,
        )
        self.assertEqual(actual.tolist(), [])


if __name__ == "__main__":
    unittest.main()
