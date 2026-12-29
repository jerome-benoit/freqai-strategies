"""Direct unit tests for the extracted zigzag scan helpers; requires the Freqtrade QA image."""

import logging
import math
import unittest

import numpy as np
import pandas as pd
from qa_support import QaTestCase
from Utils import (
    TrendDirection,
    _minmax_scale,
    _pivot_span,
    _zigzag,
    _ZigzagScan,
)


def make_scan(
    *,
    n=12,
    period=5,
    volumes=None,
    closes_log=None,
    thresholds=None,
    natr_values=None,
):
    """Small deterministic scan used to exercise helper guards."""
    if closes_log is None:
        closes_log = np.log(np.linspace(100.0, 110.0, n))
    return _ZigzagScan(
        n=n,
        natr_period=period,
        thresholds=np.full(n, 0.02) if thresholds is None else thresholds,
        closes_log=closes_log,
        highs_log=closes_log + 0.01,
        lows_log=closes_log - 0.01,
        volumes=np.ones(n) if volumes is None else volumes,
        natr_values=np.full(n, 0.02) if natr_values is None else natr_values,
        natr_warmup_end_pos=0,
        known_at_positions=np.full(n, n, dtype=np.int64),
    )


class PivotSpanTests(QaTestCase):
    """A pivot window is only valid inside the frame."""

    def test_pivot_span_rejects_out_of_range_positions(self):
        self.assertIsNone(_pivot_span(-1, 5, 10))
        self.assertIsNone(_pivot_span(5, -1, 10))
        self.assertIsNone(_pivot_span(5, 10, 10))

    def test_pivot_span_orders_and_closes_the_window(self):
        self.assertEqual(_pivot_span(7, 2, 10), (2, 8))
        self.assertEqual(_pivot_span(2, 7, 10), (2, 8))


class MinMaxScaleTests(QaTestCase):
    """Normalization must not invent values."""

    def test_empty_list_is_returned_as_is(self):
        self.assertEqual(_minmax_scale([]), [])

    def test_all_nan_list_is_the_same_object(self):
        values = [float("nan"), float("nan")]
        self.assertIs(_minmax_scale(values), values)

    def test_constant_range_collapses_to_half(self):
        self.assertEqual(_minmax_scale([5.0, 5.0, 5.0]), [0.5, 0.5, 0.5])

    def test_finite_values_scale_to_unit_range(self):
        np.testing.assert_allclose(_minmax_scale([0.0, 5.0, 10.0]), [0.0, 0.5, 1.0])

    def test_nan_values_stay_nan(self):
        scaled = _minmax_scale([float("nan"), 5.0, 15.0])
        self.assertTrue(np.isnan(scaled[0]))
        self.assertAlmostEqual(scaled[1], 0.0)
        self.assertAlmostEqual(scaled[2], 1.0)


class PivotMetricTests(QaTestCase):
    """Amplitude, ratio and speed guards keep NaNs for unusable pivots."""

    def test_duration_rejects_out_of_range_positions(self):
        scan = make_scan(n=10)
        self.assertTrue(np.isnan(scan._pivot_duration(previous_pos=-1, current_pos=5)))
        self.assertTrue(np.isnan(scan._pivot_duration(previous_pos=5, current_pos=10)))
        self.assertEqual(scan._pivot_duration(previous_pos=2, current_pos=5), 3.0)

    def test_metrics_reject_out_of_range_positions(self):
        scan = make_scan(n=10)
        amplitude, ratio, speed = scan._pivot_metrics(
            previous_pos=5,
            previous_value_log=4.0,
            current_pos=10,
            current_value_log=5.0,
        )
        self.assertTrue(np.isnan(amplitude))
        self.assertTrue(np.isnan(ratio))
        self.assertTrue(np.isnan(speed))

    def test_metrics_reject_non_finite_pivot_values(self):
        scan = make_scan(n=10)
        amplitude, ratio, speed = scan._pivot_metrics(
            previous_pos=2,
            previous_value_log=float("nan"),
            current_pos=5,
            current_value_log=5.0,
        )
        self.assertTrue(np.isnan(amplitude))
        self.assertTrue(np.isnan(ratio))
        self.assertTrue(np.isnan(speed))

    def test_metrics_compute_amplitude_ratio_and_speed(self):
        scan = make_scan(n=10, thresholds=np.full(10, 0.01))
        amplitude, ratio, speed = scan._pivot_metrics(
            previous_pos=2,
            previous_value_log=4.0,
            current_pos=5,
            current_value_log=5.0,
        )
        self.assertAlmostEqual(amplitude, 1.0)
        self.assertAlmostEqual(ratio, 1.0 / math.log1p(0.01))
        self.assertAlmostEqual(speed, 1.0 / 3.0)


class PivotVolumeRateTests(QaTestCase):
    """Volume rate needs a non-empty duration and a positive median volume."""

    def test_zero_duration_is_nan(self):
        scan = make_scan(n=10)
        self.assertTrue(np.isnan(scan._pivot_volume_rate(previous_pos=5, current_pos=5)))

    def test_out_of_range_position_is_nan(self):
        scan = make_scan(n=10)
        self.assertTrue(np.isnan(scan._pivot_volume_rate(previous_pos=-1, current_pos=5)))

    def test_zero_and_negative_volumes_are_nan(self):
        zero = make_scan(n=10, volumes=np.zeros(10))
        self.assertTrue(np.isnan(zero._pivot_volume_rate(previous_pos=2, current_pos=5)))

        negative = make_scan(n=10, volumes=-np.ones(10))
        self.assertTrue(np.isnan(negative._pivot_volume_rate(previous_pos=2, current_pos=5)))

    def test_uniform_volume_rates_to_one(self):
        scan = make_scan(n=10, volumes=np.full(10, 4.0))
        self.assertAlmostEqual(scan._pivot_volume_rate(previous_pos=2, current_pos=5), 1.0)


class PivotEfficiencyTests(QaTestCase):
    """Efficiency ratios need a real path and a real net move."""

    def test_efficiency_guards(self):
        scan = make_scan(n=10)
        self.assertTrue(np.isnan(scan._pivot_efficiency_ratio(previous_pos=-1, current_pos=5)))
        self.assertTrue(np.isnan(scan._pivot_efficiency_ratio(previous_pos=2, current_pos=2)))

        flat = make_scan(n=10, closes_log=np.full(10, 5.0))
        self.assertTrue(np.isnan(flat._pivot_efficiency_ratio(previous_pos=2, current_pos=5)))

    def test_efficiency_of_a_trend_is_one(self):
        scan = make_scan(n=10)
        self.assertAlmostEqual(scan._pivot_efficiency_ratio(previous_pos=2, current_pos=5), 1.0)

    def test_volume_weighted_efficiency_guards(self):
        scan = make_scan(n=10)
        self.assertTrue(
            np.isnan(scan._pivot_volume_weighted_efficiency_ratio(previous_pos=-1, current_pos=5))
        )
        self.assertTrue(
            np.isnan(scan._pivot_volume_weighted_efficiency_ratio(previous_pos=2, current_pos=2))
        )

        zero = make_scan(n=10, volumes=np.zeros(10))
        self.assertTrue(
            np.isnan(zero._pivot_volume_weighted_efficiency_ratio(previous_pos=2, current_pos=5))
        )

        flat = make_scan(n=10, closes_log=np.full(10, 5.0))
        self.assertTrue(
            np.isnan(flat._pivot_volume_weighted_efficiency_ratio(previous_pos=2, current_pos=5))
        )

    def test_volume_weighted_efficiency_of_a_trend_is_one(self):
        scan = make_scan(n=10)
        self.assertAlmostEqual(
            scan._pivot_volume_weighted_efficiency_ratio(previous_pos=2, current_pos=5),
            1.0,
        )


class SlopeAndQuantileTests(QaTestCase):
    """Slope confirmation and volatility interpolation stay causal and cached."""

    def test_slope_ok_rejects_non_forward_steps(self):
        scan = make_scan(n=10)
        self.assertFalse(
            scan._slope_ok(
                pos=3,
                candidate_pivot_pos=3,
                direction=TrendDirection.UP,
                min_slope=0.0,
            )
        )
        self.assertFalse(
            scan._slope_ok(
                pos=2,
                candidate_pivot_pos=3,
                direction=TrendDirection.UP,
                min_slope=0.0,
            )
        )

    def test_slope_ok_honours_direction(self):
        scan = make_scan(n=10)
        self.assertTrue(
            scan._slope_ok(
                pos=6,
                candidate_pivot_pos=3,
                direction=TrendDirection.UP,
                min_slope=0.0,
            )
        )
        self.assertFalse(
            scan._slope_ok(
                pos=6,
                candidate_pivot_pos=3,
                direction=TrendDirection.NEUTRAL,
                min_slope=0.0,
            )
        )

        falling = make_scan(n=10, closes_log=np.log(np.linspace(110.0, 100.0, 10)))
        self.assertTrue(
            falling._slope_ok(
                pos=6,
                candidate_pivot_pos=3,
                direction=TrendDirection.DOWN,
                min_slope=0.0,
            )
        )
        self.assertFalse(
            falling._slope_ok(
                pos=6,
                candidate_pivot_pos=3,
                direction=TrendDirection.UP,
                min_slope=0.0,
            )
        )

    def test_slope_ok_is_cached(self):
        scan = make_scan(n=10)
        first = scan._slope_ok(
            pos=6,
            candidate_pivot_pos=3,
            direction=TrendDirection.UP,
            min_slope=0.0,
        )
        scan.closes_log[6] = -1.0
        second = scan._slope_ok(
            pos=6,
            candidate_pivot_pos=3,
            direction=TrendDirection.UP,
            min_slope=0.0,
        )
        self.assertEqual(first, second)

    def test_slopes_ok_threshold_interpolates_volatility(self):
        scan = make_scan(n=10, period=5)
        self.assertEqual(scan._slopes_ok_threshold(3), 0.85)

        low = make_scan(n=10, period=5, natr_values=np.zeros(10))
        low._volatility_quantile_cache[3] = 0.0
        self.assertEqual(low._slopes_ok_threshold(3), 0.95)

        high = make_scan(n=10, period=5, natr_values=np.zeros(10))
        high._volatility_quantile_cache[3] = 1.0
        self.assertEqual(high._slopes_ok_threshold(3), 0.75)

    def test_volatility_quantile_is_cached(self):
        scan = make_scan(n=10, period=5)
        first = scan._volatility_quantile(6)
        scan.natr_values[6] = 99.0
        self.assertEqual(scan._volatility_quantile(6), first)

    def test_volatility_quantile_at_frame_edge_is_nan(self):
        scan = make_scan(n=5, period=1)
        self.assertTrue(np.isnan(scan._volatility_quantile(5)))

    def test_slopes_ok_threshold_nan_quantile_uses_midpoint(self):
        scan = make_scan(n=10, period=5)
        scan._volatility_quantile_cache[3] = float("nan")
        self.assertEqual(scan._slopes_ok_threshold(3), 0.85)

    def test_metrics_reject_infinite_amplitude(self):
        scan = make_scan(n=10)
        amplitude, ratio, speed = scan._pivot_metrics(
            previous_pos=2,
            previous_value_log=4.0,
            current_pos=5,
            current_value_log=float("inf"),
        )
        self.assertTrue(np.isnan(amplitude))
        self.assertTrue(np.isnan(ratio))
        self.assertTrue(np.isnan(speed))

    def test_efficiency_rejects_non_finite_paths(self):
        scan = make_scan(n=10)
        scan.closes_log[3:6] = np.nan
        self.assertTrue(np.isnan(scan._pivot_efficiency_ratio(previous_pos=2, current_pos=5)))

    def test_volume_weighted_efficiency_rejects_non_finite_paths(self):
        scan = make_scan(n=10)
        scan.closes_log[2:6] = np.array([0.0, 1e308, -1e308, 0.0])
        self.assertTrue(
            np.isnan(scan._pivot_volume_weighted_efficiency_ratio(previous_pos=2, current_pos=5))
        )

    def test_add_pivot_ignores_replayed_position(self):
        scan = make_scan(n=10)
        scan._add_pivot(5, 4.0, TrendDirection.UP, 6, 6)
        scan._add_pivot(5, 4.0, TrendDirection.UP, 7, 7)

        self.assertEqual(scan.indices, [5])
        self.assertEqual(scan.last_resolved_pos, 7)
        self.assertEqual(scan.latest_confirmation_pos, 7)


class ZigzagLoggingTests(QaTestCase):
    """Invalid OHLC rows are reported once per scan."""

    def test_invalid_price_rows_are_logged(self):
        frame = pd.DataFrame(
            {
                "open": [100.0, 101.0, 102.0],
                "high": [101.0, 102.0, 103.0],
                "low": [99.0, 100.0, 101.0],
                "close": [0.0, 101.0, 102.0],
                "volume": [1.0, 1.0, 1.0],
            }
        )

        with self.assertLogs("zigzag.test", level="DEBUG") as captured:
            _zigzag(
                frame, natr_period=2, natr_multiplier=1.0, logger=logging.getLogger("zigzag.test")
            )

        invalid = [
            record
            for record in captured.records
            if "non-finite or non-positive OHLC" in record.getMessage()
        ]
        self.assertEqual(len(invalid), 1)
        self.assertEqual(invalid[0].levelname, "DEBUG")


if __name__ == "__main__":
    unittest.main()
