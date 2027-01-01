"""Regression tests for the annotation lines built by QuickAdapterV3.plot_annotations."""

import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import pandas as pd
import QuickAdapterV3 as strategy_module
from qa_support import QaTestCase
from QuickAdapterV3 import QuickAdapterV3

PAIR = "BTC/USDT"
START = datetime(2026, 12, 30, 0, 0, tzinfo=timezone.utc)
END = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
STATE_KEY = QuickAdapterV3._FINAL_TAKE_PROFIT_STATE_KEY


class FakeTrade:
    def __init__(self, *, open_date=None, state=None, direction="long", open_rate=100.0):
        self.open_date_utc = START if open_date is None else open_date
        self.trade_direction = direction
        self.open_rate = open_rate
        self._state = state

    def get_custom_data(self, key, default=None):
        if key == STATE_KEY:
            return self._state
        return default

    def set_custom_data(self, key, value):
        if key == STATE_KEY:
            self._state = value


def final_state():
    return {
        "version": QuickAdapterV3._FINAL_TAKE_PROFIT_STATE_VERSION,
        "exit_stage": QuickAdapterV3.final_exit_stage(),
        "trade_direction": "long",
        "best_rate": 110.0,
        "retracement_distance": 0.5,
        "boundary_candle_date": "2026-12-30T04:00:00+00:00",
        "last_candle_date": "2026-12-30T08:00:00+00:00",
        "trigger_candle_date": "2026-12-30T08:00:00+00:00",
        "timeframe": "4h",
    }


def strategy():
    model = object.__new__(QuickAdapterV3)
    model.timeframe = "4h"
    model.get_trade_annotation_line_start_date = lambda dataframe, trade: START
    model.get_trade_entry_date = lambda trade: START
    model.get_take_profit_target = lambda dataframe, trade, stage: (100.0 + stage, 1.0)
    return model


def plot(model, trades, dataframe=None):
    with (
        mock.patch.object(strategy_module.Trade, "get_trades_proxy", return_value=trades),
        mock.patch.object(QuickAdapterV3, "get_trade_exit_stage", return_value=0),
    ):
        return model.plot_annotations(
            PAIR,
            START,
            END,
            pd.DataFrame({"date": [END], "close": [100.0]}) if dataframe is None else dataframe,
        )


class TestPlotAnnotations(QaTestCase):
    def test_partial_take_profit_lines_are_built(self):
        annotations = plot(strategy(), [FakeTrade(state=None)])
        by_label = {annotation["label"]: annotation for annotation in annotations}
        self.assertIn("Partial Take-Profit Stage 1", by_label)
        self.assertIn("Partial Take-Profit Stage 2", by_label)
        line = by_label["Partial Take-Profit Stage 1"]
        self.assertEqual(line["type"], "line")
        self.assertEqual(line["y_start"], 101.0)
        self.assertEqual(line["y_end"], 101.0)
        self.assertEqual(line["start"], START)
        self.assertEqual(line["end"], END)
        self.assertEqual(line["color"], QuickAdapterV3.exit_stages[1])
        self.assertEqual(line["z_level"], 11)

    def test_final_take_profit_trail_line_is_built(self):
        annotations = plot(strategy(), [FakeTrade(state=final_state())])
        by_label = {annotation["label"]: annotation for annotation in annotations}
        self.assertIn("Final Take-Profit Trail (current)", by_label)
        self.assertNotIn("Final Take-Profit Arming Target", by_label)
        trail = by_label["Final Take-Profit Trail (current)"]
        expected_boundary = QuickAdapterV3._final_take_profit_boundary(final_state())
        self.assertEqual(trail["y_start"], expected_boundary)
        self.assertEqual(trail["y_end"], expected_boundary)
        self.assertEqual(trail["z_level"], 10 + QuickAdapterV3.final_exit_stage())

    def test_final_take_profit_arming_target_is_built(self):
        annotations = plot(strategy(), [FakeTrade(state=None)])
        by_label = {annotation["label"]: annotation for annotation in annotations}
        self.assertIn("Final Take-Profit Arming Target", by_label)
        self.assertEqual(
            by_label["Final Take-Profit Arming Target"]["y_start"],
            100.0 + QuickAdapterV3.final_exit_stage(),
        )

    def test_open_trade_after_end_date_is_skipped(self):
        annotations = plot(strategy(), [FakeTrade(open_date=END + timedelta(hours=1))])
        self.assertEqual(annotations, [])

    def test_empty_dataframe_yields_no_trail(self):
        armed = FakeTrade(state=final_state())
        with_trail = plot(strategy(), [armed])
        self.assertIn("Final Take-Profit Trail (current)", {a["label"] for a in with_trail})
        empty = pd.DataFrame({"date": [], "close": []})
        annotations = plot(strategy(), [armed], empty)
        self.assertNotIn("Final Take-Profit Trail (current)", {a["label"] for a in annotations})


if __name__ == "__main__":
    unittest.main()
