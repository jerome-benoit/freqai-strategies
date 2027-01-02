"""Edge-case tests for take-profit history and final take-profit state helpers."""

import math
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import mock

import pandas as pd
from qa_support import QaTestCase
from QuickAdapterV3 import EXTREMA_COLUMN, QuickAdapterV3

FROZEN = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)


class FakeTrade:
    def __init__(self, custom=None):
        self.custom = dict(custom or {})

    def get_custom_data(self, key, default=None):
        return self.custom.get(key, default)

    def set_custom_data(self, key, value):
        self.custom[key] = value


def trade_model():
    model = object.__new__(QuickAdapterV3)
    model._max_take_profit_history_size = 3
    return model


def normalised_state(**overrides):
    state = {
        "version": 3,
        "exit_stage": 2,
        "trade_direction": "long",
        "best_rate": 110.0,
        "retracement_distance": 0.5,
        "boundary_candle_date": "2026-12-30T04:00:00+00:00",
        "last_candle_date": "2026-12-30T08:00:00+00:00",
        "trigger_candle_date": "2026-12-30T08:00:00+00:00",
        "timeframe": "4h",
    }
    state.update(overrides)
    return state


class TestTakeProfitHistoryEdges(QaTestCase):
    def test_non_dict_history_is_replaced(self):
        trade = FakeTrade({"history": "not-a-dict"})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 2)
        self.assertEqual(trade.custom["history"], {"take_profit_price": [(2, 100.0)]})

    def test_non_list_price_history_is_replaced(self):
        trade = FakeTrade({"history": {"take_profit_price": "not-a-list"}})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 2)
        self.assertEqual(trade.custom["history"], {"take_profit_price": [(2, 100.0)]})

    def test_float_previous_entry_uses_stage_minus_one(self):
        trade = FakeTrade({"history": {"take_profit_price": [100.0]}})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 2)
        self.assertEqual(trade.custom["history"]["take_profit_price"], [100.0, (2, 100.0)])

    def test_non_finite_float_previous_entry_is_ignored(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                trade = FakeTrade({"history": {"take_profit_price": [value]}})
                QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 2)
                self.assertEqual(trade.custom["history"]["take_profit_price"], [value, (2, 100.0)])

    def test_invalid_previous_entries_are_ignored(self):
        for entry in (
            (True, 100.0),
            (2.0, 100.0),
            (2, True),
            (2, "not-a-number"),
            (2, float("nan")),
            (2, float("inf")),
            (2, 0.0),
            (2, -1.0),
        ):
            with self.subTest(entry=entry):
                valid = (1, 90.0)
                trade = FakeTrade({"history": {"take_profit_price": [valid, entry]}})
                QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 2)
                # The malformed last entry is rejected as the previous entry, so the
                # new stage/price pair is appended after the untouched history.
                self.assertEqual(
                    trade.custom["history"]["take_profit_price"], [valid, entry, (2, 100.0)]
                )

    def test_history_is_truncated_to_configured_size(self):
        trade = FakeTrade({"history": {"take_profit_price": [(2, 100.0), (2, 101.0), (2, 102.0)]}})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 103.0, 2)
        self.assertEqual(
            trade.custom["history"]["take_profit_price"],
            [(2, 101.0), (2, 102.0), (2, 103.0)],
        )

    def test_same_stage_and_price_is_not_appended_twice(self):
        trade = FakeTrade({"history": {"take_profit_price": [(2, 100.0), (2, 100.0)]}})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 2)
        self.assertEqual(
            trade.custom["history"]["take_profit_price"],
            [(2, 100.0), (2, 100.0)],
        )

    def test_other_stage_allows_same_price_again(self):
        trade = FakeTrade({"history": {"take_profit_price": [(2, 100.0)]}})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.0, 3)
        self.assertEqual(trade.custom["history"]["take_profit_price"], [(2, 100.0), (3, 100.0)])

    def test_string_price_is_accepted_when_finite(self):
        trade = FakeTrade({"history": {"take_profit_price": [(2, "100.5")]}})
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, 100.5, 2)
        self.assertEqual(trade.custom["history"]["take_profit_price"], [(2, "100.5")])

    def test_non_finite_requested_price_is_recorded(self):
        trade = FakeTrade()
        QuickAdapterV3.safe_append_trade_take_profit_price(trade_model(), trade, float("nan"), 2)
        recorded = trade.custom["history"]["take_profit_price"]
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][0], 2)
        self.assertTrue(math.isnan(recorded[0][1]))


class TestFinalTakeProfitStateEdges(QaTestCase):
    def normalise(self, state, **kwargs):
        params = {
            "exit_stage": 2,
            "trade_direction": "long",
            "open_rate": 100.0,
            "timeframe": "4h",
            "minimum_candle_date": FROZEN - timedelta(hours=8),
            "current_candle_date": FROZEN,
        }
        params.update(kwargs)
        with mock.patch.object(QuickAdapterV3, "_frozen_utcnow", FROZEN, create=True):
            return QuickAdapterV3._normalize_final_take_profit_state(state, **params)

    def test_missing_last_candle_date_is_rejected(self):
        state, changed = self.normalise(state_base(last_candle_date=None))
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_missing_boundary_candle_date_is_rejected(self):
        state, changed = self.normalise(state_base(boundary_candle_date=None))
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_unparseable_trigger_date_is_rejected(self):
        state, changed = self.normalise(state_base(trigger_candle_date="not-a-date"))
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_absent_trigger_date_is_accepted(self):
        state, changed = self.normalise(state_base(trigger_candle_date=None))
        self.assertIsNotNone(state)
        self.assertFalse(changed)
        self.assertIsNone(state["trigger_candle_date"])

    def test_version_one_uses_last_candle_as_boundary(self):
        state, changed = self.normalise(
            state_base(
                version=1,
                boundary_candle_date="not-a-date",
                trigger_candle_date=None,
            )
        )
        self.assertIsNotNone(state)
        self.assertTrue(changed)
        self.assertEqual(state["version"], QuickAdapterV3._FINAL_TAKE_PROFIT_STATE_VERSION)
        self.assertEqual(state["boundary_candle_date"], "2026-12-30T08:00:00+00:00")

    def test_stale_last_candle_date_is_rejected(self):
        state, changed = self.normalise(state_base(last_candle_date="2027-01-01T00:00:00+00:00"))
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_boundary_before_minimum_is_rejected(self):
        state, changed = self.normalise(
            state_base(boundary_candle_date="2026-12-29T04:00:00+00:00")
        )
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_trigger_before_last_candle_is_rejected(self):
        state, changed = self.normalise(state_base(trigger_candle_date="2026-12-30T04:00:00+00:00"))
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_misaligned_trigger_date_is_rejected(self):
        state, changed = self.normalise(state_base(trigger_candle_date="2026-12-30T05:30:00+00:00"))
        self.assertIsNone(state)
        self.assertTrue(changed)

    def test_invalid_numeric_state_fields_are_rejected(self):
        for field, value in (
            ("best_rate", float("nan")),
            ("best_rate", 0.0),
            ("best_rate", "110"),
            ("retracement_distance", 0.0),
            ("retracement_distance", float("inf")),
            ("timeframe", "1h"),
        ):
            with self.subTest(field=field, value=value):
                state, changed = self.normalise(state_base(**{field: value}))
                self.assertIsNone(state)
                self.assertTrue(changed)

    def test_short_state_uses_direction_specific_comparison(self):
        state, changed = self.normalise(
            state_base(trade_direction="short", best_rate=90.0), trade_direction="short"
        )
        self.assertIsNotNone(state)
        self.assertFalse(changed)
        self.assertEqual(state["trade_direction"], "short")
        self.assertEqual(state["best_rate"], 90.0)
        self.assertEqual(state["exit_stage"], 2)
        self.assertEqual(state["boundary_candle_date"], "2026-12-30T04:00:00+00:00")


def state_base(**overrides):
    return normalised_state(**overrides)


class OpenTrade:
    """Trade whose open orders force the exit pipeline to stop."""

    has_open_orders = True
    trade_direction = "long"
    open_rate = 100.0
    id = 1

    def get_custom_data(self, key, default=None):
        return default

    def set_custom_data(self, key, value):
        pass


class TestExitStageShortCircuit(QaTestCase):
    def test_open_orders_stop_before_exit_stage_lookup(self):
        frame = pd.DataFrame(
            {
                "date": [FROZEN],
                "do_predict": [0],
                "DI_catch": [1],
                EXTREMA_COLUMN: [0.0],
                "minima_threshold": [-0.5],
                "maxima_threshold": [0.5],
            }
        )
        model = object.__new__(QuickAdapterV3)
        model.timeframe = "4h"
        model.config = {"timeframe": "4h"}
        model.dp = SimpleNamespace(get_analyzed_dataframe=lambda pair, timeframe: (frame, None))

        def unexpected_stage_lookup(trade):
            raise AssertionError("exit stage must not be read while orders are open")

        with mock.patch.object(QuickAdapterV3, "get_trade_exit_stage", unexpected_stage_lookup):
            result = model.custom_exit(
                "BTC/USDT", OpenTrade(), FROZEN + timedelta(hours=1), 100.0, 0.0
            )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
