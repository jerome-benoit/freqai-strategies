"""Trade callbacks, position sizing and throttle contracts; requires the Freqtrade QA image."""

import copy
import datetime
import math
import unittest
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from ccxt import DECIMAL_PLACES, SIGNIFICANT_DIGITS, TICK_SIZE
from freqtrade.enums import RunMode, TradingMode
from freqtrade.exchange import Exchange
from freqtrade.exchange.exchange_utils import amount_to_contract_precision, contracts_to_amount
from freqtrade.freqtradebot import FreqtradeBot
from freqtrade.persistence import Order, Trade
from qa_support import PAIR, QaTestCase, model_config, temporary_directory
from QuickAdapterV3 import QuickAdapterV3
from Utils import EXTREMA_COLUMN


def strategy(*, duration=10, natr=2.0, fraction=0.5, candle_secs=300):
    """A strategy whose sizing collaborators return fixed, stated values."""
    model = object.__new__(QuickAdapterV3)
    model.get_trade_duration_candles = lambda df, trade: duration
    model.get_trade_natr = lambda df, trade, duration_candles: natr
    model.get_label_natr_multiplier_fraction = lambda pair, value, df: value
    model._candle_duration_secs = candle_secs
    model.last_candle_start_secs = {}
    return model


def trade(*, open_rate=100.0, successful_exits=0):
    return type(
        "Trade",
        (),
        {
            "pair": PAIR,
            "open_rate": open_rate,
            "nr_of_successful_exits": successful_exits,
            "open_date_utc": datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        },
    )()


def frame(rows: int = 4) -> pd.DataFrame:
    return pd.DataFrame({"close": np.linspace(100.0, 104.0, rows)})


class StoplossFactorTest(QaTestCase):
    def test_the_factor_matches_its_formula(self):
        for duration in (1, 5, 20, 100):
            with self.subTest(duration=duration):
                expected = 2.75 / (1.2675 + math.atan(0.25 * duration))
                self.assertAlmostEqual(
                    QuickAdapterV3.get_stoploss_factor(duration), expected, places=12
                )

    def test_the_factor_decays_with_duration(self):
        factors = [QuickAdapterV3.get_stoploss_factor(d) for d in (1, 10, 50, 200)]
        self.assertEqual(factors, sorted(factors, reverse=True))

    def test_the_factor_stays_positive_at_extreme_durations(self):
        for duration in (1, 10_000):
            with self.subTest(duration=duration):
                self.assertGreater(QuickAdapterV3.get_stoploss_factor(duration), 0.0)


class TakeProfitFactorTest(QaTestCase):
    def test_the_factor_matches_its_formula(self):
        for duration in (1, 5, 20, 100):
            with self.subTest(duration=duration):
                self.assertAlmostEqual(
                    QuickAdapterV3.get_take_profit_factor(duration),
                    math.log10(9.75 + 0.25 * duration),
                    places=12,
                )

    def test_the_factor_grows_with_duration(self):
        factors = [QuickAdapterV3.get_take_profit_factor(d) for d in (1, 10, 50, 200)]
        self.assertEqual(factors, sorted(factors))


class TradeDurationTest(QaTestCase):
    def test_only_a_positive_finite_duration_is_valid(self):
        for duration, expected in ((1, True), (0.5, True), (0, False), (-1, False), (None, False)):
            with self.subTest(duration=duration):
                self.assertIs(QuickAdapterV3.is_trade_duration_valid(duration), expected)

    def test_a_non_finite_duration_is_invalid(self):
        # is_trade_duration_valid rejects NaN and non-positive values. It does not reject
        # +inf, which is unreachable: get_trade_duration_candles returns an int or None.
        for duration in (np.nan, -np.inf):
            with self.subTest(duration=duration):
                self.assertFalse(QuickAdapterV3.is_trade_duration_valid(duration))

    def test_the_duration_is_the_elapsed_candles_since_entry(self):
        # A bare instance, so the real get_trade_duration_candles runs.
        model = object.__new__(QuickAdapterV3)
        model.timeframe_minutes = 5
        dates = pd.date_range("2026-01-01 00:00", periods=4, freq="5min", tz="UTC")
        model.get_trade_entry_date = lambda trade: dates[0]
        self.assertEqual(
            model.get_trade_duration_candles(pd.DataFrame({"date": dates}), trade()), 3
        )

    def test_a_frame_without_dates_yields_no_duration(self):
        model = object.__new__(QuickAdapterV3)
        model.timeframe_minutes = 5
        model.get_trade_entry_date = lambda trade: datetime.datetime(
            2026, 1, 1, tzinfo=datetime.UTC
        )
        self.assertIsNone(model.get_trade_duration_candles(pd.DataFrame({"close": [1.0]}), trade()))


class DistanceTest(QaTestCase):
    def _stoploss(self, model, **kwargs):
        return model.get_stoploss_distance(
            frame(), trade(**kwargs.pop("trade", {})), 100.0, **kwargs
        )

    def _take_profit(self, model, **kwargs):
        return model.get_take_profit_distance(frame(), trade(**kwargs.pop("trade", {})), **kwargs)

    def test_the_take_profit_distance_uses_the_open_rate_not_the_current_rate(self):
        model = strategy(duration=10, natr=2.0)
        expected = 100.0 * (2.0 / 100.0) * 0.5 * QuickAdapterV3.get_take_profit_factor(10)
        self.assertAlmostEqual(
            model.get_take_profit_distance(frame(), trade(open_rate=100.0), 0.5),
            expected,
            places=10,
        )
        # A different open rate moves the target proportionally, which is what fixing the
        # target to the entry volatility assumption means.
        doubled = model.get_take_profit_distance(frame(), trade(open_rate=200.0), 0.5)
        self.assertAlmostEqual(doubled, 2 * expected, places=10)

    def test_a_successful_exit_narrows_the_stoploss(self):
        model = strategy(duration=10, natr=2.0)
        without = model.get_stoploss_distance(frame(), trade(), 100.0, 0.5)
        with_exit = model.get_stoploss_distance(frame(), trade(successful_exits=9), 100.0, 0.5)
        self.assertLess(with_exit, without)

    def test_both_distances_refuse_a_multiplier_fraction_outside_the_unit_interval(self):
        for fraction in (-0.1, 1.1):
            with self.subTest(fraction=fraction):
                model = strategy()
                price_frame = frame()
                trade_spec = trade()
                with self.assertRaisesRegex(ValueError, "must be in range"):
                    model.get_stoploss_distance(price_frame, trade_spec, 100.0, fraction)
                with self.assertRaisesRegex(ValueError, "must be in range"):
                    model.get_take_profit_distance(price_frame, trade_spec, fraction)

    def test_both_distances_accept_the_closed_unit_interval(self):
        # BOTH helpers. This case only called the stoploss one, so the take-profit path's
        # endpoints were untested: relaxing its valid condition to `0.0 < fraction <= 1.0`,
        # or returning None for a zero fraction before the range check, each left the suite
        # green. The upper endpoint is covered by sibling tests in test_strategy_features;
        # the lower one is only observable here.
        model = strategy()
        for fraction, is_zero in ((0.0, True), (1.0, False)):
            with self.subTest(fraction=fraction):
                stoploss = model.get_stoploss_distance(frame(), trade(), 100.0, fraction)
                self.assertEqual(stoploss == 0.0, is_zero)
                self.assertGreaterEqual(stoploss, 0.0)
                take_profit = model.get_take_profit_distance(frame(), trade(), fraction)
                self.assertIsNotNone(take_profit, "a valid fraction must return a distance")
                self.assertGreaterEqual(take_profit, 0.0)
        # A zero fraction is the endpoint that can silently become an error or None.
        self.assertEqual(model.get_take_profit_distance(frame(), trade(), 0.0), 0.0)

    def test_both_distances_refuse_an_invalid_duration(self):
        model = strategy(duration=0)
        self.assertIsNone(model.get_stoploss_distance(frame(), trade(), 100.0, 0.5))
        self.assertIsNone(model.get_take_profit_distance(frame(), trade(), 0.5))

    def test_both_distances_refuse_a_missing_or_negative_natr(self):
        for natr in (np.nan, -1.0):
            with self.subTest(natr=natr):
                model = strategy(natr=natr)
                self.assertIsNone(model.get_stoploss_distance(frame(), trade(), 100.0, 0.5))
                self.assertIsNone(model.get_take_profit_distance(frame(), trade(), 0.5))

    def test_a_zero_natr_collapses_both_distances(self):
        model = strategy(natr=0.0)
        self.assertEqual(model.get_stoploss_distance(frame(), trade(), 100.0, 0.5), 0.0)
        self.assertEqual(model.get_take_profit_distance(frame(), trade(), 0.5), 0.0)


class RuntimeSizingTest(QaTestCase):
    def setUp(self):
        super().setUp()
        directory = self.enterContext(temporary_directory())
        config = model_config(
            directory,
            runmode=RunMode.BACKTEST,
            trading_mode="futures",
            max_open_trades=4,
            exit_pricing={
                "trade_natr_method": "quantile_interpolation",
                "final_take_profit_retracement_fraction": 0.25,
            },
        )
        self.model = QuickAdapterV3(config)
        self.model.freqai_info = config["freqai"]
        self.model.bot_start()
        self.now = datetime.datetime(2026, 1, 1, 0, 10, tzinfo=datetime.UTC)
        self.frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC"),
                "open": [100.0] * 3,
                "high": [101.0] * 3,
                "low": [99.0] * 3,
                "close": [100.0] * 3,
                "natr_label_period_candles": [1.0, 4.0, 8.0],
                "label_natr_multiplier": [3.0] * 3,
                "do_predict": [1] * 3,
                "DI_catch": [1] * 3,
                EXTREMA_COLUMN: [0.0] * 3,
                "minima_threshold": [-0.5] * 3,
                "maxima_threshold": [0.5] * 3,
            }
        )
        self.model.dp = SimpleNamespace(
            get_analyzed_dataframe=lambda **kwargs: (self.frame, None),
            _exchange=SimpleNamespace(
                get_min_pair_stake_amount=lambda *args: 1.0,
                amount_to_contract_precision=lambda pair, amount: amount,
            ),
        )

    def test_sizing_fixture_requests_backtest_and_futures_explicitly(self):
        self.assertEqual(self.model.config["runmode"], RunMode.BACKTEST)
        self.assertEqual(self.model.config["trading_mode"], "futures")
        self.assertFalse(self.model.is_trade_runmode)
        self.assertTrue(self.model.can_short)

    def position(self, short=False, exit_stage=0):
        position = Trade(
            pair=PAIR,
            open_rate=100.0,
            open_date=self.now - datetime.timedelta(minutes=5),
            is_short=short,
            stake_amount=100.0,
            amount=1.0,
            leverage=2.0,
            exchange="binance",
            fee_open=0.0,
            fee_close=0.0,
            orders=[],
        )
        position.orders = [
            Order(
                ft_order_side=position.exit_side,
                ft_is_open=False,
                status="closed",
                filled=0.1,
                ft_order_tag=f"take_profit_{position.trade_direction}_{stage}",
            )
            for stage in range(exit_stage)
        ]
        return position

    def custom_data(self, position, store=None):
        # Isolate database persistence only; all trade/exit calculations remain native.
        store = {} if store is None else store
        self.enterContext(
            mock.patch.object(
                position,
                "get_custom_data",
                side_effect=lambda key, default=None: store.get(key, default),
            )
        )
        self.enterContext(
            mock.patch.object(
                position,
                "set_custom_data",
                side_effect=lambda key, value: store.update({key: value}),
            )
        )
        return store

    def exit(self, position, rate=100.0):
        return self.model.custom_exit(PAIR, position, self.now, rate, 0.0)

    def entry(self, side="long", rate=100.0, open_trades=()):
        with (
            mock.patch.object(Trade, "get_open_trade_count", return_value=len(open_trades)),
            mock.patch.object(Trade, "get_open_trades", return_value=open_trades),
        ):
            return self.model.confirm_trade_entry(
                PAIR, "limit", 1.0, rate, "GTC", self.now, None, side
            )

    def test_entry_switch_only_bypasses_the_reversal_filter(self):
        for side, passing_rate in (("long", 120.0), ("short", 80.0)):
            with self.subTest(side=side):
                self.assertFalse(self.entry(side))
                self.assertTrue(self.entry(side, passing_rate))
        for lookback in (0, len(self.frame)):
            self.model.reversal_confirmation["lookback_period_candles"] = lookback
            for enabled in (True, False):
                self.model.reversal_confirmation["enabled"] = enabled
                for side, passing_rate in (("long", 120.0), ("short", 80.0)):
                    with self.subTest(lookback=lookback, enabled=enabled, side=side):
                        self.assertIs(self.entry(side), not enabled)
                        self.assertIs(self.entry(side, passing_rate), not enabled or lookback == 0)

    def test_disabled_reversal_preserves_entry_rate_and_data_guards(self):
        self.model.reversal_confirmation["enabled"] = False
        for side in ("long", "short"):
            self.assertTrue(self.entry(side, np.float64(100.0)))
            for rate in (np.nan, np.inf, -np.inf, "100", None, True):
                with self.subTest(side=side, rate=rate):
                    self.assertFalse(self.entry(side, rate))
        self.frame = self.frame.iloc[:0]
        for side in ("long", "short"):
            with self.subTest(side=side):
                self.assertFalse(self.entry(side))

    def test_disabled_reversal_preserves_side_authorization(self):
        self.model.reversal_confirmation["enabled"] = False
        self.assertFalse(self.entry("sideways"))
        self.model.config["trading_mode"] = "spot"
        self.assertFalse(self.entry("short"))
        self.assertTrue(self.entry("long"))

    def test_disabled_reversal_preserves_global_and_per_side_capacity(self):
        self.model.reversal_confirmation["enabled"] = False
        full = [self.position(short) for short in (False, True, False, True)]
        for short, side in ((False, "long"), (True, "short")):
            with self.subTest(side=side):
                self.assertTrue(self.entry(side, open_trades=[self.position(short)]))
                self.assertFalse(self.entry(side, open_trades=full))
                self.assertFalse(
                    self.entry(side, open_trades=[self.position(short), self.position(short)])
                )
                self.assertTrue(
                    self.entry(
                        side, open_trades=[self.position(not short), self.position(not short)]
                    )
                )

    def test_stoploss_distance_uses_current_not_entry_price(self):
        # Entry NATR 4 has mean rank 0.25 in [4, 8], giving interpolated NATR 7.
        # One candle has elapsed since entry; the price has moved from 100 to 120.
        expected = 120.0 * 0.07 * 3.0 * 0.5 * 2.75 / (1.2675 + math.atan(0.25))
        self.assertAlmostEqual(
            self.model.get_stoploss_distance(self.frame, self.position(), 120.0, 0.5),
            expected,
            places=11,
        )

    def test_stoploss_callback_converts_distance_relative_to_current_rate(self):
        fraction = QuickAdapterV3._CUSTOM_STOPLOSS_NATR_MULTIPLIER_FRACTION
        expected = 0.07 * 3.0 * fraction * 2.75 / (1.2675 + math.atan(0.25)) * 2.0
        for short in (False, True):
            with self.subTest(short=short):
                self.assertAlmostEqual(
                    self.model.custom_stoploss(
                        PAIR, self.position(short), self.now, 120.0, 0.2, False
                    ),
                    expected,
                    places=11,
                )

    def test_partial_exit_reduces_stake_after_the_real_target_is_crossed(self):
        for short in (False, True):
            with self.subTest(short=short):
                position = self.position(short)
                target = self.model.get_take_profit_target(self.frame, position, 0)[0]
                # Priced off the resolved target so the ladder remains a free parameter.
                crossed = target + (-1.0 if short else 1.0)
                below = position.open_rate
                store = {}
                # Isolate only database persistence, not target or sizing calculations.
                with (
                    mock.patch.object(
                        position,
                        "get_custom_data",
                        side_effect=lambda key, default=None, store=store: store.get(key, default),
                    ),
                    mock.patch.object(
                        position,
                        "set_custom_data",
                        side_effect=lambda key, value, store=store: store.update({key: value}),
                    ),
                ):
                    before = self.model.adjust_trade_position(
                        position,
                        self.now,
                        crossed,
                        0.2,
                        1.0,
                        1000.0,
                        crossed,
                        below,
                        0.2,
                        0.2,
                    )
                    self.assertIsNone(before)
                    after = self.model.adjust_trade_position(
                        position,
                        self.now,
                        below,
                        0.2,
                        1.0,
                        1000.0,
                        below,
                        crossed,
                        0.2,
                        0.2,
                    )
                    # Four exits release the position in equal shares, so the
                    # first one closes a quarter of the 100 stake.
                    stake_reduction = -25.0
                    direction = "short" if short else "long"
                    self.assertEqual(after, (stake_reduction, f"take_profit_{direction}_0"))

    def _filled_order(self, position, amount, rate, tag=None):
        return Order(
            order_id=str(len(position.orders)),
            ft_pair=PAIR,
            ft_order_side=position.entry_side if tag is None else position.exit_side,
            ft_is_open=False,
            status="closed",
            filled=amount,
            amount=amount,
            price=rate,
            average=rate,
            cost=amount * rate,
            order_date=self.now - datetime.timedelta(minutes=5),
            order_filled_date=self.now,
            ft_order_tag=tag,
        )

    def _filled_position(
        self,
        short=False,
        leverage=2.0,
        amount=2.0,
        open_rate=123.4,
        lot=0.01,
        contract_size=1.0,
        precision_mode=TICK_SIZE,
    ):
        position = Trade(
            pair=PAIR,
            open_rate=open_rate,
            open_date=self.now - datetime.timedelta(minutes=5),
            is_short=short,
            stake_amount=amount * open_rate / leverage,
            amount=amount,
            leverage=leverage,
            exchange="binance",
            fee_open=0.0,
            fee_close=0.0,
            amount_precision=lot,
            precision_mode=precision_mode,
            contract_size=contract_size,
            orders=[],
        )
        position.orders.append(self._filled_order(position, amount, open_rate))
        position.recalc_trade_from_orders()
        self.custom_data(position)
        return position

    def _native_partial_exit(self, position, rate, min_cost=1.0, min_amount=None):
        # Only market data, wallet availability and order submission are isolated.
        exchange = SimpleNamespace(
            markets={
                PAIR: {
                    "contractSize": position.contract_size,
                    "limits": {
                        "cost": {"min": min_cost, "max": None},
                        "amount": {"min": min_amount, "max": None},
                    },
                }
            },
            _config={},
            trading_mode=TradingMode.FUTURES,
            _get_max_notional_from_tiers=lambda pair, leverage: None,
            get_rates=lambda *args: (rate, rate),
            amount_to_contract_precision=lambda pair, amount: amount_to_contract_precision(
                amount, position.amount_precision, position.precision_mode, position.contract_size
            ),
        )
        for name in (
            "get_contract_size",
            "_contracts_to_amount",
            "_get_stake_amount_limit",
            "_get_stake_amount_considering_leverage",
            "get_min_pair_stake_amount",
            "get_max_pair_stake_amount",
        ):
            setattr(exchange, name, MethodType(getattr(Exchange, name), exchange))
        # Entry minimums additionally need these on freqtrade 2026.12+.
        for name in ("_get_min_order_cost", "get_precision_amount"):
            method = getattr(Exchange, name, None)
            if method is not None:
                setattr(exchange, name, MethodType(method, exchange))
        self.model.dp._exchange = exchange
        bot = object.__new__(FreqtradeBot)
        bot.strategy = self.model
        bot.exchange = exchange
        bot.wallets = SimpleNamespace(get_available_stake_amount=lambda: 1000.0)
        fills = []

        def fill(trade, price, *, sub_trade_amt, exit_tag, **kwargs):
            fills.append(sub_trade_amt)
            trade.orders.append(self._filled_order(trade, sub_trade_amt, price, exit_tag))
            trade.recalc_trade_from_orders()

        bot.execute_trade_exit = fill
        bot.check_and_call_adjust_trade_position(position)
        return fills

    def test_native_fills_preserve_non_idempotent_contract_quantities(self):
        for precision_mode, precision in (
            (TICK_SIZE, 1),
            (DECIMAL_PLACES, 0),
            (SIGNIFICANT_DIGITS, 2),
        ):
            for short in (False, True):
                with self.subTest(precision_mode=precision_mode, short=short):
                    position = self._filled_position(
                        short=short,
                        amount=contracts_to_amount(110, 1 / 3),
                        open_rate=100.0,
                        lot=precision,
                        contract_size=1 / 3,
                        precision_mode=precision_mode,
                    )
                    target = self.model.get_take_profit_target(self.frame, position, 0)[0]
                    rate = target * (0.9 if short else 1.1)
                    self.assertEqual(
                        self._native_partial_exit(position, rate, min_cost=None, min_amount=1),
                        [8.999999999999998],
                    )
                    self.assertEqual(position.amount, 27.666666666666664)
                    self.assertAlmostEqual(position.stake_amount, 1383.3333333333333)
                    self.assertEqual(position.open_rate, 100.0)

    def test_native_roundtrip_adjusts_up_and_down_to_preserve_the_selected_lot(self):
        cases = (
            (
                "up",
                {"amount": 2.0, "open_rate": 123.4, "lot": 0.01},
                0.5,
                1.5,
                61.7,
            ),
            (
                "down",
                {
                    "amount": contracts_to_amount(0.38, 1 / 3),
                    "open_rate": 100.0,
                    "lot": 7,
                    "contract_size": 1 / 3,
                    "precision_mode": DECIMAL_PLACES,
                },
                0.03166663333333333,
                0.09500003333333332,
                3.166667777777777,
            ),
        )
        for direction, inputs, filled_amount, remaining_amount, remaining_stake in cases:
            for short in (False, True):
                with self.subTest(direction=direction, short=short):
                    position = self._filled_position(short=short, leverage=3.0, **inputs)
                    target = self.model.get_take_profit_target(self.frame, position, 0)[0]
                    rate = target * (0.9 if short else 1.1)
                    self.assertEqual(
                        self._native_partial_exit(position, rate, min_cost=None, min_amount=1e-7),
                        [filled_amount],
                    )
                    self.assertEqual(position.amount, remaining_amount)
                    self.assertAlmostEqual(position.stake_amount, remaining_stake)
                    self.assertEqual(position.open_rate, inputs["open_rate"])

    def test_native_minimum_clamp_preserves_a_representable_fractional_contract(self):
        original_model = self.model
        self.addCleanup(setattr, self, "model", original_model)
        with mock.patch.object(QuickAdapterV3, "exit_stages", {0: "lime", 1: "yellow"}):
            self.model = QuickAdapterV3(original_model.config)
            self.model.freqai_info = original_model.config["freqai"]
            self.model.bot_start()
            self.model.dp = original_model.dp
            for short in (False, True):
                with self.subTest(short=short):
                    position = self._filled_position(
                        short=short,
                        leverage=1.0,
                        amount=2.01e-18,
                        open_rate=1e18,
                        lot=1,
                        contract_size=3e-20,
                    )
                    rate, min_cost = (1e17, 3.126e18) if short else (1e19, 3.126e20)
                    self.assertEqual(
                        self._native_partial_exit(position, rate, min_cost=min_cost), [9.9e-19]
                    )
                    self.assertEqual(position.amount, 1.02e-18)
                    self.assertEqual(position.stake_amount, 1.02)

    def test_native_unrepresentable_selected_lots_request_the_full_quantity(self):
        cases = (
            (
                "native-quantity-grid",
                2,
                {"amount": 2e-18, "open_rate": 1e18, "lot": 1, "contract_size": 1e-20},
                1e19,
                9.329e20,
            ),
            (
                "callback-float-grid",
                8,
                {
                    "amount": 61063600.9973608,
                    "open_rate": 0.000736753283349331,
                    "lot": 9,
                    "precision_mode": DECIMAL_PLACES,
                },
                None,
                0.0,
            ),
        )
        original_model = self.model
        self.addCleanup(setattr, self, "model", original_model)
        for name, stage_count, inputs, rate, min_cost in cases:
            with (
                self.subTest(name=name),
                mock.patch.object(
                    QuickAdapterV3, "exit_stages", dict.fromkeys(range(stage_count), "lime")
                ),
            ):
                self.model = QuickAdapterV3(original_model.config)
                self.model.freqai_info = original_model.config["freqai"]
                self.model.bot_start()
                self.model.dp = original_model.dp
                position = self._filled_position(leverage=1.0, **inputs)
                if rate is None:
                    rate = self.model.get_take_profit_target(self.frame, position, 0)[0] * 1.1
                self.assertEqual(
                    self._native_partial_exit(position, rate, min_cost=min_cost),
                    [inputs["amount"]],
                )

    def test_native_fills_release_equal_lots_and_leave_one_share_for_the_final_exit(self):
        original_model = self.model
        self.addCleanup(setattr, self, "model", original_model)
        for stage_count in (2, 3, 4, 5):
            with mock.patch.object(
                QuickAdapterV3, "exit_stages", dict.fromkeys(range(stage_count), "lime")
            ):
                self.model = QuickAdapterV3(original_model.config)
                self.model.freqai_info = original_model.config["freqai"]
                self.model.bot_start()
                self.model.dp = original_model.dp
                for leverage in (1.0, 2.0, 5.0):
                    for short in (False, True):
                        with self.subTest(stage_count=stage_count, leverage=leverage, short=short):
                            position = self._filled_position(
                                short, leverage, amount=0.5 * stage_count
                            )
                            initial_stake = position.stake_amount
                            for stage in range(stage_count - 1):
                                target = self.model.get_take_profit_target(
                                    self.frame, position, stage
                                )[0]
                                rate = target + (-1.0 if short else 1.0)
                                before = position.stake_amount
                                self.assertEqual(self._native_partial_exit(position, rate), [0.5])
                                self.assertAlmostEqual(
                                    before - position.stake_amount, initial_stake / stage_count
                                )
                            self.assertEqual(position.amount, 0.5)
                            self.assertAlmostEqual(
                                position.stake_amount, initial_stake / stage_count
                            )
                            self.assertEqual(self._native_partial_exit(position, rate), [])

    def test_native_minimum_does_not_turn_a_representable_share_into_a_full_close(self):
        for leverage in (1.0, 2.0, 5.0):
            with self.subTest(leverage=leverage):
                position = self._filled_position(leverage=leverage)
                self.assertEqual(self._native_partial_exit(position, 135.74), [0.5])
                # 64 with the native 5% reserve needs 67.2 quote; 0.50 meets it, 0.49 does not.
                self.assertEqual(self._native_partial_exit(position, 135.74, min_cost=64.0), [0.5])
                self.assertEqual(position.amount, 1.0)

    def test_native_minimum_can_still_clamp_a_share_to_preserve_the_remainder(self):
        position = self._filled_position()
        for _ in range(2):
            self.assertEqual(self._native_partial_exit(position, 135.74), [0.5])
        self.assertEqual(self._native_partial_exit(position, 150.0, min_cost=73.1 / 1.05), [0.49])
        exchange = self.model.dp._exchange
        exit_min = exchange.get_min_pair_stake_amount(PAIR, 150.0, 0.0, position.leverage)
        remaining_min = exchange.get_min_pair_stake_amount(
            PAIR, 150.0, self.model.stoploss, position.leverage
        ) * (1.0 + QuickAdapterV3._PARTIAL_EXIT_MIN_STAKE_MARGIN)
        self.assertGreaterEqual(0.49 * 150.0, exit_min * position.leverage)
        self.assertGreaterEqual(position.amount * 150.0, remaining_min * position.leverage)

    def test_native_stake_conversion_keeps_a_lot_with_a_sub_decimal_quantum_stake(self):
        position = self._filled_position(leverage=10.0, amount=0.02, open_rate=1e-16, lot=0.001)
        self.assertEqual(self._native_partial_exit(position, 1.0, min_cost=0.0), [0.005])
        self.assertEqual(position.amount, 0.015)

    def test_native_quantity_ceiling_preserves_a_representable_fractional_contract(self):
        with mock.patch.object(QuickAdapterV3, "exit_stages", {0: "lime", 1: "yellow"}):
            position = self._filled_position(
                leverage=1.0, amount=2.7e-18, open_rate=1e18, lot=1, contract_size=3e-19
            )
            self.assertEqual(self._native_partial_exit(position, 1e19, min_cost=0.0), [9e-19])
            self.assertEqual(position.amount, 1.8e-18)

    def test_expired_models_exit_before_order_stage_and_date_guards(self):
        self.frame.loc[self.frame.index[-1], "date"] = pd.NaT
        self.frame["do_predict"] = 2
        self.frame["DI_catch"] = 0
        for short in (False, True):
            with self.subTest(short=short):
                position = self.position(short)
                position.orders.append(
                    Order(
                        ft_order_side=position.exit_side, ft_is_open=True, status="open", filled=0.0
                    )
                )
                store = self.custom_data(position, {"n_outliers": 17})
                self.assertEqual(self.exit(position), "model_expired")
                self.assertEqual(store, {"n_outliers": 17})

    def test_outliers_count_once_per_valid_candle(self):
        position = self.position()
        store = self.custom_data(position, {"last_outlier_date": "not-a-date"})
        self.frame["DI_catch"] = 0
        self.assertIsNone(self.exit(position))
        self.assertIsNone(self.exit(position))
        self.assertEqual(store["n_outliers"], 1)
        self.assertEqual(store["last_outlier_date"], self.now.isoformat())
        self.now += datetime.timedelta(minutes=5)
        self.frame.loc[self.frame.index[-1], "date"] = self.now
        self.assertIsNone(self.exit(position))
        self.assertEqual(store["n_outliers"], 2)
        self.assertEqual(store["last_outlier_date"], self.now.isoformat())
        self.frame.loc[self.frame.index[-1], "date"] = pd.NaT
        self.assertIsNone(self.exit(position))
        self.assertEqual(store["n_outliers"], 2)

    def test_reversal_exits_require_strict_scores_and_real_price_confirmation(self):
        self.model.reversal_confirmation.update(
            {
                "lookback_period_candles": 0,
                "decay_fraction": 1.0,
                "min_natr_multiplier_fraction": 0.5,
                "max_natr_multiplier_fraction": 0.5,
            }
        )
        for short, boundary, score, rate, tag in (
            (False, 0.5, 0.6, 80.0, "maxima_detected_long"),
            (True, -0.5, -0.6, 120.0, "minima_detected_short"),
        ):
            for enabled in (True, False):
                self.model.reversal_confirmation["enabled"] = enabled
                with self.subTest(short=short, enabled=enabled):
                    position = self.position(short)
                    self.custom_data(position)
                    self.frame[EXTREMA_COLUMN] = boundary
                    self.assertIsNone(self.exit(position, rate))
                    self.frame[EXTREMA_COLUMN] = score
                    self.assertIsNone(self.exit(position, 100.0))
                    for prediction, inlier in ((0, 1), (1, 0)):
                        self.frame["do_predict"] = prediction
                        self.frame["DI_catch"] = inlier
                        self.assertIsNone(self.exit(position, rate))
                    self.frame["do_predict"] = 1
                    self.frame["DI_catch"] = 1
                    self.assertEqual(self.exit(position, rate), tag)

    def test_final_exit_guards_preserve_unarmed_state(self):
        original = self.frame.copy()
        for guard in ("empty", "open_order", "partial_stage", "invalid_date"):
            with self.subTest(guard=guard):
                self.frame = original.copy()
                position = self.position(exit_stage=0 if guard == "partial_stage" else 3)
                store = self.custom_data(position)
                if guard == "empty":
                    self.frame = self.frame.iloc[:0]
                elif guard == "open_order":
                    position.orders.append(
                        Order(
                            ft_order_side=position.exit_side,
                            ft_is_open=True,
                            status="open",
                            filled=0.0,
                        )
                    )
                elif guard == "invalid_date":
                    self.frame.loc[self.frame.index[-1], "date"] = pd.NaT
                self.assertIsNone(self.exit(position, 150.0))
                self.assertEqual(store, {})

    def test_final_exit_trails_survive_restart_and_confirm_on_a_later_candle(self):
        key = QuickAdapterV3._FINAL_TAKE_PROFIT_STATE_KEY
        for short, target, arm, best, retrace, tag in (
            (False, 121.0, 130.0, 135.0, 110.0, "take_profit_long_final"),
            (True, 79.0, 70.0, 65.0, 90.0, "take_profit_short_final"),
        ):
            with self.subTest(short=short):
                self.now = datetime.datetime(2026, 1, 1, 0, 10, tzinfo=datetime.UTC)
                self.frame.loc[self.frame.index[-1], "date"] = self.now
                position = self.position(short, exit_stage=3)
                store = self.custom_data(position)
                # Entry NATR rank gives 7%; final fraction 1 and one-candle factor 1.
                np.testing.assert_allclose(
                    self.model.get_take_profit_target(self.frame, position, 3),
                    (target, 21.0),
                    rtol=1e-12,
                    atol=0.0,
                )
                self.assertIsNone(self.exit(position, 100.0))
                self.assertNotIn(key, store)
                self.assertEqual(store["history"]["take_profit_price"], [(3, target)])
                self.assertIsNone(self.exit(position, arm))
                self.assertEqual(store[key]["best_rate"], arm)
                self.assertAlmostEqual(store[key]["retracement_distance"], 5.25, places=12)
                self.now += datetime.timedelta(minutes=5)
                self.frame.loc[self.frame.index[-1], "date"] = self.now
                self.assertIsNone(self.exit(position, best))
                self.assertEqual(store[key]["best_rate"], best)
                provider = self.model.dp
                config = copy.deepcopy(self.model.config)
                self.model = QuickAdapterV3(config)
                self.model.freqai_info = config["freqai"]
                self.model.bot_start()
                self.model.dp = provider
                position = self.position(short, exit_stage=3)
                self.custom_data(position, store)
                self.assertIsNone(self.exit(position, retrace))
                self.assertEqual(store[key]["best_rate"], best)
                self.now += datetime.timedelta(minutes=5)
                self.frame.loc[self.frame.index[-1], "date"] = self.now
                self.assertEqual(self.exit(position, retrace), tag)

    def test_invalid_final_exit_state_is_cleared_then_rearmed(self):
        key = QuickAdapterV3._FINAL_TAKE_PROFIT_STATE_KEY
        position = self.position(exit_stage=3)
        store = self.custom_data(position, {key: {"best_rate": "corrupt"}})
        self.assertIsNone(self.exit(position, 100.0))
        self.assertIsNone(store[key])
        self.assertIsNone(self.exit(position, 130.0))
        self.assertEqual(store[key]["best_rate"], 130.0)
        self.assertAlmostEqual(store[key]["retracement_distance"], 5.25, places=12)

    def test_an_unmeasurable_final_trail_does_not_arm_or_exit(self):
        position = self.position(short=True, exit_stage=3)
        store = self.custom_data(position)
        # Target 79 is crossed, but a zero current rate cannot seed a positive trail.
        self.assertIsNone(self.exit(position, 0.0))
        self.assertNotIn(QuickAdapterV3._FINAL_TAKE_PROFIT_STATE_KEY, store)
        self.assertEqual(store["history"]["take_profit_price"], [(3, 79.0)])

    def test_a_missing_final_take_profit_target_leaves_state_unarmed(self):
        position = self.position(exit_stage=3)
        store = self.custom_data(position)
        self.frame["natr_label_period_candles"] = np.nan
        self.assertIsNone(self.exit(position, 150.0))
        self.assertEqual(store, {})


class ThrottleCallbackTest(QaTestCase):
    def test_a_non_callable_is_refused(self):
        model = strategy()
        with self.assertRaisesRegex(ValueError, "must be callable"):
            model.throttle_callback(PAIR, datetime.datetime.now(datetime.UTC), "not callable")

    def test_the_callback_fires_once_per_candle(self):
        model = strategy(candle_secs=300)
        fired = []
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)
        for minute in (0, 1, 4):
            model.throttle_callback(
                PAIR, start + datetime.timedelta(minutes=minute), lambda: fired.append(1)
            )
        self.assertEqual(len(fired), 1)

    def test_the_callback_fires_again_on_the_next_candle(self):
        model = strategy(candle_secs=300)
        fired = []
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)
        for minute in (0, 4, 5):
            model.throttle_callback(
                PAIR, start + datetime.timedelta(minutes=minute), lambda: fired.append(1)
            )
        self.assertEqual(len(fired), 2)

    def test_a_failing_callback_does_not_stop_the_next_candle(self):
        model = strategy(candle_secs=300)
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)

        def boom():
            raise RuntimeError("boom")

        model.throttle_callback(PAIR, start, boom)
        with self.assertLogs("QuickAdapterV3", level="ERROR"):
            model.throttle_callback(PAIR, start + datetime.timedelta(minutes=5), boom)
        self.assertEqual(len(model.last_candle_start_secs), 1)

    def test_the_throttle_key_is_the_bytecode_not_the_callable_identity(self):
        # get_callable_sha256 hashes __code__.co_code, so two functions with the same body
        # are one callback as far as the throttle is concerned, whatever their names.
        model = strategy(candle_secs=300)
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)
        fired = []

        def first():
            fired.append("first")

        def second():
            fired.append("second")

        self.assertIsNot(first, second)
        model.throttle_callback(PAIR, start, first)
        model.throttle_callback(PAIR, start, second)
        self.assertEqual(fired, ["first"])
        self.assertEqual(len(model.last_candle_start_secs), 1)

    def test_callables_with_different_bodies_get_distinct_keys(self):
        model = strategy(candle_secs=300)
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)
        fired = []

        def first():
            fired.append(1)
            return None

        def second():
            fired.append(2)
            return None

        model.throttle_callback(PAIR, start, first)
        model.throttle_callback(PAIR, start, second)
        self.assertEqual(fired, [1, 2])
        self.assertEqual(len(model.last_candle_start_secs), 2)

    def test_stale_keys_are_evicted_beyond_ten_candles(self):
        # Two callbacks are required: a single call can only ever produce one key, and the
        # eviction loop compares the triggering key — whose timestamp it just wrote —
        # against the rest of the dict, so with one key there is nothing to evict.
        #
        # They must differ by a SMALL-INT constant, not a string. get_callable_sha256
        # hashes co_code, which carries opcodes and opargs only and never the constant
        # VALUES: in CPython 3.14 a string constant is loaded through a constant-index
        # oparg, so `return "stale"` and `return "fresh"` compile to byte-identical
        # bytecode and share a key, while 3.14 inlines small ints into the oparg and
        # `append(1)` differs from `append(2)`.
        model = strategy(candle_secs=300)
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)
        fired = []

        def stale():
            fired.append(1)

        def fresh():
            fired.append(2)

        model.throttle_callback(PAIR, start, stale)
        stale_key = next(iter(model.last_candle_start_secs))
        self.assertEqual(fired, [1])

        model.throttle_callback(PAIR, start, fresh)
        self.assertEqual(fired, [1, 2])
        self.assertEqual(len(model.last_candle_start_secs), 2)

        # Eleven candles on: the budget is ten * candle_duration_secs = 50 minutes at
        # 300-second candles, and 55 clears it. The key just written is fresh.
        later = start + datetime.timedelta(minutes=11 * 5)
        model.throttle_callback(PAIR, later, fresh)
        self.assertEqual(fired, [1, 2, 2])
        self.assertEqual(len(model.last_candle_start_secs), 1)
        self.assertNotIn(
            stale_key,
            model.last_candle_start_secs,
            "the stale callback's key survived eviction",
        )

    def test_pairs_are_throttled_independently(self):
        model = strategy(candle_secs=300)
        start = datetime.datetime(2026, 1, 1, 12, 0, tzinfo=datetime.UTC)

        def callback():
            return None

        model.throttle_callback("BTC/USDT", start, callback)
        model.throttle_callback("ETH/USDT", start, callback)
        self.assertEqual(len(model.last_candle_start_secs), 2)


if __name__ == "__main__":
    unittest.main()
