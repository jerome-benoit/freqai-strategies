"""Shared behavior tests for the FreqAI date_pred dedup patch.

Each project keeps a thin ``test_model_date_pred_dedup_patch.py`` entry point
that injects its production module into ``module`` below.
"""

from unittest import mock

import numpy as np
import pandas as pd
from qa_support import QaTestCase

# Injected by each project's test wrapper before the cases run.
module = None


class DatePredDedupPatchTests(QaTestCase):
    """The drawer patch must dedupe writes, align return values, and stay idempotent."""

    _NAMES = (
        "set_initial_return_values",
        "append_model_predictions",
        "attach_return_values_to_return_dataframe",
        "_repair_historic_predictions",
    )
    _PAIR = "ETH/USDT"

    def _stub_drawer(self, *, sentinels=(), async_names=(), with_repair=True):
        calls = []
        state = {"history": {}, "returns": {}}

        class Drawer:
            def __init__(self):
                self.historic_predictions = state["history"]
                self.model_return_values = state["returns"]

        def _build(name):
            if name in async_names:

                async def async_stub(self, *args, **kwargs):
                    calls.append((name, args))
                    return None

                return async_stub

            def sync_stub(self, *args, **kwargs):
                calls.append((name, args))
                if name == "set_initial_return_values":
                    self.historic_predictions[args[0]] = args[1]
                    return None
                if name == "append_model_predictions":
                    self.historic_predictions[args[0]] = args[1]
                    return None
                if name == "attach_return_values_to_return_dataframe":
                    return f"attached:{args[0]}"
                if name == "_repair_historic_predictions":
                    return args[1].iloc[::-1].reset_index(drop=True)
                return None

            return sync_stub

        for name in self._NAMES:
            if not with_repair and name == "_repair_historic_predictions":
                continue
            method = _build(name)
            if name in sentinels:
                setattr(method, module._DATE_PRED_DEDUP_SENTINEL, True)
            setattr(Drawer, name, method)
        return Drawer, calls, state

    def _install(self, Drawer):
        with mock.patch.object(module, "FreqaiDataDrawer", Drawer):
            module._install_date_pred_dedup_patch()

    def _duplicate_history(self):
        return pd.DataFrame(
            {
                "close_price": [1.0, 2.0, 3.0],
                "do_predict": [1, 1, 1],
                "date_pred": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"], utc=True),
            }
        )

    def test_async_drawer_method_raises_without_install(self):
        Drawer, calls, _state = self._stub_drawer(async_names=("append_model_predictions",))
        before = {name: getattr(Drawer, name) for name in self._NAMES}

        with (
            mock.patch.object(module, "FreqaiDataDrawer", Drawer),
            self.assertRaises(RuntimeError) as raised,
        ):
            module._install_date_pred_dedup_patch()

        self.assertIn("synchronous", str(raised.exception))
        for name, method in before.items():
            self.assertIs(getattr(Drawer, name), method)
        self.assertEqual(calls, [])

    def test_fully_patched_drawer_is_left_untouched(self):
        Drawer, *_ = self._stub_drawer(sentinels=self._NAMES)
        before = {name: getattr(Drawer, name) for name in self._NAMES}

        self._install(Drawer)

        for name, method in before.items():
            self.assertIs(getattr(Drawer, name), method)

    def test_only_unpatched_methods_are_replaced(self):
        Drawer, *_ = self._stub_drawer(sentinels=("attach_return_values_to_return_dataframe",))
        attach = Drawer.attach_return_values_to_return_dataframe

        self._install(Drawer)

        self.assertIs(Drawer.attach_return_values_to_return_dataframe, attach)
        for name in ("set_initial_return_values", "append_model_predictions"):
            with self.subTest(name=name):
                self.assertTrue(
                    getattr(getattr(Drawer, name), module._DATE_PRED_DEDUP_SENTINEL, False),
                    name,
                )
        self.assertTrue(
            getattr(
                Drawer._repair_historic_predictions,
                module._DATE_PRED_DEDUP_SENTINEL,
                False,
            )
        )

    def test_missing_repair_hook_is_not_invented(self):
        Drawer, *_ = self._stub_drawer(with_repair=False)

        self._install(Drawer)

        self.assertFalse(hasattr(Drawer, "_repair_historic_predictions"))
        for name in ("set_initial_return_values", "append_model_predictions"):
            with self.subTest(name=name):
                self.assertTrue(
                    getattr(getattr(Drawer, name), module._DATE_PRED_DEDUP_SENTINEL, False)
                )

    def test_set_initial_dedupe_and_align(self):
        Drawer, calls, state = self._stub_drawer()
        self._install(Drawer)
        drawer = Drawer()
        state["history"][self._PAIR] = self._duplicate_history()
        pred_df = pd.DataFrame(
            {
                "close_price": [1.0, 2.0, 3.0],
                "do_predict": [1, 1, 1],
                "date_pred": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"], utc=True),
            },
            index=pd.Index([9, 8, 7], name="idx"),
        )
        requested = pd.DataFrame(
            {"date": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True)},
            index=pd.RangeIndex(2),
        )

        drawer.set_initial_return_values(self._PAIR, pred_df, requested)

        set_calls = [call for call in calls if call[0] == "set_initial_return_values"]
        self.assertEqual(len(set_calls), 1)
        self.assertEqual(set_calls[0][1][0], self._PAIR)
        self.assertTrue(set_calls[0][1][1].index.equals(pd.RangeIndex(3)))
        self.assertTrue(set_calls[0][1][2].index.equals(pd.RangeIndex(2)))
        history = state["history"][self._PAIR]
        self.assertEqual(len(history), 2)
        self.assertEqual(
            history["date_pred"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-01-01", "2026-01-02"],
        )
        aligned = state["returns"][self._PAIR]
        self.assertTrue(aligned.index.equals(requested.index))
        self.assertEqual(
            aligned["date_pred"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-01-01", "2026-01-02"],
        )

    def test_append_initializes_empty_history_row(self):
        Drawer, calls, state = self._stub_drawer()
        self._install(Drawer)
        drawer = Drawer()
        state["history"][self._PAIR] = pd.DataFrame(
            columns=["close_price", "do_predict", "date_pred"]
        )
        strat_df = pd.DataFrame(
            {"date": pd.to_datetime(["2026-01-02"], utc=True)}, index=pd.RangeIndex(1)
        )
        predictions = pd.DataFrame(
            {
                "close_price": [5.0],
                "do_predict": [1],
                "date_pred": pd.to_datetime(["2026-01-02"], utc=True),
            }
        )

        drawer.append_model_predictions(self._PAIR, predictions, np.array([1]), None, strat_df)

        init_calls = [call for call in calls if call[0] == "set_initial_return_values"]
        self.assertEqual(len(init_calls), 1)
        self.assertEqual(init_calls[0][1][0], self._PAIR)
        self.assertTrue(init_calls[0][1][1].index.equals(pd.RangeIndex(1)))
        self.assertTrue(init_calls[0][1][2].index.equals(pd.RangeIndex(1)))
        append_calls = [call for call in calls if call[0] == "append_model_predictions"]
        self.assertEqual(len(append_calls), 1)
        self.assertEqual(len(state["history"][self._PAIR]), 1)
        self.assertTrue(state["returns"][self._PAIR].index.equals(strat_df.index))

    def test_append_skips_initialization_when_history_exists(self):
        Drawer, calls, state = self._stub_drawer()
        self._install(Drawer)
        drawer = Drawer()
        state["history"][self._PAIR] = self._duplicate_history()
        strat_df = pd.DataFrame(
            {"date": pd.to_datetime(["2026-01-02"], utc=True)}, index=pd.RangeIndex(1)
        )
        predictions = pd.DataFrame(
            {
                "close_price": [5.0],
                "do_predict": [1],
                "date_pred": pd.to_datetime(["2026-01-02"], utc=True),
            }
        )

        drawer.append_model_predictions(self._PAIR, predictions, np.array([1]), None, strat_df)

        self.assertEqual([call for call in calls if call[0] == "set_initial_return_values"], [])
        self.assertEqual(len(state["history"][self._PAIR]), 1)

    def test_attach_dedupe_and_forward_original_result(self):
        Drawer, calls, state = self._stub_drawer()
        self._install(Drawer)
        drawer = Drawer()
        state["history"][self._PAIR] = self._duplicate_history()
        requested = pd.DataFrame(
            {"date": pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True)},
            index=pd.RangeIndex(2),
        )

        result = drawer.attach_return_values_to_return_dataframe(self._PAIR, requested)

        self.assertEqual(result, f"attached:{self._PAIR}")
        attach_calls = [
            call for call in calls if call[0] == "attach_return_values_to_return_dataframe"
        ]
        self.assertEqual(len(attach_calls), 1)
        self.assertIs(attach_calls[0][1][1], requested)
        self.assertEqual(len(state["history"][self._PAIR]), 2)
        self.assertEqual(len(state["returns"][self._PAIR]), 2)

    def test_repair_hook_dedupe_and_passthrough(self):
        Drawer, calls, _state = self._stub_drawer()
        self._install(Drawer)
        drawer = Drawer()
        with_dates = pd.DataFrame(
            {
                "close_price": [1.0, 2.0],
                "do_predict": [1, 1],
                "date_pred": pd.to_datetime(["2026-01-01", "2026-01-01"], utc=True),
            }
        )

        result = drawer._repair_historic_predictions(self._PAIR, with_dates)

        repair_calls = [call for call in calls if call[0] == "_repair_historic_predictions"]
        self.assertEqual(len(repair_calls), 1)
        passed = repair_calls[0][1][1]
        self.assertEqual(len(passed), 1)
        self.assertEqual(repair_calls[0][1][0], self._PAIR)
        self.assertTrue(result.equals(passed.iloc[::-1].reset_index(drop=True)))

        without = pd.DataFrame({"close_price": [1.0], "do_predict": [1]})
        drawer._repair_historic_predictions(self._PAIR, without)

        self.assertIs(calls[-1][1][1], without)
