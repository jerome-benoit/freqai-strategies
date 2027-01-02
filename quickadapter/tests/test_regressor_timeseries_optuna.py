"""Edge-case tests for the chronological split and Optuna optimisation helpers."""

import logging
import unittest
from typing import ClassVar
from unittest import mock

import numpy as np
import optuna
import pandas as pd
from qa_support import QaTestCase

import quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 as MODULE
from quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 import (
    QuickAdapterRegressorV3,
)

LABEL_METHOD = QuickAdapterRegressorV3.LABEL_METHOD_DEFAULT


class SplitRecordingLogger(logging.Logger):
    def __init__(self, name):
        super().__init__(name, level=logging.DEBUG)
        self.records = []

    def _log(self, level, msg, *args, **kwargs):
        try:
            message = msg % args if args else str(msg)
        except (TypeError, ValueError):
            message = str(msg)
        record = self.makeRecord(self.name, level, "x", 0, message, (), None, None)
        self.records.append(
            {
                "level": record.levelno,
                "func": record.funcName,
                "msg": message,
                "exc_info": kwargs.get("exc_info"),
            }
        )
        super()._log(level, msg, *args, **kwargs)


class FakeKitchen:
    def __init__(self, pair="BTC/USDT"):
        self.pair = pair

    def build_data_dictionary(self, *frames, **kwargs):
        return {f"slot{index}": value for index, value in enumerate(frames)}


def weights(rows, with_label=True):
    return MODULE.SampleWeightInputs(
        base=np.ones(rows),
        label=np.full(rows, 0.5) if with_label else None,
        label_weighting_config={
            "strategy": "label",
            "support_policy": "fallback",
            "min_pivot_equivalent_count": 1,
            "min_positive_label_weight_fraction": 0.1,
            "min_effective_sample_size": 2,
        },
    )


def split_model(
    *,
    causal=False,
    shuffle=False,
    shuffle_after_split=False,
    reverse=False,
    n_splits=3,
    gap=None,
    max_train_size=None,
    test_size=None,
    period_candles=2,
    label_horizon=2,
    random_state=None,
):
    model = object.__new__(QuickAdapterRegressorV3)
    model._causal_mode = causal
    model.ft_params = {
        "shuffle_after_split": shuffle_after_split,
        "reverse_train_test_order": reverse,
        "label_method": LABEL_METHOD,
    }
    model.data_split_parameters = {
        "method": "timeseries_split",
        "shuffle": shuffle,
        "n_splits": n_splits,
        "gap": gap,
        "max_train_size": max_train_size,
        "test_size": test_size,
    }
    if random_state is not None:
        model.data_split_parameters["random_state"] = random_state
    model.get_optuna_params = lambda *args, **kwargs: {"label_period_candles": period_candles}
    model._label_horizon_candles = lambda pair: label_horizon
    return model


def split_data(rows=20):
    index = pd.date_range("2024-01-01", periods=rows, freq="1h", tz="UTC")
    frame = pd.DataFrame({"f0": np.arange(rows, dtype=float)}, index=index)
    labels = pd.Series(np.arange(rows, dtype=float), index=index)
    return frame, labels


class TestTimeseriesSplitEdges(QaTestCase):
    def run_split(self, model, rows=20, with_label=True, unfiltered=None):
        frame, labels = split_data(rows)
        logger = SplitRecordingLogger("split")
        with mock.patch.object(MODULE, "logger", logger, create=True):
            result = model._make_timeseries_split_datasets(
                frame,
                labels,
                weights(rows, with_label),
                FakeKitchen(),
                frame if unfiltered is None else unfiltered,
            )
        return result, logger.records

    def run_train_test_split(self, model, rows=6, with_label=True):
        frame, labels = split_data(rows)
        logger = SplitRecordingLogger("split")
        with mock.patch.object(MODULE, "logger", logger, create=True):
            result = model._make_train_test_split_datasets(
                frame,
                labels,
                weights(rows, with_label),
                FakeKitchen(),
                frame,
            )
        return result, logger.records

    def test_reverse_order_swaps_train_and_test(self):
        reverse, _reverse_logs = self.run_split(split_model(reverse=True, gap=0))
        baseline, _baseline_logs = self.run_split(split_model(gap=0))
        pd.testing.assert_frame_equal(reverse["slot0"], baseline["slot1"])
        pd.testing.assert_frame_equal(reverse["slot1"], baseline["slot0"])
        pd.testing.assert_series_equal(reverse["slot2"], baseline["slot3"])
        pd.testing.assert_series_equal(reverse["slot3"], baseline["slot2"])

    def test_fraction_test_size_matches_row_count(self):
        result, _logs = self.run_split(split_model(test_size=0.25, gap=0))
        self.assertEqual(len(result["slot3"]), 5)

    def test_invalid_test_sizes_are_rejected(self):
        for value in ("5", True, 0, 0.0, 1.0):
            self.assert_invalid_test_size(value)

    def assert_invalid_test_size(self, value):
        model = split_model(test_size=value, gap=0)
        with self.assertRaisesRegex(ValueError, "Invalid data_split_parameters.test_size"):
            self.run_split(model)

    def test_tiny_fraction_test_size_is_rejected(self):
        model = split_model(test_size=0.01, gap=0)
        with self.assertRaises(ValueError):
            self.run_split(model)

    def test_non_causal_gap_comes_from_label_period(self):
        _result, logs = self.run_split(split_model(gap=0, period_candles=3))
        self.assertTrue(any("label_period_candles: 3" in record["msg"] for record in logs))

    def test_causal_gap_comes_from_label_horizon(self):
        _result, logs = self.run_split(split_model(causal=True, gap=0, label_horizon=4))
        self.assertTrue(any("label_horizon_candles: 4" in record["msg"] for record in logs))

    def test_gap_keeps_train_and_test_candles_disjoint(self):
        result, _logs = self.run_split(split_model(gap=2, period_candles=3))
        train_dates = result["slot0"].index
        test_dates = result["slot1"].index
        self.assertGreater(len(train_dates), 0)
        self.assertGreater(len(test_dates), 0)
        self.assertTrue(set(train_dates).isdisjoint(set(test_dates)))
        self.assertTrue(train_dates.is_monotonic_increasing)
        self.assertTrue(test_dates.is_monotonic_increasing)
        self.assertGreater((test_dates[0] - train_dates[-1]).value, 2 * 3600 * 10**9)

    def test_causal_gap_smaller_than_horizon_is_rejected(self):
        model = split_model(causal=True, gap=1, label_horizon=4)
        with self.assertRaisesRegex(ValueError, "smaller than"):
            self.run_split(model)

    def test_ordering_guards_are_preserved(self):
        shuffle_after_split_model = split_model(shuffle_after_split=True, gap=0)
        with self.assertRaisesRegex(ValueError, "shuffle_after_split"):
            self.run_split(shuffle_after_split_model)
        shuffled_model = split_model(causal=True, shuffle=True, gap=0)
        with self.assertRaisesRegex(
            ValueError, "causal_mode=True is incompatible with data_split_parameters.shuffle"
        ):
            self.run_split(shuffled_model)
        reversed_model = split_model(causal=True, reverse=True, gap=0)
        with self.assertRaisesRegex(
            ValueError, "causal_mode=True is incompatible with feature_parameters.reverse"
        ):
            self.run_split(reversed_model)

    def test_no_folds_error_is_preserved(self):
        model = split_model(n_splits=2, gap=0)
        frame, labels = split_data(rows=1)
        sample_weights = weights(1)
        kitchen = FakeKitchen()
        with self.assertRaises(ValueError):
            QuickAdapterRegressorV3._make_timeseries_split_datasets(
                model, frame, labels, sample_weights, kitchen, frame
            )

    def test_causal_mask_returns_a_split(self):
        model = split_model(causal=True, gap=0, label_horizon=2)
        frame, _labels = split_data(rows=20)
        unfiltered = frame.copy()
        lookahead_col = MODULE.label_known_at_lookahead_column_name(MODULE.LABEL_COLUMNS[0])
        unfiltered[lookahead_col] = 4
        result, _logs = self.run_split(model, unfiltered=unfiltered)
        self.assertIn("slot0", result)
        first_test_position = unfiltered.index.get_loc(result["slot1"].index[0])
        expected = unfiltered.index[: first_test_position - 4]
        self.assertEqual(list(result["slot0"].index), list(expected))

    def test_causal_without_lookahead_logs_once(self):
        model = split_model(causal=True, gap=0, label_horizon=2)
        frame, labels = split_data(rows=20)
        with (
            mock.patch.object(MODULE, "logger", SplitRecordingLogger("split"), create=True),
            mock.patch.object(MODULE, "_log_known_at_none_once") as log_none,
        ):
            result = model._make_timeseries_split_datasets(
                frame, labels, weights(20), FakeKitchen(), frame
            )
        self.assertIn("slot0", result)
        log_none.assert_called_once()

    def test_train_test_split_empty_test_set_keeps_raw_weights(self):
        result, _logs = self.run_train_test_split(split_model(test_size=0, gap=0), rows=6)
        self.assertGreater(len(result["slot0"]), 0)
        self.assertEqual(len(result["slot1"]), 0)
        self.assertEqual(len(result["slot3"]), 0)
        np.testing.assert_allclose(result["slot4"], weights(6, with_label=False).base)
        self.assertEqual(len(result["slot5"]), 0)

    def test_train_test_split_reverse_order_swaps_groups(self):
        reversed_result, _reverse_logs = self.run_train_test_split(
            split_model(test_size=1, gap=0, reverse=True), rows=6
        )
        plain_result, _plain_logs = self.run_train_test_split(
            split_model(test_size=1, gap=0), rows=6
        )
        self.assertEqual(
            reversed_result["slot0"].values.tolist(), plain_result["slot1"].values.tolist()
        )
        self.assertEqual(
            reversed_result["slot1"].values.tolist(), plain_result["slot0"].values.tolist()
        )
        self.assertEqual(
            reversed_result["slot2"].values.tolist(), plain_result["slot3"].values.tolist()
        )
        self.assertEqual(
            reversed_result["slot3"].values.tolist(), plain_result["slot2"].values.tolist()
        )

    def test_train_test_split_shuffle_after_split_is_deterministic(self):
        first, _first_logs = self.run_train_test_split(
            split_model(test_size=1, gap=0, shuffle_after_split=True, random_state=42), rows=12
        )
        second, _second_logs = self.run_train_test_split(
            split_model(test_size=1, gap=0, shuffle_after_split=True, random_state=42), rows=12
        )
        plain, _plain_logs = self.run_train_test_split(
            split_model(test_size=1, gap=0, random_state=42), rows=12
        )
        self.assertEqual(first["slot0"].values.tolist(), second["slot0"].values.tolist())
        self.assertEqual(first["slot1"].values.tolist(), second["slot1"].values.tolist())
        self.assertNotEqual(first["slot0"].values.tolist(), plain["slot0"].values.tolist())

    def test_train_test_split_zero_test_size_with_reverse_is_rejected(self):
        model = split_model(test_size=0, gap=0, reverse=True)
        with self.assertRaisesRegex(ValueError, "cannot be promoted to the training slot"):
            self.run_train_test_split(model, rows=6)

    def test_objective_column_normalizes_infinities_and_constants(self):
        column = np.array([-np.inf, 2.0, np.inf])
        normalized = QuickAdapterRegressorV3._normalize_objective_column(
            column, optuna.study.StudyDirection.MINIMIZE
        )
        self.assertEqual(normalized.tolist(), [1.0, 0.5, 0.0])
        normalized = QuickAdapterRegressorV3._normalize_objective_column(
            column, optuna.study.StudyDirection.MAXIMIZE
        )
        self.assertEqual(normalized.tolist(), [0.0, 0.5, 1.0])
        constant = np.array([5.0, 5.0, 5.0])
        normalized = QuickAdapterRegressorV3._normalize_objective_column(
            constant, optuna.study.StudyDirection.MAXIMIZE
        )
        self.assertEqual(normalized.tolist(), [0.5, 0.5, 0.5])

    def test_objective_matrix_validation_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            QuickAdapterRegressorV3._normalize_objective_values(
                np.ones(3), [optuna.study.StudyDirection.MINIMIZE]
            )
        with self.assertRaises(ValueError):
            QuickAdapterRegressorV3._normalize_objective_values(
                np.zeros((0, 1)), [optuna.study.StudyDirection.MINIMIZE]
            )
        with self.assertRaisesRegex(ValueError, "must match number of objectives"):
            QuickAdapterRegressorV3._normalize_objective_values(np.ones((2, 1)), [])


class TestOptunaOptimiseEdges(QaTestCase):
    class FakeStudy:
        def __init__(self):
            self.user_attrs = {}
            self.calls = []
            self.error = None

        def optimize(self, objective, **kwargs):
            self.calls.append(kwargs)
            if self.error is not None:
                raise self.error

        @property
        def best_value(self):
            return 1.0

        @property
        def best_params(self):
            return {"x": 1}

    class FakeMultiTrial:
        values: ClassVar[tuple[float, ...]] = (1.0, 2.0)
        params: ClassVar[dict[str, int]] = {"x": 1, "y": 2}

    def optimise(
        self,
        *,
        single=True,
        directions_count=2,
        study=None,
        live=False,
        selection_metadata=None,
        no_best=False,
        optimize_error=None,
        multi_error=None,
        warm_start=False,
        validate=True,
        namespace="hp",
    ):
        model = object.__new__(QuickAdapterRegressorV3)
        model.live = live
        model._optuna_config = {
            "warm_start": warm_start,
            "n_trials": 2,
            "n_jobs": 1,
            "timeout": 60,
        }
        model.ft_params = {"label_method": LABEL_METHOD}
        model._optuna_label_selection_metadata = lambda: selection_metadata
        model.set_optuna_value = mock.Mock()
        model.set_optuna_params = mock.Mock()
        model.set_optuna_values = mock.Mock()
        model.get_optuna_value = mock.Mock(return_value=1.0)
        model.get_optuna_params = mock.Mock(return_value={"x": 1})
        model.get_optuna_values = mock.Mock(return_value=[1.0, 2.0])
        model.optuna_validate_params = mock.Mock(return_value=validate)
        model.optuna_save_best_params = mock.Mock()
        model.optuna_enqueue_previous_best_params = mock.Mock()
        model._get_multi_objective_study_best_trial = mock.Mock(
            return_value=self.FakeMultiTrial(), side_effect=multi_error
        )
        model.optuna_create_study = mock.Mock(return_value=study)
        logger = SplitRecordingLogger("optuna")
        with (
            mock.patch.object(MODULE, "logger", logger, create=True),
            mock.patch.object(
                QuickAdapterRegressorV3,
                "optuna_study_has_best_trial",
                staticmethod(lambda _study: not no_best),
            ),
        ):
            study_out = model.optuna_optimize(
                "BTC/USDT",
                namespace,
                lambda trial: 1.0,
                direction="minimize" if single else None,
                directions=None if single else ["minimize"] * directions_count,
            )
        return study_out, logger, model

    def test_single_objective_persists_best_results(self):
        study = self.FakeStudy()
        study_out, logs, model = self.optimise(study=study)
        self.assertIs(study_out, study)
        model.set_optuna_value.assert_called_once_with("BTC/USDT", "hp", 1.0)
        model.set_optuna_params.assert_called_once_with("BTC/USDT", "hp", {"x": 1})
        self.assertTrue(any("completed" in record["msg"] for record in logs.records))

    def test_multi_objective_persists_best_results(self):
        study = self.FakeStudy()
        study_out, logs, model = self.optimise(single=False, study=study)
        self.assertIs(study_out, study)
        model.set_optuna_values.assert_called_once_with("BTC/USDT", "hp", (1.0, 2.0))
        model.set_optuna_params.assert_called_once_with("BTC/USDT", "hp", {"x": 1, "y": 2})
        self.assertTrue(any("completed" in record["msg"] for record in logs.records))

    def test_contradictory_direction_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            QuickAdapterRegressorV3._validate_study_directions("minimize", ["minimize"])

    def test_single_direction_objective_is_accepted(self):
        single, label = QuickAdapterRegressorV3._validate_study_directions("minimize", None)
        self.assertTrue(single)
        self.assertEqual(label, "single")

    def test_multi_objective_needs_two_objectives(self):
        with self.assertRaises(ValueError):
            QuickAdapterRegressorV3._validate_study_directions(None, ["minimize"])

    def test_missing_study_returns_none(self):
        study_out, _logs, _model = self.optimise(study=None)
        self.assertIsNone(study_out)

    def test_missing_best_trial_is_logged(self):
        study_out, logs, _model = self.optimise(study=self.FakeStudy(), no_best=True)
        self.assertIsNone(study_out)
        self.assertTrue(any(record["level"] == logging.ERROR for record in logs.records))

    def test_optimise_failure_is_logged(self):
        study = self.FakeStudy()
        study.error = ValueError("boom")
        study_out, logs, _model = self.optimise(study=study)
        self.assertIsNone(study_out)
        errors = [record for record in logs.records if record["level"] == logging.ERROR]
        self.assertTrue(errors)
        self.assertTrue(any(record["exc_info"] for record in errors))

    def test_multi_selection_failure_is_logged(self):
        study_out, logs, _model = self.optimise(
            single=False, study=self.FakeStudy(), multi_error=ValueError("boom")
        )
        self.assertIsNone(study_out)
        errors = [record for record in logs.records if record["level"] == logging.ERROR]
        self.assertTrue(errors)
        self.assertTrue(
            any(
                isinstance(record["exc_info"], BaseException) and "boom" in str(record["exc_info"])
                for record in errors
            )
        )

    def test_live_save_happens_when_selection_matches(self):
        study = self.FakeStudy()
        study_out, _logs, model = self.optimise(study=study, live=True, namespace="label")
        self.assertIs(study_out, study)
        model.optuna_save_best_params.assert_called_once()

    def test_live_save_is_skipped_when_selection_is_incompatible(self):
        study = self.FakeStudy()
        study_out, logs, model = self.optimise(
            study=study, live=True, selection_metadata="stale", namespace="label"
        )
        self.assertIs(study_out, study)
        model.optuna_save_best_params.assert_not_called()
        self.assertTrue(any("not persisted" in record["msg"] for record in logs.records))

    def test_warm_start_enqueues_previous_best(self):
        study = self.FakeStudy()
        _study_out, _logs, model = self.optimise(study=study, warm_start=True)
        model.optuna_enqueue_previous_best_params.assert_called_once_with("BTC/USDT", "hp", study)

    def test_invalid_optimization_target_is_warned(self):
        _study_out, logs, _model = self.optimise(study=self.FakeStudy(), validate=False)
        self.assertTrue(
            any("invalid optimization target" in record["msg"] for record in logs.records)
        )


if __name__ == "__main__":
    unittest.main()
