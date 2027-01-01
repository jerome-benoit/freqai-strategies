"""Unit tests for the per-step metric aggregation in ReforceXY._on_step."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from qa_support import QaTestCase

from ReforceXY.user_data.freqaimodels import ReforceXY as metrics
from ReforceXY.user_data.freqaimodels.ReforceXY import InfoMetricsCallback


class _PPOModel:
    """PPO stand-in exposing the attributes read by the step metrics."""

    def __init__(self):
        self.learning_rate = 0.001
        self.clip_range = 0.2
        self.n_updates = 7
        self._total_timesteps = 100


class _DQNModel:
    """DQN stand-in exposing the attributes read by the step metrics."""

    def __init__(self):
        self.learning_rate = 0.001
        self.exploration_rate = 0.02
        self.n_updates = 3
        self._total_timesteps = 200


def _env(tensorboard_metrics):
    return SimpleNamespace(get_attr=lambda name: tensorboard_metrics)


def _callback(
    *,
    throttle=1,
    num_timesteps=0,
    infos=None,
    model=None,
    training_env=None,
):
    """Build the metrics callback with a recorder instead of real logging."""
    callback = object.__new__(InfoMetricsCallback)
    callback.throttle = throttle
    callback.num_timesteps = num_timesteps
    callback.locals = {} if infos is None else {"infos": infos}
    callback._training_env_value = training_env
    callback.model = SimpleNamespace() if model is None else model
    records = []

    def record(key, value, **kwargs):
        records.append((key, value, kwargs))

    callback._safe_logger_record = record
    return callback, records


def _run(callback):
    """Run one step with the callback training_env property patched."""
    with mock.patch.object(InfoMetricsCallback, "training_env", callback._training_env_value):
        return callback._on_step()


def _values(records):
    return {key: value for key, value, _ in records}


class StepMetricsTest(QaTestCase):
    def test_step_throttle_skips_every_other_update(self):
        callback, records = _callback(throttle=2, num_timesteps=1, infos=[{"reward": 1.0}])
        self.assertTrue(_run(callback))
        self.assertEqual(records, [])

    def test_step_aggregates_rollout_infos(self):
        infos = [
            {"reward": 1.0, "pnl": 0.5, "action": 1, "position": 0},
            {"reward": 3.0, "pnl": 0.5, "action": 1, "position": 2},
        ]
        callback, records = _callback(infos=infos, training_env=_env([]))
        self.assertTrue(_run(callback))
        values = _values(records)
        self.assertEqual(values["info/n_envs"], 2)
        self.assertEqual(values["info/reward"], 2.0)
        self.assertEqual(values["info/reward_std"], math.sqrt(2.0))
        self.assertEqual(values["info/pnl_min"], 0.5)
        self.assertEqual(values["info/pnl_max"], 0.5)
        self.assertEqual(values["info/pnl_mad"], 0.0)
        self.assertEqual(values["info/pnl_p50"], 0.5)
        self.assertEqual(values["info/action/1_count"], 2)
        self.assertEqual(values["info/action/1_ratio"], 1.0)
        self.assertEqual(values["info/position/0_count"], 1)
        self.assertEqual(values["info/position/2_count"], 1)
        self.assertEqual(values["info/position/0_ratio"], 0.5)
        self.assertNotIn("info/info/action/1_count", values)
        for _, _, kwargs in records:
            self.assertEqual(kwargs["exclude"], ("stdout", "log", "json", "csv"))

    def test_step_counts_filtered_and_categorical_values(self):
        infos = [
            {"reward": float("inf"), "outcome": "win"},
            {"reward": 2.0, "outcome": "win"},
        ]
        callback, records = _callback(infos=infos, training_env=_env([]))
        _run(callback)
        values = _values(records)
        self.assertEqual(values["info/filtered_values"], 1)
        self.assertEqual(values["info/outcome_mode"], "win")
        self.assertEqual(values["info/reward"], 2.0)

    def test_step_marks_mixed_categorical_modes(self):
        infos = [{"outcome": "win"}, {"outcome": "loss"}]
        callback, records = _callback(infos=infos, training_env=_env([]))
        _run(callback)
        self.assertEqual(_values(records)["info/outcome_mode"], "mixed")

    def test_step_ignores_malformed_rollout_infos(self):
        infos = ["not-a-dict", {"episode": 1, "terminal_observation": object()}]
        callback, records = _callback(infos=infos, training_env=_env([]))
        self.assertTrue(_run(callback))
        self.assertEqual(
            [key for key, _, _ in records],
            ["info/n_envs", "train/progress_done", "train/progress_remaining"],
        )

    def test_step_aggregates_tensorboard_metrics(self):
        env = _env([{"rollout": {"reward": 1.0}}, {"rollout": {"reward": 3.0}}])
        callback, records = _callback(model=_PPOModel(), training_env=env)
        _run(callback)
        values = _values(records)
        self.assertEqual(values["rollout/reward_sum"], 4.0)
        self.assertEqual(values["rollout/reward_mean"], 2.0)

    def test_step_keeps_non_finite_tensorboard_sum_without_mean(self):
        env = _env([{"rollout": {"reward": float("nan")}}])
        callback, records = _callback(model=_PPOModel(), training_env=env)
        _run(callback)
        values = _values(records)
        self.assertTrue(math.isnan(values["rollout/reward_sum"]))
        self.assertNotIn("rollout/reward_mean", values)

    def test_step_logs_progress_and_ppo_hyperparameters(self):
        callback, records = _callback(num_timesteps=25, model=_PPOModel(), training_env=_env([]))
        _run(callback)
        values = _values(records)
        self.assertEqual(values["train/progress_done"], 0.25)
        self.assertEqual(values["train/progress_remaining"], 0.75)
        self.assertEqual(values["train/n_updates"], 7.0)
        self.assertEqual(values["train/learning_rate"], 0.001)
        self.assertEqual(values["train/clip_range"], 0.2)
        self.assertNotIn("train/exploration_rate", values)

    def test_step_logs_dqn_hyperparameters(self):
        callback, records = _callback(num_timesteps=50, model=_DQNModel(), training_env=_env([]))
        _run(callback)
        values = _values(records)
        self.assertEqual(values["train/progress_done"], 0.25)
        self.assertEqual(values["train/exploration_rate"], 0.02)
        self.assertNotIn("train/clip_range", values)

    def test_step_ignores_unusable_schedule(self):
        model = SimpleNamespace(
            learning_rate=lambda progress: 0.1 * (1.0 - progress),
            _total_timesteps=100,
        )
        callback, records = _callback(num_timesteps=50, model=model, training_env=_env([]))
        _run(callback)
        self.assertNotIn("train/learning_rate", _values(records))

    def test_step_without_training_env_stops_after_rollout_metrics(self):
        callback, records = _callback(infos=[{"reward": 1.0}], training_env=None)
        self.assertTrue(_run(callback))
        self.assertEqual([key for key, _, _ in records], ["info/n_envs"])

    def test_step_handles_missing_progress_and_update_metadata(self):
        model = SimpleNamespace(learning_rate=0.5)
        callback, records = _callback(model=model, training_env=_env([]))
        _run(callback)
        values = _values(records)
        self.assertEqual(values["train/progress_done"], 0.0)
        self.assertEqual(values["train/progress_remaining"], 1.0)
        self.assertNotIn("train/n_updates", values)
        self.assertEqual(values["train/learning_rate"], 0.5)


class StepMetricUpdateCountTest(QaTestCase):
    """The snapshot and per-step records must share one finite update count."""

    def test_numpy_integer_updates_are_counted(self):
        self.assertEqual(metrics._model_update_count(SimpleNamespace(n_updates=np.int64(5))), 5)

    def test_boolean_updates_are_ignored(self):
        self.assertIsNone(metrics._model_update_count(SimpleNamespace(n_updates=True)))

    def test_huge_integer_updates_are_ignored(self):
        self.assertIsNone(metrics._model_update_count(SimpleNamespace(n_updates=10**400)))

    def test_fractional_updates_are_truncated_in_snapshot(self):
        model = SimpleNamespace(n_updates=2.5, _total_timesteps=100)
        callback, records = _callback(
            model=model,
            num_timesteps=90,
            training_env=_env({}),
        )
        _run(callback)
        self.assertEqual(_values(records)["train/n_updates"], 2.5)
        self.assertEqual(callback._model_n_updates(), {"n_updates": 2})

    def test_snapshot_and_step_share_the_count(self):
        model = SimpleNamespace(n_updates=np.int64(9), _total_timesteps=100)
        callback, records = _callback(
            model=model,
            num_timesteps=90,
            training_env=_env({}),
        )
        _run(callback)
        self.assertEqual(_values(records)["train/n_updates"], 9.0)
        self.assertEqual(callback._model_n_updates(), {"n_updates": 9})


class NumericScalarEdgeTest(QaTestCase):
    def test_finite_number_edges(self):
        self.assertFalse(metrics._is_finite_number(10**400))
        self.assertFalse(metrics._is_finite_number(True))
        self.assertFalse(metrics._is_finite_number(np.float64("inf")))
        self.assertTrue(metrics._is_finite_number(np.int64(3)))
        self.assertTrue(metrics._is_finite_number(np.float32(3.5)))
        self.assertTrue(metrics._is_finite_number(3))
        self.assertFalse(metrics._is_number("3"))


if __name__ == "__main__":
    unittest.main()
