"""Unit tests for the tensorboard hyperparameter snapshot in _on_training_start."""

import unittest
from types import SimpleNamespace
from unittest import mock

from qa_support import QaTestCase

from ReforceXY.user_data.freqaimodels import ReforceXY as reforcexy_module
from ReforceXY.user_data.freqaimodels.ReforceXY import InfoMetricsCallback


class _StubModel:
    """Minimal model stand-in exposing the attributes read by the snapshot."""

    def __init__(self, **overrides):
        self.learning_rate = 0.001
        self.n_envs = 2
        self.gamma = 0.99
        self.batch_size = 128
        self._apply_overrides(overrides)

    def _apply_overrides(self, overrides):
        for key, value in overrides.items():
            setattr(self, key, value)


class _PPOModel(_StubModel):
    def __init__(self, **overrides):
        super().__init__()
        self.clip_range = 0.2
        self.gae_lambda = 0.95
        self.n_steps = 2048
        self.n_epochs = 10
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5
        self.target_kl = 0.01
        self._apply_overrides(overrides)


class _RecurrentPPOModel(_PPOModel):
    def __init__(self, **overrides):
        super().__init__()
        self.policy = SimpleNamespace(lstm_actor=SimpleNamespace(hidden_size=64, num_layers=2))
        self._apply_overrides(overrides)


class _DQNModel(_StubModel):
    def __init__(self, **overrides):
        super().__init__()
        self.buffer_size = 100_000
        self.gradient_steps = 4
        self.learning_starts = 1000
        self.target_update_interval = 250
        self.exploration_initial_eps = 1.0
        self.exploration_final_eps = 0.05
        self.exploration_fraction = 0.1
        self.exploration_rate = 0.02
        self.train_freq = (4,)
        self._apply_overrides(overrides)


class _QRDQNModel(_DQNModel):
    def __init__(self, **overrides):
        super().__init__(**overrides)
        self.n_quantiles = 5


class TrainingStartSnapshotTest(QaTestCase):
    def _snapshot(self, model, training_env=None):
        callback = InfoMetricsCallback()
        callback.model = model
        with (
            mock.patch.object(InfoMetricsCallback, "training_env", training_env),
            mock.patch.object(callback, "_safe_logger_record") as record,
        ):
            callback._on_training_start()
        self.assertEqual(record.call_args.args[0], "hparams")
        self.assertEqual(record.call_args.kwargs["exclude"], ("stdout", "log", "json", "csv"))
        return record.call_args.args[1]

    def test_base_hyperparameters_and_metrics(self):
        entry = self._snapshot(_StubModel())
        schedule, initial, final = reforcexy_module.get_schedule_type(0.001)
        self.assertEqual(schedule, "constant")
        self.assertEqual(initial, 0.001)
        self.assertEqual(final, 0.001)
        self.assertEqual(
            entry.hparam_dict,
            {
                "algorithm": "_StubModel",
                "n_envs": 2,
                "n_stack": 1,
                "lr_schedule": "constant",
                "learning_rate_iv": 0.001,
                "learning_rate_fv": 0.001,
                "gamma": 0.99,
                "batch_size": 128,
            },
        )
        self.assertEqual(
            entry.metric_dict,
            {
                "eval/mean_reward": 0.0,
                "eval/mean_reward_std": 0.0,
                "rollout/ep_rew_mean": 0.0,
                "rollout/ep_len_mean": 0.0,
                "train/n_updates": 0,
                "train/progress_done": 0.0,
                "train/progress_remaining": 0.0,
                "train/learning_rate": 0.0,
                "info/total_reward": 0.0,
                "info/total_profit": 1.0,
                "info/trade_count": 0,
                "info/trade_duration": 0,
            },
        )

    def test_n_updates_accepts_only_finite_numbers(self):
        cases = (
            ({"n_updates": 12}, 12),
            ({"_n_updates": 7}, 7),
            ({"n_updates": float("nan")}, None),
            ({"n_updates": "12"}, None),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                entry = self._snapshot(_StubModel(**overrides))
                if expected is None:
                    self.assertNotIn("n_updates", entry.hparam_dict)
                else:
                    self.assertEqual(entry.hparam_dict["n_updates"], expected)

    def test_unreadable_update_count_is_ignored(self):
        class _BoomModel(_StubModel):
            @property
            def n_updates(self):
                raise RuntimeError("unavailable")

        entry = self._snapshot(_BoomModel())
        self.assertNotIn("n_updates", entry.hparam_dict)

    def test_frame_stacking_walks_the_environment_chain(self):
        stacked = SimpleNamespace(venv=SimpleNamespace(n_stack=7))
        entry = self._snapshot(_StubModel(), training_env=stacked)
        self.assertEqual(entry.hparam_dict["n_stack"], 7)

        class _UnreadableStack:
            n_stack = object()

        entry = self._snapshot(_StubModel(), training_env=_UnreadableStack())
        self.assertEqual(entry.hparam_dict["n_stack"], 1)

    def test_unavailable_frame_stack_property_propagates(self):
        class _BrokenStack:
            @property
            def n_stack(self):
                raise RuntimeError("unavailable")

        model = _StubModel()
        broken = _BrokenStack()
        with self.assertRaises(RuntimeError):
            self._snapshot(model, training_env=broken)

    def test_ppo_hyperparameters_and_metrics(self):
        entry = self._snapshot(_PPOModel())
        self.assertEqual(entry.hparam_dict["cr_schedule"], "constant")
        self.assertEqual(entry.hparam_dict["clip_range_iv"], 0.2)
        self.assertEqual(entry.hparam_dict["clip_range_fv"], 0.2)
        self.assertEqual(entry.hparam_dict["gae_lambda"], 0.95)
        self.assertEqual(entry.hparam_dict["n_steps"], 2048)
        self.assertEqual(entry.hparam_dict["n_epochs"], 10)
        self.assertEqual(entry.hparam_dict["ent_coef"], 0.01)
        self.assertEqual(entry.hparam_dict["vf_coef"], 0.5)
        self.assertEqual(entry.hparam_dict["max_grad_norm"], 0.5)
        self.assertEqual(entry.hparam_dict["target_kl"], 0.01)
        for key in (
            "train/approx_kl",
            "train/entropy_loss",
            "train/policy_gradient_loss",
            "train/clip_fraction",
            "train/clip_range",
            "train/value_loss",
            "train/explained_variance",
        ):
            self.assertEqual(entry.metric_dict[key], 0.0)

    def test_missing_target_kl_is_omitted(self):
        entry = self._snapshot(_PPOModel(target_kl=None))
        self.assertNotIn("target_kl", entry.hparam_dict)

    def test_recurrent_ppo_logs_lstm_shape(self):
        entry = self._snapshot(_RecurrentPPOModel())
        self.assertEqual(entry.hparam_dict["lstm_hidden_size"], 64)
        self.assertEqual(entry.hparam_dict["n_lstm_layers"], 2)

        for policy in (None, SimpleNamespace(lstm_actor=None)):
            with self.subTest(policy=policy):
                entry = self._snapshot(_RecurrentPPOModel(policy=policy))
                self.assertNotIn("lstm_hidden_size", entry.hparam_dict)
                self.assertNotIn("n_lstm_layers", entry.hparam_dict)

    def test_dqn_hyperparameters_and_metrics(self):
        entry = self._snapshot(_DQNModel())
        self.assertEqual(entry.hparam_dict["buffer_size"], 100_000)
        self.assertEqual(entry.hparam_dict["gradient_steps"], 4)
        self.assertEqual(entry.hparam_dict["learning_starts"], 1000)
        self.assertEqual(entry.hparam_dict["target_update_interval"], 250)
        self.assertEqual(entry.hparam_dict["exploration_initial_eps"], 1.0)
        self.assertEqual(entry.hparam_dict["exploration_final_eps"], 0.05)
        self.assertEqual(entry.hparam_dict["exploration_fraction"], 0.1)
        self.assertEqual(entry.hparam_dict["exploration_rate"], 0.02)
        self.assertEqual(entry.hparam_dict["train_freq"], 4)
        self.assertEqual(entry.metric_dict["train/loss"], 0.0)
        self.assertEqual(entry.metric_dict["train/exploration_rate"], 0.0)
        self.assertNotIn("cr_schedule", entry.hparam_dict)

    def test_dqn_without_train_freq_omits_it(self):
        entry = self._snapshot(_DQNModel(train_freq=None))
        self.assertNotIn("train_freq", entry.hparam_dict)

    def test_qrdqn_adds_quantiles(self):
        entry = self._snapshot(_QRDQNModel())
        self.assertEqual(entry.hparam_dict["n_quantiles"], 5)
        self.assertEqual(entry.hparam_dict["buffer_size"], 100_000)


if __name__ == "__main__":
    unittest.main()
