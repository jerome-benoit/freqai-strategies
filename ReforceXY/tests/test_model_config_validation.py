"""Unit tests for ReforceXY configuration validation in unset_unsupported."""

import logging
import tempfile
import unittest
from pathlib import Path

from qa_support import QaTestCase, model_config

from ReforceXY.user_data.freqaimodels.ReforceXY import ReforceXY


class UnsetUnsupportedTest(QaTestCase):
    def _owner(self, temp: str) -> ReforceXY:
        owner = ReforceXY(config=model_config(Path(temp)))
        self.addCleanup(owner.close_envs)
        owner.recurrent = False
        owner.continual_learning = False
        return owner

    def test_invalid_environment_counts_default_to_safe_values(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.n_envs = 0
            owner.n_eval_envs = "many"
            with self.assertLogs(level="WARNING") as caught:
                owner.unset_unsupported()
            self.assertEqual(owner.n_envs, ReforceXY.DEFAULT_N_ENVS)
            self.assertEqual(owner.n_eval_envs, ReforceXY.DEFAULT_N_EVAL_ENVS)
            self.assertTrue(any("n_envs=" in message for message in caught.output))
            self.assertTrue(any("n_eval_envs=" in message for message in caught.output))

    def test_valid_values_are_left_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.n_envs = 2
            owner.n_eval_envs = 2
            owner.multiprocessing = True
            owner.eval_multiprocessing = True
            owner.frame_stacking = 2
            owner.n_eval_steps = 500
            owner.n_eval_episodes = 7
            owner.optuna_purge_period = 3
            owner.rl_config["tensorboard_throttle"] = 4
            owner.unset_unsupported()
            self.assertEqual(owner.n_envs, 2)
            self.assertEqual(owner.n_eval_envs, 2)
            self.assertTrue(owner.multiprocessing)
            self.assertTrue(owner.eval_multiprocessing)
            self.assertEqual(owner.frame_stacking, 2)
            self.assertEqual(owner.n_eval_steps, 500)
            self.assertEqual(owner.n_eval_episodes, 7)
            self.assertEqual(owner.optuna_purge_period, 3)
            self.assertEqual(owner.rl_config["tensorboard_throttle"], 4)

    def test_parallelism_requires_more_than_one_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.n_envs = 1
            owner.multiprocessing = True
            owner.n_eval_envs = 1
            owner.eval_multiprocessing = True
            owner.unset_unsupported()
            self.assertFalse(owner.multiprocessing)
            self.assertFalse(owner.eval_multiprocessing)

    def test_plot_new_best_is_incompatible_with_multiprocessing(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.n_envs = 2
            owner.multiprocessing = True
            owner.plot_new_best = True
            with self.assertLogs(level="WARNING") as caught:
                owner.unset_unsupported()
            self.assertFalse(owner.plot_new_best)
            self.assertTrue(any("plot_new_best" in message for message in caught.output))

    def test_frame_stacking_repairs_invalid_and_redundant_values(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.frame_stacking = -1
            owner.unset_unsupported()
            self.assertEqual(owner.frame_stacking, ReforceXY.DEFAULT_FRAME_STACKING)
            owner.frame_stacking = 1
            with self.assertLogs(level="WARNING") as caught:
                owner.unset_unsupported()
            self.assertEqual(owner.frame_stacking, 0)
            self.assertTrue(any("frame_stacking=1" in message for message in caught.output))

    def test_invalid_trial_budgets_default_to_safe_values(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.n_eval_steps = 0
            owner.n_eval_episodes = -1
            owner.optuna_purge_period = -2
            owner.unset_unsupported()
            self.assertEqual(owner.n_eval_steps, ReforceXY.DEFAULT_N_EVAL_STEPS)
            self.assertEqual(owner.n_eval_episodes, ReforceXY.DEFAULT_N_EVAL_EPISODES)
            self.assertEqual(owner.optuna_purge_period, ReforceXY.DEFAULT_OPTUNA_PURGE_PERIOD)

    def test_continuous_hyperopt_disables_purge_period(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.rl_config_optuna = {"continuous": True}
            owner.optuna_purge_period = 4
            with self.assertLogs(level="WARNING") as caught:
                owner.unset_unsupported()
            self.assertEqual(owner.optuna_purge_period, 0)
            self.assertTrue(any("purge_period" in message for message in caught.output))

    def test_hold_potential_enables_state_info(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.rl_config["model_reward_parameters"] = {"hold_potential_enabled": True}
            owner.unset_unsupported()
            self.assertTrue(owner.rl_config["add_state_info"])

    def test_throttle_is_normalized(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.rl_config["tensorboard_throttle"] = 0
            owner.unset_unsupported()
            self.assertEqual(owner.rl_config["tensorboard_throttle"], 1)
            owner.rl_config["tensorboard_throttle"] = 3
            owner.unset_unsupported()
            self.assertEqual(owner.rl_config["tensorboard_throttle"], 3)

    def test_stacking_conflicts_keep_their_values(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.continual_learning = True
            owner.frame_stacking = 2
            owner.recurrent = True
            with self.assertLogs(level="WARNING") as caught:
                owner.unset_unsupported()
            self.assertFalse(owner.continual_learning)
            self.assertTrue(owner.recurrent)
            self.assertEqual(owner.frame_stacking, 2)
            self.assertTrue(any("continual_learning" in message for message in caught.output))
            self.assertTrue(any("RecurrentPPO" in message for message in caught.output))

    def test_sanitize_log_params_keeps_file_values_on_one_line(self) -> None:
        sanitized = ReforceXY._sanitize_log_params(
            {"policy_kwargs": "attack\r\nfake=entry", "seed": 7}
        )
        self.assertEqual(sanitized["policy_kwargs"], "attack__fake=entry")
        self.assertEqual(sanitized["seed"], 7)

    def test_warnings_attribute_to_the_public_entry_point(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = self._owner(temp)
            owner.n_envs = 0
            owner.n_eval_episodes = 0
            owner.multiprocessing = True
            owner.frame_stacking = 1
            with self.assertLogs(level="WARNING") as caught:
                owner.unset_unsupported()
        self.assertTrue(caught.records)
        self.assertEqual(
            {record.funcName for record in caught.records},
            {"unset_unsupported"},
        )
        self.assertTrue(all(record.levelno == logging.WARNING for record in caught.records))


if __name__ == "__main__":
    unittest.main()
