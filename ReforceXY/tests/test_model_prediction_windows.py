"""Behavior tests for rl_model_predict; every case must pass before and after the refactor."""

import logging
from collections import deque
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qa_support import QaTestCase, RecordingPolicy, model_config, temporary_directory

from ReforceXY.user_data.freqaimodels.ReforceXY import Actions, Positions, ReforceXY


class RecordingRecurrentPolicy(RecordingPolicy):
    """Recording policy that also captures recurrent state arguments."""

    def __init__(self):
        super().__init__()
        self.states = []
        self.episode_starts = []

    def predict(self, observation, **kwargs):
        self.states.append(kwargs.get("state"))
        start = kwargs.get("episode_start")
        self.episode_starts.append(None if start is None else np.array(start, copy=True))
        super().predict(observation, **kwargs)
        state = kwargs.get("state")
        new_state = np.zeros_like(state) if state is not None else np.zeros((1, 2))
        return np.array([0]), new_state


class ScriptedPolicy(RecordingPolicy):
    """Policy returning one scripted action per call."""

    def __init__(self, actions):
        super().__init__()
        self.actions = list(actions)
        self.calls = 0

    def predict(self, observation, **kwargs):
        action = self.actions[min(self.calls, len(self.actions) - 1)]
        self.calls += 1
        self.observations.append(observation.copy())
        self.masks.append(kwargs.get("action_masks"))
        return np.array([action]), None


def seed_cached_state(model) -> None:
    """Seed the per-pair live caches that prediction must purge or reuse."""
    model._lstm_states_cache["BTC/USDT"] = (1, None, None)
    model._frame_buffers["BTC/USDT"] = (object(), deque())


class ReforceXYPredictionTests(QaTestCase):
    """rl_model_predict must keep positions, caches and early exits identical."""

    def model(self, *, live=True):
        _temp = temporary_directory()
        directory = _temp.__enter__()
        self.addCleanup(_temp.__exit__, None, None, None)
        config = model_config(directory)
        config["freqai"]["continual_learning"] = False
        config["freqai"]["rl_config_optuna"] = {"enabled": False}
        model = ReforceXY(config=config)
        model.live = live
        model.can_short = True
        model.get_state_info = lambda pair: (1.0, 0.05, 12)
        self.addCleanup(model.close_envs)
        return model

    def kitchen(self, periods=3):
        dates = pd.date_range("2026-01-01", periods=periods, freq="5min", tz="UTC")
        dk = SimpleNamespace(
            pair="BTC/USDT",
            label_list=["&-action"],
            data_dictionary={"prediction_dates": pd.DataFrame({"date": dates})},
        )
        return dk, dates

    def test_virtual_position_and_duration_sequence(self):
        model = self.model(live=False)
        model.recurrent = False
        model.CONV_WIDTH = 3
        model.rl_config["add_state_info"] = True
        dk, _ = self.kitchen(periods=8)
        dk.do_predict = np.ones(8, dtype=np.int_)
        policy = ScriptedPolicy(
            [
                Actions.Long_enter.value,
                Actions.Neutral.value,
                Actions.Long_exit.value,
                Actions.Short_enter.value,
                Actions.Neutral.value,
                Actions.Short_exit.value,
            ]
        )

        model.rl_model_predict(pd.DataFrame({"f": np.arange(8.0)}), dk, policy)

        self.assertEqual(len(policy.observations), 6)
        neutral = float(Positions.Neutral.value)
        long = float(Positions.Long.value)
        short = float(Positions.Short.value)
        expected = [
            (0.0, neutral, 0.0),
            (0.0, long, 1.0),
            (0.0, long, 2.0),
            (0.0, neutral, 0.0),
            (0.0, short, 1.0),
            (0.0, short, 2.0),
        ]
        for index, block in enumerate(expected):
            np.testing.assert_array_equal(
                policy.observations[index][0, :, -3:],
                np.array([block] * 3, dtype=np.float32),
            )

    def test_live_state_block_uses_exchange_state(self):
        model = self.model(live=True)
        model.recurrent = False
        model.CONV_WIDTH = 3
        model.rl_config["add_state_info"] = True
        dk, _ = self.kitchen(periods=3)
        policy = ScriptedPolicy([Actions.Neutral.value])

        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        observations = policy.observations[-1]
        self.assertEqual(observations.shape, (1, 3, 4))
        np.testing.assert_array_equal(
            observations[0][:, -3:],
            np.array(
                [[0.05, 1.0, 12.0]] * 3,
                dtype=np.float32,
            ),
        )

    def test_prediction_dates_mismatch_refuses_prediction(self):
        model = self.model()
        model.recurrent = False
        model.CONV_WIDTH = 3
        dk, _ = self.kitchen(periods=2)
        policy = ScriptedPolicy([Actions.Neutral.value])

        with self.assertRaises(ValueError) as raised:
            model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        self.assertEqual(
            str(raised.exception),
            "Predict [BTC/USDT]: prediction dates must align with feature rows: expected 3, got 2",
        )
        self.assertEqual(policy.calls, 0)

    def test_recurrent_episode_continues_then_refreshes_cache(self):
        model = self.model()
        model.recurrent = True
        model.CONV_WIDTH = 3
        dk, dates = self.kitchen(periods=3)
        policy = RecordingRecurrentPolicy()

        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        cached = model._lstm_states_cache["BTC/USDT"]
        dk.do_predict = np.ones(3, dtype=np.int_)
        dk.data_dictionary["prediction_dates"] = pd.DataFrame(
            {"date": dates + pd.Timedelta(minutes=5)}
        )
        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0, 6.0)}), dk, policy)

        self.assertEqual(len(policy.episode_starts), 2)
        self.assertTrue(policy.episode_starts[0].all())
        self.assertFalse(policy.episode_starts[1].any())
        self.assertIsNone(policy.states[0])
        self.assertIs(policy.states[1], cached[1])
        self.assertIsNot(model._lstm_states_cache["BTC/USDT"][1], cached[1])
        np.testing.assert_array_equal(dk.do_predict, np.array([0, 0, 1]))
        produced = dk.__dict__["_reforcexy_prediction_produced"]
        self.assertFalse(produced[0])
        self.assertFalse(produced[1])
        self.assertTrue(produced[2])

    def test_invalid_window_resets_episode_and_drops_prediction(self):
        model = self.model()
        model.recurrent = True
        model.CONV_WIDTH = 3
        dk, _ = self.kitchen(periods=3)
        policy = RecordingRecurrentPolicy()
        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        dk.do_predict = np.ones(3, dtype=np.int_)
        invalid = model.rl_model_predict(pd.DataFrame({"f": [np.nan, 1.0, 1.0]}), dk, policy)

        self.assertEqual(len(invalid), 3)
        self.assertEqual(list(invalid.columns), ["&-action"])
        self.assertTrue(invalid["&-action"].iloc[:2].isna().all())
        self.assertEqual(invalid["&-action"].iloc[2], 0.0)
        self.assertEqual(int(dk.do_predict[-1]), 0)
        self.assertFalse(dk.__dict__["_reforcexy_prediction_produced"].any())

        dk.do_predict = np.ones(3, dtype=np.int_)
        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        self.assertTrue(policy.episode_starts[-1].all())

    def test_date_gap_resets_frame_and_episode_state(self):
        model = self.model()
        model.recurrent = True
        model.CONV_WIDTH = 3
        dates = pd.to_datetime(
            [
                "2026-01-01 00:00",
                "2026-01-01 00:05",
                "2026-01-01 00:10",
                "2026-01-01 00:40",
                "2026-01-01 00:45",
                "2026-01-01 00:50",
            ],
            utc=True,
        )
        dk = SimpleNamespace(
            pair="BTC/USDT",
            label_list=["&-action"],
            data_dictionary={"prediction_dates": pd.DataFrame({"date": dates})},
        )
        dk.do_predict = np.ones(6, dtype=np.int_)
        policy = RecordingRecurrentPolicy()

        result = model.rl_model_predict(pd.DataFrame({"f": np.arange(6.0)}), dk, policy)

        self.assertEqual(len(policy.observations), 2)
        self.assertEqual(len(policy.episode_starts), 2)
        self.assertTrue(policy.episode_starts[0].all())
        self.assertTrue(policy.episode_starts[1].all())
        np.testing.assert_array_equal(dk.do_predict, np.array([0, 0, 1, 0, 0, 1]))
        self.assertEqual(result["&-action"].tolist()[2], 0.0)
        self.assertTrue(result["&-action"].iloc[:2].isna().all())

    def test_action_masks_only_passed_when_inference_masking(self):
        model = self.model()
        model.recurrent = False
        model.CONV_WIDTH = 3
        model.action_masking = True
        model.inference_masking = True
        dk, _ = self.kitchen(periods=3)
        masked = RecordingRecurrentPolicy()
        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, masked)

        expected_long = np.array([True, False, True, False, False], dtype=np.bool_)
        np.testing.assert_array_equal(masked.masks[-1], expected_long)
        np.testing.assert_array_equal(
            ReforceXY.get_action_masks(can_short=True, position=Positions.Long),
            expected_long,
        )
        expected_neutral = np.array([True, True, False, True, False], dtype=np.bool_)
        np.testing.assert_array_equal(
            ReforceXY.get_action_masks(can_short=True, position=Positions.Neutral),
            expected_neutral,
        )

        model.inference_masking = False
        plain = RecordingRecurrentPolicy()
        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, plain)

        self.assertIsNone(plain.masks[-1])

    def test_frame_stacking_pads_missing_frames_with_zero_columns(self):
        model = self.model()
        model.recurrent = False
        model.frame_stacking = 3
        model.CONV_WIDTH = 3
        dk, _ = self.kitchen(periods=3)
        policy = RecordingRecurrentPolicy()

        model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        observations = policy.observations[-1]
        self.assertEqual(observations.shape, (1, 3, 3))
        np.testing.assert_array_equal(
            observations[0], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
        )

    def test_produced_flag_flips_only_after_prediction(self):
        model = self.model()
        model.recurrent = False
        model.CONV_WIDTH = 3
        dk, _ = self.kitchen(periods=3)
        seen = []

        class Probe(ScriptedPolicy):
            def predict(self, observation, **kwargs):
                seen.append(bool(dk.__dict__["_reforcexy_prediction_produced"][-1]))
                return super().predict(observation, **kwargs)

        model.rl_model_predict(
            pd.DataFrame({"f": np.arange(3.0)}), dk, Probe([Actions.Long_enter.value])
        )

        self.assertEqual(seen, [False])
        self.assertTrue(dk.__dict__["_reforcexy_prediction_produced"][-1])

    def test_prediction_log_messages(self):
        model = self.model()
        model.recurrent = True
        model.CONV_WIDTH = 3
        dk, _ = self.kitchen(periods=3)
        policy = RecordingRecurrentPolicy()

        with self.assertLogs(
            "ReforceXY.user_data.freqaimodels.ReforceXY", level="DEBUG"
        ) as captured:
            model.rl_model_predict(pd.DataFrame({"f": np.arange(3.0)}), dk, policy)

        lstm = [record for record in captured.records if "LSTM" in record.getMessage()]
        predicted = [
            record for record in captured.records if "predicted action" in record.getMessage()
        ]
        self.assertTrue(lstm)
        self.assertTrue(predicted)
        self.assertTrue(
            any("initializing new LSTM states" in record.getMessage() for record in lstm)
        )
        self.assertEqual(len(lstm), 2)
        self.assertEqual(len(predicted), 1)
        messages = [record.getMessage() for record in captured.records]
        kinds = [
            "init"
            if "initializing new LSTM states" in message
            else "predict"
            if "model.predict with LSTM" in message
            else "action"
            if "predicted action=" in message
            else "other"
            for message in messages
            if message.startswith("Predict")
        ]
        self.assertEqual(kinds, ["init", "predict", "action"])
        self.assertEqual(
            [record.levelname for record in captured.records],
            ["DEBUG"] * len(captured.records),
        )
        self.assertEqual(
            [record.funcName for record in predicted],
            ["rl_model_predict"] * len(predicted),
        )
        self.assertEqual(
            predicted[-1].getMessage(), "Predict [BTC/USDT]: predicted action=Neutral (0)"
        )
        self.assertTrue(all(record.levelno == logging.DEBUG for record in captured.records))

    def test_short_window_returns_nan_actions(self):
        model = self.model()
        model.recurrent = False
        dk = SimpleNamespace(pair="BTC/USDT", label_list=["&-action"], data_dictionary={})

        for width in (5, 0):
            with self.subTest(width=width):
                seed_cached_state(model)
                model.CONV_WIDTH = width
                result = model.rl_model_predict(
                    pd.DataFrame({"f": [1.0, 2.0]}), dk, RecordingPolicy()
                )
                self.assertEqual(len(result), 2)
                self.assertEqual(list(result.columns), ["&-action"])
                self.assertTrue(result["&-action"].isna().all())
                self.assertNotIn("BTC/USDT", model._lstm_states_cache)
                self.assertNotIn("BTC/USDT", model._frame_buffers)

    def test_invalid_dates_purge_cached_state(self):
        model = self.model()
        model.recurrent = False
        dk = SimpleNamespace(pair="BTC/USDT", label_list=["&-action"], data_dictionary={})
        seed_cached_state(model)

        model.rl_model_predict(pd.DataFrame({"f": [1.0]}), dk, RecordingPolicy())

        self.assertNotIn("BTC/USDT", model._lstm_states_cache)
        self.assertNotIn("BTC/USDT", model._frame_buffers)
