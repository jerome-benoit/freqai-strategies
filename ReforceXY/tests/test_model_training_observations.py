"""Regression contracts for learning eligibility, replay and temporal observations."""

import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from freqtrade.data.dataprovider import DataProvider
from freqtrade.enums import RunMode
from freqtrade.exceptions import DependencyException, OperationalException
from freqtrade.exchange import timeframe_to_seconds
from freqtrade.freqai.data_drawer import FEATURE_PIPELINE, METADATA, FreqaiDataDrawer
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from optuna import TrialPruned, create_study
from qa_support import PAIR, PROJECT_ROOT, QaTestCase, RecordingPolicy, model_config

from ReforceXY.user_data.freqaimodels.ReforceXY import Actions, MyRLEnv, ReforceXY


class TrainingObservationsTest(QaTestCase):
    def test_pairlist_free_training_costs_follow_each_pair_and_explicit_fee(self):
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            model = ReforceXY(config=config)
            model.live = True
            model.can_short = True
            self.addCleanup(model.close_envs)
            rates = {"BTC/USDT": 0.001, "ETH/USDT:USDT": 0.003}

            def get_fee(*, symbol):
                if config.get("fee") is not None:
                    raise AssertionError("Explicit costs must not query the exchange")
                return rates[symbol]

            provider = DataProvider(
                config, exchange=SimpleNamespace(get_fee=get_fee), pairlists=None
            )
            prices = pd.DataFrame({"open": [100.0] * 16})
            for has_provider, explicit in (
                (True, None),
                (True, 0.0),
                (True, 0.002),
                (False, 0.0),
                (False, 0.002),
            ):
                model.data_provider = provider if has_provider else None
                config["fee"] = explicit
                for pair, pair_fee in rates.items():
                    with self.subTest(provider=has_provider, explicit=explicit, pair=pair):
                        env = MyRLEnv(df=prices.copy(), prices=prices, **model.pack_env_dict(pair))
                        self.addCleanup(env.close)
                        env.reset()
                        env.step(Actions.Long_enter.value)
                        fee = pair_fee if explicit is None else explicit
                        expected = 1.0 / (1.0 + fee) ** 2 - 1.0
                        self.assertAlmostEqual(env.get_unrealized_profit(), expected)

    def test_missing_exchange_requires_costs_and_preserves_exchange_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            model = ReforceXY(config=config)
            model.live = True
            model.can_short = False
            self.addCleanup(model.close_envs)
            model.data_provider = DataProvider(config, exchange=None, pairlists=None)
            with self.assertRaises(OperationalException) as raised:
                model.pack_env_dict(PAIR)
            self.assertIn(PAIR, str(raised.exception))
            config["fee"] = 0.0
            prices = pd.DataFrame({"open": [100.0] * 16})
            env = MyRLEnv(df=prices.copy(), prices=prices, **model.pack_env_dict(PAIR))
            self.addCleanup(env.close)
            env.reset()
            env.step(Actions.Long_enter.value)
            self.assertEqual(env.get_unrealized_profit(), 0.0)
            config["fee"] = None
            error = OperationalException("exchange cost unavailable")

            def fail_fee(**kwargs):
                raise error

            model.data_provider = DataProvider(
                config, exchange=SimpleNamespace(get_fee=fail_fee), pairlists=None
            )
            with self.assertRaises(OperationalException) as raised:
                model.pack_env_dict(PAIR)
            self.assertIs(raised.exception, error)

    def test_dqn_eligibility_restart_and_chronology(self):
        for algorithm in ("DQN", "QRDQN"):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as temp:
                config = model_config(temp)
                info = config["freqai"]
                info["continual_learning"] = True
                info["feature_parameters"]["shuffle_after_split"] = True
                info["rl_config"]["model_type"] = algorithm
                info["model_training_parameters"] = {
                    "learning_starts": 0,
                    "buffer_size": 128,
                    "batch_size": 8,
                    "train_freq": 4,
                    "gradient_steps": 1,
                    "device": "cpu",
                    "policy_kwargs": {"net_arch": [8]},
                }
                model = ReforceXY(config=config)
                model.live = True
                model.can_short = False
                self.addCleanup(model.close_envs)
                frame = pd.DataFrame(
                    {
                        "date": pd.date_range("2026-01-01", periods=64, freq="5min", tz="UTC"),
                        "%-feature": np.sin(np.arange(64)),
                        "&-action": np.zeros(64),
                    }
                )
                for column in ("open", "high", "low", "close"):
                    frame[f"%-raw_{column}"] = 100 + np.arange(64) * 0.1
                dk = FreqaiDataKitchen(config, live=True, pair=PAIR)
                dk.data_path = Path(temp) / "initial"
                dk.model_filename = "cb_btc_initial"
                dk.label_list = ["&-action"]
                dk.training_features_list = [c for c in frame if c.startswith("%")]
                trained = model.train(frame, dk.pair, dk)
                np.testing.assert_allclose(
                    dk.data_dictionary["train_prices"]["open"], frame["%-raw_open"][:48]
                )
                model.dd.pair_dict[dk.pair] = {}
                model.dd.save_data(trained, dk.pair, dk)
                replay = trained.replay_buffer.observations.copy()
                size = trained.replay_buffer.size()
                self.assertGreater(size, 0)
                model.dd.model_dictionary[dk.pair] = trained
                model.dd.meta_data_dictionary.clear()
                direct_clone, _ = model._resolve_deployment_state(dk, dk.pair)
                self.assertEqual(direct_clone.replay_buffer.size(), size)
                np.testing.assert_array_equal(direct_clone.replay_buffer.observations, replay)
                direct_clone.replay_buffer.observations.flat[0] += 42
                np.testing.assert_array_equal(trained.replay_buffer.observations, replay)
                model.dd.model_dictionary.clear()
                restored = model.dd.load_data(dk.pair, dk)
                self.assertEqual(restored.replay_buffer.size(), 0)
                clone, _ = model._resolve_deployment_state(dk, dk.pair)
                self.assertEqual(clone.replay_buffer.size(), size)
                np.testing.assert_array_equal(clone.replay_buffer.observations, replay)
                clone.replay_buffer.observations.flat[0] += 42
                np.testing.assert_array_equal(trained.replay_buffer.observations, replay)
                self.assertEqual(restored.replay_buffer.size(), 0)
                self.assertIs(model.dd.load_data(dk.pair, dk), restored)
                compatible, pipeline = model._resolve_deployment_state(dk, dk.pair)
                previous_updates = compatible._n_updates
                continued_dk = FreqaiDataKitchen(config, live=True, pair=dk.pair)
                continued_dk.data_path = Path(temp) / "continued"
                continued_dk.data_path.mkdir()
                model.fit(
                    dk.data_dictionary,
                    continued_dk,
                    prices_train=dk.data_dictionary["train_prices"],
                    prices_test=dk.data_dictionary["test_prices"],
                    deployment_state=(compatible, pipeline),
                )
                self.assertGreater(compatible._n_updates, previous_updates)
                metadata_path = dk.data_path / f"{dk.model_filename}_{METADATA}.json"
                metadata = json.loads(metadata_path.read_text())
                current_generation = metadata[model._DEPLOYMENT_COORDINATE_MARKER_KEY]
                for legacy_generation in (
                    "chronological-frozen-pipelines-v2",
                    "chronological-frozen-pipelines-pbrs-v3",
                ):
                    metadata[model._DEPLOYMENT_COORDINATE_MARKER_KEY] = legacy_generation
                    metadata_path.write_text(json.dumps(metadata))
                    for cached in (False, True):
                        with self.subTest(
                            legacy_generation=legacy_generation, legacy_cached=cached
                        ):
                            model.dd.model_dictionary.clear()
                            model.dd.meta_data_dictionary.clear()
                            if cached:
                                inference = model.dd.load_data(dk.pair, dk)
                                action, _ = inference.predict(
                                    np.zeros(inference.observation_space.shape, dtype=np.float32),
                                    deterministic=True,
                                )
                                self.assertTrue(inference.action_space.contains(action))
                            with self.assertRaises(DependencyException):
                                model._resolve_deployment_state(dk, dk.pair)
                metadata[model._DEPLOYMENT_COORDINATE_MARKER_KEY] = current_generation
                metadata_path.write_text(json.dumps(metadata))
                model.dd.meta_data_dictionary.clear()
                model.dd.model_dictionary.clear()
                (dk.data_path / dk.data["reforcexy_replay"]).unlink()
                inference_model = model.dd.load_data(dk.pair, dk)
                self.assertIsNotNone(inference_model)
                model.continual_learning = False
                self.assertIsNone(model._resolve_deployment_state(dk, dk.pair))
                model.continual_learning = True
                with self.assertRaises(DependencyException):
                    model._resolve_deployment_state(dk, dk.pair)
                params = model.get_model_params()
                trial = create_study(direction="maximize").ask()
                for starts in (64, 50000):
                    with (
                        mock.patch.object(
                            model,
                            "get_optuna_params",
                            return_value={
                                **params,
                                "learning_starts": starts,
                                "buffer_size": 100000,
                            },
                        ),
                        self.assertRaises(TrialPruned),
                    ):
                        model.objective(
                            trial,
                            dk,
                            64,
                            dk.data_dictionary["train_prices"],
                            dk.data_dictionary["test_prices"],
                        )
                with mock.patch.object(model, "get_optuna_params", return_value=params):
                    score = model.objective(
                        trial,
                        dk,
                        64,
                        dk.data_dictionary["train_prices"],
                        dk.data_dictionary["test_prices"],
                    )
                self.assertTrue(np.isfinite(score))

    def test_backtest_rejects_future_archive_but_continues_from_earlier_saved_window(self):
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            info = config["freqai"]
            info["continual_learning"] = True
            info["rl_config"]["model_type"] = "DQN"
            info["model_training_parameters"] = {
                "learning_starts": 0,
                "buffer_size": 128,
                "batch_size": 8,
                "train_freq": 4,
                "gradient_steps": 1,
                "device": "cpu",
                "policy_kwargs": {"net_arch": [8]},
            }
            pair = PAIR

            def frame(day, feature_offset):
                values = np.arange(64)
                data = pd.DataFrame(
                    {
                        "date": pd.date_range(day, periods=64, freq="5min", tz="UTC"),
                        "%-feature": np.sin(values) + feature_offset,
                        "&-action": np.zeros(64),
                    }
                )
                for column in ("open", "high", "low", "close"):
                    data[f"%-raw_{column}"] = 100.0 + values * 0.1
                return data

            def kitchen(settings, data, *, live):
                dk = FreqaiDataKitchen(settings, live=live, pair=pair)
                timestamp = int(
                    (
                        data["date"].iloc[-1]
                        + pd.Timedelta(seconds=timeframe_to_seconds(settings["timeframe"]))
                    ).timestamp()
                )
                dk.set_paths(pair, timestamp)
                dk.set_new_model_names(pair, timestamp)
                dk.data_path.mkdir(parents=True, exist_ok=True)
                dk.label_list = ["&-action"]
                dk.training_features_list = [column for column in data if column.startswith("%")]
                return dk, timestamp

            source = ReforceXY(config=config)
            source.live = True
            source.can_short = False
            self.addCleanup(source.close_envs)
            future = frame("2026-02-01", 1000.0)
            future_dk, future_ts = kitchen(config, future, live=True)
            deployed = source.train(future, pair, future_dk)
            source.dd.get_pair_dict_info(pair)
            source.dd.pair_dict[pair]["trained_timestamp"] = future_ts
            source.dd.save_data(deployed, pair, future_dk)

            backtest_config = dict(config)
            backtest_config["runmode"] = RunMode.BACKTEST
            backtest_config["timerange"] = "20260101-20260105"
            backtest_config["config_files"] = [
                str(PROJECT_ROOT / "user_data" / "config-template.json")
            ]
            backtest = ReforceXY(config=backtest_config)
            backtest.live = False
            backtest.can_short = False
            self.addCleanup(backtest.close_envs)
            saved_timestamp = 0
            for day, offset, save_model in (
                ("2026-01-01", 0.0, False),
                ("2026-01-02", 10.0, True),
                ("2026-01-03", 20.0, False),
            ):
                training_frame = frame(day, offset)
                dk, timestamp = kitchen(backtest_config, training_frame, live=False)
                self.assertLess(timestamp, future_ts)
                self.assertFalse(backtest.model_exists(dk))
                trained = backtest.train(training_frame, pair, dk)
                transformed = dk.data_dictionary["train_features"]["%-feature"]
                if offset < 20.0:
                    self.assertAlmostEqual(transformed.min(), -1.0)
                    self.assertAlmostEqual(transformed.max(), 1.0)
                else:
                    self.assertGreater(transformed.min(), 2.0)
                backtest.dd.pair_dict[pair]["trained_timestamp"] = timestamp
                if save_model:
                    backtest.dd.save_data(trained, pair, dk)
                    saved_timestamp = timestamp
                else:
                    backtest.dd.save_metadata(dk)

            self.assertGreater(saved_timestamp, 0)
            seconds_config = dict(backtest_config)
            seconds_config["timeframe"] = "10s"
            seconds = ReforceXY(config=seconds_config)
            seconds.live = False
            seconds.can_short = False
            self.addCleanup(seconds.close_envs)
            seconds.training_timerange = SimpleNamespace(stopts=saved_timestamp + 10)
            boundary = frame("2026-01-02", 20.0)
            boundary["date"] = pd.date_range(
                end=pd.Timestamp(saved_timestamp, unit="s", tz="UTC"),
                periods=len(boundary),
                freq="10s",
            )
            boundary_dk, boundary_timestamp = kitchen(seconds_config, boundary, live=False)
            self.assertEqual(boundary_timestamp, saved_timestamp + 10)
            seconds.train(boundary, pair, boundary_dk)
            transformed = boundary_dk.data_dictionary["train_features"]["%-feature"]
            self.assertGreater(transformed.min(), 2.0)

    def test_backtest_archive_continuation_preserves_explicit_cpu_placement(self):
        for algorithm in ("DQN", "QRDQN"):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as temp:
                config = model_config(temp)
                info = config["freqai"]
                info["continual_learning"] = True
                info["data_split_parameters"]["test_size"] = 0
                info["rl_config"]["model_type"] = algorithm
                info["model_training_parameters"] = {
                    "learning_starts": 0,
                    "buffer_size": 256,
                    "batch_size": 8,
                    "train_freq": 4,
                    "gradient_steps": 1,
                    "device": "cpu",
                    "policy_kwargs": {"net_arch": [8]},
                }
                owner = ReforceXY(config=config)
                owner.live = True
                owner.can_short = False
                self.addCleanup(owner.close_envs)
                values = np.arange(64)
                frame = pd.DataFrame(
                    {
                        "date": pd.date_range("2026-01-01", periods=64, freq="5min", tz="UTC"),
                        "%-feature": np.sin(values),
                        "&-action": np.zeros(64),
                    }
                )
                for column in ("open", "high", "low", "close"):
                    frame[f"%-raw_{column}"] = 100.0 + values * 0.1
                dk = FreqaiDataKitchen(config, live=True, pair=PAIR)
                timestamp = int((frame["date"].iloc[-1] + pd.Timedelta(minutes=5)).timestamp())
                dk.set_paths(dk.pair, timestamp)
                dk.set_new_model_names(dk.pair, timestamp)
                dk.training_features_list = [column for column in frame if column.startswith("%")]
                dk.label_list = ["&-action"]
                trained = owner.train(frame, dk.pair, dk)
                owner.dd.get_pair_dict_info(dk.pair)
                owner.dd.pair_dict[dk.pair]["trained_timestamp"] = timestamp
                owner.dd.save_data(trained, dk.pair, dk)

                owner.live = False
                current = copy.copy(dk)
                current.live = False
                current.data_path = Path(temp) / "continued"
                current.data_path.mkdir()
                restored, pipeline = owner._resolve_deployment_state(
                    current, dk.pair, as_of_ts=timestamp + 300
                )
                self.assertEqual(restored.device.type, "cpu")
                self.assertTrue(
                    all(value.device.type == "cpu" for value in restored.policy.parameters())
                )
                self.assertEqual(restored.replay_buffer.device, restored.device)
                sample = restored.replay_buffer.sample(1)
                replay_tensors = (
                    sample.observations,
                    sample.actions,
                    sample.next_observations,
                    sample.dones,
                    sample.rewards,
                )
                self.assertTrue(all(value.device.type == "cpu" for value in replay_tensors))
                action, _ = restored.predict(sample.observations.cpu().numpy(), deterministic=True)
                self.assertTrue(restored.action_space.contains(action[0]))
                previous_updates = restored._n_updates
                previous_parameters = [
                    value.detach().cpu().numpy().copy() for value in restored.policy.parameters()
                ]
                owner.fit(
                    dk.data_dictionary,
                    current,
                    prices_train=dk.data_dictionary["train_prices"],
                    prices_test=dk.data_dictionary["test_prices"],
                    deployment_state=(restored, pipeline),
                )
                self.assertGreater(restored._n_updates, previous_updates)
                self.assertEqual(restored.device.type, "cpu")
                self.assertTrue(
                    any(
                        not np.array_equal(before, after.detach().cpu().numpy())
                        for before, after in zip(
                            previous_parameters, restored.policy.parameters(), strict=True
                        )
                    )
                )

    def test_backtest_continuation_binds_policy_pipeline_and_replay_to_the_artifact(self):
        for algorithm in ("DQN", "QRDQN"):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as temp:

                def deployment(algorithm, day, offset, seed, gamma, reward):
                    config = model_config(temp)
                    info = config["freqai"]
                    info["identifier"] = f"artifact-{algorithm}-{seed}"
                    info["continual_learning"] = True
                    info["rl_config"]["model_type"] = algorithm
                    info["model_training_parameters"] = {
                        "learning_starts": 0,
                        "buffer_size": 128,
                        "batch_size": 8,
                        "train_freq": 4,
                        "gradient_steps": 1,
                        "device": "cpu",
                        "seed": seed,
                        "gamma": gamma,
                        "policy_kwargs": {"net_arch": [8]},
                    }
                    owner = ReforceXY(config=config)
                    owner.live = True
                    owner.can_short = False
                    self.addCleanup(owner.close_envs)
                    values = np.arange(64)
                    frame = pd.DataFrame(
                        {
                            "date": pd.date_range(day, periods=64, freq="5min", tz="UTC"),
                            "%-feature": np.sin(values) + offset,
                            "&-action": np.zeros(64),
                        }
                    )
                    for column in ("open", "high", "low", "close"):
                        frame[f"%-raw_{column}"] = 100.0 + values * 0.1
                    dk = FreqaiDataKitchen(config, live=True, pair=PAIR)
                    timestamp = int((frame["date"].iloc[-1] + pd.Timedelta(minutes=5)).timestamp())
                    dk.set_paths(dk.pair, timestamp)
                    dk.set_new_model_names(dk.pair, timestamp)
                    dk.label_list = ["&-action"]
                    dk.training_features_list = [c for c in frame if c.startswith("%")]
                    model = owner.train(frame, dk.pair, dk)
                    observation = np.full(
                        (model.n_envs, *model.observation_space.shape),
                        0.125,
                        dtype=np.float32,
                    )
                    model.replay_buffer.add(
                        observation,
                        observation + 0.125,
                        np.zeros((model.n_envs, 1), dtype=np.int64),
                        np.full(model.n_envs, reward),
                        np.zeros(model.n_envs, dtype=bool),
                        [{} for _ in range(model.n_envs)],
                    )
                    owner.dd.get_pair_dict_info(dk.pair)
                    owner.dd.pair_dict[dk.pair]["trained_timestamp"] = timestamp
                    owner.dd.save_data(model, dk.pair, dk)
                    return owner, dk, model, frame

                owner, saved, model, frame = deployment(
                    algorithm, "2026-01-01", 0.0, 42, 0.95, 17.0
                )
                future, future_dk, future_model, _ = deployment(
                    algorithm, "2026-02-01", 1000.0, 43, 0.8, 29.0
                )
                pair = saved.pair
                saved_cache = owner.dd.meta_data_dictionary[pair]
                future_cache = future.dd.meta_data_dictionary[pair]
                probe = frame[saved.training_features_list]
                expected_features = saved.feature_pipeline.transform(probe)[0]
                self.assertFalse(
                    np.allclose(
                        expected_features, future_cache[FEATURE_PIPELINE].transform(probe)[0]
                    )
                )
                expected_policy = {
                    name: value.detach().cpu().numpy().copy()
                    for name, value in model.policy.state_dict().items()
                }
                size = model.replay_buffer.size()
                expected_replay = {
                    name: getattr(model.replay_buffer, name)[:size].copy()
                    for name in ("observations", "next_observations", "actions", "rewards", "dones")
                }
                cached_empty = owner.MODELCLASS.load(
                    future_dk.data_path / f"{future_dk.model_filename}_model"
                )
                self.assertEqual(cached_empty.replay_buffer.size(), 0)
                cached_old = owner.MODELCLASS.load(
                    saved.data_path / f"{saved.model_filename}_model"
                )
                cached_old.replay_buffer = copy.deepcopy(future_model.replay_buffer)
                owner.live = False
                current_config = {
                    **owner.config,
                    "runmode": RunMode.BACKTEST,
                    "timerange": "20260101-20260105",
                    "config_files": [str(PROJECT_ROOT / "user_data" / "config-template.json")],
                }
                current = FreqaiDataKitchen(current_config, live=False, pair=pair)
                current.training_features_list = saved.training_features_list.copy()
                current.label_list = saved.label_list.copy()
                cutoff = int(pd.Timestamp("2026-01-03", tz="UTC").timestamp())
                owner.dd.pair_dict[pair]["trained_timestamp"] = future.dd.pair_dict[pair][
                    "trained_timestamp"
                ]
                previous = copy.deepcopy(owner.dd.pair_dict[pair])
                for name, cached_model, cached in (
                    ("future", future_model, future_cache),
                    ("metadata_only", None, future_cache),
                    ("empty_replay", cached_empty, saved_cache),
                    ("future_replay", cached_old, saved_cache),
                ):
                    with self.subTest(cache=name):
                        owner.dd.model_dictionary = (
                            {pair: cached_model} if cached_model is not None else {}
                        )
                        owner.dd.meta_data_dictionary = {pair: cached}
                        restored, pipeline = owner._resolve_deployment_state(
                            current, pair, as_of_ts=cutoff
                        )
                        self.assertEqual(restored.gamma, model.gamma)
                        for parameter, expected in expected_policy.items():
                            np.testing.assert_array_equal(
                                restored.policy.state_dict()[parameter].detach().cpu().numpy(),
                                expected,
                            )
                        np.testing.assert_allclose(pipeline.transform(probe)[0], expected_features)
                        self.assertEqual(restored.replay_buffer.size(), size)
                        self.assertEqual(restored.replay_buffer.pos, model.replay_buffer.pos)
                        self.assertEqual(restored.replay_buffer.device, restored.device)
                        for field, expected in expected_replay.items():
                            np.testing.assert_array_equal(
                                getattr(restored.replay_buffer, field)[:size], expected
                            )
                        self.assertEqual(owner.dd.pair_dict[pair], previous)
                        self.assertIs(owner.dd.meta_data_dictionary[pair], cached)
                        if cached_model is not None:
                            self.assertIs(owner.dd.model_dictionary[pair], cached_model)

                owner.dd.model_dictionary = {pair: future_model}
                owner.dd.meta_data_dictionary = {pair: future_cache}
                (saved.data_path / saved.data["reforcexy_replay"]).unlink()
                with self.assertRaises(DependencyException):
                    owner._resolve_deployment_state(current, pair, as_of_ts=cutoff)
                self.assertIs(owner.dd.model_dictionary[pair], future_model)

    def test_provenance_does_not_change_other_drawers(self):
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            model = ReforceXY(config=config)
            self.addCleanup(model.close_envs)
            drawer = FreqaiDataDrawer(Path(temp), config)
            pair = PAIR
            date = pd.Timestamp("2026-01-01", tz="UTC")
            drawer.historic_predictions[pair] = pd.DataFrame(
                {
                    "date_pred": [date],
                    "&-action": [1.0],
                    "do_predict": [1],
                    "close_price": [100.0],
                }
            )
            candles = pd.DataFrame({"date": [date, date + pd.Timedelta(minutes=5)]})
            drawer.set_initial_return_values(pair, pd.DataFrame({"&-action": [99.0]}), candles)
            self.assertNotIn("_freqai_strategies_produced", drawer.historic_predictions[pair])
            self.assertNotIn(
                "_freqai_strategies_produced",
                drawer.attach_return_values_to_return_dataframe(pair, candles),
            )

    def test_resolve_model_params_covers_hyperopt_disabled_and_fallback_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = ReforceXY(config=model_config(temp))
            self.addCleanup(owner.close_envs)
            dk_stub = SimpleNamespace(pair=PAIR)
            owner.hyperopt = False
            self.assertEqual(
                owner._resolve_model_params(dk_stub, 0, None, None), owner.get_model_params()
            )
            owner.hyperopt = True
            with mock.patch.object(owner, "optimize", return_value=None) as optimize:
                self.assertEqual(
                    owner._resolve_model_params(dk_stub, 0, None, None), owner.get_model_params()
                )
            optimize.assert_called_once()
            with mock.patch.object(owner, "optimize", return_value={"gamma": 0.9}):
                self.assertEqual(
                    owner._resolve_model_params(dk_stub, 0, None, None), {"gamma": 0.9}
                )

    def test_teardown_after_training_ends_progressbar_and_closes_env(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = ReforceXY(config=model_config(temp))
            self.addCleanup(owner.close_envs)
            progressbar = mock.Mock()
            owner.progressbar_callback = progressbar
            model = SimpleNamespace(env=SimpleNamespace(close=mock.Mock()))
            owner._teardown_after_training(model)
            progressbar.on_training_end.assert_called_once()
            model.env.close.assert_called_once()

    def test_prune_infeasible_params_rejects_impossible_combinations(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = ReforceXY(config=model_config(temp))
            self.addCleanup(owner.close_envs)
            owner.model_type = "PPO"
            owner.n_envs = 4
            with self.assertRaises(TrialPruned):
                owner._prune_infeasible_params({"n_steps": 64, "batch_size": 7}, "s", 100)
            with self.assertRaises(TrialPruned):
                owner._prune_infeasible_params({"n_steps": 32, "batch_size": 7}, "s", 1000)
            owner.model_type = "DQN"
            with self.assertRaises(TrialPruned):
                owner._prune_infeasible_params(
                    {
                        "gradient_steps": 0,
                        "batch_size": 8,
                        "buffer_size": 100,
                        "learning_starts": 10,
                    },
                    "s",
                    100,
                )
            with self.assertRaises(TrialPruned):
                owner._prune_infeasible_params(
                    {
                        "gradient_steps": 4,
                        "batch_size": 32,
                        "buffer_size": 100,
                        "learning_starts": 10,
                    },
                    "s",
                    100,
                )
            with self.assertRaises(TrialPruned):
                owner._prune_infeasible_params(
                    {
                        "gradient_steps": 4,
                        "batch_size": 8,
                        "buffer_size": 100,
                        "learning_starts": 200,
                    },
                    "s",
                    100,
                )

    def test_finalize_trial_outcome_raises_and_returns_best_reward(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = ReforceXY(config=model_config(temp))
            self.addCleanup(owner.close_envs)
            owner.optuna_eval_callback = SimpleNamespace(is_pruned=False, best_mean_reward=1.5)
            self.assertEqual(owner._finalize_trial_outcome("s", False), 1.5)
            with self.assertRaises(TrialPruned):
                owner._finalize_trial_outcome("s", True)
            owner.optuna_eval_callback = SimpleNamespace(is_pruned=True, best_mean_reward=2.0)
            with self.assertRaises(TrialPruned):
                owner._finalize_trial_outcome("s", False)

    def test_train_trial_handles_nan_errors_updates_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = ReforceXY(config=model_config(temp))
            self.addCleanup(owner.close_envs)
            owner.activate_tensorboard = True
            owner.progressbar_callback = mock.Mock()
            owner.optuna_eval_callback = SimpleNamespace(
                is_pruned=False,
                use_masking=False,
                best_mean_reward=0.0,
                update_best_reward=mock.Mock(),
            )
            trial = SimpleNamespace(number=0)
            dk = SimpleNamespace(
                data_path=Path(temp),
                data_dictionary={
                    "train_features": pd.DataFrame(),
                    "test_features": pd.DataFrame(),
                },
            )
            train_env = mock.Mock()
            eval_env = mock.Mock()

            def run_trial(learn_error=None, model_extra=None, increments_updates=True):
                class _TrialModel:
                    learning_starts = 0
                    _n_updates = 0

                    def __init__(self, *args, **kwargs):
                        for key, value in (model_extra or {}).items():
                            setattr(self, key, value)

                    def learn(self, **kwargs):
                        if learn_error is not None:
                            raise learn_error
                        if increments_updates:
                            self._n_updates = 1

                with (
                    mock.patch.object(
                        owner,
                        "_get_train_and_eval_environments",
                        return_value=(train_env, eval_env),
                    ),
                    mock.patch.object(owner, "MODELCLASS", _TrialModel),
                    mock.patch.object(ReforceXY, "_align_model_budget", return_value=100),
                    mock.patch.object(owner, "get_eval_freq", return_value=10),
                    mock.patch.object(owner, "get_callbacks", return_value=[]),
                ):
                    return owner._train_trial(
                        {"n_steps": 8},
                        "s",
                        trial,
                        dk,
                        100,
                        pd.DataFrame(),
                        pd.DataFrame(),
                    )

            for error in (
                AssertionError("nan"),
                ValueError("nan"),
                FloatingPointError("nan"),
                RuntimeError("nan"),
            ):
                with self.subTest(error=type(error).__name__):
                    self.assertTrue(run_trial(learn_error=error))
            plain_value_error = ValueError("boom")
            plain_runtime_error = RuntimeError("boom")
            replay_buffer = mock.Mock()
            with self.subTest(error="ValueError-plain"), self.assertRaises(ValueError):
                run_trial(learn_error=plain_value_error)
            with self.subTest(error="RuntimeError-plain"), self.assertRaises(RuntimeError):
                run_trial(learn_error=plain_runtime_error)
            with self.subTest(error="off-policy-without-learning"), self.assertRaises(TrialPruned):
                run_trial(model_extra={"replay_buffer": replay_buffer}, increments_updates=False)
            with (
                self.subTest(error="happy"),
                mock.patch(
                    "ReforceXY.user_data.freqaimodels.ReforceXY.evaluate_policy",
                    return_value=(1.25, None),
                ),
            ):
                self.assertFalse(run_trial())
            owner.optuna_eval_callback.is_pruned = True
            with self.subTest(error="pruned-skips-final-evaluation"):
                self.assertFalse(run_trial())
            owner.optuna_eval_callback.update_best_reward.assert_called_once_with(1.25, mock.ANY)
            self.assertEqual(train_env.close.call_count, 9)
            self.assertEqual(eval_env.close.call_count, 9)

    def test_resolve_best_checkpoint_returns_none_when_archive_unreadable(self):
        with tempfile.TemporaryDirectory() as temp:
            owner = ReforceXY(config=model_config(temp))
            self.addCleanup(owner.close_envs)
            owner.eval_callback = SimpleNamespace(best_mean_reward=1.0)
            archive = Path(temp) / "best_model.zip"
            archive.write_bytes(b"not a zip archive")
            with mock.patch.object(owner, "MODELCLASS") as model_class:
                model_class.load.side_effect = OSError("corrupt archive")
                resolved = owner._resolve_best_checkpoint(PAIR, archive, None)
            self.assertIsNone(resolved)

    def test_fit_live_predictions_skips_valueless_label_columns(self):
        pair = PAIR
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            config["freqai"]["fit_live_predictions_candles"] = 3
            model = ReforceXY(config=config)
            model.live = False
            self.addCleanup(model.close_envs)
            model.dd.historic_predictions[pair] = pd.DataFrame(
                {
                    "&-action": pd.Series(["a", "b"], dtype=object),
                    "&-s_close": [1.0, 3.0],
                }
            )
            dk = SimpleNamespace(
                data={}, label_list=["&-action", "&-s_close", "&-missing"], unique_class_list=[]
            )
            model.fit_live_predictions(dk, pair)
            # An all-NaN object column carries no finite statistics; missing columns are skipped.
            self.assertEqual(dk.data["labels_mean"], {"&-s_close": 2.0})
            self.assertEqual(dk.data["labels_std"], {"&-s_close": 1.0})

    def test_transform_split_rejects_row_misalignment(self):
        model = ReforceXY.__new__(ReforceXY)
        features = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
        labels = pd.DataFrame({"&-action": [1.0, 2.0, 3.0]})
        weights = np.array([1.0, 1.0, 1.0])
        dk = SimpleNamespace(
            pair=PAIR,
            feature_pipeline=SimpleNamespace(
                fit_transform=lambda f, lbl, w: (f.iloc[:2], lbl.iloc[:2], w[:2]),
                transform=lambda f, lbl, w: (f.iloc[:2], lbl.iloc[:2], w[:2]),
            ),
        )
        data = {
            "train_features": features,
            "train_labels": labels,
            "train_weights": weights,
        }
        with self.assertRaises(DependencyException):
            model._transform_split("train", data, dk, None)

    def test_augment_train_features_fits_the_noise_step(self):
        model = ReforceXY.__new__(ReforceXY)
        transformer = mock.MagicMock()
        transformer.fit_transform.return_value = (np.zeros((2, 1)), None, None, None)
        dk = SimpleNamespace(feature_pipeline=SimpleNamespace(steps=[("noise", transformer)]))
        transformed = pd.DataFrame({"a": [1.0, 2.0]})
        result = model._augment_train_features(transformed, dk)
        transformer.fit_transform.assert_called_once()
        pd.testing.assert_frame_equal(result, pd.DataFrame({"a": [0.0, 0.0]}))

    def test_native_bootstrap_append_and_restart_provenance(self):
        pair = PAIR
        marker = "_freqai_strategies_produced"
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            config["freqai"]["fit_live_predictions_candles"] = 3
            model = ReforceXY(config=config)
            model.live = True
            self.addCleanup(model.close_envs)
            dates = pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC")
            strat_df = pd.DataFrame(
                {"date": dates, "high": [101.0] * 4, "low": [99.0] * 4, "close": [100.0] * 4}
            )
            dk = SimpleNamespace(
                data={"extra_returns_per_train": {}}, label_list=["&-action"], unique_class_list=[]
            )
            bootstrap = pd.DataFrame({"&-action": [21.0, 22.0, 23.0, 24.0]})
            model.set_initial_historic_predictions(bootstrap, dk, pair, strat_df)
            model.dd.set_initial_return_values(pair, bootstrap, strat_df)
            self.assertEqual(model.dd.historic_predictions[pair][marker].tolist(), [False] * 4)
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 0.0)
            returned = model.dd.attach_return_values_to_return_dataframe(pair, strat_df)
            self.assertNotIn(marker, returned)

            # Native same-candle append overwrites a bootstrap candle. A rejected
            # prediction is nevertheless produced and must enter the statistics.
            dk.__dict__["_reforcexy_prediction_produced"] = np.array([True])
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [3.0]}), np.array([0]), dk, strat_df
            )
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 3.0)
            dk.__dict__["_reforcexy_prediction_produced"] = np.array([False])
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [0.0]}), np.array([0]), dk, strat_df
            )
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 0.0)
            self.assertFalse(model.dd.historic_predictions[pair][marker].iloc[-1])
            dk.__dict__["_reforcexy_prediction_produced"] = np.array([True])
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [3.0]}), np.array([0]), dk, strat_df
            )
            self.assertNotIn(
                marker, model.dd.attach_return_values_to_return_dataframe(pair, strat_df)
            )

            future = pd.date_range(dates[-1] + pd.Timedelta(minutes=5), periods=3, freq="5min")
            resumed = pd.concat(
                [
                    strat_df,
                    pd.DataFrame(
                        {
                            "date": future,
                            "high": [101.0] * 3,
                            "low": [99.0] * 3,
                            "close": [100.0] * 3,
                        }
                    ),
                ],
                ignore_index=True,
            )
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [9.0]}), np.array([1]), dk, resumed
            )
            history = model.dd.historic_predictions[pair]
            self.assertEqual(history[marker].tolist(), [False] * 3 + [True, False, False, True])
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 6.0)
            self.assertNotIn(
                marker, model.dd.attach_return_values_to_return_dataframe(pair, resumed)
            )
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [99.0]}), np.array([2]), dk, resumed
            )
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 3.0)
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [9.0]}), np.array([1]), dk, resumed
            )
            self.assertEqual(len(model.dd.historic_predictions[pair]), len(resumed))
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 6.0)
            before_older = model.dd.historic_predictions[pair].copy(deep=True)
            dk.__dict__["_reforcexy_prediction_produced"] = np.array([False])
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [99.0]}), np.array([0]), dk, strat_df
            )
            pd.testing.assert_frame_equal(model.dd.historic_predictions[pair], before_older)
            dk.__dict__["_reforcexy_prediction_produced"] = np.array([True])

            model.dd.save_historic_predictions_to_disk()
            restored = ReforceXY(config=config)
            restored.live = True
            self.addCleanup(restored.close_envs)
            self.assertTrue(restored.dd.load_historic_predictions_from_disk())
            self.assertEqual(
                restored.dd.historic_predictions[pair][marker].tolist(), history[marker].tolist()
            )
            restored.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 6.0)
            self.assertNotIn(
                marker, restored.dd.attach_return_values_to_return_dataframe(pair, resumed)
            )

    def test_native_schema_extension_and_restart_preserve_unknown_metadata(self):
        pair = PAIR
        marker = "_freqai_strategies_produced"
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            config["freqai"]["fit_live_predictions_candles"] = 6
            model = ReforceXY(config=config)
            model.live = True
            self.addCleanup(model.close_envs)
            dates = pd.date_range("2026-01-01", periods=6, freq="5min", tz="UTC")
            candles = pd.DataFrame(
                {
                    "date": dates,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                }
            )
            model.dd.historic_predictions[pair] = pd.DataFrame(
                {
                    "date_pred": dates[:4],
                    "&-action": [0.0, 7.0, 99.0, 88.0],
                    "do_predict": [0, 1, 0, 2],
                    "high_price": 101.0,
                    "low_price": 99.0,
                    "close_price": 100.0,
                    marker: [True, False, np.nan, np.nan],
                    "existing_metric": [0.0, np.nan, 2.0, 3.0],
                }
            )
            dk = FreqaiDataKitchen(config, live=True, pair=pair)
            dk.label_list = ["&-action", "&-new_label"]
            dk.unique_class_list = ["class_probability"]
            dk.data["labels_mean"] = dict.fromkeys(dk.label_list + dk.unique_class_list, 0.0)
            dk.data["labels_std"] = dict.fromkeys(dk.label_list + dk.unique_class_list, 0.0)
            dk.data["extra_returns_per_train"] = {
                "new_metric": 12.0,
                "python_flag": True,
                "numpy_flag": np.bool_(False),
            }
            dk.__dict__["_reforcexy_prediction_produced"] = np.array([True])
            model.dd.append_model_predictions(
                pair,
                pd.DataFrame(
                    {
                        "&-action": [0.0],
                        "&-new_label": [2.0],
                        "class_probability": [0.75],
                    }
                ),
                np.array([0]),
                dk,
                candles.iloc[:5],
            )
            history = model.dd.historic_predictions[pair]
            for column in (
                "new_metric",
                "python_flag",
                "numpy_flag",
                "&-action_mean",
                "&-action_std",
                "&-new_label",
                "&-new_label_mean",
                "&-new_label_std",
                "class_probability",
                "class_probability_mean",
                "class_probability_std",
            ):
                self.assertTrue(history[column].iloc[:4].isna().all(), column)
            self.assertEqual(history["new_metric"].iloc[-1], 12.0)
            self.assertNotIn("DI_values", history)
            self.assertIsInstance(history["python_flag"].iloc[-1], (bool, np.bool_))
            self.assertIsInstance(history["numpy_flag"].iloc[-1], (bool, np.bool_))
            self.assertEqual(history["python_flag"].dtype, object)
            self.assertEqual(history["numpy_flag"].dtype, object)
            self.assertEqual(history[marker].iloc[:2].tolist(), [True, False])
            self.assertTrue(pd.isna(history[marker].iloc[2]))
            self.assertFalse(history[marker].iloc[3])
            model.dd.save_historic_predictions_to_disk()
            restarted = ReforceXY(config=config)
            restarted.live = True
            self.addCleanup(restarted.close_envs)
            restarted.dd.set_initial_return_values(
                pair, pd.DataFrame({"&-action": np.zeros(6)}), candles
            )
            restored = restarted.dd.historic_predictions[pair]
            self.assertTrue(restored["new_metric"].iloc[:4].isna().all())
            self.assertEqual(restored["new_metric"].iloc[4], 12.0)
            for column, expected in (("python_flag", True), ("numpy_flag", False)):
                self.assertTrue(restored[column].iloc[:4].isna().all())
                self.assertEqual(restored[column].dtype, object)
                self.assertIsInstance(restored[column].iloc[4], (bool, np.bool_))
                self.assertEqual(restored[column].iloc[4], expected)
            self.assertEqual(restored["existing_metric"].iloc[0], 0.0)
            self.assertTrue(pd.isna(restored["existing_metric"].iloc[1]))
            self.assertTrue(pd.isna(restored[marker].iloc[2]))
            self.assertEqual(
                restored[marker].iloc[[0, 1, 3, 4, 5]].tolist(), [True, False, False, True, False]
            )
            restarted.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 0.0)

    def test_native_expiration_ignores_stale_production_and_resume_records_real_zero(self):
        pair = PAIR
        marker = "_freqai_strategies_produced"
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            config["freqai"]["fit_live_predictions_candles"] = 3
            model = ReforceXY(config=config)
            model.live = True
            model.can_short = False
            model.get_state_info = lambda pair: (0.5, 0.0, 0)
            self.addCleanup(model.close_envs)
            dk = FreqaiDataKitchen(config, live=True, pair=pair)
            dk.label_list = ["&-action"]
            dk.unique_class_list = []
            dk.data["extra_returns_per_train"] = {}
            dates = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
            candles = pd.DataFrame(
                {
                    "date": dates,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                }
            )
            model.set_initial_historic_predictions(
                pd.DataFrame({"&-action": [0.0]}), dk, pair, candles.iloc[:1]
            )
            model.dd.set_initial_return_values(
                pair, pd.DataFrame({"&-action": [0.0]}), candles.iloc[:1]
            )
            dk.data["labels_mean"] = {"&-action": 0.0}
            dk.data["labels_std"] = {"&-action": 0.0}
            model.dd.append_model_predictions(
                pair, pd.DataFrame({"&-action": [4.0]}), np.array([0]), dk, candles.iloc[:1]
            )
            dk.__dict__["_reforcexy_prediction_produced"] = np.ones(7, dtype=bool)
            config["freqai"]["expiration_hours"] = 1
            model.dk = dk
            with mock.patch.object(
                model, "predict", side_effect=AssertionError("expired inference")
            ):
                model.build_strategy_return_arrays(candles.iloc[:2], dk, pair, 0)
            self.assertEqual(dk.return_dataframe["do_predict"].iloc[-1], 2)
            self.assertEqual(dk.return_dataframe["&-action"].iloc[-1], 0.0)
            self.assertFalse(model.dd.historic_predictions[pair][marker].iloc[-1])
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 4.0)

            def resume(frame, kitchen, **kwargs):
                policy = RecordingPolicy()
                kitchen.do_predict = np.zeros(len(frame), dtype=int)
                prediction = model.rl_model_predict(pd.DataFrame({"f": [1.0]}), kitchen, policy)
                self.assertEqual(len(policy.observations), 1)
                return prediction, kitchen.do_predict

            with (
                mock.patch.object(dk, "check_if_model_expired", return_value=False),
                mock.patch.object(model, "predict", side_effect=resume),
            ):
                model.build_strategy_return_arrays(candles, dk, pair, 0)
            self.assertTrue(model.dd.historic_predictions[pair][marker].iloc[-1])
            self.assertEqual(model.dd.historic_predictions[pair]["&-action"].iloc[-1], 0.0)
            model.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 2.0)

    def test_partially_marked_history_restores_provable_observations(self):
        pair = PAIR
        marker = "_freqai_strategies_produced"
        with tempfile.TemporaryDirectory() as temp:
            config = model_config(temp)
            config["freqai"]["fit_live_predictions_candles"] = 4
            source = ReforceXY(config=config)
            self.addCleanup(source.close_envs)
            dates = pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC")
            source.dd.historic_predictions[pair] = pd.DataFrame(
                {
                    "date_pred": dates,
                    "&-action": [7.0, 9.0, 99.0, 1000.0],
                    "&-action_mean": [0.0] * 4,
                    "&-action_std": [0.0] * 4,
                    "close_price": [100.0] * 4,
                    "high_price": [101.0] * 4,
                    "low_price": [99.0] * 4,
                    "do_predict": [1, 0, 2, 1],
                    marker: [np.nan, 1.0, np.nan, 0.0],
                }
            )
            source.dd.save_historic_predictions_to_disk()

            restarted = ReforceXY(config=config)
            restarted.live = True
            self.addCleanup(restarted.close_envs)
            dk = SimpleNamespace(
                data={"extra_returns_per_train": {}},
                label_list=["&-action"],
                unique_class_list=[],
                return_dataframe=pd.DataFrame(),
            )
            restarted.predict = lambda frame, kitchen, **kwargs: (
                pd.DataFrame({"&-action": np.ones(len(frame))}),
                np.ones(len(frame), dtype=int),
            )
            restarted.fit_live_predictions(dk, pair)
            self.assertEqual(dk.data["labels_mean"]["&-action"], 8.0)

            candles = pd.DataFrame(
                {"date": dates, "high": [101.0] * 4, "low": [99.0] * 4, "close": [100.0] * 4}
            )
            restarted.build_strategy_return_arrays(candles, dk, pair, 0)
            self.assertEqual(
                restarted.dd.historic_predictions[pair][marker].tolist(), [True, True, False, False]
            )

            next_candle = pd.DataFrame(
                {
                    "date": [dates[-1] + pd.Timedelta(minutes=5)],
                    "high": [101.0],
                    "low": [99.0],
                    "close": [100.0],
                }
            )
            restarted.dk = SimpleNamespace(check_if_model_expired=lambda timestamp: False)
            restarted.build_strategy_return_arrays(
                pd.concat([candles, next_candle], ignore_index=True), dk, pair, 0
            )
            self.assertEqual(dk.return_dataframe["&-action_mean"].iloc[-1], 8.0)
            self.assertEqual(dk.return_dataframe["&-action_std"].iloc[-1], 1.0)
            self.assertNotIn(marker, dk.return_dataframe)

    def test_duplicate_date_keeps_provable_observation_after_restart(self):
        pair = PAIR
        marker = "_freqai_strategies_produced"
        date = pd.Timestamp("2026-01-01", tz="UTC")
        for statuses, markers in (([1, 0], None), ([0, 0], [True, False])):
            with self.subTest(markers=markers), tempfile.TemporaryDirectory() as temp:
                config = model_config(temp)
                config["freqai"]["fit_live_predictions_candles"] = 3
                source = ReforceXY(config=config)
                self.addCleanup(source.close_envs)
                history = pd.DataFrame(
                    {
                        "date_pred": [date, date],
                        "&-action": [7.0, 99.0],
                        "close_price": [100.0, 100.0],
                        "do_predict": statuses,
                    }
                )
                if markers is not None:
                    history[marker] = markers
                source.dd.historic_predictions[pair] = history
                source.dd.save_historic_predictions_to_disk()

                restarted = ReforceXY(config=config)
                restarted.live = True
                self.addCleanup(restarted.close_envs)
                restored = restarted.dd.historic_predictions[pair]
                self.assertEqual(restored["&-action"].tolist(), [7.0])
                self.assertEqual(restored[marker].tolist(), [True])
                dk = SimpleNamespace(data={}, label_list=["&-action"], unique_class_list=[])
                restarted.fit_live_predictions(dk, pair)
                self.assertEqual(dk.data["labels_mean"]["&-action"], 7.0)

    def test_legacy_zero_status_is_ambiguous_but_expired_status_is_excluded(self):
        pair = PAIR
        history = pd.DataFrame(
            {
                "date_pred": pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC"),
                "&-action": [99.0, 7.0, 88.0, 77.0],
                "close_price": [100.0] * 4,
                "do_predict": [0, 1, 2, np.nan],
            }
        )
        model = ReforceXY.__new__(ReforceXY)
        model.live = True
        model.freqai_info = {"fit_live_predictions_candles": 4}
        model.dd = SimpleNamespace(historic_predictions={pair: history})
        dk = SimpleNamespace(data={}, label_list=["&-action"], unique_class_list=[])
        model.fit_live_predictions(dk, pair)
        self.assertEqual(dk.data["labels_mean"]["&-action"], 7.0)

    def test_live_action_statistics_resume_persisted_observations(self):
        pair = PAIR
        dates = pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC")
        history = pd.DataFrame(
            {
                "date_pred": dates,
                "&-action": [1.0, 2.0, 3.0, 99.0],
                "do_predict": [1, 1, 1, 2],
                "close_price": [100.0, 101.0, 102.0, 103.0],
            }
        )
        model = ReforceXY.__new__(ReforceXY)
        model.live = True
        model.freqai_info = {"fit_live_predictions_candles": 4}
        model.dd = SimpleNamespace(
            historic_predictions={pair: history},
            model_return_values={pair: history.tail(1)},
        )
        dk = SimpleNamespace(data={}, label_list=["&-action"], unique_class_list=[])

        model.fit_live_predictions(dk, pair)

        self.assertEqual(dk.data["labels_mean"]["&-action"], 2.0)
        self.assertAlmostEqual(dk.data["labels_std"]["&-action"], np.std([1.0, 2.0, 3.0]))

    def test_frame_validity_and_gap_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            model = ReforceXY(config=model_config(temp))
            self.addCleanup(model.close_envs)
            model.live = True
            model.frame_stacking = 2
            model.get_state_info = lambda pair: (0.5, 0.0, 0)
            policy = RecordingPolicy()
            dk = SimpleNamespace(pair=PAIR, label_list=["&-action"], data_dictionary={})

            def predict(value, minute, valid=1):
                dk.do_predict = np.array([valid])
                dk.data_dictionary["prediction_dates"] = pd.DataFrame(
                    {
                        "date": pd.DatetimeIndex(
                            [pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(minutes=minute)]
                        )
                    }
                )
                model.rl_model_predict(pd.DataFrame({"f": [value]}), dk, policy)
                return dk.do_predict[0]

            self.assertEqual(predict(10, 0, 0), 0)
            self.assertEqual(predict(20, 5), 0)
            self.assertEqual(predict(30, 10), 1)
            self.assertEqual(predict(40, 30), 1)
            np.testing.assert_array_equal(policy.observations[-1], [[[0, 40]]])
            predict(50, 30)
            np.testing.assert_array_equal(policy.observations[-1], [[[0, 50]]])
            model.CONV_WIDTH = 3
            model.frame_stacking = 0
            dk.do_predict = np.ones(5, dtype=int)
            dk.data_dictionary["prediction_dates"] = pd.DataFrame(
                {
                    "date": pd.DatetimeIndex(
                        pd.to_datetime(
                            [
                                "2026-01-01 00:00Z",
                                "2026-01-01 00:05Z",
                                "2026-01-01 00:20Z",
                                "2026-01-01 00:25Z",
                                "2026-01-01 00:30Z",
                            ]
                        )
                    )
                }
            )
            model.rl_model_predict(pd.DataFrame({"f": np.arange(5)}), dk, policy)
            np.testing.assert_array_equal(dk.do_predict, [0, 0, 0, 0, 1])

    def test_load_persisted_artifacts_rejects_foreign_policy_type(self):
        class _ForeignPolicy:
            pass

        model_stub = mock.MagicMock()
        model_stub.live = True
        model_stub.MODELCLASS = _ForeignPolicy
        model_stub._DEPLOYMENT_COORDINATE_MARKER_KEY = "marker"
        model_stub._DEPLOYMENT_COORDINATE_GENERATION = "generation"
        model_stub.dd.meta_data_dictionary.get.return_value = {
            METADATA: {"marker": "generation"},
            FEATURE_PIPELINE: mock.sentinel.pipeline,
        }
        with self.assertRaises(ValueError):
            ReforceXY._load_persisted_artifacts(
                model_stub, mock.MagicMock(), "BTC/USDC:USDT", {}, object()
            )
