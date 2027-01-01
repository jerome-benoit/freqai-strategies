"""Regressor refit, evaluation-set, CatBoost and NGBoost plumbing contracts; requires the Freqtrade QA image."""

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import optuna
import pandas as pd
from EnumErrors import enum_error_message
from qa_support import QaTestCase
from Utils import (
    _EARLY_STOPPING_ROUNDS_DEFAULT,
    _NGBOOST_DISTRIBUTIONS,
    _REGRESSOR_SPEC_BY_NAME,
    REGRESSORS,
    _apply_verbosity_alias,
    _build_int_range,
    _optuna_suggest_int_from_range,
    _pop_early_stopping_rounds,
    _prepare_catboost_cpu_parameters,
    _prepare_catboost_gpu_parameters,
    _set_default_catboost_train_dir,
    _validate_ngboost_lognormal,
    fit_regressor,
    get_ngboost_dist,
    get_refit_model_training_parameters,
    make_test_set_and_weights,
    resolve_optuna_model_parameters,
)


class _Booster:
    def __init__(self, rounds: int) -> None:
        self._rounds = rounds

    def num_boosted_rounds(self) -> int:
        return self._rounds


class _XGBoostModel:
    def __init__(self, rounds: int) -> None:
        self._booster = _Booster(rounds)

    def get_booster(self) -> _Booster:
        return self._booster


class _LightGBMBooster:
    def __init__(self, current_iteration: int) -> None:
        self._current_iteration = current_iteration

    def current_iteration(self) -> int:
        return self._current_iteration


class _LightGBMModel:
    def __init__(self, n_estimators: int, best_iteration: int | None = None) -> None:
        if best_iteration is not None:
            self.best_iteration_ = best_iteration
        self.n_estimators_ = n_estimators

    @property
    def booster_(self) -> _LightGBMBooster:
        return _LightGBMBooster(self._current_iteration)

    def warm_start(self, current_iteration: int) -> "_LightGBMModel":
        model = _LightGBMModel(self.n_estimators_, getattr(self, "best_iteration_", None))
        model._current_iteration = current_iteration
        return model


class _HistGradientBoostingModel:
    def __init__(self, n_iter: int) -> None:
        self.n_iter_ = n_iter


class _NGBoostModel:
    def __init__(self, base_models: int) -> None:
        self.base_models = list(range(base_models))


class _CatBoostModel:
    def __init__(self, tree_count: int) -> None:
        self.tree_count_ = tree_count


class _RecordingTrial:
    def __init__(self) -> None:
        self.int_calls: list[tuple[str, int, int, bool]] = []

    def suggest_int(self, name: str, low: int, high: int, log: bool = False) -> int:
        self.int_calls.append((name, low, high, log))
        return low if low == high else (low + high) // 2


def recording_trial() -> _RecordingTrial:
    return _RecordingTrial()


def random_evaluation_frames(
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Seeded train and evaluation frames for the evaluation-set fit tests."""
    rng = np.random.default_rng(seed)
    return (
        pd.DataFrame({"f1": rng.random(30)}),
        pd.DataFrame({"y": rng.random(30)}),
        pd.DataFrame({"f1": rng.random(10)}),
        pd.DataFrame({"y": rng.random(10)}),
    )


def constant_evaluation_frames(
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Seeded train frames with a constant-zero evaluation target.

    A constant validation target cannot keep improving, so bounded-patience
    early stopping must fire well before the iteration cap.
    """
    X, y, X_val, _y_val = random_evaluation_frames(seed)
    return X, y, X_val, pd.DataFrame({"y": np.zeros(10)})


def validation_split() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    features = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    targets = pd.DataFrame({"&-s_close": [0.1, 0.2, 0.3]})
    weights = np.array([1.0, 2.0, 3.0])
    return features, targets, weights


class UtilsRegressorPlumbingTest(QaTestCase):
    def test_exactly_one_iteration_parameter_survives_a_refit_for_every_regressor(self):
        # The alias table is the reason CatBoost does not abort on a duplicate
        # iteration parameter: every alias must be gone, and the canonical one set.
        cases = {
            "xgboost": (_XGBoostModel(77), 77),
            "lightgbm": (_LightGBMModel(250), 250),
            "histgradientboostingregressor": (_HistGradientBoostingModel(30), 30),
            "ngboost": (_NGBoostModel(17), 17),
            "catboost": (_CatBoostModel(120), 120),
        }
        self.assertEqual(sorted(cases), sorted(REGRESSORS))

        for regressor, (model, expected) in cases.items():
            with self.subTest(regressor=regressor):
                spec = _REGRESSOR_SPEC_BY_NAME[regressor]
                training_parameters = dict.fromkeys(sorted(spec.iteration_aliases), 999)

                refit_parameters = get_refit_model_training_parameters(
                    regressor, model, training_parameters
                )

                iteration_keys = [key for key in refit_parameters if key in spec.iteration_aliases]
                self.assertEqual(iteration_keys, [spec.iteration_param])
                self.assertEqual(refit_parameters[spec.iteration_param], expected)

    def test_a_refit_drops_every_alias_even_when_they_agree_with_each_other(self):
        spec = _REGRESSOR_SPEC_BY_NAME["catboost"]
        self.assertEqual(
            sorted(spec.iteration_aliases),
            ["iterations", "n_estimators", "num_boost_round", "num_trees"],
        )
        training_parameters = dict.fromkeys(sorted(spec.iteration_aliases), 120)

        refit_parameters = get_refit_model_training_parameters(
            "catboost", _CatBoostModel(120), training_parameters
        )

        self.assertEqual(refit_parameters, {"iterations": 120})

    def test_a_refit_keeps_every_parameter_that_is_not_an_iteration_alias(self):
        training_parameters = {
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 999,
            "num_boost_round": 999,
        }

        refit_parameters = get_refit_model_training_parameters(
            "xgboost", _XGBoostModel(77), training_parameters
        )

        self.assertEqual(
            refit_parameters,
            {"max_depth": 6, "learning_rate": 0.1, "n_estimators": 77},
        )

    def test_a_refit_preserves_a_degenerate_capacity_by_clamping_to_one(self):
        # A fit that added no rounds over the warm start, and a fit that added none
        # at all, both degrade to a single round rather than to zero or a raise.
        warm_start = _XGBoostModel(77)
        self.assertEqual(
            get_refit_model_training_parameters("xgboost", _XGBoostModel(77), {}, warm_start),
            {"n_estimators": 1},
        )
        self.assertEqual(
            get_refit_model_training_parameters("catboost", _CatBoostModel(0), {}),
            {"iterations": 1},
        )
        self.assertEqual(
            get_refit_model_training_parameters("ngboost", _NGBoostModel(0), {}),
            {"n_estimators": 1},
        )

    def test_a_refit_preserves_only_the_rounds_a_warm_start_has_not_fitted_yet(self):
        self.assertEqual(
            get_refit_model_training_parameters(
                "xgboost", _XGBoostModel(77), {}, _XGBoostModel(20)
            ),
            {"n_estimators": 57},
        )
        self.assertEqual(
            get_refit_model_training_parameters(
                "lightgbm",
                _LightGBMModel(250).warm_start(90),
                {},
                _LightGBMModel(250).warm_start(90),
            ),
            {"n_estimators": 160},
        )

    def test_a_lightgbm_refit_prefers_a_positive_best_iteration_over_n_estimators(self):
        # best_iteration_ == 0 and == -1 both mean "no early stopping ran", so the
        # configured n_estimators_ is the only capacity information left.
        self.assertEqual(
            get_refit_model_training_parameters("lightgbm", _LightGBMModel(250, 40), {}),
            {"n_estimators": 40},
        )
        for unused_best_iteration in (0, -1):
            with self.subTest(best_iteration=unused_best_iteration):
                self.assertEqual(
                    get_refit_model_training_parameters(
                        "lightgbm", _LightGBMModel(250, unused_best_iteration), {}
                    ),
                    {"n_estimators": 250},
                )

    def test_a_refit_does_not_mutate_or_share_the_caller_parameters(self):
        nested = [1, 2]
        training_parameters: dict[str, Any] = {"custom": nested, "n_estimators": 999}

        refit_parameters = get_refit_model_training_parameters(
            "xgboost", _XGBoostModel(77), training_parameters
        )

        self.assertEqual(training_parameters, {"custom": [1, 2], "n_estimators": 999})
        self.assertIsNot(refit_parameters["custom"], nested)
        refit_parameters["custom"].append(3)
        self.assertEqual(nested, [1, 2])

    def test_a_histgradientboosting_refit_disables_early_stopping(self):
        refit_parameters = get_refit_model_training_parameters(
            "histgradientboostingregressor",
            _HistGradientBoostingModel(30),
            {"early_stopping": True, "early_stopping_rounds": 17},
        )

        self.assertEqual(
            refit_parameters,
            {"early_stopping": False, "early_stopping_rounds": 17, "max_iter": 30},
        )

    def test_a_refit_rejects_an_unknown_regressor_with_the_canonical_enum_error(self):
        model = _CatBoostModel(1)
        with self.assertRaises(ValueError) as caught:
            get_refit_model_training_parameters("randomforest", model, {})

        self.assertEqual(
            str(caught.exception),
            enum_error_message("regressor", "randomforest", REGRESSORS),
        )

    def test_early_stopping_rounds_are_returned_and_consumed_when_an_eval_set_exists(self):
        training_parameters = {"early_stopping_rounds": 17}

        rounds = _pop_early_stopping_rounds(training_parameters, True)

        self.assertEqual(rounds, 17)
        self.assertEqual(training_parameters, {})

    def test_early_stopping_rounds_fall_back_to_the_default_when_the_key_is_absent(self):
        training_parameters: dict[str, Any] = {}

        rounds = _pop_early_stopping_rounds(training_parameters, True)

        self.assertEqual(rounds, _EARLY_STOPPING_ROUNDS_DEFAULT)
        self.assertEqual(rounds, 50)
        self.assertEqual(training_parameters, {})

    def test_early_stopping_rounds_are_removed_without_an_eval_set(self):
        # The removal, not the return value, is the contract: a refit must not carry
        # an early-stopping parameter when there is nothing to stop on.
        training_parameters = {"early_stopping_rounds": 17}

        rounds = _pop_early_stopping_rounds(training_parameters, False)

        self.assertIsNone(rounds)
        self.assertEqual(training_parameters, {})

    def test_a_missing_early_stopping_key_without_an_eval_set_leaves_the_parameters_alone(self):
        training_parameters = {"max_depth": 6}

        rounds = _pop_early_stopping_rounds(training_parameters, False)

        self.assertIsNone(rounds)
        self.assertEqual(training_parameters, {"max_depth": 6})

    def test_verbosity_is_renamed_to_verbose_when_verbose_is_absent(self):
        training_parameters = {"verbosity": 2, "max_depth": 6}

        _apply_verbosity_alias(training_parameters)

        self.assertEqual(training_parameters, {"verbose": 2, "max_depth": 6})

    def test_an_explicit_verbose_wins_and_the_verbosity_alias_is_still_removed(self):
        training_parameters = {"verbosity": 2, "verbose": 0}

        _apply_verbosity_alias(training_parameters)

        self.assertEqual(training_parameters, {"verbose": 0})

    def test_a_verbosity_of_zero_is_renamed_because_it_is_set_rather_than_truthy(self):
        training_parameters = {"verbosity": 0}

        _apply_verbosity_alias(training_parameters)

        self.assertEqual(training_parameters, {"verbose": 0})

    def test_verbosity_is_dropped_without_a_value_when_it_is_explicitly_none(self):
        training_parameters = {"verbosity": None, "max_depth": 6}

        _apply_verbosity_alias(training_parameters)

        self.assertEqual(training_parameters, {"max_depth": 6})

    def test_verbosity_aliasing_leaves_a_verbose_only_mapping_untouched(self):
        training_parameters = {"verbose": 1}

        _apply_verbosity_alias(training_parameters)

        self.assertEqual(training_parameters, {"verbose": 1})

    def test_lossguide_resolves_to_an_unbounded_xgboost_depth(self):
        resolved = resolve_optuna_model_parameters(
            "xgboost", {"grow_policy": "lossguide", "max_depth": 6, "max_leaves": 64}
        )

        self.assertEqual(resolved, {"grow_policy": "lossguide", "max_depth": 0, "max_leaves": 64})

    def test_only_lossguide_forces_the_depth_to_zero(self):
        cases: tuple[tuple[str, dict[str, Any]], ...] = (
            ("xgboost", {"grow_policy": "depthwise", "max_depth": 6}),
            ("xgboost", {"max_depth": 6}),
            ("xgboost", {"grow_policy": "LossGuide", "max_depth": 6}),
            ("lightgbm", {"grow_policy": "lossguide", "max_depth": 6}),
            ("catboost", {"grow_policy": "lossguide", "max_depth": 6}),
            ("ngboost", {"grow_policy": "lossguide", "max_depth": 6}),
        )
        for regressor, params in cases:
            with self.subTest(regressor=regressor, params=params):
                resolved = resolve_optuna_model_parameters(regressor, dict(params))

                self.assertEqual(resolved, params)

    def test_the_l2_regularization_zero_suggestion_maps_onto_l2_regularization(self):
        # The raw suggestion is a boolean because the search space spans both zero
        # and a continuous range; the estimator only accepts the numeric parameter.
        resolved = resolve_optuna_model_parameters(
            "histgradientboostingregressor",
            {"l2_regularization_zero": True, "l2_regularization": 3.0, "max_leaf_nodes": 31},
        )

        self.assertEqual(resolved, {"l2_regularization": 0.0, "max_leaf_nodes": 31})

    def test_a_rejected_l2_regularization_zero_suggestion_is_dropped_not_forwarded(self):
        resolved = resolve_optuna_model_parameters(
            "histgradientboostingregressor", {"l2_regularization_zero": False}
        )

        self.assertEqual(resolved, {})

    def test_an_absent_l2_regularization_zero_leaves_the_numeric_parameter_alone(self):
        resolved = resolve_optuna_model_parameters(
            "histgradientboostingregressor", {"l2_regularization": 3.0}
        )

        self.assertEqual(resolved, {"l2_regularization": 3.0})

    def test_the_l2_regularization_zero_mapping_belongs_to_histgradientboosting_alone(self):
        resolved = resolve_optuna_model_parameters("xgboost", {"l2_regularization_zero": True})

        self.assertEqual(resolved, {"l2_regularization_zero": True})

    def test_resolving_optuna_parameters_does_not_mutate_the_caller_mapping(self):
        params = {"grow_policy": "lossguide", "max_depth": 6}

        resolve_optuna_model_parameters("xgboost", params)

        self.assertEqual(params, {"grow_policy": "lossguide", "max_depth": 6})

    def test_a_usable_range_is_rounded_outward_to_whole_iterations(self):
        self.assertEqual(_build_int_range((1.2, 5.9)), (2, 5))
        self.assertEqual(_build_int_range((3.0, 7.0)), (3, 7))
        self.assertEqual(_build_int_range((4.0, 4.0)), (4, 4))

    def test_an_inverted_range_collapses_onto_its_rounded_midpoint(self):
        # A space-reduction pass can invert a range; collapsing keeps the study
        # running at one value instead of handing Optuna an empty range.
        cases: tuple[tuple[tuple[float, float], tuple[int, int]], ...] = (
            ((10.0, 2.0), (6, 6)),
            ((5.0, 2.0), (4, 4)),
            ((4.0, 1.0), (2, 2)),
            ((2.6, 2.4), (2, 2)),
        )
        for frange, expected in cases:
            with self.subTest(frange=frange):
                self.assertEqual(_build_int_range(frange), expected)

    def test_the_declared_minimum_is_enforced_on_both_ends_of_a_range(self):
        self.assertEqual(_build_int_range((2.0, 6.0), 5), (5, 6))
        self.assertEqual(_build_int_range((3.0, 7.0), 2), (3, 7))
        self.assertEqual(_build_int_range((0.2, 0.8), 5), (5, 5))

    def test_the_declared_minimum_is_enforced_on_a_collapsed_range(self):
        self.assertEqual(_build_int_range((0.0, -3.0)), (1, 1))
        self.assertEqual(_build_int_range((0.0, -3.0), 2), (2, 2))
        self.assertEqual(_build_int_range((10.0, 2.0), 1), (6, 6))

    def test_an_inverted_range_is_suggested_as_its_midpoint(self):
        trial = recording_trial()

        value = _optuna_suggest_int_from_range(trial, "max_depth", (10.0, 2.0))

        self.assertEqual(value, 6)
        self.assertEqual(trial.int_calls, [("max_depth", 6, 6, False)])

    def test_a_suggestion_never_falls_below_the_declared_minimum(self):
        cases: tuple[tuple[str, tuple[float, float], int, int], ...] = (
            ("max_depth", (0.0, -3.0), 2, 2),
            ("max_depth", (0.2, 0.8), 5, 5),
            ("learning_rate", (0.005, 0.3), 1, 1),
            ("max_leaves", (16.0, 32.0), 2, 24),
        )
        for name, frange, min_val, expected in cases:
            with self.subTest(name=name, frange=frange, min_val=min_val):
                trial = recording_trial()

                value = _optuna_suggest_int_from_range(
                    trial, name, frange, min_val=min_val, log=True
                )

                low, high = _build_int_range(frange, min_val=min_val)
                self.assertGreaterEqual(low, min_val)
                self.assertGreaterEqual(high, low)
                self.assertEqual(trial.int_calls, [(name, low, high, True)])
                self.assertGreaterEqual(value, min_val)
                self.assertEqual(value, expected)

    def test_every_distribution_name_resolves_to_its_ngboost_class(self):
        from ngboost.distns import Exponential, Laplace, LogNormal, Normal, T

        cases = (
            ("normal", Normal),
            ("lognormal", LogNormal),
            ("exponential", Exponential),
            ("laplace", Laplace),
            ("t", T),
        )
        self.assertEqual(tuple(_NGBOOST_DISTRIBUTIONS), tuple(name for name, _ in cases))

        for dist_name, dist_class in cases:
            with self.subTest(dist_name=dist_name):
                self.assertIs(get_ngboost_dist(dist_name), dist_class)

    def test_an_unknown_distribution_raises_through_the_canonical_enum_error(self):
        with self.assertRaises(ValueError) as caught:
            get_ngboost_dist("poisson")

        self.assertEqual(
            str(caught.exception),
            enum_error_message("dist_name", "poisson", _NGBOOST_DISTRIBUTIONS),
        )

    def test_a_positive_test_size_wraps_the_validation_split_for_model_fit(self):
        features, targets, weights = validation_split()

        eval_set, eval_weights = make_test_set_and_weights(features, targets, weights, 0.25)

        self.assertEqual(len(eval_set), 1)
        self.assertEqual(len(eval_weights), 1)
        np.testing.assert_array_equal(eval_set[0][0].to_numpy(), features.to_numpy())
        np.testing.assert_array_equal(eval_set[0][1].to_numpy(), targets.to_numpy())
        self.assertEqual(eval_weights[0].ndim, 1)
        self.assertEqual(eval_weights[0].shape, (len(features),))

    def test_a_non_positive_test_size_suppresses_evaluation_entirely(self):
        features, targets, weights = validation_split()

        for test_size in (0.0, -0.5):
            with self.subTest(test_size=test_size):
                self.assertEqual(
                    make_test_set_and_weights(features, targets, weights, test_size),
                    (None, None),
                )


class UtilsRegressorEvaluationTest(QaTestCase):
    def test_evaluation_set_drives_early_stopping_for_every_regressor(self):
        cases = (
            (13, "xgboost", {"n_estimators": 5, "early_stopping_rounds": 3, "verbose": -1}),
            (17, "lightgbm", {"n_estimators": 5, "early_stopping_rounds": 3, "verbose": -1}),
            (
                23,
                "histgradientboostingregressor",
                {"max_iter": 5, "early_stopping_rounds": 3, "verbose": 0},
            ),
            (29, "ngboost", {"n_estimators": 5, "early_stopping_rounds": 3}),
            (
                31,
                "catboost",
                {"iterations": 5, "early_stopping_rounds": 3, "verbose": False},
            ),
        )
        self.assertEqual({regressor for _, regressor, _ in cases}, set(REGRESSORS))

        for seed, regressor, parameters in cases:
            with self.subTest(regressor=regressor):
                X, y, X_val, y_val = constant_evaluation_frames(seed)
                # Flat validation loss forces early stopping; NGBoost and CatBoost
                # require non-constant training targets.
                if regressor in {"xgboost", "lightgbm", "histgradientboostingregressor"}:
                    y = pd.DataFrame({"y": np.zeros(30)})
                with tempfile.TemporaryDirectory() as directory:
                    model = fit_regressor(
                        regressor,
                        X,
                        y,
                        np.ones(30),
                        [(X_val, y_val)],
                        [np.ones(10)],
                        parameters,
                        model_path=Path(directory),
                    )
                self.assertEqual(model.predict(X).shape, (30,))
                if regressor == "xgboost":
                    boosted = model.get_booster().num_boosted_rounds()
                    self.assertGreaterEqual(boosted, 1)
                    self.assertLess(boosted, 5)
                    self.assertIsInstance(model.best_iteration, int)
                    self.assertGreaterEqual(model.best_iteration, 0)
                    self.assertLess(model.best_iteration, 5)
                elif regressor == "lightgbm":
                    self.assertGreaterEqual(model.best_iteration_, 1)
                    self.assertLess(model.best_iteration_, 5)
                    self.assertGreaterEqual(model.booster_.current_iteration(), 1)
                    self.assertLess(model.booster_.current_iteration(), 5)
                elif regressor == "histgradientboostingregressor":
                    self.assertGreaterEqual(model.n_iter_, 1)
                    self.assertLess(model.n_iter_, 5)
                elif regressor == "ngboost":
                    self.assertGreaterEqual(model.best_val_loss_itr, 0)
                    self.assertLess(model.best_val_loss_itr, 5)
                    self.assertGreaterEqual(len(model.base_models), 1)
                    self.assertLess(len(model.base_models), 5)
                else:
                    self.assertGreaterEqual(model.best_iteration_, 0)
                    self.assertLess(model.best_iteration_, 5)
                    self.assertGreaterEqual(model.tree_count_, 1)
                    self.assertLess(model.tree_count_, 5)

    def test_evaluation_split_reaches_the_histgradientboosting_fit(self):
        from sklearn.ensemble import HistGradientBoostingRegressor

        X, y, X_val, y_val = random_evaluation_frames(23)
        eval_weights = np.full(10, 2.0)
        with mock.patch.object(HistGradientBoostingRegressor, "fit", autospec=True) as fit:
            fit_regressor(
                "histgradientboostingregressor",
                X,
                y,
                np.ones(30),
                [(X_val, y_val)],
                [eval_weights],
                {"max_iter": 2, "early_stopping": False, "verbose": -1},
            )
        kwargs = fit.call_args.kwargs
        pd.testing.assert_frame_equal(kwargs["X"], X)
        np.testing.assert_array_equal(kwargs["y"], y.to_numpy().ravel())
        np.testing.assert_array_equal(kwargs["sample_weight"], np.ones(30))
        pd.testing.assert_frame_equal(kwargs["X_val"], X_val)
        np.testing.assert_array_equal(kwargs["y_val"], y_val.to_numpy().ravel())
        np.testing.assert_array_equal(kwargs["sample_weight_val"], eval_weights)

    def test_histgradientboosting_fits_with_evaluation_set(self):
        X, y, X_val, y_val = constant_evaluation_frames(7)
        model = fit_regressor(
            "histgradientboostingregressor",
            X,
            y,
            np.ones(30),
            [(X_val, y_val)],
            [np.ones(10)],
            {"max_iter": 50, "early_stopping": True, "n_iter_no_change": 2},
        )
        self.assertEqual(model.predict(X).shape, (30,))
        # The constant evaluation target must stop before the cap, not merely fit it.
        self.assertGreaterEqual(model.n_iter_, 1)
        self.assertLess(model.n_iter_, 50)

    def test_ngboost_fits_with_evaluation_set(self):
        X, y, X_val, y_val = constant_evaluation_frames(11)
        model = fit_regressor(
            "ngboost",
            X,
            y,
            np.ones(30),
            [(X_val, y_val)],
            [np.ones(10)],
            {"n_estimators": 50},
        )
        self.assertEqual(model.predict(X).shape, (30,))
        # The best validation iteration must precede the cap on a constant target.
        self.assertGreaterEqual(model.best_val_loss_itr, 0)
        self.assertLess(model.best_val_loss_itr, 50)

    def test_catboost_fits_with_evaluation_set(self):
        X, y, X_val, y_val = constant_evaluation_frames(19)
        with tempfile.TemporaryDirectory() as directory:
            model = fit_regressor(
                "catboost",
                X,
                y,
                np.ones(30),
                [(X_val, y_val)],
                [np.ones(10)],
                {"iterations": 50, "early_stopping_rounds": 2, "verbose": False},
                model_path=Path(directory),
            )
        self.assertEqual(model.predict(X).shape, (30,))
        self.assertGreaterEqual(model.best_iteration_, 0)
        self.assertLess(model.best_iteration_, 50)


class UtilsCatBoostTrainingTest(QaTestCase):
    def test_catboost_cpu_parameters_use_thread_count(self):
        parameters = {"n_jobs": 4}
        _prepare_catboost_cpu_parameters(parameters)
        self.assertEqual(parameters["thread_count"], 4)
        self.assertEqual(parameters["max_ctr_complexity"], 2)
        self.assertNotIn("n_jobs", parameters)

    def test_catboost_gpu_parameters_drop_cpu_only_options(self):
        parameters = {"n_jobs": 4, "gpu_vram_gb": 8, "rsm": 0.5}
        _prepare_catboost_gpu_parameters(parameters, "RMSE")
        self.assertEqual(parameters["max_ctr_complexity"], 4)
        self.assertNotIn("gpu_vram_gb", parameters)
        self.assertNotIn("n_jobs", parameters)
        self.assertNotIn("rsm", parameters)

    def test_catboost_train_dir_is_scoped_per_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            parameters: dict[str, Any] = {}
            trial = recording_trial()
            trial.number = 3  # type: ignore[attr-defined]
            _set_default_catboost_train_dir(parameters, Path(directory), trial)
            trial_dir = Path(directory) / "hp_trial_3"
            self.assertTrue(trial_dir.is_dir())
            self.assertEqual(parameters["train_dir"], str(trial_dir / "catboost_info"))

            other_trial = recording_trial()
            other_trial.number = 7  # type: ignore[attr-defined]
            other_parameters: dict[str, Any] = {}
            _set_default_catboost_train_dir(other_parameters, Path(directory), other_trial)
            self.assertTrue((Path(directory) / "hp_trial_7").is_dir())
            self.assertEqual(
                other_parameters["train_dir"],
                str(Path(directory) / "hp_trial_7" / "catboost_info"),
            )
            self.assertNotEqual(parameters["train_dir"], other_parameters["train_dir"])

            plain: dict[str, Any] = {}
            _set_default_catboost_train_dir(plain, Path(directory), None)
            self.assertEqual(plain["train_dir"], str(Path(directory) / "catboost_info"))

    def test_explicit_catboost_train_dir_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            parameters: dict[str, Any] = {"train_dir": str(Path(directory) / "explicit")}
            _set_default_catboost_train_dir(parameters, Path(directory), None)
            self.assertEqual(parameters["train_dir"], str(Path(directory) / "explicit"))


class UtilsNgboostValidationTest(QaTestCase):
    def test_ngboost_lognormal_accepts_positive_labels(self):
        self.assertIsNone(_validate_ngboost_lognormal(pd.DataFrame({"y": [0.5, 1.0]}), None, None))

    def test_ngboost_lognormal_rejects_non_positive_labels(self):
        labels = pd.DataFrame({"y": [0.0, 1.0]})
        with self.assertRaises(ValueError):
            _validate_ngboost_lognormal(labels, None, None)

    def test_ngboost_lognormal_rejects_non_finite_training_labels(self):
        for values in ([float("nan")], [float("inf")], [1.0, float("-inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                _validate_ngboost_lognormal(pd.DataFrame({"y": values}), None, None)

    def test_ngboost_lognormal_rejects_non_positive_evaluation_labels(self):
        labels = pd.DataFrame({"y": [0.5, 1.0]})
        evaluation = [(labels, pd.DataFrame({"y": [-2.0]}))]
        for trial, expected in ((None, ValueError), (recording_trial(), optuna.TrialPruned)):
            with self.subTest(trial=trial), self.assertRaises(expected):
                _validate_ngboost_lognormal(labels, evaluation, trial)

    def test_ngboost_lognormal_prunes_with_trial(self):
        labels = pd.DataFrame({"y": [-1.0]})
        trial = recording_trial()
        with self.assertRaises(optuna.TrialPruned):
            _validate_ngboost_lognormal(labels, None, trial)


if __name__ == "__main__":
    unittest.main()
