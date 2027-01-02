import copy
import fcntl
import gc
import json
import logging
import math
import os
import stat
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import wraps
from inspect import iscoroutinefunction, unwrap
from io import BytesIO
from pathlib import Path
from typing import (
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    TextIO,
    assert_never,
    cast,
)
from uuid import uuid4

import cloudpickle
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import optunahub
import pandas as pd
import rapidjson
import torch as th
from datasieve.pipeline import Pipeline
from freqtrade.enums import RunMode
from freqtrade.exceptions import DependencyException, OperationalException
from freqtrade.exchange import timeframe_to_seconds
from freqtrade.freqai.data_drawer import (
    FEATURE_PIPELINE,
    METADATA,
    METADATA_NUMBER_MODE,
    FreqaiDataDrawer,
)
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.RL.Base5ActionRLEnv import Actions, Base5ActionRLEnv, Positions
from freqtrade.freqai.RL.BaseEnvironment import BaseEnvironment
from freqtrade.freqai.RL.BaseReinforcementLearningModel import (
    BaseReinforcementLearningModel,
)
from freqtrade.freqai.tensorboard.TensorboardCallback import TensorboardCallback
from freqtrade.persistence import Trade
from freqtrade.strategy import timeframe_to_minutes
from gymnasium.spaces import Box
from matplotlib.lines import Line2D
from numpy.typing import NDArray
from optuna import Trial, TrialPruned, create_study, delete_study
from optuna.pruners import BasePruner, HyperbandPruner
from optuna.samplers import BaseSampler, TPESampler
from optuna.storages import (
    BaseStorage,
    JournalStorage,
    RDBStorage,
    RetryFailedTrialCallback,
)
from optuna.storages.journal import JournalFileBackend
from optuna.study import Study, StudyDirection
from optuna.trial import TrialState
from pandas import DataFrame, merge
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.utils import is_masking_supported
from stable_baselines3.common.callbacks import (
    BaseCallback,
    ProgressBarCallback,
    StopTrainingOnNoModelImprovement,
)
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import Figure, HParam
from stable_baselines3.common.type_aliases import TrainFreq
from stable_baselines3.common.utils import ConstantSchedule, set_random_seed
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecEnvWrapper,
    VecFrameStack,
    VecMonitor,
)
from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs, VecEnvStepReturn


class _SelectionRewardVecEnv(VecEnvWrapper):
    """Expose non-PBRS evaluation rewards before VecMonitor aggregates episodes.

    The repository does not use VecNormalize. Adding it requires aligning train
    and evaluation wrapper chains for SB3's normalization synchronization.
    """

    def reset(self) -> VecEnvObs:
        return self.venv.reset()

    def step_wait(self) -> VecEnvStepReturn:
        observations, _, dones, infos = self.venv.step_wait()
        rewards = np.fromiter(
            (float(info["reward_selection"]) for info in infos),
            dtype=np.float64,
            count=self.num_envs,
        )
        return observations, rewards, dones, infos


class _RewardVecMonitor(VecMonitor):
    """Accumulate native episode scores without narrowing to float32."""

    def __init__(self, venv: VecEnv):
        super().__init__(venv)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float64)

    def reset(self) -> VecEnvObs:
        observations = super().reset()
        # VecMonitor.reset recreates float32 storage; keep native reward precision.
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float64)
        return observations


def _update_eval_best_reward(callback: Any, mean_reward: float, model: Any) -> None:
    """Update plain-fit final-policy bookkeeping and save an improved checkpoint."""
    if not np.isfinite(mean_reward):
        return
    callback.last_mean_reward = mean_reward
    if not hasattr(callback, "best_mean_reward") or mean_reward > callback.best_mean_reward:
        callback.best_mean_reward = mean_reward
        if callback.best_model_save_path is not None and model is not None:
            model.save(Path(callback.best_model_save_path) / "best_model.zip")


_DATE_PRED_DEDUP_SENTINEL = "_freqai_strategies_date_pred_repair_patched"
_PRODUCED_PREDICTION_COLUMN = "_freqai_strategies_produced"


def _get_native_archive_strategy_file(config: dict[str, Any]) -> Path | None:
    """Recognize Freqtrade 2026.10's extracted archive, not a general strategy path.

    The webserver uses an ft_bt_strategy temporary directory containing one
    <archive>_<strategy>.py file. Recheck this private SDK contract on upgrades.
    Keep both model copies identical.
    """
    if config.get("runmode") != RunMode.WEBSERVER:
        return None
    strategy_path = config.get("strategy_path")
    strategy_name = config.get("strategy")
    if not strategy_path or not strategy_name:
        return None
    directory = Path(strategy_path)
    if not directory.name.startswith("ft_bt_strategy"):
        return None
    source = next(directory.glob(f"*_{strategy_name}.py"), None)
    return source.resolve() if source is not None else None


def _validate_archived_strategy_source(strategy: Any) -> None:
    """Refuse native archive replay that silently resolved the current strategy."""
    archived = _get_native_archive_strategy_file(strategy.config)
    if archived is None:
        return
    actual = getattr(strategy, "__file__", None)
    if actual is None or Path(actual).resolve() != archived:
        raise ValueError(
            f"Backtest replay [{strategy.config['strategy']}]: could not load archived "
            f"strategy {archived.name!r}; refusing current strategy fallback"
        )


def _legacy_produced_prediction_mask(frame: pd.DataFrame) -> NDArray[np.bool_]:
    """Bootstrap has status 0; only nonzero, nonexpired statuses prove legacy production."""
    if "do_predict" not in frame:
        return np.zeros(len(frame), dtype=bool)
    status = pd.to_numeric(frame["do_predict"], errors="coerce")
    return (status.notna() & np.isfinite(status) & status.ne(0) & status.ne(2)).to_numpy(dtype=bool)


def _recorded_prediction_rank(frame: pd.DataFrame) -> NDArray[np.int8]:
    """Prefer provable predictions to ambiguous legacy rows and placeholders."""
    recorded = np.zeros(len(frame), dtype=bool)
    status = None
    if "close_price" in frame:
        close = pd.to_numeric(frame["close_price"], errors="coerce")
        recorded |= (close.gt(0) & close.lt(np.inf)).fillna(False).to_numpy(dtype=bool)
    if "do_predict" in frame:
        status = pd.to_numeric(frame["do_predict"], errors="coerce")
        recorded |= (
            (status.gt(-np.inf) & status.lt(np.inf) & status.ne(0))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        recorded &= status.ne(2).fillna(True).to_numpy(dtype=bool)
    rank = recorded.astype(np.int8)
    rank[_legacy_produced_prediction_mask(frame)] = 2
    if _PRODUCED_PREDICTION_COLUMN in frame:
        marker = frame[_PRODUCED_PREDICTION_COLUMN]
        proven = marker.eq(True).fillna(False).to_numpy(dtype=bool)
        if status is not None:
            proven = proven & status.ne(2).fillna(True).to_numpy(dtype=bool)
        rank[marker.notna().to_numpy(dtype=bool)] = 0
        rank[proven] = 2
    return rank


def _produced_prediction_mask(frame: pd.DataFrame) -> NDArray[np.bool_]:
    """Select real model outputs, excluding bootstrap and expired-model placeholders."""
    produced = _legacy_produced_prediction_mask(frame)
    if _PRODUCED_PREDICTION_COLUMN in frame:
        marker = frame[_PRODUCED_PREDICTION_COLUMN]
        produced = np.where(
            marker.notna(), marker.eq(True).fillna(False).to_numpy(dtype=bool), produced
        )
    if "do_predict" in frame:
        status = pd.to_numeric(frame["do_predict"], errors="coerce")
        produced = produced & status.ne(2).fillna(True).to_numpy(dtype=bool)
    return produced


def _ensure_produced_prediction_column(frame: pd.DataFrame) -> pd.DataFrame:
    """Infer proven legacy outputs without turning ambiguous zeros into placeholders."""
    inferred = pd.Series(np.nan, index=frame.index, dtype=object)
    inferred.loc[_legacy_produced_prediction_mask(frame)] = True
    if "do_predict" in frame:
        inferred.loc[pd.to_numeric(frame["do_predict"], errors="coerce").eq(2)] = False
    if _PRODUCED_PREDICTION_COLUMN not in frame:
        result = frame.copy()
        result[_PRODUCED_PREDICTION_COLUMN] = inferred
        return result
    missing = frame[_PRODUCED_PREDICTION_COLUMN].isna() & inferred.notna()
    if not missing.any():
        return frame
    result = frame.copy()
    result[_PRODUCED_PREDICTION_COLUMN] = frame[_PRODUCED_PREDICTION_COLUMN].where(
        ~missing, inferred
    )
    return result


def _dedupe_historic_predictions_on_date_pred(frame: pd.DataFrame, pair: str) -> pd.DataFrame:
    """Retain the most provable prediction per candle, in date order.

    Proven outputs (legacy nonzero statuses or explicit markers) outrank
    ambiguous close-bearing rows, which outrank downtime and expired placeholders.
    Equally ranked rows use last-write-wins; invalid dates are discarded.
    """
    date_pred = pd.to_datetime(frame["date_pred"], utc=True, errors="coerce", format="mixed")
    valid = date_pred.notna()
    if not valid.all():
        logger.warning(
            "FreqAI prediction history [%s]: discarded invalid date_pred entries (count=%d)",
            pair,
            len(frame) - int(valid.sum()),
        )
    elif date_pred.is_monotonic_increasing and date_pred.is_unique:
        if date_pred.dtype == frame["date_pred"].dtype:
            return frame
        result = frame.copy()
        result["date_pred"] = date_pred
        return result

    rank = _recorded_prediction_rank(frame)
    # Rank only metadata, without copying or coercing all prediction columns.
    order = pd.DataFrame(
        {"date_pred": date_pred.array, "rank": rank, "position": np.arange(len(frame))}
    )
    kept = (
        order.loc[valid.to_numpy()]
        .sort_values(["date_pred", "rank", "position"])
        .drop_duplicates("date_pred", keep="last")
    )
    result = frame.iloc[kept.index].copy()
    result["date_pred"] = date_pred.iloc[kept.index].array
    return result.reset_index(drop=True)


def _align_historic_predictions(history: pd.DataFrame, dataframe: pd.DataFrame) -> pd.DataFrame:
    """Align unique, normalized history to requested candle dates and exact index."""
    dates = pd.to_datetime(dataframe["date"], utc=True, errors="coerce", format="mixed")
    indexed = history.set_index("date_pred", drop=False)
    aligned = indexed.reindex(pd.DatetimeIndex(dates))
    missing = ~pd.DatetimeIndex(dates).isin(indexed.index)
    aligned.index = dataframe.index
    aligned["date_pred"] = dates.array
    if "do_predict" in aligned:
        aligned["do_predict"] = aligned["do_predict"].where(~missing, 0)
    else:
        aligned["do_predict"] = 0
    if _PRODUCED_PREDICTION_COLUMN in aligned:
        aligned[_PRODUCED_PREDICTION_COLUMN] = aligned[_PRODUCED_PREDICTION_COLUMN].where(
            ~missing, False
        )
    return aligned


def _resolve_dedup_patch_targets(
    names: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[Any, ...], list[bool], Any | None]:
    """Resolve the drawer methods to patch and whether each still needs patching.

    An async drawer method would break the synchronous write path, so the
    patch refuses it before touching the drawer class.
    """
    # Freqtrade 2026.7 has no per-frame disk-repair hook.
    original_repair = getattr(FreqaiDataDrawer, "_repair_historic_predictions", None)
    if original_repair is not None:
        names += ("_repair_historic_predictions",)
    originals = tuple(getattr(FreqaiDataDrawer, name) for name in names)
    pending = []
    for original in originals:
        current = unwrap(
            original, stop=lambda method: bool(getattr(method, _DATE_PRED_DEDUP_SENTINEL, False))
        )
        pending.append(not getattr(current, _DATE_PRED_DEDUP_SENTINEL, False))
        if iscoroutinefunction(original) or iscoroutinefunction(current):
            raise RuntimeError("FreqAI prediction repair requires synchronous drawer methods")
    return names, originals, pending, original_repair


def _install_date_pred_dedup_patch() -> None:
    """Repair persisted prediction dates before Freqtrade's positional writes.

    Normalize before upstream disk repair discards a provable duplicate, and
    align the returned candles after writes. Both model copies of this global
    patch must have identical behavior regardless of import order.
    """
    names = (
        "set_initial_return_values",
        "append_model_predictions",
        "attach_return_values_to_return_dataframe",
    )
    names, originals, pending, original_repair = _resolve_dedup_patch_targets(names)
    if not any(pending):
        return
    original_set_initial, original_append, original_attach = originals[:3]

    @wraps(original_set_initial)
    def set_initial_return_values(
        self, pair: str, pred_df: pd.DataFrame, dataframe: pd.DataFrame
    ) -> None:
        self.historic_predictions[pair] = _dedupe_historic_predictions_on_date_pred(
            self.historic_predictions[pair], pair
        )
        original_set_initial(
            self, pair, pred_df.reset_index(drop=True), dataframe.reset_index(drop=True)
        )
        repaired = _dedupe_historic_predictions_on_date_pred(self.historic_predictions[pair], pair)
        self.historic_predictions[pair] = repaired
        self.model_return_values[pair] = _align_historic_predictions(repaired, dataframe)

    @wraps(original_append)
    def append_model_predictions(
        self,
        pair: str,
        predictions: pd.DataFrame,
        do_preds: NDArray[np.int_],
        dk: FreqaiDataKitchen,
        strat_df: pd.DataFrame,
    ) -> None:
        self.historic_predictions[pair] = _dedupe_historic_predictions_on_date_pred(
            self.historic_predictions[pair], pair
        )
        if self.historic_predictions[pair].empty and not strat_df.empty:
            # Append requires an initialized row; let upstream construct it.
            original_set_initial(
                self,
                pair,
                pd.DataFrame(index=pd.RangeIndex(1)),
                strat_df.tail(1).reset_index(drop=True),
            )
        original_append(self, pair, predictions, do_preds, dk, strat_df)
        repaired = _dedupe_historic_predictions_on_date_pred(self.historic_predictions[pair], pair)
        self.historic_predictions[pair] = repaired
        self.model_return_values[pair] = _align_historic_predictions(repaired, strat_df)

    @wraps(original_attach)
    def attach_return_values_to_return_dataframe(
        self, pair: str, dataframe: pd.DataFrame
    ) -> pd.DataFrame:
        repaired = _dedupe_historic_predictions_on_date_pred(self.historic_predictions[pair], pair)
        self.historic_predictions[pair] = repaired
        self.model_return_values[pair] = _align_historic_predictions(repaired, dataframe)
        return original_attach(self, pair, dataframe)

    replacements = (
        set_initial_return_values,
        append_model_predictions,
        attach_return_values_to_return_dataframe,
    )
    if original_repair is not None:

        @wraps(original_repair)
        def repair_historic_predictions(self, pair: str, pair_df: pd.DataFrame) -> pd.DataFrame:
            if "date_pred" in pair_df:
                pair_df = _dedupe_historic_predictions_on_date_pred(pair_df, pair)
            return original_repair(self, pair, pair_df)

        replacements += (repair_historic_predictions,)
    for name, replacement, needed in zip(names, replacements, pending, strict=True):
        if needed:
            setattr(replacement, _DATE_PRED_DEDUP_SENTINEL, True)
            setattr(FreqaiDataDrawer, name, replacement)


_install_date_pred_dedup_patch()

ModelType = Literal["PPO", "RecurrentPPO", "MaskablePPO", "DQN", "QRDQN"]
ScheduleTypeKnown = Literal["linear", "constant"]
ScheduleType = ScheduleTypeKnown | Literal["unknown"]
ExitPotentialMode = Literal[
    "canonical",
    "non_canonical",
    "progressive_release",
    "spike_cancel",
    "retain_previous",
]
TransformFunction = Literal["tanh", "softsign", "arctan", "sigmoid", "softsign_sqrt", "clip"]
ExitAttenuationMode = Literal["sqrt", "linear", "power", "half_life"]
ActivationFunction = Literal["relu", "tanh", "elu", "leaky_relu"]
OptimizerClassOptuna = Literal["adamw", "rmsprop"]
OptimizerClass = OptimizerClassOptuna | Literal["adam"]
NetArchSize = Literal["small", "medium", "large", "extra_large"]
StorageBackend = Literal["sqlite", "file"]
SamplerType = Literal["tpe", "auto"]
_StorageFactory = Callable[[Path], JournalStorage]


class _Samplers(NamedTuple):
    tpe: Literal["tpe"] = "tpe"
    auto: Literal["auto"] = "auto"


@dataclass(frozen=True)
class _PredictionGeometry:
    """Window geometry shared by the prediction helpers."""

    window_size: int
    frame_stacking: int
    frame_stacking_enabled: bool
    step: pd.Timedelta


@dataclass
class _PredictionRun:
    """Mutable per-call state for ``ReforceXY.rl_model_predict``.

    The frame buffer keeps its identity, but prediction rebinds ``lstm_states``
    to the array returned by the model and reset replaces ``episode_start`` with
    a new array. Only after a successful prediction is that new array flipped
    in place, so no field other than the frame buffer guarantees identity.
    """

    model: Any
    dk: FreqaiDataKitchen
    np_dataframe: NDArray[np.float32]
    geometry: _PredictionGeometry
    add_state_info: bool
    inference_masking: bool
    produced: NDArray[np.bool_]
    frame_buffer: deque[NDArray[np.float32]]
    frame_validity: deque[bool]
    lstm_states: tuple[NDArray[np.float32], NDArray[np.float32]] | None
    episode_start: NDArray[np.bool_]
    zero_frame: NDArray[np.float32] | None = None
    virtual_position: Positions = Positions.Neutral
    virtual_trade_duration: int = 0


def _update_virtual_position(action: int, position: Positions) -> Positions:
    """Advance the backtest-only virtual position from a predicted action."""
    if action == Actions.Long_enter.value and position == Positions.Neutral:
        return Positions.Long
    if action == Actions.Short_enter.value and position == Positions.Neutral:
        return Positions.Short
    if action == Actions.Long_exit.value and position == Positions.Long:
        return Positions.Neutral
    if action == Actions.Short_exit.value and position == Positions.Short:
        return Positions.Neutral
    return position


def _update_virtual_trade_duration(
    virtual_position: Positions,
    previous_virtual_position: Positions,
    current_virtual_trade_duration: int,
) -> int:
    """Count consecutive candles spent in the same virtual trade."""
    if virtual_position != Positions.Neutral:
        if previous_virtual_position == Positions.Neutral:
            return 1
        return current_virtual_trade_duration + 1
    return 0


def _resolve_prediction_dates(dk: FreqaiDataKitchen, n: int) -> pd.DatetimeIndex | None:
    """Return aligned prediction dates, refusing a length mismatch."""
    dates = getattr(dk, "data_dictionary", {}).get("prediction_dates")
    dates = (
        pd.DatetimeIndex(pd.to_datetime(dates["date"], utc=True)).as_unit("ns")
        if dates is not None
        else None
    )
    if dates is not None and len(dates) != n:
        raise ValueError(
            f"Predict [{dk.pair}]: prediction dates must align with feature rows: "
            f"expected {n}, got {len(dates)}"
        )
    return dates


def _stack_observations(
    run: _PredictionRun, np_observation: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Stack the retained frame window into the model observation shape."""
    if run.geometry.frame_stacking_enabled:
        run.frame_buffer.append(np_observation.copy())
        if len(run.frame_buffer) < run.geometry.frame_stacking:
            pad_count = run.geometry.frame_stacking - len(run.frame_buffer)
            if run.zero_frame is None:
                run.zero_frame = np.zeros_like(np_observation, dtype=np.float32)
            padded = [run.zero_frame] * pad_count + list(run.frame_buffer)
        else:
            padded = list(run.frame_buffer)
        stacked = np.concatenate(padded, axis=1)
        return stacked.reshape(1, stacked.shape[0], stacked.shape[1])
    return np_observation.reshape(1, np_observation.shape[0], np_observation.shape[1])


def _reset_recurrent_state(run: _PredictionRun) -> None:
    """Restart the recurrent state and flag a new episode for the model.

    ``episode_start`` is replaced here and flipped in place right after a
    successful prediction; both behaviours feed the same array held by the
    cache, so neither may be "simplified" into the other.
    """
    run.lstm_states = None
    run.episode_start = np.array([True], dtype=bool)


def _window_gap_requires_reset(
    dates: pd.DatetimeIndex | None, start_idx: int, end: int, step: pd.Timedelta
) -> bool:
    """Whether a candle gap invalidates the live frame and recurrent state."""
    return bool(dates is not None and start_idx > 0 and dates[end - 1] - dates[end - 2] != step)


def _window_is_valid(
    source_valid: NDArray[np.bool_], start_idx: int, end: int, contiguous: bool
) -> bool:
    """A row is writable only when its source and window dates are both valid."""
    return bool(source_valid[start_idx:end].all() and contiguous)


def _prediction_write_value(
    valid: bool, frame_stacking_enabled: bool, frame_validity: deque[bool]
) -> int:
    """``do_predict`` value for this window: 1 only when every frame is valid."""
    return int(valid and (not frame_stacking_enabled or all(frame_validity)))


def _window_is_contiguous(
    dates: pd.DatetimeIndex | None, start_idx: int, end: int, step: pd.Timedelta
) -> bool:
    """Whether one prediction window spans consecutive, non-null candle dates."""
    if dates is None:
        return True
    window = dates[start_idx:end]
    return bool(
        not window.hasnans
        and (np.diff(window.to_numpy(dtype="datetime64[ns]")) == step.to_timedelta64()).all()
    )


def _advance_virtual_tracking(run: _PredictionRun, end_idx: int, action: int) -> None:
    """Update backtest-only virtual position and trade duration for one row."""
    previous_virtual_position = run.virtual_position
    do_predict = getattr(run.dk, "do_predict", None)
    if do_predict is None or do_predict[end_idx - 1] == 1:
        run.virtual_position = _update_virtual_position(action, run.virtual_position)
    run.virtual_trade_duration = _update_virtual_trade_duration(
        run.virtual_position,
        previous_virtual_position,
        run.virtual_trade_duration,
    )


def _log_predicted_action(pair: str, action: int, stacklevel: int) -> None:
    """Log the chosen action, attributed to the calling prediction method.

    ``stacklevel`` points at the prediction method that invoked this helper,
    so one frame is added for the helper itself.
    """
    logger.debug(
        "Predict [%s]: predicted action=%s (%d)",
        pair,
        Actions(action).name,
        action,
        stacklevel=stacklevel + 1,
    )


matplotlib.use("Agg")
logger = logging.getLogger(__name__)


def _is_number(value: Any) -> bool:
    """Return True for a finite-numeric check input, excluding booleans."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """Return True when the value is a finite number."""
    if not _is_number(value):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except Exception:
        return False


def _accumulate_step_infos(
    infos_list: list[Any],
) -> tuple[dict[str, list[float]], dict[str, set[Any]], int]:
    """Split rollout info values into numeric accumulators and distinct categories."""
    numeric_acc: dict[str, list[float]] = defaultdict(list)
    non_numeric_values: dict[str, set[Any]] = defaultdict(set)
    filtered_values = 0

    for info_dict in infos_list:
        if not isinstance(info_dict, dict):
            continue
        for k, v in info_dict.items():
            if k in {"episode", "terminal_observation", "TimeLimit.truncated"}:
                continue
            if _is_finite_number(v):
                numeric_acc[k].append(float(v))
            elif _is_number(v):
                filtered_values += 1
            else:
                non_numeric_values[k].add(v)

    return numeric_acc, non_numeric_values, filtered_values


def _aggregate_numeric_step_info(
    numeric_acc: dict[str, list[float]],
) -> dict[str, Any]:
    """Average numeric rollout values and add spread and percentile statistics."""
    aggregated_info: dict[str, Any] = {}
    for k, values in numeric_acc.items():
        if not values:
            continue
        aggregated_info[k] = np.mean(values)
        if len(values) > 1:
            with suppress(Exception):
                aggregated_info[f"{k}_std"] = np.std(values, ddof=1)

    for key in ("reward", "pnl"):
        values = numeric_acc.get(key)
        if values:
            try:
                np_values = np.asarray(values, dtype=float)
                aggregated_info[f"{key}_min"] = float(np.min(np_values))
                aggregated_info[f"{key}_max"] = float(np.max(np_values))
                percentiles = np.percentile(np_values, [25, 50, 75, 90])
                aggregated_info[f"{key}_p25"] = float(percentiles[0])
                aggregated_info[f"{key}_p50"] = float(percentiles[1])
                aggregated_info[f"{key}_p75"] = float(percentiles[2])
                aggregated_info[f"{key}_p90"] = float(percentiles[3])
                med = float(percentiles[1])
                mad = float(np.median(np.abs(np_values - med)))
                aggregated_info[f"{key}_mad"] = mad
            except Exception:
                pass

    return aggregated_info


def _aggregate_categorical_step_info(
    non_numeric_values: dict[str, set[Any]],
) -> dict[str, Any]:
    """Record distinct non-numeric rollout values, not a statistical mode.

    A single distinct value is reported as-is; disagreement between rollouts
    is reported as ``"mixed"`` rather than picking a frequency-based mode.
    """
    aggregated_info: dict[str, Any] = {}
    for k, values in non_numeric_values.items():
        if not values:
            continue
        if len(values) == 1:
            with suppress(Exception):
                aggregated_info[f"{k}_mode"] = next(iter(values))
        else:
            aggregated_info[f"{k}_mode"] = "mixed"
    return aggregated_info


def _aggregate_step_infos(
    infos_list: list[Any],
) -> tuple[dict[str, Any], int, int]:
    """Aggregate rollout infos; return qualified metrics, info count and filtered count."""
    numeric_acc, non_numeric_values, filtered_values = _accumulate_step_infos(infos_list)
    aggregated_info = _aggregate_numeric_step_info(numeric_acc)
    aggregated_info.update(_aggregate_categorical_step_info(non_numeric_values))
    qualified = {f"info/{key}": value for key, value in aggregated_info.items()}
    return qualified, len(infos_list), filtered_values


def _aggregate_tensorboard_metrics(
    tensorboard_metrics_list: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    """Stream each environment's metrics into per-category sums and counts.

    The first non-finite value is kept until a finite contribution arrives;
    later non-finite values never erase it.
    """
    aggregated_tensorboard_metrics: dict[str, dict[str, Any]] = defaultdict(dict)
    aggregated_tensorboard_metric_counts: dict[str, dict[str, int]] = defaultdict(dict)
    for env_metrics in tensorboard_metrics_list or []:
        if not isinstance(env_metrics, dict):
            continue
        for category, metrics in env_metrics.items():
            if not isinstance(metrics, dict):
                continue
            category_totals = aggregated_tensorboard_metrics[category]
            category_counts = aggregated_tensorboard_metric_counts[category]
            for metric, value in metrics.items():
                _accumulate_tensorboard_metric(category_totals, category_counts, metric, value)
    return dict(aggregated_tensorboard_metrics), dict(aggregated_tensorboard_metric_counts)


def _accumulate_tensorboard_metric(
    category_totals: dict[str, Any],
    category_counts: dict[str, int],
    metric: str,
    value: Any,
) -> None:
    """Fold one tensorboard value into its category totals and finite count."""
    total, count = _sum_tensorboard_metric(category_totals.get(metric, 0.0), value)
    if count == 0:
        if category_counts.get(metric, 0) == 0:
            category_totals[metric] = value
        return
    category_totals[metric] = total
    category_counts[metric] = category_counts.get(metric, 0) + count


def _sum_tensorboard_metric(current: Any, value: Any) -> tuple[Any, int]:
    """Return the next sum and the number of finite contributions."""
    if not _is_finite_number(value):
        return current, 0
    try:
        return float(current) + float(value), 1
    except (ValueError, TypeError):
        return float(value), 1


def _category_count_records(infos_list: list[Any]) -> list[tuple[str, Any]]:
    """Build action and position count and ratio records from rollout infos."""
    cat_keys = ("action", "position")
    cat_counts: dict[str, dict[Any, int]] = {k: defaultdict(int) for k in cat_keys}
    cat_totals: dict[str, int] = dict.fromkeys(cat_keys, 0)
    for info_dict in infos_list:
        if not isinstance(info_dict, dict):
            continue
        for k in cat_keys:
            if k in info_dict:
                v = info_dict.get(k)
                cat_counts[k][v] += 1
                cat_totals[k] += 1

    records: list[tuple[str, Any]] = []
    for k, counts in cat_counts.items():
        cat_total = max(1, int(cat_totals.get(k, 0)))
        for name, cnt in counts.items():
            name = str(name)
            records.append((f"info/{k}/{name}_count", int(cnt)))
            records.append((f"info/{k}/{name}_ratio", float(cnt) / float(cat_total)))
    return records


def _tensorboard_metric_records(
    aggregated_tensorboard_metrics: dict[str, dict[str, Any]],
    aggregated_tensorboard_metric_counts: dict[str, dict[str, int]],
) -> list[tuple[str, Any]]:
    """Build sum and mean records for aggregated tensorboard metrics."""
    records: list[tuple[str, Any]] = []
    for category, metrics in aggregated_tensorboard_metrics.items():
        if isinstance(metrics, dict):
            for metric, value in metrics.items():
                records.append((f"{category}/{metric}_sum", value))
                count = aggregated_tensorboard_metric_counts.get(category, {}).get(metric)
                if _is_finite_number(value) and isinstance(count, int) and count > 0:
                    records.append((f"{category}/{metric}_mean", float(value) / float(count)))
    return records


def _tensorboard_metrics_list(environment: Any) -> list[Any]:
    """Read the environment tensorboard metrics, tolerating read failures."""
    try:
        return environment.get_attr("tensorboard_metrics")
    except Exception:
        return []


def _model_update_count(model: Any) -> int | float | None:
    """Return the model update count when it is a finite numeric scalar."""
    try:
        n_updates = getattr(model, "n_updates", None)
        if n_updates is None:
            n_updates = getattr(model, "_n_updates", None)
        if not _is_finite_number(n_updates):
            return None
        return n_updates
    except Exception:
        return None


def _training_progress(num_timesteps: int, total_timesteps: int | None) -> tuple[float, float]:
    """Return training progress done and remaining fractions."""
    if total_timesteps is not None and not np.isclose(total_timesteps, 0.0):
        progress_done = float(num_timesteps) / float(total_timesteps)
        progress_done = np.clip(progress_done, 0.0, 1.0)
    else:
        progress_done = 0.0
    return float(progress_done), 1.0 - float(progress_done)


def _training_hyperparameter_records(
    callback: Any, progress_remaining: float
) -> list[tuple[str, float]]:
    """Collect learning-rate, clip-range and exploration-rate records."""
    records: list[tuple[str, float]] = []
    try:
        lr = getattr(callback.model, "learning_rate", None)
        lr = ReforceXY._evaluate_schedule_value(lr, progress_remaining)
        if _is_finite_number(lr):
            records.append(("train/learning_rate", float(lr)))
    except Exception:
        pass

    if ReforceXY._MODEL_TYPES[0] in callback.model.__class__.__name__:  # "PPO"
        try:
            cr = getattr(callback.model, "clip_range", None)
            cr = ReforceXY._evaluate_schedule_value(cr, progress_remaining)
            if _is_finite_number(cr):
                records.append(("train/clip_range", float(cr)))
        except Exception:
            pass

    if ReforceXY._MODEL_TYPES[3] in callback.model.__class__.__name__:  # "DQN"
        try:
            er = getattr(callback.model, "exploration_rate", None)
            if _is_finite_number(er):
                records.append(("train/exploration_rate", float(er)))
        except Exception:
            pass

    return records


class ReforceXY(BaseReinforcementLearningModel):
    """
    Custom Freqtrade Freqai reinforcement learning prediction model.
    User configuration: ReforceXY/README.md. Example fragment:
    {
        "freqaimodel": "ReforceXY",
        "strategy": "RLAgentStrategy",
        ...
        "freqai": {
            ...
            "fit_live_predictions_candles": 0,      // Optional non-negative integer; omitted or 0 disables action statistics
            // Live/dry-run: latest N persisted produced observations per pair.
            // Initial full-frame predictions are bootstrap samples, not observations.
            // Available observations are used after the next actual prediction append
            // and survive restarts. Downtime and expired status 2 do not count;
            // neutral/exit actions and recorded rejected predictions do. Legacy history
            // without provenance cannot distinguish bootstrap from rejected status 0:
            // those ambiguous rows are excluded. Backtests use the previous N rows.
            // Numeric objects are coerced; non-finite samples are ignored. Empty finite
            // samples yield zeros; constants have zero spread; nonnumeric objects are skipped.
            // Statistics do not gate RL actions. Population standard deviation is used.
            "model_training_parameters": {
                "device": "auto",                   // PyTorch device (auto|cpu|cuda|cuda:0)
                "gpu_memory_fraction": null,        // GPU VRAM fraction limit per process (0.0, 1.0], null disables
            },
            "rl_config": {
                ...
                "n_envs": 1,                        // Number of DummyVecEnv or SubProcVecEnv training environments
                "n_eval_envs": 1,                   // Number of DummyVecEnv or SubProcVecEnv evaluation environments
                "multiprocessing": false,           // Use SubprocVecEnv if n_envs>1 (otherwise DummyVecEnv)
                "eval_multiprocessing": false,      // Use SubprocVecEnv if n_eval_envs>1 (otherwise DummyVecEnv)
                "frame_stacking": 0,                // Number of VecFrameStack stacks (set > 1 to use)
                "inference_masking": true,          // Enable action masking during inference
                "lr_schedule": false,               // Enable learning rate linear schedule
                "cr_schedule": false,               // Enable clip range linear schedule
                "n_eval_steps": 10_000,             // Number of environment steps between evaluations
                "n_eval_episodes": 5,               // Number of episodes per evaluation
                "max_no_improvement_evals": 0,      // Maximum consecutive evaluations without a new best model
                "min_evals": 0,                     // Number of evaluations before start to count evaluations without improvements
                "check_envs": true,                 // Check that an environment follows Gym API
                "tensorboard_throttle": 1,          // Collect info metrics when aggregate num_timesteps is divisible by this value
                "plot_new_best": false,             // Enable tensorboard rollout plot upon finding a new best model
                "plot_window": 2000,                // Environment history window used for tensorboard rollout plot
            },
            "rl_config_optuna": {
                "enabled": false,                   // Enable hyperopt
                "n_trials": 100,                    // Number of trials
                "n_startup_trials": 15,             // Number of initial random trials for TPESampler
                "timeout_hours": 0,                 // Soft HPO hours checked between trials; final fit/evaluation excluded (0 disables)
                "continuous": false,                // If true, delete/recreate the study on each optimize call
                "warm_start": false,                // If true, enqueue previous best params if exists
                "sampler": "tpe",                   // Optuna sampler (tpe|auto)
                "storage": "sqlite",                // Optuna storage backend (sqlite|file)
                "purge_period": 0,                  // Purge Optuna study every X retrains (0 disables)
                "seed": 42,                         // RNG seed
            }
        }
    }

    Continual learning keeps the deployed policy's fitted feature coordinates frozen,
    including feature selection and scaling. Reset trained models or use a new
    freqai.identifier to change those coordinates.
    First training and continual_learning=false use fresh pipelines and policies.
    Hyperopt always uses fresh current-window pipelines and cold policies; final
    continuation uses the original raw split in the deployed coordinates. Selected
    constructor/network parameters do not rebuild an existing policy's architecture;
    a resumed policy keeps its own discount gamma for environment reward shaping.
    Raw OHLC prices are preserved separately for every environment. Noise augments
    training features only, never evaluation or prediction features.
    Prediction uses the best checkpoint selected by the current fit's evaluation,
    falling back to the final policy if no usable current checkpoint was selected.

    Requirements:
        - pip install optuna optunahub -r https://hub.optuna.org/samplers/auto_sampler/requirements.txt

    Optional:
        - pip install optuna-dashboard
    """

    _LOG_2: Final[float] = math.log(2.0)

    _DEPLOYMENT_COORDINATE_MARKER_KEY: Final[str] = "reforcexy_deployment_coordinates"
    _DEPLOYMENT_COORDINATE_GENERATION: Final[str] = "chronological-frozen-pipelines-pbrs-v4"

    DEFAULT_BASE_FACTOR: Final[float] = 100.0
    DEFAULT_DISCOUNT_GAMMA: Final[float] = 0.95
    DEFAULT_SEED: Final[int] = 42
    DEFAULT_OPTUNA_SEED: Final[int] = 42
    DEFAULT_N_ENVS: Final[int] = 1
    DEFAULT_N_EVAL_ENVS: Final[int] = 1
    DEFAULT_FRAME_STACKING: Final[int] = 0
    DEFAULT_N_EVAL_STEPS: Final[int] = 10_000
    DEFAULT_N_EVAL_EPISODES: Final[int] = 5
    DEFAULT_TENSORBOARD_THROTTLE: Final[int] = 1
    DEFAULT_OPTUNA_PURGE_PERIOD: Final[int] = 0

    DEFAULT_MAX_TRADE_DURATION_CANDLES: Final[int] = 128
    DEFAULT_IDLE_DURATION_MULTIPLIER: Final[int] = 4

    DEFAULT_EXIT_POTENTIAL_DECAY: Final[float] = 0.5
    DEFAULT_ENTRY_ADDITIVE_ENABLED: Final[bool] = False
    DEFAULT_ENTRY_ADDITIVE_RATIO: Final[float] = 0.0625
    DEFAULT_ENTRY_ADDITIVE_GAIN: Final[float] = 1.0
    DEFAULT_HOLD_POTENTIAL_ENABLED: Final[bool] = False
    DEFAULT_HOLD_POTENTIAL_RATIO: Final[float] = 0.001
    DEFAULT_HOLD_POTENTIAL_GAIN: Final[float] = 1.0
    DEFAULT_EXIT_ADDITIVE_ENABLED: Final[bool] = False
    DEFAULT_EXIT_ADDITIVE_RATIO: Final[float] = 0.0625
    DEFAULT_EXIT_ADDITIVE_GAIN: Final[float] = 1.0

    DEFAULT_EXIT_PLATEAU: Final[bool] = True
    DEFAULT_EXIT_PLATEAU_GRACE: Final[float] = 1.0
    DEFAULT_EXIT_LINEAR_SLOPE: Final[float] = 1.0
    DEFAULT_EXIT_HALF_LIFE: Final[float] = 0.5

    DEFAULT_PNL_AMPLIFICATION_SENSITIVITY: Final[float] = 2.0
    DEFAULT_WIN_REWARD_FACTOR: Final[float] = 2.0
    DEFAULT_EFFICIENCY_WEIGHT: Final[float] = 1.0
    DEFAULT_EFFICIENCY_CENTER: Final[float] = 0.5

    DEFAULT_INVALID_ACTION: Final[float] = -2.0
    DEFAULT_IDLE_PENALTY_RATIO: Final[float] = 1.0
    DEFAULT_IDLE_PENALTY_POWER: Final[float] = 1.025
    DEFAULT_HOLD_PENALTY_RATIO: Final[float] = 1.0
    DEFAULT_HOLD_PENALTY_POWER: Final[float] = 1.025

    DEFAULT_CHECK_INVARIANTS: Final[bool] = True
    DEFAULT_EXIT_FACTOR_THRESHOLD: Final[float] = 1_000.0

    DEFAULT_EFFICIENCY_MIN_RANGE_EPSILON: Final[float] = 1e-6
    DEFAULT_EFFICIENCY_MIN_RANGE_FRACTION: Final[float] = 0.01

    _MODEL_TYPES: Final[tuple[ModelType, ...]] = (
        "PPO",
        "RecurrentPPO",
        "MaskablePPO",
        "DQN",
        "QRDQN",
    )
    _MODEL_TYPES_SET: Final[frozenset[ModelType]] = frozenset(_MODEL_TYPES)
    _SCHEDULE_TYPES_KNOWN: Final[tuple[ScheduleTypeKnown, ...]] = ("linear", "constant")
    _SCHEDULE_TYPES: Final[tuple[ScheduleType, ...]] = (
        *_SCHEDULE_TYPES_KNOWN,
        "unknown",
    )
    _EXIT_POTENTIAL_MODES: Final[tuple[ExitPotentialMode, ...]] = (
        "canonical",
        "non_canonical",
        "progressive_release",
        "spike_cancel",
        "retain_previous",
    )
    _EXIT_POTENTIAL_MODES_SET: Final[frozenset[ExitPotentialMode]] = frozenset(
        _EXIT_POTENTIAL_MODES
    )
    _TRANSFORM_FUNCTIONS: Final[tuple[TransformFunction, ...]] = (
        "tanh",
        "softsign",
        "arctan",
        "sigmoid",
        "softsign_sqrt",
        "clip",
    )
    _TRANSFORM_FUNCTIONS_SET: Final[frozenset[TransformFunction]] = frozenset(_TRANSFORM_FUNCTIONS)
    _EXIT_ATTENUATION_MODES: Final[tuple[ExitAttenuationMode, ...]] = (
        "sqrt",
        "linear",
        "power",
        "half_life",
    )
    _ACTIVATION_FUNCTIONS: Final[tuple[ActivationFunction, ...]] = (
        "relu",
        "tanh",
        "elu",
        "leaky_relu",
    )
    _OPTIMIZER_CLASSES_OPTUNA: Final[tuple[OptimizerClassOptuna, ...]] = (
        "adamw",
        "rmsprop",
    )
    _OPTIMIZER_CLASSES: Final[tuple[OptimizerClass, ...]] = (
        *_OPTIMIZER_CLASSES_OPTUNA,
        "adam",
    )
    # Shared by named architectures and plain-configuration fallbacks.
    _NET_ARCH_WIDTHS: Final[dict[NetArchSize, int]] = {
        "small": 128,
        "medium": 256,
        "large": 512,
        "extra_large": 1024,
    }
    _NET_ARCH_SIZES: Final[tuple[NetArchSize, ...]] = tuple(_NET_ARCH_WIDTHS)
    _STORAGE_BACKENDS: Final[tuple[StorageBackend, ...]] = ("sqlite", "file")
    _SAMPLERS: Final[_Samplers] = _Samplers()
    _JOURNAL_TAIL_PROBE_BYTES: Final[int] = 64 * 1024
    _JOURNAL_OP_CODE_KEY: Final[str] = "op_code"
    _JOURNAL_OPERATION_CODES: Final[frozenset[int]] = frozenset(range(10))
    _JOURNAL_RECOVERABLE_ERRORS: Final[type[Exception] | tuple[type[Exception], ...]] = (
        KeyError,
        AssertionError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    )
    _QUARANTINE_TAG: Final[str] = "corrupt"
    _QUARANTINE_TIE_BREAK_LIMIT: Final[int] = 99
    _BEST_PARAMS_LOCK_FILENAME: Final[str] = ".hyperopt-best-params.lock"
    # Bump on objective changes that make persisted trials or best params incompatible.
    _OPTUNA_OBJECTIVE_IDENTITY: Final[str] = "unshaped-evaluation-temporal-costs-pair-fees-v7"
    _PPO_N_STEPS: Final[tuple[int, ...]] = (512, 1024, 2048, 4096)
    _PPO_N_STEPS_MIN: Final[int] = min(_PPO_N_STEPS)
    _PPO_N_STEPS_MAX: Final[int] = max(_PPO_N_STEPS)
    _DQN_TRAIN_FREQS: Final[tuple[int, ...]] = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    _HYPEROPT_EVAL_FREQ_REDUCTION_FACTOR: Final[float] = 4.0

    _action_masks_cache: ClassVar[dict[tuple[bool, float], NDArray[np.bool_]]] = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        fit_live_predictions_candles: Any = self.freqai_info.get("fit_live_predictions_candles", 0)
        # Freqtrade's schema validates the integer type, not the range; a
        # negative window produces NaN backtest label statistics.
        if (
            isinstance(fit_live_predictions_candles, bool)
            or not isinstance(fit_live_predictions_candles, int)
            or fit_live_predictions_candles < 0
        ):
            raise ValueError(
                f"Config [global]: fit_live_predictions_candles="
                f"{fit_live_predictions_candles!r} invalid; "
                "must be a non-negative integer (0 disables action statistics)"
            )
        self.freqai_info["fit_live_predictions_candles"] = fit_live_predictions_candles

        self.pairs: list[str] = self.config.get("exchange", {}).get("pair_whitelist")
        if not self.pairs:
            raise ValueError(
                "Config [global]: missing 'pair_whitelist' in exchange section "
                "or StaticPairList method not defined in pairlists configuration"
            )
        self.action_masking: bool = self.model_type == ReforceXY._MODEL_TYPES[2]  # "MaskablePPO"
        self.rl_config.setdefault("action_masking", self.action_masking)
        self.inference_masking: bool = self.rl_config.get("inference_masking", True)
        self.recurrent: bool = self.model_type == ReforceXY._MODEL_TYPES[1]  # "RecurrentPPO"
        self.lr_schedule: bool = self.rl_config.get("lr_schedule", False)
        self.cr_schedule: bool = self.rl_config.get("cr_schedule", False)
        self.n_envs: int = self.rl_config.get("n_envs", ReforceXY.DEFAULT_N_ENVS)
        self.n_eval_envs: int = self.rl_config.get("n_eval_envs", ReforceXY.DEFAULT_N_EVAL_ENVS)
        self.multiprocessing: bool = self.rl_config.get("multiprocessing", False)
        self.eval_multiprocessing: bool = self.rl_config.get("eval_multiprocessing", False)
        self.frame_stacking: int = self.rl_config.get(
            "frame_stacking", ReforceXY.DEFAULT_FRAME_STACKING
        )
        self.n_eval_steps: int = self.rl_config.get("n_eval_steps", ReforceXY.DEFAULT_N_EVAL_STEPS)
        self.n_eval_episodes: int = self.rl_config.get(
            "n_eval_episodes", ReforceXY.DEFAULT_N_EVAL_EPISODES
        )
        self.max_no_improvement_evals: int = self.rl_config.get("max_no_improvement_evals", 0)
        self.min_evals: int = self.rl_config.get("min_evals", 0)
        self.rl_config.setdefault("tensorboard_throttle", ReforceXY.DEFAULT_TENSORBOARD_THROTTLE)
        self.plot_new_best: bool = self.rl_config.get("plot_new_best", False)
        self.check_envs: bool = self.rl_config.get("check_envs", True)
        self.progressbar_callback: ProgressBarCallback | None = None
        # Optuna hyperopt
        self.rl_config_optuna: dict[str, Any] = self.freqai_info.get("rl_config_optuna", {})
        self.hyperopt: bool = (
            self.freqai_info.get("enabled", False)
            and self.rl_config_optuna.get("enabled", False)
            and self.data_split_parameters.get("test_size", 0.1) > 0
        )
        self.optuna_timeout_hours: float = self.rl_config_optuna.get("timeout_hours", 0)
        self.optuna_n_trials: int = self.rl_config_optuna.get("n_trials", 100)
        self.optuna_n_startup_trials: int = self.rl_config_optuna.get("n_startup_trials", 15)
        self.optuna_purge_period: int = int(
            self.rl_config_optuna.get("purge_period", ReforceXY.DEFAULT_OPTUNA_PURGE_PERIOD)
        )
        self.optuna_eval_callback: MaskableTrialEvalCallback | None = None
        self._model_params_cache: dict[str, Any] | None = None
        self._frame_buffers: dict[str, tuple[Any, deque[NDArray[np.float32]]]] = {}
        self._lstm_states_cache: dict[
            str,
            tuple[
                int,
                tuple[NDArray[np.float32], NDArray[np.float32]] | None,
                NDArray[np.bool_],
            ],
        ] = {}
        self.unset_unsupported()
        self._configure_gpu_memory()
        self._install_replay_persistence()
        self._install_prediction_provenance()

    def start(self, dataframe: pd.DataFrame, metadata: dict, strategy: Any) -> pd.DataFrame:
        _validate_archived_strategy_source(strategy)
        return super().start(dataframe, metadata, strategy)

    def _ensure_history_schema(self, dk: FreqaiDataKitchen, pair: str) -> None:
        """Extend restored history without inventing past observations or metadata."""
        if pair not in self.dd.historic_predictions:
            return
        history = _ensure_produced_prediction_column(self.dd.historic_predictions[pair])
        columns = dict.fromkeys(dk.label_list + dk.unique_class_list, np.nan)
        for label in dk.label_list + dk.unique_class_list:
            columns[f"{label}_mean"] = np.nan
            columns[f"{label}_std"] = np.nan
        columns.update(dk.data.get("extra_returns_per_train", {}))
        if self.ft_params.get("DI_threshold", 0) > 0:
            columns["DI_values"] = np.nan
        for column, value in columns.items():
            if column not in history:
                dtype = (
                    float
                    if isinstance(value, (int, float, np.number))
                    and not isinstance(value, (bool, np.bool_))
                    else object
                )
                history[column] = pd.Series(np.nan, index=history.index, dtype=dtype)
        self.dd.historic_predictions[pair] = history

    def _install_prediction_provenance(self) -> None:
        """Keep live observation metadata local to this model's drawer instance."""
        drawer = self.dd
        set_initial = drawer.set_initial_return_values
        append = drawer.append_model_predictions
        attach = drawer.attach_return_values_to_return_dataframe
        load = drawer.load_historic_predictions_from_disk

        def migrate() -> None:
            for pair, history in drawer.historic_predictions.items():
                if "date_pred" in history:
                    drawer.historic_predictions[pair] = _ensure_produced_prediction_column(history)

        @wraps(load)
        def load_with_provenance() -> bool:
            loaded = load()
            migrate()
            return loaded

        @wraps(set_initial)
        def set_initial_with_provenance(
            pair: str, pred_df: pd.DataFrame, dataframe: pd.DataFrame
        ) -> None:
            history = _dedupe_historic_predictions_on_date_pred(
                _ensure_produced_prediction_column(drawer.historic_predictions[pair]), pair
            )
            drawer.historic_predictions[pair] = history
            missing = history.set_index("date_pred").isna()
            set_initial(pair, pred_df, dataframe)
            result = drawer.historic_predictions[pair]
            old_missing = missing.reindex(pd.DatetimeIndex(result["date_pred"]), fill_value=False)
            old_missing.index = result.index
            result[missing.columns] = result[missing.columns].mask(old_missing)
            result.loc[~result["date_pred"].isin(missing.index), _PRODUCED_PREDICTION_COLUMN] = (
                False
            )
            drawer.model_return_values[pair] = _align_historic_predictions(
                drawer.historic_predictions[pair], dataframe
            )

        @wraps(append)
        def append_with_provenance(
            pair: str,
            predictions: pd.DataFrame,
            do_preds: NDArray[np.int_],
            dk: FreqaiDataKitchen,
            strat_df: pd.DataFrame,
        ) -> None:
            self._ensure_history_schema(dk, pair)
            old_dates = pd.DatetimeIndex(drawer.historic_predictions[pair]["date_pred"])
            append(pair, predictions, do_preds, dk, strat_df)
            history = drawer.historic_predictions[pair]
            history.loc[~history["date_pred"].isin(old_dates), _PRODUCED_PREDICTION_COLUMN] = False
            # The native writer may return without writing an older candle.
            if (
                not history.empty
                and not strat_df.empty
                and pd.to_datetime(history["date_pred"].iloc[-1], utc=True)
                == pd.to_datetime(strat_df["date"].iloc[-1], utc=True)
            ):
                produced = dk.__dict__.get("_reforcexy_prediction_produced")
                history.at[history.index[-1], _PRODUCED_PREDICTION_COLUMN] = bool(
                    do_preds[-1] != 2 and (produced is None or produced[-1])
                )
            drawer.model_return_values[pair] = _align_historic_predictions(history, strat_df)

        @wraps(attach)
        def attach_without_provenance(pair: str, dataframe: pd.DataFrame) -> pd.DataFrame:
            return attach(pair, dataframe).drop(
                columns=_PRODUCED_PREDICTION_COLUMN, errors="ignore"
            )

        migrate()
        drawer.load_historic_predictions_from_disk = load_with_provenance
        drawer.set_initial_return_values = set_initial_with_provenance
        drawer.append_model_predictions = append_with_provenance
        drawer.attach_return_values_to_return_dataframe = attach_without_provenance

    def _install_replay_persistence(self) -> None:
        save_data = self.dd.save_data

        @wraps(save_data)
        def save_with_replay(model, coin, dk):
            dk.data = dk.data.copy()
            dk.data.pop("reforcexy_replay", None)
            if hasattr(model, "save_replay_buffer"):
                dk.data_path.mkdir(parents=True, exist_ok=True)
                filename = f"{dk.model_filename}_replay_{uuid4().hex}.pkl"
                destination = dk.data_path / filename
                temporary = destination.with_suffix(".tmp")
                try:
                    model.save_replay_buffer(temporary)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
                dk.data["reforcexy_replay"] = filename
            return save_data(model, coin, dk)

        self.dd.save_data = save_with_replay

    @staticmethod
    def _restore_replay(model: Any, metadata: dict[str, Any], directory: Path, pair: str) -> None:
        if not hasattr(model, "load_replay_buffer"):
            return
        filename = metadata.get("reforcexy_replay")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise DependencyException(
                f"Training [{pair}]: DQN/QRDQN replay metadata is missing or incompatible; "
                "reset trained models or use a new freqai.identifier"
            )
        model.load_replay_buffer(directory / filename)
        replay = model.replay_buffer
        if (
            replay.observation_space != model.observation_space
            or replay.action_space != model.action_space
            or replay.n_envs != model.n_envs
        ):
            raise DependencyException(
                f"Training [{pair}]: DQN/QRDQN replay buffer is incompatible; reset trained "
                "models or use a new freqai.identifier"
            )

    def _configure_gpu_memory(self) -> None:
        """
        Configure GPU memory fraction limit from model_training_parameters.
        Called after config validation, before any CUDA operations.
        """
        gpu_memory_fraction: float | None = self.model_training_parameters.get(
            "gpu_memory_fraction"
        )
        if gpu_memory_fraction is None:
            return
        if not th.cuda.is_available():
            logger.warning(
                "Config [global]: gpu_memory_fraction=%.2f ignored; CUDA not available",
                gpu_memory_fraction,
            )
            return
        if not 0.0 < gpu_memory_fraction <= 1.0:
            logger.warning(
                "Config [global]: gpu_memory_fraction=%.2f invalid; must be in (0.0, 1.0]",
                gpu_memory_fraction,
            )
            return
        th.cuda.set_per_process_memory_fraction(gpu_memory_fraction, device=0)
        logger.info(
            "Config [global]: gpu_memory_fraction=%.2f applied",
            gpu_memory_fraction,
        )

    @staticmethod
    def _normalize_position(position: Any) -> Positions:
        if isinstance(position, Positions):
            return position
        try:
            position = float(position)
            if position == float(Positions.Long.value):
                return Positions.Long
            if position == float(Positions.Short.value):
                return Positions.Short
            return Positions.Neutral
        except Exception:
            return Positions.Neutral

    @staticmethod
    def get_action_masks(
        can_short: bool,
        position: Positions,
    ) -> NDArray[np.bool_]:
        position = ReforceXY._normalize_position(position)

        cache_key = (
            can_short,
            float(position.value),
        )
        if cache_key in ReforceXY._action_masks_cache:
            logger.debug(
                "ActionMask [global]: cache hit for can_short=%s position=%s",
                can_short,
                position.name,
            )
            return ReforceXY._action_masks_cache[cache_key]

        action_masks = np.zeros(len(Actions), dtype=np.bool_)

        action_masks[Actions.Neutral.value] = True
        if position == Positions.Neutral:
            action_masks[Actions.Long_enter.value] = True
            if can_short:
                action_masks[Actions.Short_enter.value] = True
        elif position == Positions.Long:
            action_masks[Actions.Long_exit.value] = True
        elif position == Positions.Short:
            action_masks[Actions.Short_exit.value] = True

        ReforceXY._action_masks_cache[cache_key] = action_masks
        logger.debug(
            "ActionMask [global]: cache miss for can_short=%s position=%s; computed=%s",
            can_short,
            position.name,
            action_masks,
        )
        return ReforceXY._action_masks_cache[cache_key]

    @staticmethod
    def _warn_unsupported(message: str, *args: Any) -> None:
        """Report unsupported configuration from the ``unset_unsupported`` caller."""
        logger.warning(message, *args, stacklevel=3)

    def _unset_invalid_env_counts(self) -> None:
        """Reset n_envs and n_eval_envs to their defaults when they are not positive integers."""
        if not isinstance(self.n_envs, int) or self.n_envs < 1:
            ReforceXY._warn_unsupported(
                "Config [global]: n_envs=%r invalid; defaulting to %d",
                self.n_envs,
                ReforceXY.DEFAULT_N_ENVS,
            )
            self.n_envs = ReforceXY.DEFAULT_N_ENVS
        if not isinstance(self.n_eval_envs, int) or self.n_eval_envs < 1:
            ReforceXY._warn_unsupported(
                "Config [global]: n_eval_envs=%r invalid; defaulting to %d",
                self.n_eval_envs,
                ReforceXY.DEFAULT_N_EVAL_ENVS,
            )
            self.n_eval_envs = ReforceXY.DEFAULT_N_EVAL_ENVS

    def _normalize_parallelism_flags(self) -> None:
        """Disable parallelism that cannot run with a single environment or with plotting."""
        if self.multiprocessing and self.n_envs <= 1:
            ReforceXY._warn_unsupported(
                "Config [global]: multiprocessing=True requires n_envs=%d>1; defaulting to False",
                self.n_envs,
            )
            self.multiprocessing = False
        if self.eval_multiprocessing and self.n_eval_envs <= 1:
            ReforceXY._warn_unsupported(
                "Config [global]: eval_multiprocessing=True requires n_eval_envs=%d>1; defaulting to False",
                self.n_eval_envs,
            )
            self.eval_multiprocessing = False
        if self.multiprocessing and self.plot_new_best:
            ReforceXY._warn_unsupported(
                "Config [global]: plot_new_best=True incompatible with multiprocessing=True; defaulting to False"
            )
            self.plot_new_best = False

    def _normalize_frame_stacking(self) -> None:
        """Reset invalid frame stacking and drop the redundant single-frame setting."""
        if not isinstance(self.frame_stacking, int) or self.frame_stacking < 0:
            ReforceXY._warn_unsupported(
                "Config [global]: frame_stacking=%r invalid; defaulting to %d",
                self.frame_stacking,
                ReforceXY.DEFAULT_FRAME_STACKING,
            )
            self.frame_stacking = ReforceXY.DEFAULT_FRAME_STACKING
        if self.frame_stacking == 1:
            ReforceXY._warn_unsupported(
                "Config [global]: frame_stacking=1 equivalent to no stacking; defaulting to 0"
            )
            self.frame_stacking = 0

    def _unset_invalid_trial_budgets(self) -> None:
        """Reset invalid evaluation and optuna purge budgets to their defaults."""
        if not isinstance(self.n_eval_steps, int) or self.n_eval_steps <= 0:
            ReforceXY._warn_unsupported(
                "Config [global]: n_eval_steps=%r invalid; defaulting to %d",
                self.n_eval_steps,
                ReforceXY.DEFAULT_N_EVAL_STEPS,
            )
            self.n_eval_steps = ReforceXY.DEFAULT_N_EVAL_STEPS
        if not isinstance(self.n_eval_episodes, int) or self.n_eval_episodes <= 0:
            ReforceXY._warn_unsupported(
                "Config [global]: n_eval_episodes=%r invalid; defaulting to %d",
                self.n_eval_episodes,
                ReforceXY.DEFAULT_N_EVAL_EPISODES,
            )
            self.n_eval_episodes = ReforceXY.DEFAULT_N_EVAL_EPISODES
        if not isinstance(self.optuna_purge_period, int) or self.optuna_purge_period < 0:
            ReforceXY._warn_unsupported(
                "Config [global]: purge_period=%r invalid; defaulting to %d",
                self.optuna_purge_period,
                ReforceXY.DEFAULT_OPTUNA_PURGE_PERIOD,
            )
            self.optuna_purge_period = ReforceXY.DEFAULT_OPTUNA_PURGE_PERIOD
        if self.rl_config_optuna.get("continuous", False) and self.optuna_purge_period > 0:
            ReforceXY._warn_unsupported(
                "Config [global]: purge_period has no effect when continuous=True; defaulting to 0"
            )
            self.optuna_purge_period = 0

    def _normalize_rl_config(self) -> None:
        """Enable state info for hold-potential rewards and fix the tensorboard throttle."""
        hold_potential_enabled = self.rl_config.get("model_reward_parameters", {}).get(
            "hold_potential_enabled", ReforceXY.DEFAULT_HOLD_POTENTIAL_ENABLED
        )
        if MyRLEnv.is_unsupported_pbrs_config(
            hold_potential_enabled, self.rl_config.get("add_state_info", False)
        ):
            ReforceXY._warn_unsupported(
                "Config [global]: hold_potential_enabled=True requires add_state_info=True; "
                "enabling add_state_info"
            )
            self.rl_config["add_state_info"] = True
        tensorboard_throttle = self.rl_config.get(
            "tensorboard_throttle", ReforceXY.DEFAULT_TENSORBOARD_THROTTLE
        )
        if not isinstance(tensorboard_throttle, int) or tensorboard_throttle < 1:
            ReforceXY._warn_unsupported(
                "Config [global]: tensorboard_throttle=%r invalid; defaulting to %d",
                tensorboard_throttle,
                ReforceXY.DEFAULT_TENSORBOARD_THROTTLE,
            )
            self.rl_config["tensorboard_throttle"] = ReforceXY.DEFAULT_TENSORBOARD_THROTTLE

    def _unset_stacking_conflicts(self) -> None:
        """Warn about frame stacking conflicts with continual learning and recurrent models."""
        if self.continual_learning and bool(self.frame_stacking):
            ReforceXY._warn_unsupported(
                "Config [global]: continual_learning=True incompatible with frame_stacking=%d; defaulting to False",
                self.frame_stacking,
            )
            self.continual_learning = False
        if self.recurrent and bool(self.frame_stacking):
            ReforceXY._warn_unsupported(
                "Config [global]: RecurrentPPO with frame_stacking=%d is redundant; "
                "LSTM already captures temporal dependencies. Consider setting frame_stacking=0",
                self.frame_stacking,
            )

    def unset_unsupported(self) -> None:
        """
        If user has activated any features that may conflict, this
        function will set them to proper values and warn them
        """
        self._unset_invalid_env_counts()
        self._normalize_parallelism_flags()
        self._normalize_frame_stacking()
        self._unset_invalid_trial_budgets()
        self._normalize_rl_config()
        self._unset_stacking_conflicts()

    def unset_outlier_removal(self) -> None:
        super().unset_outlier_removal()
        # RL transitions, durations and rewards require chronological candles;
        # a post-split shuffle would silently corrupt the learned trajectory.
        if self.ft_params.get("shuffle_after_split", False):
            self.ft_params.update({"shuffle_after_split": False})
            logger.warning(
                "Config [global]: shuffle_after_split=True reorders RL transitions; "
                "setting shuffle_after_split to False"
            )

    def pack_env_dict(
        self, pair: str, model_params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if not self.live and self.rl_config.get("model_reward_parameters", {}).get(
            "hold_potential_enabled", ReforceXY.DEFAULT_HOLD_POTENTIAL_ENABLED
        ):
            raise ValueError(
                f"Config [{pair}]: backtesting does not support hold_potential_enabled=True "
                "because add_state_info is unavailable"
            )
        effective_params = self.get_model_params() if model_params is None else model_params
        gamma = ReforceXY._resolve_discount_gamma(effective_params)
        # Native packing uses the whitelist's first pair, unavailable in RPC history.
        # Keep the SDK environment contract but resolve costs for the training pair.
        env_info: dict[str, Any] = {
            "window_size": self.CONV_WIDTH,
            "reward_kwargs": self.reward_params,
            "config": self.config,
            "live": self.live,
            "can_short": self.can_short,
            "pair": pair,
            "df_raw": self.df_raw,
        }
        if self.config.get("fee") is not None:
            env_info["fee"] = self.config["fee"]
        elif self.data_provider is not None:
            exchange = self.data_provider._exchange
            if exchange is None:
                raise OperationalException(
                    f"Env [{pair}]: resolving training fees requires an exchange "
                    "or an explicit configured fee"
                )
            env_info["fee"] = exchange.get_fee(symbol=pair)
        # Each environment owns its effective parameters; do not mutate global config.
        config = copy.deepcopy(env_info["config"])
        env_info["config"] = config
        model_reward_parameters = config["freqai"]["rl_config"].setdefault(
            "model_reward_parameters", {}
        )
        model_reward_parameters["potential_gamma"] = gamma
        return env_info

    @staticmethod
    def _resolve_discount_gamma(model_params: Mapping[str, Any]) -> float:
        """Validate the winning Python/NumPy real scalar discount and normalize to float."""
        gamma = model_params.get("gamma", ReforceXY.DEFAULT_DISCOUNT_GAMMA)
        if gamma is None:
            raise ValueError(
                "Config [global]: effective model_training_parameters.gamma must not be null"
            )
        if (
            isinstance(gamma, (bool, np.bool_))
            or not isinstance(gamma, (int, float, np.integer, np.floating))
            or not 0 <= gamma <= 1
        ):
            raise ValueError(
                "Config [global]: effective discount gamma must be a finite real scalar in [0, 1]"
            )
        return float(gamma)

    def set_train_and_eval_environments(
        self,
        data_dictionary: dict[str, DataFrame],
        prices_train: DataFrame,
        prices_test: DataFrame,
        dk: FreqaiDataKitchen,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        """
        Set training and evaluation environments
        """
        env_dict = self.pack_env_dict(dk.pair, model_params)
        data_dictionary["train_prices"] = prices_train
        data_dictionary["test_prices"] = prices_test
        if self.train_env is not None or self.eval_env is not None:
            logger.info("Env [%s]: closing environments", dk.pair)
            self.close_envs()

        train_df = data_dictionary["train_features"]
        test_df = data_dictionary["test_features"]
        effective_params = self.get_model_params() if model_params is None else model_params
        seed = effective_params.get("seed", ReforceXY.DEFAULT_SEED)

        if self.check_envs:
            logger.info("Env [%s]: checking environments", dk.pair)
            _train_env_check = MyRLEnv(
                df=train_df,
                prices=prices_train,
                id="train_env_check",
                seed=seed,
                **env_dict,
            )
            try:
                check_env(_train_env_check)
            finally:
                _train_env_check.close()
            if self.data_split_parameters.get("test_size", 0.1) > 0:
                _eval_env_check = MyRLEnv(
                    df=test_df,
                    prices=prices_test,
                    id="eval_env_check",
                    seed=seed + 10_000,
                    **env_dict,
                )
                try:
                    check_env(_eval_env_check)
                finally:
                    _eval_env_check.close()

        logger.info(
            "Env [%s]: populating %s train and %s eval environments",
            dk.pair,
            self.n_envs,
            self.n_eval_envs,
        )
        self.train_env, self.eval_env = self._get_train_and_eval_environments(
            dk,
            train_df=train_df,
            test_df=test_df,
            prices_train=prices_train,
            prices_test=prices_test,
            seed=seed,
            env_info=env_dict,
        )

    def _apply_linear_schedules(self, model_params: dict[str, Any]) -> None:
        """Replace numeric learning rates with linear schedules when enabled."""
        if not self.hyperopt and self.lr_schedule:
            lr = model_params.get("learning_rate", 0.0003)
            if isinstance(lr, (int, float)):
                lr = float(lr)
                model_params["learning_rate"] = get_schedule(
                    cast("ScheduleTypeKnown", ReforceXY._SCHEDULE_TYPES[0]), lr
                )
                logger.info(
                    "Config [global]: learning rate linear schedule enabled, initial=%.6f",
                    lr,
                    stacklevel=2,
                )
        # "PPO"
        if not self.hyperopt and ReforceXY._MODEL_TYPES[0] in self.model_type and self.cr_schedule:
            cr = model_params.get("clip_range", 0.2)
            if isinstance(cr, (int, float)):
                cr = float(cr)
                model_params["clip_range"] = get_schedule(
                    cast("ScheduleTypeKnown", ReforceXY._SCHEDULE_TYPES[0]), cr
                )
                logger.info(
                    "Config [global]: clip range linear schedule enabled, initial=%.2f",
                    cr,
                    stacklevel=2,
                )

    def _apply_dqn_gradient_defaults(self, model_params: dict[str, Any]) -> None:
        """Derive gradient steps for DQN families and drop the unused subsample hint."""
        # "DQN"
        if ReforceXY._MODEL_TYPES[3] in self.model_type:
            if model_params.get("gradient_steps") is None:
                model_params["gradient_steps"] = compute_gradient_steps(
                    model_params.get("train_freq"), model_params.get("subsample_steps")
                )
            if "subsample_steps" in model_params:
                model_params.pop("subsample_steps", None)

    @staticmethod
    def _resolve_net_arch_preset(
        model_type: str, net_arch: str, default: Any
    ) -> list[int] | dict[str, list[int]]:
        """Resolve a preset name, warning and returning the default when invalid."""
        if net_arch in ReforceXY._NET_ARCH_SIZES:
            return get_net_arch(model_type, cast("NetArchSize", net_arch))
        logger.warning(
            "Config [global]: net_arch=%r invalid; defaulting to %r. Valid: %s",
            net_arch,
            default,
            ", ".join(ReforceXY._NET_ARCH_SIZES),
            stacklevel=3,
        )
        return default

    @staticmethod
    def _resolve_ppo_net_arch(
        model_type: str,
        net_arch: list[int] | dict[str, list[int]] | NetArchSize,
        default_net_arch: list[int],
    ) -> list[int] | dict[str, list[int]]:
        """Resolve the PPO pi/vf network architecture, warning and defaulting on invalid input."""
        if isinstance(net_arch, str):
            return ReforceXY._resolve_net_arch_preset(
                model_type, net_arch, {"pi": default_net_arch, "vf": default_net_arch}
            )
        if isinstance(net_arch, list):
            return {"pi": net_arch, "vf": net_arch}
        if isinstance(net_arch, dict):
            pi = net_arch.get("pi")
            vf = net_arch.get("vf")
            return {
                "pi": pi if isinstance(pi, list) else default_net_arch,
                "vf": vf if isinstance(vf, list) else default_net_arch,
            }
        logger.warning(
            "Config [global]: net_arch type=%s invalid; defaulting to %r. Valid: %s",
            type(net_arch).__name__,
            {"pi": default_net_arch, "vf": default_net_arch},
            ", ".join(ReforceXY._NET_ARCH_SIZES),
            stacklevel=2,
        )
        return {"pi": default_net_arch, "vf": default_net_arch}

    @staticmethod
    def _resolve_policy_net_arch(
        model_type: str,
        net_arch: list[int] | dict[str, list[int]] | NetArchSize,
        default_net_arch: list[int],
    ) -> list[int] | dict[str, list[int]]:
        """Resolve a flat network architecture, warning and defaulting on invalid input."""
        if isinstance(net_arch, str):
            return ReforceXY._resolve_net_arch_preset(model_type, net_arch, default_net_arch)
        if isinstance(net_arch, list):
            return net_arch
        logger.warning(
            "Config [global]: net_arch type=%s invalid; defaulting to %r. Valid: %s",
            type(net_arch).__name__,
            default_net_arch,
            ", ".join(ReforceXY._NET_ARCH_SIZES),
            stacklevel=2,
        )
        return default_net_arch

    def get_model_params(self) -> dict[str, Any]:
        """
        Get model parameters
        """
        if self._model_params_cache is not None:
            return copy.deepcopy(self._model_params_cache)

        model_params: dict[str, Any] = copy.deepcopy(self.model_training_parameters)

        model_params.setdefault("seed", ReforceXY.DEFAULT_SEED)
        model_params.setdefault("gamma", ReforceXY.DEFAULT_DISCOUNT_GAMMA)

        self._apply_linear_schedules(model_params)
        self._apply_dqn_gradient_defaults(model_params)

        if not model_params.get("policy_kwargs"):
            model_params["policy_kwargs"] = {}

        default_width = ReforceXY._NET_ARCH_WIDTHS[ReforceXY._NET_ARCH_SIZES[0]]
        default_net_arch: list[int] = [default_width, default_width]
        net_arch: list[int] | dict[str, list[int]] | NetArchSize = model_params.get(
            "policy_kwargs", {}
        ).get("net_arch", default_net_arch)

        # "PPO"
        if ReforceXY._MODEL_TYPES[0] in self.model_type:
            model_params["policy_kwargs"]["net_arch"] = ReforceXY._resolve_ppo_net_arch(
                self.model_type, net_arch, default_net_arch
            )
        else:
            model_params["policy_kwargs"]["net_arch"] = ReforceXY._resolve_policy_net_arch(
                self.model_type, net_arch, default_net_arch
            )

        model_params["policy_kwargs"]["activation_fn"] = get_activation_fn(
            model_params.get("policy_kwargs", {}).get(
                "activation_fn", ReforceXY._ACTIVATION_FUNCTIONS[0]
            )  # "relu"
        )
        model_params["policy_kwargs"]["optimizer_class"] = get_optimizer_class(
            model_params.get("policy_kwargs", {}).get(
                "optimizer_class", ReforceXY._OPTIMIZER_CLASSES[0]
            )  # "adamw"
        )

        model_params.pop("gpu_memory_fraction", None)

        self._model_params_cache = model_params
        return copy.deepcopy(self._model_params_cache)

    def get_eval_freq(
        self,
        total_timesteps: int,
        hyperopt: bool = False,
        hyperopt_reduction_factor: float = _HYPEROPT_EVAL_FREQ_REDUCTION_FACTOR,
        model_params: dict[str, Any] | None = None,
    ) -> int:
        """Calculate evaluation frequency.

        Stable-Baselines3 triggers evaluation every `eval_freq` callback calls (`n_calls`). With
        `n_envs > 1`, one callback call corresponds to `n_envs` timesteps, so this method works in
        `n_calls` units.

        - PPO: prefer `n_steps`.
        - DQN: use `ceil(n_eval_steps / n_envs)`.
        - Hyperopt: optionally reduce interval.

        Returns:
            Evaluation frequency in callback calls (`n_calls`).
        """
        if total_timesteps <= 0:
            return 1

        n_envs = self.n_envs
        max_n_calls = max(1, total_timesteps // n_envs)

        # "PPO"
        if ReforceXY._MODEL_TYPES[0] in self.model_type:
            eval_freq: int | None = None
            if model_params:
                n_steps = model_params.get("n_steps")
                if isinstance(n_steps, int) and n_steps > 0:
                    eval_freq = max(1, min(n_steps, max_n_calls))
            if eval_freq is None:
                eval_freq = next(
                    (
                        step
                        for step in sorted(ReforceXY._PPO_N_STEPS, reverse=True)
                        if step <= max_n_calls
                    ),
                    max_n_calls,
                )
        else:
            eval_freq = max(1, (self.n_eval_steps + n_envs - 1) // n_envs)

        if hyperopt and hyperopt_reduction_factor > 1.0:
            eval_freq = max(1, round(eval_freq / hyperopt_reduction_factor))

        return min(eval_freq, max_n_calls)

    def get_callbacks(
        self,
        eval_env: VecEnv | None,
        eval_freq: int,
        data_path: str,
        trial: Trial | None = None,
    ) -> list[BaseCallback]:
        """
        Get the model specific callbacks
        """
        callbacks: list[BaseCallback] = []
        self.eval_callback = None
        self.optuna_eval_callback = None
        self.progressbar_callback = None
        no_improvement_callback = None
        rollout_plot_callback = None
        verbose = self.get_model_params().get("verbose", 0)

        if self.max_no_improvement_evals:
            no_improvement_callback = StopTrainingOnNoModelImprovement(
                max_no_improvement_evals=self.max_no_improvement_evals,
                min_evals=self.min_evals,
                verbose=verbose,
            )

        if self.activate_tensorboard:
            info_callback = InfoMetricsCallback(
                actions=Actions,
                throttle=self.rl_config.get(
                    "tensorboard_throttle", ReforceXY.DEFAULT_TENSORBOARD_THROTTLE
                ),
                verbose=verbose,
            )
            callbacks.append(info_callback)
            if self.plot_new_best:
                rollout_plot_callback = RolloutPlotCallback(verbose=verbose)

        if self.rl_config.get("progress_bar", False):
            self.progressbar_callback = ProgressBarCallback()
            callbacks.append(self.progressbar_callback)

        if eval_env is None:
            return callbacks

        use_masking = self.action_masking and is_masking_supported(eval_env)
        if not trial:
            self.eval_callback = MaskableEvalCallback(
                eval_env,
                n_eval_episodes=self.n_eval_episodes,
                eval_freq=eval_freq,
                deterministic=True,
                render=False,
                best_model_save_path=data_path,
                use_masking=use_masking,
                callback_on_new_best=rollout_plot_callback,
                callback_after_eval=no_improvement_callback,
                verbose=verbose,
            )
            callbacks.append(self.eval_callback)
        else:
            trial_data_path = f"{data_path}/hyperopt/trial-{trial.number}"
            self.optuna_eval_callback = MaskableTrialEvalCallback(
                eval_env,
                trial,
                n_eval_episodes=self.n_eval_episodes,
                eval_freq=eval_freq,
                deterministic=True,
                render=False,
                best_model_save_path=trial_data_path,
                use_masking=use_masking,
                verbose=verbose,
            )
            callbacks.append(self.optuna_eval_callback)
        return callbacks

    @staticmethod
    def _deployment_artifact_covers_cutoff(previous: Any, as_of_ts: int | None, pair: str) -> bool:
        """True when the persisted metadata proves the artifact covers the cutoff."""
        # The drawer timestamp may advance without saving a new policy.
        # Bound the actual artifact before loading policy, pipeline or replay.
        name, separator, timestamp = previous.get("model_filename", "").rpartition("_")
        return not (
            as_of_ts is None
            or not previous.get("trained_timestamp")
            or not separator
            or name != f"cb_{pair.split('/')[0].lower()}"
            or not timestamp.isdecimal()
            or int(timestamp) >= as_of_ts
        )

    def _load_persisted_artifacts(
        self,
        pair: str,
        previous: Any,
        model: Any,
    ) -> tuple[Any, dict[str, Any], Pipeline]:
        """Load policy, metadata and feature pipeline from the persisted artifacts."""
        cached = self.dd.meta_data_dictionary.get(pair, {}) if self.live else {}
        metadata = cached.get(METADATA)
        feature_pipeline = cached.get(FEATURE_PIPELINE)
        prefix: Path | None = None
        if model is None or metadata is None or feature_pipeline is None:
            # The current kitchen points to the new window, not deployed files.
            prefix = Path(previous["data_path"]) / previous["model_filename"]
            if metadata is None:
                with Path(f"{prefix}_{METADATA}.json").open("r") as fp:
                    metadata = rapidjson.load(fp, number_mode=METADATA_NUMBER_MODE)
        if (
            metadata.get(ReforceXY._DEPLOYMENT_COORDINATE_MARKER_KEY)
            != ReforceXY._DEPLOYMENT_COORDINATE_GENERATION
        ):
            raise ValueError(
                "persisted deployment coordinate/reward generation is missing or incompatible"
            )
        if feature_pipeline is None:
            if prefix is None:
                raise ValueError("persisted feature pipeline requires a model prefix to load")
            with Path(f"{prefix}_{FEATURE_PIPELINE}.pkl").open("rb") as fp:
                feature_pipeline = cloudpickle.load(fp)
        if model is None:
            if prefix is None:
                raise ValueError("persisted model requires a model prefix to load")
            model = self.MODELCLASS.load(
                Path(f"{prefix}_model"),
                device=self.model_training_parameters.get("device", "auto"),
            )
        if not isinstance(model, self.MODELCLASS):
            raise ValueError("persisted policy type differs from the configured model")
        return model, metadata, feature_pipeline

    def _reconcile_persisted_policy(
        self,
        model: Any,
        cached_model: Any,
        metadata: dict[str, Any],
        previous: Any,
        pair: str,
    ) -> Any:
        """Rebuild the training policy from the cached model, replaying buffers when present."""
        if cached_model is None:
            ReforceXY._restore_replay(model, metadata, Path(previous["data_path"]), pair)
        if cached_model is not None:
            # SB3 archives preserve policy/optimizer state but exclude envs and loggers.
            with BytesIO() as archive:
                model.save(archive)
                archive.seek(0)
                model = self.MODELCLASS.load(archive, device=cached_model.device)
            # Off-policy experience is excluded from SB3 model archives.
            replay_buffer = getattr(cached_model, "replay_buffer", None)
            if replay_buffer is not None and replay_buffer.size() > 0:
                model.replay_buffer = copy.deepcopy(replay_buffer)
            elif hasattr(model, "load_replay_buffer"):
                ReforceXY._restore_replay(model, metadata, Path(previous["data_path"]), pair)
        return model

    def _resolve_deployment_state(
        self, dk: FreqaiDataKitchen, pair: str, *, as_of_ts: int | None = None
    ) -> tuple[Any, Pipeline] | None:
        """Restore independent training copies of the deployed policy and feature pipeline."""
        if not self.continual_learning:
            return None
        model = self.dd.model_dictionary.get(pair) if self.live else None
        cached_model = model
        previous = self.dd.pair_dict.get(pair, {})
        if model is None and not previous.get("model_filename"):
            return None
        if not self.live and not ReforceXY._deployment_artifact_covers_cutoff(
            previous, as_of_ts, pair
        ):
            return None
        try:
            model, metadata, feature_pipeline = self._load_persisted_artifacts(
                pair, previous, model
            )
            ReforceXY._resolve_discount_gamma({"gamma": getattr(model, "gamma", None)})
            for name, expected, actual in (
                ("features", dk.training_features_list, metadata["training_features_list"]),
                ("labels", dk.label_list, metadata["label_list"]),
                (
                    "feature pipeline inputs",
                    dk.training_features_list,
                    feature_pipeline.features_in,
                ),
            ):
                if list(expected) != list(actual):
                    raise ValueError(f"persisted {name} differ in names or order")
            model = self._reconcile_persisted_policy(model, cached_model, metadata, previous, pair)
            state = model, copy.deepcopy(feature_pipeline)
        except Exception as exc:
            raise DependencyException(
                f"Training [{pair}]: cannot continue with matching persisted pipelines: {exc}. "
                "Reset trained models or use a new freqai.identifier."
            ) from exc
        logger.info(
            "Training [%s]: continuing deployment in the persisted feature coordinate system; "
            "reset trained models to change pipeline configuration",
            pair,
        )
        return state

    @staticmethod
    def _transform_split(
        split: str,
        data_dictionary: dict[str, Any],
        dk: FreqaiDataKitchen,
        deployment_state: tuple[Any, Pipeline] | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.float64]]:
        """Fit or apply the feature pipeline on one split, preserving row alignment."""
        features = data_dictionary[f"{split}_features"]
        labels = data_dictionary[f"{split}_labels"]
        weights = data_dictionary[f"{split}_weights"]
        transform = (
            dk.feature_pipeline.fit_transform
            if split == "train" and deployment_state is None
            else dk.feature_pipeline.transform
        )
        transformed, transformed_labels, transformed_weights = transform(
            features.copy(), labels.copy(), weights.copy()
        )
        transformed = cast("pd.DataFrame", transformed)
        transformed_labels = cast("pd.DataFrame", transformed_labels)
        transformed_weights = cast("NDArray[np.float64]", np.asarray(transformed_weights))
        if len(transformed) != len(features) or len(transformed_weights) != len(features):
            raise DependencyException(
                f"Training [{dk.pair}]: RL preprocessing must preserve chronological rows "
                "and their alignment with raw prices."
            )
        # DataSieve reconstructs frames with RangeIndex while retaining row order.
        transformed.index = features.index
        transformed_labels.index = labels.index
        return transformed, transformed_labels, transformed_weights

    @staticmethod
    def _augment_train_features(transformed: pd.DataFrame, dk: FreqaiDataKitchen) -> pd.DataFrame:
        """Fit the noise augmentation step on the training split, when deploying."""
        # Noise.transform is a no-op; only augmentation may be fitted.
        for name, transformer in dk.feature_pipeline.steps:
            if name == "noise":
                noisy, _, _, _ = transformer.fit_transform(transformed.to_numpy(copy=True))
                transformed = pd.DataFrame(
                    noisy, columns=transformed.columns, index=transformed.index
                )
        return transformed

    def _apply_training_pipeline(
        self,
        data_dictionary: dict[str, Any],
        dk: FreqaiDataKitchen,
        deployment_state: tuple[Any, Pipeline] | None = None,
    ) -> dict[str, Any]:
        """Preserve chronological raw splits; never transform RL action labels."""
        dd = data_dictionary.copy()
        dk.feature_pipeline = (
            self.define_data_pipeline(threads=dk.thread_count)
            if deployment_state is None
            else deployment_state[1]
        )
        for split in ("train", "test"):
            features = data_dictionary[f"{split}_features"]
            if split == "test" and features.empty:
                continue
            transformed, transformed_labels, transformed_weights = ReforceXY._transform_split(
                split, data_dictionary, dk, deployment_state
            )
            if split == "train" and deployment_state is not None:
                transformed = ReforceXY._augment_train_features(transformed, dk)
            dd[f"{split}_features"] = transformed
            dd[f"{split}_labels"] = transformed_labels
            dd[f"{split}_weights"] = transformed_weights
        dk.data_dictionary = dd
        return dd

    def train(self, unfiltered_df: DataFrame, pair: str, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """Train cold candidates and continue only in persisted deployment coordinates."""
        # Drawer metadata can alias this kitchen; never invalidate the deployed marker.
        dk.data = dk.data.copy()
        dk.data.pop(self._DEPLOYMENT_COORDINATE_MARKER_KEY, None)
        logger.info("Training [%s]: starting", pair)
        features_filtered, labels_filtered = dk.filter_features(
            unfiltered_df, dk.training_features_list, dk.label_list, training_filter=True
        )
        raw_data = dk.make_train_test_datasets(features_filtered, labels_filtered)
        if (
            not self.hyperopt
            and self.data_split_parameters.get("test_size") == 0
            and len(raw_data["train_features"]) > 0
        ):
            # A zero-size split keeps the schema but must yield no eval environment.
            raw_data["test_features"] = raw_data["train_features"].iloc[:0].copy()
            raw_data["test_labels"] = raw_data["train_labels"].iloc[:0].copy()
            raw_data["test_weights"] = np.asarray(raw_data["train_weights"])[:0].copy()
            raw_data["test_dates"] = raw_data["train_dates"].iloc[:0]
        self.df_raw = copy.deepcopy(raw_data["train_features"])
        dk.fit_labels()
        # Capture prices once, before normalization and optional raw-OHLC removal.
        prices_train, prices_test = self.build_ohlc_price_dataframes(raw_data, pair, dk)
        as_of_ts = None
        if self.continual_learning and not self.live:
            latest_date = pd.to_datetime(unfiltered_df["date"], utc=True).max()
            as_of_ts = int(latest_date.timestamp()) + timeframe_to_seconds(self.config["timeframe"])
            training_timerange = getattr(self, "training_timerange", None)
            if training_timerange is not None:
                as_of_ts = min(as_of_ts, int(training_timerange.stopts))
        deployment_state = self._resolve_deployment_state(dk, pair, as_of_ts=as_of_ts)
        dd = self._apply_training_pipeline(
            raw_data, dk, deployment_state=None if self.hyperopt else deployment_state
        )
        logger.info(
            "Training [%s]: model on %d features and %d data points",
            pair,
            len(dd["train_features"].columns),
            len(dd["train_features"]),
        )
        model = self.fit(
            dd,
            dk,
            prices_train=prices_train,
            prices_test=prices_test,
            deployment_state=deployment_state,
            raw_data_dictionary=raw_data if self.hyperopt and deployment_state else None,
            **kwargs,
        )
        if model is not None:
            dk.data[self._DEPLOYMENT_COORDINATE_MARKER_KEY] = self._DEPLOYMENT_COORDINATE_GENERATION
        logger.info("Training [%s]: model selection finished", pair)
        return model

    def _log_training_plan(
        self,
        dk: FreqaiDataKitchen,
        train_timesteps: int,
        eval_timesteps: int,
        train_cycles: int,
        total_timesteps: int,
        train_days: float,
        eval_days: float,
        total_days: float,
    ) -> None:
        """Log the computed training plan, evaluation budget and enabled flags."""
        logger.info("Model [%s]: type=%s", dk.pair, self.model_type, stacklevel=2)
        logger.info(
            "Training [%s]: %s steps (%s days), %s cycles, %s env(s) -> total %s steps (%s days)",
            dk.pair,
            train_timesteps,
            train_days,
            train_cycles,
            self.n_envs,
            total_timesteps,
            total_days,
            stacklevel=2,
        )
        logger.info(
            "Training [%s]: eval %s steps (%s days), %s episodes, %s env(s)",
            dk.pair,
            eval_timesteps,
            eval_days,
            self.n_eval_episodes,
            self.n_eval_envs,
            stacklevel=2,
        )
        logger.info(
            "Config [%s]: multiprocessing=%s, eval_multiprocessing=%s, "
            "frame_stacking=%s, action_masking=%s, recurrent=%s, hyperopt=%s",
            dk.pair,
            self.multiprocessing,
            self.eval_multiprocessing,
            self.frame_stacking,
            self.action_masking,
            self.recurrent,
            self.hyperopt,
            stacklevel=2,
        )

    def _evaluate_final_policy(self, model: Any) -> None:
        """Evaluate the final weights before teardown; the periodic callback may not
        run within a single-rollout budget."""
        if self.eval_env is not None and self.eval_callback is not None:
            use_masking = self.eval_callback.use_masking
            final_mean_reward, _ = evaluate_policy(
                model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                warn=False,
                use_masking=use_masking,
            )
            _update_eval_best_reward(self.eval_callback, float(final_mean_reward), model)

    def _resolve_best_checkpoint(self, pair: str, model_filepath: Path, model: Any) -> Any | None:
        """Load the best checkpoint, preserving the resumed replay buffer when present."""
        current_best = np.isfinite(getattr(self.eval_callback, "best_mean_reward", np.nan))
        if current_best and model_filepath.is_file():
            logger.info("Model [%s]: found best model at %s", pair, model_filepath, stacklevel=2)
            try:
                best_model = self.MODELCLASS.load(model_filepath)
                # SB3 archives exclude replay buffers; preserve experience for continuation.
                if (
                    model is not None
                    and hasattr(model, "replay_buffer")
                    and getattr(best_model, "replay_buffer", None) is not None
                ):
                    best_model.replay_buffer = model.replay_buffer
                return best_model
            except Exception as e:
                logger.exception(
                    "Model [%s]: failed to load best model: %r",
                    pair,
                    e,
                    stacklevel=2,
                )
        return None

    def _resolve_model_params(
        self,
        dk: FreqaiDataKitchen,
        total_timesteps: int,
        prices_train: DataFrame,
        prices_test: DataFrame,
    ) -> dict[str, Any]:
        """Resolve model params via hyperopt when enabled, falling back to defaults."""
        if not self.hyperopt:
            return self.get_model_params()
        best_params = self.optimize(dk, total_timesteps, prices_train, prices_test)
        if best_params is None:
            logger.error(
                "Hyperopt [%s]: optimization failed, using default model params",
                dk.pair,
                stacklevel=2,
            )
            return self.get_model_params()
        return best_params

    def _teardown_after_training(self, model: Any) -> None:
        """End the progress bar and close environments after fitting, however it ended."""
        if self.progressbar_callback:
            self.progressbar_callback.on_training_end()
        self.close_envs()
        if model is not None and hasattr(model, "env") and model.env is not None:
            model.env.close()

    def fit(
        self,
        data_dictionary: dict[str, Any],
        dk: FreqaiDataKitchen,
        *,
        prices_train: DataFrame,
        prices_test: DataFrame,
        deployment_state: tuple[Any, Pipeline] | None = None,
        raw_data_dictionary: dict[str, Any] | None = None,
        **kwargs,
    ) -> Any:
        """
        Model fitting method
        :param data_dictionary: dict = common data dictionary containing all train/test features/labels/weights.
        :param dk: FreqaiDatakitchen = data kitchen for current pair.
        :return:
        model Any = trained model to be used for inference in dry/live/backtesting
        """
        train_df = data_dictionary.get("train_features")
        train_timesteps = len(train_df)
        if train_timesteps <= 0:
            raise ValueError(f"Training [{dk.pair}]: train_features dataframe has zero length")
        test_df = data_dictionary.get("test_features")
        eval_timesteps = len(test_df)
        train_cycles = max(1, int(self.rl_config.get("train_cycles", 25)))
        total_timesteps = ReforceXY._ceil_to_multiple(train_timesteps * train_cycles, self.n_envs)
        train_days = steps_to_days(train_timesteps, self.config.get("timeframe"))
        eval_days = steps_to_days(eval_timesteps, self.config.get("timeframe"))
        total_days = steps_to_days(total_timesteps, self.config.get("timeframe"))

        self._log_training_plan(
            dk,
            train_timesteps,
            eval_timesteps,
            train_cycles,
            total_timesteps,
            train_days,
            eval_days,
            total_days,
        )

        start_time = time.time()
        model_params = self._resolve_model_params(dk, total_timesteps, prices_train, prices_test)
        if raw_data_dictionary is not None:
            data_dictionary = self._apply_training_pipeline(
                raw_data_dictionary, dk, deployment_state=deployment_state
            )
        logger.info("Model [%s]: %s params: %s", dk.pair, self.model_type, model_params)

        if self.activate_tensorboard:
            tensorboard_log_path = Path(self.full_path / "tensorboard" / Path(dk.data_path).name)
        else:
            tensorboard_log_path = None

        model = deployment_state[0] if deployment_state is not None else None
        effective_params = dict(model_params)
        if model is not None:
            effective_params["gamma"] = getattr(model, "gamma", None)
        effective_params["gamma"] = ReforceXY._resolve_discount_gamma(effective_params)
        # Preserve raw prices and the resumed learner's discount in its environments.
        try:
            self.set_train_and_eval_environments(
                data_dictionary,
                prices_train,
                prices_test,
                dk,
                model_params=effective_params,
            )
            if model is not None:
                logger.info("Training [%s]: continuing from deployed model state", dk.pair)
                model.tb_logger = getattr(self, "tb_logger", None)
                model.set_env(self.train_env)
            else:
                model = self.MODELCLASS(
                    self.policy_type,
                    self.train_env,
                    tensorboard_log=tensorboard_log_path,
                    **effective_params,
                )
            total_timesteps = ReforceXY._align_model_budget(model, total_timesteps)

            eval_freq = self.get_eval_freq(total_timesteps, model_params=effective_params)
            callbacks = self.get_callbacks(self.eval_env, eval_freq, str(dk.data_path))
            logger.debug(
                "Training [%s]: starting model.learn with total_timesteps=%d, eval_freq=%d",
                dk.pair,
                total_timesteps,
                eval_freq,
            )
            model.learn(total_timesteps=total_timesteps, callback=callbacks)
            logger.debug("Training [%s]: model.learn completed", dk.pair)
            self._evaluate_final_policy(model)
        except KeyboardInterrupt:
            logger.warning("Training [%s]: model fitting interrupted by user", dk.pair)
        finally:
            self._teardown_after_training(model)
        time_spent = time.time() - start_time
        self.dd.update_metric_tracker("fit_time", time_spent, dk.pair)

        model_filepath = Path(dk.data_path) / "best_model.zip"
        best_model = self._resolve_best_checkpoint(dk.pair, model_filepath, model)
        if best_model is not None:
            return best_model

        logger.warning(
            "Model [%s]: no usable current best checkpoint at %s, using final model",
            dk.pair,
            model_filepath,
        )

        return model

    def set_initial_historic_predictions(
        self, pred_df: pd.DataFrame, dk: FreqaiDataKitchen, pair: str, strat_df: pd.DataFrame
    ) -> None:
        """Keep Freqtrade's full-frame bootstrap out of live prediction statistics."""
        super().set_initial_historic_predictions(pred_df, dk, pair, strat_df)
        self.dd.historic_predictions[pair][_PRODUCED_PREDICTION_COLUMN] = False

    @staticmethod
    def _label_finite_stats(raw_label: pd.Series) -> tuple[float, float] | None:
        """Finite mean and std of one label column, or None when it carries no value."""
        # Downtime filling can leave numeric predictions in object-typed columns.
        pred_label = pd.to_numeric(raw_label, errors="coerce")
        if raw_label.dtype == object and pred_label.isna().all():
            return None
        values = pred_label.to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return 0.0, 0.0
        sample_mean = float(np.mean(values))
        sample_std = float(np.std(values, ddof=0))
        return (
            sample_mean if np.isfinite(sample_mean) else 0.0,
            sample_std if np.isfinite(sample_std) else 0.0,
        )

    def fit_live_predictions(self, dk: FreqaiDataKitchen, pair: str) -> None:
        """Compute optional action statistics from prior prediction observations."""
        fit_live_predictions_candles = self.freqai_info.get("fit_live_predictions_candles", 0)
        if not fit_live_predictions_candles:
            return

        history = self.dd.historic_predictions[pair]
        if self.live:
            history = _dedupe_historic_predictions_on_date_pred(history, pair)
            history = history.loc[_produced_prediction_mask(history)]
        pred_df = history.tail(fit_live_predictions_candles).reset_index(drop=True)

        dk.data["labels_mean"], dk.data["labels_std"] = {}, {}
        for label_col in dk.label_list + dk.unique_class_list:
            raw_label = pred_df.get(label_col)
            if raw_label is None:
                continue
            stats = ReforceXY._label_finite_stats(raw_label)
            if stats is None:
                continue
            dk.data["labels_mean"][label_col], dk.data["labels_std"][label_col] = stats

    @staticmethod
    def _preserve_best_trial_params_ownership(
        write_file: TextIO,
        existing_metadata: os.stat_result,
        pair: str,
    ) -> None:
        """Preserve ownership and mode of an existing best-params file, best-effort."""
        temporary_metadata = os.fstat(write_file.fileno())
        if (
            temporary_metadata.st_uid != existing_metadata.st_uid
            or temporary_metadata.st_gid != existing_metadata.st_gid
        ):
            # Best-effort: a non-root process on a cross-uid bind
            # mount lacks CAP_CHOWN; the previous in-place write
            # never chowned, so a failure must not abort the save.
            try:
                os.fchown(
                    write_file.fileno(),
                    existing_metadata.st_uid
                    if temporary_metadata.st_uid != existing_metadata.st_uid
                    else -1,
                    existing_metadata.st_gid
                    if temporary_metadata.st_gid != existing_metadata.st_gid
                    else -1,
                )
            except PermissionError as chown_error:
                logger.debug(
                    "Hyperopt [%s]: best params ownership preservation skipped: %r",
                    pair,
                    chown_error,
                )
        os.fchmod(
            write_file.fileno(),
            stat.S_IMODE(existing_metadata.st_mode),
        )

    def get_state_info(self, pair: str) -> tuple[float, float, int]:
        """Read the live market side, unlevered profit ratio and candle duration.

        ``Trade.calc_profit_ratio`` includes effective leverage. Dividing by a
        finite positive leverage matches the environment's unlevered PnL proxy.
        """
        market_side = 0.5
        current_profit = 0.0
        trade_duration = 0
        for trade in Trade.get_trades_proxy(is_open=True):
            if trade.pair != pair:
                continue
            market_side = 0 if trade.is_short else 1
            now = datetime.now(timezone.utc).timestamp()
            trade_duration = int((now - trade.open_date_utc.timestamp()) / self.base_tf_seconds)
            if self.data_provider is None or self.data_provider._exchange is None:
                logger.warning(
                    "StateInfo [%s]: data provider or exchange unavailable; using profit=0",
                    pair,
                )
                return market_side, 0.0, trade_duration
            current_rate = self.data_provider._exchange.get_rate(
                pair, refresh=False, side="exit", is_short=trade.is_short
            )
            profit_ratio = trade.calc_profit_ratio(current_rate)
            leverage = float(trade.leverage)
            if np.isfinite(leverage) and leverage > 0.0:
                current_profit = profit_ratio / leverage
            else:
                current_profit = profit_ratio
        return market_side, current_profit, int(trade_duration)

    def predict(
        self, unfiltered_df: DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[DataFrame, NDArray[np.int_]]:
        """Feed source dates to inference; parent predict performs the filtering."""
        dk.__dict__.pop("_reforcexy_prediction_produced", None)
        dk.data_dictionary["prediction_dates"] = unfiltered_df[["date"]]
        try:
            return super().predict(unfiltered_df, dk, **kwargs)
        finally:
            dk.data_dictionary.pop("prediction_dates", None)

    def _initial_virtual_state(
        self, pair: str, add_state_info: bool, inference_masking: bool
    ) -> tuple[Positions, int]:
        """Seed the virtual position and duration used before live state exists."""
        if self.live and (add_state_info or inference_masking):
            position, _, trade_duration = self.get_state_info(pair)
            return ReforceXY._normalize_position(position), trade_duration
        return Positions.Neutral, 0

    def _prepare_window_validity(
        self,
        pair: str,
        model: Any,
        dates: pd.DatetimeIndex | None,
        n: int,
        geometry: _PredictionGeometry,
    ) -> deque[bool]:
        """Seed per-window validity and drop stale live caches for this pair."""
        if not hasattr(self, "_observation_cache"):
            self._observation_cache = {}
        cached = self._observation_cache.get(pair)
        adjacent = (
            dates is not None
            and len(dates) == n
            and n == geometry.window_size
            and cached is not None
            and cached[0] is model
            and dates[-1] - cached[1] == geometry.step
        )
        frame_validity: deque[bool] = deque(
            cached[2] if adjacent else (),
            maxlen=max(1, geometry.frame_stacking),
        )
        if not adjacent:
            self._frame_buffers.pop(pair, None)
            self._lstm_states_cache.pop(pair, None)
        return frame_validity

    def _prepare_lstm_states(
        self, pair: str, model_id: int, n: int, geometry: _PredictionGeometry
    ) -> tuple[
        tuple[NDArray[np.float32], NDArray[np.float32]] | None,
        NDArray[np.bool_],
    ]:
        """Return cached recurrent state or a fresh episode, logging both paths."""
        cache_valid = (
            self.live
            and self.recurrent
            and n == geometry.window_size
            and pair in self._lstm_states_cache
            and self._lstm_states_cache[pair][0] == model_id
        )
        if cache_valid:
            _, lstm_states, episode_start = self._lstm_states_cache[pair]
            logger.debug(
                "Predict [%s]: using cached LSTM states (model_id=%d, episode_start=%s)",
                pair,
                model_id,
                episode_start,
                stacklevel=2,
            )
            return lstm_states, episode_start
        logger.debug(
            "Predict [%s]: initializing new LSTM states (cache_valid=%s, live=%s, recurrent=%s)",
            pair,
            cache_valid,
            self.live,
            self.recurrent,
            stacklevel=2,
        )
        return None, np.array([True], dtype=bool)

    def _build_state_observation(
        self, run: _PredictionRun, np_observation: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], Positions]:
        """Append the state block and resolve the action-mask position."""
        if not run.add_state_info:
            return np_observation, run.virtual_position
        if self.live:
            position, pnl, trade_duration = self.get_state_info(run.dk.pair)
            position = ReforceXY._normalize_position(position)
            state_block = np.tile(
                np.array(
                    [float(pnl), float(position.value), float(trade_duration)],
                    dtype=np.float32,
                ),
                (np_observation.shape[0], 1),
            )
            action_mask_position = position
        else:
            state_block = np.tile(
                np.array(
                    [
                        0.0,
                        float(run.virtual_position.value),
                        float(run.virtual_trade_duration),
                    ],
                    dtype=np.float32,
                ),
                (np_observation.shape[0], 1),
            )
            action_mask_position = run.virtual_position
        return (
            np.concatenate([np_observation, state_block], axis=1),
            action_mask_position,
        )

    @staticmethod
    def _predict_recurrent(
        run: _PredictionRun,
        observations: NDArray[np.float32],
        action_masks_param: dict[str, Any],
    ) -> int:
        """Run the recurrent model and update the episode state in place."""
        logger.debug(
            "Predict [%s]: model.predict with LSTM (observations.shape=%s, episode_start=%s)",
            run.dk.pair,
            observations.shape,
            run.episode_start,
            stacklevel=3,
        )
        action, run.lstm_states = run.model.predict(
            observations,
            state=run.lstm_states,
            episode_start=run.episode_start,
            deterministic=True,
            **action_masks_param,
        )
        run.episode_start[:] = False
        action = int(action.item())
        _log_predicted_action(run.dk.pair, action, stacklevel=3)
        return action

    @staticmethod
    def _predict_feedforward(
        run: _PredictionRun,
        observations: NDArray[np.float32],
        action_masks_param: dict[str, Any],
    ) -> int:
        """Run a feedforward model and return the predicted action."""
        logger.debug(
            "Predict [%s]: model.predict (observations.shape=%s)",
            run.dk.pair,
            observations.shape,
            stacklevel=3,
        )
        action, _ = run.model.predict(observations, deterministic=True, **action_masks_param)
        action = int(action.item())
        _log_predicted_action(run.dk.pair, action, stacklevel=3)
        return action

    def _resolve_frame_buffer(
        self,
        pair: str,
        model: Any,
        n: int,
        geometry: _PredictionGeometry,
    ) -> deque[NDArray[np.float32]]:
        """Reuse the live frame buffer when the same model and window continue."""
        frame_buffer: deque[NDArray[np.float32]] = deque(
            maxlen=geometry.frame_stacking if geometry.frame_stacking_enabled else None
        )
        if self.live and geometry.frame_stacking_enabled:
            cached_frames = self._frame_buffers.get(pair)
            if (
                cached_frames is not None
                and cached_frames[0] is model
                and n == geometry.window_size
            ):
                frame_buffer = cached_frames[1]
        return frame_buffer

    def _cache_prediction_run(
        self,
        run: _PredictionRun,
        model_id: int,
        dates: pd.DatetimeIndex | None,
    ) -> None:
        """Persist live recurrent, frame and observation caches for this pair."""
        if self.live and self.recurrent:
            self._lstm_states_cache[run.dk.pair] = (
                model_id,
                run.lstm_states,
                run.episode_start,
            )
        if self.live and run.geometry.frame_stacking_enabled:
            self._frame_buffers[run.dk.pair] = (run.model, run.frame_buffer)
        if self.live and dates is not None:
            self._observation_cache[run.dk.pair] = (
                run.model,
                dates[-1],
                tuple(run.frame_validity),
            )

    def _predict_window(self, run: _PredictionRun, start_idx: int, end_idx: int) -> int:
        """Predict one window and record the produced row."""
        np_observation = run.np_dataframe[start_idx:end_idx, :]
        action_masks_param: dict[str, Any] = {}
        np_observation, action_mask_position = self._build_state_observation(run, np_observation)
        observations = _stack_observations(run, np_observation)

        if not np.isfinite(observations).all():
            run.dk.do_predict[end_idx - 1] = 0
            _reset_recurrent_state(run)
            return Actions.Neutral.value
        if self.recurrent and run.dk.do_predict[end_idx - 1] != 1:
            _reset_recurrent_state(run)
            return Actions.Neutral.value

        if run.inference_masking:
            action_masks_param["action_masks"] = ReforceXY.get_action_masks(
                self.can_short, action_mask_position
            )

        if self.recurrent:
            action = ReforceXY._predict_recurrent(run, observations, action_masks_param)
        else:
            action = ReforceXY._predict_feedforward(run, observations, action_masks_param)
        run.produced[end_idx - 1] = True
        return action

    def rl_model_predict(
        self, dataframe: DataFrame, dk: FreqaiDataKitchen, model: Any
    ) -> DataFrame:
        """
        A helper function to make predictions in the Reinforcement learning module.
        :param dataframe: DataFrame = the dataframe of features to make the predictions on
        :param dk: FreqaiDatakitchen = data kitchen for the current pair
        :param model: Any = the trained model used to inference the features.
        """
        add_state_info: bool = self.rl_config.get("add_state_info", False)
        inference_masking: bool = self.action_masking and self.inference_masking
        virtual_position, virtual_trade_duration = self._initial_virtual_state(
            dk.pair, add_state_info, inference_masking
        )
        np_dataframe: NDArray[np.float32] = dataframe.to_numpy(dtype=np.float32, copy=False)
        n = np_dataframe.shape[0]
        produced = np.zeros(n, dtype=bool)
        dk.__dict__["_reforcexy_prediction_produced"] = produced
        geometry = _PredictionGeometry(
            window_size=self.CONV_WIDTH,
            frame_stacking=self.frame_stacking,
            frame_stacking_enabled=bool(self.frame_stacking) and self.frame_stacking > 1,
            step=pd.Timedelta(seconds=self.base_tf_seconds),
        )
        window_size = geometry.window_size
        source_valid = np.asarray(getattr(dk, "do_predict", np.ones(n))) == 1
        source_valid = source_valid & np.isfinite(np_dataframe).all(axis=1)
        dk.do_predict = np.zeros(n, dtype=np.int_)
        dates = _resolve_prediction_dates(dk, n)
        frame_validity = self._prepare_window_validity(dk.pair, model, dates, n, geometry)

        if window_size <= 0 or n < window_size:
            return DataFrame(
                {label: [np.nan] * n for label in dk.label_list}, index=dataframe.index
            )

        frame_buffer = self._resolve_frame_buffer(dk.pair, model, n, geometry)
        model_id = id(model)
        lstm_states, episode_start = self._prepare_lstm_states(dk.pair, model_id, n, geometry)
        run = _PredictionRun(
            model=model,
            dk=dk,
            np_dataframe=np_dataframe,
            geometry=geometry,
            add_state_info=add_state_info,
            inference_masking=inference_masking,
            produced=produced,
            frame_buffer=frame_buffer,
            frame_validity=frame_validity,
            lstm_states=lstm_states,
            episode_start=episode_start,
            virtual_position=virtual_position,
            virtual_trade_duration=virtual_trade_duration,
        )

        predicted_actions: list[int] = []
        for start_idx in range(0, n - window_size + 1):
            end_idx = start_idx + window_size
            contiguous = _window_is_contiguous(dates, start_idx, end_idx, geometry.step)
            if _window_gap_requires_reset(dates, start_idx, end_idx, geometry.step):
                run.frame_buffer.clear()
                run.frame_validity.clear()
                _reset_recurrent_state(run)
            valid = _window_is_valid(source_valid, start_idx, end_idx, contiguous)
            run.frame_validity.append(valid)
            run.dk.do_predict[end_idx - 1] = _prediction_write_value(
                valid, geometry.frame_stacking_enabled, run.frame_validity
            )
            action = self._predict_window(run, start_idx, end_idx)
            predicted_actions.append(action)
            if not self.live:
                _advance_virtual_tracking(run, end_idx, action)

        pad_count = max(0, n - len(predicted_actions))
        actions_list = ([np.nan] * pad_count) + predicted_actions
        actions_df = DataFrame({"action": actions_list}, index=dataframe.index)

        self._cache_prediction_run(run, model_id, dates)

        return DataFrame(dict.fromkeys(dk.label_list, actions_df["action"]))

    @staticmethod
    def delete_study(study_name: str, storage: BaseStorage) -> None:
        try:
            delete_study(study_name=study_name, storage=storage)
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: failed to delete study: %r",
                study_name,
                e,
                exc_info=True,
            )

    @staticmethod
    def _sanitize_pair(pair: str) -> str:
        """Normalize a trading pair into a safe key."""
        sanitized = pair.replace("/", "_").replace(":", "_")
        return "".join(ch for ch in sanitized if ch.isalnum() or ch in ("_", "-", "."))

    def _optuna_retrain_counters_path(self) -> Path:
        return Path(self.full_path / "optuna-retrain-counters.json")

    def _load_optuna_retrain_counters(self, pair: str) -> dict[str, int]:
        counters_path = self._optuna_retrain_counters_path()
        if not counters_path.is_file():
            return {}
        try:
            with counters_path.open("r", encoding="utf-8") as read_file:
                data: dict[str, int] = json.load(read_file)
            if isinstance(data, dict):
                result: dict[str, int] = {}
                for key, value in data.items():
                    if isinstance(key, str) and isinstance(value, int):
                        result[key] = value
                return result
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: failed to load retrain counters from %s: %r",
                pair,
                counters_path,
                e,
                exc_info=True,
            )
        return {}

    def _save_optuna_retrain_counters(self, counters: dict[str, int], pair: str) -> None:
        counters_path = self._optuna_retrain_counters_path()
        try:
            with counters_path.open("w", encoding="utf-8") as write_file:
                json.dump(counters, write_file, indent=4, sort_keys=True)
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: failed to save retrain counters to %s: %r",
                pair,
                counters_path,
                e,
                exc_info=True,
            )

    def _increment_optuna_retrain_counter(self, pair: str) -> int:
        sanitized_pair = ReforceXY._sanitize_pair(pair)
        counters = self._load_optuna_retrain_counters(pair)
        pair_count = int(counters.get(sanitized_pair, 0)) + 1
        counters[sanitized_pair] = pair_count
        self._save_optuna_retrain_counters(counters, pair)
        return pair_count

    @staticmethod
    def _journal_has_corrupt_tail(journal_path: Path) -> bool:
        try:
            if not journal_path.exists():
                return False
            size = journal_path.stat().st_size
            if size == 0:
                return False
            with journal_path.open("rb") as journal_file:
                journal_file.seek(max(0, size - ReforceXY._JOURNAL_TAIL_PROBE_BYTES))
                tail = journal_file.read()
                if not tail.endswith(b"\n"):
                    return True
                last_newline = tail.rfind(b"\n", 0, len(tail) - 1)
                while last_newline == -1 and len(tail) < size:
                    read_end = size - len(tail)
                    read_start = max(0, read_end - ReforceXY._JOURNAL_TAIL_PROBE_BYTES)
                    journal_file.seek(read_start)
                    tail = journal_file.read(read_end - read_start) + tail
                    last_newline = tail.rfind(b"\n", 0, len(tail) - 1)
        except OSError:
            return False

        if last_newline == -1:
            last_line = tail[:-1]
            fail_open_missing_op_code = size > ReforceXY._JOURNAL_TAIL_PROBE_BYTES
        else:
            last_line = tail[last_newline + 1 : -1]
            fail_open_missing_op_code = False
        if not last_line:
            return True
        try:
            record = json.loads(last_line)
        except ValueError:
            return True
        if not isinstance(record, dict):
            return True
        op_code = record.get(ReforceXY._JOURNAL_OP_CODE_KEY)
        if op_code is None and fail_open_missing_op_code:
            return False
        return type(op_code) is not int or op_code not in ReforceXY._JOURNAL_OPERATION_CODES

    @staticmethod
    def _create_recovered_journal_storage(
        journal_path: Path,
        storage_factory: _StorageFactory | None = None,
    ) -> JournalStorage:
        build_storage = storage_factory or ReforceXY._create_journal_storage
        if ReforceXY._journal_has_corrupt_tail(journal_path):
            ReforceXY._quarantine_journal(
                journal_path,
                ValueError("trailing journal record is truncated or malformed JSON"),
            )
            journal_path.touch()
        try:
            return build_storage(journal_path)
        except ReforceXY._JOURNAL_RECOVERABLE_ERRORS as exc:  # NOSONAR(S5708) exception tuple
            quarantined_path = ReforceXY._quarantine_journal(journal_path, exc)
            if quarantined_path is None:
                raise
            journal_path.touch()
            return build_storage(journal_path)

    @staticmethod
    def _create_journal_storage(journal_path: Path) -> JournalStorage:
        return JournalStorage(JournalFileBackend(str(journal_path)))

    @staticmethod
    def _quarantine_journal(journal_path: Path, cause: Exception) -> Path | None:
        if not journal_path.exists():
            return None
        quarantine_path = ReforceXY._quarantine_path(journal_path, datetime.now(timezone.utc))
        journal_path.rename(quarantine_path)
        logger.warning(
            "Journal [%s]: corrupt (%r); quarantined to %s; resuming with fresh journal",
            journal_path.name,
            cause,
            quarantine_path.name,
        )
        return quarantine_path

    @staticmethod
    def _quarantine_path(path: Path, now: datetime) -> Path:
        """Quarantine target path for a corrupt Optuna artefact.

        The tag and timestamp are appended after the complete filename
        (extension included) so live-artefact globs never match quarantined
        files. Collisions are bounded by ``_QUARANTINE_TIE_BREAK_LIMIT``;
        exhausted candidates raise instead of reusing a quarantine file.
        """
        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        base_name = f"{path.name}.{ReforceXY._QUARANTINE_TAG}-{stamp}"
        for index in range(ReforceXY._QUARANTINE_TIE_BREAK_LIMIT + 1):
            suffix = "" if index == 0 else f"-{index}"
            candidate = path.with_name(f"{base_name}{suffix}")
            if not candidate.exists():
                return candidate
        raise FileExistsError(path)

    def create_storage(self, pair: str) -> BaseStorage:
        """
        Get the storage for Optuna
        """
        storage_dir = self.full_path
        storage_filename = f"optuna-{pair.split('/')[0]}"
        storage_backend: StorageBackend = self.rl_config_optuna.get(
            "storage", ReforceXY._STORAGE_BACKENDS[0]
        )  # "sqlite"
        # "sqlite"
        if storage_backend == ReforceXY._STORAGE_BACKENDS[0]:
            storage = RDBStorage(
                url=f"sqlite:///{storage_dir}/{storage_filename}.sqlite",
                heartbeat_interval=60,
                failed_trial_callback=RetryFailedTrialCallback(max_retry=3),
            )
        # "file"
        elif storage_backend == ReforceXY._STORAGE_BACKENDS[1]:
            storage = ReforceXY._create_recovered_journal_storage(
                storage_dir / f"{storage_filename}.log"
            )
        else:
            raise ValueError(
                f"Hyperopt [{pair}]: unsupported storage backend '{storage_backend}'. "
                f"Valid: {', '.join(ReforceXY._STORAGE_BACKENDS)}"
            )
        return storage

    @staticmethod
    def study_has_best_trial(study: Study | None) -> bool:
        if study is None:
            return False
        try:
            _ = study.best_trial
            return True
        except (ValueError, KeyError):
            return False

    def create_sampler(self) -> BaseSampler:
        sampler_value = self.rl_config_optuna.get("sampler", ReforceXY._SAMPLERS.tpe)
        if sampler_value not in ReforceXY._SAMPLERS:
            raise ValueError(
                f"Hyperopt [global]: unsupported sampler '{sampler_value}'. "
                f"Valid: {', '.join(ReforceXY._SAMPLERS)}"
            )
        sampler = cast("SamplerType", sampler_value)
        seed = self.rl_config_optuna.get("seed", ReforceXY.DEFAULT_OPTUNA_SEED)
        match sampler:
            case ReforceXY._SAMPLERS.tpe:
                logger.info(
                    "Hyperopt [global]: using TPESampler (n_startup_trials=%d, multivariate=True, group=True, seed=%d)",
                    self.optuna_n_startup_trials,
                    seed,
                )
                return TPESampler(
                    n_startup_trials=self.optuna_n_startup_trials,
                    multivariate=True,
                    group=True,
                    seed=seed,
                )
            case ReforceXY._SAMPLERS.auto:
                logger.info(
                    "Hyperopt [global]: using AutoSampler (seed=%d)",
                    seed,
                )
                return optunahub.load_module("samplers/auto_sampler").AutoSampler(seed=seed)
            case _:
                assert_never(sampler)

    @staticmethod
    def create_pruner(min_resource: int, max_resource: int, reduction_factor: int) -> BasePruner:
        logger.info(
            "Hyperopt [global]: using HyperbandPruner (min_resource=%d, max_resource=%d, reduction_factor=%d)",
            min_resource,
            max_resource,
            reduction_factor,
        )
        return HyperbandPruner(
            min_resource=min_resource,
            max_resource=max_resource,
            reduction_factor=reduction_factor,
        )

    @staticmethod
    def _ceil_to_multiple(value: int, multiple: int) -> int:
        return ((value + multiple - 1) // multiple) * multiple

    @staticmethod
    def _align_model_budget(model: Any, total_timesteps: int) -> int:
        """Use the constructed algorithm's collection window, including defaults."""
        if hasattr(model, "train_freq"):
            frequency = model.train_freq
            if frequency.unit.value != "step":
                return total_timesteps
            steps = frequency.frequency
        else:
            steps = model.n_steps
        return ReforceXY._ceil_to_multiple(total_timesteps, steps * model.n_envs)

    @staticmethod
    def _ppo_resources(total_timesteps: int, n_envs: int, reduction_factor: int) -> tuple[int, int]:
        min_n_steps = ReforceXY._PPO_N_STEPS_MIN
        max_n_steps = ReforceXY._PPO_N_STEPS_MAX
        min_resource = max(
            2 * reduction_factor,
            round(min_n_steps / ReforceXY._HYPEROPT_EVAL_FREQ_REDUCTION_FACTOR) * n_envs,
        )
        rollout = max_n_steps * n_envs
        return (
            min_resource,
            max(min_resource, ReforceXY._ceil_to_multiple(total_timesteps, rollout)),
        )

    def _purge_study_if_needed(
        self,
        study_name: str,
        storage: BaseStorage,
        continuous: bool,
        pair_purge_triggered: bool,
        pair_purge_count: int,
    ) -> None:
        """Delete the study for continuous mode or on the configured retrain purge period."""
        if continuous or pair_purge_triggered:
            ReforceXY.delete_study(study_name, storage)
            if continuous and not pair_purge_triggered:
                logger.info(
                    "Hyperopt [%s]: study deleted (continuous mode)",
                    study_name,
                    stacklevel=2,
                )

        if pair_purge_triggered:
            logger.info(
                "Hyperopt [%s]: study purged on retrain %s (purge_period=%s)",
                study_name,
                pair_purge_count,
                self.optuna_purge_period,
                stacklevel=2,
            )

    def _reconcile_study_identity(
        self, storage: BaseStorage, study_name: str, load_if_exists: bool
    ) -> bool:
        """Reset an incompatible study; report whether an existing study may be reloaded."""
        if not load_if_exists:
            return False
        try:
            existing_study_id = storage.get_study_id_from_name(study_name)
        except KeyError:
            return True
        existing_identity = storage.get_study_user_attrs(existing_study_id).get(
            "objective_identity"
        )
        if existing_identity != ReforceXY._OPTUNA_OBJECTIVE_IDENTITY:
            logger.warning(
                "Hyperopt [%s]: objective identity %r incompatible with %r; resetting study",
                study_name,
                existing_identity,
                ReforceXY._OPTUNA_OBJECTIVE_IDENTITY,
                stacklevel=2,
            )
            ReforceXY.delete_study(study_name, storage)
            # Fail closed if deletion failed rather than reload incompatible trials.
            return False
        return True

    def _maybe_enqueue_warm_start(
        self, study: Study, study_name: str, pair: str, pair_purge_triggered: bool
    ) -> None:
        """Enqueue the previously saved best params when warm start applies."""
        if (
            self.rl_config_optuna.get("warm_start", False) and not pair_purge_triggered
        ) or pair_purge_triggered:
            best_trial_params = self.load_best_trial_params(pair)
            if best_trial_params:
                study.enqueue_trial(best_trial_params)
                logger.info(
                    "Hyperopt [%s]: warm start enqueued previous best params",
                    study_name,
                    stacklevel=2,
                )
            else:
                logger.info(
                    "Hyperopt [%s]: warm start found no previous best params",
                    study_name,
                    stacklevel=2,
                )

    @staticmethod
    def _sanitize_log_params(params: dict[str, Any]) -> dict[str, Any]:
        """Keep file-loaded parameter values on a single log line."""
        return {
            key: (value.replace("\r", "_").replace("\n", "_") if isinstance(value, str) else value)
            for key, value in params.items()
        }

    def _resolve_hyperopt_best_params(
        self,
        study: Study,
        study_name: str,
        pair: str,
        hyperopt_failed: bool,
        time_spent: float,
    ) -> dict[str, Any] | None:
        """Resolve the best params, falling back to the saved file when optimization failed."""
        study_has_best_trial = ReforceXY.study_has_best_trial(study)
        if not study_has_best_trial:
            logger.error(
                "Hyperopt [%s]: no best trial found after %.2f secs",
                study_name,
                time_spent,
                stacklevel=2,
            )
            hyperopt_failed = True

        if hyperopt_failed:
            best_trial_params = self.load_best_trial_params(pair)
            if best_trial_params is None:
                logger.error(
                    "Hyperopt [%s]: no previously saved best params found",
                    study_name,
                    stacklevel=2,
                )
                return None
        else:
            best_trial_params = study.best_trial.params

        logger.info(
            "Hyperopt [%s]: completed in %.2f secs",
            study_name,
            time_spent,
            stacklevel=2,
        )
        if study_has_best_trial:
            logger.info(
                "Hyperopt [%s]: best trial #%d with score %s",
                study_name,
                study.best_trial.number,
                study.best_trial.value,
                stacklevel=2,
            )
        if self.model_type == ReforceXY._MODEL_TYPES[1] and self.get_model_params().get(
            "policy_kwargs", {}
        ).get("shared_lstm", False):
            best_trial_params = {**best_trial_params, "enable_critic_lstm": False}
        logger.info(
            "Hyperopt [%s]: best params: %s",
            study_name,
            ReforceXY._sanitize_log_params(best_trial_params),
            stacklevel=2,
        )
        return best_trial_params

    def optimize(
        self,
        dk: FreqaiDataKitchen,
        total_timesteps: int,
        prices_train: DataFrame,
        prices_test: DataFrame,
    ) -> dict[str, Any] | None:
        """
        Runs hyperparameter optimization using Optuna and returns the best hyperparameters found merged with the user defined parameters
        Only studies and best params with the current objective identity are reused.
        """
        identifier = self.freqai_info.get("identifier", "no_id_provided")
        study_name = f"{identifier}-{dk.pair}"
        storage = self.create_storage(dk.pair)
        continuous = self.rl_config_optuna.get("continuous", False)

        pair_purge_count = self._increment_optuna_retrain_counter(dk.pair)
        pair_purge_triggered = (
            self.optuna_purge_period > 0 and pair_purge_count % self.optuna_purge_period == 0
        )

        self._purge_study_if_needed(
            study_name, storage, continuous, pair_purge_triggered, pair_purge_count
        )

        reduction_factor = 3
        n_envs = self.n_envs
        if ReforceXY._MODEL_TYPES[0] in self.model_type:  # "PPO"
            min_resource, max_resource = ReforceXY._ppo_resources(
                total_timesteps, n_envs, reduction_factor
            )
        else:  # "DQN"/"QRDQN": gradient windows of train_freq * n_envs
            window = max(ReforceXY._DQN_TRAIN_FREQS)
            min_resource = max(
                2 * reduction_factor,
                self.get_eval_freq(total_timesteps, hyperopt=True) * n_envs,
            )
            max_resource = max(
                min_resource,
                ReforceXY._ceil_to_multiple(total_timesteps, window * n_envs),
            )

        direction = StudyDirection.MAXIMIZE
        load_if_exists = self._reconcile_study_identity(
            storage, study_name, not continuous and not pair_purge_triggered
        )
        study: Study = create_study(
            study_name=study_name,
            sampler=self.create_sampler(),
            pruner=ReforceXY.create_pruner(min_resource, max_resource, reduction_factor),
            direction=direction,
            storage=storage,
            load_if_exists=load_if_exists,
        )
        if study.user_attrs.get("objective_identity") != ReforceXY._OPTUNA_OBJECTIVE_IDENTITY:
            study.set_user_attr("objective_identity", ReforceXY._OPTUNA_OBJECTIVE_IDENTITY)
        logger.info(
            "Hyperopt [%s]: study created (direction=%s, n_trials=%s, timeout=%s, continuous=%s, load_if_exists=%s)",
            study_name,
            direction.name,
            self.optuna_n_trials,
            f"{self.optuna_timeout_hours}h" if self.optuna_timeout_hours else "None",
            continuous,
            load_if_exists,
        )
        self._maybe_enqueue_warm_start(study, study_name, dk.pair, pair_purge_triggered)
        hyperopt_failed = False
        start_time = time.time()
        try:
            study.optimize(
                lambda trial: self.objective(trial, dk, total_timesteps, prices_train, prices_test),
                n_trials=self.optuna_n_trials,
                timeout=(
                    hours_to_seconds(self.optuna_timeout_hours)
                    if self.optuna_timeout_hours
                    else None
                ),
                gc_after_trial=True,
                show_progress_bar=self.rl_config.get("progress_bar", False),
                # SB3 is not fully thread safe
                n_jobs=1,
            )
        except KeyboardInterrupt:
            time_spent = time.time() - start_time
            logger.info(
                "Hyperopt [%s]: interrupted by user after %.2f secs",
                study_name,
                time_spent,
            )
        except Exception as e:
            time_spent = time.time() - start_time
            logger.exception(
                "Hyperopt [%s]: optimization failed after %.2f secs: %r",
                study_name,
                time_spent,
                e,
            )
            hyperopt_failed = True
        time_spent = time.time() - start_time
        n_completed = len([t for t in study.trials if t.state == TrialState.COMPLETE])
        n_pruned = len([t for t in study.trials if t.state == TrialState.PRUNED])
        n_failed = len([t for t in study.trials if t.state == TrialState.FAIL])
        logger.info(
            "Hyperopt [%s]: %s completed, %s pruned, %s failed trials",
            study_name,
            n_completed,
            n_pruned,
            n_failed,
        )
        best_trial_params = self._resolve_hyperopt_best_params(
            study, study_name, dk.pair, hyperopt_failed, time_spent
        )
        if best_trial_params is None:
            return None

        self.save_best_trial_params(best_trial_params, dk.pair)

        return deepmerge(
            self.get_model_params(),
            convert_optuna_params_to_model_params(self.model_type, best_trial_params),
        )

    def _best_trial_params_path(self, pair: str) -> Path:
        return self.full_path / f"hyperopt-best-params-{ReforceXY._sanitize_pair(pair)}.json"

    @staticmethod
    @contextmanager
    def _locked_best_trial_params(
        best_trial_params_path: Path, *, exclusive: bool
    ) -> Iterator[None]:
        lock_path = best_trial_params_path.parent / ReforceXY._BEST_PARAMS_LOCK_FILENAME
        # O_NONBLOCK so a pre-existing FIFO (unlike a symlink, not caught by
        # O_NOFOLLOW) cannot hang this open before the S_ISREG guard rejects it.
        # A shared reader omits O_CREAT: a read-only mount cannot create the lock,
        # and os.replace atomicity keeps a lock-free read consistent.
        open_flags = (
            ((os.O_RDWR | os.O_CREAT) if exclusive else os.O_RDONLY)
            | os.O_CLOEXEC
            | os.O_NOFOLLOW
            | os.O_NONBLOCK
        )
        try:
            lock_fd = os.open(lock_path, open_flags, 0o666)
        except FileNotFoundError:
            if exclusive:
                raise
            yield
            return
        try:
            if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                raise OSError(f"Hyperopt [global]: lock {lock_path} must be a regular file")
            fcntl.flock(lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            os.close(lock_fd)

    @staticmethod
    def _reject_best_trial_params_symlink(best_trial_params_path: Path) -> None:
        if best_trial_params_path.is_symlink():
            raise OSError(
                f"Hyperopt [global]: best params path {best_trial_params_path} must not be a symlink"
            )

    @staticmethod
    def _quarantine_corrupt_best_trial_params(
        best_trial_params_path: Path, pair: str, cause: Exception
    ) -> Path | None:
        if not best_trial_params_path.exists():
            return None
        quarantine_path = ReforceXY._quarantine_path(
            best_trial_params_path, datetime.now(timezone.utc)
        )
        try:
            best_trial_params_path.rename(quarantine_path)
        except OSError as quarantine_error:
            logger.exception(
                "Hyperopt [%s]: best params %s quarantine failed: %r",
                pair,
                best_trial_params_path.name,
                quarantine_error,
            )
            raise
        logger.warning(
            "Hyperopt [%s]: best params %s corrupt (%r); quarantined to %s; "
            "no persisted best params recovered",
            pair,
            best_trial_params_path.name,
            cause,
            quarantine_path.name,
        )
        return quarantine_path

    def save_best_trial_params(self, best_trial_params: dict[str, Any], pair: str) -> None:
        """
        Save the best trial hyperparameters with the current objective identity.
        """
        best_trial_params_path = self._best_trial_params_path(pair)
        logger.info("Hyperopt [%s]: saving best params to %s", pair, best_trial_params_path)
        temporary_path: Path | None = None
        try:
            with ReforceXY._locked_best_trial_params(best_trial_params_path, exclusive=True):
                ReforceXY._reject_best_trial_params_symlink(best_trial_params_path)
                try:
                    existing_metadata = best_trial_params_path.stat()
                except FileNotFoundError:
                    existing_metadata = None
                temporary_path = best_trial_params_path.with_name(
                    f".{best_trial_params_path.name}.{uuid4().hex}.tmp"
                )
                with os.fdopen(
                    os.open(
                        temporary_path,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o666,
                    ),
                    mode="w",
                    encoding="utf-8",
                ) as write_file:
                    if existing_metadata is not None:
                        ReforceXY._preserve_best_trial_params_ownership(
                            write_file, existing_metadata, pair
                        )
                    json.dump(
                        {
                            "objective_identity": ReforceXY._OPTUNA_OBJECTIVE_IDENTITY,
                            "params": best_trial_params,
                        },
                        write_file,
                        indent=4,
                    )
                    write_file.flush()
                    os.fsync(write_file.fileno())
                temporary_path.replace(best_trial_params_path)
                temporary_path = None
        except BaseException as error:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    logger.exception(
                        "Hyperopt [%s]: best params temporary file %s cleanup failed: %r",
                        pair,
                        temporary_path.name,
                        cleanup_error,
                    )
            if isinstance(error, Exception):
                logger.exception(
                    "Hyperopt [%s]: failed to save best params to %s: %r",
                    pair,
                    best_trial_params_path,
                    error,
                )
            raise

    def load_best_trial_params(self, pair: str) -> dict[str, Any] | None:
        """
        Load saved best trial hyperparameters only for the current objective identity.
        """
        best_trial_params_path = self._best_trial_params_path(pair)
        if not best_trial_params_path.parent.is_dir():
            return None
        malformed = False
        with ReforceXY._locked_best_trial_params(best_trial_params_path, exclusive=False):
            ReforceXY._reject_best_trial_params_symlink(best_trial_params_path)
            if not best_trial_params_path.is_file():
                return None
            logger.info(
                "Hyperopt [%s]: loading best params from %s",
                pair,
                best_trial_params_path,
            )
            try:
                with best_trial_params_path.open("r", encoding="utf-8") as read_file:
                    best_trial_params = json.load(read_file)
            except (json.JSONDecodeError, UnicodeDecodeError):
                malformed = True
        if malformed:
            with ReforceXY._locked_best_trial_params(best_trial_params_path, exclusive=True):
                ReforceXY._reject_best_trial_params_symlink(best_trial_params_path)
                if not best_trial_params_path.is_file():
                    return None
                try:
                    with best_trial_params_path.open("r", encoding="utf-8") as read_file:
                        best_trial_params = json.load(read_file)
                except (json.JSONDecodeError, UnicodeDecodeError) as decode_error:
                    quarantined = ReforceXY._quarantine_corrupt_best_trial_params(
                        best_trial_params_path, pair, decode_error
                    )
                    if quarantined is None:
                        raise
                    return None
        if (
            not isinstance(best_trial_params, dict)
            or best_trial_params.get("objective_identity") != ReforceXY._OPTUNA_OBJECTIVE_IDENTITY
            or not isinstance(best_trial_params.get("params"), dict)
        ):
            logger.warning(
                "Hyperopt [%s]: ignoring best params with missing or incompatible objective identity "
                "(expected %r) or invalid params payload",
                pair,
                ReforceXY._OPTUNA_OBJECTIVE_IDENTITY,
            )
            return None
        return best_trial_params["params"]

    @staticmethod
    def _make_vec_env(
        env_fns: list[Callable[[], BaseEnvironment]],
        multiprocessing_enabled: bool,
    ) -> VecEnv:
        if multiprocessing_enabled and len(env_fns) > 1:
            return SubprocVecEnv(env_fns, start_method="spawn")
        return _make_dummy_vec_env(env_fns)

    def _stack_and_monitor_envs(
        self, train_env: VecEnv, eval_env: VecEnv | None
    ) -> tuple[VecEnv, VecEnv | None]:
        if bool(self.frame_stacking) and self.frame_stacking > 1:
            train_env = VecFrameStack(train_env, n_stack=self.frame_stacking)
            if eval_env is not None:
                eval_env = VecFrameStack(eval_env, n_stack=self.frame_stacking)

        train_env = _RewardVecMonitor(train_env)
        if eval_env is not None:
            eval_env = _RewardVecMonitor(_SelectionRewardVecEnv(eval_env))
        return train_env, eval_env

    def _get_train_and_eval_environments(
        self,
        dk: FreqaiDataKitchen,
        train_df: DataFrame,
        test_df: DataFrame,
        prices_train: DataFrame,
        prices_test: DataFrame,
        seed: int | None = None,
        env_info: dict[str, Any] | None = None,
        trial: Trial | None = None,
        model_params: dict[str, Any] | None = None,
    ) -> tuple[VecEnv, VecEnv | None]:
        seed: int = (
            self.get_model_params().get("seed", ReforceXY.DEFAULT_SEED) if seed is None else seed
        )
        if trial is not None:
            seed += trial.number
        set_random_seed(seed)
        env_info: dict[str, Any] = (
            self.pack_env_dict(dk.pair, model_params) if env_info is None else env_info
        )
        env_prefix = f"trial_{trial.number}_" if trial is not None else ""

        train_fns = [
            make_env(
                MyRLEnv,
                f"{env_prefix}train_env{i}",
                i,
                seed,
                train_df,
                prices_train,
                env_info=env_info,
            )
            for i in range(self.n_envs)
        ]
        eval_fns = [
            make_env(
                MyRLEnv,
                f"{env_prefix}eval_env{i}",
                i,
                seed + 10_000,
                test_df,
                prices_test,
                env_info=env_info,
            )
            for i in range(
                self.n_eval_envs if self.data_split_parameters.get("test_size", 0.1) > 0 else 0
            )
        ]

        train_env = eval_env = None
        try:
            train_env = ReforceXY._make_vec_env(train_fns, self.multiprocessing)
            eval_env = None
            if eval_fns:
                eval_env = ReforceXY._make_vec_env(eval_fns, self.eval_multiprocessing)

            train_env, eval_env = self._stack_and_monitor_envs(train_env, eval_env)

            return train_env, eval_env
        except BaseException:
            if train_env is not None:
                train_env.close()
            if eval_env is not None:
                eval_env.close()
            raise

    def get_optuna_params(self, trial: Trial) -> dict[str, Any]:
        # "RecurrentPPO"
        if ReforceXY._MODEL_TYPES[1] in self.model_type:
            return sample_params_recurrentppo(
                trial,
                shared_lstm=self.get_model_params()
                .get("policy_kwargs", {})
                .get("shared_lstm", False),
            )
        # "PPO"
        elif ReforceXY._MODEL_TYPES[0] in self.model_type:
            return sample_params_ppo(trial)
        # "QRDQN"
        elif ReforceXY._MODEL_TYPES[4] in self.model_type:
            return sample_params_qrdqn(trial)
        # "DQN"
        elif ReforceXY._MODEL_TYPES[3] in self.model_type:
            return sample_params_dqn(trial)
        else:
            raise NotImplementedError(
                f"Hyperopt [{trial.study.study_name}]: model type '{self.model_type}' not supported"
            )

    def _prune_infeasible_params(
        self, params: dict[str, Any], study_name: str, total_timesteps: int
    ) -> None:
        """Prune trials whose sampled parameters cannot train the requested model type."""
        # "PPO"
        if ReforceXY._MODEL_TYPES[0] in self.model_type:
            n_steps = params.get("n_steps")
            if n_steps * self.n_envs > total_timesteps:
                raise TrialPruned(
                    f"Hyperopt [{study_name}]: n_steps={n_steps} * n_envs={self.n_envs}={n_steps * self.n_envs} is greater than total_timesteps={total_timesteps}"
                )
            batch_size = params.get("batch_size")
            if (n_steps * self.n_envs) % batch_size != 0:
                raise TrialPruned(
                    f"Hyperopt [{study_name}]: n_steps={n_steps} * n_envs={self.n_envs} = {n_steps * self.n_envs} is not divisible by batch_size={batch_size}"
                )

        # "DQN"
        if ReforceXY._MODEL_TYPES[3] in self.model_type:
            gradient_steps = params.get("gradient_steps")
            if isinstance(gradient_steps, int) and gradient_steps <= 0:
                raise TrialPruned(
                    f"Hyperopt [{study_name}]: gradient_steps={gradient_steps} is negative or zero"
                )
            batch_size = params.get("batch_size")
            buffer_size = params.get("buffer_size")
            if (batch_size * gradient_steps) > buffer_size:
                raise TrialPruned(
                    f"Hyperopt [{study_name}]: batch_size={batch_size} * gradient_steps={gradient_steps}={batch_size * gradient_steps} is greater than buffer_size={buffer_size}"
                )
            learning_starts = params.get("learning_starts")
            if learning_starts > buffer_size:
                raise TrialPruned(
                    f"Hyperopt [{study_name}]: learning_starts={learning_starts} is greater than buffer_size={buffer_size}"
                )

    def _train_trial(
        self,
        params: dict[str, Any],
        study_name: str,
        trial: Trial,
        dk: FreqaiDataKitchen,
        total_timesteps: int,
        prices_train: DataFrame,
        prices_test: DataFrame,
    ) -> bool:
        """Train one hyperopt trial and report whether NaN/Inf was encountered."""
        if self.activate_tensorboard:
            tensorboard_log_path = Path(
                self.full_path
                / "tensorboard"
                / Path(dk.data_path).name
                / "hyperopt"
                / f"trial-{trial.number}"
            )
        else:
            tensorboard_log_path = None

        nan_encountered = False
        train_env = eval_env = model = None
        try:
            train_env, eval_env = self._get_train_and_eval_environments(
                dk,
                train_df=dk.data_dictionary["train_features"],
                test_df=dk.data_dictionary["test_features"],
                prices_train=prices_train,
                prices_test=prices_test,
                trial=trial,
                model_params=params,
            )

            model = self.MODELCLASS(
                self.policy_type,
                train_env,
                tensorboard_log=tensorboard_log_path,
                **params,
            )
            total_timesteps = ReforceXY._align_model_budget(model, total_timesteps)
            off_policy = hasattr(model, "replay_buffer")
            if off_policy and model.learning_starts >= total_timesteps:
                raise TrialPruned(
                    f"Hyperopt [{study_name}]: learning_starts={model.learning_starts} "
                    f"leaves no update within total_timesteps={total_timesteps}"
                )
            initial_updates = getattr(model, "_n_updates", 0)

            eval_freq = self.get_eval_freq(total_timesteps, hyperopt=True, model_params=params)
            callbacks = self.get_callbacks(eval_env, eval_freq, str(dk.data_path), trial)
            model.learn(total_timesteps=total_timesteps, callback=callbacks)
            if off_policy and model._n_updates <= initial_updates:
                raise TrialPruned(f"Hyperopt [{study_name}]: trial completed without learning")
            self._evaluate_final_trial_policy(model, eval_env)
        except (AssertionError, FloatingPointError, ValueError, RuntimeError) as e:
            if isinstance(e, (AssertionError, FloatingPointError)) or ReforceXY._is_nan_inf_error(
                e
            ):
                label = "NaN" if isinstance(e, AssertionError) else "NaN/Inf"
                logger.warning(
                    "Hyperopt [%s]: trial #%d encountered %s (%s): %r",
                    study_name,
                    trial.number,
                    label,
                    ReforceXY._trial_error_category(e),
                    e,
                    exc_info=True,
                    stacklevel=2,
                )
                nan_encountered = True
            else:
                raise
        finally:
            if self.progressbar_callback:
                self.progressbar_callback.on_training_end()
            ReforceXY._close_trial_environments(train_env, eval_env)
        return nan_encountered

    @staticmethod
    def _trial_error_category(error: Exception) -> str:
        """Fixed exception category reported by the hyperopt trial warning."""
        if isinstance(error, AssertionError):
            return "AssertionError"
        if isinstance(error, FloatingPointError):
            return "FloatingPointError"
        if isinstance(error, ValueError):
            return "ValueError"
        return "RuntimeError"

    @staticmethod
    def _is_nan_inf_error(error: Exception) -> bool:
        """Return True when the error message mentions NaN or Inf."""
        return any(x in str(error).lower() for x in ("nan", "inf"))

    def _evaluate_final_trial_policy(self, model: Any, eval_env: Any) -> None:
        """Evaluate final trial weights before teardown; the periodic callback may not
        run within a single-rollout budget."""
        if self.optuna_eval_callback.is_pruned or eval_env is None:
            return
        use_masking = self.optuna_eval_callback.use_masking
        final_mean_reward, _ = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=self.n_eval_episodes,
            warn=False,
            use_masking=use_masking,
        )
        self.optuna_eval_callback.update_best_reward(float(final_mean_reward), model)

    @staticmethod
    def _close_trial_environments(train_env: Any, eval_env: Any) -> None:
        """Close the trial's training and evaluation environments."""
        if train_env is not None:
            train_env.close()
        if eval_env is not None:
            eval_env.close()

    def _finalize_trial_outcome(self, study_name: str, nan_encountered: bool) -> float:
        """Raise the pruning signal for failed trials, else return the best mean reward."""
        if nan_encountered:
            raise TrialPruned(f"Hyperopt [{study_name}]: NaN encountered during training")

        if self.optuna_eval_callback.is_pruned:
            raise TrialPruned(f"Hyperopt [{study_name}]: pruned by eval callback")

        return self.optuna_eval_callback.best_mean_reward

    def objective(
        self,
        trial: Trial,
        dk: FreqaiDataKitchen,
        total_timesteps: int,
        prices_train: DataFrame,
        prices_test: DataFrame,
    ) -> float:
        """
        Objective function for Optuna trials hyperparameter optimization
        """
        study_name = trial.study.study_name
        logger.info("Hyperopt [%s]: starting trial #%d", study_name, trial.number)

        params = self.get_optuna_params(trial)

        self._prune_infeasible_params(params, study_name, total_timesteps)

        # Ensure that the sampled parameters take precedence
        params = deepmerge(self.get_model_params(), params)
        params["gamma"] = ReforceXY._resolve_discount_gamma(params)
        params["seed"] = params.get("seed", ReforceXY.DEFAULT_SEED) + trial.number
        logger.info("Hyperopt [%s]: trial #%d params: %s", study_name, trial.number, params)

        # shared_lstm=True forbids a separate critic LSTM; sampling
        # enable_critic_lstm=True would crash RecurrentPPO at construction
        # before any pruning logic can run, so the merged trial parameters
        # never carry the incompatible pair.
        if (
            ReforceXY._MODEL_TYPES[1] in self.model_type  # "RecurrentPPO"
            and bool((params.get("policy_kwargs") or {}).get("shared_lstm", False))
        ):
            params.setdefault("policy_kwargs", {})["enable_critic_lstm"] = False

        nan_encountered = self._train_trial(
            params, study_name, trial, dk, total_timesteps, prices_train, prices_test
        )

        return self._finalize_trial_outcome(study_name, nan_encountered)

    def close_envs(self) -> None:
        """
        Closes the training and evaluation environments if they are open
        """
        if self.train_env:
            try:
                self.train_env.close()
            finally:
                self.train_env = None
        if self.eval_env:
            try:
                self.eval_env.close()
            finally:
                self.eval_env = None

    @staticmethod
    def _evaluate_schedule_value(schedule: Any, progress_remaining: float) -> float | None:
        """Evaluate a schedule value at the current progress."""
        schedule_type, _, _ = get_schedule_type(schedule)
        try:
            if schedule_type == ReforceXY._SCHEDULE_TYPES[0]:  # "linear"
                return float(schedule(progress_remaining))
            if schedule_type == ReforceXY._SCHEDULE_TYPES[1]:  # "constant"
                if callable(schedule):
                    return float(schedule(0.0))
                if isinstance(schedule, (int, float)):
                    return float(schedule)
            return None
        except Exception:
            return None

    @staticmethod
    def _convert_ppo_optuna_params(
        optuna_params: dict[str, Any], model_type: str, lr: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Convert PPO-family hyperopt params; returns model and policy kwargs updates."""
        model_params: dict[str, Any] = {}
        policy_kwargs: dict[str, Any] = {}
        required_ppo_params = [
            "clip_range",
            "n_steps",
            "batch_size",
            "gamma",
            "ent_coef",
            "n_epochs",
            "gae_lambda",
            "max_grad_norm",
            "vf_coef",
        ]
        for param in required_ppo_params:
            if optuna_params.get(param) is None:
                raise ValueError(f"Hyperopt [{model_type}]: missing '{param}' in params")
        cr = optuna_params.get("clip_range")
        cr = get_schedule(
            optuna_params.get("cr_schedule", ReforceXY._SCHEDULE_TYPES[1]),
            float(cr),
        )  # default: "constant"

        model_params.update(
            {
                "n_steps": int(optuna_params.get("n_steps")),
                "batch_size": int(optuna_params.get("batch_size")),
                "gamma": ReforceXY._resolve_discount_gamma(optuna_params),
                "learning_rate": lr,
                "ent_coef": float(optuna_params.get("ent_coef")),
                "clip_range": cr,
                "n_epochs": int(optuna_params.get("n_epochs")),
                "gae_lambda": float(optuna_params.get("gae_lambda")),
                "max_grad_norm": float(optuna_params.get("max_grad_norm")),
                "vf_coef": float(optuna_params.get("vf_coef")),
            }
        )
        if "target_kl" in optuna_params:
            target_kl = optuna_params["target_kl"]
            model_params["target_kl"] = None if target_kl is None else float(target_kl)
        if ReforceXY._MODEL_TYPES[1] in model_type:  # "RecurrentPPO"
            policy_kwargs["lstm_hidden_size"] = int(optuna_params.get("lstm_hidden_size"))
            policy_kwargs["n_lstm_layers"] = int(optuna_params.get("n_lstm_layers"))
            if optuna_params.get("enable_critic_lstm") is not None:
                policy_kwargs["enable_critic_lstm"] = bool(optuna_params.get("enable_critic_lstm"))
        return model_params, policy_kwargs

    @staticmethod
    def _convert_dqn_optuna_params(
        optuna_params: dict[str, Any], model_type: str, lr: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Convert DQN-family hyperopt params; returns model and policy kwargs updates."""
        model_params: dict[str, Any] = {}
        policy_kwargs: dict[str, Any] = {}
        required_dqn_params = [
            "gamma",
            "batch_size",
            "buffer_size",
            "train_freq",
            "exploration_fraction",
            "exploration_initial_eps",
            "exploration_final_eps",
            "target_update_interval",
            "learning_starts",
            "subsample_steps",
        ]
        for param in required_dqn_params:
            if optuna_params.get(param) is None:
                raise ValueError(f"Hyperopt [{model_type}]: missing '{param}' in params")
        train_freq = optuna_params.get("train_freq")
        subsample_steps = optuna_params.get("subsample_steps")
        gradient_steps = compute_gradient_steps(train_freq, subsample_steps)

        model_params.update(
            {
                "gamma": ReforceXY._resolve_discount_gamma(optuna_params),
                "batch_size": int(optuna_params.get("batch_size")),
                "learning_rate": lr,
                "buffer_size": int(optuna_params.get("buffer_size")),
                "train_freq": train_freq,
                "gradient_steps": gradient_steps,
                "exploration_fraction": float(optuna_params.get("exploration_fraction")),
                "exploration_initial_eps": float(optuna_params.get("exploration_initial_eps")),
                "exploration_final_eps": float(optuna_params.get("exploration_final_eps")),
                "target_update_interval": int(optuna_params.get("target_update_interval")),
                "learning_starts": int(optuna_params.get("learning_starts")),
            }
        )
        if (
            ReforceXY._MODEL_TYPES[4] in model_type and optuna_params.get("n_quantiles") is not None
        ):  # "QRDQN"
            policy_kwargs["n_quantiles"] = int(optuna_params["n_quantiles"])
        return model_params, policy_kwargs

    @staticmethod
    def _convert_optional_policy_kwargs(
        optuna_params: dict[str, Any], model_type: str
    ) -> dict[str, Any]:
        """Convert the optional architecture, activation, optimizer and init hyperopt params."""
        policy_kwargs: dict[str, Any] = {}
        if optuna_params.get("net_arch"):
            net_arch_value = str(optuna_params["net_arch"])
            if net_arch_value in ReforceXY._NET_ARCH_SIZES:
                policy_kwargs["net_arch"] = get_net_arch(
                    model_type,
                    cast("NetArchSize", net_arch_value),
                )
        if optuna_params.get("activation_fn"):
            activation_fn_value = str(optuna_params["activation_fn"])
            if activation_fn_value in ReforceXY._ACTIVATION_FUNCTIONS:
                policy_kwargs["activation_fn"] = get_activation_fn(
                    cast("ActivationFunction", activation_fn_value)
                )
        if optuna_params.get("optimizer_class"):
            optimizer_value = str(optuna_params["optimizer_class"])
            if optimizer_value in ReforceXY._OPTIMIZER_CLASSES:
                policy_kwargs["optimizer_class"] = get_optimizer_class(
                    cast("OptimizerClass", optimizer_value)
                )
        if optuna_params.get("ortho_init") is not None:
            policy_kwargs["ortho_init"] = bool(optuna_params["ortho_init"])
        return policy_kwargs


def _make_dummy_vec_env(env_fns: list[Callable[[], BaseEnvironment]]) -> DummyVecEnv:
    """Release already-created environments if a later factory or wrapper fails."""
    environments = []
    try:
        for factory in env_fns:
            environments.append(factory())
        return DummyVecEnv([lambda env=env: env for env in environments])
    except BaseException:
        for environment in environments:
            environment.close()
        raise


def make_env(
    MyRLEnv: type[BaseEnvironment],
    env_id: str,
    rank: int,
    seed: int,
    df: DataFrame,
    price: DataFrame,
    env_info: dict[str, Any],
) -> Callable[[], BaseEnvironment]:
    """
    Utility function for multiprocessed env.

    :param MyRLEnv: (Type[BaseEnvironment]) environment class to instantiate
    :param env_id: (str) the environment ID
    :param rank: (int) index of the subprocess
    :param seed: (int) the initial seed for RNG
    :param df: (DataFrame) feature dataframe for the environment
    :param price: (DataFrame) aligned price dataframe
    :param env_info: (dict) all required arguments to instantiate the environment
    :return:
    (Callable[[], BaseEnvironment]) closure that when called instantiates and returns the environment
    """

    def _init() -> BaseEnvironment:
        return MyRLEnv(df=df, prices=price, id=env_id, seed=seed + rank, **env_info)

    return _init


MyRLEnv: type[BaseEnvironment]


class MyRLEnv(Base5ActionRLEnv):
    """Env."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._set_observation_space()
        self.action_masking: bool = self.rl_config.get("action_masking", False)

        # === INTERNAL STATE ===
        self._last_closed_trade_tick: int = 0
        self._max_unrealized_profit: float = -np.inf
        self._min_unrealized_profit: float = np.inf
        self._last_potential: float = 0.0
        # === PBRS INSTRUMENTATION ===
        self._last_prev_potential: float = 0.0
        self._last_next_potential: float = 0.0
        self._last_reward_shaping: float = 0.0
        self._total_reward_shaping: float = 0.0
        self._last_invalid_penalty: float = 0.0
        self._last_idle_penalty: float = 0.0
        self._last_hold_penalty: float = 0.0
        self._last_exit_reward: float = 0.0
        self._last_entry_additive: float = 0.0
        self._total_entry_additive: float = 0.0
        self._last_exit_additive: float = 0.0
        self._total_exit_additive: float = 0.0
        model_reward_parameters: Mapping[str, Any] = self.rl_config.get(
            "model_reward_parameters", {}
        )
        self.max_trade_duration_candles: int = int(
            model_reward_parameters.get(
                "max_trade_duration_candles",
                ReforceXY.DEFAULT_MAX_TRADE_DURATION_CANDLES,
            )
        )
        max_idle_duration = model_reward_parameters.get("max_idle_duration_candles")
        self.max_idle_duration_candles: int = int(
            ReforceXY.DEFAULT_IDLE_DURATION_MULTIPLIER * self.max_trade_duration_candles
            if max_idle_duration is None
            else max_idle_duration
        )
        # === PBRS COMMON PARAMETERS ===
        self._potential_gamma = ReforceXY._resolve_discount_gamma(
            {
                "gamma": model_reward_parameters.get(
                    "potential_gamma", ReforceXY.DEFAULT_DISCOUNT_GAMMA
                )
            }
        )
        if np.isclose(self._potential_gamma, 0.0):
            logger.warning(
                "PBRS [%s]: potential_gamma=0 detected; PBRS delta will be -Φ(s) "
                "instead of γΦ(s')-Φ(s). This may cause unexpected reward behavior.",
                self.id,
            )

        # === EXIT POTENTIAL MODE ===
        # exit_potential_mode options:
        #   'canonical'           -> Φ(s')=0 (preserves invariance, disables additives)
        #   'non_canonical'       -> Φ(s')=0 (allows optional non-PBRS additives)
        #   'progressive_release' -> Φ(s')=Φ(s)*(1-decay_factor)
        #   'spike_cancel'        -> Φ(s')=Φ(s)/γ (Δ ≈ 0, cancels shaping)
        #   'retain_previous'     -> Φ(s')=Φ(s)
        self._exit_potential_mode = str(
            model_reward_parameters.get(
                "exit_potential_mode", ReforceXY._EXIT_POTENTIAL_MODES[0]
            )  # "canonical"
        )
        if self._exit_potential_mode not in ReforceXY._EXIT_POTENTIAL_MODES_SET:
            logger.warning(
                "PBRS [%s]: exit_potential_mode=%r invalid; defaulting to %r. Valid: %s",
                self.id,
                self._exit_potential_mode,
                ReforceXY._EXIT_POTENTIAL_MODES[0],
                ", ".join(ReforceXY._EXIT_POTENTIAL_MODES),
            )
            self._exit_potential_mode = ReforceXY._EXIT_POTENTIAL_MODES[0]  # "canonical"
        self._exit_potential_decay: float = float(
            model_reward_parameters.get(
                "exit_potential_decay", ReforceXY.DEFAULT_EXIT_POTENTIAL_DECAY
            )
        )
        # === ENTRY ADDITIVE (non-PBRS additive term) ===
        self._entry_additive_enabled: bool = bool(
            model_reward_parameters.get(
                "entry_additive_enabled", ReforceXY.DEFAULT_ENTRY_ADDITIVE_ENABLED
            )
        )
        self._entry_additive_ratio: float = float(
            model_reward_parameters.get(
                "entry_additive_ratio", ReforceXY.DEFAULT_ENTRY_ADDITIVE_RATIO
            )
        )
        self._entry_additive_gain: float = float(
            model_reward_parameters.get(
                "entry_additive_gain", ReforceXY.DEFAULT_ENTRY_ADDITIVE_GAIN
            )
        )
        self._entry_additive_transform_pnl: TransformFunction = cast(
            "TransformFunction",
            model_reward_parameters.get(
                "entry_additive_transform_pnl", ReforceXY._TRANSFORM_FUNCTIONS[0]
            ),  # "tanh"
        )
        self._entry_additive_transform_duration: TransformFunction = cast(
            "TransformFunction",
            model_reward_parameters.get(
                "entry_additive_transform_duration", ReforceXY._TRANSFORM_FUNCTIONS[0]
            ),  # "tanh"
        )
        # === HOLD POTENTIAL (PBRS function Φ) ===
        self._hold_potential_enabled: bool = bool(
            model_reward_parameters.get(
                "hold_potential_enabled", ReforceXY.DEFAULT_HOLD_POTENTIAL_ENABLED
            )
        )
        self._hold_potential_ratio: float = float(
            model_reward_parameters.get(
                "hold_potential_ratio", ReforceXY.DEFAULT_HOLD_POTENTIAL_RATIO
            )
        )
        self._hold_potential_gain: float = float(
            model_reward_parameters.get(
                "hold_potential_gain", ReforceXY.DEFAULT_HOLD_POTENTIAL_GAIN
            )
        )
        self._hold_potential_transform_pnl: TransformFunction = cast(
            "TransformFunction",
            model_reward_parameters.get(
                "hold_potential_transform_pnl", ReforceXY._TRANSFORM_FUNCTIONS[0]
            ),  # "tanh"
        )
        self._hold_potential_transform_duration: TransformFunction = cast(
            "TransformFunction",
            model_reward_parameters.get(
                "hold_potential_transform_duration", ReforceXY._TRANSFORM_FUNCTIONS[0]
            ),  # "tanh"
        )
        # === EXIT ADDITIVE (non-PBRS additive term) ===
        self._exit_additive_enabled: bool = bool(
            model_reward_parameters.get(
                "exit_additive_enabled", ReforceXY.DEFAULT_EXIT_ADDITIVE_ENABLED
            )
        )
        self._exit_additive_ratio: float = float(
            model_reward_parameters.get(
                "exit_additive_ratio", ReforceXY.DEFAULT_EXIT_ADDITIVE_RATIO
            )
        )
        self._exit_additive_gain: float = float(
            model_reward_parameters.get("exit_additive_gain", ReforceXY.DEFAULT_EXIT_ADDITIVE_GAIN)
        )
        self._exit_additive_transform_pnl: TransformFunction = cast(
            "TransformFunction",
            model_reward_parameters.get(
                "exit_additive_transform_pnl", ReforceXY._TRANSFORM_FUNCTIONS[0]
            ),  # "tanh"
        )
        self._exit_additive_transform_duration: TransformFunction = cast(
            "TransformFunction",
            model_reward_parameters.get(
                "exit_additive_transform_duration", ReforceXY._TRANSFORM_FUNCTIONS[0]
            ),  # "tanh"
        )
        # === PBRS INVARIANCE CHECKS ===
        # "canonical"
        if self._exit_potential_mode == ReforceXY._EXIT_POTENTIAL_MODES[0]:
            if self._entry_additive_enabled or self._exit_additive_enabled:
                logger.warning(
                    "PBRS [%s]: canonical mode, additive disabled (use exit_potential_mode=%s to enable)",
                    self.id,
                    ReforceXY._EXIT_POTENTIAL_MODES[1],
                )
                self._entry_additive_enabled = False
                self._exit_additive_enabled = False
        # "non_canonical"
        elif self._exit_potential_mode == ReforceXY._EXIT_POTENTIAL_MODES[1] and (
            self._entry_additive_enabled or self._exit_additive_enabled
        ):
            logger.warning("PBRS [%s]: non-canonical mode, additive enabled", self.id)

        if MyRLEnv.is_unsupported_pbrs_config(
            self._hold_potential_enabled, getattr(self, "add_state_info", False)
        ):
            raise ValueError(
                f"PBRS [{self.id}]: hold_potential_enabled=True requires add_state_info=True "
                "before environment construction"
            )

        # === PNL TARGET ===
        self._pnl_target = float(self.profit_aim * self.rr)
        if self._pnl_target <= 0:
            logger.warning(
                "PBRS [%s]: pnl_target=%.6f must be > 0 (profit_aim=%.4f, rr=%.4f); "
                "defaulting to 0.01",
                self.id,
                self._pnl_target,
                self.profit_aim,
                self.rr,
            )
            self._pnl_target = 0.01

    @staticmethod
    def _loss_duration_multiplier(pnl_ratio: float, risk_reward_ratio: float) -> float:
        if not np.isfinite(pnl_ratio) or pnl_ratio >= 0.0:
            return 1.0
        if not np.isfinite(risk_reward_ratio) or risk_reward_ratio <= 0.0:
            return 1.0
        return float(risk_reward_ratio)

    def _compute_pnl_duration_signal(
        self,
        *,
        enabled: bool,
        require_position: bool,
        position: Positions,
        pnl: float,
        pnl_target: float,
        duration_ratio: float,
        scale: float,
        gain: float,
        transform_pnl: TransformFunction,
        transform_duration: TransformFunction,
        risk_reward_ratio: float | None = None,
    ) -> float:
        """Generic bounded bi-component signal combining PnL and duration."""
        if not enabled:
            return 0.0
        if require_position and position not in (Positions.Long, Positions.Short):
            return 0.0

        duration_ratio = max(0.0, duration_ratio)

        try:
            pnl_ratio = pnl / pnl_target
        except Exception:
            return 0.0

        duration_multiplier = 1.0
        if risk_reward_ratio is not None:
            duration_multiplier = MyRLEnv._loss_duration_multiplier(
                pnl_ratio,
                risk_reward_ratio,
            )
        if not np.isfinite(duration_multiplier) or duration_multiplier < 0.0:
            duration_multiplier = 1.0

        pnl_term = self._potential_transform(transform_pnl, gain * pnl_ratio)
        dur_term = self._potential_transform(transform_duration, gain * duration_ratio)
        pnl_sign = np.sign(pnl_ratio) if not np.isclose(pnl_ratio, 0.0) else 0.0
        value = scale * 0.5 * (pnl_term + pnl_sign * duration_multiplier * dur_term)
        return float(value) if np.isfinite(value) else 0.0

    def _compute_hold_potential(
        self,
        position: Positions,
        pnl: float,
        pnl_target: float,
        duration_ratio: float,
        scale: float,
    ) -> float:
        """Compute PBRS potential Φ(s) for position holding states.

        See ``_compute_pbrs_components`` for PBRS documentation.
        """
        return self._compute_pnl_duration_signal(
            enabled=self._hold_potential_enabled,
            require_position=True,
            position=position,
            pnl=pnl,
            pnl_target=pnl_target,
            duration_ratio=duration_ratio,
            scale=scale,
            gain=self._hold_potential_gain,
            transform_pnl=self._hold_potential_transform_pnl,
            transform_duration=self._hold_potential_transform_duration,
            risk_reward_ratio=self.rr,
        )

    def _compute_exit_additive(
        self,
        pnl: float,
        pnl_target: float,
        duration_ratio: float,
        scale: float,
    ) -> float:
        """Compute exit additive reward for position exit transitions.

        See ``_compute_pbrs_components`` for PBRS documentation.
        """
        return self._compute_pnl_duration_signal(
            enabled=self._exit_additive_enabled,
            require_position=False,
            position=Positions.Neutral,
            pnl=pnl,
            pnl_target=pnl_target,
            duration_ratio=duration_ratio,
            scale=scale,
            gain=self._exit_additive_gain,
            transform_pnl=self._exit_additive_transform_pnl,
            transform_duration=self._exit_additive_transform_duration,
        )

    def _compute_entry_additive(
        self,
        pnl: float,
        pnl_target: float,
        duration_ratio: float,
        scale: float,
    ) -> float:
        """Compute entry additive reward for position entry transitions.

        See ``_compute_pbrs_components`` for PBRS documentation.
        """
        return self._compute_pnl_duration_signal(
            enabled=self._entry_additive_enabled,
            require_position=False,
            position=Positions.Neutral,
            pnl=pnl,
            pnl_target=pnl_target,
            duration_ratio=duration_ratio,
            scale=scale,
            gain=self._entry_additive_gain,
            transform_pnl=self._entry_additive_transform_pnl,
            transform_duration=self._entry_additive_transform_duration,
        )

    def _potential_transform(self, name: TransformFunction, x: float) -> float:
        """Apply bounded transform function for potential and additive computations.

        Provides numerical stability by mapping unbounded inputs to bounded outputs
        using various smooth activation functions. Used in both PBRS potentials
        and additive reward calculations.

        Parameters
        ----------
        name : str
            Transform function name: one of ReforceXY._TRANSFORM_FUNCTIONS
        x : float
            Input value to transform

        Returns
        -------
        float
            Bounded output in [-1, 1]
        """
        if name == ReforceXY._TRANSFORM_FUNCTIONS[0]:  # "tanh"
            return math.tanh(x)

        if name == ReforceXY._TRANSFORM_FUNCTIONS[1]:  # "softsign"
            ax = abs(x)
            return x / (1.0 + ax)

        if name == ReforceXY._TRANSFORM_FUNCTIONS[2]:  # "arctan"
            return (2.0 / math.pi) * math.atan(x)

        if name == ReforceXY._TRANSFORM_FUNCTIONS[3]:  # "sigmoid"
            try:
                if x >= 0:
                    exp_neg_x = math.exp(-x)
                    sigma_x = 1.0 / (1.0 + exp_neg_x)
                else:
                    exp_x = math.exp(x)
                    sigma_x = exp_x / (exp_x + 1.0)
                return 2.0 * sigma_x - 1.0
            except OverflowError:
                return 1.0 if x > 0 else -1.0

        if name == ReforceXY._TRANSFORM_FUNCTIONS[4]:  # "softsign_sqrt"
            return x / math.hypot(1.0, x)

        if name == ReforceXY._TRANSFORM_FUNCTIONS[5]:  # "clip"
            return min(max(-1.0, x), 1.0)

        logger.warning(
            "PBRS [%s]: potential_transform=%r invalid; defaulting to %r. Valid: %s",
            self.id,
            name,
            ReforceXY._TRANSFORM_FUNCTIONS[0],
            ", ".join(ReforceXY._TRANSFORM_FUNCTIONS),
        )
        return math.tanh(x)

    def _clamped_exit_potential_decay(self) -> float:
        """Clamp the configured exit-potential decay to [0, 1], defaulting to 0."""
        decay = self._exit_potential_decay
        if not np.isfinite(decay) or decay < 0.0:
            return 0.0
        return min(decay, 1.0)

    def _compute_exit_potential(self, prev_potential: float, gamma: float) -> float:
        """Compute next potential Φ(s') for exit transitions based on exit potential mode.

        See ``_compute_pbrs_components`` for PBRS documentation.
        """
        mode = self._exit_potential_mode
        # "canonical" or "non_canonical"
        if mode == ReforceXY._EXIT_POTENTIAL_MODES[0] or mode == ReforceXY._EXIT_POTENTIAL_MODES[1]:
            return 0.0
        # "progressive_release"
        if mode == ReforceXY._EXIT_POTENTIAL_MODES[2]:
            next_potential = prev_potential * (1.0 - self._clamped_exit_potential_decay())
        # "spike_cancel"
        elif mode == ReforceXY._EXIT_POTENTIAL_MODES[3]:
            if gamma <= 0.0 or not np.isfinite(gamma):
                next_potential = prev_potential
            else:
                next_potential = prev_potential / gamma
        # "retain_previous"
        elif mode == ReforceXY._EXIT_POTENTIAL_MODES[4]:
            next_potential = prev_potential
        else:
            next_potential = 0.0
        if not np.isfinite(next_potential):
            next_potential = 0.0
        return next_potential

    def is_pbrs_invariant_mode(self) -> bool:
        """Conservatively identify zero-at-exit PBRS without effective additives.

        Policy invariance additionally assumes an observable state potential,
        the learner's discount, and zero boundary potentials. This configuration
        diagnostic does not guarantee equivalence of policies fitted by SB3.
        Residual exit modes can retain history-dependent potential while neutral.
        """
        return (
            self._exit_potential_mode == ReforceXY._EXIT_POTENTIAL_MODES[0]
            or self._exit_potential_mode == ReforceXY._EXIT_POTENTIAL_MODES[1]
        ) and not (self._entry_additive_enabled or self._exit_additive_enabled)

    @staticmethod
    def is_unsupported_pbrs_config(hold_potential_enabled: bool, add_state_info: bool) -> bool:
        """Return True if PBRS potential relies on hidden state.

        Case: hold_potential enabled while auxiliary state info (pnl, trade_duration) is excluded
        from the observation space (add_state_info=False). In that situation, Φ(s) uses hidden
        variables and PBRS becomes informative, voiding the strict policy invariance guarantee.
        """
        return hold_potential_enabled and not add_state_info

    @staticmethod
    def _classify_transition(
        previous_position: Positions, next_position: Positions
    ) -> tuple[bool, bool, bool]:
        """Classify a transition as entry, exit, hold, or neutral self-loop."""
        is_entry = previous_position == Positions.Neutral and next_position in (
            Positions.Long,
            Positions.Short,
        )
        is_exit = (
            previous_position in (Positions.Long, Positions.Short)
            and next_position == Positions.Neutral
        )
        is_hold = previous_position in (
            Positions.Long,
            Positions.Short,
        ) and next_position in (Positions.Long, Positions.Short)
        return is_entry, is_exit, is_hold

    def _reset_pbrs_state(self, prev_potential: float) -> tuple[float, float, float]:
        logger.debug(
            "PBRS [%s]: all PBRS features disabled, returning zeros", self.id, stacklevel=2
        )
        self._last_prev_potential = float(prev_potential)
        self._last_next_potential = float(prev_potential)
        self._last_entry_additive = 0.0
        self._last_exit_additive = 0.0
        self._last_reward_shaping = 0.0
        return 0.0, 0.0, 0.0

    def _compute_entry_hold_shaping(
        self,
        is_entry: bool,
        next_position: Positions,
        next_pnl: float,
        pnl_target: float,
        next_duration_ratio: float,
        hold_potential_scale: float,
        entry_pnl: float,
        entry_additive_scale: float,
        prev_potential: float,
        gamma: float,
    ) -> tuple[float, float, float]:
        """Return ``(next_potential, reward_shaping, entry_additive)`` for entry/hold."""
        if self._hold_potential_enabled:
            next_potential = self._compute_hold_potential(
                next_position,
                next_pnl,
                pnl_target,
                next_duration_ratio,
                hold_potential_scale,
            )
            reward_shaping = gamma * next_potential - prev_potential
        else:
            next_potential = 0.0
            reward_shaping = 0.0

        entry_additive = 0.0
        if is_entry and self._entry_additive_enabled and not self.is_pbrs_invariant_mode():
            entry_additive = self._compute_entry_additive(
                entry_pnl,
                pnl_target,
                0.0,
                entry_additive_scale,
            )
            self._total_entry_additive += float(entry_additive)
        return next_potential, reward_shaping, entry_additive

    def _compute_exit_shaping(
        self,
        prev_potential: float,
        gamma: float,
        current_pnl: float,
        pnl_target: float,
        trade_duration: float,
        max_trade_duration: float,
        exit_additive_scale: float,
    ) -> tuple[float, float, float]:
        """Return ``(next_potential, reward_shaping, exit_additive)`` for exits."""
        if (
            self._exit_potential_mode == ReforceXY._EXIT_POTENTIAL_MODES[0]  # "canonical"
        ) or (
            self._exit_potential_mode == ReforceXY._EXIT_POTENTIAL_MODES[1]  # "non_canonical"
        ):
            next_potential = 0.0
            reward_shaping = -prev_potential
        else:
            next_potential = self._compute_exit_potential(prev_potential, gamma)
            reward_shaping = gamma * next_potential - prev_potential

        exit_additive = 0.0
        if self._exit_additive_enabled and not self.is_pbrs_invariant_mode():
            duration_ratio = trade_duration / max(1, max_trade_duration)
            exit_additive = self._compute_exit_additive(
                current_pnl, pnl_target, duration_ratio, exit_additive_scale
            )
            self._total_exit_additive += float(exit_additive)
        return next_potential, reward_shaping, exit_additive

    def _compute_pbrs_components(
        self,
        *,
        previous_position: Positions,
        next_position: Positions,
        next_trade_duration: float,
        next_pnl: float,
        entry_pnl: float,
        trade_duration: float,
        max_trade_duration: float,
        current_pnl: float,
        pnl_target: float,
        hold_potential_scale: float,
        entry_additive_scale: float,
        exit_additive_scale: float,
    ) -> tuple[float, float, float]:
        """Compute PBRS and optional additive components for one transition.

        ``previous_position`` and ``next_position`` identify entry, hold, exit,
        or neutral self-loop transitions. ``next_pnl`` and
        ``next_trade_duration`` describe the returned observation s', while
        ``current_pnl`` and ``trade_duration`` describe s at the fill.
        ``entry_pnl`` is the fee-aware PnL provisioned on an entry fill.

        The shaping component is Δ = γ·Φ(s') - Φ(s). In canonical mode,
        ``step()`` enforces a zero terminal potential. Therefore an observed
        trajectory satisfies Σ γ^t·Δ_t = -Φ(s_0) + γ^T·Φ(s_T), which is zero
        only when both boundary potentials are zero. Entry and exit additives
        are returned separately and are not PBRS terms.

        Returns
        -------
        tuple[float, float, float]
            ``(reward_shaping, entry_additive, exit_additive)``.
        """

        prev_potential = float(self._last_potential)
        if not self._hold_potential_enabled and not (
            self._entry_additive_enabled or self._exit_additive_enabled
        ):
            return self._reset_pbrs_state(prev_potential)

        if max_trade_duration <= 0:
            next_duration_ratio = 0.0
        else:
            next_duration_ratio = next_trade_duration / max_trade_duration

        is_entry, is_exit, is_hold = MyRLEnv._classify_transition(previous_position, next_position)

        gamma = self._potential_gamma

        if is_entry or is_hold:
            next_potential, reward_shaping, entry_additive = self._compute_entry_hold_shaping(
                is_entry,
                next_position,
                next_pnl,
                pnl_target,
                next_duration_ratio,
                hold_potential_scale,
                entry_pnl,
                entry_additive_scale,
                prev_potential,
                gamma,
            )
            exit_additive = 0.0
        elif is_exit:
            next_potential, reward_shaping, exit_additive = self._compute_exit_shaping(
                prev_potential,
                gamma,
                current_pnl,
                pnl_target,
                trade_duration,
                max_trade_duration,
                exit_additive_scale,
            )
            entry_additive = 0.0
        else:
            # Neutral self-loop
            next_potential = prev_potential
            reward_shaping = gamma * next_potential - prev_potential
            entry_additive = 0.0
            exit_additive = 0.0

        self._last_potential = float(next_potential)
        self._last_prev_potential = float(prev_potential)
        self._last_next_potential = float(self._last_potential)
        self._last_entry_additive = float(entry_additive)
        self._last_exit_additive = float(exit_additive)
        self._last_reward_shaping = float(reward_shaping)
        self._total_reward_shaping += float(reward_shaping)

        return float(reward_shaping), float(entry_additive), float(exit_additive)

    def _set_observation_space(self) -> None:
        """
        Set the observation space
        """
        signal_features = self.signal_features.shape[1]
        if self.add_state_info:
            # STATE_INFO
            self.state_features = ["pnl", "position", "trade_duration"]
            self.total_features = signal_features + len(self.state_features)
        else:
            self.state_features = []
            self.total_features = signal_features

        self.shape = (self.window_size, self.total_features)
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=self.shape, dtype=np.float32)

    def _is_valid(self, action: int) -> bool:
        return ReforceXY.get_action_masks(self.can_short, self._position)[action]

    def reset_env(
        self,
        df: DataFrame,
        prices: DataFrame,
        window_size: int,
        reward_kwargs: dict[str, Any],
        starting_point=True,
    ) -> None:
        """
        Resets the environment when the agent fails
        """
        super().reset_env(df, prices, window_size, reward_kwargs, starting_point)
        self._set_observation_space()

    def reset(self, seed=None, **kwargs) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """
        Reset is called at the beginning of every episode
        """
        observation, history = super().reset(seed, **kwargs)
        self._last_closed_trade_tick: int = 0
        self._max_unrealized_profit = -np.inf
        self._min_unrealized_profit = np.inf
        self._last_potential = 0.0
        self._last_prev_potential = 0.0
        self._last_next_potential = 0.0
        self._last_reward_shaping = 0.0
        self._total_reward_shaping = 0.0
        self._last_entry_additive = 0.0
        self._total_entry_additive = 0.0
        self._last_exit_additive = 0.0
        self._total_exit_additive = 0.0
        self._last_invalid_penalty = 0.0
        self._last_idle_penalty = 0.0
        self._last_hold_penalty = 0.0
        self._last_exit_reward = 0.0
        return observation, history

    def _exit_attenuation_sqrt(self, dr: float, params: Mapping[str, Any]) -> float:
        """Time attenuation for the "sqrt" mode: 1 / sqrt(1 + duration_ratio)."""
        return 1.0 / math.sqrt(1.0 + dr)

    def _exit_attenuation_linear(self, dr: float, params: Mapping[str, Any]) -> float:
        """Time attenuation for the "linear" mode: 1 / (1 + slope * duration_ratio)."""
        slope = float(params.get("exit_linear_slope", ReforceXY.DEFAULT_EXIT_LINEAR_SLOPE))
        if slope < 0.0:
            logger.warning(
                "PBRS [%s]: exit_linear_slope=%.2f invalid; defaulting to 1.0",
                self.id,
                slope,
            )
            slope = 1.0
        return 1.0 / (1.0 + slope * dr)

    def _exit_attenuation_power(self, dr: float, params: Mapping[str, Any]) -> float:
        """Time attenuation for the "power" mode: (1 + duration_ratio) raised to -alpha."""
        tau = params.get("exit_power_tau")
        if isinstance(tau, (int, float, np.integer, np.floating)):
            tau = float(tau)
            alpha = -math.log(tau) / ReforceXY._LOG_2 if 0.0 < tau <= 1.0 else 1.0
        else:
            alpha = 1.0
        return math.pow(1.0 + dr, -alpha)

    def _exit_attenuation_half_life(self, dr: float, params: Mapping[str, Any]) -> float:
        """Time attenuation for the "half_life" mode: 2 raised to -duration_ratio / half_life."""
        hl = float(params.get("exit_half_life", ReforceXY.DEFAULT_EXIT_HALF_LIFE))
        if np.isclose(hl, 0.0) or hl < 0.0:
            return 1.0
        return math.pow(2.0, -dr / hl)

    def _compute_time_attenuation_coefficient(
        self,
        duration_ratio: float,
        model_reward_parameters: Mapping[str, Any],
    ) -> float:
        """
        Calculate time-based attenuation coefficient using configurable strategy
        (sqrt/linear/power/half_life). Optionally apply plateau grace period.
        """
        if duration_ratio < 0.0:
            duration_ratio = 0.0

        exit_attenuation_mode = str(
            model_reward_parameters.get(
                "exit_attenuation_mode", ReforceXY._EXIT_ATTENUATION_MODES[1]
            )  # "linear"
        )
        exit_plateau = bool(
            model_reward_parameters.get("exit_plateau", ReforceXY.DEFAULT_EXIT_PLATEAU)
        )
        exit_plateau_grace = float(
            model_reward_parameters.get("exit_plateau_grace", ReforceXY.DEFAULT_EXIT_PLATEAU_GRACE)
        )
        if exit_plateau_grace < 0.0:
            logger.warning(
                "PBRS [%s]: exit_plateau_grace=%.2f invalid; defaulting to 0.0",
                self.id,
                exit_plateau_grace,
            )
            exit_plateau_grace = 0.0

        strategies: dict[str, Callable[[float, Mapping[str, Any]], float]] = {
            ReforceXY._EXIT_ATTENUATION_MODES[0]: self._exit_attenuation_sqrt,
            ReforceXY._EXIT_ATTENUATION_MODES[1]: self._exit_attenuation_linear,
            ReforceXY._EXIT_ATTENUATION_MODES[2]: self._exit_attenuation_power,
            ReforceXY._EXIT_ATTENUATION_MODES[3]: self._exit_attenuation_half_life,
        }

        if exit_plateau:
            if duration_ratio <= exit_plateau_grace:
                effective_dr = 0.0
            else:
                effective_dr = duration_ratio - exit_plateau_grace
        else:
            effective_dr = duration_ratio

        strategy_fn = strategies.get(exit_attenuation_mode)
        if strategy_fn is None:
            logger.warning(
                "PBRS [%s]: exit_attenuation_mode=%r invalid; defaulting to %r. Valid: %s",
                self.id,
                exit_attenuation_mode,
                ReforceXY._EXIT_ATTENUATION_MODES[1],  # "linear"
                ", ".join(ReforceXY._EXIT_ATTENUATION_MODES),
            )
            strategy_fn = self._exit_attenuation_linear

        try:
            time_attenuation_coefficient = strategy_fn(effective_dr, model_reward_parameters)
        except Exception as e:
            logger.warning(
                "PBRS [%s]: exit_attenuation_mode=%r failed (%r); defaulting to %r (effective_dr=%.5f)",
                self.id,
                exit_attenuation_mode,
                e,
                ReforceXY._EXIT_ATTENUATION_MODES[1],  # "linear"
                effective_dr,
                exc_info=True,
            )
            time_attenuation_coefficient = self._exit_attenuation_linear(
                effective_dr, model_reward_parameters
            )

        return time_attenuation_coefficient

    def _get_exit_factor(
        self,
        base_factor: float,
        pnl: float,
        duration_ratio: float,
        model_reward_parameters: Mapping[str, Any],
    ) -> float:
        """
        Compute exit factor: base_factor · time_attenuation_coefficient · pnl_target_coefficient · efficiency_coefficient.
        """
        if not (np.isfinite(base_factor) and np.isfinite(pnl) and np.isfinite(duration_ratio)):
            return 0.0

        time_attenuation_coefficient = self._compute_time_attenuation_coefficient(
            duration_ratio,
            model_reward_parameters,
        )
        pnl_target_coefficient = self._compute_pnl_target_coefficient(
            pnl, self._pnl_target, model_reward_parameters
        )
        efficiency_coefficient = self._compute_efficiency_coefficient(pnl, model_reward_parameters)

        exit_factor = (
            base_factor
            * time_attenuation_coefficient
            * pnl_target_coefficient
            * efficiency_coefficient
        )

        check_invariants = model_reward_parameters.get(
            "check_invariants", ReforceXY.DEFAULT_CHECK_INVARIANTS
        )
        check_invariants = check_invariants if isinstance(check_invariants, bool) else True
        if check_invariants:
            if not np.isfinite(exit_factor):
                logger.warning(
                    "PBRS [%s]: exit_factor=%.5f non-finite; defaulting to 0.0",
                    self.id,
                    exit_factor,
                )
                return 0.0
            if efficiency_coefficient < 0.0:
                logger.warning(
                    "PBRS [%s]: efficiency_coefficient=%.5f negative",
                    self.id,
                    efficiency_coefficient,
                )
            if exit_factor < 0.0 and pnl >= 0.0:
                logger.warning(
                    "PBRS [%s]: exit_factor=%.5f negative with pnl=%.5f positive; defaulting to 0.0",
                    self.id,
                    exit_factor,
                    pnl,
                )
                exit_factor = 0.0
            exit_factor_threshold = float(
                model_reward_parameters.get(
                    "exit_factor_threshold", ReforceXY.DEFAULT_EXIT_FACTOR_THRESHOLD
                )
            )
            if exit_factor_threshold > 0 and abs(exit_factor) > exit_factor_threshold:
                logger.warning(
                    "PBRS [%s]: |exit_factor|=%.5f exceeds exit_factor_threshold=%.5f",
                    self.id,
                    abs(exit_factor),
                    exit_factor_threshold,
                )

        return exit_factor

    def _compute_pnl_target_coefficient(
        self, pnl: float, pnl_target: float, model_reward_parameters: Mapping[str, Any]
    ) -> float:
        """
        Compute PnL amplification: [1, 1 + win_reward_factor] for gains,
        and [1, 1 + win_reward_factor * rr] for losses with nonnegative tunables.
        """
        pnl_target_coefficient = 1.0

        if pnl_target > 0.0:
            pnl_amplification_sensitivity = float(
                model_reward_parameters.get(
                    "pnl_amplification_sensitivity",
                    ReforceXY.DEFAULT_PNL_AMPLIFICATION_SENSITIVITY,
                )
            )
            pnl_ratio = pnl / pnl_target
            win_reward_factor = float(
                model_reward_parameters.get(
                    "win_reward_factor", ReforceXY.DEFAULT_WIN_REWARD_FACTOR
                )
            )

            if pnl_ratio > 1.0:
                gain_coefficient = math.tanh(pnl_amplification_sensitivity * (pnl_ratio - 1.0))
                pnl_target_coefficient = 1.0 + win_reward_factor * gain_coefficient
            else:
                loss_threshold = pnl_target / self.rr
                if pnl < -loss_threshold:
                    loss_ratio = (-pnl) / loss_threshold
                    loss_coefficient = math.tanh(pnl_amplification_sensitivity * (loss_ratio - 1.0))
                    loss_penalty_factor = win_reward_factor * self.rr
                    pnl_target_coefficient = 1.0 + loss_penalty_factor * loss_coefficient

        return pnl_target_coefficient

    def _compute_efficiency_coefficient(
        self, pnl: float, model_reward_parameters: Mapping[str, Any]
    ) -> float:
        """
        Compute exit efficiency coefficient (typically 0.5-1.5) based on exit timing quality.

        The coefficient is clamped to be nonnegative so an aggressive weight or
        center can never flip the sign of a losing exit's penalty.
        """
        efficiency_weight = float(
            model_reward_parameters.get("efficiency_weight", ReforceXY.DEFAULT_EFFICIENCY_WEIGHT)
        )
        efficiency_center = float(
            model_reward_parameters.get("efficiency_center", ReforceXY.DEFAULT_EFFICIENCY_CENTER)
        )

        efficiency_coefficient = 1.0
        if efficiency_weight != 0.0 and not np.isclose(pnl, 0.0):  # NOSONAR(S1244) exact zero guard
            max_pnl = max(self.get_max_unrealized_profit(), pnl)
            min_pnl = min(self.get_min_unrealized_profit(), pnl)
            range_pnl = max_pnl - min_pnl
            # Guard against division explosion when max_pnl ≈ min_pnl
            min_meaningful_range = max(
                ReforceXY.DEFAULT_EFFICIENCY_MIN_RANGE_EPSILON,
                ReforceXY.DEFAULT_EFFICIENCY_MIN_RANGE_FRACTION * self._pnl_target,
            )
            if np.isfinite(range_pnl) and range_pnl >= min_meaningful_range:
                efficiency_ratio = (pnl - min_pnl) / range_pnl
                if pnl > 0.0:
                    efficiency_coefficient = 1.0 + efficiency_weight * (
                        efficiency_ratio - efficiency_center
                    )
                elif pnl < 0.0:
                    efficiency_coefficient = 1.0 + efficiency_weight * (
                        efficiency_center - efficiency_ratio
                    )
        if efficiency_coefficient < 0.0:
            logger.warning(
                "PBRS [%s]: efficiency_coefficient=%.5f < 0; clamping to 0",
                self.id,
                efficiency_coefficient,
            )
            efficiency_coefficient = 0.0

        return efficiency_coefficient

    def calculate_reward(self, action: int) -> float:
        """Compute base reward at the current action's execution price.

        Shaping is applied by step after execution and advancement, when the
        actual next observation's position, duration and PnL are available.
        """
        model_reward_parameters = self.rl_config.get("model_reward_parameters", {})
        base_reward: float | None = None

        self._last_invalid_penalty = 0.0
        self._last_idle_penalty = 0.0
        self._last_hold_penalty = 0.0
        self._last_exit_reward = 0.0

        # 1. Invalid action
        if not self.action_masking and not self._is_valid(action):
            self.tensorboard_log("invalid", category="actions")
            self._last_invalid_penalty = float(
                model_reward_parameters.get("invalid_action", ReforceXY.DEFAULT_INVALID_ACTION)
            )

        max_trade_duration = max(1, self.max_trade_duration_candles)
        trade_duration = self.get_trade_duration()
        duration_ratio = trade_duration / max_trade_duration
        base_factor = float(
            model_reward_parameters.get("base_factor", ReforceXY.DEFAULT_BASE_FACTOR)
        )
        idle_factor = base_factor * (self.profit_aim / self.rr)
        hold_factor = idle_factor
        unchanged_position = not self.is_tradesignal(action)

        # 2. Idle penalty
        if unchanged_position and self._position == Positions.Neutral:
            max_idle_duration = max(1, self.max_idle_duration_candles)
            idle_penalty_ratio = float(
                model_reward_parameters.get(
                    "idle_penalty_ratio", ReforceXY.DEFAULT_IDLE_PENALTY_RATIO
                )
            )
            idle_penalty_power = float(
                model_reward_parameters.get(
                    "idle_penalty_power", ReforceXY.DEFAULT_IDLE_PENALTY_POWER
                )
            )
            idle_duration = self.get_idle_duration()
            idle_duration_ratio = idle_duration / max(1, max_idle_duration)
            base_reward = (
                -idle_factor * idle_penalty_ratio * idle_duration_ratio**idle_penalty_power
            )
            self._last_idle_penalty = float(base_reward)

        # 3. Hold overtime penalty
        if (
            base_reward is None
            and self._position in (Positions.Short, Positions.Long)
            and unchanged_position
        ):
            hold_penalty_ratio = float(
                model_reward_parameters.get(
                    "hold_penalty_ratio", ReforceXY.DEFAULT_HOLD_PENALTY_RATIO
                )
            )
            hold_penalty_power = float(
                model_reward_parameters.get(
                    "hold_penalty_power", ReforceXY.DEFAULT_HOLD_PENALTY_POWER
                )
            )
            if duration_ratio < 1.0:
                base_reward = 0.0
            else:
                base_reward = (
                    -hold_factor * hold_penalty_ratio * (duration_ratio - 1.0) ** hold_penalty_power
                )
                self._last_hold_penalty = float(base_reward)

        # 4. Exit rewards
        pnl: float = self.get_unrealized_profit()
        if (
            base_reward is None
            and action == Actions.Long_exit.value
            and self._position == Positions.Long
        ):
            base_reward = pnl * self._get_exit_factor(
                base_factor, pnl, duration_ratio, model_reward_parameters
            )
            self._last_exit_reward = float(base_reward)
        if (
            base_reward is None
            and action == Actions.Short_exit.value
            and self._position == Positions.Short
        ):
            base_reward = pnl * self._get_exit_factor(
                base_factor, pnl, duration_ratio, model_reward_parameters
            )
            self._last_exit_reward = float(base_reward)

        # 5. Default
        if base_reward is None:
            base_reward = 0.0

        return base_reward + self._last_invalid_penalty

    def _get_observation(self) -> NDArray[np.float32]:
        start_idx = max(0, self._current_tick - self.window_size)
        end_idx = min(self._current_tick, len(self.signal_features))
        features_window = self.signal_features.iloc[start_idx:end_idx]
        features_window_array = features_window.to_numpy(dtype=np.float32, copy=False)
        if features_window_array.shape[0] < self.window_size:
            pad_size = self.window_size - features_window_array.shape[0]
            pad_array = np.zeros((pad_size, features_window_array.shape[1]), dtype=np.float32)
            features_window_array = np.concatenate([pad_array, features_window_array], axis=0)
        if self.add_state_info:
            observations = np.concatenate(
                [
                    features_window_array,
                    np.tile(
                        np.array(
                            [
                                float(self.get_unrealized_profit()),
                                float(self._position.value),
                                float(self.get_trade_duration()),
                            ],
                            dtype=np.float32,
                        ),
                        (self.window_size, 1),
                    ),
                ],
                axis=1,
            )
        else:
            observations = features_window_array

        return np.ascontiguousarray(observations)

    def _get_position(self, action: int) -> Positions:
        return {
            Actions.Long_enter.value: Positions.Long,
            Actions.Short_enter.value: Positions.Short,
        }[action]

    def _enter_trade(self, action: int) -> None:
        self._position = self._get_position(action)
        self._last_trade_tick = self._current_tick
        self._max_unrealized_profit = -np.inf
        self._min_unrealized_profit = np.inf

    def _exit_trade(self) -> None:
        self._update_total_profit()
        self._position = Positions.Neutral
        self._last_trade_tick = None
        self._last_closed_trade_tick = self._current_tick
        self._max_unrealized_profit = -np.inf
        self._min_unrealized_profit = np.inf

    def execute_trade(self, action: int) -> str | None:
        """
        Execute trade based on the given action
        """
        if not self.is_tradesignal(action):
            return None

        # Enter trade based on action
        if action in (Actions.Long_enter.value, Actions.Short_enter.value):
            self._enter_trade(action)
            return f"{self._position.name}_enter"

        # Exit trade based on action
        if action in (Actions.Long_exit.value, Actions.Short_exit.value):
            closed_position = self._position
            self._exit_trade()
            return f"{closed_position.name}_exit"

        return None

    def _apply_terminal_pbrs_correction(self, reward: float) -> float:
        if not (
            self._hold_potential_enabled
            or self._entry_additive_enabled
            or self._exit_additive_enabled
        ):
            self._last_potential = 0.0
            self._last_next_potential = 0.0
            self._last_reward_shaping = 0.0
            return reward

        prev_potential = self._last_prev_potential
        computed_reward_shaping = self._last_reward_shaping
        terminal_reward_shaping = -prev_potential
        reward_shaping_delta = terminal_reward_shaping - computed_reward_shaping
        self._last_potential = 0.0
        self._last_next_potential = 0.0
        self._last_reward_shaping = terminal_reward_shaping
        self._total_reward_shaping += reward_shaping_delta
        return reward + reward_shaping_delta

    def step(self, action: int) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        """
        Take a step in the environment based on the provided action
        """
        previous_equity = self._get_portfolio_equity(self.get_unrealized_profit())
        previous_position = self._position
        pre_trade_duration = self.get_trade_duration()
        pre_pnl = self.get_unrealized_profit()
        execution_tick = self._current_tick
        exit_pnl = None
        reward = self.calculate_reward(action)
        selection_reward = reward
        trade_type = self.execute_trade(action)
        entry_pnl = self.get_unrealized_profit() if previous_position == Positions.Neutral else 0.0
        if trade_type is not None and self._position in (Positions.Long, Positions.Short):
            self._update_max_unrealized_profit(entry_pnl)
            self._update_min_unrealized_profit(entry_pnl)
        if trade_type is not None:
            self.append_trade_history(
                trade_type, self.current_price(), pre_pnl, execution_tick=execution_tick
            )
            if self._position == Positions.Neutral:
                exit_pnl = pre_pnl
        elif action != Actions.Neutral.value:
            try:
                action_name = Actions(action).name
            except ValueError:
                action_name = "unknown"
            logger.warning(
                "Env [%s]: invalid action=%s (%d) in position=%s at tick=%d",
                self.id,
                action_name,
                action,
                self._position.name,
                self._current_tick,
            )
        self._current_tick += 1
        self._update_unrealized_total_profit()
        base_factor = float(
            self.rl_config.get("model_reward_parameters", {}).get(
                "base_factor", ReforceXY.DEFAULT_BASE_FACTOR
            )
        )
        shaping, entry_additive, exit_additive = self._compute_pbrs_components(
            previous_position=previous_position,
            next_position=self._position,
            next_trade_duration=self.get_trade_duration(),
            next_pnl=self.get_unrealized_profit(),
            entry_pnl=entry_pnl,
            trade_duration=pre_trade_duration,
            max_trade_duration=max(1, self.max_trade_duration_candles),
            current_pnl=pre_pnl,
            pnl_target=self._pnl_target,
            hold_potential_scale=self._hold_potential_ratio * base_factor,
            entry_additive_scale=self._entry_additive_ratio * base_factor,
            exit_additive_scale=self._exit_additive_ratio * base_factor,
        )
        reward += shaping + entry_additive + exit_additive
        selection_reward += entry_additive + exit_additive
        terminated = self.is_terminated()
        terminal_liquidation = terminated and self._position in (Positions.Long, Positions.Short)
        if terminal_liquidation:
            terminal_pnl = self.get_unrealized_profit()
            terminal_duration_ratio = self.get_trade_duration() / max(
                1, self.max_trade_duration_candles
            )
            self._update_max_unrealized_profit(terminal_pnl)
            self._update_min_unrealized_profit(terminal_pnl)
            liquidation_reward = terminal_pnl * self._get_exit_factor(
                base_factor,
                terminal_pnl,
                terminal_duration_ratio,
                self.rl_config.get("model_reward_parameters", {}),
            )
            reward += liquidation_reward
            selection_reward += liquidation_reward
            self._last_exit_reward += liquidation_reward
            if self._exit_additive_enabled and not self.is_pbrs_invariant_mode():
                liquidation_additive = self._compute_exit_additive(
                    terminal_pnl,
                    self._pnl_target,
                    terminal_duration_ratio,
                    self._exit_additive_ratio * base_factor,
                )
                reward += liquidation_additive
                selection_reward += liquidation_additive
                self._last_exit_additive += liquidation_additive
                self._total_exit_additive += liquidation_additive
            exit_pnl = terminal_pnl
            closed_position = self._position
            self._exit_trade()
            self.append_trade_history(
                f"{closed_position.name}_exit",
                self.current_price(),
                terminal_pnl,
                execution_tick=self._current_tick,
            )
        if terminated:
            reward = self._apply_terminal_pbrs_correction(reward)
            self._last_potential = 0.0
        self._position_history.append(self._position)
        self.total_reward += reward
        pnl = self.get_unrealized_profit()
        self._update_portfolio_log_returns(previous_equity, self._get_portfolio_equity(pnl))
        self._update_max_unrealized_profit(pnl)
        self._update_min_unrealized_profit(pnl)
        delta_pnl = pnl - pre_pnl
        max_idle_duration = max(1, self.max_idle_duration_candles)
        idle_duration = self.get_idle_duration()
        trade_duration = self.get_trade_duration()
        info = {
            "tick": self._current_tick,
            "execution_tick": execution_tick,
            "terminal_liquidation": bool(terminal_liquidation),
            "exit_pnl": exit_pnl,
            "position": float(self._position.value),
            "action": action,
            "pre_pnl": round(pre_pnl, 5),
            "pnl": round(pnl, 5),
            "delta_pnl": round(delta_pnl, 5),
            "max_pnl": round(self.get_max_unrealized_profit(), 5),
            "min_pnl": round(self.get_min_unrealized_profit(), 5),
            "most_recent_return": round(self.get_most_recent_return(), 5),
            "most_recent_profit": round(self.get_most_recent_profit(), 5),
            "total_profit": round(self._total_profit, 5),
            "prev_potential": self._last_prev_potential,
            "next_potential": self._last_next_potential,
            "reward_entry_additive": round(self._last_entry_additive, 5),
            "reward_exit_additive": round(self._last_exit_additive, 5),
            "reward_shaping": self._last_reward_shaping,
            "total_reward_shaping": round(self._total_reward_shaping, 5),
            "reward_invalid": round(self._last_invalid_penalty, 5),
            "reward_idle": round(self._last_idle_penalty, 5),
            "reward_hold": round(self._last_hold_penalty, 5),
            "reward_exit": round(self._last_exit_reward, 5),
            "reward": round(reward, 5),
            "reward_selection": selection_reward,
            "total_reward": round(self.total_reward, 5),
            "pbrs_invariant": self.is_pbrs_invariant_mode(),
            "idle_duration": idle_duration,
            "idle_ratio": (idle_duration / max_idle_duration),
            "trade_duration": trade_duration,
            "duration_ratio": (trade_duration / max(1, self.max_trade_duration_candles)),
            "trade_count": len(self.trade_history) // 2,
        }
        self._update_history(info)
        return (
            self._get_observation(),
            reward,
            terminated,
            self.is_truncated(),
            info,
        )

    def append_trade_history(
        self, trade_type: str, price: float, profit: float, *, execution_tick: int
    ) -> None:
        self.trade_history.append(
            {
                "tick": execution_tick,
                "type": trade_type.lower(),
                "price": price,
                "profit": profit,
            }
        )

    def is_terminated(self) -> bool:
        return bool(
            self._current_tick == self._end_tick
            or self._total_profit < self.max_drawdown
            or self._total_unrealized_profit < self.max_drawdown
        )

    def is_truncated(self) -> bool:
        return False

    def is_tradesignal(self, action: int) -> bool:
        """
        Determine if the action is a valid entry or exit
        """
        position = self._position

        action_rules = {
            Actions.Long_enter.value: (Positions.Neutral, False),
            Actions.Short_enter.value: (Positions.Neutral, True),
            Actions.Long_exit.value: (Positions.Long, False),
            Actions.Short_exit.value: (Positions.Short, True),
        }

        if action not in action_rules:
            return False

        required_position, requires_short = action_rules[action]
        return position == required_position and (not requires_short or self.can_short)

    def action_masks(self) -> NDArray[np.bool_]:
        return ReforceXY.get_action_masks(self.can_short, self._position)

    def get_feature_value(
        self,
        name: str,
        period: int = 0,
        shift: int = 0,
        pair: str = "",
        timeframe: str = "",
        raw: bool = True,
    ) -> float:
        """
        Get feature value
        """
        feature_parts = [name]
        if period:
            feature_parts.append(f"_{period}")
        if shift:
            feature_parts.append(f"_shift-{shift}")
        if pair:
            feature_parts.append(f"_{pair.replace(':', '')}")
        if timeframe:
            feature_parts.append(f"_{timeframe}")
        feature_col = "".join(feature_parts)

        if not raw:
            return self.signal_features[feature_col].iloc[self._current_tick]
        return self.raw_features[feature_col].iloc[self._current_tick]

    def get_idle_duration(self) -> int:
        if self._position != Positions.Neutral:
            return 0
        if not self._last_closed_trade_tick:
            return self._current_tick - self._start_tick
        return self._current_tick - self._last_closed_trade_tick

    def get_max_unrealized_profit(self) -> float:
        """
        Get the maximum unrealized profit if the agent is in a trade
        """
        if self._last_trade_tick is None:
            return 0.0
        if self._position == Positions.Neutral:
            return 0.0
        if not np.isfinite(self._max_unrealized_profit):
            return self.get_unrealized_profit()
        return self._max_unrealized_profit

    def _update_max_unrealized_profit(self, pnl: float) -> None:
        if (
            self._position in (Positions.Long, Positions.Short)
            and pnl > self._max_unrealized_profit
        ):
            self._max_unrealized_profit = pnl

    def get_min_unrealized_profit(self) -> float:
        """
        Get the minimum unrealized profit if the agent is in a trade
        """
        if self._last_trade_tick is None:
            return 0.0
        if self._position == Positions.Neutral:
            return 0.0
        if not np.isfinite(self._min_unrealized_profit):
            return self.get_unrealized_profit()
        return self._min_unrealized_profit

    def _update_min_unrealized_profit(self, pnl: float) -> None:
        if (
            self._position in (Positions.Long, Positions.Short)
            and pnl < self._min_unrealized_profit
        ):
            self._min_unrealized_profit = pnl

    def _get_portfolio_equity(self, pnl: float) -> float:
        """Mark equity to liquidation using the upstream fee and staking conventions."""
        if self.compound_trades:
            return self._total_profit * (1.0 + pnl)
        return self._total_profit + pnl

    def get_most_recent_return(self) -> float:
        """Return the stored log equity change for the last completed transition."""
        return float(self.portfolio_log_returns[self._current_tick])

    def _update_portfolio_log_returns(self, previous_equity: float, current_equity: float) -> None:
        """Record log(E_after / E_before), provisioning round-trip fees at entry.

        Equity includes unrealized liquidation PnL while a position is open and
        realized capital after exit. This accounts for the final price move
        without charging liquidation fees twice. Non-positive or non-finite
        equity has no finite log return and is reported as NaN, not zero.
        """
        if (
            not np.isfinite(previous_equity)
            or not np.isfinite(current_equity)
            or previous_equity <= 0.0
            or current_equity <= 0.0
        ):
            value = np.nan
            logger.warning(
                "Env [%s]: undefined portfolio log return at tick=%d: equity %s -> %s",
                self.id,
                self._current_tick,
                previous_equity,
                current_equity,
            )
        else:
            value = math.log(current_equity) - math.log(previous_equity)
        self.portfolio_log_returns[self._current_tick] = value

    def get_most_recent_profit(self) -> float:
        """Return the simple equity change corresponding to the stored log return."""
        return float(np.expm1(self.get_most_recent_return()))

    def get_env_history(self) -> DataFrame:
        """Return one metrics row per transition, joined only with price data.

        Trade events remain normalized in ``trade_history``. It contains one
        row per economic event, and ordered events may share an execution tick.
        """
        if not self.history:
            logger.warning("Env [%s]: history is empty", self.id)
            return DataFrame()

        _history_df = DataFrame(self.history)
        if "tick" not in _history_df.columns:
            logger.warning("Env [%s]: 'tick' column missing from history", self.id)
            return DataFrame()

        try:
            history = merge(
                _history_df,
                self.prices.reset_index(drop=True),
                left_on="tick",
                right_index=True,
                how="left",
                validate="many_to_one",
                sort=False,
            )
        except Exception as e:
            logger.warning(
                "Env [%s]: failed to merge history with prices: %r",
                self.id,
                e,
                exc_info=True,
            )
            return DataFrame()
        return history

    @staticmethod
    def _plot_trade_markers(ax, fig, trades, history_type):
        """Overlay long/short enter and exit markers on the price panel."""

        def transform_y_offset(ax, offset):
            return mtransforms.offset_copy(ax.transData, fig=fig, y=offset)

        def plot_markers(ax, xs, ys, marker, color, size, offset):
            ax.plot(
                xs,
                ys,
                marker=marker,
                color=color,
                markersize=size,
                fillstyle="full",
                transform=transform_y_offset(ax, offset),
                linestyle="none",
                zorder=3,
            )

        trade_markers_config = [
            ("long_enter", "^", "forestgreen", 5, -0.1, "Long enter"),
            ("short_enter", "v", "firebrick", 5, 0.1, "Short enter"),
            ("long_exit", ".", "cornflowerblue", 4, 0.1, "Long exit"),
            ("short_exit", ".", "thistle", 4, -0.1, "Short exit"),
        ]

        legend_scale_factor = 1.5
        markers_legend = []

        for (
            type_name,
            marker,
            color,
            size,
            offset,
            label,
        ) in trade_markers_config:
            mask = history_type == type_name
            if mask.any():
                xs = trades.loc[mask, "tick"]
                ys = trades.loc[mask, "price"]

                plot_markers(ax, xs, ys, marker, color, size, offset)

            markers_legend.append(
                Line2D(
                    [0],
                    [0],
                    marker=marker,
                    color="w",
                    markerfacecolor=color,
                    markersize=size * legend_scale_factor,
                    linestyle="none",
                    label=label,
                )
            )
        ax.legend(handles=markers_legend, loc="upper right", fontsize=8)

    @staticmethod
    def _plot_history_series(ax, ticks, history, series_name, color, label=None):
        """Plot one history series; True when a non-empty series was drawn."""
        series = history.get(series_name)
        if series is not None and len(series) > 0:
            kwargs = {"linewidth": 1, "color": color}
            if label is not None:
                kwargs["label"] = label
            ax.plot(ticks, series, **kwargs)
            return True
        return False

    def get_env_plot(self) -> plt.Figure:
        """
        Plot trades and environment data
        """
        with plt.style.context("dark_background"):
            fig, axs = plt.subplots(
                nrows=5,
                ncols=1,
                figsize=(14, 8),
                height_ratios=[5, 1, 1, 1, 1],
                sharex=True,
            )

            history = self.get_env_history()
            if len(history) == 0:
                return fig

            plot_window = self.rl_config.get("plot_window", 2000)
            if plot_window > 0 and len(history) > plot_window:
                history = history.iloc[-plot_window:]

            ticks = history.get("tick")
            history_open = history.get("open")
            if ticks is None or len(ticks) == 0 or history_open is None or len(history_open) == 0:
                return fig

            axs[0].plot(ticks, history_open, linewidth=1, color="orchid", zorder=1)

            trades = DataFrame(self.trade_history)
            if not trades.empty:
                trades = trades[
                    trades["tick"].between(history["execution_tick"].min(), ticks.max())
                ]
            history_type = trades.get("type")
            history_price = trades.get("price")
            if history_type is not None and history_price is not None:
                MyRLEnv._plot_trade_markers(axs[0], fig, trades, history_type)

            axs[1].set_ylabel("pnl")
            pnl_plotted = MyRLEnv._plot_history_series(axs[1], ticks, history, "pnl", "gray", "pnl")
            pre_pnl_plotted = MyRLEnv._plot_history_series(
                axs[1], ticks, history, "pre_pnl", "deepskyblue", "pre_pnl"
            )
            if pnl_plotted or pre_pnl_plotted:
                axs[1].legend(loc="upper left", fontsize=8)
            axs[1].axhline(y=0, label="0", alpha=0.33, color="gray")

            axs[2].set_ylabel("reward")
            MyRLEnv._plot_history_series(axs[2], ticks, history, "reward", "gray")
            axs[2].axhline(y=0, label="0", alpha=0.33)

            axs[3].set_ylabel("total_profit")
            MyRLEnv._plot_history_series(axs[3], ticks, history, "total_profit", "gray")
            axs[3].axhline(y=1, label="1", alpha=0.33)

            axs[4].set_ylabel("total_reward")
            MyRLEnv._plot_history_series(axs[4], ticks, history, "total_reward", "gray")
            axs[4].axhline(y=0, label="0", alpha=0.33)
            axs[4].set_xlabel("tick")

        _borders = ["top", "right", "bottom", "left"]
        for _ax in axs:
            for _border in _borders:
                _ax.spines[_border].set_color("#5b5e4b")

        fig.suptitle(
            f"Total Reward: {self.total_reward:.2f} ~ "
            + f"Total Profit: {self._total_profit:.2f} ~ "
            + f"Trades: {len(self.trade_history) // 2}",
        )
        fig.tight_layout()
        return fig

    def close(self) -> None:
        super().close()
        plt.close()
        gc.collect()
        if th.cuda.is_available():
            th.cuda.empty_cache()


class InfoMetricsCallback(TensorboardCallback):
    """
    Tensorboard callback
    """

    def __init__(self, *args, throttle: int = ReforceXY.DEFAULT_TENSORBOARD_THROTTLE, **kwargs):
        super().__init__(*args, **kwargs)
        self.throttle = ReforceXY.DEFAULT_TENSORBOARD_THROTTLE if throttle < 1 else throttle

    def _safe_logger_record(
        self, key: str, value: Any, exclude: tuple[str, ...] | None = None
    ) -> None:
        try:
            self.logger.record(key, value, exclude=exclude)
        except Exception as e:
            logger.warning(
                "Tensorboard [global]: logger.record failed at %r: %r",
                key,
                e,
                exc_info=True,
            )
            if exclude is None:
                exclude = ("tensorboard",)
            else:
                exclude_set = set(exclude)
                exclude_set.add("tensorboard")
                exclude_set.discard("stdout")
                exclude = tuple(exclude_set)
            try:
                self.logger.record(key, value, exclude=exclude)
            except Exception as e:
                logger.exception(
                    "Tensorboard [global]: logger.record retry failed at %r: %r",
                    key,
                    e,
                )

    def _env_frame_stack(self) -> int:
        """Read the environment frame stacking, walking down the wrapper chain."""
        n_stack = 1
        env = getattr(self, "training_env", None)
        while env is not None:
            if hasattr(env, "n_stack"):
                with suppress(Exception):
                    n_stack = int(env.n_stack)
                break
            env = getattr(env, "venv", None)
        return n_stack

    def _model_n_updates(self) -> dict[str, Any]:
        """Report the model update count when it is a finite number."""
        n_updates = _model_update_count(self.model)
        return {} if n_updates is None else {"n_updates": int(n_updates)}

    def _ppo_hparams(self) -> dict[str, Any]:
        """Collect PPO and RecurrentPPO hyperparameters for the snapshot."""
        if ReforceXY._MODEL_TYPES[0] not in self.model.__class__.__name__:  # "PPO"
            return {}
        hparam_dict: dict[str, Any] = {}
        cr = getattr(self.model, "clip_range", None)
        cr_schedule, cr_iv, cr_fv = get_schedule_type(cr)
        hparam_dict.update(
            {
                "cr_schedule": cr_schedule,
                "clip_range_iv": cr_iv,
                "clip_range_fv": cr_fv,
                "gae_lambda": float(self.model.gae_lambda),
                "n_steps": int(self.model.n_steps),
                "n_epochs": int(self.model.n_epochs),
                "ent_coef": float(self.model.ent_coef),
                "vf_coef": float(self.model.vf_coef),
                "max_grad_norm": float(self.model.max_grad_norm),
            }
        )
        if getattr(self.model, "target_kl", None) is not None:
            hparam_dict["target_kl"] = float(self.model.target_kl)
        if ReforceXY._MODEL_TYPES[1] in self.model.__class__.__name__:  # "RecurrentPPO"
            policy = getattr(self.model, "policy", None)
            if policy is not None:
                lstm_actor = getattr(policy, "lstm_actor", None)
                if lstm_actor is not None:
                    hparam_dict.update(
                        {
                            "lstm_hidden_size": int(lstm_actor.hidden_size),
                            "n_lstm_layers": int(lstm_actor.num_layers),
                        }
                    )
        return hparam_dict

    def _dqn_hparams(self) -> dict[str, Any]:
        """Collect DQN and QRDQN hyperparameters for the snapshot."""
        if ReforceXY._MODEL_TYPES[3] not in self.model.__class__.__name__:  # "DQN"
            return {}
        hparam_dict: dict[str, Any] = {
            "buffer_size": int(self.model.buffer_size),
            "gradient_steps": int(self.model.gradient_steps),
            "learning_starts": int(self.model.learning_starts),
            "target_update_interval": int(self.model.target_update_interval),
            "exploration_initial_eps": float(self.model.exploration_initial_eps),
            "exploration_final_eps": float(self.model.exploration_final_eps),
            "exploration_fraction": float(self.model.exploration_fraction),
            "exploration_rate": float(self.model.exploration_rate),
        }
        train_freq = _build_train_freq(getattr(self.model, "train_freq", None))
        if train_freq is not None:
            hparam_dict["train_freq"] = train_freq
        if ReforceXY._MODEL_TYPES[4] in self.model.__class__.__name__:  # "QRDQN"
            hparam_dict["n_quantiles"] = int(self.model.n_quantiles)
        return hparam_dict

    def _family_metrics(self) -> dict[str, float | int]:
        """Collect the PPO and DQN metric keys initialized by the snapshot."""
        metric_dict: dict[str, float | int] = {}
        if ReforceXY._MODEL_TYPES[0] in self.model.__class__.__name__:  # "PPO"
            metric_dict.update(
                {
                    "train/approx_kl": 0.0,
                    "train/entropy_loss": 0.0,
                    "train/policy_gradient_loss": 0.0,
                    "train/clip_fraction": 0.0,
                    "train/clip_range": 0.0,
                    "train/value_loss": 0.0,
                    "train/explained_variance": 0.0,
                }
            )
        if ReforceXY._MODEL_TYPES[3] in self.model.__class__.__name__:  # "DQN"
            metric_dict.update(
                {
                    "train/loss": 0.0,
                    "train/exploration_rate": 0.0,
                }
            )
        return metric_dict

    def _on_training_start(self) -> None:
        lr = getattr(self.model, "learning_rate", None)
        lr_schedule, lr_iv, lr_fv = get_schedule_type(lr)
        hparam_dict: dict[str, Any] = {
            "algorithm": self.model.__class__.__name__,
            "n_envs": int(self.model.n_envs),
            "n_stack": self._env_frame_stack(),
            "lr_schedule": lr_schedule,
            "learning_rate_iv": lr_iv,
            "learning_rate_fv": lr_fv,
            "gamma": float(self.model.gamma),
            "batch_size": int(self.model.batch_size),
        }
        hparam_dict.update(self._model_n_updates())
        hparam_dict.update(self._ppo_hparams())
        hparam_dict.update(self._dqn_hparams())
        metric_dict: dict[str, float | int] = {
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
        }
        metric_dict.update(self._family_metrics())
        self._safe_logger_record(
            "hparams",
            HParam(hparam_dict, metric_dict),
            exclude=("stdout", "log", "json", "csv"),
        )

    def _on_step(self) -> bool:  # NOSONAR(S3516) metrics-only callback always continues training
        if self.throttle > 1 and (self.num_timesteps % self.throttle) != 0:
            return True

        logger_exclude = ("stdout", "log", "json", "csv")

        infos_list: list[dict[str, Any]] | None = self.locals.get("infos")
        aggregated_info: dict[str, Any] = {}
        has_infos = isinstance(infos_list, list) and bool(infos_list)

        if has_infos:
            aggregated_info, n_envs, filtered_values = _aggregate_step_infos(infos_list)
            self._safe_logger_record("info/n_envs", n_envs, exclude=logger_exclude)

            if filtered_values > 0:
                self._safe_logger_record(
                    "info/filtered_values", int(filtered_values), exclude=logger_exclude
                )

        if self.training_env is None:
            return True

        tensorboard_metrics_list = _tensorboard_metrics_list(self.training_env)

        aggregated_tensorboard_metrics, aggregated_tensorboard_metric_counts = (
            _aggregate_tensorboard_metrics(tensorboard_metrics_list)
        )

        for metric, value in aggregated_info.items():
            self._safe_logger_record(metric, value, exclude=logger_exclude)

        if has_infos:
            for key, value in _category_count_records(infos_list):
                self._safe_logger_record(key, value, exclude=logger_exclude)

        for key, value in _tensorboard_metric_records(
            aggregated_tensorboard_metrics, aggregated_tensorboard_metric_counts
        ):
            self._safe_logger_record(key, value, exclude=logger_exclude)

        try:
            progress_done, progress_remaining = _training_progress(
                self.num_timesteps, getattr(self.model, "_total_timesteps", None)
            )
            self._safe_logger_record("train/progress_done", progress_done, exclude=logger_exclude)
            self._safe_logger_record(
                "train/progress_remaining", progress_remaining, exclude=logger_exclude
            )
        except Exception:
            progress_remaining = 1.0

        n_updates = _model_update_count(self.model)
        if n_updates is not None:
            self._safe_logger_record("train/n_updates", float(n_updates), exclude=logger_exclude)

        for key, value in _training_hyperparameter_records(self, progress_remaining):
            self._safe_logger_record(key, value, exclude=logger_exclude)

        return True


class RolloutPlotCallback(BaseCallback):
    """
    Tensorboard plot callback
    """

    def record_env(self) -> bool:
        figures = self.training_env.env_method("get_env_plot")
        for i, fig in enumerate(figures):
            figure = Figure(fig, close=True)
            try:
                self.logger.record(
                    f"best/train_env{i}",
                    figure,
                    exclude=("stdout", "log", "json", "csv"),
                )
            except Exception as e:
                logger.warning(
                    "Tensorboard [global]: logger.record failed at best/train_env%d: %r",
                    i,
                    e,
                    exc_info=True,
                )
        return True

    def _on_step(self) -> bool:
        return self.record_env()


class MaskableTrialEvalCallback(MaskableEvalCallback):
    """
    Optuna maskable trial eval callback
    """

    def __init__(
        self,
        eval_env: BaseEnvironment,
        trial: Trial,
        n_eval_episodes: int = 10,
        eval_freq: int = 2048,
        deterministic: bool = True,
        render: bool = False,
        use_masking: bool = True,
        best_model_save_path: str | None = None,
        callback_on_new_best: BaseCallback | None = None,
        callback_after_eval: BaseCallback | None = None,
        verbose: int = 0,
        **kwargs,
    ):
        super().__init__(
            eval_env=eval_env,
            n_eval_episodes=n_eval_episodes,
            eval_freq=eval_freq,
            deterministic=deterministic,
            render=render,
            best_model_save_path=best_model_save_path,
            use_masking=use_masking,
            callback_on_new_best=callback_on_new_best,
            callback_after_eval=callback_after_eval,
            verbose=verbose,
            **kwargs,
        )
        self.trial = trial
        self.eval_idx = 0
        self.is_pruned = False

    def _finite_last_mean_reward(self) -> float | None:
        """Read the trial's last mean reward, pruning on invalid or non-finite values."""
        try:
            last_mean_reward = float(getattr(self, "last_mean_reward", np.nan))
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: trial #%d invalid last_mean_reward (eval_idx=%s, timesteps=%s): %r",
                self.trial.study.study_name,
                self.trial.number,
                self.eval_idx,
                self.num_timesteps,
                e,
                exc_info=True,
                stacklevel=2,
            )
            self.is_pruned = True
            return None

        if not np.isfinite(last_mean_reward):
            logger.warning(
                "Hyperopt [%s]: trial #%d non-finite last_mean_reward (eval_idx=%s, timesteps=%s)",
                self.trial.study.study_name,
                self.trial.number,
                self.eval_idx,
                self.num_timesteps,
                stacklevel=2,
            )
            self.is_pruned = True
            return None
        return last_mean_reward

    def _report_trial_metrics(self, last_mean_reward: float) -> bool:
        """Report the evaluation reward to the Optuna trial; False when the report fails."""
        try:
            self.trial.report(last_mean_reward, self.num_timesteps)
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: trial #%d trial.report failed (eval_idx=%s, timesteps=%s): %r",
                self.trial.study.study_name,
                self.trial.number,
                self.eval_idx,
                self.num_timesteps,
                e,
                exc_info=True,
                stacklevel=2,
            )
            self.is_pruned = True
            return False
        return True

    def _record_eval_metrics(self, last_mean_reward: float) -> None:
        """Record evaluation scalars to the SB3 logger; failures never abort training."""
        try:
            best_mean_reward = float(getattr(self, "best_mean_reward", np.nan))
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: trial #%d invalid best_mean_reward (eval_idx=%s, timesteps=%s): %r",
                self.trial.study.study_name,
                self.trial.number,
                self.eval_idx,
                self.num_timesteps,
                e,
                exc_info=True,
                stacklevel=2,
            )
            best_mean_reward = np.nan

        try:
            logger_exclude = ("stdout", "log", "json", "csv")
            self.logger.record("eval/idx", self.eval_idx, exclude=logger_exclude)
            self.logger.record("eval/num_timesteps", self.num_timesteps, exclude=logger_exclude)
            self.logger.record("eval/last_mean_reward", last_mean_reward, exclude=logger_exclude)
            if np.isfinite(best_mean_reward):
                self.logger.record(
                    "eval/best_mean_reward",
                    best_mean_reward,
                    exclude=logger_exclude,
                )
            else:
                logger.warning(
                    "Hyperopt [%s]: trial #%d non-finite best_mean_reward (eval_idx=%s, timesteps=%s)",
                    self.trial.study.study_name,
                    self.trial.number,
                    self.eval_idx,
                    self.num_timesteps,
                    stacklevel=2,
                )
        except Exception as e:
            logger.exception(
                "Hyperopt [%s]: trial #%d logger.record failed (eval_idx=%s, timesteps=%s): %r",
                self.trial.study.study_name,
                self.trial.number,
                self.eval_idx,
                self.num_timesteps,
                e,
                stacklevel=2,
            )

    def _check_trial_pruning(self, last_mean_reward: float) -> bool:
        """Ask the Optuna trial whether to prune; False when pruned or the check fails."""
        try:
            if self.trial.should_prune():
                logger.info(
                    "Hyperopt [%s]: trial #%d pruned (eval_idx=%s, timesteps=%s, score=%.5f)",
                    self.trial.study.study_name,
                    self.trial.number,
                    self.eval_idx,
                    self.num_timesteps,
                    last_mean_reward,
                    stacklevel=2,
                )
                self.is_pruned = True
                return False
        except Exception as e:
            logger.warning(
                "Hyperopt [%s]: trial #%d should_prune failed (eval_idx=%s, timesteps=%s): %r",
                self.trial.study.study_name,
                self.trial.number,
                self.eval_idx,
                self.num_timesteps,
                e,
                exc_info=True,
                stacklevel=2,
            )
            self.is_pruned = True
            return False
        return True

    def _on_step(self) -> bool:
        if self.is_pruned:
            return False

        _super_on_step = super()._on_step()
        if not _super_on_step:
            return False

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_idx += 1
            last_mean_reward = self._finite_last_mean_reward()
            if last_mean_reward is None:
                return False
            if not self._report_trial_metrics(last_mean_reward):
                return False
            self._record_eval_metrics(last_mean_reward)
            if not self._check_trial_pruning(last_mean_reward):
                return False
        return True

    def update_best_reward(self, mean_reward: float, model: Any) -> None:
        """Update final-policy bookkeeping without reporting another trial step."""
        _update_eval_best_reward(self, mean_reward, model)


class SimpleLinearSchedule:
    """
    Linear schedule from the initial value to zero. Unlike SB3's LinearSchedule,
    the progress factor is clamped to [0, 1] so overshooting the aligned training
    budget never produces a negative learning rate or clip range.

    :param initial_value: (float or str) The initial value for the schedule
    """

    def __init__(self, initial_value: float | str) -> None:
        # Force conversion to float
        self.initial_value = float(initial_value)

    def __call__(self, progress_remaining: float) -> float:
        # SB3 can request negative progress when overshooting the aligned
        # budget (e.g. DQN finishing its train_freq); never emit a negative
        # learning rate or clip range.
        return min(1.0, max(0.0, float(progress_remaining))) * self.initial_value

    def __repr__(self) -> str:
        return f"SimpleLinearSchedule(initial_value={self.initial_value})"


def deepmerge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dicts without mutating inputs"""
    dst_copy = copy.deepcopy(dst)
    for k, v in src.items():
        if k in dst_copy and isinstance(dst_copy[k], Mapping) and isinstance(v, Mapping):
            dst_copy[k] = deepmerge(dst_copy[k], v)
        else:
            dst_copy[k] = v
    return dst_copy


def _compute_gradient_steps(tf: int, ss: int) -> int:
    if tf > 0 and ss > 0:
        return min(tf, max(1, math.ceil(tf / ss)))
    return -1


def _build_train_freq(train_freq: Any) -> int | None:
    """Extract the collection frequency from an SB3 object or constructor value."""
    if isinstance(train_freq, TrainFreq):
        return train_freq.frequency if isinstance(train_freq.frequency, int) else None
    if isinstance(train_freq, (tuple, list)) and train_freq:
        return train_freq[0] if isinstance(train_freq[0], int) else None
    return train_freq if isinstance(train_freq, int) else None


def compute_gradient_steps(train_freq: Any, subsample_steps: Any) -> int:
    tf = _build_train_freq(train_freq)

    ss: int | None = subsample_steps if isinstance(subsample_steps, int) else None

    if isinstance(tf, int) and isinstance(ss, int):
        return _compute_gradient_steps(tf, ss)
    return -1


def hours_to_seconds(hours: float) -> float:
    """
    Converts hours to seconds
    """
    seconds = hours * 3600
    return seconds


def steps_to_days(steps: int, timeframe: str) -> float:
    """
    Calculate the number of days based on the given number of steps
    """
    total_minutes = steps * timeframe_to_minutes(timeframe)
    days = total_minutes / (24 * 60)
    return round(days, 1)


def get_schedule_type(
    schedule: Any,
) -> tuple[ScheduleType, float, float]:
    if isinstance(schedule, (int, float)):
        try:
            schedule = float(schedule)
            return ReforceXY._SCHEDULE_TYPES[1], schedule, schedule  # "constant"
        except Exception:
            return ReforceXY._SCHEDULE_TYPES[1], np.nan, np.nan  # "constant"
    elif isinstance(schedule, ConstantSchedule):
        try:
            return (
                ReforceXY._SCHEDULE_TYPES[1],
                schedule(1.0),
                schedule(0.0),
            )  # "constant"
        except Exception:
            return ReforceXY._SCHEDULE_TYPES[1], np.nan, np.nan  # "constant"
    elif isinstance(schedule, SimpleLinearSchedule):
        try:
            return (
                ReforceXY._SCHEDULE_TYPES[0],
                schedule(1.0),
                schedule(0.0),
            )  # "linear"
        except Exception:
            return ReforceXY._SCHEDULE_TYPES[0], np.nan, np.nan  # "linear"

    return ReforceXY._SCHEDULE_TYPES[2], np.nan, np.nan  # "unknown"


def get_schedule(
    schedule_type: ScheduleTypeKnown,
    initial_value: float,
) -> Callable[[float], float]:
    if schedule_type == ReforceXY._SCHEDULE_TYPES[0]:  # "linear"
        return SimpleLinearSchedule(initial_value)
    elif schedule_type == ReforceXY._SCHEDULE_TYPES[1]:  # "constant"
        return ConstantSchedule(initial_value)
    else:
        return ConstantSchedule(initial_value)


def get_net_arch(model_type: str, net_arch_type: NetArchSize) -> list[int] | dict[str, list[int]]:
    """Build only the selected architecture, falling back to the smallest size."""
    width = ReforceXY._NET_ARCH_WIDTHS.get(
        net_arch_type, ReforceXY._NET_ARCH_WIDTHS[ReforceXY._NET_ARCH_SIZES[0]]
    )
    if ReforceXY._MODEL_TYPES[0] in model_type:  # "PPO"
        return {"pi": [width, width], "vf": [width, width]}
    return [width, width]


def get_activation_fn(
    activation_fn_name: ActivationFunction,
) -> type[th.nn.Module]:
    """
    Get activation function
    """
    return {
        ReforceXY._ACTIVATION_FUNCTIONS[0]: th.nn.ReLU,  # "relu"
        ReforceXY._ACTIVATION_FUNCTIONS[1]: th.nn.Tanh,  # "tanh"
        ReforceXY._ACTIVATION_FUNCTIONS[2]: th.nn.ELU,  # "elu"
        ReforceXY._ACTIVATION_FUNCTIONS[3]: th.nn.LeakyReLU,  # "leaky_relu"
    }.get(activation_fn_name, th.nn.ReLU)


def get_optimizer_class(
    optimizer_class_name: OptimizerClass,
) -> type[th.optim.Optimizer]:
    """
    Get optimizer class
    """
    return {
        ReforceXY._OPTIMIZER_CLASSES[0]: th.optim.AdamW,  # "adamw"
        ReforceXY._OPTIMIZER_CLASSES[1]: th.optim.RMSprop,  # "rmsprop"
        ReforceXY._OPTIMIZER_CLASSES[2]: th.optim.Adam,  # "adam"
    }.get(optimizer_class_name, th.optim.Adam)


def convert_optuna_params_to_model_params(
    model_type: str, optuna_params: dict[str, Any]
) -> dict[str, Any]:
    lr = optuna_params.get("learning_rate")
    if lr is None:
        raise ValueError(f"Hyperopt [{model_type}]: missing 'learning_rate' in params")
    lr = get_schedule(
        optuna_params.get("lr_schedule", ReforceXY._SCHEDULE_TYPES[1]), float(lr)
    )  # default: "constant"

    if ReforceXY._MODEL_TYPES[0] in model_type:  # "PPO"
        model_params, policy_kwargs = ReforceXY._convert_ppo_optuna_params(
            optuna_params, model_type, lr
        )
    elif ReforceXY._MODEL_TYPES[3] in model_type:  # "DQN"
        model_params, policy_kwargs = ReforceXY._convert_dqn_optuna_params(
            optuna_params, model_type, lr
        )
    else:
        raise ValueError(f"Hyperopt [global]: model type '{model_type}' not supported")

    policy_kwargs.update(ReforceXY._convert_optional_policy_kwargs(optuna_params, model_type))

    model_params["policy_kwargs"] = policy_kwargs
    return model_params


def get_common_ppo_optuna_params(trial: Trial) -> dict[str, Any]:
    return {
        "n_steps": trial.suggest_categorical("n_steps", list(ReforceXY._PPO_N_STEPS)),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512, 1024]),
        "gamma": trial.suggest_categorical(
            "gamma", [0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.999, 0.9999]
        ),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        "ent_coef": trial.suggest_float("ent_coef", 1e-8, 0.03, log=True),
        "clip_range": trial.suggest_float("clip_range", 0.1, 0.4, step=0.05),
        "n_epochs": trial.suggest_int("n_epochs", 1, 10),
        "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 1.0, step=0.01),
        "max_grad_norm": trial.suggest_float("max_grad_norm", 0.3, 5.0, step=0.1),
        "vf_coef": trial.suggest_float("vf_coef", 0.0, 1.0, step=0.05),
        "lr_schedule": trial.suggest_categorical(
            "lr_schedule", list(ReforceXY._SCHEDULE_TYPES_KNOWN)
        ),
        "cr_schedule": trial.suggest_categorical(
            "cr_schedule", list(ReforceXY._SCHEDULE_TYPES_KNOWN)
        ),
        "target_kl": trial.suggest_categorical(
            "target_kl", [None, 0.003, 0.01, 0.015, 0.02, 0.03, 0.04, 0.1]
        ),
        "ortho_init": trial.suggest_categorical("ortho_init", [True, False]),
        "net_arch": trial.suggest_categorical("net_arch", list(ReforceXY._NET_ARCH_SIZES)),
        "activation_fn": trial.suggest_categorical(
            "activation_fn", list(ReforceXY._ACTIVATION_FUNCTIONS)
        ),
        "optimizer_class": trial.suggest_categorical(
            "optimizer_class", list(ReforceXY._OPTIMIZER_CLASSES_OPTUNA)
        ),
    }


def sample_params_ppo(trial: Trial) -> dict[str, Any]:
    """
    Sampler for PPO hyperparams
    """
    return convert_optuna_params_to_model_params(
        ReforceXY._MODEL_TYPES[0], get_common_ppo_optuna_params(trial)
    )


def sample_params_recurrentppo(trial: Trial, *, shared_lstm: bool = False) -> dict[str, Any]:
    """
    Sampler for RecurrentPPO hyperparams
    """
    ppo_optuna_params = get_common_ppo_optuna_params(trial)
    ppo_optuna_params.update(
        {
            "n_lstm_layers": trial.suggest_int("n_lstm_layers", 1, 2),
            "lstm_hidden_size": trial.suggest_categorical("lstm_hidden_size", [64, 128, 256, 512]),
            "enable_critic_lstm": False
            if shared_lstm
            else trial.suggest_categorical("enable_critic_lstm", [True, False]),
        }
    )
    return convert_optuna_params_to_model_params(ReforceXY._MODEL_TYPES[1], ppo_optuna_params)


def get_common_dqn_optuna_params(trial: Trial) -> dict[str, Any]:
    exploration_final_eps = trial.suggest_float("exploration_final_eps", 0.01, 0.2, step=0.01)
    exploration_initial_eps = trial.suggest_float(
        "exploration_initial_eps", exploration_final_eps, 1.0
    )
    if exploration_initial_eps >= 0.9:
        min_fraction = 0.2
    elif (exploration_initial_eps - exploration_final_eps) > 0.5:
        min_fraction = 0.15
    else:
        min_fraction = 0.05
    return {
        "train_freq": trial.suggest_categorical("train_freq", ReforceXY._DQN_TRAIN_FREQS),
        "subsample_steps": trial.suggest_categorical("subsample_steps", [2, 4, 8, 16]),
        "gamma": trial.suggest_categorical(
            "gamma", [0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.999, 0.9999]
        ),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512, 1024]),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
        "lr_schedule": trial.suggest_categorical(
            "lr_schedule", list(ReforceXY._SCHEDULE_TYPES_KNOWN)
        ),
        "buffer_size": trial.suggest_categorical(
            "buffer_size", [int(1e4), int(5e4), int(1e5), int(5e5), int(1e6)]
        ),
        "exploration_initial_eps": exploration_initial_eps,
        "exploration_final_eps": exploration_final_eps,
        "exploration_fraction": trial.suggest_float(
            "exploration_fraction", min_fraction, 0.9, step=0.02
        ),
        "target_update_interval": trial.suggest_categorical(
            "target_update_interval", [1, 1000, 2000, 5000, 7500, 10000]
        ),
        "learning_starts": trial.suggest_categorical(
            "learning_starts", [500, 1000, 2000, 5000, 10000, 25000, 50000]
        ),
        "net_arch": trial.suggest_categorical("net_arch", list(ReforceXY._NET_ARCH_SIZES)),
        "activation_fn": trial.suggest_categorical(
            "activation_fn", list(ReforceXY._ACTIVATION_FUNCTIONS)
        ),
        "optimizer_class": trial.suggest_categorical(
            "optimizer_class", list(ReforceXY._OPTIMIZER_CLASSES_OPTUNA)
        ),
    }


def sample_params_dqn(trial: Trial) -> dict[str, Any]:
    """
    Sampler for DQN hyperparams
    """
    return convert_optuna_params_to_model_params(
        ReforceXY._MODEL_TYPES[3], get_common_dqn_optuna_params(trial)
    )


def sample_params_qrdqn(trial: Trial) -> dict[str, Any]:
    """
    Sampler for QRDQN hyperparams
    """
    dqn_optuna_params = get_common_dqn_optuna_params(trial)
    dqn_optuna_params.update({"n_quantiles": trial.suggest_int("n_quantiles", 10, 250)})
    return convert_optuna_params_to_model_params(ReforceXY._MODEL_TYPES[4], dqn_optuna_params)
