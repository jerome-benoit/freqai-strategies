import copy
import json
import logging
import random
import time
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property, wraps
from hashlib import sha256
from inspect import iscoroutinefunction, unwrap
from pathlib import Path
from types import MethodType
from typing import (
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    assert_never,
    cast,
    get_args,
)
from uuid import uuid4

import numpy as np
import optuna
import optunahub
import pandas as pd
import scipy as sp
import skimage
import sklearn
from BacktestIdentity import implementation_fingerprint
from datasieve.pipeline import Pipeline
from datasieve.transforms import SKLearnWrapper
from freqtrade.enums import TRADE_MODES, RunMode
from freqtrade.exceptions import DependencyException
from freqtrade.exchange import timeframe_to_seconds
from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from freqtrade.freqai.data_drawer import (
    FEATURE_PIPELINE,
    LABEL_PIPELINE,
    METADATA,
    FreqaiDataDrawer,
)
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen

# Disabled: scikit-learn-extra 0.3.0 fails on Python 3.14 (__gxx_personality_v0).
# from sklearn_extra.cluster import KMedoids
from LabelTransformer import (
    CUSTOM_THRESHOLD_METHODS,
    EXTREMA_SELECTION_METHODS,
    LABEL_WEIGHT_SUPPORT_POLICIES,
    NORMALIZATION_TYPES,
    PREDICTION_METHODS,
    SKIMAGE_THRESHOLD_METHODS,
    STANDARDIZATION_TYPES,
    ExtremaSelectionMethod,
    LabelTransformer,
    LabelWeightSupportPolicy,
    SkimageThresholdMethod,
    get_label_column_config,
)
from numpy.typing import NDArray
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study.study import ObjectiveFuncType
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)
from Utils import (
    _CATBOOST_TASK_TYPES,
    _FORMAT_STYLE_DICT,
    _FORMAT_STYLE_PARAMS,
    _OPTUNA_LABEL_SELECTION_SCHEMA_VERSION,
    _OPTUNA_NAMESPACES,
    _REGRESSOR_SPECS,
    DEFAULT_MAX_LABEL_NATR_MULTIPLIER,
    DEFAULT_MAX_LABEL_PERIOD_CANDLES,
    DEFAULT_MIN_LABEL_NATR_MULTIPLIER,
    DEFAULT_MIN_LABEL_PERIOD_CANDLES,
    DEFAULT_REGRESSOR,
    DEFAULTS_LABEL_PREDICTION,
    EXTREMA_DIRECTION_COLUMN,
    EXTREMA_DIRECTION_SMOOTHED_COLUMN,
    EXTREMA_WEIGHT_COLUMN,
    EXTREMA_WEIGHT_SMOOTHED_COLUMN,
    LABEL_COLUMNS,
    REGRESSORS,
    WEIGHT_STRATEGIES,
    LabelWeightSupportError,
    OptunaNamespace,
    Regressor,
    _NumericValidator,
    _optuna_quarantine_path,
    coerce_finite_float,
    compose_sample_weights,
    ensure_datetime_series,
    enum_error_message,
    finite_sample,
    fit_regressor,
    format_dict,
    format_number,
    get_causal_mode,
    get_fit_live_predictions_candles,
    get_label_defaults,
    get_label_horizon_candles,
    get_label_pipeline_config,
    get_label_prediction_config,
    get_label_weighting_config,
    get_min_max_label_period_candles,
    get_optuna_study_model_parameters,
    get_refit_model_training_parameters,
    label_known_at_lookahead_column_name,
    label_weight_column_name,
    label_weight_known_at_lookahead_column_name,
    make_test_set_and_weights,
    migrate_config,
    normalize_fit_live_predictions_config,
    optuna_load_best_params,
    optuna_save_best_params,
    require_bool,
    require_numeric,
    resolve_optuna_model_parameters,
    safe_distribution_fit,
    sanitize_and_renormalize,
    soft_extremum,
    summarize_label_weight_support,
    zigzag,
)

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


OptunaSampler = Literal["tpe", "auto", "nsgaii", "nsgaiii"]
ScalerType = Literal["minmax", "maxabs", "standard", "robust"]
DensityAggregation = Literal["power_mean", "quantile", "min", "max"]
DistanceMethod = Literal["compromise_programming", "topsis"]
ClusterMethod = Literal["kmeans", "kmeans2", "kmedoids"]
DensityMethod = Literal["knn", "medoid"]
SelectionMethod = DistanceMethod | ClusterMethod | DensityMethod
ValidationMode = Literal["warn", "raise", "none"]
_VALIDATION_MODES: Final[tuple[ValidationMode, ...]] = get_args(ValidationMode)
_VALIDATION_WARN: Final[ValidationMode] = _VALIDATION_MODES[0]  # "warn"
_VALIDATION_RAISE: Final[ValidationMode] = _VALIDATION_MODES[1]  # "raise"
_VALIDATION_NONE: Final[ValidationMode] = _VALIDATION_MODES[2]  # "none"
SplitFn = Callable[[pd.DataFrame, pd.DataFrame, "SampleWeightInputs", pd.DataFrame], dict[str, Any]]


logger = logging.getLogger(__name__)

_KNOWN_AT_NONE_LOGGED: set[tuple[str, str]] = set()


def _log_known_at_none_once(pair: str, context: str) -> None:
    key = (pair, context)
    if key in _KNOWN_AT_NONE_LOGGED:
        return
    _KNOWN_AT_NONE_LOGGED.add(key)
    logger.info(
        f"[{pair}] {context}: No usable label/weight known-at-lookahead data; "
        "causal guards use position-based purge only (label-aware filtering disabled)"
    )


class _ValidationSplit(NamedTuple):
    features: pd.DataFrame
    labels: pd.DataFrame
    weights: NDArray[np.floating]
    size: float


@dataclass(frozen=True, slots=True)
class SampleWeightInputs:
    base: NDArray[np.floating]
    label: NDArray[np.floating] | None
    label_weighting_config: dict[str, Any]

    _REQUIRED_LABEL_WEIGHTING_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "support_policy",
            "min_pivot_equivalent_count",
            "min_positive_label_weight_fraction",
            "min_effective_sample_size",
        }
    )

    def __post_init__(self) -> None:
        if self.base.ndim != 1:
            raise ValueError(f"SampleWeightInputs.base: must be 1-D (ndim={self.base.ndim})")
        if self.label is not None and self.base.shape != self.label.shape:
            raise ValueError(
                f"SampleWeightInputs.label: shape {self.label.shape} "
                f"!= base shape {self.base.shape}"
            )
        missing = self._REQUIRED_LABEL_WEIGHTING_KEYS - self.label_weighting_config.keys()
        if missing:
            raise KeyError(
                f"SampleWeightInputs.label_weighting_config: missing required keys "
                f"{sorted(missing)}"
            )
        policy = self.label_weighting_config["support_policy"]
        if policy not in LABEL_WEIGHT_SUPPORT_POLICIES:
            raise ValueError(
                f"SampleWeightInputs.label_weighting_config.support_policy: "
                f"{policy!r} not in {LABEL_WEIGHT_SUPPORT_POLICIES}"
            )


class _OptunaSamplers(NamedTuple):
    tpe: Literal["tpe"] = "tpe"
    auto: Literal["auto"] = "auto"
    nsgaii: Literal["nsgaii"] = "nsgaii"
    nsgaiii: Literal["nsgaiii"] = "nsgaiii"


class _OptunaHpoSamplers(NamedTuple):
    tpe: Literal["tpe"] = "tpe"
    auto: Literal["auto"] = "auto"


class _OptunaLabelSamplers(NamedTuple):
    auto: Literal["auto"] = "auto"
    tpe: Literal["tpe"] = "tpe"
    nsgaii: Literal["nsgaii"] = "nsgaii"
    nsgaiii: Literal["nsgaiii"] = "nsgaiii"


class _OptunaStudyMarker(NamedTuple):
    user_attr_key: str
    build_marker: Callable[[], Any]
    is_compatible: Callable[[Any], bool]
    reset_on_mismatch: bool


def _as_dataframe(value: Any) -> pd.DataFrame:
    """Restore the DataFrame type that datasieve's ArrayLike hides."""
    return cast("pd.DataFrame", value)


class QuickAdapterRegressorV3(BaseRegressionModel):
    """
    The following freqaimodel is released to sponsors of the non-profit FreqAI open-source project.
    If you find the FreqAI project useful, please consider supporting it by becoming a sponsor.
    We use sponsor money to help stimulate new features and to pay for running these public
    experiments, with a an objective of helping the community make smarter choices in their
    ML journey.

    This freqaimodel is experimental (as with all models released to sponsors). Do *not* expect
    returns. The goal is to demonstrate gratitude to people who support the project and to
    help them find a good starting point for their own creativity.

    If you have questions, please direct them to our discord: https://discord.gg/xE4RMg4QYw

    https://github.com/sponsors/robcaulk
    """

    version = "3.13.5"

    _CALIBRATION_START_KEY: Final[str] = "quickadapter_calibration_start"
    _DEPLOYMENT_COORDINATE_MARKER_KEY: Final[str] = "quickadapter_deployment_coordinates"
    _DEPLOYMENT_COORDINATE_GENERATION: Final[str] = "frozen-pipelines-v1"
    _BACKTEST_CONTEXT_KEY: Final[str] = "quickadapter_backtest_context"
    _DIAGNOSTIC_COLUMNS: Final[tuple[str, ...]] = (
        EXTREMA_DIRECTION_COLUMN,
        EXTREMA_DIRECTION_SMOOTHED_COLUMN,
        EXTREMA_WEIGHT_COLUMN,
        EXTREMA_WEIGHT_SMOOTHED_COLUMN,
    )

    _TEST_SIZE: Final[float] = 0.1
    _SKLEARN_TRAIN_TEST_SPLIT_KEYS: Final[frozenset[str]] = frozenset(
        {"test_size", "train_size", "random_state", "shuffle", "stratify"}
    )

    # Substituted whenever the Weibull DI cutoff (``weibull_min.ppf``) is
    # non-finite (cold start or degenerate fit). Preserves the prior
    # pre-warm-up heuristic for the outlier-quantile cutoff scale.
    _DI_CUTOFF_DEFAULT: Final[float] = 2.0

    _SQRT_2: Final[float] = np.sqrt(2.0)

    _OPTUNA_LABEL_N_OBJECTIVES: Final[int] = 7
    # Bump this identity (e.g. ``-v2``) on any semantic change to the ``hp``
    # objective (search space, scoring, or fit protocol): it gates warm-state
    # study reuse and persisted best-params loading; a stale value silently
    # reuses incompatible trials.
    _OPTUNA_HP_OBJECTIVE_IDENTITY: Final[str] = "candidate-cold-start-v3"
    _OPTUNA_LABEL_DIRECTIONS: Final[tuple[optuna.study.StudyDirection, ...]] = (
        optuna.study.StudyDirection.MAXIMIZE,
    ) * _OPTUNA_LABEL_N_OBJECTIVES
    _OPTUNA_STORAGE_BACKENDS: Final[tuple[str, ...]] = ("file", "sqlite")
    _STORAGE_FILE: Final[str] = _OPTUNA_STORAGE_BACKENDS[0]  # "file"
    _STORAGE_SQLITE: Final[str] = _OPTUNA_STORAGE_BACKENDS[1]  # "sqlite"

    _OPTUNA_JOURNAL_QUARANTINE_TAG: Final[str] = "corrupt"
    _OPTUNA_JOURNAL_QUARANTINE_TIE_BREAK_LIMIT: Final[int] = 99
    _OPTUNA_JOURNAL_OP_CODE_KEY: Final[str] = "op_code"
    _OPTUNA_JOURNAL_OPERATION_CODES: Final[frozenset[int]] = frozenset(range(10))
    _OPTUNA_JOURNAL_TAIL_PROBE_BYTES: Final[int] = 65536
    _OPTUNA_SAMPLERS: Final[_OptunaSamplers] = _OptunaSamplers()
    _OPTUNA_HPO_SAMPLERS: Final[_OptunaHpoSamplers] = _OptunaHpoSamplers()
    _OPTUNA_HPO_SAMPLERS_SET: Final[frozenset[OptunaSampler]] = frozenset(_OPTUNA_HPO_SAMPLERS)
    _OPTUNA_LABEL_SAMPLERS: Final[_OptunaLabelSamplers] = _OptunaLabelSamplers()
    _OPTUNA_LABEL_SAMPLERS_SET: Final[frozenset[OptunaSampler]] = frozenset(_OPTUNA_LABEL_SAMPLERS)

    _SCALER_TYPES: Final[tuple[ScalerType, ...]] = (
        "minmax",
        "maxabs",
        "standard",
        "robust",
    )
    SCALER_DEFAULT: Final[ScalerType] = _SCALER_TYPES[0]  # "minmax"
    _SCALER_MAXABS: Final[str] = _SCALER_TYPES[1]  # "maxabs"
    _SCALER_STANDARD: Final[str] = _SCALER_TYPES[2]  # "standard"
    _SCALER_ROBUST: Final[str] = _SCALER_TYPES[3]  # "robust"
    _SCALER_TYPES_SET: Final[frozenset[ScalerType]] = frozenset(_SCALER_TYPES)

    RANGE_DEFAULT: Final[tuple[float, float]] = (-1.0, 1.0)

    _DISTANCE_METHODS: Final[tuple[DistanceMethod, ...]] = (
        "compromise_programming",
        "topsis",
    )
    _METHOD_COMPROMISE_PROGRAMMING: Final[str] = _DISTANCE_METHODS[0]  # "compromise_programming"
    _METHOD_TOPSIS: Final[str] = _DISTANCE_METHODS[1]  # "topsis"
    _DISTANCE_METHODS_SET: Final[frozenset[DistanceMethod]] = frozenset(_DISTANCE_METHODS)
    _CLUSTER_METHODS: Final[tuple[ClusterMethod, ...]] = (
        "kmeans",
        "kmeans2",
        "kmedoids",
    )
    _CLUSTER_KMEANS: Final[str] = _CLUSTER_METHODS[0]  # "kmeans"
    _CLUSTER_KMEANS2: Final[str] = _CLUSTER_METHODS[1]  # "kmeans2"
    _CLUSTER_KMEDOIDS: Final[str] = _CLUSTER_METHODS[2]  # "kmedoids"

    _DENSITY_METHODS: Final[tuple[DensityMethod, ...]] = ("knn", "medoid")
    _DENSITY_KNN: Final[str] = _DENSITY_METHODS[0]  # "knn"
    _DENSITY_MEDOID: Final[str] = _DENSITY_METHODS[1]  # "medoid"

    _SELECTION_CATEGORIES: Final[dict[str, tuple[SelectionMethod, ...]]] = {
        "distance": _DISTANCE_METHODS,
        "cluster": _CLUSTER_METHODS,
        "density": _DENSITY_METHODS,
    }
    _CATEGORY_DISTANCE, _CATEGORY_CLUSTER, _CATEGORY_DENSITY = _SELECTION_CATEGORIES
    _SUPPORT_POLICY_FALLBACK: Final[Literal["fallback"]] = LABEL_WEIGHT_SUPPORT_POLICIES[
        0
    ]  # "fallback"
    _SUPPORT_POLICY_RAISE: Final[Literal["raise"]] = LABEL_WEIGHT_SUPPORT_POLICIES[1]  # "raise"

    _SELECTION_METHODS: Final[tuple[SelectionMethod, ...]] = (
        *_DISTANCE_METHODS,
        *_CLUSTER_METHODS,
        *_DENSITY_METHODS,
    )
    _SELECTION_KMEANS: Final[str] = _SELECTION_METHODS[2]  # "kmeans"
    _SELECTION_KMEANS2: Final[str] = _SELECTION_METHODS[3]  # "kmeans2"
    _SELECTION_KMEDOIDS: Final[str] = _SELECTION_METHODS[4]  # "kmedoids"
    _SELECTION_KNN: Final[str] = _SELECTION_METHODS[5]  # "knn"
    _SELECTION_MEDOID: Final[str] = _SELECTION_METHODS[6]  # "medoid"
    _SELECTION_METHODS_SET: Final[frozenset[SelectionMethod]] = frozenset(_SELECTION_METHODS)

    _DISTANCE_METRICS: Final[tuple[str, ...]] = (
        "euclidean",
        "minkowski",
        "chebyshev",
        "cityblock",
        "sqeuclidean",
        "seuclidean",
        "mahalanobis",
        "jensenshannon",
        "hellinger",
        "shellinger",
        "harmonic_mean",
        "geometric_mean",
        "arithmetic_mean",
        "quadratic_mean",
        "cubic_mean",
        "power_mean",
        "weighted_sum",
    )
    _METRIC_EUCLIDEAN: Final[str] = _DISTANCE_METRICS[0]  # "euclidean"
    _METRIC_MINKOWSKI: Final[str] = _DISTANCE_METRICS[1]  # "minkowski"
    _METRIC_HELLINGER: Final[str] = _DISTANCE_METRICS[8]  # "hellinger"
    _METRIC_SHELLINGER: Final[str] = _DISTANCE_METRICS[9]  # "shellinger"
    _METRIC_POWER_MEAN: Final[str] = _DISTANCE_METRICS[15]  # "power_mean"
    _METRIC_WEIGHTED_SUM: Final[str] = _DISTANCE_METRICS[16]  # "weighted_sum"
    _DISTANCE_METRICS_SET: Final[frozenset[str]] = frozenset(_DISTANCE_METRICS)
    # SciPy-compatible distance metrics: the first 8 entries of
    # ``_DISTANCE_METRICS`` route to ``scipy.spatial.distance.cdist``.
    _SCIPY_METRICS_SET: Final[frozenset[str]] = frozenset(_DISTANCE_METRICS[:8])
    _STANDARDIZED_DISTANCE_METRICS_SET: Final[frozenset[str]] = frozenset(_DISTANCE_METRICS[5:7])

    _UNSUPPORTED_WEIGHTS_METRICS: Final[tuple[str, ...]] = (
        _DISTANCE_METRICS[6],  # "mahalanobis"
        _DISTANCE_METRICS[5],  # "seuclidean"
        _DISTANCE_METRICS[7],  # "jensenshannon"
    )
    _UNSUPPORTED_WEIGHTS_METRICS_SET: Final[frozenset[str]] = frozenset(
        _UNSUPPORTED_WEIGHTS_METRICS
    )

    _PROBABILITY_DISTANCE_METRICS: Final[tuple[str, ...]] = (
        _DISTANCE_METRICS[7],  # "jensenshannon"
        _METRIC_HELLINGER,
        _METRIC_SHELLINGER,
    )
    _PROBABILITY_DISTANCE_METRICS_SET: Final[frozenset[str]] = frozenset(
        _PROBABILITY_DISTANCE_METRICS
    )
    _LABEL_SELECTION_DISTANCE_METRICS_SET: Final[frozenset[str]] = (
        _DISTANCE_METRICS_SET - _PROBABILITY_DISTANCE_METRICS_SET
    )
    # SciPy-compatible non-probability metrics. Accepted by cluster/density
    # categories that route to ``pairwise_distances``/``KMeans``/
    # ``KMedoids``/``NearestNeighbors``; rejected by aggregate metrics
    # (``harmonic_mean``, ``geometric_mean``, ``arithmetic_mean``,
    # ``quadratic_mean``, ``cubic_mean``, ``power_mean``, ``weighted_sum``)
    # and by probability metrics.
    _CLUSTER_DENSITY_DISTANCE_METRICS_SET: Final[frozenset[str]] = (
        _SCIPY_METRICS_SET - _PROBABILITY_DISTANCE_METRICS_SET
    )

    # Absolute tolerance (``rtol=0``) for constant-column detection in
    # ``_non_constant_objective_indices``; valid on the [0,1]-normalized
    # output of ``_normalize_objective_values``.
    _NON_CONSTANT_OBJECTIVE_ATOL: Final[float] = 1e-8

    _DENSITY_AGGREGATIONS: Final[tuple[DensityAggregation, ...]] = (
        "power_mean",
        "quantile",
        "min",
        "max",
    )
    _DENSITY_AGG_POWER_MEAN: Final[str] = _DENSITY_AGGREGATIONS[0]  # "power_mean"
    _DENSITY_AGG_QUANTILE: Final[str] = _DENSITY_AGGREGATIONS[1]  # "quantile"
    _DENSITY_AGG_MIN: Final[str] = _DENSITY_AGGREGATIONS[2]  # "min"
    _DENSITY_AGG_MAX: Final[str] = _DENSITY_AGGREGATIONS[3]  # "max"
    _DENSITY_AGGREGATIONS_SET: Final[frozenset[DensityAggregation]] = frozenset(
        _DENSITY_AGGREGATIONS
    )

    _POWER_MEAN_MAP: Final[dict[str, float]] = {
        _DISTANCE_METRICS[10]: -1.0,  # "harmonic_mean"
        _DISTANCE_METRICS[11]: 0.0,  # "geometric_mean"
        _DISTANCE_METRICS[12]: 1.0,  # "arithmetic_mean"
        _DISTANCE_METRICS[13]: 2.0,  # "quadratic_mean"
        _DISTANCE_METRICS[14]: 3.0,  # "cubic_mean"
    }
    _POWER_MEAN_METRICS_SET: Final[frozenset[str]] = frozenset(_POWER_MEAN_MAP)

    LABEL_METHOD_DEFAULT: Final[str] = _SELECTION_METHODS[0]  # "compromise_programming"

    LABEL_DISTANCE_METRIC_DEFAULT: Final[str] = _DISTANCE_METRICS[0]  # "euclidean"

    LABEL_CLUSTER_METRIC_DEFAULT: Final[str] = _DISTANCE_METRICS[0]  # "euclidean"
    LABEL_CLUSTER_SELECTION_METHOD_DEFAULT: Final[DistanceMethod] = _DISTANCE_METHODS[1]  # "topsis"
    LABEL_CLUSTER_TRIAL_SELECTION_METHOD_DEFAULT: Final[DistanceMethod] = _DISTANCE_METHODS[
        1
    ]  # "topsis"

    LABEL_DENSITY_N_NEIGHBORS_DEFAULT: Final[int] = 5
    LABEL_DENSITY_AGGREGATION_DEFAULT: Final[DensityAggregation] = _DENSITY_AGGREGATIONS[
        0
    ]  # "power_mean"

    OPTUNA_N_JOBS_DEFAULT: Final[int] = 1
    OPTUNA_N_STARTUP_TRIALS_DEFAULT: Final[int] = 15
    OPTUNA_N_TRIALS_DEFAULT: Final[int] = 50
    OPTUNA_TIMEOUT_DEFAULT: Final[int] = 7200
    OPTUNA_MIN_RESOURCE_DEFAULT: Final[int] = 3
    OPTUNA_LABEL_CANDLES_STEP_DEFAULT: Final[int] = 1
    OPTUNA_SPACE_REDUCTION_DEFAULT: Final[bool] = False
    OPTUNA_SPACE_FRACTION_DEFAULT: Final[float] = 0.4
    OPTUNA_SEED_DEFAULT: Final[int] = 1
    _OPTUNA_SEED_MAX: Final[int] = 2**32 - 1
    OPTUNA_RESET_LABEL_STUDY_ON_SCHEMA_MISMATCH_DEFAULT: Final[bool] = True
    OPTUNA_VARY_MODEL_SEED_BY_TRIAL_DEFAULT: Final[bool] = True

    _OPTUNA_HYPEROPT_CONTEXT: Final[str] = "freqai.optuna_hyperopt"

    _OPTUNA_BOOL_OPTIONS: Final[tuple[str, ...]] = (
        "enabled",
        "continuous",
        "warm_start",
        "space_reduction",
        "reset_label_study_on_schema_mismatch",
        "vary_model_seed_by_trial",
    )

    _OPTUNA_INT_OPTION_BOUNDS: Final[dict[str, tuple[int, int | None]]] = {
        "n_jobs": (1, None),
        "n_startup_trials": (0, None),
        "n_trials": (1, None),
        "timeout": (0, None),
        "label_candles_step": (1, None),
        "min_resource": (1, None),
        "seed": (0, _OPTUNA_SEED_MAX),
    }

    _DATA_SPLIT_METHODS: Final[tuple[str, ...]] = (
        "train_test_split",
        "timeseries_split",
    )
    DATA_SPLIT_METHOD_DEFAULT: Final[str] = _DATA_SPLIT_METHODS[0]  # "train_test_split"
    _DATA_SPLIT_TIMESERIES: Final[str] = _DATA_SPLIT_METHODS[1]  # "timeseries_split"
    TIMESERIES_N_SPLITS_DEFAULT: Final[int] = 5
    TIMESERIES_GAP_DEFAULT: Final[int] = 0
    TIMESERIES_MAX_TRAIN_SIZE_DEFAULT: Final[int | None] = None

    _SKIMAGE_THRESHOLD_METHODS_SET: Final[frozenset[SkimageThresholdMethod]] = frozenset(
        SKIMAGE_THRESHOLD_METHODS
    )

    @staticmethod
    def _coerce_int(value: Any, name: str, *, minimum: int) -> int:
        validator = _NumericValidator(min_value=minimum, require_int=True)
        if not validator(value):
            raise ValueError(
                f"Invalid data_split_parameters.{name} value {value!r}: {validator.message(name)}"
            )
        return value

    @staticmethod
    def _coerce_optional_int(value: Any, name: str, *, minimum: int) -> int | None:
        if value is None:
            return None
        return QuickAdapterRegressorV3._coerce_int(value, name, minimum=minimum)

    @staticmethod
    def _validate_index_alignment(
        filtered_dataframe: pd.DataFrame,
        unfiltered_df: pd.DataFrame,
    ) -> None:
        if not unfiltered_df.index.is_unique:
            raise ValueError("unfiltered_df.index must be unique for causal split guards")
        if not filtered_dataframe.index.isin(unfiltered_df.index).all():
            raise ValueError("filtered_dataframe.index must be a subset of unfiltered_df.index")

    @staticmethod
    def _row_positions(
        filtered_dataframe: pd.DataFrame,
        unfiltered_df: pd.DataFrame,
    ) -> pd.Series:
        QuickAdapterRegressorV3._validate_index_alignment(filtered_dataframe, unfiltered_df)
        positions = pd.Series(
            np.arange(len(unfiltered_df), dtype=np.int64), index=unfiltered_df.index
        )
        return positions.loc[filtered_dataframe.index]

    @staticmethod
    def _known_at_lookahead(
        filtered_dataframe: pd.DataFrame,
        unfiltered_df: pd.DataFrame,
    ) -> pd.Series | None:
        """Per-row label lookahead (in candles) across all registered labels.

        See ``LabelData.known_at_lookahead`` for the lookahead-vs-position
        contract and the slice-invariance rationale; callers must add the
        row's LOCAL position in ``unfiltered_df`` to recover the local
        index at which the label becomes causally available.

        Present channels contribute their row-wise maximum. Missing or invalid
        values make only their row unavailable until the end of this frame.
        Entirely absent channels retain the fixed-horizon fallback.
        """
        QuickAdapterRegressorV3._validate_index_alignment(filtered_dataframe, unfiltered_df)
        positions = QuickAdapterRegressorV3._row_positions(
            filtered_dataframe, unfiltered_df
        ).to_numpy(dtype=np.int64)
        unknown = len(unfiltered_df) - positions
        combined = np.zeros(len(filtered_dataframe), dtype=np.int64)
        found = False
        for label_col in LABEL_COLUMNS:
            for lookahead_col in (
                label_known_at_lookahead_column_name(label_col),
                label_weight_known_at_lookahead_column_name(label_col),
            ):
                if lookahead_col not in unfiltered_df.columns:
                    continue
                found = True
                numeric = pd.to_numeric(
                    unfiltered_df.loc[filtered_dataframe.index, lookahead_col], errors="coerce"
                )
                if pd.api.types.is_integer_dtype(numeric.dtype):
                    valid = numeric.ge(0) & numeric.le(np.iinfo(np.int64).max)
                    values = numeric.where(
                        valid.fillna(False), pd.Series(unknown, index=numeric.index)
                    ).to_numpy(dtype=np.int64)
                else:
                    raw = numeric.to_numpy(dtype=float, na_value=np.nan)
                    valid = np.isfinite(raw) & (raw >= 0) & (raw < 2**63) & (raw == np.floor(raw))
                    values = np.where(valid, raw, unknown).astype(np.int64)
                np.maximum(combined, values, out=combined)
        if not found:
            return None
        return pd.Series(combined, index=filtered_dataframe.index, dtype=np.int64)

    @staticmethod
    def _filter_train_by_mask(
        train_features: pd.DataFrame,
        train_labels: pd.DataFrame,
        train_weights: NDArray[np.floating],
        keep_mask: NDArray[np.bool_],
        context: str,
        train_label_weights: NDArray[np.floating] | None = None,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        NDArray[np.floating],
        NDArray[np.floating] | None,
    ]:
        removed = int((~keep_mask).sum())
        if removed:
            logger.info(f"{context}: Removed {removed} causal-unsafe train rows")
        if not keep_mask.any():
            raise ValueError(
                f"{context}: causal guard removed all train rows; "
                "no train rows satisfy the causal availability cutoff"
            )
        return (
            train_features.loc[keep_mask],
            train_labels.loc[keep_mask],
            train_weights[keep_mask],
            None if train_label_weights is None else train_label_weights[keep_mask],
        )

    @staticmethod
    def _shuffle_split_rows(
        features: pd.DataFrame,
        labels: pd.DataFrame,
        base_weights: NDArray[np.floating],
        label_weights: NDArray[np.floating] | None,
        seed: int,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        NDArray[np.floating],
        NDArray[np.floating] | None,
    ]:
        shuffled_features = features.sample(frac=1, random_state=seed)
        order = features.index.get_indexer(shuffled_features.index)
        if (order < 0).any():
            raise ValueError(
                f"_shuffle_split_rows: unable to align shuffled feature rows "
                f"to sample weights (missing={int((order < 0).sum())} rows)"
            )
        shuffled_labels = labels.loc[shuffled_features.index]
        shuffled_label_weights = None if label_weights is None else label_weights[order]
        return (
            shuffled_features,
            shuffled_labels,
            base_weights[order],
            shuffled_label_weights,
        )

    @staticmethod
    def _compose_eval_weights(
        base_weights: NDArray[np.floating],
        label_weights: NDArray[np.floating] | None,
        *,
        context: str,
    ) -> NDArray[np.floating]:
        """Compose eval (test/val) sample weights, bypassing ``support_policy``.

        Support thresholds are training-fit invariants and routine test/val
        splits trip them by construction. With ``on_collapse="fallback"``,
        the label-derived ``drop_mask`` propagates on collapse-on-survivors
        so framework-side early-stopping that consumes eval sample weights
        sees the row-survival pattern of the training-time label weighting.
        The all-dropped path raises ``LabelWeightSupportError`` and falls
        back to base weights only; no survival pattern exists to propagate.
        Shape-parity ``ValueError`` is left uncaught: a hard contract
        failure, not a support condition.
        """
        try:
            return compose_sample_weights(
                base_weights,
                label_weights,
                logger=logger,
                context=context,
                on_collapse=LABEL_WEIGHT_SUPPORT_POLICIES[0],  # "fallback"
            )
        except LabelWeightSupportError as exc:
            logger.warning(
                "%s: Label-weighted eval weights failed (%s); using base weights",
                context,
                exc,
            )
            return compose_sample_weights(base_weights, None, logger=logger, context=context)

    @staticmethod
    def _apply_support_policy(
        base_weights: NDArray[np.floating],
        *,
        context: str,
        policy: LabelWeightSupportPolicy,
        reasons: list[str],
    ) -> NDArray[np.floating]:
        """Apply the configured ``support_policy`` to ``base_weights``.

        ``policy='raise'`` raises ``ValueError`` with ``context`` and
        ``reasons``. ``policy='fallback'`` logs a ``WARNING`` and returns
        the sanitized base weights via
        ``compose_sample_weights(base_weights, None, ...)``.
        """
        reason_text = "; ".join(reasons)
        match policy:
            case QuickAdapterRegressorV3._SUPPORT_POLICY_RAISE:
                raise ValueError(
                    f"{context}: label weighting support failed ({reason_text}); "
                    "support_policy='raise'"
                )
            case QuickAdapterRegressorV3._SUPPORT_POLICY_FALLBACK:
                logger.warning(
                    "%s: Label weighting support failed (%s); "
                    "falling back to sanitized base weights (support_policy='fallback')",
                    context,
                    reason_text,
                )
                return compose_sample_weights(base_weights, None, logger=logger, context=context)
            case _:
                assert_never(policy)

    @staticmethod
    def _compose_train_weights_with_support(
        base_weights: NDArray[np.floating],
        label_weights: NDArray[np.floating] | None,
        label_weighting_config: dict[str, Any],
        *,
        context: str,
    ) -> NDArray[np.floating]:
        """Compose training-set weights with label-weight support gating.

        When ``label_weights`` is ``None`` and
        ``label_weighting_config['strategy'] != 'none'``, routes through
        ``_apply_support_policy`` so the configured ``support_policy``
        governs the outcome. Otherwise composes the label-weighted
        product via ``compose_sample_weights`` and validates the
        ``summarize_label_weight_support`` summary against
        ``min_pivot_equivalent_count``,
        ``min_positive_label_weight_fraction``, and
        ``min_effective_sample_size``; any failure routes through
        ``_apply_support_policy``. Returns the composed weights on
        success or the fallback weights from the policy on failure.
        """
        policy = cast("LabelWeightSupportPolicy", label_weighting_config["support_policy"])
        if label_weights is None:
            # Non-"none" label-weighting strategy with no available label
            # weights (``zigzag`` produced zero pivots): the support policy
            # governs the contract -- ``raise`` raises, ``fallback``
            # warns. A direct return to base weights would bypass the
            # policy silently.
            strategy = label_weighting_config.get("strategy", WEIGHT_STRATEGIES[0])  # "none"
            if strategy != WEIGHT_STRATEGIES[0]:  # "none"
                return QuickAdapterRegressorV3._apply_support_policy(
                    base_weights,
                    context=context,
                    policy=policy,
                    reasons=[
                        (
                            f"label_weighting.strategy={strategy!r} configured but "
                            f"no label weights available (no pivots detected)"
                        )
                    ],
                )
            return compose_sample_weights(base_weights, None, logger=logger, context=context)

        try:
            composed = compose_sample_weights(
                base_weights, label_weights, logger=logger, context=context
            )
        except LabelWeightSupportError as exc:
            return QuickAdapterRegressorV3._apply_support_policy(
                base_weights,
                context=context,
                policy=policy,
                reasons=[str(exc)],
            )

        # Support is gated twice on purpose: here on the full split (fail-fast,
        # esp. under ``support_policy='raise'``) and again post-pipeline in
        # ``_fit_training_pipelines`` on the rows fed to ``model.fit``. Outlier removal
        # is non-monotone on support (``pivot_equivalent_count``/ESS use a
        # max-relative threshold), so this pre-gate is not a conservative bound:
        # keeping it changes some raise/fallback outcomes, and under 'raise' it
        # can abort a split the post-pipeline gate would have passed.
        return QuickAdapterRegressorV3._enforce_train_weight_support(
            base_weights,
            label_weights,
            composed,
            label_weighting_config,
            context=context,
        )

    @staticmethod
    def _enforce_train_weight_support(
        base_weights: NDArray[np.floating],
        label_weights: NDArray[np.floating],
        sample_weights: NDArray[np.floating],
        label_weighting_config: dict[str, Any],
        *,
        context: str,
    ) -> NDArray[np.floating]:
        """Enforce label-weight support on already-composed training weights.

        Kish ``effective_sample_size`` is measured on the ``sample_weights``
        passed in (full-split composed weights pre-pipeline, post-outlier
        surviving weights post-pipeline); ``pivot_equivalent_count`` and
        ``positive_label_weight_fraction`` derive from ``label_weights``.
        """
        policy = cast("LabelWeightSupportPolicy", label_weighting_config["support_policy"])
        summary = summarize_label_weight_support(label_weights, sample_weights)
        reasons: list[str] = []
        min_pivot_equivalent_count = label_weighting_config["min_pivot_equivalent_count"]
        min_positive_label_weight_fraction = label_weighting_config[
            "min_positive_label_weight_fraction"
        ]
        min_effective_sample_size = label_weighting_config["min_effective_sample_size"]
        if summary.pivot_equivalent_count < min_pivot_equivalent_count:
            reasons.append(
                f"pivot_equivalent_count={summary.pivot_equivalent_count} "
                f"< min_pivot_equivalent_count={min_pivot_equivalent_count}"
            )
        if summary.positive_label_weight_fraction < min_positive_label_weight_fraction:
            reasons.append(
                f"positive_label_weight_fraction={summary.positive_label_weight_fraction:.6g} "
                f"< min_positive_label_weight_fraction={min_positive_label_weight_fraction:.6g} "
                f"({summary.positive_label_weight_count}/{summary.total_rows} rows)"
            )
        if summary.effective_sample_size < min_effective_sample_size:
            reasons.append(
                f"effective_sample_size={summary.effective_sample_size:.6g} "
                f"< min_effective_sample_size={min_effective_sample_size:.6g}"
            )
        if reasons:
            return QuickAdapterRegressorV3._apply_support_policy(
                base_weights,
                context=context,
                policy=policy,
                reasons=reasons,
            )
        logger.debug(
            "%s: Label weighting support passed "
            "(pivot_equivalent_count=%d, positive_label_weight_fraction=%.6g, "
            "effective_sample_size=%.6g)",
            context,
            summary.pivot_equivalent_count,
            summary.positive_label_weight_fraction,
            summary.effective_sample_size,
        )
        return sample_weights

    @staticmethod
    def _get_selection_category(method: str) -> str | None:
        for (
            category,
            methods,
        ) in QuickAdapterRegressorV3._SELECTION_CATEGORIES.items():
            if method in methods:
                return category
        return None

    @staticmethod
    def _get_label_p_order_default(distance_metric: str) -> float | None:
        if distance_metric == QuickAdapterRegressorV3._METRIC_MINKOWSKI:
            return 2.0
        elif distance_metric == QuickAdapterRegressorV3._METRIC_POWER_MEAN:
            return 1.0
        return None

    @staticmethod
    def _get_label_density_metric_default(method: DensityMethod) -> str | None:
        if method == QuickAdapterRegressorV3._DENSITY_MEDOID:
            return QuickAdapterRegressorV3._METRIC_EUCLIDEAN
        elif method == QuickAdapterRegressorV3._DENSITY_KNN:
            return QuickAdapterRegressorV3._METRIC_MINKOWSKI
        return None

    @staticmethod
    def _get_label_density_aggregation_param_default(
        aggregation: DensityAggregation,
    ) -> float | None:
        if aggregation == QuickAdapterRegressorV3._DENSITY_AGG_POWER_MEAN:
            return 1.0
        elif aggregation == QuickAdapterRegressorV3._DENSITY_AGG_QUANTILE:
            return 0.5
        return None

    @staticmethod
    def _validate_scalar(
        value: Any,
        *,
        ctx: str,
        mode: ValidationMode,
        predicate: Callable[[float], bool] | None = None,
        constraint: str = "",
    ) -> float | None:
        if value is None:
            return None
        scalar = coerce_finite_float(value)
        if scalar is None:
            msg = f"Invalid {ctx} value {value!r}: must be a finite real number representable as a float"
        elif predicate is not None and (not predicate(value) or not predicate(scalar)):
            msg = f"Invalid {ctx} value {value!r}: {constraint}"
        else:
            return scalar
        if mode == _VALIDATION_NONE:  # "none"
            return None
        if mode == _VALIDATION_RAISE:  # "raise"
            raise ValueError(msg)
        logger.warning(f"{msg}, using default")
        return None

    @staticmethod
    def _validate_minkowski_p(
        p: float | None,
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_RAISE,  # "raise"
    ) -> float | None:
        return QuickAdapterRegressorV3._validate_scalar(
            p, ctx=ctx, mode=mode, predicate=lambda v: v > 0, constraint="must be > 0"
        )

    @staticmethod
    def _prepare_distance_kwargs(
        distance_metric: str,
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
        mode: ValidationMode = _VALIDATION_NONE,  # "none"
        metric_ctx: str = "distance_metric",
        p_ctx: str = "p",
        *,
        reference_matrix: NDArray[np.floating],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}

        if weights is not None:
            validated_metric = QuickAdapterRegressorV3._validate_metric_weights_support(
                distance_metric, ctx=metric_ctx, mode=mode
            )
            if validated_metric is not None:
                kwargs["w"] = weights

        if distance_metric == QuickAdapterRegressorV3._METRIC_MINKOWSKI:
            validated_p = QuickAdapterRegressorV3._validate_minkowski_p(p, ctx=p_ctx, mode=mode)
            if validated_p is not None:
                kwargs["p"] = validated_p

        if distance_metric in QuickAdapterRegressorV3._STANDARDIZED_DISTANCE_METRICS_SET:
            if reference_matrix.shape[0] < 2 or not np.all(np.isfinite(reference_matrix)):
                raise ValueError(
                    "Standardized distances require a finite full front with at least two rows"
                )
            variances = np.var(reference_matrix, axis=0, ddof=1)
            if not np.all(np.isfinite(variances) & (variances > 0)):
                raise ValueError(
                    "Standardized distances require positive active-objective variances"
                )
            if distance_metric == QuickAdapterRegressorV3._DISTANCE_METRICS[5]:
                kwargs["V"] = variances
            else:
                covariance = np.atleast_2d(np.cov(reference_matrix, rowvar=False, ddof=1))
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                floor = eigenvalues[-1] * np.sqrt(np.finfo(float).eps)
                kwargs["VI"] = (eigenvectors / np.maximum(eigenvalues, floor)) @ eigenvectors.T

        return kwargs

    @staticmethod
    def _validate_quantile_q(
        q: float | None,
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_RAISE,  # "raise"
    ) -> float | None:
        return QuickAdapterRegressorV3._validate_scalar(
            q,
            ctx=ctx,
            mode=mode,
            predicate=lambda v: 0.0 <= v <= 1.0,
            constraint="must be in [0, 1]",
        )

    @staticmethod
    def _validate_power_mean_p(
        p: float | None,
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_RAISE,  # "raise"
    ) -> float | None:
        return QuickAdapterRegressorV3._validate_scalar(p, ctx=ctx, mode=mode)

    @staticmethod
    def _validate_metric_weights_support(
        metric: str,
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_WARN,  # "warn"
    ) -> str | None:
        if metric not in QuickAdapterRegressorV3._UNSUPPORTED_WEIGHTS_METRICS_SET:
            return metric

        if mode == _VALIDATION_NONE:  # "none"
            return None

        msg = f"Invalid {ctx} value {metric!r}: does not support custom weights"
        if mode == _VALIDATION_RAISE:  # "raise"
            raise ValueError(msg)
        logger.warning(f"{msg}, using uniform weights")
        return None

    @staticmethod
    def _try_normalize_label_weights(
        weights: Any, n_objectives: int, ctx: str
    ) -> tuple[str | None, NDArray[np.floating] | None]:
        """Return the rejection message, or the normalized weights when valid."""
        if not isinstance(weights, (list, tuple, np.ndarray)):
            return (
                f"Invalid {ctx} {type(weights).__name__!r}: must be a list, tuple, or array",
                None,
            )
        try:
            np_weights = np.asarray(weights, dtype=float)
        except (ValueError, TypeError):
            return f"Invalid {ctx} value: must contain numeric weights", None
        if np_weights.ndim != 1:
            return f"Invalid {ctx}: must be a one-dimensional vector", None
        if np_weights.size != n_objectives:
            return f"Invalid {ctx}: must contain {n_objectives} weights", None
        if not np.all(np.isfinite(np_weights)):
            return f"Invalid {ctx} value: contains non-finite values", None
        if np.any(np_weights < 0):
            return f"Invalid {ctx} value: contains negative values", None
        maximum = np.max(np_weights, initial=0.0)
        if maximum <= 0:
            return f"Invalid {ctx} value: sum is zero", None
        # Scale before summing; never mutate the caller's array.
        normalized = np_weights / maximum
        normalized /= normalized.sum()
        return None, normalized

    @staticmethod
    def _validate_label_weights(
        weights: Any,
        n_objectives: int,
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_RAISE,  # "raise"
    ) -> NDArray[np.floating]:
        if weights is None:
            return np.full(n_objectives, 1.0 / n_objectives)

        error, normalized = QuickAdapterRegressorV3._try_normalize_label_weights(
            weights, n_objectives, ctx
        )
        if normalized is not None:
            return normalized

        if mode == _VALIDATION_RAISE:  # "raise"
            raise ValueError(error)
        if mode == _VALIDATION_WARN:  # "warn"
            logger.warning(f"{error}, using uniform weights")
        return np.full(n_objectives, 1.0 / n_objectives)

    @staticmethod
    def _validate_enum_value(
        value: str,
        valid_set: AbstractSet[str],
        valid_options: tuple[str, ...],
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_RAISE,  # "raise"
        default: str | None = None,
    ) -> str | None:
        if isinstance(value, str) and value in valid_set:
            return value

        if mode == _VALIDATION_NONE:  # "none"
            return default

        msg = enum_error_message(ctx, value, valid_options)
        if mode == _VALIDATION_RAISE:  # "raise"
            raise ValueError(msg)
        logger.warning(f"{msg}, using {default!r}")
        return default

    @staticmethod
    def _validate_label_selection_metric(
        metric: str,
        *,
        ctx: str,
        default: str,
        aggregate_allowed: bool,
        mode: ValidationMode = _VALIDATION_WARN,  # "warn"
    ) -> str:
        if aggregate_allowed:
            valid_metrics = QuickAdapterRegressorV3._LABEL_SELECTION_DISTANCE_METRICS_SET
        else:
            # Cluster/density paths route the metric to SciPy/sklearn APIs
            # (``pairwise_distances``, ``KMeans``, ``KMedoids``, ``NearestNeighbors``)
            # which reject aggregate metrics computed by reduction; restrict the
            # valid set to SciPy-compatible non-probability metrics.
            valid_metrics = QuickAdapterRegressorV3._CLUSTER_DENSITY_DISTANCE_METRICS_SET
        valid_options = tuple(
            candidate
            for candidate in QuickAdapterRegressorV3._DISTANCE_METRICS
            if candidate in valid_metrics
        )
        resolved_metric = QuickAdapterRegressorV3._validate_enum_value(
            metric,
            valid_metrics,
            valid_options,
            ctx=ctx,
            mode=mode,
            default=default,
        )
        return cast("str", resolved_metric)

    @staticmethod
    def _resolve_p_order(
        distance_metric: str,
        label_p_order: float | None,
        *,
        ctx: str,
        mode: ValidationMode = _VALIDATION_RAISE,  # "raise"
    ) -> float | None:
        p = (
            label_p_order
            if label_p_order is not None
            else QuickAdapterRegressorV3._get_label_p_order_default(distance_metric)
        )
        if distance_metric == QuickAdapterRegressorV3._METRIC_MINKOWSKI:
            p = QuickAdapterRegressorV3._validate_minkowski_p(p, ctx=ctx, mode=mode)
        return p

    def _distance_label_method_config(self) -> dict[str, Any]:
        """Parameters shared by the distance-based label selection methods."""
        distance_metric = self.ft_params.get(
            "label_distance_metric",
            QuickAdapterRegressorV3.LABEL_DISTANCE_METRIC_DEFAULT,
        )
        distance_metric = QuickAdapterRegressorV3._validate_label_selection_metric(
            distance_metric,
            ctx="label_distance_metric",
            mode=_VALIDATION_WARN,  # "warn"
            default=QuickAdapterRegressorV3.LABEL_DISTANCE_METRIC_DEFAULT,
            aggregate_allowed=True,
        )
        return {"distance_metric": distance_metric}

    def _cluster_label_method_config(self) -> dict[str, Any]:
        """Parameters shared by the clustering label selection methods."""
        distance_metric = self.ft_params.get(
            "label_cluster_metric",
            QuickAdapterRegressorV3.LABEL_CLUSTER_METRIC_DEFAULT,
        )
        distance_metric = QuickAdapterRegressorV3._validate_label_selection_metric(
            distance_metric,
            ctx="label_cluster_metric",
            mode=_VALIDATION_WARN,  # "warn"
            default=QuickAdapterRegressorV3.LABEL_CLUSTER_METRIC_DEFAULT,
            aggregate_allowed=False,
        )
        config: dict[str, Any] = {"distance_metric": distance_metric}

        selection_method = self.ft_params.get(
            "label_cluster_selection_method",
            QuickAdapterRegressorV3.LABEL_CLUSTER_SELECTION_METHOD_DEFAULT,
        )
        QuickAdapterRegressorV3._validate_enum_value(
            selection_method,
            QuickAdapterRegressorV3._DISTANCE_METHODS_SET,
            QuickAdapterRegressorV3._DISTANCE_METHODS,
            ctx="label_cluster_selection_method",
        )
        config["selection_method"] = selection_method

        trial_selection_method = self.ft_params.get(
            "label_cluster_trial_selection_method",
            QuickAdapterRegressorV3.LABEL_CLUSTER_TRIAL_SELECTION_METHOD_DEFAULT,
        )
        QuickAdapterRegressorV3._validate_enum_value(
            trial_selection_method,
            QuickAdapterRegressorV3._DISTANCE_METHODS_SET,
            QuickAdapterRegressorV3._DISTANCE_METHODS,
            ctx="label_cluster_trial_selection_method",
        )
        config["trial_selection_method"] = trial_selection_method
        return config

    def _density_label_method_config(self, label_method: str) -> dict[str, Any]:
        """Parameters shared by the density-based label selection methods."""
        density_method = cast("DensityMethod", label_method)
        density_metric_default = QuickAdapterRegressorV3._get_label_density_metric_default(
            density_method
        )
        distance_metric = self.ft_params.get(
            "label_density_metric",
            density_metric_default,
        )
        distance_metric = QuickAdapterRegressorV3._validate_label_selection_metric(
            distance_metric,
            ctx="label_density_metric",
            mode=_VALIDATION_WARN,  # "warn"
            default=density_metric_default,
            aggregate_allowed=False,
        )
        config: dict[str, Any] = {"distance_metric": distance_metric}

        if density_method != QuickAdapterRegressorV3._DENSITY_KNN:
            return config

        aggregation = cast(
            "DensityAggregation",
            self.ft_params.get(
                "label_density_aggregation",
                QuickAdapterRegressorV3.LABEL_DENSITY_AGGREGATION_DEFAULT,
            ),
        )
        QuickAdapterRegressorV3._validate_enum_value(
            aggregation,
            QuickAdapterRegressorV3._DENSITY_AGGREGATIONS_SET,
            QuickAdapterRegressorV3._DENSITY_AGGREGATIONS,
            ctx="label_density_aggregation",
        )
        config["aggregation"] = aggregation

        n_neighbors = self.ft_params.get(
            "label_density_n_neighbors",
            QuickAdapterRegressorV3.LABEL_DENSITY_N_NEIGHBORS_DEFAULT,
        )
        validator = _NumericValidator(min_value=1, require_int=True)
        if not validator(n_neighbors):
            raise ValueError(
                f"Invalid label_density_n_neighbors value {n_neighbors!r}: "
                f"{validator.message('label_density_n_neighbors')}"
            )
        config["n_neighbors"] = n_neighbors

        aggregation_param = self.ft_params.get(
            "label_density_aggregation_param",
            QuickAdapterRegressorV3._get_label_density_aggregation_param_default(aggregation),
        )

        if aggregation_param is not None:
            if aggregation == QuickAdapterRegressorV3._DENSITY_AGG_QUANTILE:
                aggregation_param = QuickAdapterRegressorV3._validate_quantile_q(
                    aggregation_param,
                    ctx="label_density_aggregation_param",
                )
            elif aggregation == QuickAdapterRegressorV3._DENSITY_AGG_POWER_MEAN:
                aggregation_param = QuickAdapterRegressorV3._validate_power_mean_p(
                    aggregation_param,
                    ctx="label_density_aggregation_param",
                )

        config["aggregation_param"] = aggregation_param
        return config

    def _resolve_label_method_config(self, label_method: str) -> dict[str, Any]:
        QuickAdapterRegressorV3._validate_enum_value(
            label_method,
            QuickAdapterRegressorV3._SELECTION_METHODS_SET,
            QuickAdapterRegressorV3._SELECTION_METHODS,
            ctx="label_method",
            mode=_VALIDATION_RAISE,  # "raise"
        )

        category = QuickAdapterRegressorV3._get_selection_category(label_method)
        config: dict[str, Any] = {
            "category": category,
            "method": label_method,
        }

        if category == QuickAdapterRegressorV3._CATEGORY_DISTANCE:
            config.update(self._distance_label_method_config())
        elif category == QuickAdapterRegressorV3._CATEGORY_CLUSTER:
            config.update(self._cluster_label_method_config())
        elif category == QuickAdapterRegressorV3._CATEGORY_DENSITY:
            config.update(self._density_label_method_config(label_method))

        return config

    _CONFIG_KEY_TO_TUNABLE_SUFFIX: Final[dict[str, str]] = {
        "distance_metric": "metric",
    }

    @staticmethod
    def _log_label_method_config(config: dict[str, Any]) -> None:
        category = config.get("category", "")
        for key, value in config.items():
            if key in ("category", "method"):
                continue
            suffix = QuickAdapterRegressorV3._CONFIG_KEY_TO_TUNABLE_SUFFIX.get(key, key)
            tunable_name = f"label_{category}_{suffix}"
            formatted_value = format_number(value) if isinstance(value, float) else value
            logger.info(f"  {tunable_name}: {formatted_value}")

    def _optuna_label_selection_metadata(self) -> dict[str, Any]:
        """Build the label-namespace selection metadata for ``set_user_attr``.

        Must return JSON-serializable values only (str/int/float/bool/None
        and nested dicts/lists thereof); the dict-equality check at
        ``optuna_create_study`` (idempotent ``set_user_attr`` write) breaks
        on numpy arrays.
        """
        label_method = self.ft_params.get(
            "label_method", QuickAdapterRegressorV3.LABEL_METHOD_DEFAULT
        )
        label_weights = self.ft_params.get("label_weights")
        label_p_order = self.ft_params.get("label_p_order")
        if label_weights is not None and not all(np.isfinite(float(w)) for w in label_weights):
            raise ValueError(f"label_weights contains non-finite values: {label_weights!r}")
        label_p_order = QuickAdapterRegressorV3._validate_scalar(
            label_p_order,
            ctx="label_p_order",
            mode=_VALIDATION_RAISE,  # "raise"
        )
        return {
            "schema_version": _OPTUNA_LABEL_SELECTION_SCHEMA_VERSION,
            "method_config": self._resolve_label_method_config(label_method),
            "label_weights": (
                [float(w) for w in label_weights] if label_weights is not None else None
            ),
            "label_p_order": label_p_order,
        }

    @cached_property
    def _optuna_config(self) -> dict[str, Any]:
        optuna_default_config = {
            "enabled": False,
            "n_jobs": QuickAdapterRegressorV3.OPTUNA_N_JOBS_DEFAULT,
            "sampler": QuickAdapterRegressorV3._OPTUNA_HPO_SAMPLERS.tpe,
            "storage": QuickAdapterRegressorV3._STORAGE_FILE,
            "continuous": True,
            "warm_start": True,
            "n_startup_trials": QuickAdapterRegressorV3.OPTUNA_N_STARTUP_TRIALS_DEFAULT,
            "n_trials": QuickAdapterRegressorV3.OPTUNA_N_TRIALS_DEFAULT,
            "timeout": QuickAdapterRegressorV3.OPTUNA_TIMEOUT_DEFAULT,
            "label_sampler": QuickAdapterRegressorV3._OPTUNA_LABEL_SAMPLERS.auto,
            "label_candles_step": QuickAdapterRegressorV3.OPTUNA_LABEL_CANDLES_STEP_DEFAULT,
            "space_reduction": QuickAdapterRegressorV3.OPTUNA_SPACE_REDUCTION_DEFAULT,
            "space_fraction": QuickAdapterRegressorV3.OPTUNA_SPACE_FRACTION_DEFAULT,
            "min_resource": QuickAdapterRegressorV3.OPTUNA_MIN_RESOURCE_DEFAULT,
            "seed": QuickAdapterRegressorV3.OPTUNA_SEED_DEFAULT,
            "reset_label_study_on_schema_mismatch": (
                QuickAdapterRegressorV3.OPTUNA_RESET_LABEL_STUDY_ON_SCHEMA_MISMATCH_DEFAULT
            ),
            "vary_model_seed_by_trial": (
                QuickAdapterRegressorV3.OPTUNA_VARY_MODEL_SEED_BY_TRIAL_DEFAULT
            ),
        }
        optuna_hyperopt = self.config.get("freqai", {}).get("optuna_hyperopt", {})
        optuna_config = {
            **optuna_default_config,
            **optuna_hyperopt,
        }
        for option in QuickAdapterRegressorV3._OPTUNA_BOOL_OPTIONS:
            require_bool(
                optuna_config[option],
                option,
                context=QuickAdapterRegressorV3._OPTUNA_HYPEROPT_CONTEXT,
            )
        for option, (
            minimum,
            maximum,
        ) in QuickAdapterRegressorV3._OPTUNA_INT_OPTION_BOUNDS.items():
            require_numeric(
                optuna_config[option],
                option,
                context=QuickAdapterRegressorV3._OPTUNA_HYPEROPT_CONTEXT,
                minimum=minimum,
                maximum=maximum,
                require_int=True,
            )
        require_numeric(
            optuna_config["space_fraction"],
            "space_fraction",
            context=QuickAdapterRegressorV3._OPTUNA_HYPEROPT_CONTEXT,
            minimum=0,
            maximum=1,
        )
        return optuna_config

    @property
    def _min_label_period_candles(self) -> int:
        return self.ft_params.get(
            "min_label_period_candles",
            DEFAULT_MIN_LABEL_PERIOD_CANDLES,
        )

    @property
    def _max_label_period_candles(self) -> int:
        return self.ft_params.get(
            "max_label_period_candles",
            DEFAULT_MAX_LABEL_PERIOD_CANDLES,
        )

    @property
    def _min_label_natr_multiplier(self) -> float:
        return self.ft_params.get(
            "min_label_natr_multiplier",
            DEFAULT_MIN_LABEL_NATR_MULTIPLIER,
        )

    @property
    def _max_label_natr_multiplier(self) -> float:
        return self.ft_params.get(
            "max_label_natr_multiplier",
            DEFAULT_MAX_LABEL_NATR_MULTIPLIER,
        )

    @cached_property
    def _label_frequency_candles(self) -> int:
        default_label_frequency_candles = max(2, 2 * len(self.pairs))

        label_frequency_candles = self.ft_params.get("label_frequency_candles")

        if label_frequency_candles is None:
            label_frequency_candles = default_label_frequency_candles
        elif isinstance(label_frequency_candles, str):
            if label_frequency_candles == "auto":
                label_frequency_candles = default_label_frequency_candles
            else:
                logger.warning(
                    f"Invalid label_frequency_candles value {label_frequency_candles!r}: only 'auto' is supported for string values, using default {default_label_frequency_candles!r}"
                )
                label_frequency_candles = default_label_frequency_candles
        elif isinstance(label_frequency_candles, (int, float)):
            if label_frequency_candles >= 2 and label_frequency_candles <= 10000:
                label_frequency_candles = int(label_frequency_candles)
            else:
                logger.warning(
                    f"Invalid label_frequency_candles value {label_frequency_candles!r}: must be in range [2, 10000], using default {default_label_frequency_candles!r}"
                )
                label_frequency_candles = default_label_frequency_candles
        else:
            logger.warning(
                f"Invalid label_frequency_candles value {label_frequency_candles!r}: expected int, float, or 'auto', using default {default_label_frequency_candles!r}"
            )
            label_frequency_candles = default_label_frequency_candles

        return label_frequency_candles

    @cached_property
    def label_weighting(self) -> dict[str, Any]:
        return get_label_weighting_config(self.freqai_info.get("label_weighting"), logger)

    @cached_property
    def label_pipeline(self) -> dict[str, Any]:
        return get_label_pipeline_config(self.freqai_info.get("label_pipeline"), logger)

    @cached_property
    def label_prediction(self) -> dict[str, Any]:
        return get_label_prediction_config(self.freqai_info.get("label_prediction"), logger)

    @cached_property
    def _label_defaults(self) -> tuple[int, float]:
        return get_label_defaults(self.ft_params, logger)

    @cached_property
    def _causal_mode(self) -> bool:
        return get_causal_mode(self.ft_params, logger)

    def _label_horizon_candles(
        self, pair: str | None = None, *, warning_messages: set[str] | None = None
    ) -> int:
        config = self.ft_params
        if pair is not None:
            label_params = self.get_optuna_params(pair, _OPTUNA_NAMESPACES.label)
            config = {**config, **label_params}
        return get_label_horizon_candles(config, logger, warning_messages=warning_messages)

    @staticmethod
    def _validate_model_configuration(pairs: list[str] | None, freqai_info: dict[str, Any]) -> None:
        """Require a pair whitelist and a non-empty FreqAI identifier."""
        if not pairs:
            raise ValueError(
                "Invalid configuration: 'pair_whitelist' must be defined in exchange section and StaticPairList must be configured in pairlists"
            )
        identifier = freqai_info.get("identifier")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(
                "Invalid freqai configuration: 'identifier' must be a non-empty string"
            )

    @property
    def _optuna_label_candle_pool_full(self) -> list[int]:
        label_frequency_candles = self._label_frequency_candles
        cache_key = label_frequency_candles
        if cache_key not in self._optuna_label_candle_pool_full_cache:
            half_label_frequency_candles = int(label_frequency_candles / 2)
            self._optuna_label_candle_pool_full_cache[cache_key] = [
                max(1, label_frequency_candles + offset)
                for offset in range(-half_label_frequency_candles, half_label_frequency_candles + 1)
            ]
        return copy.deepcopy(self._optuna_label_candle_pool_full_cache[cache_key])

    def __init__(self, config: dict[str, Any], *args, **kwargs):
        if archived := _get_native_archive_strategy_file(config):
            raise ValueError(
                f"Backtest replay [{config['strategy']}]: {archived.name!r} does not preserve "
                "QuickAdapter helper modules; archived replay is unsupported. "
                "Use current-strategy charts with the intended project revision instead"
            )
        migrate_config(config, logger)
        normalize_fit_live_predictions_config(config, logger)
        super().__init__(config, *args, **kwargs)
        self._fit_live_predictions_candles: int = get_fit_live_predictions_candles(
            self.freqai_info, logger
        )
        self.pairs: list[str] = self.config.get("exchange", {}).get("pair_whitelist")
        QuickAdapterRegressorV3._validate_model_configuration(self.pairs, self.freqai_info)
        self._optuna_hyperopt: bool | None = (
            self.freqai_info.get("enabled", False)
            and self._optuna_config.get("enabled")
            and self.data_split_parameters.get("test_size", QuickAdapterRegressorV3._TEST_SIZE) != 0
        )
        self._optuna_hp_value: dict[str, float] = {}
        self._holdout_rmse: dict[str, float] = {}
        self._session_fitted_pairs: set[str] = set()
        self._metric_model_identity: dict[str, tuple[str, str]] = {}
        self._loaded_holdout_rmse: dict[str, float | None] = {}
        self._backtest_calibration_starts: dict[str, str] = {}
        self._backtest_current_metrics: dict[str, dict[str, Any]] = {}
        self._calibration_current_candles: dict[str, pd.Timestamp] = {}
        self._optuna_label_values: dict[str, list[float | int]] = {}
        self._optuna_hp_params: dict[str, dict[str, Any]] = {}
        self._optuna_label_params: dict[str, dict[str, Any]] = {}
        self._optuna_label_candle_pool_full_cache: dict[int, list[int]] = {}
        self._optuna_label_shuffle_rng = random.Random(self._optuna_config["seed"])
        self._optuna_label_candle_pool: list[int] = []
        if self._optuna_hyperopt:
            self.init_optuna_label_candle_pool()
        self._optuna_label_candle: dict[str, int] = {}
        self._optuna_label_candles: dict[str, int] = {}
        self._optuna_label_incremented_pairs: list[str] = []
        default_label_period_candles, default_label_natr_multiplier = self._label_defaults
        # ``self.live`` is unset until ``IFreqaiModel.start()``, so derive trade-mode
        # from the configured runmode here.
        trade_mode = self.config.get("runmode") in TRADE_MODES
        for pair in self.pairs:
            self._optuna_hp_value[pair] = -1
            self._holdout_rmse[pair] = np.inf
            self._optuna_label_values[pair] = [
                -1
            ] * QuickAdapterRegressorV3._OPTUNA_LABEL_N_OBJECTIVES
            self._optuna_hp_params[pair] = (
                self.optuna_load_best_params(pair, _OPTUNA_NAMESPACES.hp) if trade_mode else None
            ) or {}
            configured_label_params = {
                "label_period_candles": self.ft_params.get(
                    "label_period_candles",
                    default_label_period_candles,
                ),
                "label_natr_multiplier": float(
                    self.ft_params.get(
                        "label_natr_multiplier",
                        default_label_natr_multiplier,
                    )
                ),
            }
            self._optuna_label_params[pair] = (
                self.optuna_load_best_params(pair, _OPTUNA_NAMESPACES.label) if trade_mode else None
            ) or configured_label_params
            if self._optuna_hyperopt:
                self.set_optuna_label_candle(pair)
            self._optuna_label_candles[pair] = 0

        self.regressor: Regressor = self.freqai_info.get("regressor", DEFAULT_REGRESSOR)
        if self.regressor not in set(REGRESSORS):
            logger.warning(
                "%s, using default %r",
                enum_error_message("freqai.regressor", self.regressor, REGRESSORS),
                DEFAULT_REGRESSOR,
            )
            self.regressor = DEFAULT_REGRESSOR
            self.freqai_info["regressor"] = self.regressor
        self._backtest_config = copy.deepcopy(self.freqai_info)
        self._install_prediction_transport()
        self._log_model_configuration()

    def _log_model_configuration(self) -> None:
        lines = self._identity_split_log_lines()
        optuna = self._optuna_summary_log_context()
        lines += optuna["lines"]
        for level, message in lines:
            logger.log(level, message)

        # Resolve the label config only once the activation lines are on record.
        optuna = self._resolve_optuna_summary(optuna)
        # Label method details are logged only when HPO is active; resolving and
        # validating the configured schema above stays unconditional.
        if self._optuna_hyperopt:
            QuickAdapterRegressorV3._log_label_method_config(optuna["label_config"])
            detail_lines = self._optuna_label_detail_log_lines(optuna)
        else:
            detail_lines = []
        for helper in (
            lambda: detail_lines,
            self._label_pipeline_log_lines,
            self._label_parameter_log_lines,
            self._feature_parameter_log_lines,
        ):
            for level, message in helper():
                logger.log(level, message)

    def _identity_split_log_lines(self) -> list[tuple[int, str]]:
        """Build identity, data-split, ordering and training configuration lines."""
        split_parameters = self.data_split_parameters
        split_method = split_parameters.get(
            "method", QuickAdapterRegressorV3.DATA_SPLIT_METHOD_DEFAULT
        )
        lines: list[tuple[int, str]] = [
            (logging.INFO, "=" * 60),
            (logging.INFO, "QuickAdapterRegressor Model Configuration"),
            (logging.INFO, "=" * 60),
            (logging.INFO, f"Model Version: {self.version}"),
            (logging.INFO, f"Regressor: {self.regressor}"),
            (logging.INFO, "Data Split:"),
            (logging.INFO, f"  method: {split_method}"),
        ]
        if split_method == QuickAdapterRegressorV3._DATA_SPLIT_TIMESERIES:
            lines += self._timeseries_split_log_lines(split_parameters)
        else:
            lines.append(
                (
                    logging.INFO,
                    f"  test_size: {format_number(split_parameters.get('test_size', QuickAdapterRegressorV3._TEST_SIZE))}",
                )
            )
            for key in ("train_size", "random_state", "stratify"):
                if key in split_parameters:
                    lines.append((logging.INFO, f"  {key}: {split_parameters[key]}"))
        lines.append(
            (
                logging.INFO,
                f"  validation_size: {format_number(self._get_validation_size())}",
            )
        )
        lines += [
            (logging.INFO, "Causality and Ordering:"),
            (logging.INFO, f"  causal_mode: {self._causal_mode}"),
            (logging.INFO, f"  shuffle: {split_parameters.get('shuffle', False)}"),
            (
                logging.INFO,
                f"  shuffle_after_split: {self.ft_params.get('shuffle_after_split', False)}",
            ),
            (
                logging.INFO,
                f"  reverse_train_test_order: {self.ft_params.get('reverse_train_test_order', False)}",
            ),
            (logging.INFO, "Training:"),
            (logging.INFO, f"  continual_learning: {self.continual_learning}"),
            (logging.INFO, "Configured Model Training Overrides:"),
            (
                logging.INFO,
                "  These overrides are not final fitted, HPO-selected or refit parameters.",
            ),
            (
                logging.INFO,
                f"  model_training_parameters: {format_dict(self.model_training_parameters, style=_FORMAT_STYLE_DICT)}",
            ),
        ]
        return lines

    def _timeseries_split_log_lines(
        self, split_parameters: dict[str, Any]
    ) -> list[tuple[int, str]]:
        """Build the timeseries-specific split lines, including automatic gap."""
        test_size = split_parameters.get("test_size")
        lines = [
            (
                logging.INFO,
                f"  test_size: {format_number(test_size) if test_size is not None else 'dynamic (dataset size and n_splits)'}",
            ),
            (
                logging.INFO,
                f"  n_splits: {split_parameters.get('n_splits', QuickAdapterRegressorV3.TIMESERIES_N_SPLITS_DEFAULT)}",
            ),
        ]
        gap = split_parameters.get("gap")
        if gap is None:
            gap = QuickAdapterRegressorV3.TIMESERIES_GAP_DEFAULT
        if gap == 0:
            gap_source = "label_horizon_candles" if self._causal_mode else "label_period_candles"
            lines.append(
                (
                    logging.INFO,
                    f"  gap: automatic from per-pair {gap_source} (deferred until training)",
                )
            )
        else:
            lines.append((logging.INFO, f"  gap: {gap}"))
        lines.append(
            (
                logging.INFO,
                f"  max_train_size: {split_parameters.get('max_train_size', QuickAdapterRegressorV3.TIMESERIES_MAX_TRAIN_SIZE_DEFAULT)}",
            )
        )
        return lines

    def _optuna_summary_log_context(
        self,
    ) -> dict[str, Any]:
        """Build Optuna activation lines and an empty label config context."""
        optuna_config = self._optuna_config
        lines: list[tuple[int, str]] = [
            (logging.INFO, "Optuna Hyperopt:"),
            (logging.INFO, f"  enabled: {optuna_config.get('enabled')}"),
            (logging.INFO, f"  active: {bool(self._optuna_hyperopt)}"),
        ]
        label_method = self.ft_params.get(
            "label_method", QuickAdapterRegressorV3.LABEL_METHOD_DEFAULT
        )

        if not self._optuna_hyperopt:
            if not optuna_config.get("enabled"):
                inactive_reason = "configuration disabled"
            elif not self.freqai_info.get("enabled", False):
                inactive_reason = "FreqAI disabled"
            else:
                inactive_reason = "zero validation/holdout size"
            lines.append((logging.INFO, f"  inactive_reason: {inactive_reason}"))
        else:
            lines += [
                (logging.INFO, f"  n_jobs: {optuna_config.get('n_jobs')}"),
                (logging.INFO, f"  sampler: {optuna_config.get('sampler')}"),
                (logging.INFO, f"  storage: {optuna_config.get('storage')}"),
                (logging.INFO, f"  continuous: {optuna_config.get('continuous')}"),
                (logging.INFO, f"  warm_start: {optuna_config.get('warm_start')}"),
                (logging.INFO, f"  n_startup_trials: {optuna_config.get('n_startup_trials')}"),
                (logging.INFO, f"  n_trials: {optuna_config.get('n_trials')}"),
                (logging.INFO, f"  timeout: {optuna_config.get('timeout')}"),
                (logging.INFO, f"  space_reduction: {optuna_config.get('space_reduction')}"),
                (
                    logging.INFO,
                    f"  space_fraction: {format_number(optuna_config.get('space_fraction'))}",
                ),
                (logging.INFO, f"  min_resource: {optuna_config.get('min_resource')}"),
                (logging.INFO, f"  seed: {optuna_config.get('seed')}"),
                (
                    logging.INFO,
                    "  reset_label_study_on_schema_mismatch: "
                    f"{optuna_config.get('reset_label_study_on_schema_mismatch')}",
                ),
                (
                    logging.INFO,
                    f"  vary_model_seed_by_trial: {optuna_config.get('vary_model_seed_by_trial')}",
                ),
                (logging.INFO, f"  label_sampler: {optuna_config.get('label_sampler')}"),
                (
                    logging.INFO,
                    f"  label_candles_step: {optuna_config.get('label_candles_step')}",
                ),
                (logging.INFO, f"  label_method: {label_method}"),
            ]
        return {
            "lines": lines,
            "label_config": {},
            "formatted_label_weights": None,
            "label_p_order": None,
        }

    def _resolve_optuna_summary(self, context: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of the context with the label method config resolved."""
        optuna_config = self._optuna_config
        label_method = self.ft_params.get(
            "label_method", QuickAdapterRegressorV3.LABEL_METHOD_DEFAULT
        )
        label_config: dict[str, Any] = {}
        formatted_label_weights = None
        label_p_order = None
        label_p_order_config = self.ft_params.get("label_p_order")
        # Preserve the configured-enabled validation boundary even when HPO is inactive.
        if optuna_config.get("enabled"):
            label_config = self._resolve_label_method_config(label_method)
            label_weights = self.ft_params.get("label_weights")
            if label_weights is not None:
                formatted_label_weights = [format_number(w) for w in label_weights]
            if label_p_order_config is not None:
                label_p_order = float(label_p_order_config)
        return {
            **context,
            "label_config": label_config,
            "formatted_label_weights": formatted_label_weights,
            "label_p_order": label_p_order,
        }

    def _optuna_label_detail_log_lines(self, context: dict[str, Any]) -> list[tuple[int, str]]:
        """Build label detail lines; the caller invokes this only when HPO is active."""
        lines: list[tuple[int, str]] = []
        label_config = context["label_config"]
        formatted_label_weights = context["formatted_label_weights"]
        label_p_order = context["label_p_order"]
        if formatted_label_weights is not None:
            lines.append((logging.INFO, f"  label_weights: [{', '.join(formatted_label_weights)}]"))
        else:
            lines.append(
                (
                    logging.INFO,
                    "  label_weights: [1.0, ...] * n_objectives, l1 normalized (default)",
                )
            )
        if label_p_order is not None:
            lines.append((logging.INFO, f"  label_p_order: {format_number(label_p_order)}"))
        else:
            distance_metric = label_config["distance_metric"]
            if distance_metric in {
                QuickAdapterRegressorV3._METRIC_MINKOWSKI,
                QuickAdapterRegressorV3._METRIC_POWER_MEAN,
            }:
                label_p_order_default = QuickAdapterRegressorV3._get_label_p_order_default(
                    distance_metric
                )
                lines.append(
                    (
                        logging.INFO,
                        f"  label_p_order: {format_number(label_p_order_default)} (default for {distance_metric})",
                    )
                )
        return lines

    def _label_pipeline_log_lines(self) -> list[tuple[int, str]]:
        """Build per-label pipeline and prediction configuration lines."""
        lines: list[tuple[int, str]] = []
        label_pipeline = self.label_pipeline
        label_prediction = self.label_prediction
        for label_col in LABEL_COLUMNS:
            lines.append((logging.INFO, f"Label [{label_col}]:"))
            col_pipeline = get_label_column_config(
                label_col, label_pipeline["default"], label_pipeline["columns"]
            )
            lines.append((logging.INFO, "  Pipeline:"))
            lines.append((logging.INFO, f"    standardization: {col_pipeline['standardization']}"))
            if col_pipeline["standardization"] == STANDARDIZATION_TYPES[2]:  # "robust"
                lines.append(
                    (
                        logging.INFO,
                        f"    robust_quantiles: ({format_number(col_pipeline['robust_quantiles'][0])}, {format_number(col_pipeline['robust_quantiles'][1])})",
                    )
                )
            elif col_pipeline["standardization"] == STANDARDIZATION_TYPES[3]:  # "mmad"
                lines.append(
                    (
                        logging.INFO,
                        f"    mmad_scaling_factor: {format_number(col_pipeline['mmad_scaling_factor'])}",
                    )
                )
            lines.append((logging.INFO, f"    normalization: {col_pipeline['normalization']}"))
            if col_pipeline["normalization"] == NORMALIZATION_TYPES[1]:  # "minmax"
                lines.append(
                    (
                        logging.INFO,
                        f"    minmax_range: ({format_number(col_pipeline['minmax_range'][0])}, {format_number(col_pipeline['minmax_range'][1])})",
                    )
                )
            elif col_pipeline["normalization"] == NORMALIZATION_TYPES[2]:  # "sigmoid"
                lines.append(
                    (
                        logging.INFO,
                        f"    sigmoid_scale: {format_number(col_pipeline['sigmoid_scale'])}",
                    )
                )
            lines.append((logging.INFO, f"    gamma: {format_number(col_pipeline['gamma'])}"))
            col_prediction = get_label_column_config(
                label_col, label_prediction["default"], label_prediction["columns"]
            )
            lines.append((logging.INFO, "  Prediction:"))
            lines.append((logging.INFO, f"    method: {col_prediction['method']}"))
            if col_prediction["method"] == PREDICTION_METHODS[1]:  # "thresholding"
                lines += QuickAdapterRegressorV3._thresholding_prediction_lines(col_prediction)
            if col_prediction["method"] == PREDICTION_METHODS[0]:  # "none"
                lines.append(
                    (
                        logging.WARNING,
                        f"  Prediction method is 'none' for label [{label_col}]: "
                        f"minima_threshold/maxima_threshold will not be computed and "
                        f"entry signals based on them will never trigger.",
                    )
                )
        return lines

    @staticmethod
    def _thresholding_prediction_lines(
        col_prediction: dict[str, Any],
    ) -> list[tuple[int, str]]:
        """Build thresholding prediction detail lines for one label."""
        lines = [
            (logging.INFO, f"    selection_method: {col_prediction['selection_method']}"),
            (logging.INFO, f"    threshold_method: {col_prediction['threshold_method']}"),
            (
                logging.INFO,
                f"    outlier_quantile: {format_number(col_prediction['outlier_quantile'])}",
            ),
        ]
        if col_prediction["threshold_method"] == CUSTOM_THRESHOLD_METHODS[1]:
            lines.append(
                (
                    logging.INFO,
                    f"    soft_extremum_alpha: {format_number(col_prediction['soft_extremum_alpha'])}",
                )
            )
        if col_prediction["selection_method"] in EXTREMA_SELECTION_METHODS[:2]:
            lines.append(
                (
                    logging.INFO,
                    f"    keep_fraction: {format_number(col_prediction['keep_fraction'])}",
                )
            )
        return lines

    def _label_parameter_log_lines(self) -> Iterator[tuple[int, str]]:
        """Yield label parameter lines, resolving horizons in pair order."""
        yield (logging.INFO, "Label Parameters:")
        yield (
            logging.INFO,
            f"  fit_live_predictions_candles: {self._fit_live_predictions_candles}",
        )
        horizon_warning_messages: set[str] = set()
        for pair in self.pairs:
            params = self.get_optuna_params(pair, _OPTUNA_NAMESPACES.label)
            horizon = self._label_horizon_candles(pair, warning_messages=horizon_warning_messages)
            yield (
                logging.INFO,
                f"  {pair}: label_period_candles={params.get('label_period_candles')}, "
                f"label_natr_multiplier={format_number(params.get('label_natr_multiplier'))}, "
                f"label_horizon_candles={horizon} (resolved at startup)",
            )
        if self._optuna_hyperopt:
            yield (logging.INFO, "Label Hyperparameters:")
            yield (
                logging.INFO,
                f"  label_frequency_candles: {self._label_frequency_candles}",
            )
            yield (
                logging.INFO,
                f"  min_label_period_candles: {self._min_label_period_candles}",
            )
            yield (
                logging.INFO,
                f"  max_label_period_candles: {self._max_label_period_candles}",
            )
            yield (
                logging.INFO,
                f"  min_label_natr_multiplier: {format_number(self._min_label_natr_multiplier)}",
            )
            yield (
                logging.INFO,
                f"  max_label_natr_multiplier: {format_number(self._max_label_natr_multiplier)}",
            )

    def _feature_parameter_log_lines(self) -> list[tuple[int, str]]:
        """Build feature scaler/range lines and the closing separator."""
        scaler = self.ft_params.get("scaler", QuickAdapterRegressorV3.SCALER_DEFAULT)
        feature_range = self.ft_params.get("range", QuickAdapterRegressorV3.RANGE_DEFAULT)
        # Preserve range resolution independently of whether the selected scaler uses it.
        formatted_feature_range = (
            f"  range: ({format_number(feature_range[0])}, {format_number(feature_range[1])})"
        )
        lines = [
            (logging.INFO, "Feature Parameters:"),
            (logging.INFO, f"  scaler: {scaler}"),
        ]
        if scaler == QuickAdapterRegressorV3.SCALER_DEFAULT:  # "minmax"
            lines.append((logging.INFO, formatted_feature_range))
        lines.append((logging.INFO, "=" * 60))
        return lines

    def _resolve_optuna_store(
        self, namespace: OptunaNamespace, stores: dict[OptunaNamespace, Any]
    ) -> Any:
        if namespace not in stores:
            raise ValueError(enum_error_message("namespace", namespace, tuple(stores)))
        return stores[namespace]

    def get_optuna_params(self, pair: str, namespace: OptunaNamespace) -> dict[str, Any]:
        store = self._resolve_optuna_store(
            namespace,
            {
                _OPTUNA_NAMESPACES.hp: self._optuna_hp_params,
                _OPTUNA_NAMESPACES.label: self._optuna_label_params,
            },
        )
        return store.get(pair, {})

    def set_optuna_params(
        self, pair: str, namespace: OptunaNamespace, params: dict[str, Any]
    ) -> None:
        store = self._resolve_optuna_store(
            namespace,
            {
                _OPTUNA_NAMESPACES.hp: self._optuna_hp_params,
                _OPTUNA_NAMESPACES.label: self._optuna_label_params,
            },
        )
        store[pair] = params

    def get_optuna_value(self, pair: str, namespace: OptunaNamespace) -> float:
        store = self._resolve_optuna_store(
            namespace, {_OPTUNA_NAMESPACES.hp: self._optuna_hp_value}
        )
        return store.get(pair, np.nan)

    def set_optuna_value(self, pair: str, namespace: OptunaNamespace, value: float) -> None:
        store = self._resolve_optuna_store(
            namespace, {_OPTUNA_NAMESPACES.hp: self._optuna_hp_value}
        )
        store[pair] = value

    def get_optuna_values(self, pair: str, namespace: OptunaNamespace) -> list[float | int]:
        store = self._resolve_optuna_store(
            namespace, {_OPTUNA_NAMESPACES.label: self._optuna_label_values}
        )
        return store.get(pair, [np.nan] * QuickAdapterRegressorV3._OPTUNA_LABEL_N_OBJECTIVES)

    def set_optuna_values(
        self, pair: str, namespace: OptunaNamespace, values: list[float | int]
    ) -> None:
        store = self._resolve_optuna_store(
            namespace, {_OPTUNA_NAMESPACES.label: self._optuna_label_values}
        )
        store[pair] = values

    def init_optuna_label_candle_pool(self) -> None:
        optuna_label_candle_pool_full = self._optuna_label_candle_pool_full
        if len(optuna_label_candle_pool_full) == 0:
            raise RuntimeError(
                "Failed to initialize optuna label candle pool: initial pool is empty"
            )
        self._optuna_label_candle_pool = optuna_label_candle_pool_full
        self._optuna_label_shuffle_rng.shuffle(self._optuna_label_candle_pool)
        if len(self._optuna_label_candle_pool) == 0:
            raise RuntimeError(
                "Failed to initialize optuna label candle pool: pool became empty after shuffle"
            )

    def _exclude_pending_candle_counts(self, pair: str, pool: list[int]) -> None:
        """Remove other pairs' pending counts from the candidate pool."""
        for p in self.pairs:
            if p == pair:
                continue
            optuna_label_candle = self._optuna_label_candle.get(p)
            optuna_label_candles = self._optuna_label_candles.get(p)
            if optuna_label_candle is not None and optuna_label_candles is not None:
                if (
                    self._optuna_label_incremented_pairs
                    and p not in self._optuna_label_incremented_pairs
                ):
                    optuna_label_candles += 1
                remaining_candles = optuna_label_candle - optuna_label_candles
                if remaining_candles in pool:
                    pool.remove(remaining_candles)

    def _replenish_candle_pool(self) -> None:
        """Refill the pool from the full set minus live and pending candles."""
        optuna_label_available_candles = (
            set(self._optuna_label_candle_pool_full)
            - set(self._optuna_label_candle_pool)
            - set(self._optuna_label_candle.values())
        )
        if len(optuna_label_available_candles) > 0:
            self._optuna_label_candle_pool.extend(sorted(optuna_label_available_candles))
            self._optuna_label_shuffle_rng.shuffle(self._optuna_label_candle_pool)

    def set_optuna_label_candle(self, pair: str) -> None:
        if len(self._optuna_label_candle_pool) == 0:
            logger.warning(f"[{pair}] Optuna label candle pool is empty, reinitializing")
            logger.debug(
                f"[{pair}] Optuna label candle pool state: "
                f"pool={self._optuna_label_candle_pool}, "
                f"pool_full={self._optuna_label_candle_pool_full}, "
                f"candle={list(self._optuna_label_candle.values())}, "
                f"candles={list(self._optuna_label_candles.values())}, "
                f"incremented_pairs={self._optuna_label_incremented_pairs}"
            )
            self.init_optuna_label_candle_pool()
        optuna_label_candle_pool = copy.deepcopy(self._optuna_label_candle_pool)
        self._exclude_pending_candle_counts(pair, optuna_label_candle_pool)
        optuna_label_candle = (
            optuna_label_candle_pool[-1]
            if optuna_label_candle_pool
            else self._optuna_label_candle_pool[-1]
        )
        self._optuna_label_candle[pair] = optuna_label_candle
        self._optuna_label_candle_pool.remove(optuna_label_candle)
        self._replenish_candle_pool()

    @staticmethod
    def _coerce_holdout_rmse(value: Any) -> float:
        """Keep genuine zero error; negative, missing and non-finite scores are unavailable."""
        score = coerce_finite_float(value)
        return score if score is not None and value >= 0 else np.inf

    @staticmethod
    def _kitchen_model_identity(dk: FreqaiDataKitchen) -> tuple[str, str]:
        return str(getattr(dk, "data_path", "")), str(getattr(dk, "model_filename", ""))

    def _capture_model_metric(self, dk: FreqaiDataKitchen, pair: str) -> None:
        """Capture the model's metadata before calibration rewrites its returned extras."""
        identity = QuickAdapterRegressorV3._kitchen_model_identity(dk)
        if self._metric_model_identity.get(pair) == identity:
            return
        self._metric_model_identity[pair] = identity
        self._session_fitted_pairs.discard(pair)
        extras = dk.data.get("extra_returns_per_train", {})
        self._loaded_holdout_rmse[pair] = (
            QuickAdapterRegressorV3._coerce_holdout_rmse(extras["holdout_rmse"])
            if "holdout_rmse" in extras
            else None
        )

    def _ensure_history_schema(self, dk: FreqaiDataKitchen, pair: str) -> None:
        """Extend old histories without fabricating past observations or scores."""
        if pair not in self.dd.historic_predictions:
            return
        history = _ensure_produced_prediction_column(self.dd.historic_predictions[pair])
        columns = dict.fromkeys(dk.label_list + dk.unique_class_list, np.nan)
        for label in dk.label_list + dk.unique_class_list:
            columns[f"{label}_mean"] = np.nan
            columns[f"{label}_std"] = np.nan
        columns.update(dk.data.get("extra_returns_per_train", {}))
        columns["holdout_rmse"] = np.nan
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

    def _normalise_prediction_returns(
        self, frame: pd.DataFrame, provenance: pd.Series | None = None
    ) -> pd.DataFrame:
        """Show known absences as gaps, preserving genuine and ambiguous legacy zeros."""
        if provenance is None:
            if _PRODUCED_PREDICTION_COLUMN in frame:
                provenance = frame[_PRODUCED_PREDICTION_COLUMN]
            else:
                provenance = pd.Series(np.nan, index=frame.index, dtype=object)
                provenance.loc[_legacy_produced_prediction_mask(frame)] = True
        availability = pd.to_numeric(provenance, errors="coerce").astype(float)
        availability.index = frame.index
        if "do_predict" in frame:
            availability.loc[pd.to_numeric(frame["do_predict"], errors="coerce").eq(2)] = 0.0
        frame["prediction_available"] = availability
        absent = availability.eq(0)
        for column in frame.columns:
            if column.startswith("&") or column in (
                "holdout_rmse",
                "DI_values",
                "DI_cutoff",
                "DI_value_param1",
                "DI_value_param2",
                "DI_value_param3",
            ):
                values = pd.to_numeric(frame[column], errors="coerce").astype(float)
                frame[column] = values.mask(absent)
        if "holdout_rmse" not in frame:
            frame["holdout_rmse"] = np.nan
        else:
            scores = frame["holdout_rmse"]
            frame["holdout_rmse"] = scores.where(np.isfinite(scores) & scores.ge(0))
        return frame.drop(columns=[_PRODUCED_PREDICTION_COLUMN], errors="ignore")

    def _install_prediction_transport(self) -> None:
        """Repair only this QuickAdapter drawer, leaving the shared SDK patch unchanged."""
        drawer = self.dd
        original_initial = drawer.set_initial_return_values
        original_append = drawer.append_model_predictions
        original_null = drawer.return_null_values_to_strategy

        @wraps(original_initial)
        def initial(
            current: FreqaiDataDrawer, pair: str, predictions: pd.DataFrame, frame: pd.DataFrame
        ) -> None:
            history = _dedupe_historic_predictions_on_date_pred(
                _ensure_produced_prediction_column(current.historic_predictions[pair]), pair
            )
            current.historic_predictions[pair] = history
            missing = history.set_index("date_pred").isna()
            original_initial(pair, predictions, frame)
            result = current.historic_predictions[pair]
            old_missing = missing.reindex(pd.DatetimeIndex(result["date_pred"]), fill_value=False)
            old_missing.index = result.index
            result[missing.columns] = result[missing.columns].mask(old_missing)
            added = ~result["date_pred"].isin(missing.index)
            result.loc[added, _PRODUCED_PREDICTION_COLUMN] = False
            current.model_return_values[pair] = _align_historic_predictions(result, frame)

        @wraps(original_append)
        def append(
            current: FreqaiDataDrawer,
            pair: str,
            predictions: pd.DataFrame,
            status: NDArray[np.int_],
            dk: FreqaiDataKitchen,
            frame: pd.DataFrame,
        ) -> None:
            self._ensure_history_schema(dk, pair)
            old_dates = pd.DatetimeIndex(current.historic_predictions[pair]["date_pred"])
            original_append(pair, predictions, status, dk, frame)
            history = current.historic_predictions[pair]
            added = ~history["date_pred"].isin(old_dates)
            history.loc[added, _PRODUCED_PREDICTION_COLUMN] = False
            if (
                not frame.empty
                and not history.empty
                and history["date_pred"].iloc[-1]
                == pd.to_datetime(frame["date"].iloc[-1], utc=True)
            ):
                produced = dk.__dict__.get("_quickadapter_prediction_produced")
                history.at[history.index[-1], _PRODUCED_PREDICTION_COLUMN] = bool(
                    status[-1] != 2 and (produced is None or produced[-1])
                )
            current.model_return_values[pair] = _align_historic_predictions(history, frame)

        @wraps(original_null)
        def null(current: FreqaiDataDrawer, frame: pd.DataFrame, dk: FreqaiDataKitchen) -> None:
            original_null(frame, dk)
            dk.return_dataframe = self._normalise_prediction_returns(
                dk.return_dataframe, pd.Series(False, index=dk.return_dataframe.index)
            )

        drawer.__dict__["set_initial_return_values"] = MethodType(initial, drawer)
        drawer.__dict__["append_model_predictions"] = MethodType(append, drawer)
        drawer.__dict__["return_null_values_to_strategy"] = MethodType(null, drawer)

    def start(self, dataframe: pd.DataFrame, metadata: dict, strategy: Any) -> pd.DataFrame:
        _validate_archived_strategy_source(strategy)
        result = super().start(dataframe, metadata, strategy)
        if "prediction_available" not in result:
            result = self._normalise_prediction_returns(result)
        return result

    def start_backtesting_from_historic_predictions(
        self, dataframe: pd.DataFrame, metadata: dict, dk: FreqaiDataKitchen
    ) -> FreqaiDataKitchen:
        dk = super().start_backtesting_from_historic_predictions(dataframe, metadata, dk)
        frame = _ensure_produced_prediction_column(dk.return_dataframe)
        provenance = frame[_PRODUCED_PREDICTION_COLUMN].mask(frame["date_pred"].isna(), False)
        dk.return_dataframe = self._normalise_prediction_returns(frame, provenance)
        return dk

    def _backtest_fingerprint(self, prepared: pd.DataFrame, pair: str, strategy: Any) -> str:
        """Bind cached predictions and models to their actual inputs and implementation."""
        digest = sha256()
        configuration = {
            "freqai": self._backtest_config,
            "model_config": self.config,
            "strategy_config": strategy.config,
            "strategy_parameters": {
                name: parameter.value for name, parameter in strategy.enumerate_parameters()
            },
            "pair": pair,
            "labels": {label: strategy.get_label_params(pair, label) for label in LABEL_COLUMNS},
            "implementation": implementation_fingerprint(
                {"strategy": type(strategy), "model": type(self)}
            ),
        }
        digest.update(json.dumps(configuration, sort_keys=True, default=str).encode())
        columns = [(column, str(dtype)) for column, dtype in prepared.dtypes.items()]
        digest.update(json.dumps(columns).encode())
        try:
            unsafe = [
                column
                for column, dtype in prepared.dtypes.items()
                if pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype)
            ]
            if unsafe:
                raise TypeError(
                    f"value hashing loses scalar types or category metadata for columns {unsafe}"
                )
            values = pd.util.hash_pandas_object(prepared, index=False).to_numpy()
        except (TypeError, ValueError) as error:
            logger.warning(
                "[%s] Backtest cache reuse disabled: cannot fingerprint inputs (%s: %s); "
                "using a fresh cache namespace",
                pair,
                type(error).__name__,
                error,
            )
            digest.update(uuid4().bytes)
        else:
            digest.update(values.data)
        return digest.hexdigest()

    def start_backtesting(
        self, dataframe: pd.DataFrame, metadata: dict, dk: FreqaiDataKitchen, strategy: Any
    ) -> FreqaiDataKitchen:
        """Scope SDK hooks to one kitchen; keep the upstream training loop intact."""
        pair = metadata["pair"]
        populate = dk.use_strategy_to_populate_indicators
        prepared = populate(strategy, prediction_dataframe=dataframe, pair=pair)
        fingerprint = self._backtest_fingerprint(prepared, pair, strategy)
        root = dk.get_full_models_path(self.config)
        namespace = root / "backtesting" / fingerprint
        dates = ensure_datetime_series(prepared["date"])
        calendar = QuickAdapterRegressorV3._backtest_date_calendar(dates, pair)
        windows = QuickAdapterRegressorV3._backtest_prediction_windows(dk)
        check = dk.check_if_backtest_prediction_is_valid
        append = dk.get_predictions_to_append
        fill = dk.fill_predictions
        load = self.dd.load_data
        hooks = (
            "get_full_models_path",
            "use_strategy_to_populate_indicators",
            "check_if_backtest_prediction_is_valid",
            "get_predictions_to_append",
            "fill_predictions",
        )
        original = {name: dk.__dict__.get(name) for name in hooks}
        original_load = self.dd.__dict__.get("load_data")

        def models_path(current: FreqaiDataKitchen, config: dict) -> Path:
            return namespace

        @wraps(populate)
        def populated(current: FreqaiDataKitchen, *args, **kwargs) -> pd.DataFrame:
            requested = kwargs.get("prediction_dataframe")
            sliced = QuickAdapterRegressorV3._backtest_populated_slice(
                requested, dataframe, prepared, calendar
            )
            if sliced is not None:
                return sliced
            return populate(*args, **kwargs)

        @wraps(check)
        def valid(current: FreqaiDataKitchen, length: int) -> bool:
            current.data[self._BACKTEST_CONTEXT_KEY] = fingerprint
            if not check(length):
                return False
            cached = current.get_backtesting_prediction()
            prediction = windows[self.training_timerange.stopts]
            return self._backtest_cached_matches_window(cached, prediction, dates)

        @wraps(append)
        def appended(
            current: FreqaiDataKitchen,
            predictions: pd.DataFrame,
            status: Any,
            backtest: pd.DataFrame,
        ) -> pd.DataFrame:
            result = append(predictions, status, backtest)
            produced = current.__dict__.get("_quickadapter_prediction_produced")
            return QuickAdapterRegressorV3._backtest_appended_result(
                result, backtest, produced, pair
            )

        @wraps(fill)
        def filled(current: FreqaiDataKitchen, frame: pd.DataFrame) -> None:
            recorded = current.full_df
            fill(prepared)
            result = current.return_dataframe
            current.return_dataframe = self._normalise_prediction_returns(
                QuickAdapterRegressorV3._backtest_aligned_frame(recorded, result)
            )

        @wraps(load)
        def loaded(drawer: FreqaiDataDrawer, coin: str, kitchen: FreqaiDataKitchen) -> Any:
            return QuickAdapterRegressorV3._backtest_loaded_model(drawer, coin, kitchen, load)

        replacements = (models_path, populated, valid, appended, filled)
        for name, replacement in zip(hooks, replacements, strict=True):
            dk.__dict__[name] = MethodType(replacement, dk)
        self.dd.__dict__["load_data"] = MethodType(loaded, self.dd)
        try:
            return super().start_backtesting(dataframe, metadata, dk, strategy)
        finally:
            QuickAdapterRegressorV3._restore_backtesting_state(
                dk, self.dd, original, original_load, root
            )

    @staticmethod
    def _backtest_populated_slice(
        requested: Any,
        dataframe: pd.DataFrame,
        prepared: pd.DataFrame,
        calendar: pd.DatetimeIndex,
    ) -> pd.DataFrame | None:
        """Return the prepared rows for a requested prediction frame when possible."""
        if requested is dataframe or requested is prepared:
            return prepared
        if isinstance(requested, pd.DataFrame) and "date" in requested:
            positions = calendar.get_indexer(
                pd.DatetimeIndex(ensure_datetime_series(requested["date"]))
            )
            if (positions >= 0).all():
                return prepared.iloc[positions]
        return None

    @staticmethod
    def _restore_backtesting_state(
        dk: FreqaiDataKitchen,
        drawer: FreqaiDataDrawer,
        original: dict,
        original_load: Any,
        root: Path,
    ) -> None:
        """Restore the SDK hooks scoped to one backtest kitchen."""
        for name, previous in original.items():
            if previous is None:
                dk.__dict__.pop(name, None)
            else:
                dk.__dict__[name] = previous
        if original_load is None:
            drawer.__dict__.pop("load_data", None)
        else:
            drawer.__dict__["load_data"] = original_load
        dk.full_path = root

    @staticmethod
    def _backtest_date_calendar(dates: pd.Series, pair: str) -> pd.DatetimeIndex:
        """Validate backtest input dates and build the calendar index."""
        if dates.isna().any():
            raise ValueError(
                f"[{pair}] Invalid backtest input dates: "
                f"{dates.isna().sum()} missing or invalid timestamps"
            )
        if not dates.is_unique:
            raise ValueError(
                f"[{pair}] Invalid backtest input dates: "
                f"{dates.duplicated().sum()} duplicate timestamps"
            )
        if not dates.is_monotonic_increasing:
            raise ValueError(
                f"[{pair}] Invalid backtest input dates: timestamps must be in chronological order"
            )
        return pd.DatetimeIndex(dates)

    @staticmethod
    def _backtest_prediction_windows(dk: FreqaiDataKitchen) -> dict:
        """Map training stop timestamps to their prediction timeranges."""
        return {
            training.stopts: prediction
            for training, prediction in zip(
                dk.training_timeranges, dk.backtesting_timeranges, strict=True
            )
        }

    def _backtest_cached_matches_window(
        self,
        cached: pd.DataFrame,
        prediction: Any,
        dates: pd.Series,
    ) -> bool:
        """Check a cached backtest prediction against the expected window."""
        required = {
            "date",
            "do_predict",
            "holdout_rmse",
            _PRODUCED_PREDICTION_COLUMN,
            *LABEL_COLUMNS,
            *QuickAdapterRegressorV3._DIAGNOSTIC_COLUMNS,
        }
        if self.ft_params.get("DI_threshold", 0) > 0:
            required.add("DI_values")
        if not required.issubset(cached.columns):
            return False
        numeric = required - {"date", _PRODUCED_PREDICTION_COLUMN}
        if any(not pd.api.types.is_numeric_dtype(cached[column]) for column in numeric):
            return False
        status = cached["do_predict"]
        if (
            status.isna().any()
            or not (np.isfinite(status) & status.le(2) & np.equal(status, np.floor(status))).all()
        ):
            return False
        if not cached[_PRODUCED_PREDICTION_COLUMN].isin((True, False)).all():
            return False
        expected = dates.loc[(dates >= prediction.startdt) & (dates < prediction.stopdt)]
        actual = ensure_datetime_series(cached["date"])
        return bool(
            len(actual) == len(expected)
            and actual.notna().all()
            and actual.is_unique
            and np.array_equal(actual.to_numpy(), expected.to_numpy())
        )

    @staticmethod
    def _backtest_appended_result(
        result: pd.DataFrame, backtest: pd.DataFrame, produced: Any, pair: str
    ) -> pd.DataFrame:
        """Attach provenance and diagnostics to appended backtest predictions."""
        if produced is None:
            raise ValueError(
                f"[{pair}] Missing _quickadapter_prediction_produced for backtest "
                f"predictions: expected {len(result)} rows"
            )
        if len(produced) != len(result):
            raise ValueError(
                f"[{pair}] Backtest prediction provenance length mismatch: "
                f"expected {len(result)} rows, got {len(produced)}"
            )
        result[_PRODUCED_PREDICTION_COLUMN] = produced
        if "holdout_rmse" not in result:
            result["holdout_rmse"] = np.nan
        for column in QuickAdapterRegressorV3._DIAGNOSTIC_COLUMNS:
            result[column] = backtest[column].to_numpy() if column in backtest else np.nan
        return result

    @staticmethod
    def _backtest_aligned_frame(recorded: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
        """Replay recorded columns onto the filled backtest frame."""
        aligned = recorded.set_index("date").reindex(
            pd.DatetimeIndex(ensure_datetime_series(result["date"]))
        )
        for column in aligned:
            result[column] = aligned[column].to_numpy()
        if _PRODUCED_PREDICTION_COLUMN in aligned:
            result[_PRODUCED_PREDICTION_COLUMN] = (
                aligned[_PRODUCED_PREDICTION_COLUMN].fillna(False).to_numpy()
            )
        return result

    @staticmethod
    def _backtest_loaded_model(
        drawer: FreqaiDataDrawer,
        coin: str,
        kitchen: FreqaiDataKitchen,
        load: Any,
    ) -> Any:
        """Load a deployment artifact and refresh drawer metadata for backtests."""
        model = (
            load(coin, kitchen)
            if kitchen.live
            else QuickAdapterRegressorV3._load_deployment_artifact(drawer, coin, kitchen)
        )
        if model is not None and not kitchen.live:
            drawer.model_dictionary[coin] = model
            drawer.meta_data_dictionary[coin] = {
                METADATA: kitchen.data,
                FEATURE_PIPELINE: kitchen.feature_pipeline,
                LABEL_PIPELINE: kitchen.label_pipeline,
            }
            drawer.pair_dict[coin].update(
                model_filename=kitchen.model_filename,
                data_path=str(kitchen.data_path),
                trained_timestamp=int(kitchen.model_filename.rsplit("_", 1)[-1]),
            )
        return model

    def _append_null_backtesting_predictions(
        self, dk: FreqaiDataKitchen, dataframe_backtest: pd.DataFrame
    ) -> None:
        dk.__dict__["_quickadapter_prediction_produced"] = np.zeros(
            len(dataframe_backtest), dtype=bool
        )
        super()._append_null_backtesting_predictions(dk, dataframe_backtest)

    def backtesting_fit_live_predictions(self, dk: FreqaiDataKitchen) -> None:
        """Replay the last N produced observations, excluding the current candle."""
        size = self._fit_live_predictions_candles
        if not size or dk.full_df.empty:
            return
        pair = dk.pair
        frame = dk.full_df
        frame["date_pred"] = ensure_datetime_series(frame["date"])
        produced_positions = np.flatnonzero(_produced_prediction_mask(frame))
        metrics = {
            column: frame[column].to_numpy(copy=True)
            for column in ("holdout_rmse",)
            if column in frame
        }
        self._backtest_calibration_starts.pop(pair, None)
        try:
            for position in range(len(frame)):
                end = int(np.searchsorted(produced_positions, position))
                selected = produced_positions[max(0, end - size) : end]
                self.dd.historic_predictions[pair] = frame.iloc[selected]
                self._calibration_current_candles[pair] = frame["date_pred"].iloc[position]
                self._backtest_current_metrics[pair] = {
                    column: values[position] for column, values in metrics.items()
                }
                self.fit_live_predictions(dk, pair)
                for label in dk.label_list + dk.unique_class_list:
                    if pd.api.types.is_string_dtype(frame[label].dtype):
                        continue
                    frame.at[frame.index[position], f"{label}_mean"] = dk.data["labels_mean"][label]
                    frame.at[frame.index[position], f"{label}_std"] = dk.data["labels_std"][label]
                for column, value in dk.data["extra_returns_per_train"].items():
                    frame.at[frame.index[position], column] = value
        finally:
            self._calibration_current_candles.pop(pair, None)
            self._backtest_current_metrics.pop(pair, None)
            self._backtest_calibration_starts.pop(pair, None)

    def predict(
        self, unfiltered_df: pd.DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[pd.DataFrame, NDArray[np.int_]]:
        """Reject incomplete inputs and non-finite outputs in addition to SDK outliers."""
        self._capture_model_metric(dk, dk.pair)
        predictions, status = super().predict(unfiltered_df, dk, **kwargs)
        missing = dk.data["filter_drop_index_prediction"].to_numpy(dtype=bool)
        finite = np.isfinite(predictions.to_numpy(dtype=float)).all(axis=1)
        invalid = missing | ~finite
        expired = status == 2
        np.subtract(status, invalid & ~expired, out=status)
        dk.do_predict = status
        dk.__dict__["_quickadapter_prediction_produced"] = ~invalid & ~expired
        return predictions, status

    def define_data_pipeline(self, threads: int = -1) -> Pipeline:
        scaler = self.ft_params.get("scaler", QuickAdapterRegressorV3.SCALER_DEFAULT)

        QuickAdapterRegressorV3._validate_enum_value(
            scaler,
            QuickAdapterRegressorV3._SCALER_TYPES_SET,
            QuickAdapterRegressorV3._SCALER_TYPES,
            ctx="scaler",
            mode=_VALIDATION_RAISE,  # "raise"
        )

        feature_range = self.ft_params.get("range", QuickAdapterRegressorV3.RANGE_DEFAULT)

        if not isinstance(feature_range, (list, tuple)) or len(feature_range) != 2:
            raise ValueError(
                f"Invalid range {type(feature_range).__name__!r}: "
                f"must be a list or tuple of 2 numbers"
            )
        min_val, max_val = float(feature_range[0]), float(feature_range[1])
        if min_val >= max_val:
            raise ValueError(f"Invalid range [{min_val}, {max_val}]: min must be < max")
        feature_range = (min_val, max_val)

        if (
            scaler == QuickAdapterRegressorV3.SCALER_DEFAULT
            and feature_range == QuickAdapterRegressorV3.RANGE_DEFAULT
        ):
            return super().define_data_pipeline(threads)

        pipeline = super().define_data_pipeline(threads)

        if scaler == QuickAdapterRegressorV3._SCALER_MAXABS:
            scaler_obj = SKLearnWrapper(MaxAbsScaler())
        elif scaler == QuickAdapterRegressorV3._SCALER_STANDARD:
            scaler_obj = SKLearnWrapper(StandardScaler())
        elif scaler == QuickAdapterRegressorV3._SCALER_ROBUST:
            scaler_obj = SKLearnWrapper(RobustScaler())
        else:  # "minmax"
            scaler_obj = SKLearnWrapper(MinMaxScaler(feature_range=feature_range))

        steps = [
            (name, copy.deepcopy(scaler_obj))
            if name in ("scaler", "post-pca-scaler")
            else (name, transformer)
            for name, transformer in pipeline.steps
        ]

        return Pipeline(steps)

    def define_label_pipeline(self, threads: int = -1) -> Pipeline:
        return Pipeline(
            [
                (
                    "label_transformer",
                    LabelTransformer(label_transformer=self.label_pipeline),
                ),
            ]
        )

    def train(self, unfiltered_df: pd.DataFrame, pair: str, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """Train a model with per-row sample weights.

        Dispatches on ``data_split_parameters.method``:
        - ``train_test_split``: random sklearn split.
        - ``timeseries_split``: chronological final-fold split.
        Both paths build per-row weights via ``_build_sample_weight_inputs``
        before splitting. After split + causal-guard filtering, train weights
        compose through ``_compose_train_weights_with_support`` (gated by
        ``support_policy``) and eval weights through ``_compose_eval_weights``
        (bypasses ``support_policy``). Training support is rechecked after the
        feature pipeline removes rows, before ``_train_common`` feeds the final
        weights to ``model.fit(sample_weight=...)``.
        """
        method = self.data_split_parameters.get(
            "method", QuickAdapterRegressorV3.DATA_SPLIT_METHOD_DEFAULT
        )

        match method:
            case QuickAdapterRegressorV3.DATA_SPLIT_METHOD_DEFAULT:
                split_builder = self._make_train_test_split_datasets
            case QuickAdapterRegressorV3._DATA_SPLIT_TIMESERIES:
                split_builder = self._make_timeseries_split_datasets
            case _:
                raise ValueError(
                    enum_error_message(
                        "data_split_parameters.method",
                        method,
                        QuickAdapterRegressorV3._DATA_SPLIT_METHODS,
                    )
                )

        def split_fn(
            features: pd.DataFrame,
            labels: pd.DataFrame,
            weights: SampleWeightInputs,
            unfiltered: pd.DataFrame,
        ) -> dict[str, Any]:
            return split_builder(features, labels, weights, dk, unfiltered)

        logger.info(f"Using data split method: {method}")
        return self._train_common(unfiltered_df, pair, dk, split_fn, **kwargs)

    def _make_train_test_split_datasets(
        self,
        features: pd.DataFrame,
        labels: pd.DataFrame,
        weights: SampleWeightInputs,
        dk: FreqaiDataKitchen,
        unfiltered_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Train/test split via sklearn's ``train_test_split``.

        Routes ``data_split_parameters`` to sklearn through a whitelist of
        sklearn-recognized keys; project-custom keys (``method``,
        ``n_splits``, ``gap``, ``max_train_size``) are filtered out.
        ``shuffle`` and ``test_size`` default to ``False`` and ``_TEST_SIZE``
        respectively when absent from ``data_split_parameters``. Honors
        ``feature_parameters.shuffle_after_split`` (deterministic when
        ``random_state`` is set) and ``feature_parameters.reverse_train_test_order``.
        Per-row sample weights are sliced positionally and propagate to both
        train and test sets.
        """
        feat_dict = self.ft_params
        dsp = dict(self.data_split_parameters)
        dsp.setdefault("shuffle", False)
        dsp.setdefault("test_size", QuickAdapterRegressorV3._TEST_SIZE)
        QuickAdapterRegressorV3._validate_train_test_split_options(
            self._causal_mode, dsp, feat_dict
        )
        sklearn_kwargs = {
            k: v
            for k, v in dsp.items()
            if k in QuickAdapterRegressorV3._SKLEARN_TRAIN_TEST_SPLIT_KEYS
        }
        test_size = dsp["test_size"]

        if test_size != 0:
            (
                train_features,
                test_features,
                train_labels,
                test_labels,
                train_base_weights,
                test_base_weights,
                train_label_weights,
                test_label_weights,
            ) = QuickAdapterRegressorV3._sklearn_train_test_split(
                features, labels, weights, sklearn_kwargs
            )
            if self._causal_mode:
                keep_mask = self._train_test_causal_keep_mask(
                    features, test_features, train_features, unfiltered_df, dk
                )
                (
                    train_features,
                    train_labels,
                    train_base_weights,
                    train_label_weights,
                ) = QuickAdapterRegressorV3._filter_train_by_mask(
                    train_features,
                    train_labels,
                    train_base_weights,
                    keep_mask,
                    f"[{dk.pair}] train_test_split causal guard",
                    train_label_weights=train_label_weights,
                )
        else:
            train_features = features
            train_labels = labels
            train_base_weights = weights.base
            train_label_weights = weights.label
            if self._causal_mode:
                keep_mask = self._known_before_position_mask(
                    features, unfiltered_df, dk.pair, len(unfiltered_df)
                )
                (
                    train_features,
                    train_labels,
                    train_base_weights,
                    train_label_weights,
                ) = QuickAdapterRegressorV3._filter_train_by_mask(
                    train_features,
                    train_labels,
                    train_base_weights,
                    keep_mask,
                    f"[{dk.pair}] full-training causal guard",
                    train_label_weights=train_label_weights,
                )
            test_features = features.iloc[:0]
            test_labels = labels.iloc[:0]
            test_base_weights = weights.base[:0]
            test_label_weights = None if weights.label is None else weights.label[:0]

        if feat_dict.get("shuffle_after_split", False):
            parent_seed = sklearn_kwargs.get("random_state")
            shuffle_rng = random.Random(parent_seed) if parent_seed is not None else random.Random()
            train_group, test_group = QuickAdapterRegressorV3._shuffle_train_test_groups(
                (train_features, train_labels, train_base_weights, train_label_weights),
                (test_features, test_labels, test_base_weights, test_label_weights),
                shuffle_rng,
            )
            (
                train_features,
                train_labels,
                train_base_weights,
                train_label_weights,
            ) = train_group
            (
                test_features,
                test_labels,
                test_base_weights,
                test_label_weights,
            ) = test_group

        (
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_base_weights,
            test_base_weights,
            train_label_weights,
            test_label_weights,
        ) = QuickAdapterRegressorV3._maybe_reverse_train_test_order(
            feat_dict,
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_base_weights,
            test_base_weights,
            train_label_weights,
            test_label_weights,
        )

        train_weights = QuickAdapterRegressorV3._compose_train_weights_with_support(
            train_base_weights,
            train_label_weights,
            weights.label_weighting_config,
            context=f"[{dk.pair}] train_test_split:train",
        )
        if test_size != 0:
            test_weights = QuickAdapterRegressorV3._compose_eval_weights(
                test_base_weights,
                test_label_weights,
                context=f"[{dk.pair}] train_test_split:test",
            )
        else:
            test_weights = test_base_weights

        return dk.build_data_dictionary(
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_weights,
            test_weights,
        )

    @staticmethod
    def _validate_train_test_split_options(
        causal_mode: bool,
        dsp: dict[str, Any],
        feat_dict: dict[str, Any],
    ) -> None:
        """Reject split options that sklearn cannot reconcile by itself."""
        if causal_mode and dsp.get("shuffle", False):
            raise ValueError(
                "feature_parameters.causal_mode=True is incompatible with "
                "data_split_parameters.shuffle=True"
            )
        if causal_mode and feat_dict.get("shuffle_after_split", False):
            raise ValueError(
                "feature_parameters.causal_mode=True is incompatible with "
                "feature_parameters.shuffle_after_split=True"
            )
        if causal_mode and feat_dict.get("reverse_train_test_order", False):
            raise ValueError(
                "feature_parameters.causal_mode=True is incompatible with "
                "feature_parameters.reverse_train_test_order=True"
            )
        test_size = dsp["test_size"]
        if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
            raise ValueError(
                f"Invalid data_split_parameters.test_size value {test_size!r}: must be int or float"
            )
        if test_size == 0 and feat_dict.get("reverse_train_test_order", False):
            raise ValueError(
                "data_split_parameters.test_size=0 is incompatible with "
                "feature_parameters.reverse_train_test_order=True: the empty "
                "test slice cannot be promoted to the training slot"
            )

    @staticmethod
    def _sklearn_train_test_split(
        features: pd.DataFrame,
        labels: pd.DataFrame,
        weights: SampleWeightInputs,
        sklearn_kwargs: dict[str, Any],
    ) -> tuple[Any, ...]:
        """Run sklearn's split with or without per-row label weights."""
        if weights.label is None:
            (
                train_features,
                test_features,
                train_labels,
                test_labels,
                train_base_weights,
                test_base_weights,
            ) = train_test_split(features, labels, weights.base, **sklearn_kwargs)
            return (
                train_features,
                test_features,
                train_labels,
                test_labels,
                train_base_weights,
                test_base_weights,
                None,
                None,
            )
        return tuple(
            train_test_split(features, labels, weights.base, weights.label, **sklearn_kwargs)
        )

    def _train_test_causal_keep_mask(
        self,
        features: pd.DataFrame,
        test_features: pd.DataFrame,
        train_features: pd.DataFrame,
        unfiltered_df: pd.DataFrame,
        dk: FreqaiDataKitchen,
    ) -> Any:
        """Build the mask that drops rows visible inside the lookahead window."""
        row_positions = QuickAdapterRegressorV3._row_positions(features, unfiltered_df)
        first_test_position = int(row_positions.loc[test_features.index].min())
        label_horizon_candles = self._label_horizon_candles(dk.pair)
        train_positions = row_positions.loc[train_features.index]
        keep_mask = (
            train_positions.to_numpy(dtype=np.int64) < first_test_position - label_horizon_candles
        )
        known_at_lookahead = QuickAdapterRegressorV3._known_at_lookahead(features, unfiltered_df)
        if known_at_lookahead is not None:
            train_known_at_lookahead = known_at_lookahead.loc[train_features.index]
            keep_mask &= train_known_at_lookahead.to_numpy(dtype=np.int64) < (
                first_test_position - train_positions.to_numpy(dtype=np.int64)
            )
        else:
            _log_known_at_none_once(dk.pair, "train_test_split causal guard")
        return keep_mask

    @staticmethod
    def _shuffle_train_test_groups(
        train_groups: tuple[Any, ...],
        test_groups: tuple[Any, ...],
        shuffle_rng: random.Random,
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Shuffle train and test row order with one shared random generator."""

        def shuffle_group(groups: tuple[Any, ...]) -> tuple[Any, ...]:
            return QuickAdapterRegressorV3._shuffle_split_rows(
                groups[0], groups[1], groups[2], groups[3], shuffle_rng.randint(0, 2**31 - 1)
            )

        return shuffle_group(train_groups), shuffle_group(test_groups)

    def _build_sample_weight_inputs(
        self,
        features_filtered: pd.DataFrame,
        unfiltered_df: pd.DataFrame,
        dk: FreqaiDataKitchen,
    ) -> SampleWeightInputs:
        """Build per-row base and label weight vectors aligned to features_filtered.index.

        Multiplies freqtrade's per-row base weights (recency-decayed via
        ``dk.set_weights_higher_recent`` when ``feature_parameters.weight_factor > 0``,
        else ones) with the label importance weight column produced by
        ``compute_label_weights`` and stored on ``unfiltered_df`` under
        ``label_weight_column_name(LABEL_COLUMNS[0])``. Alignment runs before
        any shuffle/split on ``features_filtered.index`` (a subset of
        ``unfiltered_df.index``) to avoid post-hoc reindex against shuffled
        data. The weight column is absent when ``label_weighting.strategy``
        is ``'none'`` (no per-label importance applied); in that case the
        final split stage composes base-only sample weights.
        """
        if not unfiltered_df.index.is_unique:
            raise ValueError(
                "unfiltered_df.index must be unique for label-based weight "
                "alignment; received non-unique index"
            )
        if not features_filtered.index.isin(unfiltered_df.index).all():
            raise ValueError(
                "features_filtered.index must be a subset of "
                "unfiltered_df.index (filter_features should preserve original "
                "row labels)"
            )
        label_column = LABEL_COLUMNS[0]  # "&s-extrema"
        if label_column not in dk.label_list:
            raise ValueError(
                f"LABEL_COLUMNS[0]={label_column!r} is not in "
                f"dk.label_list={dk.label_list!r}: project label constant "
                f"diverged from freqtrade's runtime label list"
            )
        n_rows = len(features_filtered)
        feat_dict = self.ft_params
        weight_factor = feat_dict.get("weight_factor", 0)
        if (
            not isinstance(weight_factor, bool)
            and isinstance(weight_factor, (int, float))
            and weight_factor > 0
        ):
            base_weights = np.asarray(dk.set_weights_higher_recent(n_rows), dtype=float)
        else:
            base_weights = np.ones(n_rows, dtype=float)

        label_weighting = self.label_weighting
        label_weighting_config = get_label_column_config(
            label_column,
            label_weighting["default"],
            label_weighting["columns"],
        )
        weight_col = label_weight_column_name(label_column)
        if weight_col in unfiltered_df.columns:
            label_weights = unfiltered_df.loc[features_filtered.index, weight_col].to_numpy(
                dtype=float
            )
            logger.debug("Label weight column active: %r", weight_col)
        else:
            label_weights = None
            logger.debug(
                "Label weight column absent (%r); using base weights only",
                weight_col,
            )
        return SampleWeightInputs(
            base=base_weights,
            label=label_weights,
            label_weighting_config=label_weighting_config,
        )

    @staticmethod
    def _load_deployment_artifact(
        drawer: FreqaiDataDrawer, pair: str, dk: FreqaiDataKitchen
    ) -> Any:
        """Load native artifact files without consulting or evicting shared caches."""
        artifact_drawer = copy.copy(drawer)
        artifact_drawer.model_dictionary = {}
        artifact_drawer.meta_data_dictionary = {}
        # Instance hooks can close over the original drawer and its mutable caches.
        return FreqaiDataDrawer.load_data(artifact_drawer, pair, dk)

    def _deployment_regressor_class(self) -> Any | None:
        """Regressor class required for the persisted deployment artifact."""
        if self.regressor == _REGRESSOR_SPECS.xgboost.name:
            from xgboost import XGBRegressor

            return XGBRegressor
        if self.regressor == _REGRESSOR_SPECS.lightgbm.name:
            from lightgbm import LGBMRegressor

            return LGBMRegressor
        if self.regressor == _REGRESSOR_SPECS.catboost.name:
            if (
                self.model_training_parameters.get("task_type", _CATBOOST_TASK_TYPES[0])
                == _CATBOOST_TASK_TYPES[1]  # "GPU"
            ):
                return None
            from catboost import CatBoostRegressor

            return CatBoostRegressor
        return None

    @staticmethod
    def _deployment_artifact_is_ineligible(previous: Any, pair: str, as_of_ts: int | None) -> bool:
        """True when the artifact is ineligible for the evaluation cutoff.

        Missing or malformed metadata, a foreign pair prefix, or an artifact
        timestamp at/after the cutoff all make the persisted state unusable.
        The drawer timestamp can advance without saving a model, so the actual
        artifact is bounded before reading cached or persisted state.
        """
        name, separator, timestamp = previous.get("model_filename", "").rpartition("_")
        return (
            as_of_ts is None
            or not previous.get("trained_timestamp")
            or not separator
            or name != f"cb_{pair.split('/')[0].lower()}"
            or not timestamp.isdecimal()
            or int(timestamp) >= as_of_ts
        )

    def _load_deployment_artifacts(
        self,
        dk: FreqaiDataKitchen,
        pair: str,
        model: Any,
        cached: dict[str, Any] | None,
    ) -> tuple[Any, Any, Any, Any]:
        """Load the deployed model and its fitted pipelines from cache or files."""
        if model is not None and cached is not None:
            metadata = cached[METADATA]
            feature_pipeline = cached[FEATURE_PIPELINE]
            label_pipeline = cached[LABEL_PIPELINE]
            return model, metadata, feature_pipeline, label_pipeline

        # dk points to the current training window, not the deployed model's files.
        previous = self.dd.pair_dict.get(pair, {})
        previous_dk = copy.copy(dk)
        previous_dk.data_path = Path(previous["data_path"])
        previous_dk.model_filename = previous["model_filename"]
        if self.live:
            model = self.dd.load_data(pair, previous_dk)
        else:
            previous_dk.live = False
            model = QuickAdapterRegressorV3._load_deployment_artifact(self.dd, pair, previous_dk)
        metadata = previous_dk.data
        feature_pipeline = previous_dk.feature_pipeline
        label_pipeline = previous_dk.label_pipeline
        return model, metadata, feature_pipeline, label_pipeline

    @staticmethod
    def _verify_deployment_pipelines(
        dk: FreqaiDataKitchen,
        metadata: dict[str, Any],
        feature_pipeline: Pipeline,
        label_pipeline: Pipeline,
    ) -> None:
        """Ensure the persisted coordinate system matches the configured columns."""
        for name, expected, actual in (
            ("features", dk.training_features_list, metadata["training_features_list"]),
            ("labels", dk.label_list, metadata["label_list"]),
            (
                "feature pipeline inputs",
                dk.training_features_list,
                feature_pipeline.features_in,
            ),
            ("label pipeline inputs", dk.label_list, label_pipeline.features_in),
        ):
            if list(expected) != list(actual):
                raise ValueError(f"persisted {name} differ in names or order")

    def _resolve_deployment_state(
        self, dk: FreqaiDataKitchen, pair: str, *, as_of_ts: int | None = None
    ) -> tuple[Any, Pipeline, Pipeline] | None:
        """Restore the deployed model with independent copies of its fitted pipelines."""
        if not self.continual_learning:
            return None
        model_class = self._deployment_regressor_class()
        if model_class is None:
            return None

        model = self.dd.model_dictionary.get(pair) if self.live else None
        previous = self.dd.pair_dict.get(pair, {})
        if (
            not self.live
            and self._BACKTEST_CONTEXT_KEY in dk.data
            and not Path(previous.get("data_path", "")).is_relative_to(dk.full_path)
        ):
            return None
        if model is None and not previous.get("model_filename"):
            return None
        if not self.live and QuickAdapterRegressorV3._deployment_artifact_is_ineligible(
            previous, pair, as_of_ts
        ):
            return None
        try:
            cached = self.dd.meta_data_dictionary.get(pair) if self.live else None
            model, metadata, feature_pipeline, label_pipeline = self._load_deployment_artifacts(
                dk, pair, model, cached
            )
            if (
                metadata.get(self._DEPLOYMENT_COORDINATE_MARKER_KEY)
                != self._DEPLOYMENT_COORDINATE_GENERATION
            ):
                raise ValueError(
                    "persisted deployment coordinate generation is missing or incompatible"
                )
            if not isinstance(model, model_class):
                raise ValueError("persisted regressor type differs from the configured regressor")
            QuickAdapterRegressorV3._verify_deployment_pipelines(
                dk, metadata, feature_pipeline, label_pipeline
            )
            state = model, copy.deepcopy(feature_pipeline), copy.deepcopy(label_pipeline)
        except Exception as exc:
            raise DependencyException(
                f"[{pair}] Cannot continue training with matching persisted pipelines: {exc}. "
                "Reset trained models or use a new freqai.identifier."
            ) from exc
        logger.info(
            f"[{pair}] Continuing deployment in the persisted feature/label coordinate system; "
            "reset trained models to change pipeline configuration"
        )
        return state

    def _train_common(
        self,
        unfiltered_df: pd.DataFrame,
        pair: str,
        dk: FreqaiDataKitchen,
        split_fn: SplitFn,
        **kwargs,
    ) -> Any:
        # Drawer metadata may alias this kitchen; do not invalidate the deployed artifact.
        dk.data = dk.data.copy()
        dk.data.pop(self._DEPLOYMENT_COORDINATE_MARKER_KEY, None)
        logger.info(f"-------------------- Starting training {pair} --------------------")
        start_time = time.time()
        features_filtered, labels_filtered = dk.filter_features(
            unfiltered_df,
            dk.training_features_list,
            dk.label_list,
            training_filter=True,
        )
        weights = self._build_sample_weight_inputs(features_filtered, unfiltered_df, dk)
        dates = ensure_datetime_series(unfiltered_df["date"])
        start_date = dates.iloc[0].strftime("%Y-%m-%d")
        end_date = dates.iloc[-1].strftime("%Y-%m-%d")
        logger.info(
            f"-------------------- Training on data from {start_date} to "
            f"{end_date} --------------------"
        )
        dd = split_fn(features_filtered, labels_filtered, weights, unfiltered_df)
        dd = self._add_validation_split(dd, features_filtered, weights, unfiltered_df, pair)
        dd = self._add_refit_data(
            dd,
            features_filtered,
            labels_filtered,
            weights,
            unfiltered_df,
            pair,
        )
        train_positions = features_filtered.index.get_indexer(dd["train_features"].index)
        if (train_positions < 0).any():
            raise ValueError(
                f"[{pair}] _train_common: unable to align training rows to "
                f"sample weight inputs (missing={int((train_positions < 0).sum())})"
            )
        train_weight_inputs = SampleWeightInputs(
            base=weights.base[train_positions],
            label=None if weights.label is None else weights.label[train_positions],
            label_weighting_config=weights.label_weighting_config,
        )
        if not self.freqai_info.get("fit_live_predictions_candles", 0) or not self.live:
            dk.fit_labels()
        as_of_ts = None
        if self.continual_learning and not self.live:
            as_of_ts = int(dates.max().timestamp()) + timeframe_to_seconds(self.config["timeframe"])
            training_timerange = getattr(self, "training_timerange", None)
            if training_timerange is not None:
                as_of_ts = min(as_of_ts, int(training_timerange.stopts))
        deployment_state = self._resolve_deployment_state(dk, pair, as_of_ts=as_of_ts)
        dd = self._apply_pipelines(
            dd,
            train_weight_inputs,
            dk,
            pair,
            deployment_state=deployment_state if self._get_validation_size() == 0 else None,
        )
        logger.info(f"Training model on {len(dd['train_features'].columns)} features")
        logger.info(f"Training model on {len(dd['train_features'])} data points")
        model = self.fit(dd, dk, deployment_state=deployment_state, **kwargs)
        if model is not None:
            dk.data[self._DEPLOYMENT_COORDINATE_MARKER_KEY] = self._DEPLOYMENT_COORDINATE_GENERATION
        end_time = time.time()
        logger.info(
            f"-------------------- Done training {pair} "
            f"({end_time - start_time:.2f} secs) --------------------"
        )
        return model

    def _known_before_position_mask(
        self,
        features: pd.DataFrame,
        unfiltered_df: pd.DataFrame,
        pair: str,
        cutoff_position: int,
    ) -> NDArray[np.bool_]:
        """Return rows whose labels are known before ``cutoff_position``."""
        row_positions = QuickAdapterRegressorV3._row_positions(features, unfiltered_df)
        known_at_lookahead = QuickAdapterRegressorV3._known_at_lookahead(features, unfiltered_df)
        if known_at_lookahead is None:
            return row_positions.to_numpy(dtype=np.int64) < (
                cutoff_position - self._label_horizon_candles(pair)
            )
        return known_at_lookahead.to_numpy(dtype=np.int64) < (
            cutoff_position - row_positions.to_numpy(dtype=np.int64)
        )

    def _get_validation_size(self) -> float | int:
        validation_size = self.data_split_parameters.get(
            "test_size", QuickAdapterRegressorV3._TEST_SIZE
        )
        if validation_size is None:
            return QuickAdapterRegressorV3._TEST_SIZE
        return validation_size

    @staticmethod
    def _reject_oversized_validation_split(
        validation_size: Any,
        n_train_rows: int,
        pair: str,
    ) -> None:
        """Reject an inner validation count that does not fit in the training rows."""
        if (
            isinstance(validation_size, int)
            and not isinstance(validation_size, bool)
            and validation_size >= n_train_rows
        ):
            raise DependencyException(
                f"[{pair}] inner validation count test_size={validation_size} is not "
                f"smaller than the {n_train_rows} training rows remaining after the "
                f"outer holdout; reduce test_size or provide more data"
            )

    @staticmethod
    def _causal_validation_keep_mask(
        train_features: Any,
        validation_features: Any,
        row_positions: pd.Series,
        known_at_lookahead: pd.Series[Any] | None,
        label_horizon_candles: int | Callable[[], int],
    ) -> Any:
        """Inner-train rows whose information is available at the holdout start."""
        first_validation_position = int(row_positions.loc[validation_features.index].min())
        train_positions = row_positions.loc[train_features.index]
        if known_at_lookahead is None:
            horizon = (
                label_horizon_candles()
                if callable(label_horizon_candles)
                else label_horizon_candles
            )
            return train_positions.to_numpy(dtype=np.int64) < first_validation_position - horizon
        return known_at_lookahead.loc[train_features.index].to_numpy(dtype=np.int64) < (
            first_validation_position - train_positions.to_numpy(dtype=np.int64)
        )

    @staticmethod
    def _recompose_validation_weights(
        weights: SampleWeightInputs,
        train_features: Any,
        validation_features: Any,
        features: Any,
        pair: str,
    ) -> tuple[Any, Any]:
        """Recompose inner-train/validation weights on the actual split rows."""
        train_positions = features.index.get_indexer(train_features.index)
        validation_positions = features.index.get_indexer(validation_features.index)
        if (train_positions < 0).any() or (validation_positions < 0).any():
            raise ValueError(
                f"[{pair}] _add_validation_split: unable to align split rows to "
                f"sample weight inputs (missing train="
                f"{int((train_positions < 0).sum())}, validation="
                f"{int((validation_positions < 0).sum())})"
            )
        train_weights = QuickAdapterRegressorV3._compose_train_weights_with_support(
            weights.base[train_positions],
            None if weights.label is None else weights.label[train_positions],
            weights.label_weighting_config,
            context=f"[{pair}] validation_split:train",
        )
        validation_weights = QuickAdapterRegressorV3._compose_eval_weights(
            weights.base[validation_positions],
            None if weights.label is None else weights.label[validation_positions],
            context=f"[{pair}] validation_split:validation",
        )
        return train_weights, validation_weights

    def _add_validation_split(
        self,
        data_dictionary: dict[str, Any],
        features: pd.DataFrame,
        weights: SampleWeightInputs,
        unfiltered_df: pd.DataFrame,
        pair: str,
    ) -> dict[str, Any]:
        """Reserve the chronological tail of the training set for selection."""
        validation_size = self._get_validation_size()
        if validation_size == 0:
            data_dictionary["validation_features"] = data_dictionary["train_features"].iloc[:0]
            data_dictionary["validation_labels"] = data_dictionary["train_labels"].iloc[:0]
            data_dictionary["validation_weights"] = data_dictionary["train_weights"][:0]
            return data_dictionary
        if (
            self.data_split_parameters.get("shuffle", False)
            or self.ft_params.get("shuffle_after_split", False)
            or self.ft_params.get("reverse_train_test_order", False)
        ):
            raise ValueError(
                "Independent holdout evaluation requires shuffle=false, "
                "shuffle_after_split=false, and reverse_train_test_order=false"
            )

        n_train_rows = len(data_dictionary["train_features"])
        QuickAdapterRegressorV3._reject_oversized_validation_split(
            validation_size, n_train_rows, pair
        )

        (
            train_features,
            validation_features,
            train_labels,
            validation_labels,
        ) = train_test_split(  # NOSONAR(S6709) temporal split: shuffle=False is intentional
            data_dictionary["train_features"],
            data_dictionary["train_labels"],
            test_size=validation_size,
            shuffle=False,
        )

        if self._causal_mode:
            row_positions = QuickAdapterRegressorV3._row_positions(
                data_dictionary["train_features"], unfiltered_df
            )
            known_at_lookahead = QuickAdapterRegressorV3._known_at_lookahead(
                data_dictionary["train_features"], unfiltered_df
            )
            # Resolve the horizon lazily: per-row lookahead makes it unnecessary.
            keep_mask = QuickAdapterRegressorV3._causal_validation_keep_mask(
                train_features,
                validation_features,
                row_positions,
                known_at_lookahead,
                lambda: self._label_horizon_candles(pair),
            )
            train_features = train_features.loc[keep_mask]
            train_labels = train_labels.loc[keep_mask]

            holdout_features = data_dictionary["test_features"]
            if not holdout_features.empty:
                holdout_mask = self._known_before_position_mask(
                    holdout_features,
                    unfiltered_df,
                    pair,
                    len(unfiltered_df),
                )
                data_dictionary["test_features"] = holdout_features.loc[holdout_mask]
                data_dictionary["test_labels"] = data_dictionary["test_labels"].loc[holdout_mask]
                data_dictionary["test_weights"] = data_dictionary["test_weights"][holdout_mask]
                if data_dictionary["test_features"].empty:
                    logger.warning(
                        f"[{pair}] No holdout rows passed the causal availability "
                        "cutoff at the end of the data window; skipping holdout "
                        "evaluation (holdout_rmse=inf)"
                    )
                    data_dictionary["holdout_purged_empty"] = True

        if train_features.empty or validation_features.empty:
            raise DependencyException(
                f"[{pair}] train or validation set is empty after chronological split"
            )

        # Recompose weights on the ACTUAL inner-train/validation rows instead of
        # slicing the outer-train composition: a slice bypasses ``support_policy`` and
        # lets ``sanitize_and_renormalize`` silently uniformize a pivot-sparse inner
        # split. Realign raw weight components to the split rows by index. The
        # recompose renormalizes each subset to mean 1 (proportional to, not
        # byte-identical with, the old slice), which is scale-invariant for the
        # weighted-RMSE selection and consistent with the refit weight scale.
        train_weights, validation_weights = QuickAdapterRegressorV3._recompose_validation_weights(
            weights, train_features, validation_features, features, pair
        )

        data_dictionary["train_features"] = train_features
        data_dictionary["train_labels"] = train_labels
        data_dictionary["train_weights"] = train_weights
        data_dictionary["validation_features"] = validation_features
        data_dictionary["validation_labels"] = validation_labels
        data_dictionary["validation_weights"] = validation_weights
        return data_dictionary

    def _add_refit_data(
        self,
        data_dictionary: dict[str, Any],
        features: pd.DataFrame,
        labels: pd.DataFrame,
        weights: SampleWeightInputs,
        unfiltered_df: pd.DataFrame,
        pair: str,
    ) -> dict[str, Any]:
        """Keep all causally available rows for the final post-holdout refit."""
        validation_size = self._get_validation_size()
        if validation_size == 0:
            return data_dictionary

        keep_mask = np.ones(len(features), dtype=bool)
        if self._causal_mode:
            keep_mask = self._known_before_position_mask(
                features,
                unfiltered_df,
                pair,
                len(unfiltered_df),
            )

        refit_features = features.loc[keep_mask]
        refit_labels = labels.loc[keep_mask]
        refit_base_weights = weights.base[keep_mask]
        refit_label_weights = None if weights.label is None else weights.label[keep_mask]
        if (
            self.data_split_parameters.get(
                "method", QuickAdapterRegressorV3.DATA_SPLIT_METHOD_DEFAULT
            )
            == QuickAdapterRegressorV3._DATA_SPLIT_TIMESERIES
        ):
            max_train_size = QuickAdapterRegressorV3._coerce_optional_int(
                self.data_split_parameters.get(
                    "max_train_size",
                    QuickAdapterRegressorV3.TIMESERIES_MAX_TRAIN_SIZE_DEFAULT,
                ),
                "max_train_size",
                minimum=1,
            )
            if max_train_size is not None:
                refit_features = refit_features.iloc[-max_train_size:]
                refit_labels = refit_labels.iloc[-max_train_size:]
                refit_base_weights = refit_base_weights[-max_train_size:]
                if refit_label_weights is not None:
                    refit_label_weights = refit_label_weights[-max_train_size:]
        if refit_features.empty:
            raise DependencyException(
                f"[{pair}] final refit set is empty after causal availability filtering"
            )

        data_dictionary["refit_features"] = refit_features
        data_dictionary["refit_labels"] = refit_labels
        data_dictionary["refit_weights"] = (
            QuickAdapterRegressorV3._compose_train_weights_with_support(
                refit_base_weights,
                refit_label_weights,
                weights.label_weighting_config,
                context=f"[{pair}] refit",
            )
        )
        data_dictionary["refit_weight_inputs"] = SampleWeightInputs(
            base=refit_base_weights,
            label=refit_label_weights,
            label_weighting_config=weights.label_weighting_config,
        )
        return data_dictionary

    @staticmethod
    def _sanitize_pipeline_weights(
        features: pd.DataFrame,
        weights: Any,
        *,
        pair: str,
        context: str,
    ) -> NDArray[np.floating]:
        """Validate and normalize weights returned by the feature pipeline."""
        expected_shape = (len(features),)
        actual_shape = np.shape(weights)
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"[{pair}] post_feature_pipeline:{context}: feature pipeline broke "
                f"sample-weight shape invariant (expected {expected_shape}, "
                f"got {actual_shape})"
            )
        return sanitize_and_renormalize(
            weights,
            logger=logger,
            context=f"[{pair}] post_feature_pipeline:{context}",
        )

    def _fit_training_pipelines(
        self,
        features: pd.DataFrame,
        labels: pd.DataFrame,
        weights: NDArray[np.floating],
        weight_inputs: SampleWeightInputs,
        dk: FreqaiDataKitchen,
        pair: str,
        context: str,
        deployment_state: tuple[Any, Pipeline, Pipeline] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, NDArray[np.floating]]:
        """Prepare training rows without changing a reused booster's coordinates."""
        if deployment_state is None:
            dk.feature_pipeline = self.define_data_pipeline(threads=dk.thread_count)
            dk.label_pipeline = self.define_label_pipeline(threads=dk.thread_count)
        else:
            _, dk.feature_pipeline, dk.label_pipeline = deployment_state
        pipeline_labels = labels
        # Temporary label columns keep weights aligned through feature row filters;
        # feature transforms must preserve label values. Object keys avoid collisions.
        base_weight_column = object()
        label_weight_column = object()
        if weight_inputs.label is not None:
            pipeline_labels = labels.copy()
            pipeline_labels[base_weight_column] = weight_inputs.base
            pipeline_labels[label_weight_column] = weight_inputs.label
        original_label_list = list(labels.columns)
        try:
            if deployment_state is None:
                transformed_features, transformed_labels, transformed_weights = (
                    dk.feature_pipeline.fit_transform(features, pipeline_labels, weights)
                )
                features = _as_dataframe(transformed_features)
                pipeline_labels = _as_dataframe(transformed_labels)
            else:
                original_label_list = dk.feature_pipeline.label_list
                dk.feature_pipeline.label_list = list(pipeline_labels.columns)
                transformed_features, transformed_labels, transformed_weights = (
                    dk.feature_pipeline.transform(features, pipeline_labels, weights)
                )
                # DataFrame inputs are restored as DataFrames by datasieve;
                # its generic ArrayLike annotation does not express this.
                features = _as_dataframe(transformed_features)
                pipeline_labels = _as_dataframe(transformed_labels)
                # Noise.transform is intentionally a no-op in datasieve. Only
                # this final augmentation is fitted; coordinates remain frozen.
                for name, transformer in dk.feature_pipeline.steps:
                    if name == "noise":
                        noisy, _, _, _ = transformer.fit_transform(features.to_numpy(copy=True))
                        features = pd.DataFrame(
                            noisy, columns=features.columns, index=features.index
                        )
        finally:
            dk.feature_pipeline.label_list = original_label_list
        weights = QuickAdapterRegressorV3._sanitize_pipeline_weights(
            features,
            transformed_weights,
            pair=pair,
            context=context,
        )
        # Label-only re-gate: base-only weights carry no pivot/fraction/ESS
        # support to recheck (settled pre-pipeline), so they skip this stage.
        if weight_inputs.label is not None:
            post_pipeline_base_weights = pipeline_labels[base_weight_column].to_numpy(dtype=float)
            post_pipeline_label_weights = pipeline_labels[label_weight_column].to_numpy(dtype=float)
            pipeline_labels = pipeline_labels.drop(
                columns=[base_weight_column, label_weight_column]
            )
            weights = QuickAdapterRegressorV3._enforce_train_weight_support(
                post_pipeline_base_weights,
                post_pipeline_label_weights,
                weights,
                weight_inputs.label_weighting_config,
                context=f"[{pair}] post_feature_pipeline:{context}",
            )
        labels = pipeline_labels
        if deployment_state is None:
            transformed_labels, _, _ = dk.label_pipeline.fit_transform(labels)
        else:
            transformed_labels, _, _ = dk.label_pipeline.transform(labels)
        labels = _as_dataframe(transformed_labels)
        return features, labels, weights

    def _apply_pipelines(
        self,
        dd: dict,
        train_weight_inputs: SampleWeightInputs,
        dk: FreqaiDataKitchen,
        pair: str,
        deployment_state: tuple[Any, Pipeline, Pipeline] | None = None,
    ) -> dict:
        """Apply feature and label pipelines; renormalize weights post-transform."""
        (dd["train_features"], dd["train_labels"], dd["train_weights"]) = (
            self._fit_training_pipelines(
                dd["train_features"],
                dd["train_labels"],
                dd["train_weights"],
                train_weight_inputs,
                dk,
                pair,
                "train",
                deployment_state=deployment_state,
            )
        )

        if not dd["validation_features"].empty:
            (
                dd["validation_features"],
                dd["validation_labels"],
                dd["validation_weights"],
            ) = dk.feature_pipeline.transform(
                dd["validation_features"],
                dd["validation_labels"],
                dd["validation_weights"],
            )
            if dd["validation_features"].empty:
                raise DependencyException(
                    f"[{pair}] validation set is empty after feature pipeline "
                    f"transform (outlier removal); relax SVM/DBSCAN outlier "
                    f"thresholds or increase test_size"
                )
            dd["validation_weights"] = QuickAdapterRegressorV3._sanitize_pipeline_weights(
                dd["validation_features"],
                dd["validation_weights"],
                pair=pair,
                context="validation",
            )
            dd["validation_labels"], _, _ = dk.label_pipeline.transform(dd["validation_labels"])

        if self.data_split_parameters.get("test_size", QuickAdapterRegressorV3._TEST_SIZE) != 0:
            if dd["test_labels"].shape[0] == 0:
                if dd.get("holdout_purged_empty"):
                    return dd
                method = self.data_split_parameters.get(
                    "method", QuickAdapterRegressorV3.DATA_SPLIT_METHOD_DEFAULT
                )
                if method == QuickAdapterRegressorV3._DATA_SPLIT_TIMESERIES:  # timeseries_split
                    n_splits = self.data_split_parameters.get(
                        "n_splits", QuickAdapterRegressorV3.TIMESERIES_N_SPLITS_DEFAULT
                    )
                    gap = self.data_split_parameters.get(
                        "gap", QuickAdapterRegressorV3.TIMESERIES_GAP_DEFAULT
                    )
                    max_train_size = self.data_split_parameters.get("max_train_size")
                    test_size = self.data_split_parameters.get("test_size")
                    error_msg = (
                        f"[{pair}] test set is empty after filtering. "
                        f"Possible causes: n_splits too high, gap too large, "
                        f"max_train_size too restrictive, or insufficient data. "
                        f"Current parameters: n_splits={n_splits}, gap={gap}, "
                        f"max_train_size={max_train_size}, test_size={test_size}. "
                        f"Try reducing n_splits/gap or increasing data period."
                    )
                else:
                    test_size = self.data_split_parameters.get(
                        "test_size", QuickAdapterRegressorV3._TEST_SIZE
                    )
                    error_msg = (
                        f"[{pair}] test set is empty after filtering. "
                        f"Possible causes: overly strict SVM thresholds or insufficient data. "
                        f"Current test_size={test_size}. "
                        f"Try reducing test_size or relaxing SVM conditions."
                    )
                raise DependencyException(error_msg)
            else:
                (dd["test_features"], dd["test_labels"], dd["test_weights"]) = (
                    dk.feature_pipeline.transform(
                        dd["test_features"], dd["test_labels"], dd["test_weights"]
                    )
                )
                dd["test_weights"] = QuickAdapterRegressorV3._sanitize_pipeline_weights(
                    dd["test_features"],
                    dd["test_weights"],
                    pair=pair,
                    context="test",
                )
                dd["test_labels"], _, _ = dk.label_pipeline.transform(dd["test_labels"])

        return dd

    @staticmethod
    def _validate_timeseries_split_options(
        feat_dict: dict[str, Any],
        causal_mode: bool,
        data_split_parameters: dict[str, Any],
    ) -> None:
        """Reject split options that break chronological ordering."""
        if feat_dict.get("shuffle_after_split", False):
            raise ValueError(
                "feature_parameters.shuffle_after_split=True is incompatible "
                "with data_split_parameters.method='timeseries_split': "
                "chronological split must preserve temporal ordering"
            )
        if causal_mode and data_split_parameters.get("shuffle", False):
            raise ValueError(
                "feature_parameters.causal_mode=True is incompatible with "
                "data_split_parameters.shuffle=True"
            )
        if causal_mode and feat_dict.get("reverse_train_test_order", False):
            raise ValueError(
                "feature_parameters.causal_mode=True is incompatible with "
                "feature_parameters.reverse_train_test_order=True"
            )

    @staticmethod
    def _coerce_timeseries_split_inputs(
        data_split_parameters: dict[str, Any],
    ) -> tuple[int, Any, int, int | None]:
        """Coerce n_splits, gap and max_train_size, returning the raw gap too."""
        n_splits = QuickAdapterRegressorV3._coerce_int(
            data_split_parameters.get(
                "n_splits", QuickAdapterRegressorV3.TIMESERIES_N_SPLITS_DEFAULT
            ),
            "n_splits",
            minimum=2,
        )
        raw_gap = data_split_parameters.get("gap")
        gap = QuickAdapterRegressorV3._coerce_int(
            raw_gap if raw_gap is not None else QuickAdapterRegressorV3.TIMESERIES_GAP_DEFAULT,
            "gap",
            minimum=0,
        )
        max_train_size = QuickAdapterRegressorV3._coerce_optional_int(
            data_split_parameters.get(
                "max_train_size",
                QuickAdapterRegressorV3.TIMESERIES_MAX_TRAIN_SIZE_DEFAULT,
            ),
            "max_train_size",
            minimum=1,
        )
        return n_splits, raw_gap, gap, max_train_size

    @staticmethod
    def _coerce_timeseries_test_size(test_size: Any, n_samples: int) -> Any:
        """Resolve the optional test_size into a row count, rejecting invalid values."""
        if test_size is None:
            return None
        invalid = (
            f"Invalid data_split_parameters.test_size value {test_size!r}: "
            f"must be float in (0, 1) as fraction, int >= 1 as count, or None"
        )
        if isinstance(test_size, bool):
            raise ValueError(invalid)
        if isinstance(test_size, int):
            if test_size < 1:
                raise ValueError(invalid)
            return test_size
        if isinstance(test_size, float) and 0.0 < test_size < 1.0:
            computed = int(n_samples * test_size)
            if computed < 1:
                raise ValueError(
                    f"Computed test_size ({computed}) is too small. "
                    f"Increase test_size or provide more data."
                )
            if computed >= n_samples:
                raise ValueError(invalid)
            return computed
        raise ValueError(invalid)

    @staticmethod
    def _reverse_train_test_order(
        train_features: Any,
        test_features: Any,
        train_labels: Any,
        test_labels: Any,
        train_base_weights: Any,
        test_base_weights: Any,
        train_label_weights: Any,
        test_label_weights: Any,
    ) -> tuple[Any, ...]:
        """Swap the train and test sides of a chronological split."""
        return (
            test_features,
            train_features,
            test_labels,
            train_labels,
            test_base_weights,
            train_base_weights,
            test_label_weights,
            train_label_weights,
        )

    @staticmethod
    def _maybe_reverse_train_test_order(
        feat_dict: dict[str, Any],
        train_features: Any,
        test_features: Any,
        train_labels: Any,
        test_labels: Any,
        train_base_weights: Any,
        test_base_weights: Any,
        train_label_weights: Any,
        test_label_weights: Any,
    ) -> tuple[Any, ...]:
        """Swap the train/test sides when ``reverse_train_test_order`` is set."""
        if not feat_dict.get("reverse_train_test_order", False):
            return (
                train_features,
                test_features,
                train_labels,
                test_labels,
                train_base_weights,
                test_base_weights,
                train_label_weights,
                test_label_weights,
            )
        return QuickAdapterRegressorV3._reverse_train_test_order(
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_base_weights,
            test_base_weights,
            train_label_weights,
            test_label_weights,
        )

    def _make_timeseries_split_datasets(
        self,
        filtered_dataframe: pd.DataFrame,
        labels: pd.DataFrame,
        weights: SampleWeightInputs,
        dk: FreqaiDataKitchen,
        unfiltered_df: pd.DataFrame,
    ) -> dict:
        """Chronological train/test split using sklearn's TimeSeriesSplit final fold.

        ``n_splits`` controls train/test proportions (higher = larger train).
        ``gap`` excludes samples between train and test. When 0, it uses the label
        horizon in causal mode, otherwise ``label_period_candles``.
        ``max_train_size`` enables sliding windows. ``weights`` is sliced
        positionally via ``train_idx`` / ``test_idx``.
        """
        feat_dict = self.ft_params
        causal_mode = self._causal_mode
        QuickAdapterRegressorV3._validate_timeseries_split_options(
            feat_dict, causal_mode, self.data_split_parameters
        )
        n_splits, raw_gap, gap, max_train_size = (
            QuickAdapterRegressorV3._coerce_timeseries_split_inputs(self.data_split_parameters)
        )
        test_size = QuickAdapterRegressorV3._coerce_timeseries_test_size(
            self.data_split_parameters.get("test_size", None), len(filtered_dataframe)
        )

        if causal_mode:
            label_horizon_candles = self._label_horizon_candles(dk.pair)
            if raw_gap is None or gap == 0:
                gap = label_horizon_candles
                logger.info(
                    f"[{dk.pair}] TimeSeriesSplit gap auto-set from label_horizon_candles: {gap}"
                )
            elif gap < label_horizon_candles:
                raise ValueError(
                    f"data_split_parameters.gap={gap!r} is smaller than "
                    f"label_horizon_candles={label_horizon_candles!r} while "
                    "feature_parameters.causal_mode=True"
                )
        elif gap == 0:
            gap = self.get_optuna_params(
                dk.pair,
                _OPTUNA_NAMESPACES.label,
            ).get("label_period_candles")
            logger.info(
                f"[{dk.pair}] TimeSeriesSplit gap auto-set from label_period_candles: {gap}"
            )

        tscv = TimeSeriesSplit(
            n_splits=n_splits,
            gap=gap,
            max_train_size=max_train_size,
            test_size=test_size,
        )
        folds = list(tscv.split(filtered_dataframe))
        if not folds:
            raise ValueError(
                f"TimeSeriesSplit yielded no folds for {len(filtered_dataframe)} "
                f"samples (n_splits={n_splits}, gap={gap}, "
                f"max_train_size={max_train_size}, test_size={test_size})"
            )
        train_idx, test_idx = folds[-1]

        train_features = filtered_dataframe.iloc[train_idx]
        test_features = filtered_dataframe.iloc[test_idx]
        train_labels = labels.iloc[train_idx]
        test_labels = labels.iloc[test_idx]
        train_base_weights = weights.base[train_idx]
        test_base_weights = weights.base[test_idx]
        train_label_weights = None if weights.label is None else weights.label[train_idx]
        test_label_weights = None if weights.label is None else weights.label[test_idx]

        if causal_mode:
            row_positions = QuickAdapterRegressorV3._row_positions(
                filtered_dataframe, unfiltered_df
            )
            first_test_position = int(row_positions.iloc[test_idx].min())
            train_positions = row_positions.iloc[train_idx]
            known_at_lookahead = QuickAdapterRegressorV3._known_at_lookahead(
                filtered_dataframe, unfiltered_df
            )
            if known_at_lookahead is not None:
                train_known_at_lookahead = known_at_lookahead.iloc[train_idx]
                keep_mask = train_known_at_lookahead.to_numpy(dtype=np.int64) < (
                    first_test_position - train_positions.to_numpy(dtype=np.int64)
                )
                (
                    train_features,
                    train_labels,
                    train_base_weights,
                    train_label_weights,
                ) = QuickAdapterRegressorV3._filter_train_by_mask(
                    train_features,
                    train_labels,
                    train_base_weights,
                    keep_mask,
                    f"[{dk.pair}] timeseries_split causal guard",
                    train_label_weights=train_label_weights,
                )
            else:
                _log_known_at_none_once(dk.pair, "timeseries_split causal guard")

        (
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_base_weights,
            test_base_weights,
            train_label_weights,
            test_label_weights,
        ) = QuickAdapterRegressorV3._maybe_reverse_train_test_order(
            feat_dict,
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_base_weights,
            test_base_weights,
            train_label_weights,
            test_label_weights,
        )

        train_weights = QuickAdapterRegressorV3._compose_train_weights_with_support(
            train_base_weights,
            train_label_weights,
            weights.label_weighting_config,
            context=f"[{dk.pair}] timeseries_split:train",
        )
        test_weights = QuickAdapterRegressorV3._compose_eval_weights(
            test_base_weights,
            test_label_weights,
            context=f"[{dk.pair}] timeseries_split:test",
        )

        return dk.build_data_dictionary(
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_weights,
            test_weights,
        )

    def fit(self, data_dictionary: dict[str, Any], dk: FreqaiDataKitchen, **kwargs) -> Any:
        X = data_dictionary.get("train_features")
        y = data_dictionary.get("train_labels")
        train_weights = data_dictionary.get("train_weights")

        X_test = data_dictionary.get("test_features")
        y_test = data_dictionary.get("test_labels")
        test_weights = data_dictionary.get("test_weights")
        validation_features = data_dictionary.get("validation_features")
        validation_labels = data_dictionary.get("validation_labels")
        validation_weights = data_dictionary.get("validation_weights")
        validation_size = self._get_validation_size()

        model_training_parameters = copy.deepcopy(self.model_training_parameters)
        deployment_state = kwargs.get("deployment_state")
        deployment_init_model = None if deployment_state is None else deployment_state[0]
        selection_init_model = None if validation_size != 0 else deployment_init_model

        validation = _ValidationSplit(
            validation_features, validation_labels, validation_weights, validation_size
        )

        start_time = time.time()
        if self._optuna_hyperopt:
            self.optuna_optimize(
                pair=dk.pair,
                namespace=_OPTUNA_NAMESPACES.hp,
                objective=lambda trial: hp_objective(
                    trial,
                    self.regressor,
                    X,
                    y,
                    train_weights,
                    *validation,
                    self.get_optuna_params(dk.pair, _OPTUNA_NAMESPACES.hp),
                    model_training_parameters,
                    self._optuna_config["space_reduction"],
                    self._optuna_config["space_fraction"],
                    model_path=dk.data_path,
                    init_model=selection_init_model,
                    vary_model_seed_by_trial=self._optuna_config["vary_model_seed_by_trial"],
                ),
                direction=optuna.study.StudyDirection.MINIMIZE,
            )

            optuna_hp_params = self.get_optuna_params(dk.pair, _OPTUNA_NAMESPACES.hp)
            if optuna_hp_params:
                model_training_parameters = {
                    **model_training_parameters,
                    **resolve_optuna_model_parameters(self.regressor, optuna_hp_params),
                }

        eval_set, eval_weights = make_test_set_and_weights(
            validation_features,
            validation_labels,
            validation_weights,
            validation_size,
        )

        model = fit_regressor(
            regressor=self.regressor,
            X=X,
            y=y,
            train_weights=train_weights,
            eval_set=eval_set,
            eval_weights=eval_weights,
            model_training_parameters=copy.deepcopy(model_training_parameters),
            init_model=selection_init_model,
            model_path=dk.data_path,
        )
        if X_test is not None and not X_test.empty:
            holdout_predictions = pd.DataFrame(
                model.predict(X_test),
                columns=y_test.columns,
                index=y_test.index,
            )
            holdout_labels, _, _ = dk.label_pipeline.inverse_transform(y_test.copy())
            holdout_predictions, _, _ = dk.label_pipeline.inverse_transform(holdout_predictions)
            self._holdout_rmse[dk.pair] = float(
                sklearn.metrics.root_mean_squared_error(
                    holdout_labels,
                    holdout_predictions,
                    sample_weight=test_weights,
                )
            )
        else:
            self._holdout_rmse[dk.pair] = np.inf
        self._session_fitted_pairs.add(dk.pair)
        self._metric_model_identity[dk.pair] = QuickAdapterRegressorV3._kitchen_model_identity(dk)
        self._loaded_holdout_rmse[dk.pair] = self._holdout_rmse[dk.pair]
        dk.data["extra_returns_per_train"]["holdout_rmse"] = self._holdout_rmse[dk.pair]
        if validation_size != 0:
            refit_model_training_parameters = get_refit_model_training_parameters(
                self.regressor,
                model,
                model_training_parameters,
                selection_init_model,
            )
            data_dictionary["train_features"] = data_dictionary.pop("refit_features")
            data_dictionary["train_labels"] = data_dictionary.pop("refit_labels")
            data_dictionary["train_weights"] = data_dictionary.pop("refit_weights")
            refit_weight_inputs = data_dictionary.pop("refit_weight_inputs")
            if not self.freqai_info.get("fit_live_predictions_candles", 0) or not self.live:
                dk.fit_labels()
            (
                data_dictionary["train_features"],
                data_dictionary["train_labels"],
                data_dictionary["train_weights"],
            ) = self._fit_training_pipelines(
                data_dictionary["train_features"],
                data_dictionary["train_labels"],
                data_dictionary["train_weights"],
                refit_weight_inputs,
                dk,
                dk.pair,
                "refit",
                deployment_state=deployment_state,
            )
            logger.info(
                f"[{dk.pair}] Refitting final model on "
                f"{len(data_dictionary['train_features'])} causally available rows"
            )
            model = fit_regressor(
                regressor=self.regressor,
                X=data_dictionary["train_features"],
                y=data_dictionary["train_labels"],
                train_weights=data_dictionary["train_weights"],
                eval_set=None,
                eval_weights=None,
                model_training_parameters=refit_model_training_parameters,
                init_model=deployment_init_model,
                model_path=dk.data_path,
            )
        time_spent = time.time() - start_time
        self.dd.update_metric_tracker("fit_time", time_spent, dk.pair)

        return model

    def optuna_throttle_callback(
        self,
        pair: str,
        namespace: OptunaNamespace,
        callback: Callable[[], optuna.study.Study | None],
    ) -> None:
        if namespace not in {_OPTUNA_NAMESPACES.label}:
            raise ValueError(
                enum_error_message("namespace", namespace, (_OPTUNA_NAMESPACES.label,))
            )
        if not callable(callback):
            raise ValueError(
                f"Invalid callback value {type(callback).__name__!r}: must be callable"
            )
        self._optuna_label_candles[pair] += 1
        if pair not in self._optuna_label_incremented_pairs:
            self._optuna_label_incremented_pairs.append(pair)
        optuna_label_remaining_candles = self._optuna_label_candle.get(
            pair, 0
        ) - self._optuna_label_candles.get(pair, 0)
        if optuna_label_remaining_candles <= 0:
            try:
                callback()
            except Exception:
                logger.exception(f"[{pair}] Optuna {namespace} callback execution failed")
            finally:
                self.set_optuna_label_candle(pair)
                self._optuna_label_candles[pair] = 0
        else:
            logger.debug(
                f"[{pair}] Optuna {namespace} callback throttled, {optuna_label_remaining_candles} candles until next emission"
            )
        if len(self._optuna_label_incremented_pairs) >= len(self.pairs):
            self._optuna_label_incremented_pairs = []

    def set_initial_historic_predictions(
        self, pred_df: pd.DataFrame, dk: FreqaiDataKitchen, pair: str, strat_df: pd.DataFrame
    ) -> None:
        self._capture_model_metric(dk, pair)
        dk.data.setdefault("extra_returns_per_train", {}).setdefault(
            "holdout_rmse", self._holdout_rmse.get(pair, np.inf)
        )
        super().set_initial_historic_predictions(pred_df, dk, pair, strat_df)
        self.dd.historic_predictions[pair][_PRODUCED_PREDICTION_COLUMN] = False

    def build_strategy_return_arrays(
        self, dataframe: pd.DataFrame, dk: FreqaiDataKitchen, pair: str, trained_timestamp: int
    ) -> None:
        """Calibrate before appending, then return explicitly marked prediction gaps."""
        self._ensure_history_schema(dk, pair)
        if not dataframe.empty:
            self._calibration_current_candles[pair] = pd.to_datetime(
                dataframe["date"].iloc[-1], utc=True, errors="coerce"
            )
        try:
            super().build_strategy_return_arrays(dataframe, dk, pair, trained_timestamp)
            dk.return_dataframe = self._normalise_prediction_returns(dk.return_dataframe)
        finally:
            self._calibration_current_candles.pop(pair, None)

    def _persist_calibration_start(self, pair: str, start: pd.Timestamp) -> None:
        """Persist a UTC boundary without mutating Freqtrade's shared empty extras."""
        if not self.live:
            self._backtest_calibration_starts[pair] = start.isoformat()
            return
        self.dd.get_pair_dict_info(pair)
        pair_info = self.dd.pair_dict[pair]
        extras = pair_info.get("extras", {})
        value = start.isoformat()
        if extras.get(self._CALIBRATION_START_KEY) == value:
            return
        self.dd.pair_dict[pair] = {
            **pair_info,
            "extras": {**extras, self._CALIBRATION_START_KEY: value},
        }
        self.dd.save_drawer_to_disk()

    def _calibration_decision_time(
        self, dk: FreqaiDataKitchen, pair: str, history: pd.DataFrame
    ) -> pd.Timestamp | None:
        """Use the live strategy candle; retain historical fallback for direct callers."""
        if pair in self._calibration_current_candles:
            current = self._calibration_current_candles[pair]
            return current if pd.notna(current) else None
        full_df = getattr(dk, "full_df", None)
        if isinstance(full_df, pd.DataFrame) and "date" in full_df:
            dates = pd.to_datetime(full_df["date"], utc=True, errors="coerce", format="mixed")
            if not dates.empty and pd.notna(dates.max()):
                return dates.max()
        if not history.empty:
            latest = pd.to_datetime(
                history["date_pred"], utc=True, errors="coerce", format="mixed"
            ).max()
            if pd.notna(latest):
                return latest
        return None

    def _migrate_calibration_start(
        self, pair: str, history: pd.DataFrame, decision_time: pd.Timestamp
    ) -> pd.Timestamp:
        """Resume only provable legacy outputs; an ambiguous bootstrap starts cold."""
        produced = (
            _produced_prediction_mask(history) & history["date_pred"].le(decision_time).to_numpy()
        )
        if produced.any():
            start = history.loc[produced, "date_pred"].min()
            logger.info("[%s] Resuming calibration from prediction history", pair)
        else:
            start = decision_time
            logger.info("[%s] Starting calibration after FreqAI bootstrap history", pair)
        self._persist_calibration_start(pair, start)
        return start

    def _calibration_history(
        self,
        dk: FreqaiDataKitchen,
        pair: str,
        history: pd.DataFrame,
        sample_size: int,
    ) -> pd.DataFrame:
        """Select persisted observations for the current calibration period."""
        decision_time = self._calibration_decision_time(dk, pair, history)
        if decision_time is None:
            return history.iloc[:0]
        if self.live:
            self.dd.get_pair_dict_info(pair)
            raw_start = self.dd.pair_dict[pair].get("extras", {}).get(self._CALIBRATION_START_KEY)
        else:
            raw_start = self._backtest_calibration_starts.get(pair)
        start = (
            pd.to_datetime(raw_start, utc=True, errors="coerce")
            if isinstance(raw_start, str)
            else pd.NaT
        )
        if pd.isna(start) or start > decision_time:
            start = self._migrate_calibration_start(pair, history, decision_time)
        elif raw_start != start.isoformat():
            self._persist_calibration_start(pair, start)

        produced = (
            _produced_prediction_mask(history) & history["date_pred"].le(decision_time).to_numpy()
        )
        eligible = history.loc[produced & history["date_pred"].ge(start).to_numpy()]
        max_gap = pd.Timedelta(seconds=sample_size * timeframe_to_seconds(self.config["timeframe"]))
        # Include the persisted boundary itself: history may have been rebuilt
        # after a restart, leaving no rows from the preceding warmup segment.
        gap_starts = eligible.loc[eligible["date_pred"].diff().gt(max_gap), "date_pred"]
        if self.live and not eligible.empty and eligible["date_pred"].iloc[0] - start > max_gap:
            gap_starts = pd.concat([eligible["date_pred"].iloc[:1], gap_starts])
        if not gap_starts.empty:
            start = gap_starts.iloc[-1]
            logger.warning(
                "[%s] Calibration history contains a gap longer than %s; resuming warmup after the gap",
                pair,
                max_gap,
            )
            self._persist_calibration_start(pair, start)
            eligible = history.loc[produced & history["date_pred"].ge(start).to_numpy()]

        last_observation = eligible["date_pred"].max() if not eligible.empty else start
        if decision_time - last_observation > max_gap:
            logger.warning(
                "[%s] Calibration observations are older than %s; starting a new warmup",
                pair,
                max_gap,
            )
            start = decision_time
            self._persist_calibration_start(pair, start)
            eligible = history.loc[produced & history["date_pred"].ge(start).to_numpy()]
        return eligible

    def fit_live_predictions(self, dk: FreqaiDataKitchen, pair: str) -> None:
        fit_live_predictions_candles = self._fit_live_predictions_candles

        if self._optuna_hyperopt:
            self.optuna_throttle_callback(
                pair=pair,
                namespace=_OPTUNA_NAMESPACES.label,
                callback=lambda: self._optimize_labels_as_of_prediction_time(
                    dk,
                    pair,
                    fit_live_predictions_candles,
                ),
            )

        if self.live and pair not in self._session_fitted_pairs:
            self._capture_model_metric(dk, pair)

        history, pred_df, remaining = self._prepare_live_calibration_window(
            dk, pair, fit_live_predictions_candles
        )
        warmed_up = remaining <= 0
        if not warmed_up:
            logger.debug(
                "[%s] Fit live predictions not warmed up: %s produced observations "
                "until warmup completion",
                pair,
                remaining,
            )

        di_values = pred_df.get("DI_values")
        QuickAdapterRegressorV3._live_di_metrics(dk, di_values)

        for label_col in dk.label_list:
            warning = self._live_label_threshold(
                dk,
                pair,
                label_col,
                pred_df,
                di_values,
                warmed_up,
                fit_live_predictions_candles,
            )
            if warning is not None:
                params, outlier_quantile = warning
                logger.warning(
                    "[%s] DI_values Weibull cutoff is invalid "
                    "(params=%r, quantile=%r); using fallback %r",
                    pair,
                    params,
                    outlier_quantile,
                    QuickAdapterRegressorV3._DI_CUTOFF_DEFAULT,
                )

        QuickAdapterRegressorV3._live_label_moments(dk, pair, pred_df, warmed_up)

        label_params = self.get_optuna_params(pair, _OPTUNA_NAMESPACES.label)
        dk.data["extra_returns_per_train"]["label_period_candles"] = label_params.get(
            "label_period_candles"
        )
        dk.data["extra_returns_per_train"]["label_natr_multiplier"] = label_params.get(
            "label_natr_multiplier"
        )

        decision_time = self._calibration_decision_time(dk, pair, history)
        current_holdout_rmse = self._live_holdout_rmse(pair, history, decision_time)
        dk.data["extra_returns_per_train"]["holdout_rmse"] = (
            QuickAdapterRegressorV3._coerce_holdout_rmse(current_holdout_rmse)
        )
        if self.live:
            self._ensure_history_schema(dk, pair)

    def _prepare_live_calibration_window(
        self,
        dk: FreqaiDataKitchen,
        pair: str,
        candles: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, int]:
        """Return history, the prediction window and remaining warmup count."""
        history = _dedupe_historic_predictions_on_date_pred(
            self.dd.historic_predictions[pair], pair
        )
        calibration_history = self._calibration_history(dk, pair, history, candles)
        remaining = candles - len(calibration_history)
        pred_df = calibration_history.tail(candles).reset_index(drop=True)
        return history, pred_df, remaining

    @staticmethod
    def _live_di_metrics(dk: FreqaiDataKitchen, di_values: Any) -> None:
        """Store the DI value mean/std or their neutral fallback."""
        if di_values is not None:
            dk.data["DI_value_mean"] = di_values.mean()
            dk.data["DI_value_std"] = di_values.std(ddof=1)
        else:
            dk.data["DI_value_mean"] = 0.0
            dk.data["DI_value_std"] = 0.0

    def _live_label_threshold(
        self,
        dk: FreqaiDataKitchen,
        pair: str,
        label_col: str,
        pred_df: pd.DataFrame,
        di_values: Any,
        warmed_up: bool,
        candles: int,
    ) -> tuple[Any, Any] | None:
        """Store one label's thresholds; return invalid-cutoff warning data.

        The caller emits the warning so its record keeps this method's name.
        """
        col_prediction_config = get_label_column_config(
            label_col,
            self.label_prediction["default"],
            self.label_prediction["columns"],
        )
        method = col_prediction_config.get("method")
        warning = None
        if method == PREDICTION_METHODS[0]:  # "none"
            return None
        if method != PREDICTION_METHODS[1]:  # "thresholding"
            return None
        if not warmed_up:
            min_pred, max_pred = -2.0, 2.0
            f = [0.0, 0.0, 0.0]
            cutoff = QuickAdapterRegressorV3._DI_CUTOFF_DEFAULT
        else:
            min_pred, max_pred = self.min_max_pred(
                label_col,
                col_prediction_config,
                pred_df,
                candles,
                self.get_optuna_params(pair, _OPTUNA_NAMESPACES.label).get("label_period_candles"),
            )
            di_sample = finite_sample(
                [] if di_values is None else pd.to_numeric(di_values, errors="coerce"),
                positive_only=True,
            )
            f = safe_distribution_fit(
                di_sample,
                sp.stats.weibull_min.fit,
                fallback=(0.0, 0.0, 0.0),
                context=f"[{pair}] di_values_weibull_fit",
                logger=logger,
                min_count=2,
                require_variance=True,
                floc=0,
            )
            outlier_quantile = col_prediction_config.get(
                "outlier_quantile",
                DEFAULTS_LABEL_PREDICTION["outlier_quantile"],
            )
            cutoff = sp.stats.weibull_min.ppf(outlier_quantile, *f)
            if not np.isfinite(cutoff):
                cutoff = QuickAdapterRegressorV3._DI_CUTOFF_DEFAULT
                warning = (f, outlier_quantile)
        dk.data["extra_returns_per_train"][f"{label_col}_minima_threshold"] = min_pred
        dk.data["extra_returns_per_train"][f"{label_col}_maxima_threshold"] = max_pred
        dk.data["extra_returns_per_train"]["DI_value_param1"] = f[0]
        dk.data["extra_returns_per_train"]["DI_value_param2"] = f[1]
        dk.data["extra_returns_per_train"]["DI_value_param3"] = f[2]
        dk.data["extra_returns_per_train"]["DI_cutoff"] = cutoff
        return warning

    @staticmethod
    def _label_sample_fallback(sample: Any) -> tuple[float, float]:
        """Neutral or finite mean/std fallback for a label norm fit."""
        if sample.finite_count == 0:
            return (0.0, 0.0)
        sample_mean = float(np.mean(sample.values))
        sample_std = float(np.std(sample.values, ddof=0))
        return (
            sample_mean if np.isfinite(sample_mean) else 0.0,
            sample_std if np.isfinite(sample_std) else 0.0,
        )

    @staticmethod
    def _live_label_moments(
        dk: FreqaiDataKitchen,
        pair: str,
        pred_df: pd.DataFrame,
        warmed_up: bool,
    ) -> None:
        """Fit label mean/std pairs, falling back to neutral values when needed."""
        dk.data["labels_mean"], dk.data["labels_std"] = {}, {}
        for label_col in dk.label_list + dk.unique_class_list:
            raw_label = pred_df.get(label_col)
            if raw_label is None:
                continue
            # Downtime filling can leave numeric predictions in object-typed columns.
            pred_label = pd.to_numeric(raw_label, errors="coerce")
            if raw_label.dtype == object and pred_label.isna().all():
                continue
            if not warmed_up:
                f = [0.0, 0.0]
            else:
                sample = finite_sample(pred_label)
                fallback = QuickAdapterRegressorV3._label_sample_fallback(sample)
                f = safe_distribution_fit(
                    sample,
                    sp.stats.norm.fit,
                    fallback=fallback,
                    context=f"[{pair}] label_norm_fit:{label_col}",
                    logger=logger,
                    min_count=2,
                    require_variance=True,
                )
            dk.data["labels_mean"][label_col], dk.data["labels_std"][label_col] = (
                f[0],
                f[1],
            )

    def _live_holdout_rmse(
        self,
        pair: str,
        history: pd.DataFrame,
        decision_time: Any,
    ) -> Any:
        """Resolve the current holdout RMSE for live, replay or session-fitted pairs."""
        current_holdout_rmse = self._holdout_rmse.get(pair)
        if not self.live:
            # The replay cursor supplies original per-candle metadata in constant time.
            current_metrics = self._backtest_current_metrics.get(pair, {})
            current_holdout_rmse = current_metrics.get("holdout_rmse", np.inf)
        elif pair not in self._session_fitted_pairs:
            current_holdout_rmse = self._loaded_holdout_rmse.get(pair)
            if (
                current_holdout_rmse is None
                and decision_time is not None
                and "holdout_rmse" in history
            ):
                produced = (
                    _produced_prediction_mask(history)
                    & history["date_pred"].le(decision_time).to_numpy()
                )
                holdout_values = history.loc[produced, "holdout_rmse"]
                if not holdout_values.empty:
                    current_holdout_rmse = holdout_values.iloc[-1]
        return current_holdout_rmse

    def _label_hpo_dataframe_as_of_prediction_time(
        self,
        dk: FreqaiDataKitchen,
        pair: str,
    ) -> pd.DataFrame:
        """Return pair OHLCV bounded to the current FreqAI prediction time.

        An explicit calibration cursor bounds backtest input, including the current candle.
        Without a cursor, infer the next candle from the produced-prediction history.
        Live providers already expose their current candle window.
        """
        pair_dataframe = self.data_provider.get_pair_dataframe(
            pair=pair, timeframe=self.config.get("timeframe")
        )
        if self.live or pair_dataframe.empty:
            return pair_dataframe

        if pair in self._calibration_current_candles:
            current_candle = self._calibration_current_candles[pair]
            if pd.isna(current_candle):
                return pair_dataframe.iloc[:0]
            pair_dates = ensure_datetime_series(pair_dataframe["date"])
            return pair_dataframe.loc[pair_dates <= current_candle]

        history_dates = ensure_datetime_series(self.dd.historic_predictions[pair]["date"])
        if history_dates.empty:
            logger.debug(
                "[%s] Label HPO skipped: no prior predictions to bound the current FreqAI prediction time",
                pair,
            )
            return pair_dataframe.iloc[:0]

        pair_dates = ensure_datetime_series(pair_dataframe["date"])
        full_dates = ensure_datetime_series(dk.full_df["date"])
        current_dates = full_dates.loc[full_dates > history_dates.max()]
        if current_dates.empty:
            logger.debug(
                "[%s] Label HPO skipped: current FreqAI prediction time is unavailable",
                pair,
            )
            return pair_dataframe.iloc[:0]

        return pair_dataframe.loc[pair_dates <= current_dates.min()]

    def _optimize_labels_as_of_prediction_time(
        self,
        dk: FreqaiDataKitchen,
        pair: str,
        fit_live_predictions_candles: int,
    ) -> optuna.study.Study | None:
        label_dataframe = self._label_hpo_dataframe_as_of_prediction_time(dk, pair)
        if label_dataframe.empty:
            return None
        return self.optuna_optimize(
            pair=pair,
            namespace=_OPTUNA_NAMESPACES.label,
            objective=lambda trial: label_objective(
                trial,
                label_dataframe,
                fit_live_predictions_candles,
                self._optuna_config["label_candles_step"],
                min_label_period_candles=self._min_label_period_candles,
                max_label_period_candles=self._max_label_period_candles,
                min_label_natr_multiplier=self._min_label_natr_multiplier,
                max_label_natr_multiplier=self._max_label_natr_multiplier,
            ),
            directions=list(QuickAdapterRegressorV3._OPTUNA_LABEL_DIRECTIONS),
        )

    @staticmethod
    def optuna_validate_value(value: Any) -> float | None:
        return coerce_finite_float(value)

    def min_max_pred(
        self,
        label_col: str,
        col_prediction_config: dict[str, Any],
        pred_df: pd.DataFrame,
        fit_live_predictions_candles: int,
        label_period_candles: int | None,
    ) -> tuple[float, float]:
        if label_period_candles is None or label_period_candles <= 0:
            label_period_candles = int(
                self.ft_params.get("label_period_candles", self._label_defaults[0])
            )
        thresholds_candles = (
            max(2, int(fit_live_predictions_candles / label_period_candles)) * label_period_candles
        )

        pred_label = pred_df.get(label_col)
        if pred_label is None:
            return -2.0, 2.0
        pred_label = pred_label.iloc[-thresholds_candles:].copy()

        selection_method = col_prediction_config["selection_method"]
        threshold_method = col_prediction_config["threshold_method"]
        keep_fraction = col_prediction_config["keep_fraction"]

        if threshold_method == CUSTOM_THRESHOLD_METHODS[0]:  # "median"
            return QuickAdapterRegressorV3.median_min_max(
                pred_label, selection_method, keep_fraction
            )
        elif threshold_method == CUSTOM_THRESHOLD_METHODS[1]:  # "soft_extremum"
            return QuickAdapterRegressorV3.soft_extremum_min_max(
                pred_label,
                col_prediction_config["soft_extremum_alpha"],
                selection_method,
                keep_fraction,
            )
        elif threshold_method in QuickAdapterRegressorV3._SKIMAGE_THRESHOLD_METHODS_SET:
            return QuickAdapterRegressorV3.skimage_min_max(
                pred_label,
                threshold_method,
                selection_method,
                keep_fraction,
            )
        return -2.0, 2.0

    @staticmethod
    def _get_extrema_indices(
        pred_label: pd.Series,
    ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        minima_indices = sp.signal.find_peaks(-pred_label)[0]
        maxima_indices = sp.signal.find_peaks(pred_label)[0]
        logger.debug(
            f"Extrema detection | find_peaks detected: "
            f"{minima_indices.size} minima, {maxima_indices.size} maxima, "
            f"total={minima_indices.size + maxima_indices.size}"
        )
        return minima_indices, maxima_indices

    @staticmethod
    def _calculate_n_kept_extrema(size: int, keep_fraction: float) -> int:
        return max(1, round(size * keep_fraction)) if size > 0 else 0

    @staticmethod
    def _get_ranked_peaks(
        pred_label: pd.Series,
        minima_indices: NDArray[np.intp],
        maxima_indices: NDArray[np.intp],
        keep_fraction: float = 1.0,
    ) -> tuple[pd.Series, pd.Series]:
        n_kept_minima = QuickAdapterRegressorV3._calculate_n_kept_extrema(
            minima_indices.size, keep_fraction
        )
        n_kept_maxima = QuickAdapterRegressorV3._calculate_n_kept_extrema(
            maxima_indices.size, keep_fraction
        )

        pred_label_minima = (
            pred_label.loc[pred_label.iloc[minima_indices].nsmallest(n_kept_minima).index]
            if n_kept_minima > 0
            else pd.Series(dtype=float)
        )
        pred_label_maxima = (
            pred_label.loc[pred_label.iloc[maxima_indices].nlargest(n_kept_maxima).index]
            if n_kept_maxima > 0
            else pd.Series(dtype=float)
        )

        logger.debug(
            f"Extrema filtering | rank_peaks: Kept {n_kept_minima}/{minima_indices.size} minima, "
            f"{n_kept_maxima}/{maxima_indices.size} maxima with keep_fraction={keep_fraction}"
        )
        return pred_label_minima, pred_label_maxima

    @staticmethod
    def _get_ranked_extrema(
        pred_label: pd.Series,
        n_minima: int,
        n_maxima: int,
        keep_fraction: float = 1.0,
    ) -> tuple[pd.Series, pd.Series]:
        n_kept_minima = QuickAdapterRegressorV3._calculate_n_kept_extrema(n_minima, keep_fraction)
        n_kept_maxima = QuickAdapterRegressorV3._calculate_n_kept_extrema(n_maxima, keep_fraction)

        pred_label_minima = (
            pred_label.nsmallest(n_kept_minima) if n_kept_minima > 0 else pd.Series(dtype=float)
        )
        pred_label_maxima = (
            pred_label.nlargest(n_kept_maxima) if n_kept_maxima > 0 else pd.Series(dtype=float)
        )

        logger.debug(
            f"Extrema filtering | rank_extrema: Kept {n_kept_minima}/{n_minima} minima, "
            f"{n_kept_maxima}/{n_maxima} maxima with keep_fraction={keep_fraction}"
        )
        return pred_label_minima, pred_label_maxima

    @staticmethod
    def get_pred_min_max(
        pred_label: pd.Series,
        selection_method: ExtremaSelectionMethod,
        keep_fraction: float = 1.0,
    ) -> tuple[pd.Series, pd.Series]:
        pred_label = pd.to_numeric(pred_label, errors="coerce").where(np.isfinite, np.nan).dropna()
        if pred_label.empty:
            return pd.Series(dtype=float), pd.Series(dtype=float)

        if selection_method == EXTREMA_SELECTION_METHODS[0]:  # "rank_extrema"
            minima_indices, maxima_indices = QuickAdapterRegressorV3._get_extrema_indices(
                pred_label
            )
            pred_label_minima, pred_label_maxima = QuickAdapterRegressorV3._get_ranked_extrema(
                pred_label,
                minima_indices.size,
                maxima_indices.size,
                keep_fraction,
            )

        elif selection_method == EXTREMA_SELECTION_METHODS[1]:  # "rank_peaks"
            minima_indices, maxima_indices = QuickAdapterRegressorV3._get_extrema_indices(
                pred_label
            )
            pred_label_minima, pred_label_maxima = QuickAdapterRegressorV3._get_ranked_peaks(
                pred_label, minima_indices, maxima_indices, keep_fraction
            )

        elif selection_method == EXTREMA_SELECTION_METHODS[2]:  # "partition"
            eps = 10 * np.finfo(float).eps

            pred_label_maxima = pred_label[pred_label > eps]
            pred_label_minima = pred_label[pred_label < -eps]
        else:
            raise ValueError(
                enum_error_message("selection_method", selection_method, EXTREMA_SELECTION_METHODS)
            )

        return pred_label_minima, pred_label_maxima

    @staticmethod
    def _safe_pred(
        pred_label: pd.Series,
        reducer: Callable[[pd.Series], float],
        fallback: float,
    ) -> float:
        try:
            reduced = coerce_finite_float(reducer(pred_label))
        except Exception:
            return fallback
        return fallback if reduced is None else reduced

    # ±2.0 fallbacks are out-of-[-1, 1] normalized-range sentinels.
    @staticmethod
    def safe_min_pred(pred_label: pd.Series) -> float:
        return QuickAdapterRegressorV3._safe_pred(pred_label, lambda series: series.min(), -2.0)

    @staticmethod
    def safe_max_pred(pred_label: pd.Series) -> float:
        return QuickAdapterRegressorV3._safe_pred(pred_label, lambda series: series.max(), 2.0)

    @staticmethod
    def _resolve_min_max(
        min_candidate: float,
        max_candidate: float,
        pred_label: pd.Series,
    ) -> tuple[float, float]:
        if not np.isfinite(min_candidate):
            min_candidate = QuickAdapterRegressorV3.safe_min_pred(pred_label)
        if not np.isfinite(max_candidate):
            max_candidate = QuickAdapterRegressorV3.safe_max_pred(pred_label)
        return min_candidate, max_candidate

    @staticmethod
    def soft_extremum_min_max(
        pred_label: pd.Series,
        alpha: float,
        selection_method: ExtremaSelectionMethod,
        keep_fraction: float = 1.0,
    ) -> tuple[float, float]:
        if alpha < 0:
            raise ValueError(f"Invalid alpha value {alpha!r}: must be >= 0")
        pred_label_minima, pred_label_maxima = QuickAdapterRegressorV3.get_pred_min_max(
            pred_label, selection_method, keep_fraction
        )
        soft_minimum = soft_extremum(pred_label_minima, alpha=-alpha)
        soft_maximum = soft_extremum(pred_label_maxima, alpha=alpha)
        return QuickAdapterRegressorV3._resolve_min_max(soft_minimum, soft_maximum, pred_label)

    @staticmethod
    def median_min_max(
        pred_label: pd.Series,
        selection_method: ExtremaSelectionMethod,
        keep_fraction: float = 1.0,
    ) -> tuple[float, float]:
        pred_label_minima, pred_label_maxima = QuickAdapterRegressorV3.get_pred_min_max(
            pred_label, selection_method, keep_fraction
        )

        min_val = np.nan if pred_label_minima.empty else np.nanmedian(pred_label_minima.to_numpy())

        max_val = np.nan if pred_label_maxima.empty else np.nanmedian(pred_label_maxima.to_numpy())

        return QuickAdapterRegressorV3._resolve_min_max(min_val, max_val, pred_label)

    @staticmethod
    def skimage_min_max(
        pred_label: pd.Series,
        method: SkimageThresholdMethod,
        selection_method: ExtremaSelectionMethod,
        keep_fraction: float = 1.0,
    ) -> tuple[float, float]:
        pred_label_minima, pred_label_maxima = QuickAdapterRegressorV3.get_pred_min_max(
            pred_label, selection_method, keep_fraction
        )

        try:
            threshold_func = getattr(skimage.filters, f"threshold_{method}")
        except AttributeError:
            raise ValueError(
                enum_error_message("skimage threshold method", method, SKIMAGE_THRESHOLD_METHODS)
            ) from None

        min_func = QuickAdapterRegressorV3.apply_skimage_threshold
        max_func = QuickAdapterRegressorV3.apply_skimage_threshold

        min_val = min_func(pred_label_minima, threshold_func)
        max_val = max_func(pred_label_maxima, threshold_func)

        return QuickAdapterRegressorV3._resolve_min_max(min_val, max_val, pred_label)

    @staticmethod
    def apply_skimage_threshold(
        series: pd.Series, threshold_func: Callable[[NDArray[np.floating]], float]
    ) -> float:
        values = series.to_numpy()

        if values.size == 0:
            return np.nan
        if values.size == 1 or np.unique(values).size < 3 or np.allclose(values, values[0]):
            return np.nanmedian(values)
        try:
            return threshold_func(values)
        except Exception as e:
            logger.warning(
                f"Threshold function {threshold_func.__name__} failed on series {series.name}: {e!r}, falling back to median",
                exc_info=True,
            )
            return np.nanmedian(values)

    @staticmethod
    def _hellinger_distance(
        matrix: NDArray[np.floating],
        reference_point: NDArray[np.floating],
        *,
        weights: NDArray[np.floating] | None = None,
        standardized: bool = False,
    ) -> NDArray[np.floating]:
        if standardized:
            variances = np.nanvar(np.sqrt(matrix), axis=0, ddof=1)
            if np.any(variances <= 0):
                raise ValueError(
                    "Invalid data for shellinger metric: "
                    "requires non-zero variance for all objectives"
                )
            weights = 1.0 / variances
        elif weights is None:
            weights = np.ones(matrix.shape[1])

        return (
            np.sqrt(np.nansum(weights * (np.sqrt(matrix) - np.sqrt(reference_point)) ** 2, axis=1))
            / QuickAdapterRegressorV3._SQRT_2
        )

    @staticmethod
    def _power_mean_distance(
        matrix: NDArray[np.floating],
        reference_point: NDArray[np.floating],
        distance_metric: str,
        *,
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
        mode: ValidationMode = _VALIDATION_NONE,  # "none"
        p_ctx: str = "p",
    ) -> NDArray[np.floating]:
        if distance_metric in QuickAdapterRegressorV3._POWER_MEAN_METRICS_SET:
            power = QuickAdapterRegressorV3._POWER_MEAN_MAP[distance_metric]
        else:
            validated_p = QuickAdapterRegressorV3._validate_power_mean_p(p, ctx=p_ctx, mode=mode)
            power = 1.0 if validated_p is None else validated_p
        weights = QuickAdapterRegressorV3._validate_label_weights(
            weights, matrix.shape[1], ctx="weights", mode=mode
        )
        positive_weight = weights > 0
        weights = weights[positive_weight]
        matrix = matrix[:, positive_weight]
        reference_point = reference_point.reshape(-1)[positive_weight]

        return sp.stats.pmean(
            reference_point,
            p=power,
            weights=weights,
        ) - sp.stats.pmean(matrix, p=power, weights=weights, axis=1)

    @staticmethod
    def _weighted_sum_distance(
        matrix: NDArray[np.floating],
        reference_point: NDArray[np.floating],
        *,
        weights: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        return (reference_point - matrix) @ weights

    @staticmethod
    def _distance_to_reference(
        normalized_matrix: NDArray[np.floating],
        reference_point: NDArray[np.floating],
        distance_metric: str,
        *,
        weights: NDArray[np.floating],
        p: float | None,
        method: str,
        apply_abs: bool,
        cdist_kwargs: dict[str, Any],
    ) -> NDArray[np.floating]:
        if distance_metric in QuickAdapterRegressorV3._SCIPY_METRICS_SET:
            return sp.spatial.distance.cdist(
                normalized_matrix,
                reference_point.reshape(1, -1),
                metric=distance_metric,
                **cdist_kwargs,
            ).flatten()

        if distance_metric in {
            QuickAdapterRegressorV3._METRIC_HELLINGER,
            QuickAdapterRegressorV3._METRIC_SHELLINGER,
        }:
            return QuickAdapterRegressorV3._hellinger_distance(
                normalized_matrix,
                reference_point,
                weights=weights,
                standardized=(distance_metric == QuickAdapterRegressorV3._METRIC_SHELLINGER),
            )

        if distance_metric in (
            QuickAdapterRegressorV3._POWER_MEAN_METRICS_SET
            | {QuickAdapterRegressorV3._METRIC_POWER_MEAN}
        ):
            distances = QuickAdapterRegressorV3._power_mean_distance(
                normalized_matrix,
                reference_point,
                distance_metric,
                weights=weights,
                p=p,
                mode=_VALIDATION_WARN,  # "warn"
                p_ctx="label_distance_p",
            )
            return np.abs(distances) if apply_abs else distances

        if distance_metric == QuickAdapterRegressorV3._METRIC_WEIGHTED_SUM:
            assert weights is not None
            distances = QuickAdapterRegressorV3._weighted_sum_distance(
                normalized_matrix,
                reference_point,
                weights=weights,
            )
            return np.abs(distances) if apply_abs else distances

        raise ValueError(
            f"Invalid distance_metric value {distance_metric!r} for {method}: "
            f"supported values are {', '.join(QuickAdapterRegressorV3._DISTANCE_METRICS)}"
        )

    @staticmethod
    def _compromise_programming_scores(
        normalized_matrix: NDArray[np.floating],
        distance_metric: str,
        *,
        distance_kwargs: dict[str, Any],
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
    ) -> NDArray[np.floating]:
        n_samples, n_objectives = normalized_matrix.shape

        if n_samples == 0:
            return np.array([])
        if n_samples == 1:
            return np.array([0.0])

        if weights is None:
            weights = np.ones(n_objectives)

        ideal_point = np.ones(n_objectives)

        return QuickAdapterRegressorV3._distance_to_reference(
            normalized_matrix,
            ideal_point,
            distance_metric,
            weights=weights,
            p=p,
            method=QuickAdapterRegressorV3._METHOD_COMPROMISE_PROGRAMMING,
            apply_abs=False,
            cdist_kwargs=distance_kwargs,
        )

    @staticmethod
    def _pairwise_distance_sums(
        matrix: NDArray[np.floating],
        distance_metric: str,
        *,
        distance_kwargs: dict[str, Any],
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
    ) -> NDArray[np.floating]:
        if matrix.ndim != 2:
            raise ValueError(
                f"Invalid matrix (shape={matrix.shape}, ndim={matrix.ndim}): must be 2-dimensional"
            )
        if matrix.shape[1] == 0:
            raise ValueError(
                f"Invalid matrix (shape={matrix.shape}): must have at least one feature"
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError("Invalid matrix: must contain only finite values (no NaN or inf)")

        n = matrix.shape[0]
        if n == 0:
            return np.array([])
        if n == 1:
            return np.array([0.0])

        pairwise_distances_vector = sp.spatial.distance.pdist(
            matrix, metric=distance_metric, **distance_kwargs
        )

        sums = np.zeros(n, dtype=float)

        idx_i, idx_j = np.triu_indices(n, k=1)
        np.add.at(sums, idx_i, pairwise_distances_vector)
        np.add.at(sums, idx_j, pairwise_distances_vector)

        return sums

    @staticmethod
    def _topsis_scores(
        normalized_matrix: NDArray[np.floating],
        distance_metric: str,
        *,
        distance_kwargs: dict[str, Any],
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
    ) -> NDArray[np.floating]:
        n_samples, n_objectives = normalized_matrix.shape

        if n_samples == 0:
            return np.array([])
        if n_samples == 1:
            return np.array([0.5])

        if weights is None:
            weights = np.ones(n_objectives)

        ideal_point = np.ones(n_objectives)
        anti_ideal_point = np.zeros(n_objectives)

        dist_to_ideal = QuickAdapterRegressorV3._distance_to_reference(
            normalized_matrix,
            ideal_point,
            distance_metric,
            weights=weights,
            p=p,
            method=QuickAdapterRegressorV3._METHOD_TOPSIS,
            apply_abs=True,
            cdist_kwargs=distance_kwargs,
        )
        dist_to_anti_ideal = QuickAdapterRegressorV3._distance_to_reference(
            normalized_matrix,
            anti_ideal_point,
            distance_metric,
            weights=weights,
            p=p,
            method=QuickAdapterRegressorV3._METHOD_TOPSIS,
            apply_abs=True,
            cdist_kwargs=distance_kwargs,
        )

        denominator = dist_to_ideal + dist_to_anti_ideal
        zero_mask = np.isclose(denominator, 0.0)
        denominator[zero_mask] = 1.0
        scores = dist_to_ideal / denominator
        scores[zero_mask] = 0.5

        return scores

    @staticmethod
    def _calculate_trial_distance_to_ideal(
        normalized_matrix: NDArray[np.floating],
        trial_index: int,
        ideal_point_2d: NDArray[np.floating],
        distance_metric: str,
        *,
        distance_kwargs: dict[str, Any],
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
    ) -> float:
        return sp.spatial.distance.cdist(
            normalized_matrix[[trial_index]],
            ideal_point_2d,
            metric=distance_metric,
            **distance_kwargs,
        ).item()

    def _select_best_trial_from_cluster(
        self,
        normalized_matrix: NDArray[np.floating],
        trial_selection_method: DistanceMethod,
        best_cluster_indices: NDArray[np.intp],
        ideal_point_2d: NDArray[np.floating],
        distance_metric: str,
        *,
        distance_kwargs: dict[str, Any],
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
    ) -> tuple[int, float]:
        if best_cluster_indices.size == 1:
            best_trial_index = best_cluster_indices[0]
            best_trial_distance = QuickAdapterRegressorV3._calculate_trial_distance_to_ideal(
                normalized_matrix,
                best_trial_index,
                ideal_point_2d,
                distance_metric,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )
            return best_trial_index, best_trial_distance

        if trial_selection_method == QuickAdapterRegressorV3._METHOD_COMPROMISE_PROGRAMMING:
            scores = QuickAdapterRegressorV3._compromise_programming_scores(
                normalized_matrix[best_cluster_indices],
                distance_metric,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )
        elif trial_selection_method == QuickAdapterRegressorV3._METHOD_TOPSIS:
            scores = QuickAdapterRegressorV3._topsis_scores(
                normalized_matrix[best_cluster_indices],
                distance_metric,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )
        else:
            raise ValueError(
                enum_error_message(
                    "trial_selection_method",
                    trial_selection_method,
                    QuickAdapterRegressorV3._DISTANCE_METHODS,
                )
            )

        min_score_position = np.nanargmin(scores)
        best_trial_index = best_cluster_indices[min_score_position]
        best_trial_distance = QuickAdapterRegressorV3._calculate_trial_distance_to_ideal(
            normalized_matrix,
            best_trial_index,
            ideal_point_2d,
            distance_metric,
            weights=weights,
            p=p,
            distance_kwargs=distance_kwargs,
        )
        return best_trial_index, best_trial_distance

    def _cluster_based_selection(
        self,
        normalized_matrix: NDArray[np.floating],
        cluster_method: ClusterMethod,
        *,
        distance_kwargs: dict[str, Any],
        distance_metric: str,
        selection_method: DistanceMethod,
        trial_selection_method: DistanceMethod,
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
    ) -> NDArray[np.floating]:
        n_samples, n_objectives = normalized_matrix.shape

        if n_samples == 0:
            return np.array([])
        if n_samples == 1:
            return np.array([0.0])

        ideal_point_2d = np.ones((1, n_objectives))

        n_clusters = QuickAdapterRegressorV3._get_n_clusters(normalized_matrix)

        if cluster_method in {
            QuickAdapterRegressorV3._CLUSTER_KMEANS,
            QuickAdapterRegressorV3._CLUSTER_KMEANS2,
        }:
            cluster_centers, cluster_labels = QuickAdapterRegressorV3._fit_kmeans_clusters(
                normalized_matrix, cluster_method, n_clusters
            )

            cluster_center_scores = QuickAdapterRegressorV3._cluster_center_scores(
                cluster_centers,
                selection_method,
                distance_metric,
                weights,
                p,
                distance_kwargs,
            )
            ordered_cluster_indices = np.argsort(cluster_center_scores)

            best_cluster_indices = QuickAdapterRegressorV3._best_nonempty_cluster(
                cluster_labels, ordered_cluster_indices
            )

            trial_distances = np.full(n_samples, np.inf)
            if best_cluster_indices is not None and best_cluster_indices.size > 0:
                best_trial_index, best_trial_distance = self._select_best_trial_from_cluster(
                    normalized_matrix,
                    trial_selection_method,
                    best_cluster_indices,
                    ideal_point_2d,
                    distance_metric,
                    weights=weights,
                    p=p,
                    distance_kwargs=distance_kwargs,
                )
                trial_distances[best_trial_index] = best_trial_distance
            return trial_distances

        elif cluster_method == QuickAdapterRegressorV3._CLUSTER_KMEDOIDS:
            raise DependencyException(
                "label_method='kmedoids' is temporarily disabled because "
                "scikit-learn-extra is not compatible with the current "
                "Python 3.14 Freqtrade image. Use 'kmeans', 'kmeans2', "
                "'knn', 'medoid', 'topsis', or 'compromise_programming'."
            )

        else:
            raise ValueError(
                enum_error_message(
                    "cluster_method",
                    cluster_method,
                    QuickAdapterRegressorV3._CLUSTER_METHODS,
                )
            )

    @staticmethod
    def _fit_kmeans_clusters(
        normalized_matrix: NDArray[np.floating],
        cluster_method: ClusterMethod,
        n_clusters: int,
    ) -> tuple[NDArray[np.floating], NDArray[np.int64]]:
        """Fit kmeans or kmeans2 and return the centers and cluster labels."""
        if cluster_method == QuickAdapterRegressorV3._CLUSTER_KMEANS:
            kmeans = sklearn.cluster.KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(normalized_matrix)
            return kmeans.cluster_centers_, cluster_labels
        if cluster_method == QuickAdapterRegressorV3._CLUSTER_KMEANS2:
            return sp.cluster.vq.kmeans2(normalized_matrix, n_clusters, rng=42, minit="++")
        raise ValueError(f"Unsupported cluster method: {cluster_method!r}")

    @staticmethod
    def _cluster_center_scores(
        cluster_centers: NDArray[np.floating],
        selection_method: DistanceMethod,
        distance_metric: str,
        weights: NDArray[np.floating] | None,
        p: float | None,
        distance_kwargs: dict[str, Any],
    ) -> NDArray[np.floating]:
        """Score cluster centers with the requested selection method."""
        if selection_method == QuickAdapterRegressorV3._METHOD_COMPROMISE_PROGRAMMING:
            return QuickAdapterRegressorV3._compromise_programming_scores(
                cluster_centers,
                distance_metric,
                weights=weights,
                distance_kwargs=distance_kwargs,
                p=p,
            )
        if selection_method == QuickAdapterRegressorV3._METHOD_TOPSIS:
            return QuickAdapterRegressorV3._topsis_scores(
                cluster_centers,
                distance_metric,
                weights=weights,
                distance_kwargs=distance_kwargs,
                p=p,
            )
        raise ValueError(
            enum_error_message(
                "selection_method",
                selection_method,
                QuickAdapterRegressorV3._DISTANCE_METHODS,
            )
        )

    @staticmethod
    def _best_nonempty_cluster(
        cluster_labels: NDArray[np.int64], ordered_cluster_indices: NDArray[np.intp]
    ) -> NDArray[np.intp] | None:
        """Return the indices of the first cluster holding at least one sample."""
        for cluster_index in ordered_cluster_indices:
            cluster_indices = np.flatnonzero(cluster_labels == cluster_index)
            if cluster_indices.size > 0:
                return cluster_indices
        return None

    @staticmethod
    def _knn_based_selection(
        normalized_matrix: NDArray[np.floating],
        aggregation: DensityAggregation,
        *,
        distance_kwargs: dict[str, Any],
        distance_metric: str,
        n_neighbors: int,
        weights: NDArray[np.floating] | None = None,
        p: float | None = None,
        aggregation_param: float | None = None,
    ) -> NDArray[np.floating]:
        n_samples, _ = normalized_matrix.shape

        if n_samples == 0:
            return np.array([])
        if n_samples == 1:
            return np.array([0.0])

        k = min(n_neighbors, n_samples - 1)
        if k < 1:
            return np.full(n_samples, np.inf)
        distances = sp.spatial.distance.squareform(
            sp.spatial.distance.pdist(normalized_matrix, metric=distance_metric, **distance_kwargs)
        )
        np.fill_diagonal(distances, np.inf)
        distances.partition(k - 1, axis=1)
        neighbor_distances = distances[:, :k]

        if neighbor_distances.shape[1] < 1:
            return np.full(n_samples, np.inf)

        return QuickAdapterRegressorV3._aggregate_neighbor_distances(
            neighbor_distances, aggregation, aggregation_param
        )

    @staticmethod
    def _aggregate_neighbor_distances(
        neighbor_distances: NDArray[np.floating],
        aggregation: DensityAggregation,
        aggregation_param: float | None,
    ) -> NDArray[np.floating]:
        """Aggregate neighbour distances with the requested density aggregation."""
        if aggregation == QuickAdapterRegressorV3._DENSITY_AGG_POWER_MEAN:
            power = QuickAdapterRegressorV3._aggregation_parameter(aggregation_param, aggregation)
            if power is None:
                power = 1.0
            power = QuickAdapterRegressorV3._validate_power_mean_p(
                power,
                ctx="label_density_aggregation_param",
            )
            assert power is not None
            return np.asarray(sp.stats.pmean(neighbor_distances, p=power, axis=1))
        if aggregation == QuickAdapterRegressorV3._DENSITY_AGG_QUANTILE:
            quantile = QuickAdapterRegressorV3._aggregation_parameter(
                aggregation_param, aggregation
            )
            if quantile is None:
                quantile = 0.5
            quantile = QuickAdapterRegressorV3._validate_quantile_q(
                quantile,
                ctx="label_density_aggregation_param",
            )
            assert quantile is not None
            return np.asarray(np.nanquantile(neighbor_distances, quantile, axis=1))
        if aggregation == QuickAdapterRegressorV3._DENSITY_AGG_MIN:
            return np.nanmin(neighbor_distances, axis=1)
        if aggregation == QuickAdapterRegressorV3._DENSITY_AGG_MAX:
            return np.nanmax(neighbor_distances, axis=1)
        raise ValueError(
            enum_error_message(
                "aggregation",
                aggregation,
                QuickAdapterRegressorV3._DENSITY_AGGREGATIONS,
            )
        )

    @staticmethod
    def _aggregation_parameter(
        aggregation_param: float | None, aggregation: DensityAggregation
    ) -> float | None:
        """Return the configured aggregation parameter or its canonical default."""
        if aggregation_param is not None:
            return aggregation_param
        return QuickAdapterRegressorV3._get_label_density_aggregation_param_default(aggregation)

    @staticmethod
    def _normalize_objective_values(
        objective_values_matrix: NDArray[np.floating],
        directions: list[optuna.study.StudyDirection],
    ) -> NDArray[np.floating]:
        QuickAdapterRegressorV3._validate_objective_matrix(objective_values_matrix, directions)
        n_objectives = objective_values_matrix.shape[1]
        normalized_matrix = np.zeros_like(objective_values_matrix, dtype=float)
        for i in range(n_objectives):
            normalized_matrix[:, i] = QuickAdapterRegressorV3._normalize_objective_column(
                objective_values_matrix[:, i], directions[i]
            )

        if not np.all(np.isfinite(normalized_matrix)):
            raise ValueError(
                "Invalid normalized_matrix: must contain only finite values after normalization"
            )

        return normalized_matrix

    @staticmethod
    def _validate_objective_matrix(
        objective_values_matrix: NDArray[np.floating],
        directions: list[optuna.study.StudyDirection],
    ) -> None:
        """Validate the study-history matrix shape and its directions."""
        if objective_values_matrix.ndim != 2:
            raise ValueError(
                f"Invalid objective_values_matrix (shape={objective_values_matrix.shape}, "
                f"ndim={objective_values_matrix.ndim}): must be 2-dimensional"
            )

        n_samples, n_objectives = objective_values_matrix.shape
        if n_samples == 0 or n_objectives == 0:
            raise ValueError(
                "Invalid objective_values_matrix: must have at least one sample and one objective"
            )

        if len(directions) != n_objectives:
            raise ValueError(
                f"Invalid directions: length ({len(directions)}) must match number of objectives ({n_objectives})"
            )

    @staticmethod
    def _normalize_finite_objective_values(
        finite_col: NDArray[np.floating],
        current_direction: optuna.study.StudyDirection,
        has_pos_inf: bool,
        has_neg_inf: bool,
    ) -> NDArray[np.floating]:
        """Scale finite values, collapsing near-constant columns to 0.5."""
        finite_min_val = np.min(finite_col)
        finite_max_val = np.max(finite_col)
        finite_range_val = finite_max_val - finite_min_val

        if finite_range_val < 10 * np.finfo(float).eps:
            if has_pos_inf and has_neg_inf:
                return np.full_like(finite_col, 0.5)
            if has_pos_inf:
                return np.full_like(
                    finite_col,
                    0.0 if current_direction == optuna.study.StudyDirection.MAXIMIZE else 1.0,
                )
            if has_neg_inf:
                return np.full_like(
                    finite_col,
                    1.0 if current_direction == optuna.study.StudyDirection.MAXIMIZE else 0.0,
                )
            return np.full_like(finite_col, 0.5)

        if current_direction == optuna.study.StudyDirection.MAXIMIZE:
            return (finite_col - finite_min_val) / finite_range_val
        return (finite_max_val - finite_col) / finite_range_val

    @staticmethod
    def _normalize_objective_column(
        current_column: NDArray[np.floating],
        current_direction: optuna.study.StudyDirection,
    ) -> NDArray[np.floating]:
        """Scale one objective column to [0, 1], honoring its direction."""
        is_neg_inf_mask = np.isneginf(current_column)
        is_pos_inf_mask = np.isposinf(current_column)
        normalized = np.zeros_like(current_column, dtype=float)
        if current_direction == optuna.study.StudyDirection.MAXIMIZE:
            normalized[is_neg_inf_mask] = 0.0
            normalized[is_pos_inf_mask] = 1.0
        else:
            normalized[is_neg_inf_mask] = 1.0
            normalized[is_pos_inf_mask] = 0.0

        is_finite_mask = np.isfinite(current_column)
        if np.any(is_finite_mask):
            normalized[is_finite_mask] = QuickAdapterRegressorV3._normalize_finite_objective_values(
                current_column[is_finite_mask],
                current_direction,
                bool(np.any(is_pos_inf_mask)),
                bool(np.any(is_neg_inf_mask)),
            )

        return normalized

    @staticmethod
    def _non_constant_objective_indices(
        normalized_matrix: NDArray[np.floating],
    ) -> NDArray[np.intp]:
        if normalized_matrix.ndim != 2:
            raise ValueError(
                f"Invalid normalized_matrix (shape={normalized_matrix.shape}, "
                f"ndim={normalized_matrix.ndim}): must be 2-dimensional"
            )
        if not np.all(np.isfinite(normalized_matrix)):
            raise ValueError(
                "Invalid normalized_matrix: must contain only finite values (no NaN or inf)"
            )
        non_constant_mask = np.array(
            [
                # ``rtol=0``: pure absolute tolerance on [0,1]-normalized columns;
                # any finite rtol would leak column magnitude into the threshold.
                not np.allclose(
                    normalized_matrix[:, column_index],
                    normalized_matrix[0, column_index],
                    rtol=0.0,
                    atol=QuickAdapterRegressorV3._NON_CONSTANT_OBJECTIVE_ATOL,
                )
                for column_index in range(normalized_matrix.shape[1])
            ],
            dtype=bool,
        )
        return np.flatnonzero(non_constant_mask)

    @staticmethod
    def _select_lowest_number_trial(
        trials: list[optuna.trial.FrozenTrial],
    ) -> optuna.trial.FrozenTrial:
        return min(trials, key=lambda trial: trial.number)

    @staticmethod
    def _select_best_trial_by_distance(
        trials: list[optuna.trial.FrozenTrial],
        distances: NDArray[np.floating],
    ) -> optuna.trial.FrozenTrial:
        if distances.size != len(trials):
            raise ValueError(
                f"Invalid trial distances length {distances.size}: "
                f"must match trials length {len(trials)}"
            )

        candidates = [
            (float(distance), trial.number, trial)
            for trial, distance in zip(trials, distances, strict=False)
            if np.isfinite(distance)
        ]
        if not candidates:
            logger.warning(
                "_select_best_trial_by_distance: All %d candidate distances "
                "are non-finite; falling back to lowest trial number",
                len(trials),
            )
            return QuickAdapterRegressorV3._select_lowest_number_trial(trials)
        return min(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2]

    @staticmethod
    def _get_n_clusters(
        matrix: NDArray[np.floating],
        *,
        min_n_clusters: int = 2,
        max_n_clusters: int = 10,
    ) -> int:
        n_samples = matrix.shape[0]
        if n_samples <= 1:
            return 1
        n_uniques = np.unique(matrix, axis=0).shape[0]
        upper_bound = min(max_n_clusters, n_uniques, n_samples)
        if upper_bound < 2:
            return 1
        lower_bound = min(min_n_clusters, upper_bound)
        if n_uniques <= 3:
            return min(n_uniques, upper_bound)
        n_clusters = round((np.log2(n_uniques) + np.sqrt(n_uniques)) / 2.0)
        return min(max(lower_bound, n_clusters), upper_bound)

    @staticmethod
    def _validate_selection_matrix(
        normalized_matrix: NDArray[np.floating],
    ) -> tuple[int, int]:
        """Validate the normalized matrix used for label selection."""
        if normalized_matrix.ndim != 2:
            raise ValueError(
                f"Invalid normalized_matrix (shape={normalized_matrix.shape}, "
                f"ndim={normalized_matrix.ndim}): must be 2-dimensional"
            )

        n_samples, n_objectives = normalized_matrix.shape
        if n_samples == 0 or n_objectives == 0:
            raise ValueError(
                "Invalid normalized_matrix: must have at least one sample and one objective"
            )
        if not np.all(np.isfinite(normalized_matrix)):
            raise ValueError(
                "Invalid normalized_matrix: must contain only finite values (no NaN or inf)"
            )
        return n_samples, n_objectives

    @staticmethod
    def _filter_cluster_positive_weights(
        normalized_matrix: NDArray[np.floating],
        weights: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Drop zero-weight objectives before cluster-based selection."""
        positive_weight = weights > 0.0
        if not np.all(positive_weight):
            return normalized_matrix[:, positive_weight], weights[positive_weight]
        return normalized_matrix, weights

    def _resolve_projected_label_weights(
        self,
        label_weights: Any,
        original_n_objectives: int | None,
        objective_indices: NDArray[np.intp] | None,
        n_objectives: int,
    ) -> NDArray[np.floating]:
        """Slice per-objective label weights down to the active objectives."""
        if (
            label_weights is not None
            and original_n_objectives is not None
            and objective_indices is not None
            and original_n_objectives != n_objectives
        ):
            try:
                label_weights_array = np.asarray(label_weights, dtype=float)
            except (ValueError, TypeError):
                label_weights_array = None
            if label_weights_array is not None and label_weights_array.ndim == 1:
                if label_weights_array.size != original_n_objectives:
                    raise ValueError(
                        f"Invalid label_weights size {label_weights_array.size}: "
                        f"must match original objective count {original_n_objectives}"
                    )
                # Validate the full vector so projection cannot hide invalid weights.
                # Slice the original weights before normalizing the active objectives
                # to avoid underflow from a huge weight on a dropped constant objective.
                QuickAdapterRegressorV3._validate_label_weights(
                    label_weights_array,
                    original_n_objectives,
                    ctx="label_weights",
                    mode=_VALIDATION_RAISE,  # "raise"
                )
                sliced_weights = label_weights_array[objective_indices]
                if not sliced_weights.any():
                    logger.warning(
                        "label_weights sliced to non-constant objectives "
                        "is all-zero (indices=%s, original=%s); "
                        "falling back to uniform weights",
                        objective_indices.tolist(),
                        label_weights_array.tolist(),
                        stacklevel=2,
                    )
                    label_weights = None
                else:
                    label_weights = sliced_weights
        return QuickAdapterRegressorV3._validate_label_weights(
            label_weights,
            n_objectives,
            ctx="label_weights",
            mode=_VALIDATION_RAISE,  # "raise"
        )

    @staticmethod
    def _distance_based_selection(
        normalized_matrix: NDArray[np.floating],
        selection_method: SelectionMethod,
        method: str,
        distance_metric: str,
        weights: NDArray[np.floating],
        p: float | None,
        distance_kwargs: dict[str, Any],
    ) -> NDArray[np.floating]:
        """Score a distance-category label method."""
        if method == QuickAdapterRegressorV3._METHOD_COMPROMISE_PROGRAMMING:
            return QuickAdapterRegressorV3._compromise_programming_scores(
                normalized_matrix,
                distance_metric,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )
        if method == QuickAdapterRegressorV3._METHOD_TOPSIS:
            return QuickAdapterRegressorV3._topsis_scores(
                normalized_matrix,
                distance_metric,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )
        raise ValueError(
            enum_error_message(
                "label_method",
                selection_method,
                QuickAdapterRegressorV3._SELECTION_METHODS,
            )
        )

    @staticmethod
    def _density_based_selection(
        normalized_matrix: NDArray[np.floating],
        selection_method: SelectionMethod,
        method: str,
        label_config: dict[str, Any],
        weights: NDArray[np.floating],
        p: float | None,
        distance_kwargs: dict[str, Any],
    ) -> NDArray[np.floating]:
        """Score a density-category label method."""
        density_method = cast("DensityMethod", method)
        density_metric = label_config["distance_metric"]

        if density_method == QuickAdapterRegressorV3._DENSITY_KNN:
            knn_n_neighbors = int(label_config["n_neighbors"])
            knn_aggregation = cast("DensityAggregation", label_config["aggregation"])
            if knn_aggregation not in QuickAdapterRegressorV3._DENSITY_AGGREGATIONS_SET:
                raise ValueError(
                    f"Invalid aggregation value in label_config {knn_aggregation!r}: "
                    f"supported values are {', '.join(QuickAdapterRegressorV3._DENSITY_AGGREGATIONS)}"
                )
            knn_aggregation_param = label_config["aggregation_param"]
            return QuickAdapterRegressorV3._knn_based_selection(
                normalized_matrix,
                knn_aggregation,
                distance_metric=density_metric,
                n_neighbors=knn_n_neighbors,
                weights=weights,
                p=p,
                aggregation_param=knn_aggregation_param,
                distance_kwargs=distance_kwargs,
            )

        if density_method == QuickAdapterRegressorV3._DENSITY_MEDOID:
            return QuickAdapterRegressorV3._pairwise_distance_sums(
                normalized_matrix,
                density_metric,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )

        raise ValueError(
            enum_error_message(
                "label_method",
                selection_method,
                QuickAdapterRegressorV3._SELECTION_METHODS,
            )
        )

    def _calculate_distances(
        self,
        normalized_matrix: NDArray[np.floating],
        selection_method: SelectionMethod,
        objective_indices: NDArray[np.intp] | None = None,
        original_n_objectives: int | None = None,
    ) -> NDArray[np.floating]:
        n_samples, n_objectives = QuickAdapterRegressorV3._validate_selection_matrix(
            normalized_matrix
        )

        label_config = self._resolve_label_method_config(selection_method)
        method = label_config["method"]
        category = label_config["category"]

        weights = self._resolve_projected_label_weights(
            self.ft_params.get("label_weights"),
            original_n_objectives,
            objective_indices,
            n_objectives,
        )
        if category == QuickAdapterRegressorV3._CATEGORY_CLUSTER:
            normalized_matrix, weights = QuickAdapterRegressorV3._filter_cluster_positive_weights(
                normalized_matrix, weights
            )

        if n_samples == 1 and method in {
            QuickAdapterRegressorV3._SELECTION_MEDOID,
            QuickAdapterRegressorV3._SELECTION_KMEANS,
            QuickAdapterRegressorV3._SELECTION_KMEANS2,
            QuickAdapterRegressorV3._SELECTION_KMEDOIDS,
            QuickAdapterRegressorV3._SELECTION_KNN,
        }:
            return np.array([0.0])

        distance_metric = label_config["distance_metric"]
        p = QuickAdapterRegressorV3._resolve_p_order(
            distance_metric,
            self.ft_params.get("label_p_order"),
            ctx=f"label_p_order for {method}",
            mode=_VALIDATION_NONE,  # "none"
        )
        distance_kwargs = (
            QuickAdapterRegressorV3._prepare_distance_kwargs(
                distance_metric,
                weights=weights,
                p=p,
                mode=_VALIDATION_WARN,  # "warn"
                metric_ctx=f"label_{category}_metric",
                reference_matrix=normalized_matrix,
            )
            if distance_metric in QuickAdapterRegressorV3._SCIPY_METRICS_SET and n_samples > 1
            else {}
        )

        if category == QuickAdapterRegressorV3._CATEGORY_DISTANCE:
            return QuickAdapterRegressorV3._distance_based_selection(
                normalized_matrix,
                selection_method,
                method,
                distance_metric,
                weights,
                p,
                distance_kwargs,
            )

        if category == QuickAdapterRegressorV3._CATEGORY_CLUSTER:
            cluster_metric = label_config["distance_metric"]
            cluster_selection_method = label_config["selection_method"]
            trial_selection_method = label_config["trial_selection_method"]

            return self._cluster_based_selection(
                normalized_matrix,
                method,
                distance_metric=cluster_metric,
                selection_method=cluster_selection_method,
                trial_selection_method=trial_selection_method,
                weights=weights,
                p=p,
                distance_kwargs=distance_kwargs,
            )

        if category == QuickAdapterRegressorV3._CATEGORY_DENSITY:
            return QuickAdapterRegressorV3._density_based_selection(
                normalized_matrix,
                selection_method,
                method,
                label_config,
                weights,
                p,
                distance_kwargs,
            )

        raise ValueError(
            enum_error_message(
                "label_method",
                selection_method,
                QuickAdapterRegressorV3._SELECTION_METHODS,
            )
        )

    def _get_multi_objective_study_best_trial(
        self, namespace: OptunaNamespace, study: optuna.study.Study
    ) -> optuna.trial.FrozenTrial | None:
        if namespace not in {_OPTUNA_NAMESPACES.label}:
            raise ValueError(
                enum_error_message("namespace", namespace, (_OPTUNA_NAMESPACES.label,))
            )
        n_objectives = len(study.directions)
        if n_objectives < 2:
            raise ValueError(
                f"Multi-objective study must have at least 2 objectives, but got {n_objectives}"
            )
        if not QuickAdapterRegressorV3.optuna_study_has_best_trials(study):
            return None

        label_method = self.ft_params.get(
            "label_method", QuickAdapterRegressorV3.LABEL_METHOD_DEFAULT
        )  # "compromise_programming"

        best_trials = [
            trial
            for trial in study.best_trials
            if (
                isinstance(trial.values, list)
                and len(trial.values) == n_objectives
                and all(
                    isinstance(value, (int, float)) and (np.isfinite(value) or np.isinf(value))
                    for value in trial.values
                )
            )
        ]
        if not best_trials:
            return None

        objective_values_matrix = np.array([trial.values for trial in best_trials], dtype=float)
        normalized_matrix = QuickAdapterRegressorV3._normalize_objective_values(
            objective_values_matrix, study.directions
        )
        original_n_objectives = normalized_matrix.shape[1]
        non_constant_objective_indices = QuickAdapterRegressorV3._non_constant_objective_indices(
            normalized_matrix
        )
        if non_constant_objective_indices.size == 0:
            return QuickAdapterRegressorV3._select_lowest_number_trial(best_trials)
        normalized_matrix = normalized_matrix[:, non_constant_objective_indices]

        trial_distances = self._calculate_distances(
            normalized_matrix,
            selection_method=label_method,
            objective_indices=non_constant_objective_indices,
            original_n_objectives=original_n_objectives,
        )

        return QuickAdapterRegressorV3._select_best_trial_by_distance(best_trials, trial_distances)

    def _optuna_single_objective_results(
        self, pair: str, namespace: OptunaNamespace, study: optuna.study.Study
    ) -> dict[str, Any] | None:
        """Persist and collect single-objective best results, or None."""
        if not QuickAdapterRegressorV3.optuna_study_has_best_trial(study):
            return None
        self.set_optuna_value(pair, namespace, study.best_value)
        self.set_optuna_params(pair, namespace, study.best_params)
        return {
            "value": self.get_optuna_value(pair, namespace),
            **self.get_optuna_params(pair, namespace),
        }

    def _optuna_multi_objective_results(
        self, pair: str, namespace: OptunaNamespace, study: optuna.study.Study
    ) -> tuple[dict[str, Any] | None, str, Exception | None]:
        """Persist and collect multi-objective best results.

        Returns the best results, the metric log suffix and any selection
        error so the caller keeps its exception log record in place.
        """
        try:
            best_trial = self._get_multi_objective_study_best_trial(namespace, study)
        except Exception as error:
            return None, "", error
        if not best_trial:
            return None, "", None
        self.set_optuna_values(pair, namespace, best_trial.values)
        self.set_optuna_params(pair, namespace, best_trial.params)
        study_best_results = {
            "values": self.get_optuna_values(pair, namespace),
            **self.get_optuna_params(pair, namespace),
        }
        label_config = self._resolve_label_method_config(
            self.ft_params.get("label_method", QuickAdapterRegressorV3.LABEL_METHOD_DEFAULT)
        )
        return (
            study_best_results,
            f" ({format_dict(label_config, style=_FORMAT_STYLE_PARAMS)})",
            None,
        )

    def _optuna_selection_is_persistable(
        self, namespace: OptunaNamespace, study: optuna.study.Study
    ) -> bool:
        """True when the persisted study selection schema can be reused."""
        if namespace != _OPTUNA_NAMESPACES.label:
            return True
        return study.user_attrs.get("selection_metadata") == self._optuna_label_selection_metadata()

    def optuna_optimize(
        self,
        pair: str,
        namespace: OptunaNamespace,
        objective: ObjectiveFuncType,
        direction: optuna.study.StudyDirection | None = None,
        directions: list[optuna.study.StudyDirection] | None = None,
    ) -> optuna.study.Study | None:
        is_study_single_objective, objective_type = (
            QuickAdapterRegressorV3._validate_study_directions(
                direction, directions, allow_none=True
            )
        )
        study = self.optuna_create_study(
            pair=pair,
            namespace=namespace,
            direction=direction,
            directions=directions,
        )
        if not study:
            return

        if self._optuna_config.get("warm_start"):
            self.optuna_enqueue_previous_best_params(pair, namespace, study)

        logger.info(f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt started")
        start_time = time.time()
        try:
            study.optimize(
                objective,
                n_trials=self._optuna_config["n_trials"],
                n_jobs=self._optuna_config["n_jobs"],
                timeout=self._optuna_config["timeout"],
                gc_after_trial=True,
            )
        except Exception:
            time_spent = time.time() - start_time
            logger.exception(
                f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt failed ({time_spent:.2f} secs)"
            )
            return

        time_spent = time.time() - start_time
        if is_study_single_objective:
            study_best_results = self._optuna_single_objective_results(pair, namespace, study)
            metric_log_msg = ""
        else:
            study_best_results, metric_log_msg, selection_error = (
                self._optuna_multi_objective_results(pair, namespace, study)
            )
            if selection_error is not None:
                logger.exception(
                    f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt failed ({time_spent:.2f} secs)",
                    exc_info=selection_error,
                )
                return
        if study_best_results is None:
            logger.error(
                f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt failed ({time_spent:.2f} secs): no study best trial found"
            )
            return
        logger.info(
            f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt completed"
            f"{metric_log_msg} ({time_spent:.2f} secs)"
        )
        if study_best_results:
            logger.info(
                f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt best params: {format_dict(study_best_results, style=_FORMAT_STYLE_DICT)}"
            )
        if not self.optuna_validate_params(pair, namespace, study):
            logger.warning(
                f"[{pair}] Optuna {namespace} {objective_type} objective hyperopt best params found has invalid optimization target value(s)"
            )
        if self.live:
            if not self._optuna_selection_is_persistable(namespace, study):
                logger.warning(
                    f"[{pair}] Optuna {namespace} best params not persisted: "
                    "the preserved study selection schema is incompatible"
                )
            else:
                self.optuna_save_best_params(pair, namespace)
        return study

    @staticmethod
    def _optuna_quarantine_journal(journal_path: Path, pair: str, cause: Exception) -> Path | None:
        """Atomically move a corrupt Optuna journal aside.

        Return the quarantine path on success, or ``None`` if
        ``journal_path`` is missing (caller propagates the original
        error). ``OSError`` from the rename is re-raised so operator-
        actionable filesystem failures (RO mount, EXDEV, ENOSPC) are
        not masked.
        """
        if not journal_path.exists():
            return None
        quarantine_path = _optuna_quarantine_path(
            journal_path,
            datetime.now(timezone.utc),
            tag=QuickAdapterRegressorV3._OPTUNA_JOURNAL_QUARANTINE_TAG,
            limit=QuickAdapterRegressorV3._OPTUNA_JOURNAL_QUARANTINE_TIE_BREAK_LIMIT,
        )
        try:
            journal_path.rename(quarantine_path)
        except OSError:
            logger.exception(f"[{pair}] Optuna journal {journal_path.name} quarantine failed")
            raise
        logger.warning(
            f"[{pair}] Optuna journal {journal_path.name} corrupt ({cause!r}); "
            f"quarantined to {quarantine_path.name}; resuming with fresh journal"
        )
        return quarantine_path

    @staticmethod
    def _optuna_journal_has_corrupt_tail(journal_path: Path) -> bool:
        """Detect a deferred-raise hazard at EOF of an Optuna journal log file."""
        if not journal_path.exists():
            return False
        try:
            size = journal_path.stat().st_size
            if size == 0:
                return False
            with journal_path.open("rb") as journal_file:
                probe_bytes = QuickAdapterRegressorV3._OPTUNA_JOURNAL_TAIL_PROBE_BYTES
                journal_file.seek(max(0, size - probe_bytes))
                tail = journal_file.read()
                if not tail.endswith(b"\n"):
                    return True
                last_newline = tail.rfind(b"\n", 0, len(tail) - 1)
                while last_newline == -1 and len(tail) < size:
                    read_end = size - len(tail)
                    read_start = max(0, read_end - probe_bytes)
                    journal_file.seek(read_start)
                    tail = journal_file.read(read_end - read_start) + tail
                    last_newline = tail.rfind(b"\n", 0, len(tail) - 1)
        except OSError:
            return False
        if last_newline == -1:
            last_line = tail[:-1]
            fail_open_missing_op_code = (
                size > QuickAdapterRegressorV3._OPTUNA_JOURNAL_TAIL_PROBE_BYTES
            )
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
        op_code = record.get(QuickAdapterRegressorV3._OPTUNA_JOURNAL_OP_CODE_KEY)
        if op_code is None and fail_open_missing_op_code:
            return False
        return (
            type(op_code) is not int
            or op_code not in QuickAdapterRegressorV3._OPTUNA_JOURNAL_OPERATION_CODES
        )

    def optuna_create_storage(self, pair: str) -> optuna.storages.BaseStorage:
        if not self.live:
            return optuna.storages.InMemoryStorage()

        storage_dir = self.full_path
        storage_filename = f"optuna-{pair.split('/')[0]}"
        storage_backend = self._optuna_config.get("storage")
        if storage_backend == QuickAdapterRegressorV3._STORAGE_FILE:
            journal_path = storage_dir / f"{storage_filename}.log"

            # Pre-validate EOF: close the ``read_logs`` deferred-raise gap (see helper).
            if QuickAdapterRegressorV3._optuna_journal_has_corrupt_tail(journal_path):
                QuickAdapterRegressorV3._optuna_quarantine_journal(
                    journal_path,
                    pair,
                    ValueError("trailing journal record is truncated or malformed JSON"),
                )

            def _build_journal_storage() -> JournalStorage:
                return JournalStorage(JournalFileBackend(str(journal_path)))

            try:
                storage = _build_journal_storage()
            except (KeyError, AssertionError, TypeError, ValueError) as exc:
                # Replay-time corruption: quarantine + retry once. ``OSError`` is
                # excluded from the tuple — FS failures stay operator-actionable.
                quarantined = QuickAdapterRegressorV3._optuna_quarantine_journal(
                    journal_path, pair, exc
                )
                if quarantined is None:
                    raise
                storage = _build_journal_storage()
        elif storage_backend == QuickAdapterRegressorV3._STORAGE_SQLITE:
            storage = optuna.storages.RDBStorage(
                url=f"sqlite:///{storage_dir}/{storage_filename}.sqlite",
                heartbeat_interval=60,
                failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=3),
            )
        else:
            raise ValueError(
                enum_error_message(
                    "optuna storage_backend",
                    storage_backend,
                    QuickAdapterRegressorV3._OPTUNA_STORAGE_BACKENDS,
                )
            )
        return storage

    def optuna_create_pruner(self, is_single_objective: bool) -> optuna.pruners.BasePruner:
        if is_single_objective:
            return optuna.pruners.HyperbandPruner(min_resource=self._optuna_config["min_resource"])
        else:
            return optuna.pruners.NopPruner()

    def optuna_create_sampler(
        self, sampler: OptunaSampler | None = None
    ) -> optuna.samplers.BaseSampler:
        if sampler is None:
            sampler = self._optuna_config.get(
                "sampler",
            )
        match sampler:
            case None:
                raise ValueError(
                    enum_error_message(
                        "optuna sampler",
                        sampler,
                        QuickAdapterRegressorV3._OPTUNA_SAMPLERS,
                    )
                )
            case QuickAdapterRegressorV3._OPTUNA_SAMPLERS.tpe:
                return optuna.samplers.TPESampler(
                    n_startup_trials=self._optuna_config["n_startup_trials"],
                    multivariate=True,
                    group=True,
                    constant_liar=self._optuna_config["n_jobs"] > 1,
                    seed=self._optuna_config["seed"],
                )
            case QuickAdapterRegressorV3._OPTUNA_SAMPLERS.auto:
                return optunahub.load_module("samplers/auto_sampler").AutoSampler(
                    seed=self._optuna_config["seed"]
                )
            case QuickAdapterRegressorV3._OPTUNA_SAMPLERS.nsgaii:
                return optuna.samplers.NSGAIISampler(
                    seed=self._optuna_config["seed"],
                )
            case QuickAdapterRegressorV3._OPTUNA_SAMPLERS.nsgaiii:
                return optuna.samplers.NSGAIIISampler(
                    seed=self._optuna_config["seed"],
                )
            case _:
                assert_never(sampler)

    def optuna_samplers_by_namespace(
        self, namespace: OptunaNamespace
    ) -> tuple[frozenset[OptunaSampler], OptunaSampler]:
        if namespace == _OPTUNA_NAMESPACES.hp:
            return (
                QuickAdapterRegressorV3._OPTUNA_HPO_SAMPLERS_SET,
                self._optuna_config["sampler"],
            )
        elif namespace == _OPTUNA_NAMESPACES.label:
            return (
                QuickAdapterRegressorV3._OPTUNA_LABEL_SAMPLERS_SET,
                self._optuna_config["label_sampler"],
            )
        else:
            raise ValueError(enum_error_message("namespace", namespace, _OPTUNA_NAMESPACES))

    @staticmethod
    def _optuna_label_selection_metadata_compatible(existing_marker: Any) -> bool:
        schema_version = (
            existing_marker.get("schema_version") if isinstance(existing_marker, dict) else None
        )
        return (
            not isinstance(schema_version, bool)
            and isinstance(schema_version, (int, np.integer))
            and schema_version == _OPTUNA_LABEL_SELECTION_SCHEMA_VERSION
        )

    def _optuna_study_marker(self, namespace: OptunaNamespace) -> _OptunaStudyMarker | None:
        if namespace == _OPTUNA_NAMESPACES.hp:
            identity = QuickAdapterRegressorV3._OPTUNA_HP_OBJECTIVE_IDENTITY
            # ``hp`` always resets on identity mismatch: a changed objective
            # makes prior trials incomparable (unlike ``label``'s schema, which
            # the caller can preserve). A legacy study lacking
            # ``objective_identity`` therefore mismatches and is reset once on
            # the first live/dry-run after upgrade.
            return _OptunaStudyMarker(
                user_attr_key="objective_identity",
                build_marker=lambda: identity,
                is_compatible=lambda existing: existing == identity,
                reset_on_mismatch=True,
            )
        if namespace == _OPTUNA_NAMESPACES.label:
            return _OptunaStudyMarker(
                user_attr_key="selection_metadata",
                build_marker=self._optuna_label_selection_metadata,
                is_compatible=(QuickAdapterRegressorV3._optuna_label_selection_metadata_compatible),
                reset_on_mismatch=bool(self._optuna_config["reset_label_study_on_schema_mismatch"]),
            )
        return None

    @staticmethod
    def _validate_study_directions(
        direction: optuna.study.StudyDirection | None,
        directions: list[optuna.study.StudyDirection] | None,
        *,
        allow_none: bool = False,
    ) -> tuple[bool, str]:
        """Return the objective mode, rejecting contradictory or empty arguments."""
        if direction is not None and directions is not None:
            raise ValueError(
                "Cannot specify both 'direction' and 'directions'. Use one or the other"
            )
        if direction is None and directions is None:
            if allow_none:
                return False, "multi"
            raise ValueError("Multi-objective study must have at least 2 objectives specified")
        if direction is not None:
            return True, "single"
        if len(directions) < 2:
            raise ValueError("Multi-objective study must have at least 2 objectives specified")
        return False, "multi"

    @staticmethod
    def _optuna_study_setup(
        storage: Any,
        mismatch_preserved: bool,
        warning_message: str | None,
    ) -> dict[str, Any]:
        """Bundle the study preparation outcome for the calling log statements."""
        return {
            "storage": storage,
            "mismatch_preserved": mismatch_preserved,
            "exception_message": None,
            "warning_message": warning_message,
            "exc_info": None,
        }

    @staticmethod
    def _prepare_optuna_study(
        model: "QuickAdapterRegressorV3",
        pair: str,
        namespace: OptunaNamespace,
        study_name: str,
        study_marker: Any,
        continuous: bool,
    ) -> dict[str, Any]:
        """Create storage and resolve the marker before the study is created.

        Returns a mapping with ``storage``, ``mismatch_preserved``,
        ``exception_message``, ``warning_message`` and ``exc_info``. The caller
        performs the logging so record metadata is unchanged, and the captured
        ``exc_info`` keeps the original traceback in deferred error logs. A
        ``None`` storage aborts creation without an error message.
        """
        try:
            storage = model.optuna_create_storage(pair)
        except Exception as exc:
            return {
                "storage": None,
                "mismatch_preserved": False,
                "exception_message": (
                    f"[{pair}] Optuna {namespace} storage creation failed for study {study_name}"
                ),
                "warning_message": None,
                "exc_info": exc,
            }

        # Non-live HPO is point-in-time: reset the study each optimization and
        # never persist best params. Warm start still seeds it from the previous
        # cutoff's in-memory best, which stays causal as it predates the current cutoff.
        if continuous:
            QuickAdapterRegressorV3.optuna_delete_study(pair, namespace, study_name, storage)
            return QuickAdapterRegressorV3._optuna_study_setup(storage, False, None)

        if study_marker is None:
            return QuickAdapterRegressorV3._optuna_study_setup(storage, False, None)

        try:
            existing_study = QuickAdapterRegressorV3.optuna_load_study(study_name, storage)
            existing_marker = (
                existing_study.user_attrs.get(study_marker.user_attr_key)
                if existing_study is not None
                else None
            )
        except Exception as exc:
            return {
                "storage": None,
                "mismatch_preserved": False,
                "exception_message": (
                    f"[{pair}] Optuna {namespace} study {study_name} inspection failed"
                ),
                "warning_message": None,
                "exc_info": exc,
            }

        if existing_study is None or study_marker.is_compatible(existing_marker):
            return QuickAdapterRegressorV3._optuna_study_setup(storage, False, None)

        reset_study = study_marker.reset_on_mismatch
        warning = (
            f"[{pair}] Optuna {namespace} study {study_name}: "
            f"Stored {study_marker.user_attr_key} {existing_marker!r} "
            f"incompatible with current; "
            f"{'resetting' if reset_study else 'preserving'} study"
        )
        if not reset_study:
            return QuickAdapterRegressorV3._optuna_study_setup(storage, True, warning)

        # Log the mismatch before deletion so a failed reset cannot report
        # "resetting study" after the deletion failure. stacklevel=2 keeps the
        # record attributed to the caller, as before the extraction.
        logger.warning(warning, stacklevel=2)
        if not QuickAdapterRegressorV3.optuna_delete_study(pair, namespace, study_name, storage):
            return QuickAdapterRegressorV3._optuna_study_setup(None, False, None)
        return QuickAdapterRegressorV3._optuna_study_setup(storage, False, None)

    def optuna_create_study(
        self,
        pair: str,
        namespace: OptunaNamespace,
        direction: optuna.study.StudyDirection | None = None,
        directions: list[optuna.study.StudyDirection] | None = None,
    ) -> optuna.study.Study | None:
        is_study_single_objective, _ = QuickAdapterRegressorV3._validate_study_directions(
            direction, directions
        )

        identifier = self.freqai_info.get("identifier")
        study_name = f"{identifier}-{pair}-{namespace}"
        study_marker = self._optuna_study_marker(namespace)

        # Non-live HPO is point-in-time: reset the study each optimization and
        # never persist best params. Warm start still seeds it from the previous
        # cutoff's in-memory best, which stays causal as it predates the current cutoff.
        continuous = self._optuna_config.get("continuous") or not self.live

        setup = QuickAdapterRegressorV3._prepare_optuna_study(
            self, pair, namespace, study_name, study_marker, continuous
        )
        error = setup["exception_message"]
        if error is not None:
            logger.exception(error, exc_info=setup["exc_info"])
            return None
        warning = setup["warning_message"]
        if warning is not None:
            logger.warning(warning)
        storage = setup["storage"]
        if storage is None:
            return None
        study_marker_mismatch_preserved = setup["mismatch_preserved"]

        samplers, sampler = self.optuna_samplers_by_namespace(namespace)
        if sampler not in samplers:
            raise ValueError(
                enum_error_message(f"optuna {namespace} sampler", sampler, tuple(samplers))
            )

        try:
            study = optuna.create_study(
                study_name=study_name,
                sampler=self.optuna_create_sampler(sampler),
                pruner=self.optuna_create_pruner(is_study_single_objective),
                direction=direction,
                directions=directions,
                storage=storage,
                load_if_exists=not continuous,
            )
            if study_marker is not None and not study_marker_mismatch_preserved:
                target_marker = study_marker.build_marker()
                existing_marker = study.user_attrs.get(study_marker.user_attr_key)
                if existing_marker != target_marker:
                    if existing_marker is not None:
                        logger.warning(
                            f"[{pair}] Optuna {namespace} study {study_name}: "
                            f"{study_marker.user_attr_key} change detected "
                            f"(stored: {existing_marker!r}, "
                            f"current: {target_marker!r})"
                        )
                    study.set_user_attr(study_marker.user_attr_key, target_marker)
            return study
        except Exception:
            logger.exception(
                f"[{pair}] Optuna {namespace} study creation failed for study {study_name}"
            )
            return None

    def optuna_validate_params(
        self, pair: str, namespace: OptunaNamespace, study: optuna.study.Study | None
    ) -> bool:
        if not study:
            return False
        n_objectives = len(study.directions)
        if n_objectives > 1:
            best_values = self.get_optuna_values(pair, namespace)
            return (
                isinstance(best_values, list)
                and len(best_values) == n_objectives
                and all(
                    QuickAdapterRegressorV3.optuna_validate_value(value) is not None
                    for value in best_values
                )
            )
        else:
            best_value = self.get_optuna_value(pair, namespace)
            return QuickAdapterRegressorV3.optuna_validate_value(best_value) is not None

    def optuna_enqueue_previous_best_params(
        self, pair: str, namespace: OptunaNamespace, study: optuna.study.Study | None
    ) -> None:
        if not study:
            return
        if not self.optuna_validate_params(pair, namespace, study):
            return
        best_params = self.get_optuna_params(pair, namespace)
        if not best_params:
            return

        try:
            study.enqueue_trial(best_params)
        except Exception as e:
            logger.warning(
                f"[{pair}] Optuna {namespace} failed to enqueue previous best params: {e!r}",
                exc_info=True,
            )

    def optuna_save_best_params(self, pair: str, namespace: OptunaNamespace) -> None:
        optuna_save_best_params(
            self.full_path,
            pair,
            namespace,
            self.get_optuna_params(pair, namespace),
            logger,
            selection_metadata=self._optuna_label_selection_metadata()
            if namespace == _OPTUNA_NAMESPACES.label
            else None,
            objective_identity=QuickAdapterRegressorV3._OPTUNA_HP_OBJECTIVE_IDENTITY
            if namespace == _OPTUNA_NAMESPACES.hp
            else None,
        )

    def optuna_load_best_params(
        self, pair: str, namespace: OptunaNamespace
    ) -> dict[str, Any] | None:
        expected = (
            self._optuna_label_selection_metadata()
            if namespace == _OPTUNA_NAMESPACES.label
            else None
        )
        return optuna_load_best_params(
            self.full_path,
            pair,
            namespace,
            logger,
            pairs=self.pairs,
            expected_selection_metadata=expected,
            expected_objective_identity=QuickAdapterRegressorV3._OPTUNA_HP_OBJECTIVE_IDENTITY
            if namespace == _OPTUNA_NAMESPACES.hp
            else None,
        )

    @staticmethod
    def optuna_delete_study(
        pair: str,
        namespace: OptunaNamespace,
        study_name: str,
        storage: optuna.storages.BaseStorage,
    ) -> bool:
        try:
            optuna.delete_study(study_name=study_name, storage=storage)
            return True
        except KeyError as e:
            # A missing study is a benign no-op: non-live runs use a fresh
            # ``InMemoryStorage`` and the first live/dry-run optimization per pair
            # has none yet. optuna reports it as ``KeyError``; other failures reach
            # the warning branch below.
            logger.debug(
                f"[{pair}] Optuna {namespace} study {study_name} absent; nothing to delete: {e!r}"
            )
            return True
        except Exception as e:
            logger.warning(
                f"[{pair}] Optuna {namespace} study {study_name} deletion failed: {e!r}",
                exc_info=True,
            )
            return False

    @staticmethod
    def optuna_load_study(
        study_name: str, storage: optuna.storages.BaseStorage
    ) -> optuna.study.Study | None:
        try:
            study = optuna.load_study(study_name=study_name, storage=storage)
        except KeyError:
            study = None
        return study

    @staticmethod
    def optuna_study_has_best_trial(study: optuna.study.Study | None) -> bool:
        if not study:
            return False
        try:
            _ = study.best_trial
            return True
        except (ValueError, KeyError):
            return False

    @staticmethod
    def optuna_study_has_best_trials(study: optuna.study.Study | None) -> bool:
        if not study:
            return False
        try:
            _ = study.best_trials
            return True
        except (ValueError, KeyError):
            return False


def hp_objective(
    trial: optuna.trial.Trial,  # NOSONAR(S107) public objective signature kept backward compatible
    regressor: Regressor,
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_weights: NDArray[np.floating],
    X_validation: pd.DataFrame,  # NOSONAR(S117) public parameter name kept as-is
    y_validation: pd.DataFrame,
    validation_weights: NDArray[np.floating],
    validation_size: float,
    model_training_best_parameters: dict[str, Any],
    model_training_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
    model_path: Path | None = None,
    init_model: Any = None,
    vary_model_seed_by_trial: bool = True,
) -> float:
    validation = _ValidationSplit(X_validation, y_validation, validation_weights, validation_size)
    study_model_parameters = get_optuna_study_model_parameters(
        trial,
        regressor,
        model_training_best_parameters,
        model_training_parameters,
        space_reduction,
        space_fraction,
    )
    model_training_parameters = {**model_training_parameters, **study_model_parameters}

    eval_set, eval_weights = make_test_set_and_weights(
        validation.features, validation.labels, validation.weights, validation.size
    )

    model = fit_regressor(
        regressor=regressor,
        X=X,
        y=y,
        train_weights=train_weights,
        eval_set=eval_set,
        eval_weights=eval_weights,
        model_training_parameters=model_training_parameters,
        init_model=init_model,
        model_path=model_path,
        trial=trial,
        vary_model_seed_by_trial=vary_model_seed_by_trial,
    )
    y_pred = model.predict(validation.features)

    return sklearn.metrics.root_mean_squared_error(
        validation.labels, y_pred, sample_weight=validation.weights
    )


def _finite_nanmedian_or_zero(values: Any) -> float:
    """Median of finite values; 0.0 when the median is non-finite."""
    median = np.nanmedian(np.asarray(values, dtype=float))
    return float(median) if np.isfinite(median) else 0.0


def label_objective(
    trial: optuna.trial.Trial,
    df: pd.DataFrame,
    fit_live_predictions_candles: int,
    candles_step: int,
    min_label_period_candles: int = DEFAULT_MIN_LABEL_PERIOD_CANDLES,
    max_label_period_candles: int = DEFAULT_MAX_LABEL_PERIOD_CANDLES,
    min_label_natr_multiplier: float = DEFAULT_MIN_LABEL_NATR_MULTIPLIER,
    max_label_natr_multiplier: float = DEFAULT_MAX_LABEL_NATR_MULTIPLIER,
) -> tuple[int, float, float, float, float, float, float]:
    min_label_period_candles, max_label_period_candles, candles_step = (
        get_min_max_label_period_candles(
            fit_live_predictions_candles,
            candles_step,
            min_label_period_candles=min_label_period_candles,
            max_label_period_candles=max_label_period_candles,
            min_label_period_candles_fallback=min_label_period_candles,
            max_label_period_candles_fallback=max_label_period_candles,
        )
    )

    label_period_candles = trial.suggest_int(
        "label_period_candles",
        min_label_period_candles,
        max_label_period_candles,
        step=candles_step,
    )
    label_natr_multiplier = trial.suggest_float(
        "label_natr_multiplier",
        min_label_natr_multiplier,
        max_label_natr_multiplier,
        step=0.05,
    )

    df = df.iloc[
        -(max(2, int(fit_live_predictions_candles / label_period_candles)) * label_period_candles) :
    ]

    if df.empty:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    (
        pivots_indices,
        _,
        _,
        pivots_amplitudes,
        pivots_amplitude_threshold_ratios,
        pivots_volume_rates,
        pivots_speeds,
        pivots_efficiency_ratios,
        pivots_volume_weighted_efficiency_ratios,
    ) = zigzag(
        df,
        natr_period=label_period_candles,
        natr_multiplier=label_natr_multiplier,
        logger=logger,
    )

    median_amplitude = _finite_nanmedian_or_zero(pivots_amplitudes)
    median_amplitude_threshold_ratio = _finite_nanmedian_or_zero(pivots_amplitude_threshold_ratios)
    median_volume_rate = _finite_nanmedian_or_zero(pivots_volume_rates)
    median_speed = _finite_nanmedian_or_zero(pivots_speeds)
    median_efficiency_ratio = _finite_nanmedian_or_zero(pivots_efficiency_ratios)
    median_volume_weighted_efficiency_ratio = _finite_nanmedian_or_zero(
        pivots_volume_weighted_efficiency_ratios
    )

    return (
        len(pivots_indices),
        median_amplitude,
        median_amplitude_threshold_ratio,
        median_volume_rate,
        median_speed,
        median_efficiency_ratio,
        median_volume_weighted_efficiency_ratio,
    )
