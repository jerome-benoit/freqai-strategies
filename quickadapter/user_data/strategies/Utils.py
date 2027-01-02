import copy
import fcntl
import functools
import hashlib
import inspect
import json
import math
import os
import re
import stat
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from functools import lru_cache, singledispatch
from logging import Logger
from pathlib import Path
from threading import Lock
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    TypeGuard,
    TypeVar,
    assert_never,
    cast,
    get_args,
)
from uuid import uuid4

import numpy as np
import optuna
import pandas as pd
import scipy as sp
import talib.abstract as ta
from EnumErrors import enum_error_message
from freqtrade.misc import pair_to_filename
from LabelTransformer import (
    COMBINED_AGGREGATIONS,
    COMBINED_METRICS,
    DEFAULTS_LABEL_PIPELINE,
    DEFAULTS_LABEL_PREDICTION,
    DEFAULTS_LABEL_SMOOTHING,
    DEFAULTS_LABEL_WEIGHTING,
    EXTREMA_SELECTION_METHODS,
    FILL_BANDWIDTHS,
    FILL_EPSILON_BASELINES,
    FILL_METHODS,
    LABEL_WEIGHT_SUPPORT_POLICIES,
    NORMALIZATION_TYPES,
    PREDICTION_METHODS,
    SMOOTHING_METHOD_MODES,
    SMOOTHING_METHODS,
    SMOOTHING_MODES,
    STANDARDIZATION_TYPES,
    THRESHOLD_METHODS,
    WEIGHT_STRATEGIES,
    CombinedAggregation,
    CombinedMetric,
    FillEpsilonBaseline,
    SmoothingMethod,
    SmoothingMode,
    get_label_column_config,
)
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.stats import percentileofscore
from technical import qtpylib

if TYPE_CHECKING:
    from xgboost.callback import TrainingCallback as XGBoostTrainingCallback
else:
    XGBoostTrainingCallback = object

T = TypeVar("T", pd.Series, float)

# ``lru_cache`` sizes: SMALL for bounded key spaces (windows, mode strings),
# LARGE for open numeric/string keys (formatting, rounding, statistics).
_CACHE_MAXSIZE_SMALL: Final[int] = 8
_CACHE_MAXSIZE_LARGE: Final[int] = 128


@dataclass(frozen=True, slots=True)
class FiniteSample:
    """Filtered finite-only sample produced by :func:`finite_sample`.

    ``values`` holds the subset of the input that survives the finite (and
    optionally positive) mask. ``total_count``, ``finite_count`` and
    ``dropped_count`` describe the input partition; the invariant
    ``dropped_count == total_count - finite_count`` always holds. Construct
    via :func:`finite_sample`; instances bypassing the factory do NOT
    enforce the finite-only invariant on ``values``.
    """

    values: NDArray[np.floating]
    total_count: int
    finite_count: int
    dropped_count: int


def finite_sample(
    values: Any,
    *,
    positive_only: bool = False,
) -> FiniteSample:
    """Return a :class:`FiniteSample` from ``values``.

    Flattens ``values`` to 1-d, coerces to ``float64``, strips non-finite
    entries. With ``positive_only=True`` also strips entries ``<= 0.0``
    (strict; signed zero is rejected).
    """
    arr = np.asarray(values, dtype=float).reshape(-1)
    mask = np.isfinite(arr)
    if positive_only:
        mask &= arr > 0.0
    sample = arr[mask]
    return FiniteSample(
        values=sample,
        total_count=int(arr.size),
        finite_count=int(sample.size),
        dropped_count=int(arr.size - sample.size),
    )


def _insufficient_finite_sample(sample: FiniteSample, min_count: int) -> bool:
    """True when too few finite values remain for a meaningful fit."""
    return sample.finite_count < min_count


def _constant_finite_sample(sample: FiniteSample, require_variance: bool) -> bool:
    """True when the finite sample carries no variance to fit."""
    if not require_variance:
        return False
    sample_range = float(np.max(sample.values) - np.min(sample.values))
    return bool(np.isclose(sample_range, 0.0))


def _invalid_distribution_params(
    params: tuple[float, ...],
    fallback_tuple: tuple[float, ...],
) -> bool:
    """True when the fit returned the wrong arity or non-finite values."""
    return len(params) != len(fallback_tuple) or not all(np.isfinite(params))


def safe_distribution_fit(
    sample: FiniteSample,
    fit_fn: Callable[..., Any],
    *,
    fallback: Sequence[float],
    context: str,
    logger: Logger | None = None,
    min_count: int = 2,
    require_variance: bool = True,
    **fit_kwargs: Any,
) -> tuple[float, ...]:
    """Fit a scipy distribution with finite/variance/error guards.

    Caller is responsible for constructing ``sample`` via
    :func:`finite_sample` (with ``positive_only=True`` for strictly
    positive distributions like ``weibull_min``). The ``fallback`` length
    must match the parameter count returned by ``fit_fn`` (e.g. 3 for
    ``weibull_min`` with ``floc=0``, 2 for ``norm``); a length mismatch
    is treated as a fit failure and ``fallback`` is returned.
    """
    fallback_tuple = tuple(float(v) for v in fallback)

    if _insufficient_finite_sample(sample, min_count):
        if logger is not None:
            logger.warning(
                "%s: Insufficient finite sample for distribution fit "
                "(usable=%d, total=%d, dropped=%d); using fallback %r",
                context,
                sample.finite_count,
                sample.total_count,
                sample.dropped_count,
                fallback_tuple,
            )
        return fallback_tuple

    if _constant_finite_sample(sample, require_variance):
        if logger is not None:
            logger.warning(
                "%s: Constant finite sample for distribution fit "
                "(usable=%d, dropped=%d); using fallback %r",
                context,
                sample.finite_count,
                sample.dropped_count,
                fallback_tuple,
            )
        return fallback_tuple

    try:
        params = tuple(float(v) for v in fit_fn(sample.values, **fit_kwargs))
    except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        if logger is not None:
            logger.warning(
                "%s: Distribution fit failed (%s); using fallback %r",
                context,
                exc,
                fallback_tuple,
            )
        return fallback_tuple

    if _invalid_distribution_params(params, fallback_tuple):
        if logger is not None:
            logger.warning(
                "%s: Distribution fit returned invalid params %r; using fallback %r",
                context,
                params,
                fallback_tuple,
            )
        return fallback_tuple

    if sample.dropped_count and logger is not None:
        logger.debug(
            "%s: Dropped %d/%d non-finite values before distribution fit",
            context,
            sample.dropped_count,
            sample.total_count,
        )
    return params


def _result_index(*values: Any) -> pd.Index | None:
    for value in values:
        if isinstance(value, pd.Series):
            return value.index
    return None


def _safe_numeric_result(result: NDArray[np.floating], *values: Any) -> Any:
    """Attach the first input Series's index to a numeric result (positional).

    The result is positionally aligned with the first input Series found in
    ``values``; pandas index alignment is NOT performed. Callers passing
    multiple Series must ensure they share a common index.
    """
    index = _result_index(*values)
    if index is not None and result.ndim == 1 and result.size == len(index):
        return pd.Series(result, index=index)
    if result.ndim == 0:
        return float(result)
    return result


def safe_divide(
    numerator: Any,
    denominator: Any,
    *,
    fallback: float = np.nan,
    context: str = "safe_divide",
    logger: Logger | None = None,
) -> Any:
    """Element-wise division with non-finite and zero denominator guards.

    Replaces results from divisions whose numerator or denominator is non-finite,
    or whose denominator is exactly ``0.0``, with ``fallback``. Subnormal or
    satoshi-scale denominators (e.g. ``1e-8`` price quotes) pass through and
    any resulting non-finite division output (e.g. ``inf``) is then coerced
    to ``fallback`` by the post-division finite mask.

    Returns a ``pd.Series`` indexed on the first Series among the inputs when
    shapes align, a Python ``float`` for 0-d results, otherwise an ``ndarray``.
    """
    numerator_arr = np.asarray(numerator, dtype=float)
    denominator_arr = np.asarray(denominator, dtype=float)
    valid_mask = (
        np.isfinite(numerator_arr)
        & np.isfinite(denominator_arr)
        & (
            denominator_arr != 0.0
        )  # NOSONAR(S1244) zero denominators are filtered before the division
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.divide(
            numerator_arr,
            denominator_arr,
            out=np.full(
                np.broadcast_shapes(numerator_arr.shape, denominator_arr.shape),
                fallback,
                dtype=float,
            ),
            where=valid_mask,
        )
    finite_mask = np.isfinite(result)
    invalid_count = int(np.size(result) - np.count_nonzero(finite_mask))
    result = np.where(finite_mask, result, fallback)
    if invalid_count and logger is not None:
        logger.debug(
            "%s: Replaced %d invalid division result(s) with %r",
            context,
            invalid_count,
            fallback,
        )
    return _safe_numeric_result(np.asarray(result, dtype=float), numerator, denominator)


def safe_log_ratio(
    numerator: Any,
    denominator: Any,
    *,
    fallback: float = np.nan,
    context: str = "safe_log_ratio",
    logger: Logger | None = None,
) -> Any:
    """Element-wise ``log(numerator / denominator)`` with positivity guards.

    Requires both operands to be finite and strictly positive; otherwise the
    output position is set to ``fallback``. Any non-finite log output is also
    coerced to ``fallback``.

    Returns a ``pd.Series`` indexed on the first Series among the inputs when
    shapes align, a Python ``float`` for 0-d results, otherwise an ``ndarray``.
    """
    numerator_arr = np.asarray(numerator, dtype=float)
    denominator_arr = np.asarray(denominator, dtype=float)
    valid_mask = (
        np.isfinite(numerator_arr)
        & np.isfinite(denominator_arr)
        & (numerator_arr > 0.0)
        & (denominator_arr > 0.0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        log_num = np.log(
            np.where(valid_mask, numerator_arr, 1.0),
        )
        log_den = np.log(
            np.where(valid_mask, denominator_arr, 1.0),
        )
        result = np.where(valid_mask, log_num - log_den, fallback)
    finite_mask = np.isfinite(result)
    invalid_count = int(np.size(result) - np.count_nonzero(finite_mask))
    result = np.where(finite_mask, result, fallback)
    if invalid_count and logger is not None:
        logger.debug(
            "%s: Replaced %d invalid log-ratio result(s) with %r",
            context,
            invalid_count,
            fallback,
        )
    return _safe_numeric_result(np.asarray(result, dtype=float), numerator, denominator)


def _is_finite_value(value: Any) -> bool:
    # Short-circuit Python ints (always finite): ``np.isfinite`` raises on ints
    # >= 2**64 (``TypeError``/``OverflowError``), so routing them through it
    # would misclassify finite values as non-finite. ``np.isfinite`` also
    # raises/returns non-scalar on array-likes (``ValueError`` on ``bool()``);
    # treat those remaining failures as non-finite.
    if isinstance(value, int):
        return True
    try:
        return bool(np.isfinite(value))
    except (TypeError, OverflowError, ValueError):
        return False


def is_finite_number(value: Any) -> bool:
    # Reject bool (int(True) == 1) and non-numeric (str/object) before the
    # finiteness check.
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and _is_finite_value(value)
    )


def coerce_finite_float(value: Any) -> float | None:
    """Return a finite Python float for a real numeric scalar, otherwise None."""
    if not is_finite_number(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


@dataclass(frozen=True, slots=True)
class _EnumValidator:
    valid_values: tuple[str, ...]

    def __call__(self, value: Any) -> bool:
        return value in self.valid_values

    def message(self, param: str) -> str:  # param required by validator interface
        return f"supported values are {', '.join(self.valid_values)}"


@dataclass(frozen=True, slots=True)
class _NumericValidator:
    min_value: float | None = None
    max_value: float | None = None
    min_exclusive: bool = False
    max_exclusive: bool = False
    require_int: bool = False

    def _below_minimum(self, value: Any) -> bool:
        """True when value violates the (optional) minimum bound."""
        if self.min_value is None:
            return False
        if self.min_exclusive:
            return value <= self.min_value
        return value < self.min_value

    def _above_maximum(self, value: Any) -> bool:
        """True when value violates the (optional) maximum bound."""
        if self.max_value is None:
            return False
        if self.max_exclusive:
            return value >= self.max_value
        return value > self.max_value

    def __call__(self, value: Any) -> bool:
        if isinstance(value, bool):
            return False
        if self.require_int and not isinstance(value, int):
            return False
        if not isinstance(value, (int, float)) or not _is_finite_value(value):
            return False
        if self._below_minimum(value):
            return False
        return not self._above_maximum(value)

    def message(self, param: str) -> str:  # param required by validator interface
        parts = []
        if self.require_int:
            parts.append("must be an integer")
        else:
            parts.append("must be a finite number")
        if self.min_value is not None:
            op = ">" if self.min_exclusive else ">="
            parts.append(f"{op} {self.min_value}")
        if self.max_value is not None:
            op = "<" if self.max_exclusive else "<="
            parts.append(f"{op} {self.max_value}")
        return " ".join(parts)


@dataclass(frozen=True, slots=True)
class _RangeValidator:
    min_bound: float | None = None
    max_bound: float | None = None

    def __call__(self, value: Any) -> bool:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return False
        if not all(isinstance(x, (int, float)) and _is_finite_value(x) for x in value):
            return False
        if value[0] >= value[1]:
            return False
        if self.min_bound is not None and value[0] < self.min_bound:
            return False
        return not (self.max_bound is not None and value[1] > self.max_bound)

    def message(self, param: str) -> str:  # param required by validator interface
        if self.min_bound is not None and self.max_bound is not None:
            return f"must be (low, high) with {self.min_bound} <= low < high <= {self.max_bound}"
        return "must be (low, high) with low < high"


@dataclass(frozen=True, slots=True)
class _DictValidator:
    valid_keys: tuple[str, ...] | None = None

    def __call__(self, value: Any) -> bool:
        return isinstance(value, dict)

    def message(self, param: str) -> str:  # param required by validator interface
        return "must be a mapping"


@dataclass(frozen=True, slots=True)
class _BoolValidator:
    def __call__(self, value: Any) -> bool:
        return isinstance(value, bool)

    def message(self, param: str) -> str:  # param required by validator interface
        return "must be a boolean"


_Validator = _EnumValidator | _NumericValidator | _RangeValidator | _DictValidator | _BoolValidator


@dataclass(frozen=True, slots=True)
class _ParamSpec:
    validator: _Validator
    output_type: type | None = None


def _validate_params(
    config: dict[str, Any],
    logger: Logger,
    config_name: str,
    specs: dict[str, _ParamSpec],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for param, spec in specs.items():
        value = config.get(param, defaults[param])
        if not spec.validator(value):
            logger.warning(
                f"Invalid {config_name} {param} value {value!r}: "
                f"{spec.validator.message(param)}, using default {defaults[param]!r}"
            )
            value = defaults[param]
        elif isinstance(spec.validator, _DictValidator) and spec.validator.valid_keys:
            invalid_keys = set(value.keys()) - set(spec.validator.valid_keys)
            if invalid_keys:
                logger.warning(
                    f"Invalid {config_name} {param} keys {sorted(invalid_keys)!r}, "
                    f"valid keys: {', '.join(spec.validator.valid_keys)}"
                )
                value = {k: v for k, v in value.items() if k in spec.validator.valid_keys}
        if spec.output_type is not None:
            if spec.output_type is tuple and isinstance(value, (list, tuple)):
                value = (value[0], value[1])
            else:
                value = spec.output_type(value)
        result[param] = value
    return result


def require_numeric(
    value: Any,
    name: str,
    *,
    context: str,
    minimum: float | None = None,
    maximum: float | None = None,
    min_exclusive: bool = False,
    max_exclusive: bool = False,
    require_int: bool = False,
) -> int | float:
    """Return an exact built-in numeric value that satisfies the requested bounds."""
    validator = _NumericValidator(
        min_value=minimum,
        max_value=maximum,
        min_exclusive=min_exclusive,
        max_exclusive=max_exclusive,
        require_int=require_int,
    )
    accepted_types = (int,) if require_int else (int, float)
    if type(value) not in accepted_types or not validator(value):
        raise ValueError(f"Invalid {context}.{name} value {value!r}: {validator.message(name)}")
    return value


def require_bool(value: Any, name: str, *, context: str) -> bool:
    validator = _BoolValidator()
    if not validator(value):
        raise ValueError(f"Invalid {context}.{name} value {value!r}: {validator.message(name)}")
    return value


def _validate_range_defaults(
    name: str,
    default_min: float,
    default_max: float,
    allow_equal: bool,
    max_value: float | None,
) -> None:
    """Reject default ranges that cannot describe a valid interval."""
    if not isinstance(default_min, (int, float)) or not isinstance(default_max, (int, float)):
        raise ValueError(
            f"Invalid {name}: defaults must be numeric, "
            f"got min={type(default_min).__name__!r}, max={type(default_max).__name__!r}"
        )
    if default_min > default_max or (not allow_equal and default_min == default_max):
        raise ValueError(
            f"Invalid {name}: defaults ordering must have min < max, "
            f"got min={default_min!r}, max={default_max!r}"
        )
    if max_value is not None and (default_min > max_value or default_max > max_value):
        raise ValueError(
            f"Invalid {name}: defaults must be <= {max_value!r}, "
            f"got min={default_min!r}, max={default_max!r}"
        )


def _range_constraint_labels(
    finite_only: bool,
    non_negative: bool,
    max_value: float | None,
) -> str:
    """Human-readable constraints echoed back when an endpoint is rejected."""
    constraints = []
    if finite_only:
        constraints.append("finite")
    if non_negative:
        constraints.append("non-negative")
    constraints.append("numeric")
    if max_value is not None:
        constraints.append(f"<= {max_value}")
    return " ".join(constraints)


def _is_valid_range_component(
    value: object,
    *,
    finite_only: bool,
    non_negative: bool,
    max_value: float | None,
) -> TypeGuard[int | float]:
    """True when a range endpoint is a usable finite number."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    if finite_only and not _is_finite_value(value):
        return False
    if non_negative and value < 0:
        return False
    return not (max_value is not None and value > max_value)


def _range_ordering_ok(low: float, high: float, allow_equal: bool) -> bool:
    """True when the sanitized endpoints respect the requested ordering."""
    return (low <= high) if allow_equal else (low < high)


def validate_range(
    min_val: float,
    max_val: float,
    logger: Logger,
    *,
    name: str,
    default_min: float,
    default_max: float,
    allow_equal: bool = False,
    non_negative: bool = True,
    finite_only: bool = True,
    max_value: float | None = None,
) -> tuple[float | int, float | int]:
    min_name = f"min_{name}"
    max_name = f"max_{name}"

    _validate_range_defaults(name, default_min, default_max, allow_equal, max_value)

    def _validate_component(value: float | None, name: str, default_value: float) -> float | int:
        constraint_str = _range_constraint_labels(finite_only, non_negative, max_value)
        if not _is_valid_range_component(
            value,
            finite_only=finite_only,
            non_negative=non_negative,
            max_value=max_value,
        ):
            logger.warning(
                f"Invalid {name} {value!r}: must be {constraint_str}, using default {default_value!r}"
            )
            return default_value
        return value

    sanitized_min = _validate_component(min_val, min_name, default_min)
    sanitized_max = _validate_component(max_val, max_name, default_max)

    if not _range_ordering_ok(sanitized_min, sanitized_max, allow_equal):
        logger.warning(
            f"Invalid {name} ordering: must have {min_name} < {max_name}, "
            f"got {min_name}={sanitized_min!r}, {max_name}={sanitized_max!r}, "
            f"using defaults {default_min!r}, {default_max!r}"
        )
        sanitized_min, sanitized_max = default_min, default_max

    if sanitized_min != min_val or sanitized_max != max_val:
        logger.warning(
            f"Invalid {name} range ({min_name}={min_val!r}, {max_name}={max_val!r}), using ({sanitized_min!r}, {sanitized_max!r})"
        )

    return sanitized_min, sanitized_max


_WEIGHTING_SPECS: Final[dict[str, _ParamSpec]] = {
    "strategy": _ParamSpec(_EnumValidator(WEIGHT_STRATEGIES)),
    "metric_coefficients": _ParamSpec(_DictValidator(COMBINED_METRICS)),
    "aggregation": _ParamSpec(_EnumValidator(COMBINED_AGGREGATIONS)),
    "softmax_temperature": _ParamSpec(_NumericValidator(min_value=0, min_exclusive=True)),
    "fill_method": _ParamSpec(_EnumValidator(FILL_METHODS)),
    "fill_epsilon": _ParamSpec(_NumericValidator(min_value=0.0, max_value=1.0), output_type=float),
    "fill_epsilon_baseline": _ParamSpec(_EnumValidator(FILL_EPSILON_BASELINES)),
    "fill_sigma_candles": _ParamSpec(_NumericValidator(min_value=0.5), output_type=float),
    "fill_sigma_min_candles": _ParamSpec(_NumericValidator(min_value=0.5), output_type=float),
    "fill_bandwidth": _ParamSpec(_EnumValidator(FILL_BANDWIDTHS)),
    "fill_bandwidth_neighbors": _ParamSpec(
        _NumericValidator(min_value=1, require_int=True), output_type=int
    ),
    "fill_bandwidth_alpha": _ParamSpec(
        _NumericValidator(min_value=0, min_exclusive=True), output_type=float
    ),
    "support_policy": _ParamSpec(_EnumValidator(LABEL_WEIGHT_SUPPORT_POLICIES)),
    "min_pivot_equivalent_count": _ParamSpec(
        _NumericValidator(min_value=1, require_int=True), output_type=int
    ),
    "min_positive_label_weight_fraction": _ParamSpec(
        _NumericValidator(min_value=0.0, max_value=1.0), output_type=float
    ),
    "min_effective_sample_size": _ParamSpec(_NumericValidator(min_value=1), output_type=float),
}

_PIPELINE_SPECS: Final[dict[str, _ParamSpec]] = {
    "standardization": _ParamSpec(_EnumValidator(STANDARDIZATION_TYPES)),
    "robust_quantiles": _ParamSpec(_RangeValidator(min_bound=0, max_bound=1), output_type=tuple),
    "mmad_scaling_factor": _ParamSpec(_NumericValidator(min_value=0, min_exclusive=True)),
    "normalization": _ParamSpec(_EnumValidator(NORMALIZATION_TYPES)),
    "minmax_range": _ParamSpec(_RangeValidator(), output_type=tuple),
    "sigmoid_scale": _ParamSpec(_NumericValidator(min_value=0, min_exclusive=True)),
    "gamma": _ParamSpec(_NumericValidator(min_value=0, max_value=10, min_exclusive=True)),
}

_SMOOTHING_SPECS: Final[dict[str, _ParamSpec]] = {
    "method": _ParamSpec(_EnumValidator(SMOOTHING_METHODS)),
    "window_candles": _ParamSpec(_NumericValidator(min_value=1, require_int=True), output_type=int),
    "beta": _ParamSpec(_NumericValidator(min_value=0, min_exclusive=True), output_type=float),
    "polyorder": _ParamSpec(_NumericValidator(min_value=0, require_int=True), output_type=int),
    "mode": _ParamSpec(_EnumValidator(SMOOTHING_MODES)),
    "sigma": _ParamSpec(_NumericValidator(min_value=0, min_exclusive=True), output_type=float),
}

_PREDICTION_SPECS: Final[dict[str, _ParamSpec]] = {
    "method": _ParamSpec(_EnumValidator(PREDICTION_METHODS)),
    "selection_method": _ParamSpec(_EnumValidator(EXTREMA_SELECTION_METHODS)),
    "threshold_method": _ParamSpec(_EnumValidator(THRESHOLD_METHODS)),
    "outlier_quantile": _ParamSpec(
        _NumericValidator(min_value=0, max_value=1, min_exclusive=True, max_exclusive=True),
        output_type=float,
    ),
    "soft_extremum_alpha": _ParamSpec(_NumericValidator(min_value=0), output_type=float),
    "keep_fraction": _ParamSpec(
        _NumericValidator(min_value=0, max_value=1, min_exclusive=True),
        output_type=float,
    ),
}


EXTREMA_COLUMN: Final[str] = "&s-extrema"
EXTREMA_DIRECTION_COLUMN: Final[str] = "extrema_direction"
EXTREMA_DIRECTION_SMOOTHED_COLUMN: Final[str] = "extrema_direction_smoothed"
EXTREMA_WEIGHT_COLUMN: Final[str] = "extrema_weight"
EXTREMA_WEIGHT_SMOOTHED_COLUMN: Final[str] = "extrema_weight_smoothed"

_LABEL_WEIGHT_SUFFIX: Final[str] = "_weight"
_LABEL_KNOWN_AT_LOOKAHEAD_SUFFIX: Final[str] = "_known_at_lookahead"
_LABEL_WEIGHT_KNOWN_AT_LOOKAHEAD_SUFFIX: Final[str] = "_weight_known_at_lookahead"

LABEL_COLUMNS: Final[tuple[str, ...]] = (EXTREMA_COLUMN,)

_FREQAI_LABEL_SIGIL_PATTERN: Final[re.Pattern[str]] = re.compile(r"^&-?")


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def _label_aux_column_name(label_col: str, suffix: str) -> str:
    """Derive a freqtrade-safe auxiliary column name from a label column.

    Strips the freqtrade label sigil (``&`` and its optional immediate ``-``
    separator) so the resulting column does NOT collide with
    ``FreqaiDataKitchen.find_labels`` (which selects columns containing ``&``)
    nor with ``find_features`` (which selects columns containing ``%``).
    Preserves the project convention where a leading ``s`` denotes a smoothed
    target series (e.g. ``&s-extrema``); no ``s`` denotes a raw target.
    Raises ``ValueError`` when the result contains ``&`` or ``%`` after
    sigil strip.

    Examples:
        ``("&s-extrema", "_weight")``  -> ``"s-extrema_weight"``
        ``("&-amplitude", "_weight")`` -> ``"amplitude_weight"``
        ``("&s-extrema", "_known_at_lookahead")`` -> ``"s-extrema_known_at_lookahead"``
    """
    stripped = _FREQAI_LABEL_SIGIL_PATTERN.sub("", label_col, count=1)
    if not stripped or not any(c.isalpha() for c in stripped):
        raise ValueError(
            f"Auxiliary label column name derived from {label_col!r} with "
            f"suffix {suffix!r} has empty or non-alphabetic stem after "
            f"sigil strip"
        )
    result = f"{stripped}{suffix}"
    if "&" in result or "%" in result:
        raise ValueError(
            f"Auxiliary label column name {result!r} (derived from "
            f"{label_col!r} with suffix {suffix!r}) must not contain '&' or '%'"
        )
    return result


def label_weight_column_name(label_col: str) -> str:
    """Return the weight column name for a label column."""
    return _label_aux_column_name(label_col, _LABEL_WEIGHT_SUFFIX)


def label_known_at_lookahead_column_name(label_col: str) -> str:
    """Return the lookahead column name for ``label_col`` (see ``LabelData.known_at_lookahead``)."""
    return _label_aux_column_name(label_col, _LABEL_KNOWN_AT_LOOKAHEAD_SUFFIX)


def label_weight_known_at_lookahead_column_name(label_col: str) -> str:
    """Return the weight-availability lookahead column name for ``label_col``."""
    return _label_aux_column_name(label_col, _LABEL_WEIGHT_KNOWN_AT_LOOKAHEAD_SUFFIX)


@dataclass
class LabelData:
    """Output of a label generator.

    Attributes:
        series: per-row label values aligned to ``dataframe.index``.
        indices: positions of detected pivots in ``series``.
        metrics: per-pivot metric lists (parallel to ``indices``).
        known_at_lookahead: optional per-row label lookahead in candles
            (NOT an absolute position). Invariant under
            ``dk.slice_dataframe``. Causal split guards recover the
            local availability position as ``row_local_position +
            known_at_lookahead[row]``. ``None`` opts the label out of
            label-aware causal filtering.
    """

    series: pd.Series
    indices: list[int]
    metrics: dict[str, list[float]]
    known_at_lookahead: pd.Series | None = None


LabelGenerator = Callable[[pd.DataFrame, dict[str, Any], Logger | None], LabelData]
_LABEL_GENERATORS: dict[str, LabelGenerator] = {}


def _adapt_label_generator(
    generator: Callable[..., LabelData],
) -> LabelGenerator:
    """Adapt a label generator to the canonical 3-arg shape.

    Detects the canonical ``(dataframe, params, logger) -> LabelData``
    shape by a positional parameter named ``logger`` at index 2 (with or
    without a default). Generators with exactly 2 positional parameters
    are wrapped to drop the logger argument at dispatch. Generators with
    a 3rd positional parameter whose name is not ``logger`` raise
    ``ValueError`` at registration, regardless of whether that parameter
    is required or has a default. ``*args``, ``**kwargs``, keyword-only
    ``logger``, fewer than 2 required positionals, and more than 3
    required positionals also raise ``ValueError``. Inspection runs once
    at registration; dispatch in ``generate_label_data`` is a direct
    call.
    """
    sig = inspect.signature(generator)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        raise ValueError(
            f"Invalid label generator {generator!r}: ``*args`` is not "
            f"supported; declare an explicit (dataframe, params) or "
            f"(dataframe, params, logger) signature"
        )
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        raise ValueError(
            f"Invalid label generator {generator!r}: ``**kwargs`` is not "
            f"supported; declare an explicit (dataframe, params) or "
            f"(dataframe, params, logger) signature"
        )
    if any(p.kind == inspect.Parameter.KEYWORD_ONLY and p.name == "logger" for p in params):
        raise ValueError(
            f"Invalid label generator {generator!r}: keyword-only "
            f"``logger`` is not supported; declare ``logger`` as the "
            f"third positional parameter"
        )
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    n_total = len(positional)
    n_required = sum(1 for p in positional if p.default is inspect.Parameter.empty)
    if n_required < 2:
        raise ValueError(
            f"Invalid label generator {generator!r}: {n_required} "
            f"required positional parameter(s); expected at least 2 "
            f"(dataframe, params)"
        )
    if n_required > 3:
        raise ValueError(
            f"Invalid label generator {generator!r}: {n_required} "
            f"required positional parameter(s); expected 2 "
            f"(dataframe, params) or 3 (dataframe, params, logger)"
        )
    if n_total >= 3:
        if positional[2].name != "logger":
            raise ValueError(
                f"Invalid label generator {generator!r}: third positional "
                f"parameter is named {positional[2].name!r}, expected "
                f"``logger``"
            )
        return cast("LabelGenerator", generator)

    @functools.wraps(generator)
    def adapted(
        dataframe: pd.DataFrame,
        params: dict[str, Any],
        logger: Logger | None = None,
    ) -> LabelData:
        return generator(dataframe, params)

    return adapted


def register_label_generator(
    label_column: str,
    generator: Callable[..., LabelData],
) -> None:
    _LABEL_GENERATORS[label_column] = _adapt_label_generator(generator)


def _generate_extrema_label(
    dataframe: pd.DataFrame,
    params: dict[str, Any],
    logger: Logger | None = None,
) -> LabelData:
    natr_period = params.get("natr_period", DEFAULT_LABEL_NATR_PERIOD)
    natr_multiplier = params.get("natr_multiplier", DEFAULT_MIN_LABEL_NATR_MULTIPLIER)
    result = _zigzag(
        dataframe,
        natr_period=natr_period,
        natr_multiplier=natr_multiplier,
    )

    series = pd.Series(0.0, index=dataframe.index)
    if result.indices:
        # Pivot indices are row positions, independently of the caller's index.
        # Label-based assignment can fail when labels are absent or place directions
        # on the wrong rows for a reordered or shifted integer index.
        series.iloc[result.indices] = result.directions

    metrics: dict[str, list[float]] = {
        COMBINED_METRICS[0]: result.amplitudes,  # "amplitude"
        COMBINED_METRICS[1]: result.amplitude_threshold_ratios,  # "amplitude_threshold_ratio"
        COMBINED_METRICS[2]: result.volume_rates,  # "volume_rate"
        COMBINED_METRICS[3]: result.speeds,  # "speed"
        COMBINED_METRICS[4]: result.efficiency_ratios,  # "efficiency_ratio"
        COMBINED_METRICS[
            5
        ]: result.volume_weighted_efficiency_ratios,  # "volume_weighted_efficiency_ratio"
    }

    known_at_lookahead = pd.Series(
        result.known_at_positions - np.arange(len(dataframe), dtype=np.int64),
        index=dataframe.index,
        dtype=np.int64,
    )

    return LabelData(
        series=series,
        indices=result.indices,
        metrics=metrics,
        known_at_lookahead=known_at_lookahead,
    )


register_label_generator(EXTREMA_COLUMN, _generate_extrema_label)


def generate_label_data(
    dataframe: pd.DataFrame,
    label_column: str,
    params: dict[str, Any],
    logger: Logger | None = None,
) -> LabelData:
    generator = _LABEL_GENERATORS.get(label_column)
    if generator is None:
        raise KeyError(
            f"No label generator registered for column '{label_column}'. "
            f"Available columns: {list(_LABEL_GENERATORS.keys())}"
        )
    return generator(dataframe, params, logger)


SmoothingKernel = Literal["gaussian", "kaiser", "kaiser_bessel_derived", "triang"]
SMOOTHING_KERNELS: Final[tuple[SmoothingKernel, ...]] = SMOOTHING_METHODS[1:5]
assert SMOOTHING_KERNELS == (
    "gaussian",
    "kaiser",
    "kaiser_bessel_derived",
    "triang",
), (
    f"SMOOTHING_KERNELS slice drift: {SMOOTHING_KERNELS}; "
    "the SmoothingKernel Literal and SMOOTHING_METHODS[1:5] must agree"
)


def _filtfilt_default_padlen(
    numerator_length: int,
    denominator_length: int,
) -> int:
    """Return SciPy's default ``filtfilt`` pad length."""
    return 3 * max(numerator_length, denominator_length)


def get_smoothing_kernel_half_width(
    config: dict[str, Any],
    *,
    series_length: int,
) -> int:
    """Half-width (in candles) of the smoothing kernel's lookahead.

    Equals the lookahead applied to ``known_at_lookahead`` after smoothing.
    Mirrors ``smooth()`` window normalization and short-series gating
    via shared primitives (``get_odd_window``, ``get_even_window``,
    ``get_savgol_params``).

    For zero-phase ``filtfilt``-routed kernels (members of
    ``SMOOTHING_KERNELS``) the lookahead equals ``effective_window - 1``
    because each forward+backward pass extends the dependency window to
    the full filter length on both sides. For ``smm``/``sma``/``savgol``
    (single-pass centered windows) the half-width equals
    ``effective_window // 2``. For ``gaussian_filter1d`` the lookahead
    matches ``scipy.ndimage`` default truncation at
    ``int(4.0 * sigma + 0.5)`` (scipy's ``round`` form). Returns 0 for
    ``method == "none"``, for ``series_length < max(window_candles, 3)``
    (``smooth()`` top-level no-op), and for the filtfilt/savgol routes
    when their downstream short-series guards make smoothing a no-op.
    """
    method = config.get("method", SMOOTHING_METHODS[0])  # "none"
    if method == SMOOTHING_METHODS[0]:  # "none"
        return 0
    raw_window = max(
        int(config.get("window_candles", DEFAULTS_LABEL_SMOOTHING["window_candles"])),
        3,
    )
    # ``smooth()`` top-level short-series gate (``if n < window_candles: return series``)
    if series_length < raw_window:
        return 0
    if method == SMOOTHING_METHODS[8]:  # "gaussian_filter1d"
        sigma = max(float(config.get("sigma", DEFAULTS_LABEL_SMOOTHING["sigma"])), 0.0)
        return int(4.0 * sigma + 0.5)
    if method == SMOOTHING_METHODS[7]:  # "savgol"
        polyorder = max(int(config.get("polyorder", DEFAULTS_LABEL_SMOOTHING["polyorder"])), 0)
        effective_window, _, _ = get_savgol_params(
            raw_window, polyorder, SMOOTHING_MODES[0]
        )  # "mirror"
    elif method == SMOOTHING_METHODS[3]:  # "kaiser_bessel_derived"
        effective_window = get_even_window(raw_window)
    else:
        effective_window = get_odd_window(raw_window)
    if method in SMOOTHING_KERNELS:
        if series_length <= _filtfilt_default_padlen(effective_window, 1):
            return 0
        return effective_window - 1
    if method == SMOOTHING_METHODS[7] and series_length < effective_window:  # "savgol"
        return 0
    return effective_window // 2


def _sanitize_known_at_lookahead(
    known_at_lookahead: pd.Series,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Row positions and non-finite-guarded int64 lookahead values.

    Non-finite lookahead casts to garbage int64 (silent, with a RuntimeWarning)
    and a spurious ``0`` reads as "available now", keeping a row whose
    availability is actually unknown. Map non-finite so its known_at position is
    ``n`` (maximally unavailable) and such rows are always purged near a boundary.
    """
    n = len(known_at_lookahead)
    positions = np.arange(n, dtype=np.int64)
    raw = known_at_lookahead.to_numpy(dtype=float)
    if n and not np.isfinite(raw).all():
        raw = np.where(np.isfinite(raw), raw, (n - positions).astype(float))
    return positions, raw.astype(np.int64)


def compose_label_lookahead(
    known_at_lookahead: pd.Series,
    kernel_half_width: int,
    *,
    method: SmoothingMethod,
    mode: SmoothingMode,
) -> pd.Series:
    """Compose row-wise label availability with a centered smoothing kernel.

    Values within the current frame's right kernel boundary stay unavailable
    until enough future rows exist to provide the complete smoothing window.
    """
    if known_at_lookahead.empty:
        return known_at_lookahead.copy()
    n = len(known_at_lookahead)
    positions, known_at_lookahead_values = _sanitize_known_at_lookahead(known_at_lookahead)
    if kernel_half_width <= 0:
        return pd.Series(
            known_at_lookahead_values,
            index=known_at_lookahead.index,
            dtype=np.int64,
        )
    known_at_positions = pd.Series(
        positions + known_at_lookahead_values,
        index=known_at_lookahead.index,
    )
    smoothed_known_at_positions = known_at_positions.rolling(
        window=2 * kernel_half_width + 1,
        center=True,
        min_periods=1,
    ).max()
    if (
        method == SMOOTHING_METHODS[7]  # "savgol"
        and mode == SMOOTHING_MODES[4]  # "interp"
    ):
        smoothed_known_at_positions.iloc[:kernel_half_width] = known_at_positions.iloc[
            : 2 * kernel_half_width + 1
        ].max()
    right_edge_start = max(0, n - kernel_half_width)
    smoothed_known_at_positions.iloc[right_edge_start:] = n
    return pd.Series(
        smoothed_known_at_positions.to_numpy(dtype=np.int64) - positions,
        index=known_at_lookahead.index,
        dtype=np.int64,
    )


TradeNatrMethod = Literal["moving_average", "quantile_interpolation", "weighted_average"]
TRADE_NATR_METHODS: Final[tuple[TradeNatrMethod, ...]] = (
    "moving_average",
    "quantile_interpolation",
    "weighted_average",
)


TakeProfitStageNatrMultiplierFractionSeries = Literal[
    "fibonacci_retracements",
    "equal_division",
    "gann_octaves",
]
TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES: Final[
    tuple[TakeProfitStageNatrMultiplierFractionSeries, ...]
] = (
    "fibonacci_retracements",
    "equal_division",
    "gann_octaves",
)

# Series place partial targets strictly inside the full take-profit distance.
# The strategy appends the independent final fraction
# ``1.0`` to the generated partial-target ladder. Each series is dispatched by
# its index into TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES.
# The Fibonacci retracement base (the golden ratio): the closest partial
# fraction is 1 / base = 0.618, at most 2/3, keeping rungs inside the move.
_FIBONACCI_RETRACEMENT_BASE: Final[float] = (1.0 + math.sqrt(5.0)) / 2.0
# Gann octave (``i / 8``) and third (``1/3``, ``2/3``) levels strictly inside the
# full move, ascending; the series takes the levels closest to the full distance,
# so it defines at most nine partial rungs.
_GANN_OCTAVE_LEVELS: Final[tuple[float, ...]] = tuple(
    sorted([i / 8.0 for i in range(1, 8)] + [1.0 / 3.0, 2.0 / 3.0])
)


def _fibonacci_retracement_stage_fractions(partial_stage_count: int) -> tuple[float, ...]:
    """Stage ``k`` of ``n`` uses 1 / base ** (n - k), i.e. the ``n`` largest
    reciprocal powers of the golden ratio; the first three are the canonical
    Fibonacci retracement ratios (0.618, 0.382, 0.236)."""
    base = _FIBONACCI_RETRACEMENT_BASE
    return tuple(base ** -(partial_stage_count - stage) for stage in range(partial_stage_count))


def _equal_division_stage_fractions(partial_stage_count: int) -> tuple[float, ...]:
    """``n`` equal spacings across the full move: k / (n + 1) for k in 1..n."""
    return tuple((stage + 1) / (partial_stage_count + 1) for stage in range(partial_stage_count))


def _gann_octaves_stage_fractions(partial_stage_count: int) -> tuple[float, ...]:
    """The ``n`` Gann octave/third levels closest to the full move (at most nine)."""
    if partial_stage_count > len(_GANN_OCTAVE_LEVELS):
        raise ValueError(
            f"Invalid partial_stage_count value {partial_stage_count}: "
            f"series {TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES[2]!r} "
            f"defines {len(_GANN_OCTAVE_LEVELS)} rungs"
        )
    return _GANN_OCTAVE_LEVELS[-partial_stage_count:] if partial_stage_count else ()


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_take_profit_stage_natr_multiplier_fractions(
    series: str, partial_stage_count: int
) -> tuple[float, ...]:
    """Return ascending fractions of the full take-profit distance for partial targets.

    Each series places its ``partial_stage_count`` rungs strictly inside the full
    distance; the strategy appends the independent final fraction ``1.0``.
    """
    if partial_stage_count < 0:
        raise ValueError(f"Invalid partial_stage_count value {partial_stage_count}: must be >= 0")
    stage_fractions: dict[str, Callable[[int], tuple[float, ...]]] = {
        # 0 - "fibonacci_retracements"
        TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES[
            0
        ]: _fibonacci_retracement_stage_fractions,
        # 1 - "equal_division"
        TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES[1]: _equal_division_stage_fractions,
        # 2 - "gann_octaves"
        TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES[2]: _gann_octaves_stage_fractions,
    }
    handler = stage_fractions.get(series)
    if handler is None:
        raise ValueError(
            enum_error_message(
                "take_profit_stage_natr_multiplier_fraction_series",
                series,
                TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES,
            )
        )
    fractions = handler(partial_stage_count)
    if any(fraction <= 0.0 for fraction in fractions):
        # Defensive: an unbounded rung count can underflow a rung to zero
        # (fibonacci_retracements, where base ** -(n-k) underflows to zero at n = 1549).
        raise ValueError(
            f"Invalid partial_stage_count value {partial_stage_count!r} for series {series!r}: "
            "NATR multiplier fractions must be > 0 (underflow to zero)"
        )
    return fractions


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_exit_stage_stake_fractions(stage_count: int) -> tuple[float, ...]:
    """Return each exit's share of the stake still open at that stage.

    A position split across ``stage_count`` exits releases ``1 / stage_count``
    of its initial stake at each one. The stake remaining before stage ``k`` is
    ``(stage_count - k) / stage_count`` of the initial one, so releasing
    ``1 / (stage_count - k)`` of it closes exactly one share. The last stage
    takes the whole remainder.
    """
    if stage_count <= 0:
        raise ValueError(f"Invalid stage_count value {stage_count!r}: must be >= 1")
    return tuple(1.0 / (stage_count - stage) for stage in range(stage_count))


SPARSE_TRAINING_MASS_THRESHOLD: Final[float] = 0.05

DEFAULT_FIT_LIVE_PREDICTIONS_CANDLES: Final[int] = 100

DEFAULT_MIN_LABEL_PERIOD_CANDLES: Final[int] = 12
DEFAULT_MAX_LABEL_PERIOD_CANDLES: Final[int] = 24
DEFAULT_LABEL_NATR_PERIOD: Final[int] = 14
DEFAULT_MIN_LABEL_NATR_MULTIPLIER: Final[float] = 9.0
DEFAULT_MAX_LABEL_NATR_MULTIPLIER: Final[float] = 12.0


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_config_section(value: Any, name: str, logger: Logger) -> dict[str, Any]:
    if value is not None and not isinstance(value, dict):
        logger.warning(f"Invalid {name} value {value!r}: must be a mapping, using defaults")
    return as_dict(value)


ValidateParamsFn = Callable[[dict[str, Any], Logger, str], dict[str, Any]]
CrossFieldValidatorFn = Callable[[dict[str, Any], str], None]


_MISSING: Final = object()


def _get_path(config: dict[str, Any], path: str) -> Any:
    keys = path.split(".")
    current = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return _MISSING
        current = current[key]
    return current


def _set_path(config: dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    current = config
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def _delete_path(config: dict[str, Any], path: str) -> bool:
    keys = path.split(".")
    current = config
    for key in keys[:-1]:
        if not isinstance(current, dict) or key not in current:
            return False
        current = current[key]
    if isinstance(current, dict) and keys[-1] in current:
        del current[keys[-1]]
        return True
    return False


ConfigDeprecation = tuple[
    str,
    str | None,
    Callable[[Any], bool] | None,
    str | None,
]


def _renamed_config_key(old_path: str, new_path: str) -> ConfigDeprecation:
    return old_path, new_path, None, None


# Order matters: section renames before key moves (e.g. extrema_weighting.gamma -> label_weighting.gamma -> label_pipeline.gamma)
CONFIG_DEPRECATIONS: Final[tuple[ConfigDeprecation, ...]] = (
    _renamed_config_key("freqai.extrema_weighting", "freqai.label_weighting"),
    _renamed_config_key("freqai.extrema_smoothing", "freqai.label_smoothing"),
    _renamed_config_key("freqai.predictions_extrema", "freqai.label_prediction"),
    _renamed_config_key(
        "freqai.label_smoothing.window",
        "freqai.label_smoothing.window_candles",
    ),
    _renamed_config_key(
        "freqai.label_prediction.thresholds_smoothing",
        "freqai.label_prediction.threshold_smoothing_method",
    ),
    _renamed_config_key(
        "freqai.label_prediction.threshold_smoothing_method",
        "freqai.label_prediction.threshold_method",
    ),
    _renamed_config_key(
        "freqai.label_prediction.threshold_outlier",
        "freqai.label_prediction.outlier_threshold_quantile",
    ),
    _renamed_config_key(
        "freqai.label_prediction.outlier_threshold_quantile",
        "freqai.label_prediction.outlier_quantile",
    ),
    _renamed_config_key(
        "freqai.label_prediction.extrema_fraction",
        "freqai.label_prediction.keep_extrema_fraction",
    ),
    _renamed_config_key(
        "freqai.label_prediction.keep_extrema_fraction",
        "freqai.label_prediction.keep_fraction",
    ),
    _renamed_config_key(
        "freqai.label_prediction.thresholds_alpha",
        "freqai.label_prediction.soft_extremum_alpha",
    ),
    _renamed_config_key(
        "exit_pricing.trade_price_target",
        "exit_pricing.trade_price_target_method",
    ),
    _renamed_config_key(
        "exit_pricing.trade_price_target_method",
        "exit_pricing.trade_natr_method",
    ),
    _renamed_config_key(
        "reversal_confirmation.lookback_period",
        "reversal_confirmation.lookback_period_candles",
    ),
    _renamed_config_key(
        "reversal_confirmation.decay_ratio",
        "reversal_confirmation.decay_fraction",
    ),
    _renamed_config_key(
        "reversal_confirmation.min_natr_ratio_percent",
        "reversal_confirmation.min_natr_multiplier_fraction",
    ),
    _renamed_config_key(
        "reversal_confirmation.max_natr_ratio_percent",
        "reversal_confirmation.max_natr_multiplier_fraction",
    ),
    _renamed_config_key(
        "freqai.feature_parameters.min_label_natr_ratio",
        "freqai.feature_parameters.min_label_natr_multiplier",
    ),
    _renamed_config_key(
        "freqai.feature_parameters.max_label_natr_ratio",
        "freqai.feature_parameters.max_label_natr_multiplier",
    ),
    _renamed_config_key(
        "freqai.feature_parameters.label_natr_ratio",
        "freqai.feature_parameters.label_natr_multiplier",
    ),
    _renamed_config_key(
        "freqai.optuna_hyperopt.expansion_ratio",
        "freqai.optuna_hyperopt.space_fraction",
    ),
    _renamed_config_key(
        "freqai.label_weighting.standardization",
        "freqai.label_pipeline.standardization",
    ),
    _renamed_config_key(
        "freqai.label_weighting.robust_quantiles",
        "freqai.label_pipeline.robust_quantiles",
    ),
    _renamed_config_key(
        "freqai.label_weighting.mmad_scaling_factor",
        "freqai.label_pipeline.mmad_scaling_factor",
    ),
    _renamed_config_key(
        "freqai.label_weighting.normalization",
        "freqai.label_pipeline.normalization",
    ),
    _renamed_config_key(
        "freqai.label_weighting.minmax_range",
        "freqai.label_pipeline.minmax_range",
    ),
    _renamed_config_key(
        "freqai.label_weighting.sigmoid_scale",
        "freqai.label_pipeline.sigmoid_scale",
    ),
    _renamed_config_key(
        "freqai.label_weighting.gamma",
        "freqai.label_pipeline.gamma",
    ),
    (
        "exit_pricing.thresholds_calibration",
        None,
        None,
        "the final take-profit now uses an armed volatility-scaled retracement",
    ),
    (
        "freqai.feature_parameters.causal_mode",
        None,
        lambda value: value is False,
        (
            "feature_parameters.causal_mode=false is deprecated: "
            "causal split guards disabled; label lookahead leakage possible. "
            "Default causal_mode=true; causal_mode=false for acausal baselines only."
        ),
    ),
)

_WARNED_CONFIG_DEPRECATIONS: set[str] = set()
_CONFIG_DEPRECATION_WARNING_LOCK = Lock()


def _warn_config_deprecation_once(path: str, message: str, logger: Logger) -> None:
    with _CONFIG_DEPRECATION_WARNING_LOCK:
        if path in _WARNED_CONFIG_DEPRECATIONS:
            return
        _WARNED_CONFIG_DEPRECATIONS.add(path)
    logger.warning(message)


def _migrate_config_value(
    config: dict[str, Any],
    old_path: str,
    new_path: str | None,
    old_value: Any,
    guidance: str | None,
) -> str | None:
    """Move or rename one deprecated value, returning the warning message."""
    if new_path is None:
        _delete_path(config, old_path)
        message = f"{old_path} is obsolete and ignored"
        if guidance is not None:
            message = f"{message}: {guidance}"
        return message

    old_section = old_path.rsplit(".", 1)[0] if "." in old_path else ""
    new_section = new_path.rsplit(".", 1)[0] if "." in new_path else ""
    new_key = new_path.rsplit(".", 1)[-1]

    new_value = _get_path(config, new_path)
    if new_value is _MISSING:
        _set_path(config, new_path, old_value)
        _delete_path(config, old_path)
        if old_section == new_section:
            message = f"{old_path!r} is deprecated, use {new_key!r} instead"
        else:
            message = f"{old_path!r} is deprecated, use {new_path!r} instead"
    else:
        _delete_path(config, old_path)
        if old_section == new_section:
            message = f"{new_section!r} has both {new_key!r} and deprecated {old_path.rsplit('.', 1)[-1]!r}, using {new_key!r}"
        else:
            message = (
                f"{new_section!r} has {new_key!r} and deprecated {old_path!r}, using {new_path!r}"
            )
    return message


def migrate_config(config: dict[str, Any], logger: Logger) -> None:
    for old_path, new_path, predicate, guidance in CONFIG_DEPRECATIONS:
        old_value = _get_path(config, old_path)
        if old_value is _MISSING:
            continue

        if predicate is not None:
            if predicate(old_value):
                message = guidance or f"{old_path}={old_value!r} is deprecated"
                _warn_config_deprecation_once(old_path, message, logger)
            continue

        message = _migrate_config_value(config, old_path, new_path, old_value, guidance)
        _warn_config_deprecation_once(old_path, message, logger)


def _label_default_config(
    config: dict[str, Any], config_name: str, logger: Logger
) -> dict[str, Any]:
    """Per-label ``default`` mapping, or an empty one when the value is invalid."""
    default_config = config.get("default", {})
    if not isinstance(default_config, dict):
        logger.warning(
            f"Invalid {config_name} default value {default_config!r}: must be a mapping, using defaults"
        )
        return {}
    return default_config


def _validated_label_columns(
    columns_config: Any,
    config_name: str,
    validate_fn: ValidateParamsFn,
    defaults_dict: dict[str, Any],
    logger: Logger,
) -> dict[str, dict[str, Any]]:
    """Validate the per-column mappings of a per-label configuration."""
    if not isinstance(columns_config, dict):
        logger.warning(
            f"Invalid {config_name} columns value {columns_config!r}: must be a mapping, ignoring"
        )
        columns_config = {}
    validated_columns: dict[str, dict[str, Any]] = {}
    for col_pattern, col_config in columns_config.items():
        if not isinstance(col_config, dict):
            logger.warning(
                f"Invalid {config_name} columns[{col_pattern!r}] value {col_config!r}: must be a mapping, ignoring"
            )
            continue
        validated_col: dict[str, Any] = {}
        for key, value in col_config.items():
            if key in defaults_dict:
                validated = validate_fn(
                    {key: value}, logger, f"{config_name}.columns[{col_pattern!r}]"
                )
                validated_col[key] = validated[key]
            else:
                logger.warning(
                    f"Unknown {config_name}.columns[{col_pattern!r}] key {key!r}, ignoring"
                )
        if validated_col:
            validated_columns[col_pattern] = validated_col
    return validated_columns


def _get_label_config(
    config: dict[str, Any],
    logger: Logger,
    config_name: str,
    validate_fn: ValidateParamsFn,
    defaults_dict: dict[str, Any],
) -> dict[str, Any]:
    if "default" in config or "columns" in config:
        ignored_keys = sorted(config.keys() - {"default", "columns"})
        if ignored_keys:
            logger.warning(
                f"{config_name} uses per-label format, ignoring sibling flat keys {ignored_keys!r}"
            )
        default_config = _label_default_config(config, config_name, logger)
        validated_default = validate_fn(default_config, logger, f"{config_name}.default")
        validated_columns = _validated_label_columns(
            config.get("columns", {}), config_name, validate_fn, defaults_dict, logger
        )
        return {"default": validated_default, "columns": validated_columns}

    validated_default = validate_fn(config, logger, config_name)
    return {"default": validated_default, "columns": {}}


def _validate_smoothing_method_mode(
    config: dict[str, Any],
    config_name: str,
) -> None:
    method = config["method"]
    valid_modes = SMOOTHING_METHOD_MODES.get(method)
    if valid_modes is not None and config["mode"] not in valid_modes:
        raise ValueError(
            f"Invalid {config_name} mode value {config['mode']!r} for "
            f"method {method!r}: supported values are {', '.join(valid_modes)}"
        )


_LABEL_KIND_REGISTRY: Final[
    dict[
        str,
        tuple[dict[str, _ParamSpec], dict[str, Any], CrossFieldValidatorFn | None],
    ]
] = {
    "label_weighting": (_WEIGHTING_SPECS, DEFAULTS_LABEL_WEIGHTING, None),
    "label_pipeline": (_PIPELINE_SPECS, DEFAULTS_LABEL_PIPELINE, None),
    "label_smoothing": (
        _SMOOTHING_SPECS,
        DEFAULTS_LABEL_SMOOTHING,
        _validate_smoothing_method_mode,
    ),
    "label_prediction": (_PREDICTION_SPECS, DEFAULTS_LABEL_PREDICTION, None),
}


def _label_kind_validator(kind: str) -> ValidateParamsFn:
    specs, defaults, _ = _LABEL_KIND_REGISTRY[kind]

    def validate(
        config: dict[str, Any],
        logger: Logger,
        config_name: str = kind,
    ) -> dict[str, Any]:
        return _validate_params(config, logger, config_name, specs, defaults)

    return validate


def get_label_kind_config(
    kind: str,
    config: Any,
    logger: Logger,
) -> dict[str, Any]:
    if kind not in _LABEL_KIND_REGISTRY:
        raise ValueError(
            f"Unknown label kind {kind!r}: supported values are {', '.join(_LABEL_KIND_REGISTRY)}"
        )
    config = as_config_section(config, kind, logger)
    _, defaults, cross_field_validator = _LABEL_KIND_REGISTRY[kind]
    validated = _get_label_config(config, logger, kind, _label_kind_validator(kind), defaults)
    if cross_field_validator is not None:
        for label_col in LABEL_COLUMNS:
            cross_field_validator(
                get_label_column_config(label_col, validated["default"], validated["columns"]),
                f"{kind} for label {label_col!r}",
            )
    return validated


def get_label_weighting_config(
    config: Any,
    logger: Logger,
) -> dict[str, Any]:
    return get_label_kind_config("label_weighting", config, logger)


def get_label_pipeline_config(
    config: Any,
    logger: Logger,
) -> dict[str, Any]:
    return get_label_kind_config("label_pipeline", config, logger)


def get_label_smoothing_config(
    config: Any,
    logger: Logger,
) -> dict[str, Any]:
    return get_label_kind_config("label_smoothing", config, logger)


def get_label_prediction_config(
    config: Any,
    logger: Logger,
) -> dict[str, Any]:
    return get_label_kind_config("label_prediction", config, logger)


DEFAULTS_EXIT_PRICING: Final[dict[str, Any]] = {
    "trade_natr_method": TRADE_NATR_METHODS[0],  # "moving_average"
    "final_take_profit_retracement_fraction": 0.375,
    "take_profit_stage_natr_multiplier_fraction_series": (
        TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES[0]
    ),
}

_EXIT_PRICING_SPECS: Final[dict[str, _ParamSpec]] = {
    "trade_natr_method": _ParamSpec(_EnumValidator(TRADE_NATR_METHODS), output_type=str),
    "final_take_profit_retracement_fraction": _ParamSpec(
        _NumericValidator(min_value=0, max_value=1, min_exclusive=True),
        output_type=float,
    ),
    "take_profit_stage_natr_multiplier_fraction_series": _ParamSpec(
        _EnumValidator(TAKE_PROFIT_STAGE_NATR_MULTIPLIER_FRACTION_SERIES), output_type=str
    ),
}


def get_exit_pricing_config(config: Any, logger: Logger) -> dict[str, str | float]:
    return _validate_params(
        as_config_section(config, "exit_pricing", logger),
        logger,
        "exit_pricing",
        _EXIT_PRICING_SPECS,
        DEFAULTS_EXIT_PRICING,
    )


DEFAULTS_CUSTOM_PROTECTIONS: Final[dict[str, Any]] = {
    "trade_duration_candles": 72,
    "lookback_period_fraction": 0.5,
}

DEFAULTS_COOLDOWN_PROTECTION: Final[dict[str, Any]] = {
    "enabled": True,
    "stop_duration_candles": 4,
}

DEFAULTS_DRAWDOWN_PROTECTION: Final[dict[str, Any]] = {
    "enabled": True,
    "max_allowed_drawdown": 0.2,
}

DEFAULTS_STOPLOSS_PROTECTION: Final[dict[str, Any]] = {
    "enabled": True,
}

_CUSTOM_PROTECTIONS_SPECS: Final[dict[str, _ParamSpec]] = {
    "trade_duration_candles": _ParamSpec(
        _NumericValidator(min_value=1, require_int=True), output_type=int
    ),
    "lookback_period_fraction": _ParamSpec(
        _NumericValidator(min_value=0, max_value=1, min_exclusive=True),
        output_type=float,
    ),
}

_COOLDOWN_PROTECTION_SPECS: Final[dict[str, _ParamSpec]] = {
    "enabled": _ParamSpec(_BoolValidator()),
    "stop_duration_candles": _ParamSpec(
        _NumericValidator(min_value=1, require_int=True), output_type=int
    ),
}

_DRAWDOWN_PROTECTION_SPECS: Final[dict[str, _ParamSpec]] = {
    "enabled": _ParamSpec(_BoolValidator()),
    "max_allowed_drawdown": _ParamSpec(
        _NumericValidator(min_value=0, max_value=1, min_exclusive=True, max_exclusive=True),
        output_type=float,
    ),
}

_STOPLOSS_PROTECTION_SPECS: Final[dict[str, _ParamSpec]] = {
    "enabled": _ParamSpec(_BoolValidator()),
}


def get_custom_protections_config(config: Any, logger: Logger) -> dict[str, Any]:
    config = as_config_section(config, "custom_protections", logger)
    validated = _validate_params(
        config,
        logger,
        "custom_protections",
        _CUSTOM_PROTECTIONS_SPECS,
        DEFAULTS_CUSTOM_PROTECTIONS,
    )
    validated["cooldown"] = _validate_params(
        as_config_section(config.get("cooldown"), "custom_protections.cooldown", logger),
        logger,
        "custom_protections.cooldown",
        _COOLDOWN_PROTECTION_SPECS,
        DEFAULTS_COOLDOWN_PROTECTION,
    )
    validated["drawdown"] = _validate_params(
        as_config_section(config.get("drawdown"), "custom_protections.drawdown", logger),
        logger,
        "custom_protections.drawdown",
        _DRAWDOWN_PROTECTION_SPECS,
        DEFAULTS_DRAWDOWN_PROTECTION,
    )
    validated["stoploss"] = _validate_params(
        as_config_section(config.get("stoploss"), "custom_protections.stoploss", logger),
        logger,
        "custom_protections.stoploss",
        _STOPLOSS_PROTECTION_SPECS,
        DEFAULTS_STOPLOSS_PROTECTION,
    )
    return validated


_FIT_LIVE_PREDICTIONS_SPECS: Final[dict[str, _ParamSpec]] = {
    "fit_live_predictions_candles": _ParamSpec(
        _NumericValidator(min_value=1, require_int=True), output_type=int
    ),
}


def get_fit_live_predictions_candles(config: Any, logger: Logger) -> int:
    return _validate_params(
        as_config_section(config, "freqai", logger),
        logger,
        "freqai",
        _FIT_LIVE_PREDICTIONS_SPECS,
        {"fit_live_predictions_candles": DEFAULT_FIT_LIVE_PREDICTIONS_CANDLES},
    )["fit_live_predictions_candles"]


def normalize_fit_live_predictions_config(config: dict[str, Any], logger: Logger) -> None:
    """Normalize ``fit_live_predictions_candles`` in a nonempty FreqAI configuration."""
    freqai = config.get("freqai")
    if isinstance(freqai, dict) and freqai:
        freqai["fit_live_predictions_candles"] = get_fit_live_predictions_candles(freqai, logger)


DEFAULTS_REVERSAL_CONFIRMATION: Final[dict[str, Any]] = {
    "enabled": True,
    "lookback_period_candles": 0,
    "decay_fraction": 0.5,
    "min_natr_multiplier_fraction": 0.0095,
    "max_natr_multiplier_fraction": 0.0125,
}

# Scalars only: the coupled (min, max) natr pair needs ``validate_range``'s
# cross-field ordering and per-component fallback, which ``_validate_params``
# cannot express.
_REVERSAL_CONFIRMATION_SCALAR_SPECS: Final[dict[str, _ParamSpec]] = {
    "enabled": _ParamSpec(_BoolValidator()),
    "lookback_period_candles": _ParamSpec(
        _NumericValidator(min_value=0, require_int=True), output_type=int
    ),
    "decay_fraction": _ParamSpec(
        _NumericValidator(min_value=0, max_value=1, min_exclusive=True),
        output_type=float,
    ),
}


def get_reversal_confirmation_config(config: Any, logger: Logger) -> dict[str, bool | int | float]:
    config = as_config_section(config, "reversal_confirmation", logger)
    validated = _validate_params(
        config,
        logger,
        "reversal_confirmation",
        _REVERSAL_CONFIRMATION_SCALAR_SPECS,
        {key: DEFAULTS_REVERSAL_CONFIRMATION[key] for key in _REVERSAL_CONFIRMATION_SCALAR_SPECS},
    )

    min_natr_multiplier_fraction, max_natr_multiplier_fraction = validate_range(
        config.get(
            "min_natr_multiplier_fraction",
            DEFAULTS_REVERSAL_CONFIRMATION["min_natr_multiplier_fraction"],
        ),
        config.get(
            "max_natr_multiplier_fraction",
            DEFAULTS_REVERSAL_CONFIRMATION["max_natr_multiplier_fraction"],
        ),
        logger,
        name="natr_multiplier_fraction",
        default_min=DEFAULTS_REVERSAL_CONFIRMATION["min_natr_multiplier_fraction"],
        default_max=DEFAULTS_REVERSAL_CONFIRMATION["max_natr_multiplier_fraction"],
        allow_equal=False,
        non_negative=True,
        finite_only=True,
        max_value=1,
    )

    return {
        "enabled": bool(validated["enabled"]),
        "lookback_period_candles": int(validated["lookback_period_candles"]),
        "decay_fraction": float(validated["decay_fraction"]),
        "min_natr_multiplier_fraction": float(min_natr_multiplier_fraction),
        "max_natr_multiplier_fraction": float(max_natr_multiplier_fraction),
    }


def get_causal_mode(config: dict[str, Any], logger: Logger) -> bool:
    causal_mode = config.get("causal_mode", True)
    if not isinstance(causal_mode, bool):
        logger.warning(f"Invalid causal_mode value {causal_mode!r}: must be bool, using True")
        return True
    return causal_mode


def get_label_horizon_candles(
    config: dict[str, Any], logger: Logger, *, warning_messages: set[str] | None = None
) -> int:
    def _is_positive_int(value: Any) -> bool:
        return not isinstance(value, bool) and isinstance(value, (int, np.integer)) and value >= 1

    fallback = config.get("label_period_candles", 1)
    if not _is_positive_int(fallback):
        fallback = 1
    label_horizon_candles = config.get("label_horizon_candles", fallback)
    if not _is_positive_int(label_horizon_candles):
        message = (
            f"Invalid label_horizon_candles value {label_horizon_candles!r}: "
            f"must be int >= 1, using {fallback!r}"
        )
        if warning_messages is None or message not in warning_messages:
            logger.warning(message)
            if warning_messages is not None:
                warning_messages.add(message)
        return fallback
    return int(label_horizon_candles)


_EPOCH_MS_MIN = 1_262_304_000_000  # 2010-01-01T00:00:00Z
_EPOCH_MS_MAX = 2_051_222_400_000  # 2035-01-01T00:00:00Z


def ensure_datetime_series(series: pd.Series | None) -> pd.Series:
    """Ensure a date series is datetime64[ms, UTC], following freqtrade's data handler pattern."""
    if series is None:
        raise ValueError(
            "Expected a date Series but received None. "
            "The 'date' column is missing from the dataframe."
        )
    if pd.api.types.is_integer_dtype(series):
        sample = series.dropna()
        if sample.empty:
            return pd.to_datetime(series, unit="ms", utc=True).dt.as_unit("ms")
        probe = int(sample.iat[0])
        if not (_EPOCH_MS_MIN <= probe <= _EPOCH_MS_MAX):
            raise ValueError(
                f"Integer date column value {probe} is outside the expected epoch-ms "
                f"range [{_EPOCH_MS_MIN}, {_EPOCH_MS_MAX}]. "
                "Data is likely corrupted or uses a different unit."
            )
        return pd.to_datetime(series, unit="ms", utc=True).dt.as_unit("ms")
    return series.dt.as_unit("ms")


def get_distance(p1: T, p2: T) -> T:
    return abs(p1 - p2)


def midpoint(value1: T, value2: T) -> T:
    """Calculate the midpoint between two values."""
    return (value1 + value2) / 2


def _apply_drop_mask(
    safe: NDArray[np.floating],
    drop_mask: NDArray[np.bool_] | None,
    shape: tuple[int, ...],
    context: str,
) -> NDArray[np.floating]:
    """Validate ``drop_mask`` and zero the rows it marks."""
    if drop_mask is None:
        return safe
    drop_mask = np.asarray(drop_mask)
    if drop_mask.shape != shape:
        raise ValueError(f"{context}: drop_mask shape {drop_mask.shape} != arr shape {shape}")
    if not np.issubdtype(drop_mask.dtype, np.bool_):
        raise ValueError(f"{context}: drop_mask dtype {drop_mask.dtype} is not boolean")
    return np.where(drop_mask, 0.0, safe)


def _finite_rescale_factor(n: int, total: float | np.floating[Any]) -> float | None:
    """Rescale factor making the weights sum to ``n``; None when unusable."""
    if total <= 0 or not np.isfinite(total):
        return None
    factor = n / total
    return float(factor) if np.isfinite(factor) else None


def _uniform_fallback_with_mask(
    n: int,
    drop_mask: NDArray[np.bool_] | None,
) -> tuple[NDArray[np.floating], float]:
    """Uniform weights with ``drop_mask`` applied, plus their total.

    A mask covering every row is ignored so the fallback still averages to
    one; the returned total is then zero and the caller logs that fact.
    """
    fallback = np.ones(n, dtype=float)
    if drop_mask is None:
        return fallback, float(fallback.sum())
    masked = np.where(drop_mask, 0.0, fallback)
    total = float(masked.sum())
    if total <= 0.0:
        return fallback, total
    return masked, total


def sanitize_and_renormalize(
    arr: NDArray[np.floating],
    drop_mask: NDArray[np.bool_] | None = None,
    *,
    logger: Logger | None = None,
    context: str,
) -> NDArray[np.floating]:
    """Sanitize a weight vector and renormalize so ``mean(out) == 1``.

    Non-finite or non-positive entries are treated as ``0``; rows in
    ``drop_mask`` are forced to ``0``. On collapse (no positive finite
    entry survives), returns ones on surviving rows and zeros on dropped
    rows, rescaled so ``mean(out) == 1``.

    ``context`` is the caller-supplied prefix attached to every warning
    and error emitted from this helper.
    """
    arr = np.asarray(arr, dtype=float)
    n = arr.size
    if n == 0:
        return arr
    safe = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    safe = _apply_drop_mask(safe, drop_mask, arr.shape, context)
    total = safe.sum()
    rescale_overflow = False
    if total > 0.0 and np.isfinite(total):
        rescale = _finite_rescale_factor(n, total)
        if rescale is not None:
            return safe * rescale
        rescale_overflow = True
    if logger is not None:
        if rescale_overflow:
            logger.warning(
                "%s: Rescale factor non-finite (n=%d, total=%r); falling back to uniform weights",
                context,
                n,
                total,
            )
        else:
            logger.warning(
                "%s: Weights collapsed (total=%r, n=%d); falling back to uniform weights",
                context,
                total,
                n,
            )
    fallback, fallback_total = _uniform_fallback_with_mask(n, drop_mask)
    if fallback_total > 0.0:
        return fallback * (n / fallback_total)
    if logger is not None:
        logger.warning(
            "%s: drop_mask covers all rows in fallback; ignoring mask to preserve mean=1",
            context,
        )
    return fallback


_PIVOT_EQUIVALENT_MAX_FRACTION: Final[float] = 0.1


def _pivot_equivalent_count(
    label_weights: NDArray[np.floating],
    drop_mask: NDArray[np.bool_],
) -> int:
    """Count rows whose label weight is at least a fraction of the surviving max.

    A max-relative threshold (``_PIVOT_EQUIVALENT_MAX_FRACTION``) separates
    pivot-class rows from off-pivot fill across the bimodal regimes that
    ``fill_method`` introduces (where a median-based threshold would
    saturate at ``N`` once the off-pivot floor dominates the median).
    """
    survivors = label_weights[~drop_mask]
    if survivors.size == 0:
        return 0
    threshold = _PIVOT_EQUIVALENT_MAX_FRACTION * float(survivors.max())
    return int((survivors >= threshold).sum())


@dataclass(frozen=True, slots=True)
class LabelWeightSupportSummary:
    """Diagnostics for label-weighting support on a training split.

    - ``total_rows``: filtered training row count
    - ``positive_label_weight_count``/``positive_label_weight_fraction``:
      rows with finite positive **label** weights (pre-composition)
    - ``pivot_equivalent_count``: rows whose label weight is at least
      ``_PIVOT_EQUIVALENT_MAX_FRACTION`` (10%) of the surviving maximum
    - ``effective_sample_size``: Kish's ESS computed on the final
      composed **sample** weights, ``(Sigma w)^2 / Sigma(w^2)``
    """

    total_rows: int
    positive_label_weight_count: int
    positive_label_weight_fraction: float
    pivot_equivalent_count: int
    effective_sample_size: float


def _effective_sample_size(weights: NDArray[np.floating]) -> float:
    """Kish's effective sample size ``(Sigma w)^2 / Sigma(w^2)`` over
    finite strictly-positive entries. Returns 0.0 on empty/degenerate input.
    """
    arr = np.asarray(weights, dtype=float)
    positive = arr[np.isfinite(arr) & (arr > 0.0)]
    if positive.size == 0:
        return 0.0
    total = float(positive.sum())
    sum_squares = float(np.square(positive).sum())
    if total <= 0.0 or sum_squares <= 0.0 or not np.isfinite(total + sum_squares):
        return 0.0
    return float((total * total) / sum_squares)


def summarize_label_weight_support(
    label_weights: NDArray[np.floating],
    sample_weights: NDArray[np.floating],
) -> LabelWeightSupportSummary:
    """Compute support diagnostics for one training split.

    ``positive_label_weight_*`` and ``pivot_equivalent_count`` are derived from
    ``label_weights``; ``effective_sample_size`` is Kish's ESS on
    ``sample_weights`` (the composed output of ``compose_sample_weights``).
    """
    labels = np.asarray(label_weights, dtype=float)
    samples = np.asarray(sample_weights, dtype=float)
    if labels.shape != samples.shape:
        raise ValueError(
            f"summarize_label_weight_support: label_weights shape {labels.shape} "
            f"!= sample_weights shape {samples.shape}"
        )
    n = int(labels.size)
    positive_mask = np.isfinite(labels) & (labels > 0.0)
    positive_count = int(positive_mask.sum())
    positive_fraction = float(positive_count / n) if n else 0.0
    return LabelWeightSupportSummary(
        total_rows=n,
        positive_label_weight_count=positive_count,
        positive_label_weight_fraction=positive_fraction,
        pivot_equivalent_count=_pivot_equivalent_count(labels, ~positive_mask),
        effective_sample_size=_effective_sample_size(samples),
    )


class LabelWeightSupportError(ValueError):
    """Raised by ``compose_sample_weights`` when label-weighted composition
    fails a support condition that callers may want to route through a
    ``support_policy`` (all rows dropped, or collapse with
    ``on_collapse="raise"``). Shape-parity violations are bare
    ``ValueError`` and propagate as hard contract failures.
    """


def compose_sample_weights(
    base_weights: NDArray[np.floating],
    label_weights: NDArray[np.floating] | None,
    *,
    logger: Logger,
    context: str,
    on_collapse: Literal["raise", "fallback"] = LABEL_WEIGHT_SUPPORT_POLICIES[1],  # "raise"
) -> NDArray[np.floating]:
    """Combine base sample weights with the label importance weights.

    Returns ``w in R+^N`` with ``mean(w) == 1``. Rows where
    ``label_weights[i]`` is non-finite or ``<= 0`` are dropped
    (``out[i] == 0``); surviving rows carry ``base_weights * label_weights``
    rescaled to global ``mean == 1``.

    ``context`` is the caller-supplied prefix attached to every warning
    and error emitted from this helper (for example
    ``"[ETH/USDT] train_test_split:train"``); the inner
    ``sanitize_and_renormalize`` calls receive
    ``f"{context}:base_only"`` / ``f"{context}:label_weighted"`` /
    ``f"{context}:base_fallback"`` to mark the routing branch.

    ``on_collapse`` controls the response when the label-weighted product
    collapses on every surviving row: ``"raise"`` (default) surfaces the
    collapse as ``LabelWeightSupportError`` so callers can route it through
    their support policy; ``"fallback"`` warns and returns ``base_weights``
    sanitized with the label-derived ``drop_mask`` so the recency signal
    is preserved (used by eval splits that bypass support thresholds).

    Raises ``ValueError`` on shape mismatch (hard contract failure).
    Raises ``LabelWeightSupportError`` when every row is dropped or when
    collapse occurs with ``on_collapse="raise"``.
    """
    base_weights = np.asarray(base_weights, dtype=float)
    if label_weights is None:
        return sanitize_and_renormalize(base_weights, logger=logger, context=f"{context}:base_only")
    n = base_weights.shape[0]
    arr = np.asarray(label_weights, dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{context}: label_weights shape {arr.shape}, expected ({n},)")
    drop_mask = ~np.isfinite(arr) | (arr <= 0.0)
    if drop_mask.all():
        raise LabelWeightSupportError(
            f"{context}: all rows dropped by zero or non-finite label "
            f"weights; no surviving training samples"
        )
    nonzero = _pivot_equivalent_count(arr, drop_mask)
    if nonzero / n < SPARSE_TRAINING_MASS_THRESHOLD:
        logger.warning(
            "%s: Sparse weighting mass "
            "(%d/%d rows above %.0f%% of surviving max = %.2f%%, "
            "threshold=%.2f%%)",
            context,
            nonzero,
            n,
            100.0 * _PIVOT_EQUIVALENT_MAX_FRACTION,
            100.0 * nonzero / n,
            100.0 * SPARSE_TRAINING_MASS_THRESHOLD,
        )
    combined = base_weights * arr
    survivor_mask = ~(drop_mask | ~np.isfinite(combined) | (combined <= 0.0))
    survivor_total = float(np.where(survivor_mask, combined, 0.0).sum())
    if survivor_total > 0.0 and np.isfinite(survivor_total):
        return sanitize_and_renormalize(
            combined,
            drop_mask=drop_mask,
            logger=logger,
            context=f"{context}:label_weighted",
        )
    if on_collapse == LABEL_WEIGHT_SUPPORT_POLICIES[1]:  # "raise"
        raise LabelWeightSupportError(
            f"{context}: composed weights collapsed on surviving rows "
            f"(survivor_total={survivor_total:.6g})"
        )
    if on_collapse == LABEL_WEIGHT_SUPPORT_POLICIES[0]:  # "fallback"
        logger.warning(
            "%s: Composed weights collapsed on surviving rows "
            "(survivor_total=%.6g); falling back to base weights",
            context,
            survivor_total,
        )
        return sanitize_and_renormalize(
            base_weights,
            drop_mask=drop_mask,
            logger=logger,
            context=f"{context}:base_fallback",
        )
    assert_never(on_collapse)


def nan_average(
    values: NDArray[np.floating],
    weights: NDArray[np.floating] | None = None,
    *,
    logger: Logger | None = None,
) -> float:
    """Weighted nan-aware mean with finite/zero-weight guards.

    Returns ``np.nan`` when no finite (value, weight) pair survives, when
    ``weights.shape != values.shape``, or when the finite-weights subset
    sums to zero. Diverges from ``np.nanmean`` by stripping ``+/-inf``
    along with ``NaN``; current call sites feed bounded quantities so the
    ``+/-inf`` strip is a no-op in practice.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.nan

    if weights is None:
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return np.nan
        return float(np.mean(finite_values))

    weights = np.asarray(weights, dtype=float)
    if weights.shape != values.shape:
        if logger is not None:
            logger.warning(
                "nan_average: values/weights shape mismatch (%r != %r); using fallback NaN",
                values.shape,
                weights.shape,
            )
        return np.nan

    mask = np.isfinite(values) & np.isfinite(weights)
    if not mask.any():
        return np.nan

    weight_sum = float(np.sum(weights[mask]))
    if not np.isfinite(weight_sum) or np.isclose(weight_sum, 0.0):
        if logger is not None:
            logger.warning(
                "nan_average: Finite weights sum to %g; using fallback NaN",
                weight_sum,
            )
        return np.nan

    return float(np.average(values[mask], weights=weights[mask]))


def non_zero_diff(s1: pd.Series, s2: pd.Series) -> pd.Series:
    """Returns the difference of two series and replaces zeros with epsilon."""
    diff = s1 - s2
    return diff.where(diff != 0, np.finfo(float).eps)


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_odd_window(window: int) -> int:
    if window < 1:
        raise ValueError(f"Invalid window value {window!r}: must be > 0")
    return window if window % 2 == 1 else window + 1


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_even_window(window: int) -> int:
    if window < 1:
        raise ValueError(f"Invalid window value {window!r}: must be > 0")
    return window if window % 2 == 0 else window + 1


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_gaussian_std(window: int) -> float:
    return (window - 1) / 6.0 if window > 1 else 0.5


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_savgol_params(window: int, polyorder: int, mode: SmoothingMode) -> tuple[int, int, str]:
    if window <= polyorder:
        window = polyorder + 1
    window = get_odd_window(window)
    return window, polyorder, mode


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def _calculate_coeffs(
    window: int,
    win_type: SmoothingKernel,
    std: float,
    beta: float,
) -> NDArray[np.floating]:
    if win_type == SMOOTHING_KERNELS[0]:  # "gaussian"
        coeffs = sp.signal.windows.gaussian(M=window, std=std, sym=True)
    elif win_type == SMOOTHING_KERNELS[1]:  # "kaiser"
        coeffs = sp.signal.windows.kaiser(M=window, beta=beta, sym=True)
    elif win_type == SMOOTHING_KERNELS[2]:  # "kaiser_bessel_derived"
        coeffs = sp.signal.windows.kaiser_bessel_derived(
            M=window,
            beta=beta,
            sym=True,
        )
    elif win_type == SMOOTHING_KERNELS[3]:  # "triang"
        coeffs = sp.signal.windows.triang(M=window, sym=True)
    else:
        raise ValueError(enum_error_message("window type", win_type, SMOOTHING_KERNELS))
    normalized_coeffs = coeffs / np.sum(coeffs)
    normalized_coeffs.setflags(write=False)
    return normalized_coeffs


def zero_phase_filter(
    series: pd.Series,
    window: int,
    win_type: SmoothingKernel,
    std: float,
    beta: float,
) -> pd.Series:
    if len(series) == 0:
        return series
    if len(series) < window:
        return series

    b = _calculate_coeffs(window=window, win_type=win_type, std=std, beta=beta)
    a = np.array([1.0], dtype=float)
    padlen = _filtfilt_default_padlen(len(b), len(a))
    if len(series) <= padlen:
        return series

    values = series.to_numpy(dtype=float)
    filtered_values = sp.signal.filtfilt(b, a, values, padlen=padlen)
    return pd.Series(filtered_values, index=series.index)


_ZERO_PHASE_FILTER_DISPATCH: Final[
    dict[SmoothingMethod, tuple[SmoothingKernel, Callable[[int], int]]]
] = {
    SMOOTHING_METHODS[1]: (SMOOTHING_KERNELS[0], get_odd_window),  # "gaussian"
    SMOOTHING_METHODS[2]: (SMOOTHING_KERNELS[1], get_odd_window),  # "kaiser"
    SMOOTHING_METHODS[3]: (
        SMOOTHING_KERNELS[2],
        get_even_window,
    ),  # "kaiser_bessel_derived"
    SMOOTHING_METHODS[4]: (SMOOTHING_KERNELS[3], get_odd_window),  # "triang"
}


def smooth(
    series: pd.Series,
    method: SmoothingMethod = DEFAULTS_LABEL_SMOOTHING["method"],
    window_candles: int = DEFAULTS_LABEL_SMOOTHING["window_candles"],
    beta: float = DEFAULTS_LABEL_SMOOTHING["beta"],
    polyorder: int = DEFAULTS_LABEL_SMOOTHING["polyorder"],
    mode: SmoothingMode = DEFAULTS_LABEL_SMOOTHING["mode"],
    sigma: float = DEFAULTS_LABEL_SMOOTHING["sigma"],
) -> pd.Series:
    n = len(series)
    if n == 0:
        return series

    window_candles = max(window_candles, 3)
    if n < window_candles:
        return series
    if beta <= 0 or not np.isfinite(beta):
        beta = 1.0

    odd_window = get_odd_window(window_candles)
    std = get_gaussian_std(odd_window)

    if method == SMOOTHING_METHODS[0]:  # "none"
        return series
    elif method == SMOOTHING_METHODS[5]:  # "smm" (Simple Moving Median)
        return series.rolling(window=odd_window, center=True, min_periods=1).median()
    elif method == SMOOTHING_METHODS[6]:  # "sma" (Simple Moving Average)
        return series.rolling(window=odd_window, center=True, min_periods=1).mean()
    elif method == SMOOTHING_METHODS[7]:  # "savgol" (Savitzky-Golay)
        w, p, m = get_savgol_params(odd_window, polyorder, mode)
        if n < w:
            return series
        return pd.Series(
            sp.signal.savgol_filter(
                series.to_numpy(),
                window_length=w,
                polyorder=p,
                mode=m,  # type: ignore
            ),
            index=series.index,
        )
    elif method == SMOOTHING_METHODS[8]:  # "gaussian_filter1d"
        return pd.Series(
            gaussian_filter1d(
                series.to_numpy(),
                sigma=sigma,
                mode=mode,  # type: ignore
            ),
            index=series.index,
        )

    win_type, window_selector = _ZERO_PHASE_FILTER_DISPATCH.get(
        method,
        _ZERO_PHASE_FILTER_DISPATCH[SMOOTHING_METHODS[1]],  # "gaussian"/odd default
    )
    return zero_phase_filter(
        series=series,
        window=window_selector(window_candles),
        win_type=win_type,
        std=std,
        beta=beta,
    )


def _impute_weights(
    weights: NDArray[np.floating],
    default_weight: float = 1.0,
) -> NDArray[np.floating]:
    weights = weights.astype(float, copy=True)

    if weights.size == 0:
        return np.full_like(weights, default_weight, dtype=float)

    finite_mask = np.isfinite(weights)
    if not finite_mask.any():
        return np.full_like(weights, default_weight, dtype=float)

    # Zigzag emits NaN at unconfirmed boundary pivots; zero out the leading
    # and trailing non-finite runs so they don't drag interior imputation.
    boundary_mask = np.zeros(weights.size, dtype=bool)
    first_finite = int(np.argmax(finite_mask))
    last_finite = weights.size - 1 - int(np.argmax(finite_mask[::-1]))
    boundary_mask[:first_finite] = True
    boundary_mask[last_finite + 1 :] = True

    interior_finite_mask = finite_mask & ~boundary_mask
    if not interior_finite_mask.any():
        weights[~finite_mask] = default_weight
        weights[boundary_mask] = 0.0
        return weights

    median_weight = np.nanmedian(weights[interior_finite_mask])
    if not np.isfinite(median_weight):
        median_weight = default_weight

    weights[~finite_mask] = median_weight
    weights[boundary_mask] = 0.0

    return weights


def _segment_ends(a: NDArray[np.integer]) -> NDArray[np.intp]:
    """Indices of the last element of each consecutive run of equal values in ``a``."""
    return np.flatnonzero(np.r_[a[1:] != a[:-1], True])


def _causal_impute_weights(
    weights: NDArray[np.floating],
    *,
    availability: NDArray[np.integer],
    default_weight: float = 1.0,
) -> NDArray[np.floating]:
    """Impute each non-finite value from signals available at the same event."""
    values = weights.astype(float, copy=True)
    if values.size == 0:
        return values
    finite_mask = np.isfinite(values)
    running_median = (
        pd.Series(values)
        .where(finite_mask)
        .expanding()
        .median()
        .fillna(default_weight)
        .to_numpy(dtype=float)
    )
    event_ends = _segment_ends(availability)
    event_medians = np.repeat(
        running_median[event_ends],
        np.diff(np.r_[-1, event_ends]),
    )
    values[~finite_mask] = event_medians[~finite_mask]
    return values


_GAUSSIAN_FILL_CHUNK_BUDGET: Final[int] = 50_000_000
_GAUSSIAN_FILL_DENSITY_WARN: Final[float] = 0.1

# Gaussian fill support: rows within k*fill_sigma_candles of a pivot receive
# its bump. sqrt(2*ln(100))=3.0349 sigma contains every value above 1% of the
# pivot peak; k=4 retains a rounding margin and truncates only below exp(-8).
_WEIGHT_FILL_RADIUS_SIGMA_MULTIPLIER: Final[float] = 4.0
# Minimum post-pivot slope count, also setting minimum pivot spacing (floor+1).
_ZIGZAG_MIN_CONFIRMATION_SLOPES: Final[int] = 5
# Maximum failed anchored slopes by inclusive observation count.
_ZIGZAG_PERSISTENCE_LIMITS: Final[tuple[tuple[int, int], ...]] = ((7, 0), (10, 1), (12, 2))


def _kth_neighbor_distance(
    position: float,
    sorted_positions: NDArray[np.floating],
    index: int,
    pivot_count: int,
    k: int,
) -> float:
    """Distance to the k-th nearest neighbor for one sorted pivot."""
    min_left = max(0, k - (pivot_count - index - 1))
    max_left = min(k, index)
    left = min_left
    right = max_left
    while left < right:
        left_count = (left + right) // 2
        right_count = k - left_count
        left_distance = position - sorted_positions[index - left_count] if left_count else 0.0
        right_distance = sorted_positions[index + right_count] - position if right_count else 0.0
        if left_distance < right_distance:
            left = left_count + 1
        else:
            right = left_count
    return min(
        max(
            (position - sorted_positions[index - left_count] if left_count else 0.0),
            (sorted_positions[index + k - left_count] - position if k - left_count else 0.0),
        )
        for left_count in (left - 1, left)
        if min_left <= left_count <= max_left
    )


def _compute_pivot_kth_neighbor_distances(
    pivot_indices: NDArray[np.floating],
    neighbors: int,
) -> NDArray[np.floating]:
    """Distance from each pivot to its k-th nearest pivot neighbor.

    After sorting, binary-search the split of the k neighbors between the
    monotone left and right distances: O(M log M) time and O(M) space.
    """
    pivot_count = pivot_indices.size
    sorted_idx = np.argsort(pivot_indices, kind="stable")
    sorted_positions = pivot_indices[sorted_idx]
    k = min(int(neighbors), pivot_count - 1)
    distances = np.empty(pivot_count, dtype=float)
    for index, position in enumerate(sorted_positions):
        distances[index] = _kth_neighbor_distance(
            position,
            sorted_positions,
            index,
            pivot_count,
            k,
        )
    result = np.empty(pivot_count, dtype=float)
    result[sorted_idx] = distances
    return result


def _compute_pivot_sigmas(
    pivot_indices: NDArray[np.floating],
    sigma_candles: float,
    bandwidth: str,
    neighbors: int,
    alpha: float,
    sigma_min_candles: float,
) -> NDArray[np.floating]:
    """Per-pivot Gaussian standard deviation in candles.

    For ``bandwidth == "fixed"`` returns a scalar broadcast (constant ``sigma_candles``).
    For ``bandwidth == "knn"`` applies a k-nearest-neighbor bandwidth selector
    (Loftsgaarden & Quesenberry 1965; Silverman 1986, §5.2):

        sigma_p = clip( alpha * d_k(p),  sigma_min_candles,  sigma_candles )

    where ``d_k(p)`` is the index distance from pivot ``p`` to its ``k``-th
    nearest pivot neighbor. Only the ``k`` candidates on either side can contain
    the ``k``-th nearest neighbor on the 1D candle index.
    """
    M = pivot_indices.size
    if bandwidth == FILL_BANDWIDTHS[0] or M <= 1:  # "fixed" or trivial
        return np.full(M, float(sigma_candles), dtype=float)
    if bandwidth != FILL_BANDWIDTHS[1]:  # "knn"
        raise ValueError(enum_error_message("fill_bandwidth", bandwidth, FILL_BANDWIDTHS))

    d_k = _compute_pivot_kth_neighbor_distances(pivot_indices, neighbors)
    sigmas = float(alpha) * d_k
    sigma_max = float(sigma_candles)
    sigma_min = float(sigma_min_candles)
    sigma_min = min(sigma_min, sigma_max)
    return np.clip(sigmas, sigma_min, sigma_max)


def _gaussian_fill_weights(
    n_values: int,
    pivot_indices: NDArray[np.integer],
    pivot_weights: NDArray[np.floating],
    sigma_candles: float,
    *,
    bandwidth: str = FILL_BANDWIDTHS[0],  # "fixed"
    bandwidth_neighbors: int = 1,
    bandwidth_alpha: float = 1.0,
    sigma_min_candles: float = 0.5,
    finite_support: bool = False,
    logger: Logger | None = None,
) -> NDArray[np.floating]:
    """Per-row max of per-pivot Gaussian bumps.

    ``Out[i] = max_p w_p * exp(-(i - p)**2 / (2 * sigma_p**2))``. When
    ``finite_support`` is true, values outside
    ``ceil(4 * sigma_candles)`` are zero to match causal availability
    propagation. The default retains the legacy unbounded Gaussian tails.

    With ``bandwidth == "fixed"``, ``sigma_p == sigma_candles`` for every
    pivot. Clustered pivots within ``~sigma_candles`` then let the strongest
    neighbor dominate weaker ones in the per-row max ("crushing" effect):
    pick ``sigma_candles <= label_period_candles / 2`` to mitigate.

    With ``bandwidth == "knn"``, ``sigma_p`` contracts to ``alpha * d_k(p)``
    (clipped to ``[sigma_min_candles, sigma_candles]``) so neighboring
    Gaussians overlap less in dense regions, mitigating the crushing effect
    while preserving the upper bound ``Out[i] <= max_p w_p``.
    """
    if sigma_candles < 0.5:
        raise ValueError(f"Invalid sigma_candles value {sigma_candles!r}: must be >= 0.5")
    if pivot_indices.size == 0:
        return np.zeros(n_values, dtype=float)
    if np.any(pivot_weights < 0.0):
        raise ValueError(f"Invalid pivot_weights min={float(pivot_weights.min())!r}: must be >= 0")
    pivot_indices_array = pivot_indices.astype(float)
    pivot_weights_array = pivot_weights.astype(float)
    pivot_sigmas = _compute_pivot_sigmas(
        pivot_indices=pivot_indices_array,
        sigma_candles=sigma_candles,
        bandwidth=bandwidth,
        neighbors=bandwidth_neighbors,
        alpha=bandwidth_alpha,
        sigma_min_candles=sigma_min_candles,
    )
    M = pivot_indices_array.size
    if logger is not None and n_values > 0 and M / n_values > _GAUSSIAN_FILL_DENSITY_WARN:
        logger.warning(
            "gaussian_fill: Pivot density M/N=%.3f > %.2f (M=%d, N=%d); "
            "consider tightening zigzag detection",
            M / n_values,
            _GAUSSIAN_FILL_DENSITY_WARN,
            M,
            n_values,
        )
    if not finite_support:
        pivot_weights_row = pivot_weights_array[np.newaxis, :]
        inv_two_sigma_sq_row = (0.5 / (pivot_sigmas * pivot_sigmas))[np.newaxis, :]
        chunk = max(1, _GAUSSIAN_FILL_CHUNK_BUDGET // max(M, 1))
        if logger is not None and chunk < n_values:
            logger.debug(
                "gaussian_fill: N=%d, M=%d, chunk=%d, ~%.0f MB peak buffer, "
                "bandwidth=%s, sigma=[%.2f, %.2f]",
                n_values,
                M,
                chunk,
                chunk * M * 8 / 1e6,
                bandwidth,
                float(pivot_sigmas.min()),
                float(pivot_sigmas.max()),
            )
        out = np.zeros(n_values, dtype=float)
        for start in range(0, n_values, chunk):
            stop = min(start + chunk, n_values)
            positions = np.arange(start, stop, dtype=float)
            buf = positions[:, np.newaxis] - pivot_indices_array[np.newaxis, :]
            np.multiply(buf, buf, out=buf)
            np.multiply(buf, -inv_two_sigma_sq_row, out=buf)
            np.exp(buf, out=buf)
            np.multiply(buf, pivot_weights_row, out=buf)
            np.max(buf, axis=1, out=out[start:stop])
        return out

    out = np.zeros(n_values, dtype=float)
    support_radius = math.ceil(_WEIGHT_FILL_RADIUS_SIGMA_MULTIPLIER * float(sigma_candles))
    for pivot, pivot_weight, pivot_sigma in zip(
        pivot_indices_array,
        pivot_weights_array,
        pivot_sigmas,
        strict=False,
    ):
        if pivot_weight == 0.0:  # NOSONAR(S1244) zero pivot weight is handled explicitly below
            continue
        start = max(0, int(pivot) - support_radius)
        stop = min(n_values, int(pivot) + support_radius + 1)
        positions = np.arange(start, stop, dtype=float)
        np.subtract(positions, pivot, out=positions)
        np.multiply(positions, positions, out=positions)
        np.multiply(positions, -0.5 / (pivot_sigma * pivot_sigma), out=positions)
        np.exp(positions, out=positions)
        np.multiply(positions, pivot_weight, out=positions)
        np.maximum(out[start:stop], positions, out=out[start:stop])
    return out


def _scatter_weights(
    n_values: int,
    indices_array: NDArray[np.integer],
    valid_mask: NDArray[np.bool_],
    weights: NDArray[np.floating],
    fill_weights: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Scatter per-pivot weights into a full-length array.

    Pivot rows (validated via ``valid_mask``) take
    ``max(weights, fill_weights)`` so a pivot row is never written below
    the off-pivot field at its index. Off-pivot rows receive the
    corresponding entry of ``fill_weights`` (shape ``(n_values,)``). The
    ``max`` fixes the sub-floor / sub-bump pivot-row dip that arises when
    the off-pivot field exceeds the pivot's raw weight: via the floor for
    ``epsilon`` / ``epsilon_gaussian``, via a stronger neighbor's bump for
    ``gaussian`` / ``epsilon_gaussian``. ``zero`` is bit-identical to a
    plain assignment because its fill is 0.
    """
    if fill_weights.shape != (n_values,):
        raise ValueError(
            f"Invalid fill_weights shape {fill_weights.shape!r}: must be ({n_values},)"
        )
    # Empty-input early return precedes the length-mismatch check on purpose.
    if indices_array.size == 0 or weights.size == 0:
        return fill_weights.astype(float, copy=True)
    if indices_array.size != weights.size:
        raise ValueError(
            f"Invalid indices_array/weights values: length mismatch, "
            f"got {indices_array.size} indices but {weights.size} weights"
        )
    weights_array = fill_weights.astype(float, copy=True)
    pivot_idx = indices_array[valid_mask]
    weights_array[pivot_idx] = np.maximum(weights[valid_mask], weights_array[pivot_idx])
    return weights_array


def _parse_metric_coefficients(
    metric_coefficients: dict[str, Any],
) -> dict[CombinedMetric, float]:
    out: dict[CombinedMetric, float] = {}
    for metric in COMBINED_METRICS:
        value = metric_coefficients.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not np.isfinite(value) or value <= 0:
            continue
        out[metric] = float(value)

    return out


def _aggregate_metrics(
    stacked_metrics: NDArray[np.floating],
    coefficients: NDArray[np.floating],
    aggregation: CombinedAggregation,
    softmax_temperature: float,
) -> NDArray[np.floating]:
    if aggregation == COMBINED_AGGREGATIONS[0]:  # "arithmetic_mean"
        return np.asarray(sp.stats.pmean(stacked_metrics.T, p=1.0, weights=coefficients, axis=1))
    elif aggregation == COMBINED_AGGREGATIONS[1]:  # "geometric_mean"
        return np.asarray(sp.stats.pmean(stacked_metrics.T, p=0.0, weights=coefficients, axis=1))
    elif aggregation == COMBINED_AGGREGATIONS[2]:  # "harmonic_mean"
        return np.asarray(sp.stats.pmean(stacked_metrics.T, p=-1.0, weights=coefficients, axis=1))
    elif aggregation == COMBINED_AGGREGATIONS[3]:  # "quadratic_mean"
        return np.asarray(sp.stats.pmean(stacked_metrics.T, p=2.0, weights=coefficients, axis=1))
    elif aggregation == COMBINED_AGGREGATIONS[4]:  # "weighted_median"
        return np.array(
            [
                np.quantile(
                    stacked_metrics[:, i],
                    0.5,
                    weights=coefficients,
                    method="inverted_cdf",
                )
                for i in range(stacked_metrics.shape[1])
            ]
        )
    elif aggregation == COMBINED_AGGREGATIONS[5]:  # "softmax"
        # Per-column softmax-weighted convex combination of stacked rows.
        # T -> 0 collapses to argmax row; T -> +inf collapses to coefficient-weighted mean.
        logits = stacked_metrics - np.max(stacked_metrics, axis=0, keepdims=True)
        # Negative infinity after division is zero probability, not a failed column.
        with np.errstate(over="ignore"):
            logits /= softmax_temperature
        logits += np.log(coefficients)[:, np.newaxis]
        combined_weights = sp.special.softmax(logits, axis=0)
        return np.sum(stacked_metrics * combined_weights, axis=0)
    else:
        raise ValueError(enum_error_message("aggregation", aggregation, COMBINED_AGGREGATIONS))


def _invalid_weight_strategy_message(strategy: str, metrics: dict[str, list[float]]) -> str:
    return (
        f"Invalid weighting strategy value {strategy!r}: "
        f"supported values are {', '.join(WEIGHT_STRATEGIES)} or metric names {', '.join(metrics.keys())}"
    )


def _select_combined_metrics(
    metrics: dict[str, list[float]],
    metric_coefficients: dict[str, Any],
) -> list[tuple[str, NDArray[np.floating], float]]:
    """Select the components feeding ``combined`` aggregation.

    Shared selection logic (coefficient parsing, the all-unit default, the skip
    rules for unselected or empty metrics), returning raw pre-imputation value
    arrays paired with metric name and coefficient in ``metrics`` iteration
    order. Imputation is left to the caller.
    """
    coefficients = _parse_metric_coefficients(metric_coefficients)
    if len(coefficients) == 0:
        coefficients = dict.fromkeys(metrics, 1.0)

    selected: list[tuple[str, NDArray[np.floating], float]] = []
    for metric_name, metric_values in metrics.items():
        if metric_name not in coefficients:
            continue
        values_array = np.asarray(metric_values, dtype=float)
        if values_array.size == 0:
            continue
        selected.append((metric_name, values_array, float(coefficients[metric_name])))
    return selected


def _aggregate_imputed_metrics(
    imputed_metrics: list[NDArray[np.floating]],
    coefficients: list[float],
    aggregation: CombinedAggregation,
    softmax_temperature: float,
) -> NDArray[np.floating]:
    return _aggregate_metrics(
        np.vstack(imputed_metrics),
        np.asarray(coefficients, dtype=float),
        aggregation,
        softmax_temperature,
    )


@dataclass(frozen=True, slots=True)
class _CombinedWeightPipeline:
    """Single pass of the combined ``select -> impute -> aggregate`` pipeline.

    ``selected`` is the :func:`_select_combined_metrics` output in selection
    order ``(name, raw pre-imputation values, coefficient)``. ``combined_weights``
    is the aggregated weights BEFORE any value-path final imputation:

    - ``selected`` empty: ``combined_weights`` is ``np.asarray([], dtype=float)``
      regardless of ``expected_length``;
    - ``expected_length`` given and ``selected`` non-empty:
      ``combined_weights.shape == (expected_length,)``;
    - ``expected_length`` is ``None`` and ``selected`` non-empty:
      ``combined_weights`` is the reduction over the selected components' shared
      length.
    """

    selected: tuple[tuple[str, NDArray[np.floating], float], ...]
    combined_weights: NDArray[np.floating]


def _compute_combined_label_weight_pipeline(
    metrics: dict[str, list[float]],
    metric_coefficients: dict[str, Any],
    aggregation: CombinedAggregation,
    softmax_temperature: float,
    *,
    impute: Callable[[NDArray[np.floating]], NDArray[np.floating]] = _impute_weights,
    expected_length: int | None = None,
) -> _CombinedWeightPipeline:
    """Run the combined ``select -> impute -> aggregate`` pipeline once.

    When ``expected_length`` is not ``None``, raises ``ValueError`` on the first
    selected component (in selection order) whose shape is not
    ``(expected_length,)`` and on combined weights whose shape is not
    ``(expected_length,)``; when ``None`` no shape validation is performed and
    malformed inputs surface downstream (e.g. via ``np.vstack``).
    """
    selected = tuple(_select_combined_metrics(metrics, metric_coefficients))
    if expected_length is not None:
        for metric_name, values_array, _coefficient in selected:
            if values_array.shape != (expected_length,):
                raise ValueError(
                    f"Invalid metric {metric_name!r} shape {values_array.shape}: "
                    f"must be ({expected_length},)"
                )
    if len(selected) == 0:
        return _CombinedWeightPipeline(selected, np.asarray([], dtype=float))

    combined_weights = _aggregate_imputed_metrics(
        [impute(values) for _, values, _ in selected],
        [coefficient for _, _, coefficient in selected],
        aggregation,
        softmax_temperature,
    )
    if expected_length is not None and combined_weights.shape != (expected_length,):
        raise ValueError(
            f"Invalid combined weights shape {combined_weights.shape}: must be ({expected_length},)"
        )
    return _CombinedWeightPipeline(selected, combined_weights)


def _compute_combined_label_weights(
    metrics: dict[str, list[float]],
    metric_coefficients: dict[str, Any],
    aggregation: CombinedAggregation,
    softmax_temperature: float,
    *,
    impute: Callable[[NDArray[np.floating]], NDArray[np.floating]] = _impute_weights,
) -> NDArray[np.floating]:
    return _compute_combined_label_weight_pipeline(
        metrics,
        metric_coefficients,
        aggregation,
        softmax_temperature,
        impute=impute,
    ).combined_weights


def _nonfinite_imputation_dependency_mask(
    values: NDArray[np.floating],
) -> NDArray[np.bool_]:
    """Mark values whose legacy full-frame imputation is not prefix-stable.

    A non-finite value's imputation is prefix-unstable (default or zero at
    boundaries, interior median otherwise) as later pivots arrive, so it stays
    unavailable until the frame boundary.
    """
    return ~np.isfinite(values)


@dataclass(frozen=True, slots=True)
class LabelWeightImputationMasks:
    """Causal-availability masks for non-finite pivot-weight imputations.

    Produced by :func:`compute_label_weight_imputation_dependency_mask` (see it
    for the release algorithm) and consumed by
    :func:`compute_label_weight_known_at_lookahead`.

    - ``dependency_mask``: pivots deferred to the frame boundary ``n``
    - ``leading_stable_mask``: subset of ``dependency_mask`` provably fixed at
      ``0.0`` on the causal prefix, hence released early
    - ``stable_release_index``: pivot index bounding that release prefix, or
      ``-1`` when ``leading_stable_mask`` is empty
    """

    dependency_mask: NDArray[np.bool_]
    leading_stable_mask: NDArray[np.bool_]
    stable_release_index: int


def _empty_imputation_masks(n_indices: int) -> LabelWeightImputationMasks:
    """Masks for strategies that never defer any pivot."""
    zeros = np.zeros(n_indices, dtype=bool)
    return LabelWeightImputationMasks(zeros, zeros.copy(), -1)


def _single_metric_imputation_masks(
    strategy: str, metrics: dict[str, list[float]], n_indices: int
) -> LabelWeightImputationMasks:
    """Dependency and leading-stable masks for a single named metric."""
    values = np.asarray(metrics[strategy], dtype=float)
    if values.size == 0:
        return _empty_imputation_masks(n_indices)
    if values.shape != (n_indices,):
        raise ValueError(
            f"Invalid metric {strategy!r} shape {values.shape}: must be ({n_indices},)"
        )
    dependency = _nonfinite_imputation_dependency_mask(values)
    leading_stable = np.zeros(n_indices, dtype=bool)
    finite = ~dependency
    release_index = -1
    if finite.any():
        first_finite = int(np.argmax(finite))
        if first_finite > 0:
            leading_stable[:first_finite] = True
            release_index = first_finite
    return LabelWeightImputationMasks(dependency, leading_stable, release_index)


def _combined_component_dependencies(
    pipeline: Any, n_indices: int
) -> tuple[NDArray[np.bool_], list[int], bool]:
    """Union of component dependency masks and their leading finite indices."""
    dependency_mask = np.zeros(n_indices, dtype=bool)
    first_finite_indices: list[int] = []
    every_component_has_finite = True
    for _metric_name, values_array, _coefficient in pipeline.selected:
        component_finite = np.isfinite(values_array)
        dependency_mask |= ~component_finite
        if component_finite.any():
            first_finite_indices.append(int(np.argmax(component_finite)))
        else:
            # An all-non-finite component never confirms a finite weight
            # in-frame, so it has no first_finite release candle; block the
            # leading release and defer these pivots to n conservatively.
            every_component_has_finite = False
    return dependency_mask, first_finite_indices, every_component_has_finite


def _combined_leading_stable(
    combined_weights: NDArray[np.floating],
    first_finite_indices: list[int],
    every_component_has_finite: bool,
    n_indices: int,
) -> tuple[NDArray[np.bool_], int]:
    """Leading stable release for the combined aggregate, if it is provable."""
    leading_stable = np.zeros(n_indices, dtype=bool)
    release_index = -1
    if every_component_has_finite and first_finite_indices and min(first_finite_indices) >= 1:
        stable_length = min(first_finite_indices)
        if not combined_weights[:stable_length].any():
            leading_stable[:stable_length] = True
            release_index = max(first_finite_indices)
    return leading_stable, release_index


def compute_label_weight_imputation_dependency_mask(
    n_indices: int,
    metrics: dict[str, list[float]],
    weighting_config: dict[str, Any],
) -> LabelWeightImputationMasks:
    """Identify pivot weights whose non-finite imputation can change by prefix.

    Returns a :class:`LabelWeightImputationMasks`. A ``dependency_mask`` pivot
    remains causally unavailable until the frame boundary; for ``combined``,
    dependency propagates from every selected component and from the aggregate
    before its final imputation.

    ``leading_stable_mask`` (a subset of ``dependency_mask``) marks non-finite
    runs that impute to ``0.0`` and are provably fixed given only the causal
    prefix, so they need not defer to the frame boundary:

    - single-metric: the leading run ``[0, first_finite)`` imputes to ``0.0``
      and stabilizes once the first finite pivot's weight is known;
      ``stable_release_index = first_finite``. The terminal pivot and any
      non-terminal trailing run stay deferred to ``n`` (their 0.0 is not
      causal-prefix stable: a later closing pivot turns the metric finite).
    - ``combined`` with every selected component leading with a non-finite run:
      the aggregate is stably zero over ``[0, min_c first_finite_c)`` (the
      shortest leading run bounds the all-zero prefix), released at the ``max``
      over components ``stable_release_index = max_c first_finite_c`` (the latest
      component confirmation; unequal run lengths must not leak). Guarded by an
      empirical ``combined_weights[:S] == 0.0`` check.

    ``stable_release_index`` is ``-1`` whenever ``leading_stable_mask`` is empty
    (``uniform``, empty or all-non-finite metrics, a single metric with no
    leading run such as all-finite or interior-only-NaN, and any ``combined``
    case that fails the checks above); those pivots keep the nonzero default and
    defer to ``n``. It is ``>= 0`` if and only if a leading run is released.
    """
    label_weighting = {**DEFAULTS_LABEL_WEIGHTING, **weighting_config}
    strategy = label_weighting["strategy"]

    if strategy == WEIGHT_STRATEGIES[0]:  # "none"
        raise ValueError(
            "compute_label_weight_imputation_dependency_mask must not be called "
            f"with strategy={strategy!r}; callers must skip invocation when "
            "weighting is disabled"
        )
    if strategy == WEIGHT_STRATEGIES[1]:  # "uniform"
        return _empty_imputation_masks(n_indices)
    if strategy in metrics:
        return _single_metric_imputation_masks(strategy, metrics, n_indices)
    if strategy != WEIGHT_STRATEGIES[8]:  # "combined"
        raise ValueError(_invalid_weight_strategy_message(strategy, metrics))

    pipeline = _compute_combined_label_weight_pipeline(
        metrics,
        label_weighting["metric_coefficients"],
        label_weighting["aggregation"],
        label_weighting["softmax_temperature"],
        impute=_impute_weights,
        expected_length=n_indices,
    )
    dependency_mask, first_finite_indices, every_component_has_finite = (
        _combined_component_dependencies(pipeline, n_indices)
    )
    if len(pipeline.selected) == 0:
        empty = np.zeros(n_indices, dtype=bool)
        return LabelWeightImputationMasks(dependency_mask, empty, -1)

    combined_weights = pipeline.combined_weights
    dependency_mask |= _nonfinite_imputation_dependency_mask(combined_weights)
    leading_stable, release_index = _combined_leading_stable(
        combined_weights,
        first_finite_indices,
        every_component_has_finite,
        n_indices,
    )
    return LabelWeightImputationMasks(dependency_mask, leading_stable, release_index)


def _compute_epsilon_floor(
    weights: NDArray[np.floating],
    valid_mask: NDArray[np.bool_],
    eps: float,
    baseline: FillEpsilonBaseline,
) -> float:
    """Flat off-pivot weight value ``phi = eps * B(W)``.

    ``B(W)`` is the mean or median of valid pivot weights, selected by
    ``baseline`` (``FILL_EPSILON_BASELINES``). Returns ``0.0`` on degenerate
    inputs (no valid pivots, non-finite baseline).
    """
    if not valid_mask.any():
        return 0.0
    pivot_values = weights[valid_mask]
    if baseline == FILL_EPSILON_BASELINES[0]:  # "mean"
        b = float(np.nanmean(pivot_values))
    elif baseline == FILL_EPSILON_BASELINES[1]:  # "median"
        b = float(np.nanmedian(pivot_values))
    else:
        raise ValueError(
            enum_error_message("fill_epsilon_baseline", baseline, FILL_EPSILON_BASELINES)
        )
    if not np.isfinite(b):
        b = 0.0
    return float(eps) * b


def _compute_label_weight_values(
    n_indices: int,
    metrics: dict[str, list[float]],
    label_weighting: dict[str, Any],
    *,
    impute: Callable[[NDArray[np.floating]], NDArray[np.floating]] = _impute_weights,
) -> NDArray[np.floating]:
    strategy = label_weighting["strategy"]
    if strategy == WEIGHT_STRATEGIES[1]:  # "uniform"
        weights = np.ones(n_indices, dtype=float)
    elif strategy in metrics:
        weights = np.asarray(metrics[strategy], dtype=float)
    elif strategy == WEIGHT_STRATEGIES[8]:  # "combined"
        weights = _compute_combined_label_weights(
            metrics=metrics,
            metric_coefficients=label_weighting["metric_coefficients"],
            aggregation=label_weighting["aggregation"],
            softmax_temperature=label_weighting["softmax_temperature"],
            impute=impute,
        )
    else:
        raise ValueError(_invalid_weight_strategy_message(strategy, metrics))
    return impute(weights)


def _compute_causal_epsilon_fill(
    n_values: int,
    indices_array: NDArray[np.integer],
    valid_mask: NDArray[np.bool_],
    metrics: dict[str, list[float]],
    label_weighting: dict[str, Any],
    known_at_lookahead: pd.Series,
) -> NDArray[np.floating]:
    """Per-row epsilon floor from pivot weights fixed at their availability."""
    if len(known_at_lookahead) != n_values:
        raise ValueError(
            f"Invalid known_at_lookahead length {len(known_at_lookahead)}: must be {n_values}"
        )
    positions, known_at_lookahead_values = _sanitize_known_at_lookahead(known_at_lookahead)
    if not valid_mask.any():
        return np.zeros(n_values, dtype=float)

    source_indices = np.flatnonzero(valid_mask)
    pivot_order = np.argsort(indices_array[valid_mask], kind="stable")
    source_indices = source_indices[pivot_order]
    pivot_indices = indices_array[source_indices]

    known_at_positions = positions + known_at_lookahead_values
    if label_weighting["strategy"] == WEIGHT_STRATEGIES[1]:  # "uniform"
        pivot_available_at = known_at_positions[pivot_indices]
    else:
        pivot_available_at = np.empty(pivot_indices.size, dtype=np.int64)
        pivot_available_at[:-1] = known_at_positions[pivot_indices[1:]]
        pivot_available_at[-1] = n_values

    resolved_mask = pivot_available_at < n_values
    if not resolved_mask.any():
        return np.zeros(n_values, dtype=float)

    source_indices = source_indices[resolved_mask]
    pivot_available_at = pivot_available_at[resolved_mask]
    availability_order = np.argsort(pivot_available_at, kind="stable")
    source_indices = source_indices[availability_order]
    pivot_available_at = pivot_available_at[availability_order]
    ordered_metrics = {
        metric_name: np.asarray(metric_values)[source_indices].tolist()
        for metric_name, metric_values in metrics.items()
    }
    pivot_values = _compute_label_weight_values(
        source_indices.size,
        ordered_metrics,
        label_weighting,
        impute=functools.partial(
            _causal_impute_weights,
            availability=pivot_available_at,
        ),
    )

    baseline = label_weighting["fill_epsilon_baseline"]
    if baseline == FILL_EPSILON_BASELINES[0]:  # "mean"
        running_baseline = pd.Series(pivot_values).expanding().mean().to_numpy(dtype=float)
    elif baseline == FILL_EPSILON_BASELINES[1]:  # "median"
        running_baseline = pd.Series(pivot_values).expanding().median().to_numpy(dtype=float)
    else:
        raise ValueError(
            enum_error_message("fill_epsilon_baseline", baseline, FILL_EPSILON_BASELINES)
        )

    event_ends = _segment_ends(pivot_available_at)
    availability_events = pivot_available_at[event_ends]
    event_floors = float(label_weighting["fill_epsilon"]) * running_baseline[event_ends]

    available_count = np.searchsorted(availability_events, known_at_positions, side="right")
    fill_weights = np.zeros(n_values, dtype=float)
    has_available_pivot = available_count > 0
    fill_weights[has_available_pivot] = event_floors[available_count[has_available_pivot] - 1]
    return fill_weights


def _compute_epsilon_fill(
    n_values: int,
    indices_array: NDArray[np.integer],
    valid_mask: NDArray[np.bool_],
    weights: NDArray[np.floating],
    metrics: dict[str, list[float]],
    label_weighting: dict[str, Any],
    known_at_lookahead: pd.Series | None,
) -> NDArray[np.floating]:
    if known_at_lookahead is not None:
        return _compute_causal_epsilon_fill(
            n_values,
            indices_array,
            valid_mask,
            metrics,
            label_weighting,
            known_at_lookahead,
        )
    return np.full(
        n_values,
        _compute_epsilon_floor(
            weights,
            valid_mask,
            label_weighting["fill_epsilon"],
            label_weighting["fill_epsilon_baseline"],
        ),
        dtype=float,
    )


def _compute_gaussian_bumps(
    n_values: int,
    indices_array: NDArray[np.integer],
    valid_mask: NDArray[np.bool_],
    weights: NDArray[np.floating],
    label_weighting: dict[str, Any],
    *,
    finite_support: bool,
    logger: Logger | None,
) -> NDArray[np.floating]:
    """Per-row max of per-pivot Gaussian bumps.

    Adapter over ``_gaussian_fill_weights`` that pulls tunables from
    ``label_weighting`` and applies the ``valid_mask``.
    """
    return _gaussian_fill_weights(
        n_values=n_values,
        pivot_indices=indices_array[valid_mask],
        pivot_weights=weights[valid_mask],
        sigma_candles=label_weighting["fill_sigma_candles"],
        bandwidth=label_weighting["fill_bandwidth"],
        bandwidth_neighbors=label_weighting["fill_bandwidth_neighbors"],
        bandwidth_alpha=label_weighting["fill_bandwidth_alpha"],
        sigma_min_candles=label_weighting["fill_sigma_min_candles"],
        finite_support=finite_support,
        logger=logger,
    )


def compute_label_weights(
    n_values: int,
    indices: Sequence[int] | NDArray[np.integer],
    metrics: dict[str, list[float]],
    weighting_config: dict[str, Any],
    *,
    finite_gaussian_support: bool = False,
    logger: Logger,
    known_at_lookahead: pd.Series | None = None,
) -> NDArray[np.floating]:
    """Compute per-row label importance weights.

    Returns an array with positive values at pivot ``indices`` (scaled by
    strategy) and off-pivot values controlled by ``fill_method``.
    ``known_at_lookahead`` enables a per-row causal epsilon baseline; ``None``
    preserves the global non-causal baseline. ``finite_gaussian_support``
    truncates Gaussian fills to the radius tracked by causal availability.
    Callers must skip invocation when strategy is ``'none'``; this raises
    ValueError otherwise.
    """
    label_weighting = {**DEFAULTS_LABEL_WEIGHTING, **weighting_config}
    strategy = label_weighting["strategy"]

    if strategy == WEIGHT_STRATEGIES[0]:  # "none"
        raise ValueError(
            f"compute_label_weights must not be called with strategy={strategy!r}; "
            "callers must skip invocation when weighting is disabled"
        )

    indices_array = np.asarray(indices, dtype=int)
    valid_mask = (indices_array >= 0) & (indices_array < n_values)
    n_indices = indices_array.size
    n_dropped = n_indices - int(valid_mask.sum())
    if n_dropped > 0:
        logger.warning(
            "compute_label_weights: %d/%d pivot indices out of range [0, %d); dropped",
            n_dropped,
            n_indices,
            n_values,
        )

    weights = _compute_label_weight_values(n_indices, metrics, label_weighting)

    if weights.size == 0:
        return np.zeros(n_values, dtype=float)
    if weights.size != n_indices:
        raise ValueError(
            f"Invalid indices_array/weights values: length mismatch, "
            f"got {n_indices} indices but {weights.size} weights"
        )

    fill_method = label_weighting["fill_method"]

    if fill_method == FILL_METHODS[0]:  # "zero"
        fill_weights = np.zeros(n_values, dtype=float)
    elif fill_method == FILL_METHODS[1]:  # "epsilon"
        fill_weights = _compute_epsilon_fill(
            n_values,
            indices_array,
            valid_mask,
            weights,
            metrics,
            label_weighting,
            known_at_lookahead,
        )
    elif fill_method == FILL_METHODS[2]:  # "gaussian"
        fill_weights = _compute_gaussian_bumps(
            n_values,
            indices_array,
            valid_mask,
            weights,
            label_weighting,
            finite_support=finite_gaussian_support,
            logger=logger,
        )
    elif fill_method == FILL_METHODS[3]:  # "epsilon_gaussian"
        fill_weights = _compute_gaussian_bumps(
            n_values,
            indices_array,
            valid_mask,
            weights,
            label_weighting,
            finite_support=finite_gaussian_support,
            logger=logger,
        )
        np.add(
            fill_weights,
            _compute_epsilon_fill(
                n_values,
                indices_array,
                valid_mask,
                weights,
                metrics,
                label_weighting,
                known_at_lookahead,
            ),
            out=fill_weights,
        )
    else:
        raise ValueError(enum_error_message("fill_method", fill_method, FILL_METHODS))

    return _scatter_weights(
        n_values=n_values,
        indices_array=indices_array,
        valid_mask=valid_mask,
        weights=weights,
        fill_weights=fill_weights,
    )


def weight_fill_radius(weighting_config: dict[str, Any]) -> int:
    """Row radius over which a pivot's Gaussian-fill weight is causally shared.

    Zero unless the off-pivot fill spreads a pivot's weight into neighbors
    (``gaussian``/``epsilon_gaussian``). ``fill_sigma_candles`` upper-bounds the
    per-pivot sigma (including ``knn``, which clips below it), so
    ``ceil(k*fill_sigma_candles)`` is the finite support used by Gaussian
    generation. The additive epsilon floor uses its separate per-row causal
    baseline, so it needs no local fill radius.
    """
    label_weighting = {**DEFAULTS_LABEL_WEIGHTING, **weighting_config}
    if label_weighting["fill_method"] not in (
        FILL_METHODS[2],  # "gaussian"
        FILL_METHODS[3],  # "epsilon_gaussian"
    ):
        return 0
    return math.ceil(
        _WEIGHT_FILL_RADIUS_SIGMA_MULTIPLIER * float(label_weighting["fill_sigma_candles"])
    )


@dataclass(frozen=True, slots=True)
class _ConfirmationContext:
    """Loop-invariant indexes and bounds used while scoring confirmations."""

    pivot_positions: NDArray[np.integer]
    pivot_confirmations: NDArray[np.integer]
    confirmation_group_ends: NDArray[np.integer]
    pivot_spacing: int
    last_future_pivot_position: int
    neighbors: int


@dataclass(frozen=True, slots=True)
class _PivotRadiusWindow:
    """Confirmable neighbor radii of one pivot and their precomputed bounds."""

    within_radius: int
    closer_radius: int
    closer_left: int
    closer_right: int
    within_left: int
    within_right: int
    future_closer_end: int
    future_within_end: int


def _largest_radius_below_cap(alpha_value: float, cap: float, n: int, *, strict: bool) -> int:
    """Largest candle radius whose scaled distance stays below ``cap``."""
    lower, upper = 0, n
    while lower < upper:
        middle = (lower + upper) // 2
        below_cap = alpha_value * middle < cap if strict else alpha_value * middle <= cap
        if below_cap:
            lower = middle + 1
        else:
            upper = middle
    return lower - 1


def _pivot_radius_window(
    alpha_value: float,
    raw_sigma: float,
    sigma_min: float,
    sigma_max: float,
    pivot_positions: NDArray[np.int64],
    pivot_position: int,
    kth_distance: float,
    n: int,
) -> _PivotRadiusWindow:
    """Window of confirmable neighbors around one pivot, per sigma regime."""
    if raw_sigma >= sigma_max:
        radius = _largest_radius_below_cap(alpha_value, sigma_max, n, strict=True)
        within_radius = radius
        closer_radius = radius
    elif raw_sigma <= sigma_min:
        radius = _largest_radius_below_cap(alpha_value, sigma_min, n, strict=False)
        within_radius = radius
        closer_radius = radius
    else:
        within_radius = int(kth_distance)
        closer_radius = within_radius - 1
    return _PivotRadiusWindow(
        within_radius=within_radius,
        closer_radius=closer_radius,
        closer_left=int(
            np.searchsorted(
                pivot_positions,
                pivot_position - closer_radius,
                side="left",
            )
        ),
        closer_right=int(
            np.searchsorted(
                pivot_positions,
                pivot_position + closer_radius,
                side="right",
            )
        ),
        within_left=int(
            np.searchsorted(
                pivot_positions,
                pivot_position - within_radius,
                side="left",
            )
        ),
        within_right=int(
            np.searchsorted(
                pivot_positions,
                pivot_position + within_radius,
                side="right",
            )
        ),
        future_closer_end=pivot_position + closer_radius,
        future_within_end=pivot_position + within_radius,
    )


def _is_stable_confirmation(
    context: _ConfirmationContext,
    bound: int,
    window: _PivotRadiusWindow,
    raw_sigma: float,
    sigma_min: float,
    sigma_max: float,
) -> bool:
    """Whether confirmation ``bound`` already makes the pivot's sigma stable."""
    prefix_end = bound + 1
    confirmed_neighbors = bound
    if context.pivot_confirmations[bound] == context.pivot_confirmations[0]:
        # Initial-orientation replay may confirm several pivots
        # atomically. The last replayed pivot's internal confirmation
        # is hidden by that watermark, but its successor must still be
        # at least ``pivot_spacing`` candles later.
        first_future_pivot_position = int(context.pivot_positions[bound]) + context.pivot_spacing
    else:
        first_future_pivot_position = int(context.pivot_confirmations[bound]) + 1
    has_future = first_future_pivot_position <= context.last_future_pivot_position
    confirmed_rank = min(context.neighbors, confirmed_neighbors)
    confirmed_closer = max(
        0,
        min(prefix_end, window.closer_right) - window.closer_left - 1,
    )
    confirmed_within = max(
        0,
        min(prefix_end, window.within_right) - window.within_left - 1,
    )
    last_future_closer_position = min(
        context.last_future_pivot_position,
        window.future_closer_end,
    )
    future_closer = (
        0
        if last_future_closer_position < first_future_pivot_position
        else (last_future_closer_position - first_future_pivot_position) // context.pivot_spacing
        + 1
    )
    all_future_within = (
        not has_future or context.last_future_pivot_position <= window.future_within_end
    )

    if raw_sigma >= sigma_max:
        prefix_matches = confirmed_neighbors == 0 or confirmed_closer < confirmed_rank
        suffix_matches = (
            future_closer == 0
            if confirmed_neighbors == 0
            else confirmed_closer + future_closer < context.neighbors
        )
        return prefix_matches and suffix_matches
    if raw_sigma <= sigma_min:
        return (
            confirmed_neighbors > 0
            and confirmed_within >= confirmed_rank
            and (confirmed_neighbors >= context.neighbors or all_future_within)
        )
    return (
        confirmed_neighbors > 0
        and confirmed_closer < confirmed_rank <= confirmed_within
        and confirmed_closer + future_closer < context.neighbors
        and (confirmed_neighbors >= context.neighbors or all_future_within)
    )


def _first_stable_confirmation(
    context: _ConfirmationContext,
    pivot_index: int,
    window: _PivotRadiusWindow,
    raw_sigma: float,
    sigma_min: float,
    sigma_max: float,
) -> int:
    """First confirmation bound whose stability predicate holds."""
    # Prefixes are evaluated only after complete confirmation groups. The
    # stability predicate is monotone because each group removes suffixes
    # from the same finite set of possible continuations.
    left = int(np.searchsorted(context.confirmation_group_ends, pivot_index, side="left"))
    right = context.confirmation_group_ends.size
    while left < right:
        middle = (left + right) // 2
        if _is_stable_confirmation(
            context,
            int(context.confirmation_group_ends[middle]),
            window,
            raw_sigma,
            sigma_min,
            sigma_max,
        ):
            right = middle
        else:
            left = middle + 1
    return left


def _compute_knn_pivot_sigma_availability(
    pivot_indices: NDArray[np.integer],
    known_at_positions: NDArray[np.integer],
    neighbors: int,
    alpha: float,
    sigma_min_candles: float,
    sigma_candles: float,
    n: int,
) -> NDArray[np.int64]:
    """Absolute availability position of each k-NN pivot bandwidth.

    At each atomically complete confirmation group, the possible effective
    k-th-neighbor distances include every confirmable finite suffix of the
    remaining frame. Successive Zigzag pivots need at least five slope
    observations and are therefore at least six candles apart. The bandwidth
    settles once every possible clipped sigma equals its final value. Otherwise
    it is knowable only at the frame boundary.
    """
    pivot_count = pivot_indices.size
    availability = np.full(pivot_count, n, dtype=np.int64)
    if pivot_count == 0:
        return availability

    pivot_positions = pivot_indices.astype(np.int64, copy=False)
    pivot_confirmations = known_at_positions[pivot_positions]
    confirmation_group_ends = _segment_ends(pivot_confirmations)
    pivot_spacing = _ZIGZAG_MIN_CONFIRMATION_SLOPES + 1
    last_future_pivot_position = n - pivot_spacing
    kth_distances = (
        np.full(1, np.inf)
        if pivot_count == 1
        else _compute_pivot_kth_neighbor_distances(
            pivot_positions.astype(float),
            neighbors,
        )
    )
    sigma_min = min(float(sigma_min_candles), float(sigma_candles))
    sigma_max = float(sigma_candles)
    alpha_value = float(alpha)
    context = _ConfirmationContext(
        pivot_positions=pivot_positions,
        pivot_confirmations=pivot_confirmations,
        confirmation_group_ends=confirmation_group_ends,
        pivot_spacing=pivot_spacing,
        last_future_pivot_position=last_future_pivot_position,
        neighbors=neighbors,
    )
    for i, (pivot_position, kth_distance) in enumerate(
        zip(pivot_positions, kth_distances, strict=False)
    ):
        raw_sigma = alpha_value * kth_distance
        window = _pivot_radius_window(
            alpha_value,
            raw_sigma,
            sigma_min,
            sigma_max,
            pivot_positions,
            int(pivot_position),
            kth_distance,
            n,
        )
        left = _first_stable_confirmation(
            context,
            i,
            window,
            raw_sigma,
            sigma_min,
            sigma_max,
        )
        if left < confirmation_group_ends.size:
            bound = int(confirmation_group_ends[left])
            availability[i] = pivot_confirmations[bound]
    return availability


def _validate_pivot_mask(
    mask: Sequence[bool] | NDArray[np.bool_] | None,
    name: str,
    raw_idx: NDArray[np.int64],
) -> NDArray[np.bool_]:
    if mask is None:
        return np.zeros(raw_idx.size, dtype=bool)
    arr = np.asarray(mask)
    if arr.shape != raw_idx.shape:
        raise ValueError(f"Invalid {name} shape {arr.shape}: must be {raw_idx.shape}")
    if arr.dtype != np.bool_:
        raise ValueError(f"Invalid {name} dtype {arr.dtype}: must be bool")
    return arr


def _sanitize_pivot_masks(
    imputation_dependency_mask: Sequence[bool] | NDArray[np.bool_] | None,
    imputation_leading_stable_mask: Sequence[bool] | NDArray[np.bool_] | None,
    raw_idx: NDArray[np.int64],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Validate both imputation pivot masks against the requested indices."""
    return (
        _validate_pivot_mask(imputation_dependency_mask, "imputation_dependency_mask", raw_idx),
        _validate_pivot_mask(
            imputation_leading_stable_mask, "imputation_leading_stable_mask", raw_idx
        ),
    )


def _rolling_pivot_base(
    known_at_positions: NDArray[np.int64], fill_radius: int, n: int
) -> NDArray[np.int64]:
    """Widen each row's availability to its Gaussian fill window."""
    return (
        pd.Series(known_at_positions)
        .rolling(window=2 * min(fill_radius, n - 1) + 1, center=True, min_periods=1)
        .max()
        .to_numpy(dtype=np.int64)
    )


def _pivot_weight_availability(
    idx: NDArray[np.int64], known_at_positions: NDArray[np.int64], n: int
) -> NDArray[np.int64]:
    """Map every pivot to the next pivot's confirmation, terminal pivot to ``n``."""
    weight_availability = np.empty(idx.size, dtype=np.int64)
    weight_availability[:-1] = known_at_positions[idx[1:]]
    weight_availability[-1] = n
    return weight_availability


def _adaptive_band_settings(label_weighting: dict[str, Any], fill_radius: int) -> tuple[bool, bool]:
    """Report whether adaptive-kNN bands and pure uniform-Gaussian pivots apply."""
    adaptive_knn = (
        fill_radius > 0
        and label_weighting["fill_bandwidth"] == FILL_BANDWIDTHS[1]  # "knn"
        and float(label_weighting["fill_sigma_min_candles"])
        < float(label_weighting["fill_sigma_candles"])
    )
    uniform_gaussian = (
        label_weighting["strategy"] == WEIGHT_STRATEGIES[1]  # "uniform"
        and label_weighting["fill_method"] == FILL_METHODS[2]  # "gaussian"
    )
    return adaptive_knn, uniform_gaussian


def _leading_stable_release(
    leading_stable_mask: NDArray[np.bool_],
    order: NDArray[np.intp],
    idx_size: int,
    stable_release_index: int,
    weight_availability: NDArray[np.int64],
) -> int | None:
    """Return the release index when leading-stable pivots form an identity prefix."""
    if not (
        leading_stable_mask.any()
        and idx_size == weight_availability.size
        and np.array_equal(order, np.arange(idx_size))
        and 0 <= stable_release_index < weight_availability.size
    ):
        return None
    # Prefix max (not weight_availability[stable_release_index]) stays
    # leak-free if availability is non-monotone, at worst deferring
    # later; guarded to identity order (contiguous prefix run).
    return int(np.max(weight_availability[: stable_release_index + 1]))


def _pivot_availability_with_dependencies(
    band_weight_availability: NDArray[np.int64],
    weight_availability: NDArray[np.int64],
    dependency_mask: NDArray[np.bool_],
    leading_stable_mask: NDArray[np.bool_],
    sigma_availability: NDArray[np.int64] | None,
    order: NDArray[np.intp],
    raw_idx_size: int,
    stable_release_index: int,
    n: int,
) -> NDArray[np.int64]:
    """Fold sigma and imputation dependencies into each pivot's availability."""
    avail_pivot = band_weight_availability.copy()
    if sigma_availability is not None:
        np.maximum(avail_pivot, sigma_availability, out=avail_pivot)
    avail_pivot[dependency_mask] = n
    release = _leading_stable_release(
        leading_stable_mask, order, raw_idx_size, stable_release_index, weight_availability
    )
    if release is not None:
        avail_pivot[leading_stable_mask] = release
    return avail_pivot


def _apply_gaussian_bands(
    base: NDArray[np.int64],
    idx: NDArray[np.int64],
    avail_pivot: NDArray[np.int64],
    band_weight_availability: NDArray[np.int64],
    dependency_mask: NDArray[np.bool_],
    leading_stable_mask: NDArray[np.bool_],
    fill_radius: int,
    n: int,
) -> None:
    """Spread each pivot's Gaussian band over its causal radius in-place."""
    if fill_radius <= 0:
        return
    for (
        pivot_pos,
        pivot_avail,
        weight_avail,
        pivot_dependency,
        pivot_leading,
    ) in zip(
        idx.tolist(),
        avail_pivot.tolist(),
        band_weight_availability.tolist(),
        dependency_mask.tolist(),
        leading_stable_mask.tolist(),
        strict=False,
    ):
        # A leading-run pivot imputes to 0.0 (zero bump): its own row is
        # released above; it spreads no band.
        if pivot_leading:
            continue
        # Skip pivots whose band weight never resolves in-frame
        # (weight_avail == n): their Gaussian bump is zero. Exception: an
        # imputation-dependent pivot keeps the non-zero legacy default for
        # an all-non-finite metric, so its band must defer to n.
        if weight_avail >= n and not pivot_dependency:
            continue
        lo = max(0, pivot_pos - fill_radius)
        hi = min(n, pivot_pos + fill_radius + 1)
        np.maximum(base[lo:hi], pivot_avail, out=base[lo:hi])


def compute_label_weight_known_at_lookahead(
    known_at_lookahead: pd.Series,
    indices: Sequence[int] | NDArray[np.integer],
    fill_radius: int = 0,
    *,
    imputation_dependency_mask: Sequence[bool] | NDArray[np.bool_] | None = None,
    imputation_leading_stable_mask: Sequence[bool] | NDArray[np.bool_] | None = None,
    imputation_stable_release_index: int = -1,
    weighting_config: dict[str, Any] | None = None,
) -> pd.Series:
    """Per-row causal availability (in candles) of the label WEIGHT column.

    A metric-based pivot's weight is backfilled from the adjacent closing pivot,
    so it becomes computable at the next pivot's confirmation
    ``i_{k+1} == known_at_positions[indices[k+1]]``; the terminal pivot has no
    closing swing (weight 0 via ``_impute_weights``) and never resolves in-frame
    -> ``n``. A uniform pivot instead has a unit weight at its own label
    availability. With Gaussian fill, rows wait for label availability throughout
    ``[row-fill_radius, row+fill_radius]`` because unconfirmed pivots can change
    their weights. They also wait for contributing pivots' metric weights;
    zero terminal-pivot weights add no dependency. The causal purge uses
    ``max(label, weight)`` availability.

    For adaptive k-NN bandwidths a pivot's band additionally waits until every
    confirmable finite suffix of the frame yields the same clipped sigma --
    jointly over geometry and the effective rank ``min(k, pivot_count - 1)`` --
    evaluated only at atomically complete confirmation groups; this tracks when
    the final-frame sigma is knowable, not merely computable from a prefix, and
    is ``n`` absent such proof. Under pure-Gaussian ``uniform`` weighting every
    bump is bounded by the unit pivot weight, so pivot centers keep their own
    label availability (fixed, constant-clipped, adaptive), while adaptive
    off-center bands still wait for the pivot confirmation and sigma. Other
    strategies and additive fills keep their existing competing-band
    dependencies.

    The imputation masks (``imputation_dependency_mask``,
    ``imputation_leading_stable_mask``, ``imputation_stable_release_index``)
    come from :func:`compute_label_weight_imputation_dependency_mask`.
    Dependency pivots and their Gaussian bands wait for the frame boundary;
    leading-stable pivots are released over
    ``weight_availability[: imputation_stable_release_index + 1]``, folded via
    ``max`` with each pivot's own label availability, with their zero-weight
    bands skipped. The release applies only in the identity-order case (no
    dropped pivot) where the run is a contiguous prefix.
    """
    n = len(known_at_lookahead)
    positions, known_at_lookahead_values = _sanitize_known_at_lookahead(known_at_lookahead)
    if n == 0:
        return pd.Series(positions, index=known_at_lookahead.index, dtype=np.int64)
    known_at_positions = positions + known_at_lookahead_values
    raw_idx = np.asarray(indices, dtype=int)

    raw_dependency_mask, raw_leading_stable_mask = _sanitize_pivot_masks(
        imputation_dependency_mask, imputation_leading_stable_mask, raw_idx
    )
    valid_mask = (raw_idx >= 0) & (raw_idx < n)
    idx = raw_idx[valid_mask]
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    dependency_mask = raw_dependency_mask[valid_mask][order]
    leading_stable_mask = raw_leading_stable_mask[valid_mask][order]
    base = known_at_positions.copy()
    if idx.size:
        if fill_radius > 0:
            base = _rolling_pivot_base(known_at_positions, fill_radius, n)
        weight_availability = _pivot_weight_availability(idx, known_at_positions, n)
        label_weighting = {
            **DEFAULTS_LABEL_WEIGHTING,
            **(weighting_config or {}),
        }
        adaptive_knn, uniform_gaussian = _adaptive_band_settings(label_weighting, fill_radius)
        band_weight_availability = (
            known_at_positions[idx].copy() if uniform_gaussian else weight_availability
        )
        sigma_availability = None
        if adaptive_knn:
            sigma_availability = _compute_knn_pivot_sigma_availability(
                idx,
                known_at_positions,
                label_weighting["fill_bandwidth_neighbors"],
                label_weighting["fill_bandwidth_alpha"],
                label_weighting["fill_sigma_min_candles"],
                label_weighting["fill_sigma_candles"],
                n,
            )
        avail_pivot = _pivot_availability_with_dependencies(
            band_weight_availability,
            weight_availability,
            dependency_mask,
            leading_stable_mask,
            sigma_availability,
            order,
            raw_idx.size,
            imputation_stable_release_index,
            n,
        )
        base[idx] = np.maximum(base[idx], avail_pivot)
        _apply_gaussian_bands(
            base,
            idx,
            avail_pivot,
            band_weight_availability,
            dependency_mask,
            leading_stable_mask,
            fill_radius,
            n,
        )
        if uniform_gaussian:
            base[idx] = np.maximum(
                known_at_positions[idx],
                band_weight_availability,
            )
    base = np.clip(base, positions, n)
    return pd.Series(base - positions, index=known_at_lookahead.index, dtype=np.int64)


def get_callable_sha256(fn: Callable[..., Any]) -> str:
    if not callable(fn):
        raise ValueError(f"Invalid fn value {type(fn).__name__!r}: must be callable")
    code = getattr(fn, "__code__", None)
    if code is None and isinstance(fn, functools.partial):
        fn = fn.func
        code = getattr(fn, "__code__", None)
        if code is None and hasattr(fn, "__func__"):
            code = getattr(fn.__func__, "__code__", None)
    if code is None and hasattr(fn, "__func__"):
        code = getattr(fn.__func__, "__code__", None)
    if code is None and hasattr(fn, "__call__"):  # noqa: B004 - Check attribute visibility.
        code = getattr(fn.__call__, "__code__", None)
    if code is None:
        raise ValueError(
            f"Invalid fn value: unable to retrieve code object, got {type(fn).__name__!r}"
        )
    return hashlib.sha256(code.co_code).hexdigest()


_SCIENTIFIC_THRESHOLD_HIGH = 1e12
_SCIENTIFIC_THRESHOLD_LOW = 1e-6


@lru_cache(maxsize=_CACHE_MAXSIZE_LARGE)
def format_number(value: float, significant_digits: int = 5) -> str:
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        value = float(value)

    if np.isposinf(value):
        return "+∞"
    if np.isneginf(value):
        return "-∞"
    if np.isnan(value):
        return "NaN"

    abs_value = abs(value)

    if abs_value >= _SCIENTIFIC_THRESHOLD_HIGH or (0 < abs_value <= _SCIENTIFIC_THRESHOLD_LOW):
        return f"{value:.{significant_digits - 1}e}"

    if abs_value == 0:
        return "0"

    magnitude = math.floor(math.log10(abs_value))
    precision = significant_digits - 1 - magnitude

    if precision < 0:
        factor = 10 ** (-precision)
        rounded = round(value / factor) * factor
        return f"{rounded:.0f}"

    formatted = f"{value:.{precision}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted


_MAX_STR_LEN = 50
_MAX_ITEMS = 10
_MAX_DEPTH = 2


class _FormatContext:
    __slots__ = ("quote_strings", "seen", "sig_digits")

    def __init__(self, quote_strings: bool, sig_digits: int):
        self.quote_strings = quote_strings
        self.sig_digits = sig_digits
        self.seen: set[int] = set()


@singledispatch
def _format_value(value: Any, ctx: _FormatContext, depth: int) -> str:
    return repr(value)


@_format_value.register(type(None))
def _(value: None, ctx: _FormatContext, depth: int) -> str:
    return "None"


@_format_value.register(bool)
def _(value: bool, ctx: _FormatContext, depth: int) -> str:
    return str(value)


@_format_value.register(int)
def _(value: int, ctx: _FormatContext, depth: int) -> str:
    return format_number(float(value), significant_digits=ctx.sig_digits)


@_format_value.register(float)
def _(value: float, ctx: _FormatContext, depth: int) -> str:
    return format_number(value, significant_digits=ctx.sig_digits)


@_format_value.register(np.integer)
def _(value: np.integer, ctx: _FormatContext, depth: int) -> str:
    return format_number(float(value), significant_digits=ctx.sig_digits)


@_format_value.register(np.floating)
def _(value: np.floating, ctx: _FormatContext, depth: int) -> str:
    return format_number(float(value), significant_digits=ctx.sig_digits)


@_format_value.register(np.bool_)
def _(value: np.bool_, ctx: _FormatContext, depth: int) -> str:
    return str(bool(value))


@_format_value.register(str)
def _(value: str, ctx: _FormatContext, depth: int) -> str:
    escaped = (
        value.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    )
    if len(escaped) > _MAX_STR_LEN:
        escaped = escaped[:_MAX_STR_LEN] + "..."
    if ctx.quote_strings:
        escaped = escaped.replace("'", "\\'")
        return f"'{escaped}'"
    return escaped


@_format_value.register(list)
def _(value: list, ctx: _FormatContext, depth: int) -> str:
    return _format_collection(value, ctx, depth, ("[", "]"), "[]")


@_format_value.register(tuple)
def _(value: tuple, ctx: _FormatContext, depth: int) -> str:
    return _format_collection(value, ctx, depth, ("(", ")"), "()", trailing_comma=True)


@_format_value.register(set)
def _(value: set, ctx: _FormatContext, depth: int) -> str:
    return _format_collection(value, ctx, depth, ("{", "}"), "set()")


@_format_value.register(dict)
def _(value: dict, ctx: _FormatContext, depth: int) -> str:
    obj_id = id(value)
    if obj_id in ctx.seen:
        return "{<circular>}"
    if depth >= _MAX_DEPTH:
        return "{...}"
    if not value:
        return "{}"
    ctx.seen.add(obj_id)
    sep = ": " if ctx.quote_strings else "="
    items = [
        f"{k}{sep}{_format_value(v, ctx, depth + 1)}" for k, v in list(value.items())[:_MAX_ITEMS]
    ]
    if len(value) > _MAX_ITEMS:
        items.append(f"...+{len(value) - _MAX_ITEMS}")
    ctx.seen.discard(obj_id)
    return f"{{{', '.join(items)}}}"


@_format_value.register(np.ndarray)
def _(value: np.ndarray, ctx: _FormatContext, depth: int) -> str:
    return f"array{value.shape}"


def _format_collection(
    value: list | tuple | set,
    ctx: _FormatContext,
    depth: int,
    brackets: tuple[str, str],
    empty: str,
    trailing_comma: bool = False,
) -> str:
    if not value:
        return empty
    obj_id = id(value)
    if obj_id in ctx.seen:
        return f"{brackets[0]}<circular>{brackets[1]}"
    if depth >= _MAX_DEPTH:
        return f"{brackets[0]}...{brackets[1]}"
    ctx.seen.add(obj_id)
    items_iter = sorted(value, key=str) if isinstance(value, set) else value
    items = [_format_value(v, ctx, depth + 1) for v in list(items_iter)[:_MAX_ITEMS]]
    if len(value) > _MAX_ITEMS:
        items.append(f"...+{len(value) - _MAX_ITEMS}")
    content = ", ".join(items)
    if trailing_comma and len(value) == 1 and len(items) == 1:
        content += ","
    ctx.seen.discard(obj_id)
    return f"{brackets[0]}{content}{brackets[1]}"


_FORMAT_STYLES: Final[tuple[Literal["dict", "params"], ...]] = ("dict", "params")
_FORMAT_STYLE_DICT: Final[Literal["dict"]] = _FORMAT_STYLES[0]  # "dict"
_FORMAT_STYLE_PARAMS: Final[Literal["params"]] = _FORMAT_STYLES[1]  # "params"


def format_dict(
    d: dict[str, Any],
    style: Literal["dict", "params"] = _FORMAT_STYLE_DICT,
    significant_digits: int = 5,
) -> str:
    if not d:
        return "{}" if style == _FORMAT_STYLE_DICT else ""

    ctx = _FormatContext(quote_strings=(style == _FORMAT_STYLE_DICT), sig_digits=significant_digits)
    sep = ": " if style == _FORMAT_STYLE_DICT else "="
    items = [f"{k}{sep}{_format_value(v, ctx, 0)}" for k, v in d.items()]
    joined = ", ".join(items)

    return f"{{{joined}}}" if style == _FORMAT_STYLE_DICT else joined


@lru_cache(maxsize=_CACHE_MAXSIZE_LARGE)
def calculate_min_extrema(
    length: int, fit_live_predictions_candles: int, min_extrema: int = 2
) -> int:
    return int(round(length / fit_live_predictions_candles) * min_extrema)


def calculate_n_extrema(series: pd.Series) -> int:
    return sp.signal.find_peaks(-series)[0].size + sp.signal.find_peaks(series)[0].size


def top_log_return(
    dataframe: pd.DataFrame,
    period: int,
    *,
    logger: Logger | None = None,
) -> pd.Series:
    """Log return relative to the maximum close over the previous ``period`` bars.

    Excludes the current bar: ``log(close / previous_rolling_max)``. Negative
    below that reference, zero at it, and positive on an upside breakout.
    """
    if period < 1:
        raise ValueError(f"Invalid period value {period!r}: must be >= 1")

    previous_close_top = dataframe.get("close").rolling(period, min_periods=period).max().shift(1)

    return safe_log_ratio(
        dataframe.get("close"),
        previous_close_top,
        context="top_log_return",
        logger=logger,
    )


def bottom_log_return(
    dataframe: pd.DataFrame,
    period: int,
    *,
    logger: Logger | None = None,
) -> pd.Series:
    """Log return relative to the minimum close over the previous ``period`` bars.

    Excludes the current bar: ``log(close / previous_rolling_min)``. Positive
    above that reference, zero at it, and negative on a downside breakout.
    """
    if period < 1:
        raise ValueError(f"Invalid period value {period!r}: must be >= 1")

    previous_close_bottom = (
        dataframe.get("close").rolling(period, min_periods=period).min().shift(1)
    )

    return safe_log_ratio(
        dataframe.get("close"),
        previous_close_bottom,
        context="bottom_log_return",
        logger=logger,
    )


def price_retracement_percent(
    dataframe: pd.DataFrame,
    period: int,
    *,
    logger: Logger | None = None,
) -> pd.Series:
    """Normalized log-scale position of close within rolling high/low range.

    Formula: ``log(close / low) / log(high / low)``. Returns 0 at bottom, 1
    at top, 0.5 at geometric (not arithmetic) midpoint; e.g. range [100,
    200] has midpoint at ~141.
    """
    if period < 1:
        raise ValueError(f"Invalid period value {period!r}: must be >= 1")

    previous_close_low = dataframe.get("close").rolling(period, min_periods=period).min().shift(1)
    previous_close_high = dataframe.get("close").rolling(period, min_periods=period).max().shift(1)
    denominator = safe_log_ratio(
        previous_close_high,
        previous_close_low,
        context="price_retracement_percent:denominator",
        logger=logger,
    )
    numerator = safe_log_ratio(
        dataframe.get("close"),
        previous_close_low,
        context="price_retracement_percent:numerator",
        logger=logger,
    )
    result = safe_divide(
        numerator,
        denominator,
        fallback=np.nan,
        context="price_retracement_percent",
        logger=logger,
    )
    return result.where(~np.isclose(denominator, 0.0), 0.0)


# VWAP bands
def vwapb(
    dataframe: pd.DataFrame, window: int = 20, std_factor: float = 1.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    vwap = qtpylib.rolling_vwap(dataframe, window=window)
    rolling_std = vwap.rolling(window=window, min_periods=window).std(ddof=1)
    vwap_low = vwap - (rolling_std * std_factor)
    vwap_high = vwap + (rolling_std * std_factor)
    return vwap_low, vwap, vwap_high


def calculate_zero_lag(series: pd.Series, period: int) -> pd.Series:
    """Applies a zero lag filter to reduce MA lag."""
    lag = max((period - 1) / 2, 0)
    if lag == 0:
        return series
    return 2 * series - series.shift(int(lag))


MA_MODES: Final[tuple[str, ...]] = ("sma", "ema", "wma", "dema", "tema", "trima", "kama", "t3")
PRICE_MODES: Final[tuple[str, ...]] = ("average", "median", "typical", "weighted-close", "close")


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_ma_fn(
    mamode: str,
) -> Callable[[pd.Series | NDArray[np.floating], int], pd.Series | NDArray[np.floating]]:
    mamodes: dict[
        str,
        Callable[[pd.Series | NDArray[np.floating], int], pd.Series | NDArray[np.floating]],
    ] = {
        MA_MODES[0]: ta.SMA,  # "sma"
        MA_MODES[1]: ta.EMA,  # "ema"
        MA_MODES[2]: ta.WMA,  # "wma"
        MA_MODES[3]: ta.DEMA,  # "dema"
        MA_MODES[4]: ta.TEMA,  # "tema"
        MA_MODES[5]: ta.TRIMA,  # "trima"
        MA_MODES[6]: ta.KAMA,  # "kama"
        MA_MODES[7]: ta.T3,  # "t3"
    }
    return mamodes.get(mamode, mamodes[MA_MODES[0]])  # "sma"


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_zl_ma_fn(
    mamode: str,
) -> Callable[[pd.Series | NDArray[np.floating], int], pd.Series | NDArray[np.floating]]:
    ma_fn = get_ma_fn(mamode)
    return lambda series, timeperiod: ma_fn(
        calculate_zero_lag(series, timeperiod), timeperiod=timeperiod
    )


def zlema(series: pd.Series, period: int) -> pd.Series:
    """Ehlers' Zero Lag EMA."""
    lag = max((period - 1) / 2, 0)
    alpha = 2 / (period + 1)
    zl_series = 2 * series - series.shift(int(lag))
    return zl_series.ewm(alpha=alpha, adjust=False).mean()


def _fractal_dimension(
    highs: NDArray[np.floating], lows: NDArray[np.floating], period: int
) -> float:
    """Fractal dimension from Ehlers' normalized half-window ranges.

    Each half-window range is divided by ``period / 2`` and the full-window
    range by ``period``. Their lengths cancel to a factor two in the range
    ratio. Degenerate zero ranges use dimension one; finite dimensions are
    clipped to ``[1, 2]``.
    Reference: https://www.mesasoftware.com/papers/FRAMA.pdf
    """
    if period % 2 != 0 or period < 2:
        raise ValueError(f"Invalid period value {period!r}: must be an even integer >= 2")

    half_period = period // 2

    H1 = np.max(highs[:half_period])
    L1 = np.min(lows[:half_period])

    H2 = np.max(highs[half_period:])
    L2 = np.min(lows[half_period:])

    H3 = np.max(highs)
    L3 = np.min(lows)

    HL1 = H1 - L1
    HL2 = H2 - L2
    HL3 = H3 - L3

    if (HL1 + HL2) == 0 or HL3 == 0:
        return 1.0

    # Normalizing the half/full window lengths adds log2(2) to the log ratio.
    D = 1.0 + (np.log(HL1 + HL2) - np.log(HL3)) / np.log(2)
    return np.clip(D, 1.0, 2.0)


def frama(df: pd.DataFrame, period: int = 16, zero_lag: bool = False) -> pd.Series:
    """Fractal adaptive moving average using normalized ranges.

    Filter closes, seed with their first-period mean at ``period - 1``, and
    estimate each dimension from the preceding ``period`` candles. Optional
    zero lag preprocesses highs, lows and closes before these operations.
    See :func:`_fractal_dimension` for the normalized dimension.
    """
    if period % 2 != 0:
        raise ValueError(f"Invalid period value {period!r}: must be even")

    n = len(df)

    highs = df.get("high")
    lows = df.get("low")
    closes = df.get("close")

    if zero_lag:
        highs = calculate_zero_lag(highs, period=period)
        lows = calculate_zero_lag(lows, period=period)
        closes = calculate_zero_lag(closes, period=period)

    fd = pd.Series(np.nan, index=closes.index)
    for i in range(period, n):
        window_highs = highs.iloc[i - period : i]
        window_lows = lows.iloc[i - period : i]
        fd.iloc[i] = _fractal_dimension(window_highs.to_numpy(), window_lows.to_numpy(), period)

    alpha = np.exp(-4.6 * (fd - 1)).clip(0.01, 1)

    frama = pd.Series(np.nan, index=closes.index)
    frama.iloc[period - 1] = closes.iloc[:period].mean()
    for i in range(period, n):
        if pd.isna(frama.iloc[i - 1]) or pd.isna(alpha.iloc[i]):
            continue
        frama.iloc[i] = alpha.iloc[i] * closes.iloc[i] + (1 - alpha.iloc[i]) * frama.iloc[i - 1]

    return frama


def smma(series: pd.Series, period: int, zero_lag=False, offset=0) -> pd.Series:
    """
    SMoothed Moving Average (SMMA).

    https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=173&Name=Moving_Average_-_Smoothed
    """
    if period <= 0:
        raise ValueError(f"Invalid period value {period!r}: must be > 0")
    n = len(series)
    if n < period:
        return pd.Series(index=series.index, dtype=float)

    if zero_lag:
        series = calculate_zero_lag(series, period=period)

    alpha = 1.0 / period
    seeded = series.copy()
    sma_seed = seeded.iloc[:period].mean()
    seeded.iloc[: period - 1] = np.nan
    seeded.iloc[period - 1] = sma_seed
    smma = seeded.ewm(alpha=alpha, adjust=False).mean()

    if offset != 0:
        smma = smma.shift(offset)

    return smma


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_price_fn(pricemode: str) -> Callable[[pd.DataFrame], pd.Series]:
    pricemodes = {
        PRICE_MODES[0]: ta.AVGPRICE,  # "average"
        PRICE_MODES[1]: ta.MEDPRICE,  # "median"
        PRICE_MODES[2]: ta.TYPPRICE,  # "typical"
        PRICE_MODES[3]: ta.WCLPRICE,  # "weighted-close"
        PRICE_MODES[4]: lambda df: df.get("close"),  # "close"
    }
    return pricemodes.get(pricemode, pricemodes[PRICE_MODES[4]])  # "close"


def ewo(
    dataframe: pd.DataFrame,
    ma1_length: int = 5,
    ma2_length: int = 34,
    pricemode: str = PRICE_MODES[4],  # "close"
    mamode: str = MA_MODES[0],  # "sma"
    zero_lag: bool = False,
    normalize: bool = False,
    *,
    logger: Logger | None = None,
) -> pd.Series:
    """
    Calculate the Elliott Wave Oscillator (EWO) using two moving averages.
    """
    prices = get_price_fn(pricemode)(dataframe)

    if zero_lag:
        if mamode == MA_MODES[1]:  # "ema"

            def ma_fn(series, timeperiod):
                return zlema(series, period=timeperiod)
        else:
            ma_fn = get_zl_ma_fn(mamode)
    else:
        ma_fn = get_ma_fn(mamode)

    ma1 = ma_fn(prices, timeperiod=ma1_length)
    ma2 = ma_fn(prices, timeperiod=ma2_length)
    madiff = ma1 - ma2
    if normalize:
        madiff = (
            safe_divide(
                madiff,
                prices,
                context="ewo:normalize",
                logger=logger,
            )
            * 100.0
        )
    return madiff


def alligator(
    df: pd.DataFrame,
    jaw_period: int = 13,
    teeth_period: int = 8,
    lips_period: int = 5,
    jaw_shift: int = 8,
    teeth_shift: int = 5,
    lips_shift: int = 3,
    pricemode: str = PRICE_MODES[1],  # "median"
    zero_lag: bool = False,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Bill Williams' Alligator indicator lines.
    """
    prices = get_price_fn(pricemode)(df)

    jaw = smma(prices, period=jaw_period, zero_lag=zero_lag, offset=jaw_shift)
    teeth = smma(prices, period=teeth_period, zero_lag=zero_lag, offset=teeth_shift)
    lips = smma(prices, period=lips_period, zero_lag=zero_lag, offset=lips_shift)

    return jaw, teeth, lips


def find_fractals(df: pd.DataFrame, period: int = 2) -> tuple[list[int], list[int]]:
    n = len(df)
    if n < 2 * period + 1:
        return [], []

    highs = df.get("high").to_numpy()
    lows = df.get("low").to_numpy()

    indices = df.index.tolist()

    fractal_highs = []
    fractal_lows = []

    for i in range(period, n - period):
        is_high_fractal = all(
            highs[i] > highs[i - j] and highs[i] > highs[i + j] for j in range(1, period + 1)
        )
        is_low_fractal = all(
            lows[i] < lows[i - j] and lows[i] < lows[i + j] for j in range(1, period + 1)
        )

        if is_high_fractal:
            fractal_highs.append(indices[i])
        if is_low_fractal:
            fractal_lows.append(indices[i])

    return fractal_highs, fractal_lows


def calculate_quantile(values: NDArray[np.floating], value: float) -> float:
    """Return the quantile (0-1) of value within values.

    Uses percentileofscore(kind='mean') for unbiased estimation.
    Returns np.nan if values is empty. NaN values are ignored.
    """
    if values.size == 0:
        return np.nan

    return percentileofscore(values, value, kind="mean", nan_policy="omit") / 100.0


class TrendDirection(IntEnum):
    NEUTRAL = 0
    UP = 1
    DOWN = -1


ZigzagTuple = tuple[
    list[int],
    list[float],
    list[TrendDirection],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
]


@dataclass(frozen=True, slots=True)
class ZigzagResult:
    indices: list[int]
    values_log: list[float]
    directions: list[TrendDirection]
    amplitudes: list[float]
    amplitude_threshold_ratios: list[float]
    volume_rates: list[float]
    speeds: list[float]
    efficiency_ratios: list[float]
    volume_weighted_efficiency_ratios: list[float]
    known_at_positions: NDArray[np.integer]

    def as_tuple(self) -> ZigzagTuple:
        """Return the stable public tuple representation."""
        return (
            self.indices,
            self.values_log,
            self.directions,
            self.amplitudes,
            self.amplitude_threshold_ratios,
            self.volume_rates,
            self.speeds,
            self.efficiency_ratios,
            self.volume_weighted_efficiency_ratios,
        )


def _swing_candle_count(span: tuple[int, int]) -> float:
    """Number of candles inside a validated pivot span."""
    start_pos, end_pos = span
    return float(end_pos - start_pos - 1)


def _pivot_span(previous_pos: int, current_pos: int, n: int) -> tuple[int, int] | None:
    """Candle span of a pivot pair, or None when either position is out of range."""
    if previous_pos < 0 or current_pos < 0 or previous_pos >= n or current_pos >= n:
        return None
    return min(previous_pos, current_pos), max(previous_pos, current_pos) + 1


def _minmax_scale(values: list[float]) -> list[float]:
    """Scale finite values to [0, 1]; degenerate ranges collapse to 0.5.

    NaNs are ignored, but infinities are not handled: an infinite extremum makes
    the whole range non-finite. Returns the original list object when it holds no
    finite value, so callers must not mutate the result in place.
    """
    if not values:
        return values

    arr = np.asarray(values, dtype=float)
    valid_mask = np.isfinite(arr)
    if not valid_mask.any():
        return values

    min_val = np.nanmin(arr)
    max_val = np.nanmax(arr)
    range_val = max_val - min_val
    if range_val < 10 * np.finfo(float).eps:
        return [0.5 if np.isfinite(v) else np.nan for v in values]

    scaled_arr = (arr - min_val) / range_val
    return scaled_arr.tolist()


@dataclass
class _ZigzagScan:
    """Mutable state of one zigzag orientation and confirmation scan."""

    n: int
    natr_period: int
    thresholds: NDArray[np.floating]
    closes_log: NDArray[np.float64]
    highs_log: NDArray[np.float64]
    lows_log: NDArray[np.float64]
    volumes: NDArray[np.floating]
    natr_values: NDArray[np.floating]
    natr_warmup_end_pos: int
    known_at_positions: NDArray[np.integer]
    _volatility_quantile_cache: dict[int, float] = field(default_factory=dict)
    slope_ok_cache: dict[tuple[int, int, TrendDirection, float], bool] = field(default_factory=dict)
    indices: list[int] = field(default_factory=list)
    values_log: list[float] = field(default_factory=list)
    directions: list[TrendDirection] = field(default_factory=list)
    amplitudes: list[float] = field(default_factory=list)
    amplitude_threshold_ratios: list[float] = field(default_factory=list)
    volume_rates: list[float] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    efficiency_ratios: list[float] = field(default_factory=list)
    volume_weighted_efficiency_ratios: list[float] = field(default_factory=list)
    last_resolved_pos: int = -1
    latest_confirmation_pos: int = -1
    last_pivot_pos: int = -1
    candidate_pivot_pos: int = -1
    candidate_pivot_value_log: float = np.nan

    def _volatility_quantile(self, pos: int) -> float:
        """Backward-filled NATR quantile of the current value, cached per position."""
        if pos not in self._volatility_quantile_cache:
            pos_plus_1 = pos + 1
            start_pos = max(0, pos_plus_1 - self.natr_period)
            end_pos = min(pos_plus_1, self.n)
            if start_pos >= end_pos:
                self._volatility_quantile_cache[pos] = np.nan
            else:
                self._volatility_quantile_cache[pos] = float(
                    calculate_quantile(
                        self.natr_values[start_pos:end_pos],
                        self.natr_values[pos],
                    )
                )

        return self._volatility_quantile_cache[pos]

    def _slopes_ok_threshold(
        self, pos: int, min_threshold: float = 0.75, max_threshold: float = 0.95
    ) -> float:
        """Interpolate the confirmation threshold from the volatility quantile."""
        volatility_quantile = self._volatility_quantile(pos)
        if np.isnan(volatility_quantile):
            return midpoint(min_threshold, max_threshold)

        return float(max_threshold - (max_threshold - min_threshold) * volatility_quantile)

    def _update_candidate(self, pos: int, value_log: float) -> None:
        """Track the extreme candle seen so far for the current direction."""
        if 0 <= pos < self.n:
            self.candidate_pivot_pos = pos
            self.candidate_pivot_value_log = value_log

    def _reset_candidate(self) -> None:
        """Forget the candidate extreme after a pivot was accepted."""
        self.candidate_pivot_pos = -1
        self.candidate_pivot_value_log = np.nan

    def _pivot_metrics(
        self,
        *,
        previous_pos: int,
        previous_value_log: float,
        current_pos: int,
        current_value_log: float,
    ) -> tuple[float, float, float]:
        """Amplitude, amplitude/threshold ratio and speed between two pivots."""
        span = _pivot_span(previous_pos, current_pos, self.n)
        if span is None:
            return np.nan, np.nan, np.nan

        if not np.isfinite(previous_value_log) or not np.isfinite(current_value_log):
            return np.nan, np.nan, np.nan

        amplitude = abs(current_value_log - previous_value_log)
        if not (np.isfinite(amplitude) and amplitude >= 0):
            return np.nan, np.nan, np.nan

        start_pos, end_pos = span
        median_threshold_log = np.nanmedian(np.log1p(self.thresholds[start_pos:end_pos]))

        amplitude_threshold_ratio = (
            amplitude / median_threshold_log
            if np.isfinite(median_threshold_log) and median_threshold_log > 0
            else np.nan
        )

        duration = _swing_candle_count(span)
        speed = amplitude / duration if np.isfinite(duration) and duration > 0 else np.nan

        return (
            float(amplitude),
            float(amplitude_threshold_ratio),
            float(speed),
        )

    def _pivot_volume_rate(self, *, previous_pos: int, current_pos: int) -> float:
        """Average volume per candle divided by its median, NaN when unusable."""
        span = _pivot_span(previous_pos, current_pos, self.n)
        if span is None:
            return np.nan
        start_pos, end_pos = span

        duration = _swing_candle_count(span)
        if not np.isfinite(duration) or duration == 0:
            return np.nan

        avg_volume_per_candle = np.nansum(self.volumes[start_pos:end_pos]) / (end_pos - start_pos)
        median_volume = np.nanmedian(self.volumes[start_pos:end_pos])
        if (
            np.isfinite(avg_volume_per_candle)
            and avg_volume_per_candle >= 0
            and np.isfinite(median_volume)
            and median_volume > 0
        ):
            return float(avg_volume_per_candle / median_volume)
        return np.nan

    def _pivot_efficiency_ratio(self, *, previous_pos: int, current_pos: int) -> float:
        """Kaufman efficiency ratio of the price path between two pivots."""
        span = _pivot_span(previous_pos, current_pos, self.n)
        if span is None:
            return np.nan
        start_pos, end_pos = span
        if (end_pos - start_pos) < 2:
            return np.nan

        path_length = np.nansum(np.abs(np.diff(self.closes_log[start_pos:end_pos])))
        net_move = abs(self.closes_log[end_pos - 1] - self.closes_log[start_pos])

        if not (np.isfinite(path_length) and np.isfinite(net_move)):
            return np.nan
        if np.isclose(path_length, 0.0):
            return np.nan

        return float(net_move / path_length)

    def _pivot_volume_weighted_efficiency_ratio(
        self, *, previous_pos: int, current_pos: int
    ) -> float:
        """Efficiency ratio weighted by traded volume between two pivots."""
        span = _pivot_span(previous_pos, current_pos, self.n)
        if span is None:
            return np.nan
        start_pos, end_pos = span
        if (end_pos - start_pos) < 2:
            return np.nan

        volumes_slice = self.volumes[start_pos + 1 : end_pos]
        total_volume = np.nansum(volumes_slice)
        if not np.isfinite(total_volume) or np.isclose(total_volume, 0.0):
            return np.nan

        vw_close_diffs = np.diff(self.closes_log[start_pos:end_pos]) * (
            volumes_slice / total_volume
        )
        vw_path_length = np.nansum(np.abs(vw_close_diffs))
        vw_net_move = abs(np.nansum(vw_close_diffs))

        if not (np.isfinite(vw_path_length) and np.isfinite(vw_net_move)):
            return np.nan
        if np.isclose(vw_path_length, 0.0):
            return np.nan

        return float(vw_net_move / vw_path_length)

    def _slope_ok(
        self,
        pos: int,
        candidate_pivot_pos: int,
        direction: TrendDirection,
        min_slope: float,
    ) -> bool:
        """Whether one slope step confirms the direction, cached per step."""
        cache_key = (
            pos,
            candidate_pivot_pos,
            direction,
            min_slope,
        )

        if cache_key in self.slope_ok_cache:
            return self.slope_ok_cache[cache_key]

        if pos <= candidate_pivot_pos:
            self.slope_ok_cache[cache_key] = False
            return self.slope_ok_cache[cache_key]

        candidate_pivot_close_log = self.closes_log[candidate_pivot_pos]
        current_close_log = self.closes_log[pos]

        slope_close_log = (current_close_log - candidate_pivot_close_log) / (
            pos - candidate_pivot_pos
        )

        if direction == TrendDirection.UP:
            self.slope_ok_cache[cache_key] = slope_close_log > min_slope
        elif direction == TrendDirection.DOWN:
            self.slope_ok_cache[cache_key] = slope_close_log < -min_slope
        else:
            self.slope_ok_cache[cache_key] = False

        return self.slope_ok_cache[cache_key]

    def _is_pivot_confirmed(
        self,
        pos: int,
        candidate_pivot_pos: int,
        direction: TrendDirection,
        min_slope: float = np.finfo(float).eps,
    ) -> bool:
        """Whether the confirming slopes satisfy persistence and volatility limits."""
        start_pos = min(candidate_pivot_pos + 1, self.n)
        end_pos = min(pos + 1, self.n)
        n_slopes = max(0, end_pos - start_pos)

        if n_slopes < _ZIGZAG_MIN_CONFIRMATION_SLOPES:
            return False

        n_slopes_ok = 0
        for i in range(start_pos, end_pos):
            n_slopes_ok += self._slope_ok(
                pos=i,
                candidate_pivot_pos=candidate_pivot_pos,
                direction=direction,
                min_slope=min_slope,
            )

        for max_slopes, allowed_failures in _ZIGZAG_PERSISTENCE_LIMITS:
            if n_slopes <= max_slopes:
                if n_slopes - n_slopes_ok > allowed_failures:
                    return False
                break

        slopes_ok_threshold = self._slopes_ok_threshold(candidate_pivot_pos)

        return (n_slopes_ok / n_slopes) >= slopes_ok_threshold

    def _add_pivot(
        self,
        pos: int,
        value_log: float,
        direction: TrendDirection,
        confirmed_at_pos: int,
        resolve_through_pos: int,
    ) -> None:
        """Append a pivot and backfill the previous pivot's swing metrics."""
        # Monotonic confirmation watermark: a pivot replayed after the initial
        # orientation (scan restarts at initial_pivot_pos+1, before the
        # orientation confirmation candle i) must not claim availability earlier
        # than i, since its label depends on that orientation. Fold the latest
        # confirmation seen so far so ``known_at`` never understates it.
        confirmed_at_pos = max(
            confirmed_at_pos,
            resolve_through_pos,
            self.natr_warmup_end_pos,
            self.latest_confirmation_pos,
        )
        self.latest_confirmation_pos = confirmed_at_pos
        self.known_at_positions[self.last_resolved_pos + 1 : resolve_through_pos + 1] = (
            confirmed_at_pos
        )
        self.last_resolved_pos = max(self.last_resolved_pos, resolve_through_pos)
        if self.indices and pos == self.indices[-1]:
            return

        # These swing metrics are backfilled onto the previous pivot from the
        # adjacent closing pivot, confirmed at this pivot's ``known_at``. The weight
        # is therefore causally available one pivot later than its label;
        # ``compute_label_weight_known_at_lookahead`` derives that lag so the causal
        # purge masks weights on max(label, weight) availability.
        if (
            self.values_log
            and self.last_pivot_pos >= 0
            and len(self.values_log) == len(self.amplitudes)
        ):
            (
                amplitude,
                amplitude_threshold_ratio,
                speed,
            ) = self._pivot_metrics(
                previous_pos=self.last_pivot_pos,
                previous_value_log=self.values_log[-1],
                current_pos=pos,
                current_value_log=value_log,
            )
            volume_rate = self._pivot_volume_rate(
                previous_pos=self.last_pivot_pos,
                current_pos=pos,
            )
            efficiency_ratio = self._pivot_efficiency_ratio(
                previous_pos=self.last_pivot_pos,
                current_pos=pos,
            )
            volume_weighted_efficiency_ratio = self._pivot_volume_weighted_efficiency_ratio(
                previous_pos=self.last_pivot_pos,
                current_pos=pos,
            )

            self.amplitudes[-1] = amplitude
            self.amplitude_threshold_ratios[-1] = amplitude_threshold_ratio
            self.volume_rates[-1] = volume_rate
            self.speeds[-1] = speed
            self.efficiency_ratios[-1] = efficiency_ratio
            self.volume_weighted_efficiency_ratios[-1] = volume_weighted_efficiency_ratio

        self.indices.append(pos)
        self.values_log.append(value_log)
        self.directions.append(direction)

        self.amplitudes.append(np.nan)
        self.amplitude_threshold_ratios.append(np.nan)
        self.volume_rates.append(np.nan)
        self.speeds.append(np.nan)
        self.efficiency_ratios.append(np.nan)
        self.volume_weighted_efficiency_ratios.append(np.nan)

        self.last_pivot_pos = pos
        self._reset_candidate()

    def _initial_pivot(self) -> tuple[int, float, TrendDirection, int] | None:
        """First orientation pivot, or None when no side ever becomes significant."""
        high_pos = 0
        low_pos = 0
        high_extreme = self.highs_log[high_pos]
        low_extreme = self.lows_log[low_pos]

        for i in range(1, self.n):
            if self.highs_log[i] > high_extreme:
                high_pos = i
                high_extreme = self.highs_log[i]
            if self.lows_log[i] < low_extreme:
                low_pos = i
                low_extreme = self.lows_log[i]

            move_from_high = abs(self.lows_log[i] - high_extreme)
            move_from_low = abs(self.highs_log[i] - low_extreme)
            high_significant = move_from_high >= np.log1p(self.thresholds[high_pos])
            low_significant = move_from_low >= np.log1p(self.thresholds[low_pos])

            if high_significant and low_significant:
                if move_from_high > move_from_low:
                    return high_pos, high_extreme, TrendDirection.UP, i
                return low_pos, low_extreme, TrendDirection.DOWN, i

            if high_significant:
                return high_pos, high_extreme, TrendDirection.UP, i

            if low_significant:
                return low_pos, low_extreme, TrendDirection.DOWN, i

        return None

    def _track(self, state: TrendDirection) -> None:
        """Continue the scan from the orientation pivot to the end of the frame."""
        for i in range(self.last_pivot_pos + 1, self.n):
            state = self._track_step(i, state)

    def _track_step(self, i: int, state: TrendDirection) -> TrendDirection:
        """Advance one candle and confirm the reversal of the current direction."""
        rising = state == TrendDirection.UP
        extremes = self.highs_log if rising else self.lows_log
        pullback = self.lows_log if rising else self.highs_log
        reversal = TrendDirection.DOWN if rising else TrendDirection.UP

        if np.isnan(self.candidate_pivot_value_log):
            self._update_candidate(i, extremes[i])
        else:
            candidate_extreme = extremes[self.candidate_pivot_pos]
            extends = extremes[i] > candidate_extreme if rising else extremes[i] < candidate_extreme
            if extends:
                self._update_candidate(i, extremes[i])

        move = abs(pullback[i] - self.candidate_pivot_value_log)
        if move >= np.log1p(self.thresholds[self.candidate_pivot_pos]) and (
            self._is_pivot_confirmed(i, self.candidate_pivot_pos, reversal)
        ):
            self._add_pivot(
                self.candidate_pivot_pos,
                extremes[self.candidate_pivot_pos],
                state,
                i,
                i,
            )
            return reversal

        return state

    def _build_result(self, *, normalize: bool) -> ZigzagResult:
        """Assemble the scan output, optionally min-max scaling the swing metrics."""
        return ZigzagResult(
            indices=self.indices,
            values_log=self.values_log,
            directions=self.directions,
            amplitudes=(_minmax_scale(self.amplitudes) if normalize else self.amplitudes),
            amplitude_threshold_ratios=(
                _minmax_scale(self.amplitude_threshold_ratios)
                if normalize
                else self.amplitude_threshold_ratios
            ),
            volume_rates=(_minmax_scale(self.volume_rates) if normalize else self.volume_rates),
            speeds=_minmax_scale(self.speeds) if normalize else self.speeds,
            efficiency_ratios=self.efficiency_ratios,
            volume_weighted_efficiency_ratios=self.volume_weighted_efficiency_ratios,
            known_at_positions=self.known_at_positions,
        )


def _zigzag(
    df: pd.DataFrame,
    natr_period: int = DEFAULT_LABEL_NATR_PERIOD,
    natr_multiplier: float = DEFAULT_MIN_LABEL_NATR_MULTIPLIER,
    normalize: bool = False,
    *,
    logger: Logger | None = None,
) -> ZigzagResult:
    n = len(df)
    if df.empty or n < natr_period:
        return ZigzagResult(
            indices=[],
            values_log=[],
            directions=[],
            amplitudes=[],
            amplitude_threshold_ratios=[],
            volume_rates=[],
            speeds=[],
            efficiency_ratios=[],
            volume_weighted_efficiency_ratios=[],
            known_at_positions=np.full(n, n, dtype=np.int64),
        )

    natr = ta.NATR(df, timeperiod=natr_period) / 100.0
    finite_natr_positions = np.flatnonzero(np.isfinite(natr.to_numpy(dtype=float)))
    natr_warmup_end_pos = int(finite_natr_positions[0]) if finite_natr_positions.size > 0 else n
    natr_values = natr.bfill().to_numpy()

    # Pivots are row positions, never index labels: LabelData.indices defines this contract.
    # compute_label_weights consumes integer offsets in [0, n_values).
    # Datetime labels are not integer row offsets and can raise conversion errors.
    # Shifted integer labels can move weights to different rows; out-of-range labels
    # are discarded, leaving all-zero weights only if no valid weighted pivots remain.
    # This positional contract is independent of downstream index-alignment validation.
    thresholds: NDArray[np.floating] = natr_values * natr_multiplier
    closes = df.get("close").to_numpy(dtype=float)
    highs = df.get("high").to_numpy(dtype=float)
    lows = df.get("low").to_numpy(dtype=float)
    invalid_price_count = int(
        np.count_nonzero(
            ~np.isfinite(closes)
            | ~np.isfinite(highs)
            | ~np.isfinite(lows)
            | (closes <= 0.0)
            | (highs <= 0.0)
            | (lows <= 0.0)
        )
    )
    if invalid_price_count and logger is not None:
        logger.debug(
            "zigzag: %d rows have non-finite or non-positive OHLC values; derived pivot metrics are NaN at those positions",
            invalid_price_count,
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        closes_log = np.where(np.isfinite(closes) & (closes > 0.0), np.log(closes), np.nan)
        highs_log = np.where(np.isfinite(highs) & (highs > 0.0), np.log(highs), np.nan)
        lows_log = np.where(np.isfinite(lows) & (lows > 0.0), np.log(lows), np.nan)
    volumes = df.get("volume").to_numpy()

    scan = _ZigzagScan(
        n=n,
        natr_period=natr_period,
        thresholds=thresholds,
        closes_log=closes_log,
        highs_log=highs_log,
        lows_log=lows_log,
        volumes=volumes,
        natr_values=natr_values,
        natr_warmup_end_pos=natr_warmup_end_pos,
        known_at_positions=np.full(n, n, dtype=np.int64),
    )

    initial = scan._initial_pivot()
    if initial is None:
        return scan._build_result(normalize=normalize)

    pos, value_log, direction, confirmed_at_pos = initial
    scan._add_pivot(pos, value_log, direction, confirmed_at_pos, pos)
    scan._track(TrendDirection.DOWN if direction == TrendDirection.UP else TrendDirection.UP)

    return scan._build_result(normalize=normalize)


def zigzag(
    df: pd.DataFrame,
    natr_period: int = DEFAULT_LABEL_NATR_PERIOD,
    natr_multiplier: float = DEFAULT_MIN_LABEL_NATR_MULTIPLIER,
    normalize: bool = False,
    *,
    logger: Logger | None = None,
) -> ZigzagTuple:
    """Return Zigzag outputs while preserving the existing public API."""
    return _zigzag(
        df,
        natr_period=natr_period,
        natr_multiplier=natr_multiplier,
        normalize=normalize,
        logger=logger,
    ).as_tuple()


Regressor = Literal["xgboost", "lightgbm", "histgradientboostingregressor", "ngboost", "catboost"]


class RegressorSpec(NamedTuple):
    name: Regressor
    iteration_param: str
    iteration_aliases: frozenset[str]
    seed_param: str


# Per-regressor metadata single source: the canonical boosting-iteration
# parameter, all of its synonyms (the refit must set exactly one, else CatBoost
# aborts on duplicate iteration aliases), and the RNG seed parameter name.
class _RegressorSpecs(NamedTuple):
    xgboost: RegressorSpec = RegressorSpec(
        "xgboost",
        "n_estimators",
        frozenset({"n_estimators", "num_boost_round"}),
        "random_state",
    )
    lightgbm: RegressorSpec = RegressorSpec(
        "lightgbm",
        "n_estimators",
        frozenset(
            {
                "n_estimators",
                "num_iterations",
                "num_iteration",
                "num_boost_round",
                "num_round",
                "num_rounds",
                "nrounds",
                "num_tree",
                "num_trees",
                "max_iter",
                "n_iter",
            }
        ),
        "seed",
    )
    histgradientboostingregressor: RegressorSpec = RegressorSpec(
        "histgradientboostingregressor",
        "max_iter",
        frozenset({"max_iter"}),
        "random_state",
    )
    ngboost: RegressorSpec = RegressorSpec(
        "ngboost",
        "n_estimators",
        frozenset({"n_estimators"}),
        "random_state",
    )
    catboost: RegressorSpec = RegressorSpec(
        "catboost",
        "iterations",
        frozenset({"iterations", "n_estimators", "num_boost_round", "num_trees"}),
        "random_seed",
    )


_REGRESSOR_SPECS: Final[_RegressorSpecs] = _RegressorSpecs()
_REGRESSOR_SPEC_BY_NAME: Final[dict[Regressor, RegressorSpec]] = {
    spec.name: spec for spec in _REGRESSOR_SPECS
}
REGRESSORS: Final[tuple[Regressor, ...]] = tuple(spec.name for spec in _REGRESSOR_SPECS)
DEFAULT_REGRESSOR: Final[Regressor] = _REGRESSOR_SPECS.xgboost.name

if set(_REGRESSOR_SPEC_BY_NAME) != set(get_args(Regressor)):
    raise RuntimeError("_REGRESSOR_SPECS must define a spec for every Regressor literal member")
if any(spec.iteration_param not in spec.iteration_aliases for spec in _REGRESSOR_SPECS):
    raise RuntimeError("each RegressorSpec.iteration_param must be listed in its iteration_aliases")

RegressorCallback = Callable[..., Any] | XGBoostTrainingCallback

_EARLY_STOPPING_ROUNDS_DEFAULT: Final[int] = 50

_REGRESSOR_EVAL_METRIC: Final[str] = "rmse"
_XGBOOST_BOOSTERS: Final[tuple[str, ...]] = ("gbtree", "dart")
_XGBOOST_GROW_POLICIES: Final[tuple[str, ...]] = ("depthwise", "lossguide")
_LIGHTGBM_BOOSTING_TYPES: Final[tuple[str, ...]] = ("gbdt", "dart")
_NGBOOST_DISTRIBUTIONS: Final[tuple[str, ...]] = (
    "normal",
    "lognormal",
    "exponential",
    "laplace",
    "t",
)
_CATBOOST_TASK_TYPES: Final[tuple[str, ...]] = ("CPU", "GPU")
_CATBOOST_DEFAULT_LOSS: Final[str] = "RMSE"
_CATBOOST_BOOTSTRAP_TYPES: Final[tuple[str, ...]] = ("Bayesian", "Bernoulli", "MVS")
_CATBOOST_BOOSTING_TYPES: Final[tuple[str, ...]] = ("Plain", "Ordered")
_CATBOOST_GROW_POLICIES: Final[tuple[str, ...]] = ("SymmetricTree", "Depthwise", "Lossguide")

_CATBOOST_GPU_RSM_LOSS_FUNCTIONS: Final[tuple[str, ...]] = (
    "PairLogit",
    "PairLogitPairwise",
)

_CATBOOST_GPU_PAIRWISE_LOSS_FUNCTIONS: Final[tuple[str, ...]] = (
    "YetiRank",
    "PairLogitPairwise",
    "QueryCrossEntropy",
)

# CatBoost GPU param ranges keyed by available VRAM (GB), not total.
# Formula: VRAM_MB = 58778 * 2^(depth-12) * (border_count+1) / 256
_CATBOOST_GPU_VRAM_PARAM_RANGES: Final[dict[int, dict[str, tuple[int, int]]]] = {
    8: {"depth": (4, 9), "border_count": (32, 192), "max_ctr_complexity": (1, 4)},
    10: {"depth": (4, 9), "border_count": (32, 255), "max_ctr_complexity": (1, 4)},
    12: {"depth": (4, 10), "border_count": (32, 160), "max_ctr_complexity": (1, 4)},
    16: {"depth": (4, 10), "border_count": (32, 224), "max_ctr_complexity": (1, 5)},
    24: {"depth": (4, 10), "border_count": (32, 255), "max_ctr_complexity": (1, 5)},
    32: {"depth": (4, 11), "border_count": (32, 192), "max_ctr_complexity": (1, 5)},
    40: {"depth": (4, 11), "border_count": (32, 255), "max_ctr_complexity": (1, 6)},
    48: {"depth": (4, 11), "border_count": (32, 255), "max_ctr_complexity": (1, 6)},
    64: {"depth": (4, 12), "border_count": (32, 192), "max_ctr_complexity": (1, 6)},
    80: {"depth": (4, 12), "border_count": (32, 255), "max_ctr_complexity": (1, 6)},
}

_CATBOOST_GPU_VRAM_DEFAULT: Final[int] = 80


def get_ngboost_dist(dist_name: str) -> type:
    from ngboost.distns import Exponential, Laplace, LogNormal, Normal, T

    dist_map = {
        _NGBOOST_DISTRIBUTIONS[0]: Normal,  # "normal"
        _NGBOOST_DISTRIBUTIONS[1]: LogNormal,  # "lognormal"
        _NGBOOST_DISTRIBUTIONS[2]: Exponential,  # "exponential"
        _NGBOOST_DISTRIBUTIONS[3]: Laplace,  # "laplace"
        _NGBOOST_DISTRIBUTIONS[4]: T,  # "t"
    }

    if dist_name not in dist_map:
        raise ValueError(enum_error_message("dist_name", dist_name, tuple(dist_map.keys())))

    return dist_map[dist_name]


def get_refit_model_training_parameters(
    regressor: Regressor,
    model: Any,
    model_training_parameters: dict[str, Any],
    init_model: Any = None,
) -> dict[str, Any]:
    """Return parameters that preserve the selected model capacity for refit."""
    refit_parameters = copy.deepcopy(model_training_parameters)

    if regressor == _REGRESSOR_SPECS.xgboost.name:
        fitted_iterations = int(model.get_booster().num_boosted_rounds())
        initial_iterations = (
            int(init_model.get_booster().num_boosted_rounds()) if init_model is not None else 0
        )
    elif regressor == _REGRESSOR_SPECS.lightgbm.name:
        best_iteration = getattr(model, "best_iteration_", 0) or 0
        fitted_iterations = int(best_iteration if best_iteration > 0 else model.n_estimators_)
        initial_iterations = (
            int(init_model.booster_.current_iteration()) if init_model is not None else 0
        )
    elif regressor == _REGRESSOR_SPECS.histgradientboostingregressor.name:
        fitted_iterations = int(model.n_iter_)
        initial_iterations = 0
        refit_parameters["early_stopping"] = False
    elif regressor == _REGRESSOR_SPECS.ngboost.name:
        fitted_iterations = len(model.base_models)
        initial_iterations = 0
    elif regressor == _REGRESSOR_SPECS.catboost.name:
        fitted_iterations = int(model.tree_count_)
        initial_iterations = 0
    else:
        raise ValueError(enum_error_message("regressor", regressor, REGRESSORS))

    spec = _REGRESSOR_SPEC_BY_NAME[regressor]
    # The sole caller refits the cold-started selection model
    # (``init_model=None``), so ``initial_iterations`` is 0 here; the
    # ``init_model`` branches above remain for warm-start callers. Clamp to
    # >= 1 so a degenerate fit (``fitted_iterations`` <= ``initial_iterations``)
    # degrades gracefully instead of raising.
    refit_iterations = max(fitted_iterations - initial_iterations, 1)
    for alias in spec.iteration_aliases:
        refit_parameters.pop(alias, None)
    refit_parameters[spec.iteration_param] = refit_iterations
    return refit_parameters


def _pop_early_stopping_rounds(
    model_training_parameters: dict[str, Any], has_eval_set: bool
) -> int | None:
    if has_eval_set:
        return model_training_parameters.pop(
            "early_stopping_rounds", _EARLY_STOPPING_ROUNDS_DEFAULT
        )
    model_training_parameters.pop("early_stopping_rounds", None)
    return None


def _apply_verbosity_alias(model_training_parameters: dict[str, Any]) -> None:
    verbosity = model_training_parameters.pop("verbosity", None)
    if "verbose" not in model_training_parameters and verbosity is not None:
        model_training_parameters["verbose"] = verbosity


@dataclass
class _RegressorFit:
    """Inputs shared by the per-regressor fitting helpers."""

    X: pd.DataFrame
    y: pd.DataFrame
    train_weights: NDArray[np.floating]
    eval_set: list[tuple[pd.DataFrame, pd.DataFrame]] | None
    eval_weights: list[NDArray[np.floating]] | None
    has_eval_set: bool
    parameters: dict[str, Any]
    fit_callbacks: list[RegressorCallback]
    trial: optuna.trial.Trial | None
    init_model: Any
    model_path: Path | None


def _fit_xgboost(fit: _RegressorFit) -> Any:
    from xgboost import XGBRegressor
    from xgboost.callback import EarlyStopping

    early_stopping_rounds = _pop_early_stopping_rounds(fit.parameters, fit.has_eval_set)

    if early_stopping_rounds is not None:
        fit.fit_callbacks.append(
            EarlyStopping(
                rounds=early_stopping_rounds,
                metric_name=_REGRESSOR_EVAL_METRIC,
                data_name="validation_0",
                save_best=True,
            )
        )

    if fit.trial is not None and fit.has_eval_set:
        fit.fit_callbacks.append(
            optuna.integration.XGBoostPruningCallback(fit.trial, "validation_0-rmse")
        )

    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric=_REGRESSOR_EVAL_METRIC,
        callbacks=fit.fit_callbacks if fit.fit_callbacks else None,
        **fit.parameters,
    )
    model.fit(
        X=fit.X,
        y=fit.y,
        sample_weight=fit.train_weights,
        eval_set=fit.eval_set,
        sample_weight_eval_set=fit.eval_weights,
        xgb_model=fit.init_model,
    )
    return model


def _fit_lightgbm(fit: _RegressorFit) -> Any:
    from lightgbm import LGBMRegressor, early_stopping

    early_stopping_rounds = _pop_early_stopping_rounds(fit.parameters, fit.has_eval_set)

    if early_stopping_rounds is not None:
        fit.fit_callbacks.append(
            early_stopping(
                stopping_rounds=early_stopping_rounds,
                first_metric_only=True,
                verbose=False,
            )
        )

    if fit.trial is not None and fit.has_eval_set:
        fit.fit_callbacks.append(
            optuna.integration.LightGBMPruningCallback(
                fit.trial, _REGRESSOR_EVAL_METRIC, valid_name="valid_0"
            )
        )

    model = LGBMRegressor(objective="regression", **fit.parameters)
    model.fit(
        X=fit.X,
        y=fit.y,
        sample_weight=fit.train_weights,
        eval_set=fit.eval_set,
        eval_sample_weight=fit.eval_weights,
        eval_metric=_REGRESSOR_EVAL_METRIC,
        init_model=fit.init_model,
        callbacks=fit.fit_callbacks if fit.fit_callbacks else None,
    )
    return model


def _fit_histgradientboosting(fit: _RegressorFit) -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    parameters = fit.parameters
    parameters.setdefault("loss", "squared_error")
    early_stopping = parameters.pop("early_stopping", True)
    parameters.pop("n_jobs", None)
    parameters.pop("l2_regularization_zero", None)

    early_stopping_rounds = parameters.pop("early_stopping_rounds", None)
    if "n_iter_no_change" not in parameters:
        if early_stopping_rounds is not None:
            parameters["n_iter_no_change"] = early_stopping_rounds
        else:
            parameters["n_iter_no_change"] = _EARLY_STOPPING_ROUNDS_DEFAULT

    _apply_verbosity_alias(parameters)

    X_val = None  # NOSONAR(S117) None is valid while fit.has_eval_set is False
    y_val = None
    if fit.has_eval_set:
        X_val, y_val = fit.eval_set[0]
        y_val = y_val.to_numpy().ravel()

    sample_weight_val = None
    if fit.eval_weights is not None and len(fit.eval_weights) > 0:
        sample_weight_val = fit.eval_weights[0]

    model = HistGradientBoostingRegressor(  # NOSONAR(S6973) backend keyword arguments are explicit
        early_stopping=early_stopping,
        scoring="neg_root_mean_squared_error",
        **parameters,
    )
    model.fit(
        X=fit.X,
        y=fit.y.to_numpy().ravel(),
        sample_weight=fit.train_weights,
        X_val=X_val,  # NOSONAR(S930) optional validation features, forwarded when present
        y_val=y_val,  # NOSONAR(S930) optional validation targets, forwarded when present
        sample_weight_val=sample_weight_val,  # NOSONAR(S930) optional validation weights, forwarded when present
    )
    return model


def _validate_ngboost_lognormal(
    y: pd.DataFrame,
    eval_set: list[tuple[pd.DataFrame, pd.DataFrame]] | None,
    trial: optuna.trial.Trial | None,
) -> None:
    """Reject labels the lognormal distribution cannot consume."""
    label_sets = [y] + ([labels for _, labels in eval_set] if eval_set else [])
    if any(
        not np.all(np.isfinite(values) & (values > 0))
        for values in (labels.to_numpy() for labels in label_sets)
    ):
        message = (
            "NGBoost lognormal requires strictly positive finite training and evaluation labels"
        )
        if trial is not None:
            raise optuna.TrialPruned(message)
        raise ValueError(message)


def _fit_ngboost(fit: _RegressorFit, seed_param: str) -> Any:
    from ngboost import NGBRegressor
    from sklearn.tree import DecisionTreeRegressor

    _apply_verbosity_alias(fit.parameters)

    fit.parameters.pop("n_jobs", None)

    early_stopping_rounds = _pop_early_stopping_rounds(fit.parameters, fit.has_eval_set)

    dist = fit.parameters.pop("dist", _NGBOOST_DISTRIBUTIONS[0])  # "normal"
    if dist == _NGBOOST_DISTRIBUTIONS[1]:  # "lognormal"
        _validate_ngboost_lognormal(fit.y, fit.eval_set, fit.trial)

    x_val = None
    y_val = None
    val_sample_weight = None
    if fit.has_eval_set:
        x_val, y_val = fit.eval_set[0]
        y_val = y_val.to_numpy().ravel()
        if fit.eval_weights is not None and len(fit.eval_weights) > 0:
            val_sample_weight = fit.eval_weights[0]

    model = NGBRegressor(
        Dist=get_ngboost_dist(dist),
        Base=DecisionTreeRegressor(
            criterion="friedman_mse",
            max_depth=fit.parameters.pop("max_depth", None),
            min_samples_split=fit.parameters.pop("min_samples_split", 2),
            min_samples_leaf=fit.parameters.pop("min_samples_leaf", 1),
            # Cost-complexity pruning defaults to 0.0 (off); allowing the trial
            # to tune it mirrors the other base-regressor hyperparameters.
            ccp_alpha=fit.parameters.pop("ccp_alpha", 0.0),
            random_state=fit.parameters[seed_param],
        ),
        **fit.parameters,
    )

    model.fit(
        X=fit.X,
        Y=fit.y.to_numpy().ravel(),
        sample_weight=fit.train_weights,
        X_val=x_val,
        Y_val=y_val,
        val_sample_weight=val_sample_weight,
        early_stopping_rounds=early_stopping_rounds,
    )
    if early_stopping_rounds is not None and model.best_val_loss_itr is not None:
        selected_count = model.best_val_loss_itr + 1
        del model.base_models[selected_count:]
        del model.scalings[selected_count:]
        del model.col_idxs[selected_count:]
    return model


def _set_default_catboost_train_dir(
    parameters: dict[str, Any],
    model_path: Path | None,
    trial: optuna.trial.Trial | None,
) -> None:
    """Default ``train_dir`` in place, leaving an explicit value untouched.

    Without a trial the info directory lives under ``model_path``; with a trial
    it is created under ``model_path/hp_trial_<n>`` so concurrent trials never
    share CatBoost artifacts.
    """
    if model_path is None or "train_dir" in parameters:
        return
    if trial is None:
        parameters["train_dir"] = str(model_path / "catboost_info")
        return
    trial_path = model_path / f"hp_trial_{trial.number}"
    trial_path.mkdir(parents=True, exist_ok=True)
    parameters["train_dir"] = str(trial_path / "catboost_info")


def _prepare_catboost_cpu_parameters(parameters: dict[str, Any]) -> None:
    """Translate generic parallelism defaults into CatBoost CPU parameters."""
    n_jobs = parameters.pop("n_jobs", None)
    if n_jobs is not None:
        parameters.setdefault("thread_count", n_jobs)
    parameters.setdefault("max_ctr_complexity", 2)


def _prepare_catboost_gpu_parameters(parameters: dict[str, Any], loss_function: str) -> None:
    """Drop CPU-only options and default complexity for GPU training.

    An explicitly configured ``max_ctr_complexity`` is preserved.
    """
    parameters.pop("gpu_vram_gb", None)
    parameters.pop("n_jobs", None)
    parameters.setdefault("max_ctr_complexity", 4)
    if loss_function not in _CATBOOST_GPU_RSM_LOSS_FUNCTIONS:
        parameters.pop("rsm", None)


def _fit_catboost(fit: _RegressorFit) -> Any:
    from catboost import CatBoostRegressor, Pool

    parameters = fit.parameters
    trial = fit.trial
    init_model = fit.init_model
    parameters.setdefault("loss_function", _CATBOOST_DEFAULT_LOSS)

    _set_default_catboost_train_dir(parameters, fit.model_path, trial)

    task_type = parameters.get("task_type", _CATBOOST_TASK_TYPES[0])  # "CPU"
    loss_function = parameters.get("loss_function", _CATBOOST_DEFAULT_LOSS)
    if task_type == _CATBOOST_TASK_TYPES[1]:  # "GPU"
        _prepare_catboost_gpu_parameters(parameters, loss_function)
        # CatBoost init_model is CPU-only and raises on GPU; drop it so
        # continual_learning cold-starts there instead.
        init_model = None
    else:
        _prepare_catboost_cpu_parameters(parameters)

    early_stopping_rounds = _pop_early_stopping_rounds(parameters, fit.has_eval_set)

    _apply_verbosity_alias(parameters)

    pruning_callback = None
    if trial is not None and fit.has_eval_set and task_type != _CATBOOST_TASK_TYPES[1]:  # "GPU"
        pruning_callback = optuna.integration.CatBoostPruningCallback(trial, _CATBOOST_DEFAULT_LOSS)
        fit.fit_callbacks.append(pruning_callback)

    model = CatBoostRegressor(**parameters)

    model.fit(
        Pool(data=fit.X, label=fit.y, weight=fit.train_weights),
        eval_set=(
            Pool(
                data=fit.eval_set[0][0],
                label=fit.eval_set[0][1],
                weight=fit.eval_weights[0],
            )
            if fit.has_eval_set and fit.eval_set is not None and fit.eval_weights is not None
            else None
        ),
        early_stopping_rounds=early_stopping_rounds
        if early_stopping_rounds is not None and fit.has_eval_set
        else None,
        use_best_model=bool(early_stopping_rounds is not None and fit.has_eval_set),
        callbacks=fit.fit_callbacks if fit.fit_callbacks else None,
        init_model=init_model,
    )

    if pruning_callback is not None:
        pruning_callback.check_pruned()
    return model


def fit_regressor(
    regressor: Regressor,
    X: pd.DataFrame,
    y: pd.DataFrame,
    train_weights: NDArray[np.floating],
    eval_set: list[tuple[pd.DataFrame, pd.DataFrame]] | None,
    eval_weights: list[NDArray[np.floating]] | None,
    model_training_parameters: dict[str, Any],
    init_model: Any = None,
    callbacks: list[RegressorCallback] | None = None,
    model_path: Path | None = None,
    trial: optuna.trial.Trial | None = None,
    vary_model_seed_by_trial: bool = True,
) -> Any:
    fit_callbacks = list(callbacks) if callbacks else []

    has_eval_set = (
        eval_set is not None
        and len(eval_set) > 0
        and eval_weights is not None
        and len(eval_weights) > 0
    )
    if not has_eval_set:
        eval_set = None
        eval_weights = None

    spec = _REGRESSOR_SPEC_BY_NAME.get(regressor)
    if spec is None:
        raise ValueError(enum_error_message("regressor", regressor, REGRESSORS))
    model_training_parameters.setdefault(spec.seed_param, 1)
    if trial is not None and vary_model_seed_by_trial:
        model_training_parameters[spec.seed_param] = (
            model_training_parameters[spec.seed_param] + trial.number
        )

    fit = _RegressorFit(
        X=X,
        y=y,
        train_weights=train_weights,
        eval_set=eval_set,
        eval_weights=eval_weights,
        has_eval_set=has_eval_set,
        parameters=dict(model_training_parameters),
        fit_callbacks=list(fit_callbacks),
        trial=trial,
        init_model=init_model,
        model_path=model_path,
    )

    if regressor == _REGRESSOR_SPECS.xgboost.name:
        return _fit_xgboost(fit)
    if regressor == _REGRESSOR_SPECS.lightgbm.name:
        return _fit_lightgbm(fit)
    if regressor == _REGRESSOR_SPECS.histgradientboostingregressor.name:
        return _fit_histgradientboosting(fit)
    if regressor == _REGRESSOR_SPECS.ngboost.name:
        return _fit_ngboost(fit, spec.seed_param)
    if regressor == _REGRESSOR_SPECS.catboost.name:
        return _fit_catboost(fit)
    raise ValueError(enum_error_message("regressor", regressor, REGRESSORS))


def make_test_set_and_weights(
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
    test_weights: NDArray[np.floating],
    test_size: float,
) -> tuple[
    list[tuple[pd.DataFrame, pd.DataFrame]] | None,
    list[NDArray[np.floating]] | None,
]:
    """Wrap test data for ``model.fit`` ``eval_set`` when ``test_size > 0``.

    Returns ``(None, None)`` when ``test_size <= 0`` to suppress evaluation.
    """
    if test_size <= 0:
        return None, None

    return [(X_test, y_test)], [test_weights]


def _build_int_range(
    frange: tuple[float, float],
    min_val: int = 1,
) -> tuple[int, int]:
    lo, hi = math.ceil(frange[0]), math.floor(frange[1])
    if lo > hi:
        lo = hi = max(min_val, round((frange[0] + frange[1]) / 2))
    return max(min_val, lo), max(min_val, hi)


def _optuna_suggest_int_from_range(
    trial: optuna.trial.Trial,
    name: str,
    frange: tuple[float, float],
    *,
    min_val: int = 1,
    log: bool = False,
) -> int:
    int_range = _build_int_range(frange, min_val=min_val)
    return trial.suggest_int(name, int_range[0], int_range[1], log=log)


OptunaNamespace = Literal["hp", "label"]


class _OptunaNamespaces(NamedTuple):
    hp: Literal["hp"] = "hp"
    label: Literal["label"] = "label"


# Exported for cross-module use; consumers may import despite the leading
# underscore on the instance (the class ``_OptunaNamespaces`` stays private).
_OPTUNA_NAMESPACES: Final[_OptunaNamespaces] = _OptunaNamespaces()
_OPTUNA_BEST_PARAMS_QUARANTINE_TAG: Final[str] = "corrupt"
_OPTUNA_BEST_PARAMS_QUARANTINE_TIE_BREAK_LIMIT: Final[int] = 99


def _optuna_best_params_path(base_path: Path, pair: str, namespace: OptunaNamespace) -> Path:
    return base_path / f"optuna-{namespace}-best-params-{pair_to_filename(pair)}.json"


def _resolve_legacy_optuna_best_params(
    base_path: Path,
    pair: str,
    namespace: OptunaNamespace,
    best_params_path: Path,
    pairs: Sequence[str] | None,
    logger: Logger | None,
) -> Path | None:
    """Return a usable legacy base-only best-params file, or None.

    The legacy filename encodes only the pair base; reusing it is safe only
    when exactly one configured pair maps to that base. Otherwise it is
    ambiguous and must be ignored (with a warning).
    """
    base = pair.split("/")[0]
    legacy_best_params_path = base_path / f"optuna-{namespace}-best-params-{base}.json"
    if (
        legacy_best_params_path == best_params_path
        or legacy_best_params_path.is_symlink()
        or not legacy_best_params_path.is_file()
    ):
        return None
    if pairs is not None and sum(1 for p in pairs if p.split("/")[0] == base) == 1:
        return legacy_best_params_path
    if logger is not None:
        logger.warning(
            f"[{pair}] Ignoring ambiguous legacy Optuna {namespace} best params "
            f"at {legacy_best_params_path}: filename does not encode the complete "
            f"pair identity"
        )
    return None


_OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION: Final[int] = 2
"""Wire format version of pair-specific Optuna label best-params JSON files.

Incremented on every on-disk JSON shape change (top-level keys, params layout).
"""


_OPTUNA_LABEL_SELECTION_SCHEMA_VERSION: Final[int] = 3
"""Version of the label-namespace Optuna best-trial selection algorithm.

Incremented for released changes to tie-break, normalization, distance-metric
whitelist, or selection metadata. Independent of
``_OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION`` (on-disk JSON layout vs
selection-algorithm semantics are versioned separately).
"""


def _reject_optuna_label_params(
    pair: str, logger: Logger | None, reason: str, *, stacklevel: int = 2
) -> None:
    """Emit the standard rejection warning for an Optuna label payload."""
    if logger is not None:
        logger.warning(
            f"[{pair}] Ignoring Optuna label best params: {reason}", stacklevel=stacklevel
        )


def _is_schema_integer(value: Any) -> bool:
    """True for an integer schema version; booleans are not schema versions."""
    return not isinstance(value, bool) and isinstance(value, (int, np.integer))


def _optuna_label_schema_version_ok(value: Any, pair: str, logger: Logger | None) -> bool:
    """True when the payload schema version is the expected one."""
    if value is None:
        _reject_optuna_label_params(pair, logger, "missing schema_version", stacklevel=3)
        return False
    if not _is_schema_integer(value):
        _reject_optuna_label_params(
            pair, logger, f"invalid schema_version={value!r} type (must be int)", stacklevel=3
        )
        return False
    if value != _OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION:
        _reject_optuna_label_params(
            pair,
            logger,
            f"incompatible schema_version={value!r} "
            f"(expected {_OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION})",
            stacklevel=3,
        )
        return False
    return True


def _optuna_selection_schema_ok(metadata: Any, pair: str, logger: Logger | None) -> bool:
    """True when the selection metadata and its schema version are valid."""
    if not isinstance(metadata, dict):
        _reject_optuna_label_params(
            pair, logger, "missing or invalid selection_metadata", stacklevel=3
        )
        return False
    version = metadata.get("schema_version")
    if not _is_schema_integer(version):
        _reject_optuna_label_params(
            pair,
            logger,
            f"invalid selection_metadata.schema_version={version!r} (must be int)",
            stacklevel=3,
        )
        return False
    if version != _OPTUNA_LABEL_SELECTION_SCHEMA_VERSION:
        _reject_optuna_label_params(
            pair,
            logger,
            f"incompatible selection_metadata.schema_version={version!r} "
            f"(expected {_OPTUNA_LABEL_SELECTION_SCHEMA_VERSION})",
            stacklevel=3,
        )
        return False
    return True


def _is_positive_integer(value: Any) -> bool:
    """True for a positive integer; booleans are not candle counts."""
    return not isinstance(value, bool) and isinstance(value, (int, np.integer)) and value >= 1


def _optuna_label_params_ok(params: dict[str, Any], pair: str, logger: Logger | None) -> bool:
    """Validate the label fields carried by an Optuna best-params payload."""
    period = params.get("label_period_candles")
    if not _is_positive_integer(period):
        _reject_optuna_label_params(
            pair,
            logger,
            f"invalid label_period_candles={period!r} (must be int >= 1)",
            stacklevel=3,
        )
        return False
    natr = params.get("label_natr_multiplier")
    if not is_finite_number(natr) or natr <= 0:
        _reject_optuna_label_params(
            pair,
            logger,
            f"invalid label_natr_multiplier={natr!r} (must be finite number > 0)",
            stacklevel=3,
        )
        return False
    horizon = params.get("label_horizon_candles")
    if horizon is not None and not _is_positive_integer(horizon):
        _reject_optuna_label_params(
            pair,
            logger,
            f"invalid label_horizon_candles={horizon!r} (must be int >= 1)",
            stacklevel=3,
        )
        return False
    return True


def _validate_optuna_label_best_params(
    best_params: Any,
    pair: str,
    logger: Logger | None,
    *,
    expected_selection_metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Validate an Optuna ``label`` best-params payload.

    Returns the inner ``params`` dict on success; returns ``None`` on
    rejection. Rejects non-dict input, missing or invalid ``schema_version``,
    schema-version mismatch with ``_OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION``,
    missing or invalid ``selection_metadata``, missing or invalid
    ``selection_metadata.schema_version``, schema-version mismatch with
    ``_OPTUNA_LABEL_SELECTION_SCHEMA_VERSION``, missing or invalid
    ``label_period_candles`` / ``label_natr_multiplier``, and -- when
    ``expected_selection_metadata`` is provided -- any drift between the
    stored and the caller's current ``selection_metadata``.
    ``label_horizon_candles`` may be absent or ``None``; otherwise it must
    be a positive integer. Every rejection emits a ``[<pair>]``-prefixed
    warning when ``logger`` is provided.
    """
    if not isinstance(best_params, dict):
        _reject_optuna_label_params(pair, logger, "not a dict")
        return None
    if not _optuna_label_schema_version_ok(best_params.get("schema_version"), pair, logger):
        return None
    selection_metadata = best_params.get("selection_metadata")
    if not _optuna_selection_schema_ok(selection_metadata, pair, logger):
        return None
    if (
        expected_selection_metadata is not None
        and selection_metadata != expected_selection_metadata
    ):
        _reject_optuna_label_params(
            pair,
            logger,
            "selection_metadata drift "
            f"(stored: {selection_metadata!r}, "
            f"expected: {expected_selection_metadata!r})",
        )
        return None
    params = best_params.get("params")
    if not isinstance(params, dict):
        if logger is not None:
            logger.warning(f"[{pair}] Ignoring Optuna label best params without params")
        return None
    if not _optuna_label_params_ok(params, pair, logger):
        return None
    return params


def _optuna_quarantine_path(path: Path, now: datetime, *, tag: str, limit: int) -> Path:
    """Quarantine target path for a corrupt Optuna artefact.

    The tag and timestamp are appended after the complete filename
    (extension included) so live-artefact globs never match quarantined
    files. Collisions are bounded by ``limit``; exhausted candidates raise
    instead of reusing a quarantine file.
    """
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    base_name = f"{path.name}.{tag}-{stamp}"
    for index in range(limit + 1):
        suffix = "" if index == 0 else f"-{index}"
        candidate = path.with_name(f"{base_name}{suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(path)


def _quarantine_corrupt_optuna_best_params(
    best_params_path: Path,
    pair: str,
    namespace: OptunaNamespace,
    cause: Exception,
    logger: Logger | None,
) -> Path | None:
    """Atomically move corrupt persisted best params out of the live path."""
    if not best_params_path.exists():
        return None
    quarantine_path = _optuna_quarantine_path(
        best_params_path,
        datetime.now(timezone.utc),
        tag=_OPTUNA_BEST_PARAMS_QUARANTINE_TAG,
        limit=_OPTUNA_BEST_PARAMS_QUARANTINE_TIE_BREAK_LIMIT,
    )
    try:
        best_params_path.rename(quarantine_path)
    except OSError:
        if logger is not None:
            logger.exception(
                f"[{pair}] Optuna {namespace} best params {best_params_path.name} quarantine failed"
            )
        raise
    if logger is not None:
        logger.warning(
            f"[{pair}] Optuna {namespace} best params {best_params_path.name} "
            f"corrupt ({cause!r}); quarantined to {quarantine_path.name}; "
            "no persisted best params recovered"
        )
    return quarantine_path


@contextmanager
def _locked_optuna_best_params(
    best_params_path: Path,
    *,
    exclusive: bool,
) -> Iterator[None]:
    """Serialize best-params I/O using a stable lock file."""
    lock_path = best_params_path.parent / ".optuna-best-params.lock"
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
            raise OSError(f"Optuna best params lock {lock_path} must be a regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(lock_fd)


def _reject_optuna_best_params_symlink(best_params_path: Path) -> None:
    """Fail closed when the live best-params path is a symlink."""
    if best_params_path.is_symlink():
        raise OSError(f"Optuna best params path {best_params_path} must not be a symlink")


def _read_optuna_best_params(
    base_path: Path,
    pair: str,
    namespace: OptunaNamespace,
    best_params_path: Path,
    pairs: Sequence[str] | None,
    logger: Logger | None,
) -> tuple[Path, Any, Literal["ok", "missing", "malformed"]]:
    """Read a persisted best-params payload under a shared lock.

    Returns the (possibly legacy-resolved) path, the decoded payload and a
    status: ``missing`` when no file applies, ``malformed`` when the first
    decode failed.
    """
    with _locked_optuna_best_params(best_params_path, exclusive=False):
        _reject_optuna_best_params_symlink(best_params_path)
        if not best_params_path.is_file():
            legacy_best_params_path = _resolve_legacy_optuna_best_params(
                base_path, pair, namespace, best_params_path, pairs, logger
            )
            if legacy_best_params_path is None:
                return best_params_path, None, "missing"
            best_params_path = legacy_best_params_path
        try:
            with best_params_path.open("r", encoding="utf-8") as read_file:
                return best_params_path, json.load(read_file), "ok"
        except (json.JSONDecodeError, UnicodeDecodeError):
            return best_params_path, None, "malformed"


_OPTUNA_DECODED_NULL = object()


def _repair_optuna_best_params(
    best_params_path: Path,
    pair: str,
    namespace: OptunaNamespace,
    logger: Logger | None,
) -> Any:
    """Re-read a corrupt payload exclusively, quarantining it when still bad.

    Returns ``None`` when the file disappeared or was quarantined; re-raises
    the decode error when quarantine is unavailable. A decoded JSON ``null``
    is returned as ``_OPTUNA_DECODED_NULL`` so validation can reject it.
    """
    with _locked_optuna_best_params(best_params_path, exclusive=True):
        _reject_optuna_best_params_symlink(best_params_path)
        if not best_params_path.is_file():
            return None
        try:
            with best_params_path.open("r", encoding="utf-8") as read_file:
                payload = json.load(read_file)
            return _OPTUNA_DECODED_NULL if payload is None else payload
        except (json.JSONDecodeError, UnicodeDecodeError) as decode_error:
            quarantined = _quarantine_corrupt_optuna_best_params(
                best_params_path,
                pair,
                namespace,
                decode_error,
                logger,
            )
            if quarantined is None:
                raise
            return None


def optuna_load_best_params(
    base_path: Path,
    pair: str,
    namespace: OptunaNamespace,
    logger: Logger | None = None,
    *,
    pairs: Sequence[str] | None = None,
    expected_selection_metadata: dict[str, Any] | None = None,
    expected_objective_identity: str | None = None,
) -> dict[str, Any] | None:
    best_params_path = _optuna_best_params_path(base_path, pair, namespace)
    if not best_params_path.parent.is_dir():
        return None
    best_params_path, best_params, status = _read_optuna_best_params(
        base_path, pair, namespace, best_params_path, pairs, logger
    )
    if status == "missing":
        return None
    if status == "malformed":
        best_params = _repair_optuna_best_params(best_params_path, pair, namespace, logger)
        if best_params is None:
            return None
        if best_params is _OPTUNA_DECODED_NULL:
            # A decoded JSON null stays in the pipeline so validation can reject it.
            best_params = None
    if namespace == _OPTUNA_NAMESPACES.label:
        return _validate_optuna_label_best_params(
            best_params,
            pair,
            logger,
            expected_selection_metadata=expected_selection_metadata,
        )
    if expected_objective_identity is not None:
        if (
            not isinstance(best_params, dict)
            or best_params.get("objective_identity") != expected_objective_identity
            or not isinstance(best_params.get("params"), dict)
        ):
            if logger is not None:
                logger.warning(
                    f"[{pair}] Ignoring Optuna {namespace} best params: "
                    f"objective identity does not match "
                    f"{expected_objective_identity!r}"
                )
            return None
        return best_params["params"]
    return best_params


def _optuna_best_params_payload(
    namespace: OptunaNamespace,
    params: dict[str, Any],
    selection_metadata: dict[str, Any] | None,
    objective_identity: str | None,
) -> dict[str, Any]:
    """Best-params document, including any selection or objective metadata."""
    if namespace == _OPTUNA_NAMESPACES.label:
        best_params: dict[str, Any] = {
            "schema_version": _OPTUNA_LABEL_BEST_PARAMS_SCHEMA_VERSION,
            "params": params,
        }
        if selection_metadata is not None:
            best_params["selection_metadata"] = selection_metadata
        return best_params
    if objective_identity is not None:
        return {"objective_identity": objective_identity, "params": params}
    return params


def _preserve_optuna_best_params_metadata(
    write_file: Any,
    existing_metadata: os.stat_result,
) -> tuple[bool, PermissionError | None]:
    """Mirror the previous file's uid/gid and mode, reporting a skipped chown.

    Best-effort: a non-root process on a cross-uid bind mount lacks CAP_CHOWN;
    the previous in-place write never chowned, so a failure must not abort the
    save.
    """
    chown_error: PermissionError | None = None
    temporary_metadata = os.fstat(write_file.fileno())
    if (
        temporary_metadata.st_uid != existing_metadata.st_uid
        or temporary_metadata.st_gid != existing_metadata.st_gid
    ):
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
        except PermissionError as error:
            chown_error = error
    os.fchmod(
        write_file.fileno(),
        stat.S_IMODE(existing_metadata.st_mode),
    )
    return chown_error is not None, chown_error


def _discard_optuna_temporary_best_params(temporary_path: Path) -> OSError | None:
    """Remove a temporary best-params file, returning any cleanup error."""
    try:
        temporary_path.unlink(missing_ok=True)
    except OSError as error:
        return error
    return None


def optuna_save_best_params(
    base_path: Path,
    pair: str,
    namespace: OptunaNamespace,
    params: dict[str, Any],
    logger: Logger,
    selection_metadata: dict[str, Any] | None = None,
    objective_identity: str | None = None,
) -> None:
    best_params_path = _optuna_best_params_path(base_path, pair, namespace)
    temporary_path: Path | None = None
    try:
        best_params = _optuna_best_params_payload(
            namespace, params, selection_metadata, objective_identity
        )
        with _locked_optuna_best_params(best_params_path, exclusive=True):
            _reject_optuna_best_params_symlink(best_params_path)
            try:
                existing_metadata = best_params_path.stat()
            except FileNotFoundError:
                existing_metadata = None
            temporary_path = best_params_path.with_name(
                f".{best_params_path.name}.{uuid4().hex}.tmp"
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
                    skipped, chown_error = _preserve_optuna_best_params_metadata(
                        write_file, existing_metadata
                    )
                    if skipped and logger is not None:
                        logger.debug(
                            f"[{pair}] Optuna {namespace} best params "
                            f"ownership preservation skipped: {chown_error!r}"
                        )
                json.dump(best_params, write_file, indent=4)
                write_file.flush()
                os.fsync(write_file.fileno())
            temporary_path.replace(best_params_path)
            temporary_path = None
    except BaseException as error:
        if temporary_path is not None:
            cleanup_error = _discard_optuna_temporary_best_params(temporary_path)
            if cleanup_error is not None:
                logger.error(
                    f"[{pair}] Optuna {namespace} best params temporary file {temporary_path.name} cleanup failed",
                    exc_info=cleanup_error,
                )
        if isinstance(error, Exception):
            logger.exception(f"[{pair}] Optuna {namespace} failed to save best params")
        raise


def resolve_optuna_model_parameters(regressor: Regressor, params: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct estimator parameters from replayable raw Optuna suggestions."""
    resolved = params.copy()
    if (
        regressor == _REGRESSOR_SPECS.xgboost.name
        and resolved.get("grow_policy") == _XGBOOST_GROW_POLICIES[1]  # "lossguide"
    ):
        resolved["max_depth"] = 0
    elif regressor == _REGRESSOR_SPECS.histgradientboostingregressor.name and resolved.pop(
        "l2_regularization_zero", False
    ):
        resolved["l2_regularization"] = 0.0
    return resolved


def _range_center_value(
    param: str,
    default_min: float,
    default_max: float,
    log_scaled_params: set[str],
    best_parameters: dict[str, Any],
) -> float | None:
    """Center used for one parameter's reduced range; None when unusable."""
    center_value = best_parameters.get(param)
    if center_value is None:
        # Use geometric mean for log-scaled params
        if param in log_scaled_params and default_min > 0 and default_max > 0:
            center_value = math.sqrt(default_min * default_max)
        else:
            center_value = midpoint(default_min, default_max)
    if not isinstance(center_value, (int, float)) or not np.isfinite(center_value):
        return None
    return float(center_value)


def _reduced_bounds(
    param: str,
    center_value: float,
    default_min: float,
    default_max: float,
    log_scaled_params: set[str],
    space_fraction: float,
) -> tuple[float, float]:
    """Bounds around the center, in log-space for log-scaled parameters."""
    if param in log_scaled_params:
        factor = math.pow(default_max / default_min, space_fraction / 2)
        return center_value / factor, center_value * factor
    margin = (default_max - default_min) * space_fraction / 2
    return center_value - margin, center_value + margin


def _reduce_parameter_ranges(
    default_ranges: dict[str, tuple[float, float]],
    log_scaled_params: set[str],
    *,
    space_reduction: bool,
    model_training_best_parameters: dict[str, Any],
    space_fraction: float,
) -> dict[str, tuple[float, float]]:
    """Center parameter ranges on the best parameters when reduction is on."""
    ranges = copy.deepcopy(default_ranges)
    if not (space_reduction and model_training_best_parameters):
        return ranges
    for param, (default_min, default_max) in default_ranges.items():
        center_value = _range_center_value(
            param,
            default_min,
            default_max,
            log_scaled_params,
            model_training_best_parameters,
        )
        if center_value is None or (param in log_scaled_params and center_value <= 0):
            continue
        new_min, new_max = _reduced_bounds(
            param,
            center_value,
            default_min,
            default_max,
            log_scaled_params,
            space_fraction,
        )
        param_min = max(default_min, new_min)
        param_max = min(default_max, new_max)
        if param_min <= param_max:
            ranges[param] = (param_min, param_max)
    return ranges


def _xgboost_trial_parameters(
    trial: optuna.trial.Trial,
    regressor: Regressor,
    model_training_best_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
) -> dict[str, Any]:

    # Parameter order: boosting -> tree structure -> leaf constraints ->
    #                  sampling -> regularization -> binning
    default_ranges: dict[str, tuple[float, float]] = {
        # Boosting/Training
        "n_estimators": (50, 3000),
        "learning_rate": (0.005, 0.3),
        # Tree structure
        "max_depth": (3, 10),
        "max_leaves": (16, 512),
        # Leaf constraints
        "min_child_weight": (1.0, 200.0),
        # Sampling
        "subsample": (0.5, 1.0),
        "colsample_bytree": (0.5, 1.0),
        "colsample_bylevel": (0.5, 1.0),
        "colsample_bynode": (0.5, 1.0),
        # Regularization
        "reg_alpha": (1e-8, 10.0),
        "reg_lambda": (1e-8, 10.0),
        "gamma": (1e-8, 1.0),
        # Binning
        "max_bin": (63, 255),
    }
    log_scaled_params = {
        "n_estimators",
        "learning_rate",
        "min_child_weight",
        "max_leaves",
        "reg_alpha",
        "reg_lambda",
        "gamma",
    }

    ranges = _reduce_parameter_ranges(
        default_ranges,
        log_scaled_params,
        space_reduction=space_reduction,
        model_training_best_parameters=model_training_best_parameters,
        space_fraction=space_fraction,
    )

    booster = trial.suggest_categorical("booster", _XGBOOST_BOOSTERS)
    grow_policy = trial.suggest_categorical("grow_policy", _XGBOOST_GROW_POLICIES)

    params: dict[str, Any] = {
        # Boosting/Training
        "booster": booster,
        "n_estimators": _optuna_suggest_int_from_range(
            trial, "n_estimators", ranges["n_estimators"], min_val=1, log=True
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            ranges["learning_rate"][0],
            ranges["learning_rate"][1],
            log=True,
        ),
        # Tree structure
        "grow_policy": grow_policy,
        **(
            {
                # resolve_optuna_model_parameters adds max_depth=0 for lossguide.
                "max_leaves": _optuna_suggest_int_from_range(
                    trial, "max_leaves", ranges["max_leaves"], min_val=2, log=True
                ),
            }
            if grow_policy == _XGBOOST_GROW_POLICIES[1]  # "lossguide"
            else {
                "max_depth": _optuna_suggest_int_from_range(
                    trial, "max_depth", ranges["max_depth"], min_val=1
                ),
            }
        ),
        # Leaf constraints
        "min_child_weight": trial.suggest_float(
            "min_child_weight",
            ranges["min_child_weight"][0],
            ranges["min_child_weight"][1],
            log=True,
        ),
        # Sampling
        "subsample": trial.suggest_float(
            "subsample", ranges["subsample"][0], ranges["subsample"][1]
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            ranges["colsample_bytree"][0],
            ranges["colsample_bytree"][1],
        ),
        "colsample_bylevel": trial.suggest_float(
            "colsample_bylevel",
            ranges["colsample_bylevel"][0],
            ranges["colsample_bylevel"][1],
        ),
        "colsample_bynode": trial.suggest_float(
            "colsample_bynode",
            ranges["colsample_bynode"][0],
            ranges["colsample_bynode"][1],
        ),
        # Regularization
        "reg_alpha": trial.suggest_float(
            "reg_alpha", ranges["reg_alpha"][0], ranges["reg_alpha"][1], log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", ranges["reg_lambda"][0], ranges["reg_lambda"][1], log=True
        ),
        "gamma": trial.suggest_float("gamma", ranges["gamma"][0], ranges["gamma"][1], log=True),
        # Binning
        "max_bin": _optuna_suggest_int_from_range(trial, "max_bin", ranges["max_bin"], min_val=2),
    }

    if booster == _XGBOOST_BOOSTERS[1]:  # "dart"
        params["sample_type"] = trial.suggest_categorical("sample_type", ["uniform", "weighted"])
        params["normalize_type"] = trial.suggest_categorical("normalize_type", ["tree", "forest"])
        params["rate_drop"] = trial.suggest_float("rate_drop", 0.0, 0.5)
        params["skip_drop"] = trial.suggest_float("skip_drop", 0.0, 0.7)
        params["one_drop"] = trial.suggest_categorical("one_drop", [False, True])

    return resolve_optuna_model_parameters(regressor, params)


def _lightgbm_trial_parameters(
    trial: optuna.trial.Trial,
    model_training_best_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
) -> dict[str, Any]:

    # Parameter order: boosting -> tree structure -> leaf constraints ->
    #                  sampling -> regularization -> binning
    default_ranges: dict[str, tuple[float, float]] = {
        # Boosting/Training
        "n_estimators": (50, 3000),
        "learning_rate": (0.005, 0.3),
        # Tree structure
        "num_leaves": (8, 512),
        # Leaf constraints
        "min_child_weight": (1e-5, 10.0),
        "min_child_samples": (1, 200),
        "min_split_gain": (1e-8, 1.0),
        # Sampling
        "subsample": (0.4, 1.0),
        "subsample_freq": (1, 7),
        "colsample_bytree": (0.4, 1.0),
        # Regularization
        "reg_alpha": (1e-8, 10.0),
        "reg_lambda": (1e-8, 10.0),
        # Binning
        "max_bin": (63, 255),
    }
    log_scaled_params = {
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "min_child_weight",
        "min_split_gain",
        "reg_alpha",
        "reg_lambda",
    }

    ranges = _reduce_parameter_ranges(
        default_ranges,
        log_scaled_params,
        space_reduction=space_reduction,
        model_training_best_parameters=model_training_best_parameters,
        space_fraction=space_fraction,
    )

    boosting_type = trial.suggest_categorical("boosting_type", _LIGHTGBM_BOOSTING_TYPES)

    params: dict[str, Any] = {
        # Boosting/Training
        "boosting_type": boosting_type,
        "n_estimators": _optuna_suggest_int_from_range(
            trial, "n_estimators", ranges["n_estimators"], min_val=1, log=True
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            ranges["learning_rate"][0],
            ranges["learning_rate"][1],
            log=True,
        ),
        # Tree structure
        "num_leaves": _optuna_suggest_int_from_range(
            trial, "num_leaves", ranges["num_leaves"], min_val=2, log=True
        ),
        # Leaf constraints
        "min_child_weight": trial.suggest_float(
            "min_child_weight",
            ranges["min_child_weight"][0],
            ranges["min_child_weight"][1],
            log=True,
        ),
        "min_child_samples": _optuna_suggest_int_from_range(
            trial, "min_child_samples", ranges["min_child_samples"], min_val=1
        ),
        "min_split_gain": trial.suggest_float(
            "min_split_gain",
            ranges["min_split_gain"][0],
            ranges["min_split_gain"][1],
            log=True,
        ),
        # Sampling
        "subsample": trial.suggest_float(
            "subsample", ranges["subsample"][0], ranges["subsample"][1]
        ),
        "subsample_freq": _optuna_suggest_int_from_range(
            trial, "subsample_freq", ranges["subsample_freq"], min_val=1
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            ranges["colsample_bytree"][0],
            ranges["colsample_bytree"][1],
        ),
        # Regularization
        "reg_alpha": trial.suggest_float(
            "reg_alpha", ranges["reg_alpha"][0], ranges["reg_alpha"][1], log=True
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda", ranges["reg_lambda"][0], ranges["reg_lambda"][1], log=True
        ),
        # Binning
        "max_bin": _optuna_suggest_int_from_range(trial, "max_bin", ranges["max_bin"], min_val=2),
    }

    if boosting_type == _LIGHTGBM_BOOSTING_TYPES[1]:  # "dart"
        params["xgboost_dart_mode"] = trial.suggest_categorical("xgboost_dart_mode", [False, True])
        params["drop_rate"] = trial.suggest_float("drop_rate", 0.0, 0.5)
        params["skip_drop"] = trial.suggest_float("skip_drop", 0.0, 0.7)
        params["max_drop"] = trial.suggest_int("max_drop", 10, 100)
        params["uniform_drop"] = trial.suggest_categorical("uniform_drop", [False, True])

    return params


def _histgradientboosting_trial_parameters(
    trial: optuna.trial.Trial,
    regressor: Regressor,
    model_training_best_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
) -> dict[str, Any]:

    # Parameter order: boosting -> tree structure -> leaf constraints ->
    #                  sampling -> regularization -> binning -> early stopping
    default_ranges: dict[str, tuple[float, float]] = {
        # Boosting/Training
        "max_iter": (100, 2000),
        "learning_rate": (0.01, 0.3),
        # Tree structure
        "max_leaf_nodes": (15, 255),
        # Leaf constraints
        "min_samples_leaf": (5, 150),
        # Sampling
        "max_features": (0.5, 1.0),
        # Regularization
        "l2_regularization": (1e-8, 10.0),
        # Binning
        "max_bins": (63, 255),
        # Early stopping
        "n_iter_no_change": (5, 20),
        "tol": (1e-7, 1e-3),
    }
    log_scaled_params = {
        "max_iter",
        "learning_rate",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
        "tol",
    }

    ranges = _reduce_parameter_ranges(
        default_ranges,
        log_scaled_params,
        space_reduction=space_reduction,
        model_training_best_parameters=model_training_best_parameters,
        space_fraction=space_fraction,
    )

    l2_regularization_zero = trial.suggest_categorical("l2_regularization_zero", [False, True])
    if l2_regularization_zero:
        l2_regularization = 0.0
    else:
        l2_regularization = trial.suggest_float(
            "l2_regularization",
            ranges["l2_regularization"][0],
            ranges["l2_regularization"][1],
            log=True,
        )

    max_depth = trial.suggest_categorical("max_depth", [None, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15])

    max_leaf_nodes_range = ranges["max_leaf_nodes"]
    if isinstance(max_depth, int) and max_depth > 0:
        max_leaf_nodes_range = (
            max_leaf_nodes_range[0],
            min(max_leaf_nodes_range[1], float(2**max_depth)),
        )

    params = {
        # Boosting/Training
        "max_iter": _optuna_suggest_int_from_range(
            trial, "max_iter", ranges["max_iter"], min_val=1, log=True
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            ranges["learning_rate"][0],
            ranges["learning_rate"][1],
            log=True,
        ),
        # Tree structure
        "max_depth": max_depth,
        "max_leaf_nodes": _optuna_suggest_int_from_range(
            trial, "max_leaf_nodes", max_leaf_nodes_range, min_val=2, log=True
        ),
        # Leaf constraints
        "min_samples_leaf": _optuna_suggest_int_from_range(
            trial,
            "min_samples_leaf",
            ranges["min_samples_leaf"],
            min_val=1,
            log=True,
        ),
        # Sampling
        "max_features": trial.suggest_float(
            "max_features",
            ranges["max_features"][0],
            ranges["max_features"][1],
        ),
        # Regularization
        "l2_regularization": l2_regularization,
        "l2_regularization_zero": l2_regularization_zero,
        # Binning
        "max_bins": _optuna_suggest_int_from_range(
            trial, "max_bins", ranges["max_bins"], min_val=2
        ),
        # Early stopping
        "n_iter_no_change": _optuna_suggest_int_from_range(
            trial, "n_iter_no_change", ranges["n_iter_no_change"], min_val=1
        ),
        "tol": trial.suggest_float(
            "tol",
            ranges["tol"][0],
            ranges["tol"][1],
            log=True,
        ),
    }
    return resolve_optuna_model_parameters(regressor, params)


def _ngboost_trial_parameters(
    trial: optuna.trial.Trial,
    model_training_best_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
) -> dict[str, Any]:

    # Parameter order: boosting -> tree structure -> sampling -> early stopping -> distribution
    default_ranges: dict[str, tuple[float, float]] = {
        # Boosting/Training
        "n_estimators": (200, 2000),
        "learning_rate": (0.001, 0.3),
        # Tree structure
        "max_depth": (2, 6),
        "min_samples_split": (2, 20),
        "min_samples_leaf": (1, 8),
        "ccp_alpha": (0.0, 0.1),
        # Sampling
        "minibatch_frac": (0.6, 1.0),
        "col_sample": (0.4, 1.0),
        # Early stopping
        "tol": (1e-5, 1e-3),
    }
    log_scaled_params = {
        "n_estimators",
        "learning_rate",
        "tol",
    }

    ranges = _reduce_parameter_ranges(
        default_ranges,
        log_scaled_params,
        space_reduction=space_reduction,
        model_training_best_parameters=model_training_best_parameters,
        space_fraction=space_fraction,
    )

    return {
        # Boosting/Training
        "n_estimators": _optuna_suggest_int_from_range(
            trial, "n_estimators", ranges["n_estimators"], min_val=1, log=True
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            ranges["learning_rate"][0],
            ranges["learning_rate"][1],
            log=True,
        ),
        # Tree structure
        "max_depth": _optuna_suggest_int_from_range(
            trial, "max_depth", ranges["max_depth"], min_val=1
        ),
        "min_samples_split": _optuna_suggest_int_from_range(
            trial, "min_samples_split", ranges["min_samples_split"], min_val=2
        ),
        "min_samples_leaf": _optuna_suggest_int_from_range(
            trial, "min_samples_leaf", ranges["min_samples_leaf"], min_val=1
        ),
        "ccp_alpha": trial.suggest_float(
            "ccp_alpha",
            ranges["ccp_alpha"][0],
            ranges["ccp_alpha"][1],
        ),
        # Sampling
        "minibatch_frac": trial.suggest_float(
            "minibatch_frac",
            ranges["minibatch_frac"][0],
            ranges["minibatch_frac"][1],
        ),
        "col_sample": trial.suggest_float(
            "col_sample",
            ranges["col_sample"][0],
            ranges["col_sample"][1],
        ),
        # Early stopping
        "tol": trial.suggest_float(
            "tol",
            ranges["tol"][0],
            ranges["tol"][1],
            log=True,
        ),
        # Distribution
        "dist": trial.suggest_categorical("dist", _NGBOOST_DISTRIBUTIONS[:2]),
    }


def _catboost_trial_parameters(
    trial: optuna.trial.Trial,
    model_training_best_parameters: dict[str, Any],
    model_training_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
) -> dict[str, Any]:

    # Parameter order: boosting -> tree structure -> regularization -> sampling
    task_type = model_training_parameters.get("task_type", _CATBOOST_TASK_TYPES[0])  # "CPU"
    loss_function = model_training_parameters.get("loss_function", _CATBOOST_DEFAULT_LOSS)

    if task_type == _CATBOOST_TASK_TYPES[1]:  # "GPU"
        gpu_vram_gb = model_training_parameters.get("gpu_vram_gb", _CATBOOST_GPU_VRAM_DEFAULT)
        matched_vram_gb = max(
            (v for v in _CATBOOST_GPU_VRAM_PARAM_RANGES if v <= gpu_vram_gb),
            default=min(_CATBOOST_GPU_VRAM_PARAM_RANGES.keys()),
        )
        param_ranges = _CATBOOST_GPU_VRAM_PARAM_RANGES[matched_vram_gb]

        if loss_function in _CATBOOST_GPU_PAIRWISE_LOSS_FUNCTIONS:
            max_depth = min(8, param_ranges["depth"][1])
        else:
            max_depth = param_ranges["depth"][1]

        default_ranges: dict[str, tuple[float, float]] = {
            # Boosting/Training
            "iterations": (100, 2000),
            "learning_rate": (0.001, 0.3),
            # Tree structure
            "depth": (param_ranges["depth"][0], max_depth),
            "min_data_in_leaf": (1, 20),
            "border_count": param_ranges["border_count"],
            "max_ctr_complexity": param_ranges["max_ctr_complexity"],
            # Regularization
            "l2_leaf_reg": (1, 10),
            "model_size_reg": (0.0, 1.0),
            # Sampling/Randomization
            "bagging_temperature": (0, 10),
            "random_strength": (1, 20),
            "rsm": (0.5, 1.0),
            "subsample": (0.6, 1.0),
        }
        bootstrap_options = _CATBOOST_BOOTSTRAP_TYPES[:2]
        boosting_type_options = _CATBOOST_BOOSTING_TYPES[:1]
    else:  # CPU
        default_ranges: dict[str, tuple[float, float]] = {
            # Boosting/Training
            "iterations": (100, 2000),
            "learning_rate": (0.001, 0.3),
            # Tree structure
            "depth": (4, 10),
            "min_data_in_leaf": (1, 20),
            # Regularization
            "l2_leaf_reg": (1, 10),
            "model_size_reg": (0.0, 1.0),
            # Sampling/Randomization
            "bagging_temperature": (0, 10),
            "random_strength": (1, 20),
            "rsm": (0.5, 1.0),
            "subsample": (0.6, 1.0),
        }
        bootstrap_options = _CATBOOST_BOOTSTRAP_TYPES
        boosting_type_options = _CATBOOST_BOOSTING_TYPES

    log_scaled_params = {
        "iterations",
        "learning_rate",
        "l2_leaf_reg",
        "random_strength",
    }

    ranges = _reduce_parameter_ranges(
        default_ranges,
        log_scaled_params,
        space_reduction=space_reduction,
        model_training_best_parameters=model_training_best_parameters,
        space_fraction=space_fraction,
    )

    boosting_type = trial.suggest_categorical("boosting_type", boosting_type_options)
    bootstrap_type = trial.suggest_categorical("bootstrap_type", bootstrap_options)
    grow_policy = trial.suggest_categorical("grow_policy", _CATBOOST_GROW_POLICIES)
    if (
        boosting_type == _CATBOOST_BOOSTING_TYPES[1]  # "Ordered"
        and grow_policy != _CATBOOST_GROW_POLICIES[0]  # "SymmetricTree"
    ):
        raise optuna.TrialPruned("Ordered boosting is not supported for nonsymmetric trees")

    params: dict[str, Any] = {
        # Boosting/Training
        "boosting_type": boosting_type,
        "iterations": _optuna_suggest_int_from_range(
            trial, "iterations", ranges["iterations"], min_val=1, log=True
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            ranges["learning_rate"][0],
            ranges["learning_rate"][1],
            log=True,
        ),
        # Tree structure
        "depth": _optuna_suggest_int_from_range(trial, "depth", ranges["depth"], min_val=1),
        "min_data_in_leaf": _optuna_suggest_int_from_range(
            trial, "min_data_in_leaf", ranges["min_data_in_leaf"], min_val=1
        ),
        "grow_policy": grow_policy,
        # Regularization
        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg",
            ranges["l2_leaf_reg"][0],
            ranges["l2_leaf_reg"][1],
            log=True,
        ),
        "model_size_reg": trial.suggest_float(
            "model_size_reg",
            ranges["model_size_reg"][0],
            ranges["model_size_reg"][1],
        ),
        # Sampling/Randomization
        "bootstrap_type": bootstrap_type,
        "leaf_estimation_method": trial.suggest_categorical(
            "leaf_estimation_method", ["Newton", "Gradient"]
        ),
        "random_strength": trial.suggest_float(
            "random_strength",
            ranges["random_strength"][0],
            ranges["random_strength"][1],
            log=True,
        ),
    }

    if (
        task_type == _CATBOOST_TASK_TYPES[0]  # "CPU"
        or loss_function in _CATBOOST_GPU_RSM_LOSS_FUNCTIONS
    ):
        params["rsm"] = trial.suggest_float(
            "rsm",
            ranges["rsm"][0],
            ranges["rsm"][1],
        )

    if bootstrap_type == _CATBOOST_BOOTSTRAP_TYPES[0]:  # "Bayesian"
        params["bagging_temperature"] = trial.suggest_float(
            "bagging_temperature",
            ranges["bagging_temperature"][0],
            ranges["bagging_temperature"][1],
        )

    if bootstrap_type in _CATBOOST_BOOTSTRAP_TYPES[1:]:
        params["subsample"] = trial.suggest_float(
            "subsample",
            ranges["subsample"][0],
            ranges["subsample"][1],
        )

    if task_type == _CATBOOST_TASK_TYPES[1]:  # "GPU"
        params["border_count"] = _optuna_suggest_int_from_range(
            trial, "border_count", ranges["border_count"], min_val=1
        )
        params["max_ctr_complexity"] = _optuna_suggest_int_from_range(
            trial,
            "max_ctr_complexity",
            ranges["max_ctr_complexity"],
            min_val=1,
        )

    return params


def get_optuna_study_model_parameters(
    trial: optuna.trial.Trial,
    regressor: Regressor,
    model_training_best_parameters: dict[str, Any],
    model_training_parameters: dict[str, Any],
    space_reduction: bool,
    space_fraction: float,
) -> dict[str, Any]:
    if regressor not in set(REGRESSORS):
        raise ValueError(enum_error_message("regressor", regressor, REGRESSORS))
    if not isinstance(space_fraction, (int, float)) or not (0.0 <= space_fraction <= 1.0):
        raise ValueError(f"Invalid space_fraction: must be in range [0, 1], got {space_fraction!r}")

    if regressor == _REGRESSOR_SPECS.xgboost.name:
        return _xgboost_trial_parameters(
            trial,
            regressor,
            model_training_best_parameters,
            space_reduction,
            space_fraction,
        )
    elif regressor == _REGRESSOR_SPECS.lightgbm.name:
        return _lightgbm_trial_parameters(
            trial,
            model_training_best_parameters,
            space_reduction,
            space_fraction,
        )
    elif regressor == _REGRESSOR_SPECS.histgradientboostingregressor.name:
        return _histgradientboosting_trial_parameters(
            trial,
            regressor,
            model_training_best_parameters,
            space_reduction,
            space_fraction,
        )
    elif regressor == _REGRESSOR_SPECS.ngboost.name:
        return _ngboost_trial_parameters(
            trial,
            model_training_best_parameters,
            space_reduction,
            space_fraction,
        )
    elif regressor == _REGRESSOR_SPECS.catboost.name:
        return _catboost_trial_parameters(
            trial,
            model_training_best_parameters,
            model_training_parameters,
            space_reduction,
            space_fraction,
        )
    else:
        raise ValueError(enum_error_message("regressor", regressor, REGRESSORS))


@lru_cache(maxsize=_CACHE_MAXSIZE_LARGE)
def largest_divisor_to_step(integer: int, step: int) -> int | None:
    if not isinstance(integer, int) or integer <= 0:
        raise ValueError(f"Invalid integer value {integer!r}: must be a positive integer")
    if not isinstance(step, int) or step <= 0:
        raise ValueError(f"Invalid step value {step!r}: must be a positive integer")

    if step == 1 or integer % step == 0:
        return integer

    best_divisor: int | None = None
    max_divisor = math.isqrt(integer)
    for i in range(1, max_divisor + 1):
        if integer % i != 0:
            continue
        j = integer // i
        if j % step == 0:
            return j
        if i % step == 0:
            best_divisor = i

    return best_divisor


def soft_extremum(series: pd.Series, alpha: float) -> float:
    values = series.to_numpy()
    if values.size == 0:
        return np.nan
    finite_mask = np.isfinite(values)
    if not finite_mask.any():
        return np.nan
    if np.isclose(alpha, 0.0):
        return float(np.nanmean(values))
    scaled_values = alpha * values
    max_scaled_values = np.nanmax(scaled_values)
    if not np.isfinite(max_scaled_values):
        return values[np.nanargmax(scaled_values)]
    shifted_exponentials = np.exp(scaled_values - max_scaled_values)
    sum_exponentials = np.nansum(shifted_exponentials)
    if not np.isfinite(sum_exponentials) or sum_exponentials <= 0.0:
        return values[np.nanargmax(scaled_values)]
    return nan_average(values, weights=shifted_exponentials)


@lru_cache(maxsize=_CACHE_MAXSIZE_SMALL)
def get_min_max_label_period_candles(
    fit_live_predictions_candles: int,
    candles_step: int,
    min_label_period_candles: int = 12,
    max_label_period_candles: int = 24,
    min_label_period_candles_fallback: int = 12,
    max_label_period_candles_fallback: int = 24,
    max_period_candles: int = 48,
    max_horizon_fraction: float = 1.0 / 3.0,
) -> tuple[int, int, int]:
    if min_label_period_candles > max_label_period_candles:
        raise ValueError(
            f"Invalid label_period_candles range: min must be <= max, "
            f"got min={min_label_period_candles!r}, max={max_label_period_candles!r}"
        )

    capped_period_candles = max(1, floor_to_step(max_period_candles, candles_step))
    capped_horizon_candles = max(
        1,
        floor_to_step(
            max(1, math.ceil(fit_live_predictions_candles * max_horizon_fraction)),
            candles_step,
        ),
    )
    max_label_period_candles = min(
        max_label_period_candles, capped_period_candles, capped_horizon_candles
    )

    if min_label_period_candles > max_label_period_candles:
        fallback_high = min(
            max_label_period_candles_fallback,
            capped_period_candles,
            capped_horizon_candles,
        )
        return (
            min(min_label_period_candles_fallback, fallback_high),
            fallback_high,
            1,
        )

    if candles_step <= (max_label_period_candles - min_label_period_candles):
        low = ceil_to_step(min_label_period_candles, candles_step)
        high = floor_to_step(max_label_period_candles, candles_step)
        if low > high:
            low, high, candles_step = (
                min_label_period_candles,
                max_label_period_candles,
                1,
            )
    else:
        low, high, candles_step = min_label_period_candles, max_label_period_candles, 1

    return low, high, candles_step


def _validate_step_args(value: float, step: int) -> None:
    if not isinstance(value, (int, float)):
        raise ValueError(f"Invalid value {value!r}: must be an integer or float")
    if not isinstance(step, int) or step <= 0:
        raise ValueError(f"Invalid step value {step!r}: must be a positive integer")


@lru_cache(maxsize=_CACHE_MAXSIZE_LARGE)
def round_to_step(value: float, step: int) -> int:
    """
    Round a value to the nearest multiple of a given step.
    :param value: The value to round.
    :param step: The step size to round to (must be a positive integer).
    :return: The rounded value.
    :raises ValueError: If step is not a positive integer or value is not finite.
    """
    _validate_step_args(value, step)
    if isinstance(value, (int, np.integer)):
        q, r = divmod(value, step)
        twice_r = r * 2
        if twice_r < step:
            return q * step
        if twice_r > step:
            return (q + 1) * step
        return int(round(value / step) * step)
    if not np.isfinite(value):
        raise ValueError(f"Invalid value {value!r}: must be finite")
    return int(round(float(value) / step) * step)


def _step_round(
    value: float,
    step: int,
    int_op: Callable[[int, int], int],
    float_op: Callable[[float], int],
) -> int:
    _validate_step_args(value, step)
    if isinstance(value, (int, np.integer)):
        return int(int_op(int(value), step) * step)
    if not np.isfinite(value):
        raise ValueError(f"Invalid value {value!r}: must be finite")
    return int(float_op(float(value) / step) * step)


@lru_cache(maxsize=_CACHE_MAXSIZE_LARGE)
def ceil_to_step(value: float, step: int) -> int:
    return _step_round(value, step, lambda v, s: -(-v // s), math.ceil)


@lru_cache(maxsize=_CACHE_MAXSIZE_LARGE)
def floor_to_step(value: float, step: int) -> int:
    return _step_round(value, step, lambda v, s: v // s, math.floor)


def get_label_defaults(
    feature_parameters: dict[str, Any],
    logger: Logger,
    *,
    default_min_label_period_candles: int = DEFAULT_MIN_LABEL_PERIOD_CANDLES,
    default_max_label_period_candles: int = DEFAULT_MAX_LABEL_PERIOD_CANDLES,
    default_min_label_natr_multiplier: float = DEFAULT_MIN_LABEL_NATR_MULTIPLIER,
    default_max_label_natr_multiplier: float = DEFAULT_MAX_LABEL_NATR_MULTIPLIER,
) -> tuple[int, float]:
    min_label_natr_multiplier = feature_parameters.get(
        "min_label_natr_multiplier", default_min_label_natr_multiplier
    )
    max_label_natr_multiplier = feature_parameters.get(
        "max_label_natr_multiplier", default_max_label_natr_multiplier
    )
    min_label_natr_multiplier, max_label_natr_multiplier = validate_range(
        min_label_natr_multiplier,
        max_label_natr_multiplier,
        logger,
        name="label_natr_multiplier",
        default_min=default_min_label_natr_multiplier,
        default_max=default_max_label_natr_multiplier,
        allow_equal=False,
        non_negative=True,
        finite_only=True,
    )
    feature_parameters["min_label_natr_multiplier"] = min_label_natr_multiplier
    feature_parameters["max_label_natr_multiplier"] = max_label_natr_multiplier
    default_label_natr_multiplier = float(
        midpoint(min_label_natr_multiplier, max_label_natr_multiplier)
    )
    feature_parameters.setdefault("label_natr_multiplier", default_label_natr_multiplier)

    min_label_period_candles = feature_parameters.get(
        "min_label_period_candles", default_min_label_period_candles
    )
    max_label_period_candles = feature_parameters.get(
        "max_label_period_candles", default_max_label_period_candles
    )
    min_label_period_candles, max_label_period_candles = validate_range(
        min_label_period_candles,
        max_label_period_candles,
        logger,
        name="label_period_candles",
        default_min=default_min_label_period_candles,
        default_max=default_max_label_period_candles,
        allow_equal=True,
        non_negative=True,
        finite_only=True,
    )
    feature_parameters["min_label_period_candles"] = min_label_period_candles
    feature_parameters["max_label_period_candles"] = max_label_period_candles
    default_label_period_candles = round(
        midpoint(min_label_period_candles, max_label_period_candles)
    )

    return default_label_period_candles, default_label_natr_multiplier
