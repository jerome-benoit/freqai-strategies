#!/usr/bin/env python3
"""Synthetic reward space analysis utilities for ReforceXY.

Implements sample generation, reward computation with PBRS, statistical analysis,
and feature importance calculation with reproducible parameter hashing.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import math
import numbers
import pickle
import random
import warnings
from decimal import Decimal
from enum import Enum, IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import entropy, probplot

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sklearn.ensemble import RandomForestRegressor as RandomForestRegressorType
else:
    RandomForestRegressorType = Any
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import partial_dependence, permutation_importance
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
except Exception:
    RandomForestRegressor = None
    partial_dependence = None
    permutation_importance = None
    r2_score = None
    train_test_split = None

AttenuationMode = Literal["sqrt", "linear", "power", "half_life"]
TransformFunction = Literal["tanh", "softsign", "arctan", "sigmoid", "clip", "softsign_sqrt"]
ExitPotentialMode = Literal[
    "canonical", "non_canonical", "progressive_release", "spike_cancel", "retain_previous"
]


class Actions(IntEnum):
    Neutral = 0
    Long_enter = 1
    Long_exit = 2
    Short_enter = 3
    Short_exit = 4


class Positions(Enum):
    Short = 0
    Long = 1
    Neutral = 0.5


# Mathematical constants pre-computed for performance
_LOG_2 = math.log(2.0)

DEFAULT_IDLE_DURATION_MULTIPLIER = 4

# Tolerance for observed PBRS identities, boundaries, and zero additive components.
PBRS_INVARIANCE_TOL: float = 1e-6
# Default discount factor γ for potential-based reward shaping
POTENTIAL_GAMMA_DEFAULT: float = 0.95

# Default risk/reward ratio (RR)
RISK_REWARD_RATIO_DEFAULT: float = 2.0

# Supported attenuation modes
ATTENUATION_MODES: tuple[str, ...] = ("sqrt", "linear", "power", "half_life")

# Internal numeric guards and behavior toggles
INTERNAL_GUARDS: dict[str, float] = {
    "moment_extreme_threshold": 1e4,
    "bootstrap_min_recommended": 200,
    "sim_pnl_conservation_tol": 1e-10,
    "sim_zero_pnl_epsilon": 1e-12,
    "sim_zero_reward_epsilon": 1e-12,
    "sim_extreme_pnl_threshold": 0.2,
    "histogram_epsilon": 1e-10,
    "efficiency_min_range_epsilon": 1e-6,
    "efficiency_min_range_fraction": 0.01,
}

# PBRS constants
ALLOWED_TRANSFORMS = {
    "tanh",
    "softsign",
    "arctan",
    "sigmoid",
    "softsign_sqrt",
    "clip",
}
ALLOWED_EXIT_POTENTIAL_MODES = {
    "canonical",
    "non_canonical",
    "progressive_release",
    "spike_cancel",
    "retain_previous",
}

# Supported trading modes
TRADING_MODES: tuple[str, ...] = ("spot", "margin", "futures")

# Supported p-value adjustment methods
ADJUST_METHODS: tuple[str, ...] = ("none", "benjamini_hochberg")


DEFAULT_MODEL_REWARD_PARAMETERS: RewardParams = {
    "invalid_action": -2.0,
    "base_factor": 100.0,
    # Idle penalty defaults
    "idle_penalty_ratio": 1.0,
    "idle_penalty_power": 1.025,
    "max_trade_duration_candles": 128,
    # Fallback: DEFAULT_IDLE_DURATION_MULTIPLIER * max_trade_duration_candles
    "max_idle_duration_candles": None,
    # Hold penalty defaults
    "hold_penalty_ratio": 1.0,
    "hold_penalty_power": 1.025,
    # Exit attenuation defaults
    "exit_attenuation_mode": "linear",
    "exit_plateau": True,
    "exit_plateau_grace": 1.0,
    "exit_linear_slope": 1.0,
    "exit_power_tau": 0.5,
    "exit_half_life": 0.5,
    # Efficiency factor defaults
    "efficiency_weight": 1.0,
    "efficiency_center": 0.5,
    # Profit factor defaults
    "win_reward_factor": 2.0,
    "pnl_amplification_sensitivity": 2.0,
    # Invariant / safety defaults
    "check_invariants": True,
    "exit_factor_threshold": 1000.0,
    # === PBRS PARAMETERS ===
    # Potential-based reward shaping core parameters
    # Discount factor γ for potential term (0 ≤ γ ≤ 1)
    "potential_gamma": POTENTIAL_GAMMA_DEFAULT,
    # Exit potential modes: canonical | non_canonical | progressive_release | spike_cancel | retain_previous
    "exit_potential_mode": "canonical",
    "exit_potential_decay": 0.5,
    # Hold potential (PBRS function Φ)
    "hold_potential_enabled": False,
    "hold_potential_ratio": 0.001,
    "hold_potential_gain": 1.0,
    "hold_potential_transform_pnl": "tanh",
    "hold_potential_transform_duration": "tanh",
    # Entry additive (non-PBRS additive term)
    "entry_additive_enabled": False,
    "entry_additive_ratio": 0.0625,
    "entry_additive_gain": 1.0,
    "entry_additive_transform_pnl": "tanh",
    "entry_additive_transform_duration": "tanh",
    "entry_fee_rate": 0.0,
    "exit_fee_rate": 0.0,
    # Exit additive (non-PBRS additive term)
    "exit_additive_enabled": False,
    "exit_additive_ratio": 0.0625,
    "exit_additive_gain": 1.0,
    "exit_additive_transform_pnl": "tanh",
    "exit_additive_transform_duration": "tanh",
}

DEFAULT_MODEL_REWARD_PARAMETERS_HELP: dict[str, str] = {
    "invalid_action": "Penalty for invalid actions",
    "base_factor": "Base reward scale",
    "idle_penalty_power": "Idle penalty exponent",
    "idle_penalty_ratio": "Idle penalty ratio",
    "max_trade_duration_candles": "Trade duration cap (candles)",
    "max_idle_duration_candles": "Idle duration threshold (candles)",
    "hold_penalty_ratio": "Hold penalty ratio",
    "hold_penalty_power": "Hold penalty exponent",
    "exit_attenuation_mode": "Exit kernel (sqrt|linear|power|half_life)",
    "exit_plateau": "Use plateau before attenuation",
    "exit_plateau_grace": "Plateau grace duration ratio",
    "exit_linear_slope": "Linear kernel slope",
    "exit_power_tau": "Tau for power kernel (0,1]",
    "exit_half_life": "Half-life for exp kernel",
    "efficiency_weight": "Efficiency weight",
    "efficiency_center": "Efficiency pivot in [0,1]",
    "win_reward_factor": "Profit overshoot bonus factor",
    "pnl_amplification_sensitivity": "PnL amplification sensitivity",
    "check_invariants": "Enable runtime invariant checks",
    "exit_factor_threshold": "Warn if |exit_factor| exceeds",
    # PBRS parameters
    "potential_gamma": "PBRS discount γ (0-1)",
    "exit_potential_mode": "Exit potential mode (canonical|non_canonical|progressive_release|spike_cancel|retain_previous)",
    "exit_potential_decay": "Decay for progressive_release (0-1)",
    "hold_potential_enabled": "Enable hold potential Φ",
    "hold_potential_ratio": "Hold potential ratio",
    "hold_potential_gain": "Hold potential gain",
    "hold_potential_transform_pnl": "Hold PnL transform",
    "hold_potential_transform_duration": "Hold duration transform",
    "entry_additive_enabled": "Enable entry additive",
    "entry_additive_ratio": "Entry additive ratio",
    "entry_additive_gain": "Entry additive gain",
    "entry_additive_transform_pnl": "Entry PnL transform",
    "entry_additive_transform_duration": "Entry duration transform",
    "entry_fee_rate": "Entry fee rate",
    "exit_fee_rate": "Exit fee rate",
    "exit_additive_enabled": "Enable exit additive",
    "exit_additive_ratio": "Exit additive ratio",
    "exit_additive_gain": "Exit additive gain",
    "exit_additive_transform_pnl": "Exit PnL transform",
    "exit_additive_transform_duration": "Exit duration transform",
}


# ---------------------------------------------------------------------------
# Parameter validation utilities
# ---------------------------------------------------------------------------

_PARAMETER_BOUNDS: dict[str, dict[str, float]] = {
    # key: {min: ..., max: ...}  (bounds are inclusive where it makes sense)
    "invalid_action": {"max": 0.0},  # penalty should be <= 0
    "base_factor": {"min": 0.0},
    "idle_penalty_power": {"min": 0.0},
    "idle_penalty_ratio": {"min": 0.0},
    "max_trade_duration_candles": {"min": 1.0},
    "max_idle_duration_candles": {"min": 0.0},
    "hold_penalty_ratio": {"min": 0.0},
    "hold_penalty_power": {"min": 0.0},
    "exit_linear_slope": {"min": 0.0},
    "exit_plateau_grace": {"min": 0.0},
    "exit_power_tau": {"min": 1e-6, "max": 1.0},  # open (0,1] approximated
    "exit_half_life": {"min": 1e-6},
    "efficiency_weight": {"min": 0.0, "max": 2.0},
    "efficiency_center": {"min": 0.0, "max": 1.0},
    "win_reward_factor": {"min": 0.0},
    "pnl_amplification_sensitivity": {"min": 1e-6},
    # PBRS parameter bounds
    "potential_gamma": {"min": 0.0, "max": 1.0},
    "exit_potential_decay": {"min": 0.0, "max": 1.0},
    "hold_potential_ratio": {"min": 0.0},
    "hold_potential_gain": {"min": 0.0},
    "entry_additive_ratio": {"min": 0.0},
    "entry_additive_gain": {"min": 0.0},
    "entry_fee_rate": {"min": 0.0, "max": 0.1},
    "exit_fee_rate": {"min": 0.0, "max": 0.1},
    "exit_additive_ratio": {"min": 0.0},
    "exit_additive_gain": {"min": 0.0},
}

RewardParamValue = float | np.integer[Any] | np.floating[Any] | str | bool | None
RewardParams = dict[str, RewardParamValue]


class RewardDiagnosticsWarning(RuntimeWarning):
    """Warning category for reward space diagnostic graceful fallbacks.

    Enables selective filtering in tests or CLI harness while leaving other
    runtime warnings unaffected.
    """

    pass


def _warn_unknown_mode(
    mode_type: str,
    provided_value: Any,
    valid_values: Iterable[str],
    fallback_value: str,
    stacklevel: int = 2,
) -> None:
    """Emit standardized warning for unknown mode values.

    Args:
        mode_type: Type of mode (e.g., "exit_attenuation_mode")
        provided_value: The invalid value that was provided
        valid_values: Iterable of valid values
        fallback_value: The value being used as fallback
        stacklevel: Stack level for warnings.warn
    """
    valid_sorted = sorted(valid_values)
    warnings.warn(
        f"Param: unknown {mode_type} '{provided_value}', "
        f"expected one of: {valid_sorted}; falling back to '{fallback_value}'",
        RewardDiagnosticsWarning,
        stacklevel=stacklevel,
    )


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off"}:
        return False
    # Unsupported type
    raise ValueError(f"Param: unrecognized boolean literal {value!r}")


def _get_bool_param(params: RewardParams, key: str, default: bool | None = None) -> bool:
    """Extract boolean parameter with type safety.

    Args:
        params: Parameter dictionary to extract from.
        key: Parameter key to look up.
        default: Fallback value. If None, looks up from DEFAULT_MODEL_REWARD_PARAMETERS.

    Returns:
        Boolean value with fallback chain: params[key] -> default -> canonical default.
    """
    if default is None:
        default = DEFAULT_MODEL_REWARD_PARAMETERS.get(key)
    value = params.get(key, default)
    try:
        return _to_bool(value)
    except Exception:
        return bool(default) if default is not None else False


def _resolve_additive_enablement(
    exit_potential_mode: str,
    entry_additive_enabled_raw: bool,
    exit_additive_enabled_raw: bool,
) -> tuple[bool, bool, bool]:
    """Resolve effective additive enablement.

    Canonical exit mode suppresses additive terms at runtime, even if they were
    requested/enabled in configuration.

    Returns:
        (entry_additive_effective, exit_additive_effective, additives_suppressed)
    """

    resolved_mode = _resolve_exit_potential_mode(exit_potential_mode)
    entry_additive_effective = (
        bool(entry_additive_enabled_raw) if resolved_mode != "canonical" else False
    )
    exit_additive_effective = (
        bool(exit_additive_enabled_raw) if resolved_mode != "canonical" else False
    )
    additives_suppressed = resolved_mode == "canonical" and bool(
        entry_additive_enabled_raw or exit_additive_enabled_raw
    )
    return entry_additive_effective, exit_additive_effective, additives_suppressed


def _resolve_exit_potential_mode(
    value: Any,
    *,
    warn_invalid: bool = False,
    stacklevel: int = 2,
) -> str:
    """Return a supported exit-potential mode, defaulting invalid values to canonical."""
    if isinstance(value, str) and value in ALLOWED_EXIT_POTENTIAL_MODES:
        return value
    if warn_invalid:
        _warn_unknown_mode(
            "exit_potential_mode",
            value,
            sorted(ALLOWED_EXIT_POTENTIAL_MODES),
            "canonical",
            stacklevel=stacklevel,
        )
    return "canonical"


def _get_float_param(
    params: RewardParams, key: str, default: RewardParamValue | None = None
) -> float:
    """Extract float parameter with type safety and default fallback.

    Args:
        params: Parameter dictionary to extract from.
        key: Parameter key to look up.
        default: Fallback value. If None, looks up from DEFAULT_MODEL_REWARD_PARAMETERS.

    Returns:
        Float value with fallback chain: params[key] -> default -> canonical default.
    """
    if default is None:
        default = DEFAULT_MODEL_REWARD_PARAMETERS.get(key)
    value = params.get(key, default)
    # None -> NaN
    if value is None:
        return np.nan
    # Bool: treat explicitly (avoid surprising True->1.0 unless intentional)
    if isinstance(value, bool):
        return float(int(value))
    # Numeric
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            fval = float(value)
        except (ValueError, TypeError):
            return np.nan
        return fval if np.isfinite(fval) else np.nan
    # String parsing
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return np.nan
        try:
            fval = float(stripped)
        except ValueError:
            return np.nan
        return fval if np.isfinite(fval) else np.nan
    # Unsupported type
    return np.nan


def _clamp_float_to_bounds(
    key: str,
    value: float,
    *,
    bounds: dict[str, float] | None = None,
    strict: bool,
) -> tuple[float, list[str]]:
    """Clamp numeric `value` to bounds for `key`.

    Returns:
        (adjusted_value, reason_parts)

    Notes:
        - Uses `_PARAMETER_BOUNDS` when `bounds` is None.
        - In strict mode, raises on out-of-bounds or non-finite.
        - In relaxed mode, clamps and emits reason tags.
    """

    effective_bounds = bounds if bounds is not None else _PARAMETER_BOUNDS.get(key, {})
    adjusted = float(value)
    reason_parts: list[str] = []

    if "min" in effective_bounds and adjusted < float(effective_bounds["min"]):
        if strict:
            raise ValueError(
                f"Param: '{key}'={adjusted} below min {float(effective_bounds['min'])}"
            )
        adjusted = float(effective_bounds["min"])
        reason_parts.append(f"min={float(effective_bounds['min'])}")

    if "max" in effective_bounds and adjusted > float(effective_bounds["max"]):
        if strict:
            raise ValueError(
                f"Param: '{key}'={adjusted} above max {float(effective_bounds['max'])}"
            )
        adjusted = float(effective_bounds["max"])
        reason_parts.append(f"max={float(effective_bounds['max'])}")

    if not np.isfinite(adjusted):
        if strict:
            raise ValueError(f"Param: '{key}' is non-finite: {adjusted}")
        adjusted = float(effective_bounds.get("min", 0.0))
        reason_parts.append("non_finite_reset")

    return adjusted, reason_parts


def _int_param_fallback(default: RewardParamValue | None) -> int:
    """Coerce an integer-parameter fallback to int, defaulting to 0."""
    if isinstance(default, (int, float, np.integer, np.floating)):
        return int(default)
    return 0


def _parse_int_string_value(stripped: str, default: RewardParamValue | None) -> int:
    """Parse a stripped numeric string as int, falling back on failure."""
    try:
        if any(ch in stripped for ch in (".", "e", "E")):
            fval = float(stripped)
            if not np.isfinite(fval):
                return _int_param_fallback(default)
            return int(fval)
        return int(stripped)
    except (ValueError, OverflowError):
        return _int_param_fallback(default)


def _get_int_param(params: RewardParams, key: str, default: RewardParamValue | None = None) -> int:
    """Extract integer parameter with robust coercion.

    Args:
        params: Parameter dictionary to extract from.
        key: Parameter key to look up.
        default: Fallback value. If None, looks up from DEFAULT_MODEL_REWARD_PARAMETERS.

    Behavior:
    - Accept Python/NumPy real scalars and bool/str numeric representations.
    - Non-finite floats -> fallback to default coerced to int (or 0).
    - Strings: strip then parse float/int; on failure fallback.
    - None -> fallback.
    - Return a Python int without an implicit fixed-width clamp.
    """
    if default is None:
        default = DEFAULT_MODEL_REWARD_PARAMETERS.get(key)
    value = params.get(key, default)
    if value is None or isinstance(value, bool):
        return _int_param_fallback(default) if value is None else int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return _int_param_fallback(default)
        try:
            return int(value)
        except (OverflowError, ValueError):
            return _int_param_fallback(default)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return _int_param_fallback(default)
        return _parse_int_string_value(stripped, default)
    # Unsupported type
    return _int_param_fallback(default)


def _get_str_param(params: RewardParams, key: str, default: str | None = None) -> str:
    """Extract string parameter with type safety and default fallback.

    Args:
        params: Parameter dictionary to extract from.
        key: Parameter key to look up.
        default: Fallback value. If None, looks up from DEFAULT_MODEL_REWARD_PARAMETERS.

    Returns:
        String value with fallback chain: params[key] -> default -> canonical default.
    """
    if default is None:
        default_val = DEFAULT_MODEL_REWARD_PARAMETERS.get(key)
        default = str(default_val) if default_val is not None else ""
    value = params.get(key, default)
    if isinstance(value, str):
        return value
    return default


def _compute_duration_ratio(trade_duration: int, max_trade_duration_candles: int) -> float:
    """Compute duration ratio with safe division."""
    return trade_duration / max(1, max_trade_duration_candles)


def _scale_duration(duration: int, ratio: float) -> int:
    """Keep ordinary float truncation; scale extended integers without narrowing."""
    if duration.bit_length() <= 53:
        scaled = duration * ratio
        if math.isfinite(scaled):
            return int(scaled)
    numerator, denominator = ratio.as_integer_ratio()
    product = duration * numerator
    return product // denominator if product >= 0 else -(-product // denominator)


def _resolve_pnl_target(profit_aim: float, risk_reward_ratio: float) -> float:
    """Resolve the effective target used by runtime rewards and analysis diagnostics."""
    target = float(profit_aim * risk_reward_ratio)
    return 0.01 if target <= 0.0 else target


def _is_short_allowed(trading_mode: str) -> bool:
    mode = trading_mode.lower()
    if mode in TRADING_MODES[1:]:  # "margin", "futures"
        return True
    if mode == TRADING_MODES[0]:  # "spot"
        return False
    raise ValueError(
        f"Param: unsupported trading mode '{mode}'. Expected one of: {list(TRADING_MODES)}"
    )


def _fail_safely(reason: str) -> float:
    """Return 0.0 on numeric failure."""
    _ = reason
    return 0.0


def get_max_idle_duration_candles(
    params: RewardParams,
    *,
    max_trade_duration_candles: float | np.integer[Any] | np.floating[Any] | None = None,
) -> int:
    mtd = (
        _get_int_param(
            {"max_trade_duration_candles": max_trade_duration_candles},
            "max_trade_duration_candles",
            0,
        )
        if isinstance(max_trade_duration_candles, (int, float, np.integer, np.floating))
        else 0
    )
    if mtd <= 0:
        mtd = _get_int_param(params, "max_trade_duration_candles")
        if mtd <= 0:
            mtd = int(DEFAULT_MODEL_REWARD_PARAMETERS.get("max_trade_duration_candles", 128))

    default_mid = int(DEFAULT_IDLE_DURATION_MULTIPLIER * int(mtd))
    mid = _get_int_param(params, "max_idle_duration_candles", default_mid)
    return int(mid)


def validate_reward_parameters(
    params: RewardParams,
    strict: bool = True,
) -> tuple[RewardParams, dict[str, dict[str, Any]]]:
    """Clamp parameters to bounds and coerce booleans and numeric overrides.

    Returns a sanitized copy plus adjustments mapping (param -> original/adjusted/reason).
    Behavior:
    - Boolean-like keys are coerced to bool.
    - Native duration bounds are checked before conversion directly to Python int.
    - Finite out-of-range gamma is clamped before float conversion in relaxed mode.
    - Numeric-bounded keys are coerced to float when provided as str/bool/None.
      * In strict mode: raise on non-numeric or out-of-bounds.
      * In relaxed mode: fallback to min bound or 0.0 with adjustment reason.
    - Non-finite numerics fall back to min bound or 0.0 (relaxed) or raise (strict).
    """
    sanitized = dict(params)
    adjustments: dict[str, dict[str, Any]] = {}
    _coerce_bool_keys(sanitized, adjustments, strict=strict)
    _resolve_exit_potential_mode_param(sanitized, adjustments, strict=strict)
    for key, bounds in _PARAMETER_BOUNDS.items():
        if key in sanitized:
            _sanitize_numeric_key(sanitized, adjustments, key, bounds, strict=strict)
    _validate_efficiency_pair(sanitized, adjustments, strict=strict)
    for key in ("max_trade_duration_candles", "max_idle_duration_candles"):
        if key in sanitized:
            sanitized[key] = _get_int_param(sanitized, key)
    return sanitized, adjustments


def _adjustment(original: Any, adjusted: Any, reason: str, *, strict: bool) -> dict[str, Any]:
    """Adjustment record with the active validation mode."""
    return {
        "original": original,
        "adjusted": adjusted,
        "reason": reason,
        "validation_mode": "strict" if strict else "relaxed",
    }


def _coerce_bool_keys(
    sanitized: RewardParams, adjustments: dict[str, dict[str, Any]], *, strict: bool
) -> None:
    """Coerce boolean-like parameter values to bool."""
    for key in (
        "check_invariants",
        "exit_plateau",
        "hold_potential_enabled",
        "entry_additive_enabled",
        "exit_additive_enabled",
    ):
        if key in sanitized:
            original_value = sanitized[key]
            coerced_value = _to_bool(original_value)
            if coerced_value is not original_value:
                sanitized[key] = coerced_value
                adjustments[key] = _adjustment(
                    original_value, coerced_value, "bool_coerce", strict=strict
                )


def _resolve_exit_potential_mode_param(
    sanitized: RewardParams, adjustments: dict[str, dict[str, Any]], *, strict: bool
) -> None:
    """Resolve exit_potential_mode, raising or falling back in relaxed mode."""
    if "exit_potential_mode" not in sanitized:
        return
    original_mode = sanitized["exit_potential_mode"]
    resolved_mode = _resolve_exit_potential_mode(original_mode)
    if resolved_mode == original_mode:
        return
    if strict:
        raise ValueError(
            "Param: 'exit_potential_mode'="
            f"{original_mode!r} must be one of {sorted(ALLOWED_EXIT_POTENTIAL_MODES)}"
        )
    sanitized["exit_potential_mode"] = resolved_mode
    adjustments["exit_potential_mode"] = _adjustment(
        original_mode, resolved_mode, "invalid_choice", strict=strict
    )


def _sanitize_numeric_key(
    sanitized: RewardParams,
    adjustments: dict[str, dict[str, Any]],
    key: str,
    bounds: dict[str, Any],
    *,
    strict: bool,
) -> None:
    """Coerce and clamp one numeric-bounded parameter in place."""
    original_val = sanitized[key]
    if _handle_native_numeric(sanitized, adjustments, key, bounds, original_val, strict=strict):
        return
    _coerce_and_clamp_float(sanitized, adjustments, key, bounds, original_val, strict=strict)


def _handle_native_numeric(
    sanitized: RewardParams,
    adjustments: dict[str, dict[str, Any]],
    key: str,
    bounds: dict[str, Any],
    original_val: Any,
    *,
    strict: bool,
) -> bool:
    """Native duration/gamma handling before binary64 narrowing; True if handled."""
    # Check the native discount before normalization can round it into [0, 1].
    if (
        key == "potential_gamma"
        and strict
        and isinstance(original_val, (int, float, np.integer, np.floating))
        and not bounds["min"] <= original_val <= bounds["max"]
    ):
        raise ValueError(f"Param: '{key}'={original_val!r} outside [0, 1]")
    native_duration = key in ("max_trade_duration_candles", "max_idle_duration_candles")
    if (native_duration or key == "potential_gamma") and isinstance(
        original_val, (int, float, np.integer, np.floating)
    ):
        native_finite = isinstance(original_val, (int, np.integer)) or np.isfinite(original_val)
        if native_finite and (
            native_duration or not bounds["min"] <= original_val <= bounds["max"]
        ):
            _clamp_native_numeric(sanitized, adjustments, key, bounds, original_val, strict=strict)
            return True
    return False


def _coerce_and_clamp_float(
    sanitized: RewardParams,
    adjustments: dict[str, dict[str, Any]],
    key: str,
    bounds: dict[str, Any],
    original_val: Any,
    *,
    strict: bool,
) -> None:
    """Coerce a non-native value to float and clamp it to bounds."""
    # Robust coercion to float using helper (handles None/str/bool/non-finite)
    coerced_val = _get_float_param({key: original_val}, key, np.nan)
    if not np.isfinite(coerced_val):
        _reset_non_numeric(sanitized, adjustments, key, bounds, original_val, strict=strict)
        return
    original_numeric = float(coerced_val)
    # Track type coercion
    if not isinstance(original_val, (int, float)):
        adjustments.setdefault(
            key, _adjustment(original_val, original_numeric, "numeric_coerce", strict=strict)
        )
        sanitized[key] = original_numeric
    adjusted, reason_parts = _clamp_float_to_bounds(
        key, original_numeric, bounds=bounds, strict=strict
    )
    if reason_parts:
        sanitized[key] = adjusted
        prev_reason = adjustments.get(key, {}).get("reason")
        reason: list[str] = []
        if prev_reason:
            reason.append(prev_reason)
        reason.extend(reason_parts)
        adjustments[key] = _adjustment(
            original_val, adjusted, ",".join(reason) if reason else "clamp", strict=strict
        )


def _clamp_native_numeric(
    sanitized: RewardParams,
    adjustments: dict[str, dict[str, Any]],
    key: str,
    bounds: dict[str, Any],
    original_val: Any,
    *,
    strict: bool,
) -> None:
    """Clamp a native duration/gamma value before binary64 narrowing."""
    native_duration = key in ("max_trade_duration_candles", "max_idle_duration_candles")
    adjusted_native = original_val
    reason_parts: list[str] = []
    if "min" in bounds and adjusted_native < bounds["min"]:
        if strict:
            raise ValueError(f"Param: '{key}'={original_val} below min {bounds['min']}")
        adjusted_native = bounds["min"]
        reason_parts.append(f"min={bounds['min']}")
    if "max" in bounds and adjusted_native > bounds["max"]:
        if strict:
            raise ValueError(f"Param: '{key}'={original_val} above max {bounds['max']}")
        adjusted_native = bounds["max"]
        reason_parts.append(f"max={bounds['max']}")
    adjusted_native = int(adjusted_native) if native_duration else float(adjusted_native)
    if not isinstance(original_val, (int, float)):
        reason_parts.insert(0, "numeric_coerce")
    sanitized[key] = adjusted_native
    if reason_parts:
        adjustments[key] = _adjustment(
            original_val, adjusted_native, ",".join(reason_parts), strict=strict
        )


def _reset_non_numeric(
    sanitized: RewardParams,
    adjustments: dict[str, dict[str, Any]],
    key: str,
    bounds: dict[str, Any],
    original_val: Any,
    *,
    strict: bool,
) -> None:
    """Drop derived durations or reset non-numeric values to the min bound."""
    # Treat derived parameters specially: drop to allow downstream derivation
    if key == "max_idle_duration_candles":
        # Remove the key so downstream helpers derive from max_trade_duration_candles
        del sanitized[key]
        adjustments[key] = _adjustment(original_val, None, "derived_default", strict=strict)
        return
    if strict:
        raise ValueError(f"Param: '{key}' is non-numeric or invalid: {original_val!r}")
    adjusted = bounds.get("min", 0.0)
    sanitized[key] = adjusted
    adjustments[key] = _adjustment(original_val, adjusted, "non_numeric_reset", strict=strict)


def _validate_efficiency_pair(
    sanitized: RewardParams, adjustments: dict[str, dict[str, Any]], *, strict: bool
) -> None:
    """The coefficient must stay non-negative at both efficiency interval boundaries."""
    if "efficiency_weight" not in sanitized and "efficiency_center" not in sanitized:
        return
    default_weight = _get_float_param(DEFAULT_MODEL_REWARD_PARAMETERS, "efficiency_weight")
    default_center = _get_float_param(DEFAULT_MODEL_REWARD_PARAMETERS, "efficiency_center")
    weight_value = sanitized.get("efficiency_weight", default_weight)
    center_value = sanitized.get("efficiency_center", default_center)
    weight = float(weight_value) if isinstance(weight_value, (int, float)) else default_weight
    center = float(center_value) if isinstance(center_value, (int, float)) else default_center
    if weight * max(center, 1.0 - center) <= 1.0:
        return
    message = (
        f"Param: efficiency_weight={weight} violates efficiency_weight * "
        "max(efficiency_center, 1 - efficiency_center) <= 1 for "
        f"efficiency_center={center}"
    )
    if strict:
        raise ValueError(message)
    warnings.warn(message + "; falling back to weight=0.0", RewardDiagnosticsWarning, stacklevel=2)
    sanitized["efficiency_weight"] = 0.0
    adjustments["efficiency_weight"] = {
        "original": weight,
        "adjusted": 0.0,
        "reason": "negative_efficiency_guard",
        "validation_mode": "relaxed",
    }


def add_tunable_cli_args(parser: argparse.ArgumentParser) -> None:
    """Dynamically add CLI options for each tunable in DEFAULT_MODEL_REWARD_PARAMETERS.

    Rules:
    - Use the same underscored names as option flags (e.g., --idle_penalty_ratio).
    - Defaults are None so only user-provided values override params.
    - For exit_attenuation_mode, enforce allowed choices (case-sensitive).
    - Skip keys already managed as top-level options (e.g., base_factor) to avoid duplicates.
    """
    skip_keys = {"base_factor"}
    # Choice-constrained tunables: key -> (converter, allowed values).
    choice_specs: dict[str, tuple[type, list[Any]]] = {
        "exit_attenuation_mode": (str, sorted(ATTENUATION_MODES)),
        "exit_plateau": (int, [0, 1]),
        "exit_potential_mode": (str, sorted(ALLOWED_EXIT_POTENTIAL_MODES)),
        "hold_potential_enabled": (int, [0, 1]),
        "entry_additive_enabled": (int, [0, 1]),
        "exit_additive_enabled": (int, [0, 1]),
    }
    for transform_key in (
        "hold_potential_transform_pnl",
        "hold_potential_transform_duration",
        "entry_additive_transform_pnl",
        "entry_additive_transform_duration",
        "exit_additive_transform_pnl",
        "exit_additive_transform_duration",
    ):
        choice_specs[transform_key] = (str, sorted(ALLOWED_TRANSFORMS))
    for key, default in DEFAULT_MODEL_REWARD_PARAMETERS.items():
        if key in skip_keys:
            continue
        help_text = DEFAULT_MODEL_REWARD_PARAMETERS_HELP.get(key, f"Override tunable '{key}'.")
        if key in choice_specs:
            converter, choices = choice_specs[key]
            parser.add_argument(
                f"--{key}", type=converter, choices=choices, default=None, help=help_text
            )
        elif isinstance(default, (int, float)):
            # Map numerics to float; leave strings as str.
            parser.add_argument(f"--{key}", type=float, default=None, help=help_text)
        else:
            parser.add_argument(f"--{key}", type=str, default=None, help=help_text)


@dataclasses.dataclass
class RewardContext:
    """Context for reward computation.

    Attributes
    ----------
    current_pnl : float
        Unrealized PnL of the represented execution or marked next state.
    """

    current_pnl: float
    trade_duration: int
    idle_duration: int
    max_unrealized_profit: float
    min_unrealized_profit: float
    position: Positions
    action: Actions


@dataclasses.dataclass
class RewardBreakdown:
    total: float = 0.0
    invalid_penalty: float = 0.0
    idle_penalty: float = 0.0
    hold_penalty: float = 0.0
    exit_component: float = 0.0
    terminal_liquidation: bool = False
    exit_pnl: float | None = None
    # PBRS components
    reward_shaping: float = 0.0
    entry_additive: float = 0.0
    exit_additive: float = 0.0
    prev_potential: float = 0.0
    next_potential: float = 0.0
    # PBRS helpers
    base_reward: float = 0.0
    pbrs_delta: float = 0.0  # Δ(s,a,s') = γ·Φ(s') - Φ(s)
    invariance_correction: float = 0.0


def _clamp_exit_param(params: RewardParams, key: str, fallback: float) -> float:
    """Read a non-negative exit parameter, warning and falling back below zero."""
    value = _get_float_param(params, key)
    if value < 0.0:
        warnings.warn(
            f"Param: {key}={value} < 0; falling back to {fallback}",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        return fallback
    return value


def _exit_power_alpha(params: RewardParams) -> float:
    """Alpha for the power attenuation kernel from exit_power_tau."""
    if params.get("exit_power_tau", None) is None:
        return 1.0
    tau = _get_float_param(params, "exit_power_tau", np.nan)
    if 0.0 < tau <= 1.0:
        return -math.log(tau) / _LOG_2
    warnings.warn(
        f"Param: exit_power_tau={tau} outside (0,1]; falling back to 1.0",
        RewardDiagnosticsWarning,
        stacklevel=2,
    )
    return 1.0


def _exit_half_life_kernel(dr: float, params: RewardParams) -> float:
    """Half-life attenuation kernel, falling back to 1.0 for invalid half-life."""
    hl = _get_float_param(params, "exit_half_life")
    if hl <= 0.0 or np.isclose(hl, 0.0):
        warnings.warn(
            f"Param: exit_half_life={hl} <= 0; falling back to 1.0",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        return 1.0
    return math.pow(2.0, -dr / hl)


def _compute_time_attenuation_coefficient(
    duration_ratio: float,
    params: RewardParams,
) -> float:
    """
    Calculate time-based attenuation coefficient using configurable strategy.

    Returns a coefficient in [0, 1] for validated parameters.
    """
    if duration_ratio < 0.0:
        duration_ratio = 0.0

    exit_attenuation_mode = _get_str_param(params, "exit_attenuation_mode")
    exit_plateau = _get_bool_param(params, "exit_plateau")
    exit_plateau_grace = _clamp_exit_param(params, "exit_plateau_grace", 0.0)
    exit_linear_slope = _clamp_exit_param(params, "exit_linear_slope", 1.0)

    def _sqrt_kernel(dr: float) -> float:
        return 1.0 / math.sqrt(1.0 + dr)

    def _linear_kernel(dr: float) -> float:
        return 1.0 / (1.0 + exit_linear_slope * dr)

    def _power_kernel(dr: float) -> float:
        return math.pow(1.0 + dr, -_exit_power_alpha(params))

    kernels = {
        "sqrt": _sqrt_kernel,
        "linear": _linear_kernel,
        "power": _power_kernel,
        "half_life": lambda dr: _exit_half_life_kernel(dr, params),
    }
    if exit_plateau:
        if duration_ratio <= exit_plateau_grace:
            effective_dr = 0.0
        else:
            effective_dr = duration_ratio - exit_plateau_grace
    else:
        effective_dr = duration_ratio

    kernel = kernels.get(exit_attenuation_mode)
    if kernel is None:
        _warn_unknown_mode(
            "exit_attenuation_mode",
            exit_attenuation_mode,
            ATTENUATION_MODES,
            "linear",
            stacklevel=2,
        )
        kernel = _linear_kernel

    try:
        time_attenuation_coefficient = kernel(effective_dr)
    except Exception as e:
        warnings.warn(
            f"Param: exit_attenuation_mode='{exit_attenuation_mode}' failed ({e!r}); falling back to 'linear'",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        time_attenuation_coefficient = _linear_kernel(effective_dr)

    return time_attenuation_coefficient


def _get_exit_factor(
    base_factor: float,
    pnl: float,
    pnl_target: float,
    duration_ratio: float,
    context: RewardContext,
    params: RewardParams,
    risk_reward_ratio: float,
) -> float:
    """
    Compute exit reward factor by applying multiplicative coefficients to base_factor.

    Formula: exit_factor = base_factor * time_attenuation_coefficient * pnl_target_coefficient * efficiency_coefficient

    Args:
        base_factor: Base reward value before coefficient adjustments
        pnl: Realized profit/loss
        pnl_target: Target profit threshold (pnl_target = profit_aim * risk_reward_ratio)
        duration_ratio: Trade duration relative to target duration
        context: Trade context with unrealized profit/loss extremes
        params: Reward configuration parameters
        risk_reward_ratio: Risk/reward ratio (must match the value used to calculate pnl_target)

    Returns:
        float: Final exit factor (can be negative for losses)
    """
    if (
        not np.isfinite(base_factor)
        or not np.isfinite(pnl)
        or not np.isfinite(pnl_target)
        or not np.isfinite(duration_ratio)
    ):
        return _fail_safely("non_finite_exit_factor_inputs")

    exit_factor = (
        base_factor
        * _compute_time_attenuation_coefficient(duration_ratio, params)
        * _compute_pnl_target_coefficient(
            params,
            pnl,
            pnl_target,
            risk_reward_ratio,
        )
        * _compute_efficiency_coefficient(params, context, pnl, pnl_target)
    )

    if _get_bool_param(
        params,
        "check_invariants",
    ):
        if not np.isfinite(exit_factor):
            return _fail_safely("non_finite_exit_factor_after_kernel")
        if exit_factor < 0.0 and pnl >= 0.0:
            exit_factor = 0.0
        exit_factor_threshold = _get_float_param(params, "exit_factor_threshold")
        if exit_factor_threshold > 0 and np.isfinite(exit_factor_threshold):  # noqa: SIM102
            if abs(exit_factor) > exit_factor_threshold:
                warnings.warn(
                    f"Param: |exit_factor|={abs(exit_factor):.6g} > threshold={exit_factor_threshold:.6g}",
                    RewardDiagnosticsWarning,
                    stacklevel=2,
                )

    return exit_factor


def _compute_pnl_target_coefficient(
    params: RewardParams,
    pnl: float,
    pnl_target: float,
    risk_reward_ratio: float,
) -> float:
    """
    Compute PnL target coefficient based on PnL/target ratio using tanh.

    For nonnegative tunables, amplification ranges from 1 to ``1 + win_reward_factor``
    for gains, or ``1 + win_reward_factor * rr`` for losses. Here ``rr`` is the positive
    ``risk_reward_ratio``, or ``RISK_REWARD_RATIO_DEFAULT`` otherwise.
    The coefficient rewards trades that exceed pnl_target and penalizes losses
    beyond the risk/reward threshold.

    Args:
        params: Reward configuration parameters
        pnl: Realized profit/loss
        pnl_target: Target profit threshold (pnl_target = profit_aim * risk_reward_ratio)
        risk_reward_ratio: Risk/reward ratio for loss penalty calculation

    Returns:
        float: Nonnegative amplification coefficient for nonnegative tunables.
    """
    pnl_target_coefficient = 1.0

    if pnl_target > 0.0:
        win_reward_factor = _get_float_param(params, "win_reward_factor")
        pnl_amplification_sensitivity = _get_float_param(params, "pnl_amplification_sensitivity")
        rr = risk_reward_ratio if risk_reward_ratio > 0 else RISK_REWARD_RATIO_DEFAULT

        pnl_ratio = pnl / pnl_target

        if pnl_ratio > 1.0:
            gain_coefficient = math.tanh(pnl_amplification_sensitivity * (pnl_ratio - 1.0))
            pnl_target_coefficient = 1.0 + win_reward_factor * gain_coefficient
        else:
            loss_threshold = pnl_target / rr
            if pnl < -loss_threshold:
                loss_ratio = (-pnl) / loss_threshold
                loss_coefficient = math.tanh(pnl_amplification_sensitivity * (loss_ratio - 1.0))
                loss_penalty_factor = win_reward_factor * rr
                pnl_target_coefficient = 1.0 + loss_penalty_factor * loss_coefficient

    return pnl_target_coefficient


def _compute_efficiency_coefficient(
    params: RewardParams,
    context: RewardContext,
    pnl: float,
    pnl_target: float,
) -> float:
    """
    Compute exit efficiency coefficient based on PnL position relative to unrealized extremes.

    Returns a coefficient (typically 0.5-1.5) that rewards exits closer to optimal timing.
    For profitable trades, higher coefficient when exiting near max unrealized profit.
    For losing trades, higher coefficient when exiting near min unrealized loss.

    Args:
        params: Reward configuration parameters containing:
            - efficiency_weight: Amplification factor for efficiency adjustment
            - efficiency_center: Target efficiency ratio (0.0-1.0)
        context: Trade context with unrealized profit/loss extremes
        pnl: Realized profit/loss
        pnl_target: Target profit threshold for context-aware range validation

    Returns:
        float: Coefficient ≥ 0.0 (typically 0.5-1.5 range)
    """
    efficiency_coefficient = 1.0
    efficiency_weight = _get_float_param(params, "efficiency_weight")
    efficiency_center = _get_float_param(params, "efficiency_center")
    if not np.isclose(efficiency_weight, 0.0) and not np.isclose(pnl, 0.0):
        max_pnl = max(context.max_unrealized_profit, pnl)
        min_pnl = min(context.min_unrealized_profit, pnl)
        range_pnl = max_pnl - min_pnl
        # Guard against division explosion when max_pnl ≈ min_pnl
        eps = float(INTERNAL_GUARDS["efficiency_min_range_epsilon"])
        frac = float(INTERNAL_GUARDS["efficiency_min_range_fraction"])
        min_meaningful_range = max(eps, frac * pnl_target)
        if np.isfinite(range_pnl) and range_pnl >= min_meaningful_range:
            efficiency_ratio = (pnl - min_pnl) / range_pnl
            # For profits (pnl > 0): high ratio = good exit → higher coefficient → amplify gain
            # For losses (pnl < 0): high ratio = good exit → LOWER coefficient → attenuate penalty
            # The sign inversion for losses ensures reward = pnl * coef behaves correctly:
            #   - Good loss exit: small |pnl| * low coef = small penalty
            #   - Bad loss exit: large |pnl| * high coef = large penalty
            if pnl > 0.0:
                efficiency_coefficient = 1.0 + efficiency_weight * (
                    efficiency_ratio - efficiency_center
                )
            elif pnl < 0.0:
                efficiency_coefficient = 1.0 + efficiency_weight * (
                    efficiency_center - efficiency_ratio
                )

    if not np.isfinite(efficiency_coefficient):
        efficiency_coefficient = 0.0

    if efficiency_coefficient < 0.0:
        if _get_bool_param(params, "check_invariants"):
            warnings.warn(
                f"Param: efficiency_coefficient={efficiency_coefficient:.6g} < 0; falling back to 0.0",
                RewardDiagnosticsWarning,
                stacklevel=2,
            )
        efficiency_coefficient = 0.0

    return efficiency_coefficient


def _is_valid_action(
    position: Positions,
    action: Actions,
    *,
    short_allowed: bool,
) -> bool:
    if action == Actions.Neutral:
        return True
    if action == Actions.Long_enter:
        return position == Positions.Neutral
    if action == Actions.Short_enter:
        return short_allowed and position == Positions.Neutral
    if action == Actions.Long_exit:
        return position == Positions.Long
    if action == Actions.Short_exit:
        return position == Positions.Short
    return False


def _get_next_position(
    position: Positions,
    action: Actions,
    *,
    short_allowed: bool,
) -> Positions:
    """Compute the next position given current position and action."""

    if action == Actions.Long_enter and position == Positions.Neutral:
        return Positions.Long
    if action == Actions.Short_enter and position == Positions.Neutral and short_allowed:
        return Positions.Short
    if action == Actions.Long_exit and position == Positions.Long:
        return Positions.Neutral
    if action == Actions.Short_exit and position == Positions.Short:
        return Positions.Neutral
    return position


def _idle_penalty(context: RewardContext, idle_factor: float, params: RewardParams) -> float:
    """Compute idle penalty."""
    idle_penalty_ratio = _get_float_param(params, "idle_penalty_ratio")
    idle_penalty_power = _get_float_param(params, "idle_penalty_power")
    max_idle_duration_candles = get_max_idle_duration_candles(params)
    idle_duration_ratio = context.idle_duration / max(1, max_idle_duration_candles)
    return -idle_factor * idle_penalty_ratio * idle_duration_ratio**idle_penalty_power


def _hold_penalty(context: RewardContext, hold_factor: float, params: RewardParams) -> float:
    """Compute hold penalty."""
    hold_penalty_ratio = _get_float_param(params, "hold_penalty_ratio")
    hold_penalty_power = _get_float_param(params, "hold_penalty_power")
    max_trade_duration_candles = _get_int_param(params, "max_trade_duration_candles")
    duration_ratio = _compute_duration_ratio(context.trade_duration, max_trade_duration_candles)

    if duration_ratio < 1.0:
        return _fail_safely("hold_penalty_duration_ratio_lt_1")

    return -hold_factor * hold_penalty_ratio * (duration_ratio - 1.0) ** hold_penalty_power


def _compute_exit_reward(
    base_factor: float,
    pnl_target: float,
    duration_ratio: float,
    context: RewardContext,
    params: RewardParams,
    risk_reward_ratio: float,
) -> float:
    """Compose the exit reward: pnl * exit_factor.

    Args:
        base_factor: Base reward value before coefficient adjustments
        pnl_target: Target profit threshold (pnl_target = profit_aim * risk_reward_ratio)
        duration_ratio: Trade duration relative to target duration
        context: Trade context with PnL and unrealized profit/loss extremes
        params: Reward configuration parameters
        risk_reward_ratio: Risk/reward ratio (must match the value used to calculate pnl_target)

    Returns:
        float: Exit reward (pnl * exit_factor)
    """
    exit_factor = _get_exit_factor(
        base_factor,
        context.current_pnl,
        pnl_target,
        duration_ratio,
        context,
        params,
        risk_reward_ratio,
    )
    return context.current_pnl * exit_factor


def _resolve_reward_targets(
    params: RewardParams, base_factor: float, profit_aim: float, risk_reward_ratio: float
) -> tuple[float, float, float, float]:
    """Resolve effective base factor, targets and PnL target from params."""
    base_factor = _get_float_param(params, "base_factor", base_factor)
    if "profit_aim" in params:
        profit_aim = _get_float_param(params, "profit_aim", float(profit_aim))
    if "risk_reward_ratio" in params:
        risk_reward_ratio = _get_float_param(params, "risk_reward_ratio", float(risk_reward_ratio))
    elif "rr" in params:
        risk_reward_ratio = _get_float_param(params, "rr", float(risk_reward_ratio))
    return (
        base_factor,
        profit_aim,
        risk_reward_ratio,
        _resolve_pnl_target(profit_aim, risk_reward_ratio),
    )


def _compute_base_reward(
    breakdown: RewardBreakdown,
    context: RewardContext,
    params: RewardParams,
    *,
    base_factor: float,
    profit_aim: float,
    risk_reward_ratio: float,
    pnl_target: float,
    current_duration_ratio: float,
    is_valid: bool,
    action_masking: bool,
) -> float:
    """Base reward for one transition; fills idle/hold/exit/invalid components."""
    if not is_valid and not action_masking:
        breakdown.invalid_penalty = _get_float_param(params, "invalid_action")
    idle_factor = base_factor * (profit_aim / risk_reward_ratio)
    base_reward = 0.0
    # Time advances even when an invalid action leaves the physical state unchanged.
    if context.action == Actions.Neutral or not is_valid:
        if context.position == Positions.Neutral:
            base_reward = _idle_penalty(context, idle_factor, params)
            breakdown.idle_penalty = base_reward
        elif context.position in (Positions.Long, Positions.Short):
            base_reward = _hold_penalty(context, idle_factor, params)
            breakdown.hold_penalty = base_reward
    else:
        is_exit_action = (
            context.action == Actions.Long_exit and context.position == Positions.Long
        ) or (context.action == Actions.Short_exit and context.position == Positions.Short)
        if is_exit_action:
            base_reward = _compute_exit_reward(
                base_factor,
                pnl_target,
                current_duration_ratio,
                context,
                params,
                risk_reward_ratio,
            )
            breakdown.exit_component = base_reward
            breakdown.exit_pnl = context.current_pnl
    base_reward += breakdown.invalid_penalty
    breakdown.base_reward = float(base_reward)
    return base_reward


def _next_transition_state(
    context: RewardContext,
    *,
    current_pnl: float,
    current_duration_ratio: float,
    max_trade_duration_candles: int,
    next_context: RewardContext | None,
    params: RewardParams,
    short_allowed: bool,
) -> tuple[Positions, bool, bool, bool, float, float]:
    """Next position, transition kinds and next PnL/duration ratio."""
    next_position = _get_next_position(
        context.position, context.action, short_allowed=short_allowed
    )
    is_entry = context.position == Positions.Neutral and next_position in (
        Positions.Long,
        Positions.Short,
    )
    is_exit = (
        context.position in (Positions.Long, Positions.Short) and next_position == Positions.Neutral
    )
    is_hold = context.position in (Positions.Long, Positions.Short) and next_position in (
        Positions.Long,
        Positions.Short,
    )
    is_neutral = context.position == Positions.Neutral and next_position == Positions.Neutral
    if is_entry:
        next_duration_ratio = 0.0
        if context.action in (Actions.Long_enter, Actions.Short_enter):
            next_pnl = _compute_unrealized_pnl_estimate(
                Positions.Long if context.action == Actions.Long_enter else Positions.Short,
                entry_open=1.0,
                current_open=1.0,
                params=params,
            )
        else:
            next_pnl = current_pnl
    elif is_hold:
        next_duration_ratio = _compute_duration_ratio(
            context.trade_duration, max_trade_duration_candles
        )
        next_pnl = current_pnl
    elif is_exit:
        next_pnl = 0.0
        next_duration_ratio = 0.0
    else:
        next_pnl = current_pnl
        next_duration_ratio = current_duration_ratio
    if next_context is not None:
        next_pnl = next_context.current_pnl
        next_duration_ratio = _compute_duration_ratio(
            next_context.trade_duration, max_trade_duration_candles
        )
    return next_position, is_entry, is_exit, is_neutral, next_pnl, next_duration_ratio


def _apply_terminal_liquidation(
    breakdown: RewardBreakdown,
    base_reward: float,
    next_context: RewardContext | None,
    *,
    next_position: Positions,
    next_duration_ratio: float,
    base_factor: float,
    pnl_target: float,
    params: RewardParams,
    risk_reward_ratio: float,
) -> float:
    """Close an open position at the terminal boundary; returns updated base reward."""
    if next_context is None or next_context.position != next_position:
        raise ValueError(
            "next_context with the resulting open position is required for terminal liquidation"
        )
    breakdown.terminal_liquidation = True
    liquidation_reward = _compute_exit_reward(
        base_factor,
        pnl_target,
        next_duration_ratio,
        next_context,
        params,
        risk_reward_ratio,
    )
    base_reward += liquidation_reward
    breakdown.base_reward = float(base_reward)
    breakdown.exit_component += liquidation_reward
    breakdown.exit_pnl = next_context.current_pnl
    return base_reward


@dataclasses.dataclass
class _PbrsTransition:
    """Transition inputs for PBRS shaping and additives."""

    current_pnl: float
    current_duration_ratio: float
    next_pnl: float
    next_duration_ratio: float
    next_position: Positions
    is_entry: bool
    is_exit: bool
    is_neutral: bool
    pnl_target: float
    params: RewardParams
    risk_reward_ratio: float
    base_factor: float
    prev_potential: float
    terminated: bool


def _pbrs_breakdown(
    breakdown: RewardBreakdown, base_reward: float, transition: _PbrsTransition
) -> RewardBreakdown:
    """PBRS shaping and additives for one transition."""
    # Resolve effective PBRS and additive enablement for every transition.
    exit_mode = _resolve_exit_potential_mode(
        transition.params.get(
            "exit_potential_mode", DEFAULT_MODEL_REWARD_PARAMETERS["exit_potential_mode"]
        ),
        warn_invalid=True,
        stacklevel=3,
    )
    hold_potential_enabled = _get_bool_param(transition.params, "hold_potential_enabled")
    entry_additive_enabled, exit_additive_enabled, _ = _resolve_additive_enablement(
        exit_mode,
        _get_bool_param(transition.params, "entry_additive_enabled"),
        _get_bool_param(transition.params, "exit_additive_enabled"),
    )
    prev_potential = (
        float(transition.prev_potential) if np.isfinite(transition.prev_potential) else 0.0
    )
    if not (hold_potential_enabled or entry_additive_enabled or exit_additive_enabled):
        breakdown.prev_potential = prev_potential
        breakdown.next_potential = 0.0 if transition.terminated else prev_potential
        breakdown.total = base_reward
        return breakdown
    # Stored potential carried across steps.
    if transition.is_neutral:
        # Neutral self-loops retain potential except at the terminal boundary.
        breakdown.prev_potential = prev_potential
        breakdown.next_potential = 0.0 if transition.terminated else prev_potential
        breakdown.reward_shaping = (
            _get_potential_gamma(transition.params) * breakdown.next_potential - prev_potential
        )
        breakdown.pbrs_delta = breakdown.reward_shaping
        breakdown.total = base_reward + breakdown.reward_shaping
        return breakdown
    reward_shaping, next_potential, pbrs_delta, entry_additive, exit_additive = (
        compute_pbrs_components(
            current_pnl=transition.current_pnl,
            pnl_target=transition.pnl_target,
            current_duration_ratio=transition.current_duration_ratio,
            next_pnl=transition.next_pnl,
            next_duration_ratio=transition.next_duration_ratio,
            is_exit=transition.is_exit,
            is_entry=transition.is_entry,
            prev_potential=prev_potential,
            params=transition.params,
            risk_reward_ratio=transition.risk_reward_ratio,
            base_factor=transition.base_factor,
            entry_pnl=_compute_unrealized_pnl_estimate(
                transition.next_position,
                entry_open=1.0,
                current_open=1.0,
                params=transition.params,
            )
            if transition.is_entry
            else 0.0,
        )
    )
    if breakdown.terminal_liquidation and exit_additive_enabled:
        exit_additive += _compute_exit_additive(
            transition.next_pnl,
            transition.pnl_target,
            transition.next_duration_ratio,
            transition.params,
            transition.base_factor,
        )
    if transition.terminated:
        next_potential = 0.0
        reward_shaping = -prev_potential
        pbrs_delta = reward_shaping
    breakdown.reward_shaping = reward_shaping
    breakdown.prev_potential = prev_potential
    breakdown.next_potential = next_potential
    breakdown.entry_additive = entry_additive
    breakdown.exit_additive = exit_additive
    breakdown.pbrs_delta = pbrs_delta
    breakdown.invariance_correction = reward_shaping - pbrs_delta
    breakdown.total = base_reward + reward_shaping + entry_additive + exit_additive
    return breakdown


def calculate_reward(
    context: RewardContext,
    params: RewardParams,
    base_factor: float,
    profit_aim: float,
    risk_reward_ratio: float,
    *,
    short_allowed: bool,
    action_masking: bool,
    prev_potential: float = np.nan,
    next_context: RewardContext | None = None,
    terminated: bool = False,
) -> RewardBreakdown:
    """Calculate complete reward with base reward and PBRS shaping.

    This function computes the full reward pipeline including base reward calculation,
    PBRS (Potential-Based Reward Shaping), and optional additives.

    Reward Formula
    --------------
    R'(s,a,s') = R(s,a,s') + Δ(s,a,s') + entry_additive + exit_additive

    where:
        - R(s,a,s'): Base reward (invalid/idle/hold penalty or exit reward)
        - Δ(s,a,s'): PBRS delta term = γ·Φ(s') - Φ(s)
        - entry_additive: Optional entry bonus (disabled in canonical mode)
        - exit_additive: Optional exit bonus (disabled in canonical mode)

    Parameters
    ----------
    context : RewardContext
        Current reward context (position, action, PnL, duration, etc.)
    params : RewardParams
        Reward parameter dictionary with configuration
    base_factor : float
        Base scaling factor for reward components
    profit_aim : float
        Target profit for normalization
    risk_reward_ratio : float
        Risk/reward ratio for trade evaluation
    short_allowed : bool
        Whether short positions are permitted
    action_masking : bool
        Whether to apply action masking (affects invalid action penalty)
    prev_potential : float, optional
        Previous state potential Φ(s), by default np.nan
    next_context : RewardContext, optional
        Actual marked state after advancing time, before terminal liquidation.
        Required when a terminal transition leaves a position open.
    terminated : bool
        Close any resulting open position and clear the terminal potential.

    Returns
    -------
    RewardBreakdown
        Complete breakdown of reward components including:
        - total: Final shaped reward R'(s,a,s')
        - base_reward: R(s,a,s')
        - reward_shaping: Δ(s,a,s')
        - entry_additive: Entry bonus
        - exit_additive: Exit bonus
        - prev_potential: Φ(s)
        - next_potential: Φ(s')
        - pbrs_delta: Same as reward_shaping
        - And component-specific values (invalid_penalty, idle_penalty, etc.)

    Notes
    -----
    This is the reference implementation for the reward calculation used in testing
    and analysis. It mirrors the logic in ReforceXY.calculate_reward() but returns
    a detailed breakdown for diagnostic purposes.
    """
    breakdown = RewardBreakdown()
    base_factor, profit_aim, risk_reward_ratio, pnl_target = _resolve_reward_targets(
        params, base_factor, profit_aim, risk_reward_ratio
    )
    is_valid = _is_valid_action(context.position, context.action, short_allowed=short_allowed)
    max_trade_duration_candles = _get_int_param(params, "max_trade_duration_candles")
    current_duration_ratio = _compute_duration_ratio(
        context.trade_duration, max_trade_duration_candles
    )
    base_reward = _compute_base_reward(
        breakdown,
        context,
        params,
        base_factor=base_factor,
        profit_aim=profit_aim,
        risk_reward_ratio=risk_reward_ratio,
        pnl_target=pnl_target,
        current_duration_ratio=current_duration_ratio,
        is_valid=is_valid,
        action_masking=action_masking,
    )
    current_pnl = context.current_pnl if context.position != Positions.Neutral else 0.0
    next_position, is_entry, is_exit, is_neutral, next_pnl, next_duration_ratio = (
        _next_transition_state(
            context,
            current_pnl=current_pnl,
            current_duration_ratio=current_duration_ratio,
            max_trade_duration_candles=max_trade_duration_candles,
            next_context=next_context,
            params=params,
            short_allowed=short_allowed,
        )
    )
    if terminated and next_position in (Positions.Long, Positions.Short):
        base_reward = _apply_terminal_liquidation(
            breakdown,
            base_reward,
            next_context,
            next_position=next_position,
            next_duration_ratio=next_duration_ratio,
            base_factor=base_factor,
            pnl_target=pnl_target,
            params=params,
            risk_reward_ratio=risk_reward_ratio,
        )
    return _pbrs_breakdown(
        breakdown,
        base_reward,
        _PbrsTransition(
            current_pnl=current_pnl,
            current_duration_ratio=current_duration_ratio,
            next_pnl=next_pnl,
            next_duration_ratio=next_duration_ratio,
            next_position=next_position,
            is_entry=is_entry,
            is_exit=is_exit,
            is_neutral=is_neutral,
            pnl_target=pnl_target,
            params=params,
            risk_reward_ratio=risk_reward_ratio,
            base_factor=base_factor,
            prev_potential=prev_potential,
            terminated=terminated,
        ),
    )


def _duration_hazard_probability(
    *,
    duration_ratio: float,
    base_probability: float,
    overtime_multiplier: float,
    max_probability: float,
) -> float:
    """Compute a bounded hazard probability keyed on a duration ratio.

    Behavior:
    - duration_ratio <= 1 -> returns base_probability
    - duration_ratio > 1 -> increases linearly with overtime

    Notes
    -----
    This is used for:
    - exit probability when holding past max trade duration
    - entry probability when idling past max idle duration
    """

    if not np.isfinite(duration_ratio):
        return float(np.clip(base_probability, 0.0, max_probability))

    overtime = max(0.0, float(duration_ratio - 1.0))
    probability = base_probability * (1.0 + overtime_multiplier * overtime)
    return float(np.clip(probability, 0.0, max_probability))


_SAMPLE_ENTRY_PROBABILITY_MARGIN = 0.4
_SAMPLE_ENTRY_PROBABILITY_SPOT = 0.3
_SAMPLE_DURATION_HAZARD_OVERTIME_MULTIPLIER = 4.0
_SAMPLE_DURATION_HAZARD_MAX_PROBABILITY = 0.9
_SAMPLE_EXIT_PROBABILITY_MIN = 0.002
_SAMPLE_EXIT_PROBABILITY_MAX = 0.2
_SAMPLE_INVALID_ACTION_PROBABILITY = 0.1


def _sampling_probabilities(
    position: Positions,
    *,
    short_allowed: bool,
    trade_duration: int,
    max_trade_duration_candles: int,
    idle_duration: int,
    max_idle_duration_candles: int,
) -> tuple[float, float, float]:
    if position == Positions.Neutral:
        base_entry_prob = (
            _SAMPLE_ENTRY_PROBABILITY_MARGIN if short_allowed else _SAMPLE_ENTRY_PROBABILITY_SPOT
        )
        idle_ratio = idle_duration / max(1, int(max_idle_duration_candles))
        entry_prob = _duration_hazard_probability(
            duration_ratio=idle_ratio,
            base_probability=base_entry_prob,
            overtime_multiplier=_SAMPLE_DURATION_HAZARD_OVERTIME_MULTIPLIER,
            max_probability=_SAMPLE_DURATION_HAZARD_MAX_PROBABILITY,
        )
        neutral_prob = max(0.0, 1.0 - entry_prob)
        return float(entry_prob), float("nan"), float(neutral_prob)

    duration_ratio = _compute_duration_ratio(trade_duration, max_trade_duration_candles)

    base_exit_prob = 1 / max(1, int(max_trade_duration_candles))
    base_exit_prob = float(
        np.clip(base_exit_prob, _SAMPLE_EXIT_PROBABILITY_MIN, _SAMPLE_EXIT_PROBABILITY_MAX)
    )

    exit_prob = _duration_hazard_probability(
        duration_ratio=duration_ratio,
        base_probability=base_exit_prob,
        overtime_multiplier=_SAMPLE_DURATION_HAZARD_OVERTIME_MULTIPLIER,
        max_probability=_SAMPLE_DURATION_HAZARD_MAX_PROBABILITY,
    )
    return float("nan"), float(exit_prob), float("nan")


def _sample_action(
    position: Positions,
    rng: random.Random,
    *,
    short_allowed: bool,
    trade_duration: int,
    max_trade_duration_candles: int,
    idle_duration: int,
    max_idle_duration_candles: int,
    action_masking: bool = True,
    max_trade_duration_cap: int | None = None,
) -> tuple[Actions, float, float, float]:
    if (
        max_trade_duration_cap is not None
        and position in (Positions.Long, Positions.Short)
        and trade_duration >= max_trade_duration_cap
    ):
        action = Actions.Long_exit if position == Positions.Long else Actions.Short_exit
        return action, float("nan"), 1.0, float("nan")

    entry_prob, exit_prob, neutral_prob = _sampling_probabilities(
        position,
        short_allowed=short_allowed,
        trade_duration=trade_duration,
        max_trade_duration_candles=max_trade_duration_candles,
        idle_duration=idle_duration,
        max_idle_duration_candles=max_idle_duration_candles,
    )

    if position == Positions.Neutral:
        if short_allowed:
            choices = [Actions.Neutral, Actions.Long_enter, Actions.Short_enter]
            weights = [neutral_prob, entry_prob * 0.5, entry_prob * 0.5]
        else:
            choices = [Actions.Neutral, Actions.Long_enter]
            weights = [neutral_prob, entry_prob]
    elif position == Positions.Long:
        choices = [Actions.Neutral, Actions.Long_exit]
        weights = [1.0 - exit_prob, exit_prob]
    else:  # Positions.Short
        choices = [Actions.Neutral, Actions.Short_exit]
        weights = [1.0 - exit_prob, exit_prob]

    if not action_masking:
        invalid_choices = [
            candidate
            for candidate in Actions
            if not _is_valid_action(position, candidate, short_allowed=short_allowed)
        ]
        valid_mass = 1.0 - _SAMPLE_INVALID_ACTION_PROBABILITY
        weights = [weight * valid_mass for weight in weights]
        choices.extend(invalid_choices)
        weights.extend(
            [_SAMPLE_INVALID_ACTION_PROBABILITY / len(invalid_choices)] * len(invalid_choices)
        )
        entry_prob *= valid_mass
        exit_prob *= valid_mass
        neutral_prob *= valid_mass

    action = rng.choices(choices, weights=weights, k=1)[0]
    return action, entry_prob, exit_prob, neutral_prob


_HYBRID_REWARD_KEYS: Final[frozenset[str]] = frozenset(
    {"profit_aim", "risk_reward_ratio", "action_masking"}
)
_SIMULATION_ONLY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "unrealized_pnl",
        "num_samples",
        "seed",
        "trading_mode",
        "max_duration_ratio",
        "pnl_base_std",
        "pnl_duration_vol_scale",
        "real_episodes",
        "out_dir",
    }
)


def parse_overrides(overrides: Iterable[str]) -> RewardParams:
    """Parse KEY=VALUE overrides restricted to supported reward parameters.

    Only reward tunables (the canonical defaults) plus the hybrid simulation
    scalars are accepted. Unknown keys, empty keys, and simulation-only options
    are rejected before any artifact is produced.
    """
    parsed: RewardParams = {}
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"CLI: invalid override format '{override}'. Expected 'key=value'")
        key, value = override.split("=", 1)
        if not key:
            raise ValueError(f"CLI: invalid override '{override}': empty parameter name")
        if key in _SIMULATION_ONLY_KEYS:
            raise ValueError(
                f"CLI: override '{key}' is simulation-only and cannot be set via --params"
            )
        elif key not in DEFAULT_MODEL_REWARD_PARAMETERS and key not in _HYBRID_REWARD_KEYS:
            raise ValueError(
                f"CLI: unknown or unsupported reward parameter '{key}' in override '{override}'"
            )
        try:
            parsed[key] = float(value)
        except ValueError:
            parsed[key] = value
    return parsed


def _advance_simulation_position(
    position: Positions,
    action: Actions,
    *,
    short_allowed: bool,
    trade_duration: int,
    idle_duration: int,
    current_open: float,
    entry_open: float,
    sampled_open: float,
    pnl_floor: float,
    max_unrealized_profit: float,
    min_unrealized_profit: float,
    params: RewardParams,
) -> tuple[Positions, int, int, float, float, float, float, float]:
    """Advance position/duration state for one sampled action."""
    next_position = _get_next_position(position, action, short_allowed=short_allowed)
    if position == Positions.Neutral:
        if next_position != Positions.Neutral:
            position = next_position
            trade_duration = 0
            idle_duration = 0
            entry_open = current_open
            entry_pnl = _compute_unrealized_pnl_estimate(
                position, entry_open=entry_open, current_open=entry_open, params=params
            )
            max_unrealized_profit = min_unrealized_profit = entry_pnl
            sampled_open = entry_open
            pnl_floor = min(-0.15, entry_pnl)
    else:
        idle_duration = 0
        if next_position == Positions.Neutral:
            position = Positions.Neutral
            trade_duration = 0
            idle_duration = 0
            entry_open = current_open
    if position in (Positions.Long, Positions.Short):
        trade_duration += 1
    else:
        idle_duration += 1
    return (
        position,
        trade_duration,
        idle_duration,
        entry_open,
        max_unrealized_profit,
        min_unrealized_profit,
        sampled_open,
        pnl_floor,
    )


def _draw_step_return(
    position: Positions,
    rng: random.Random,
    *,
    duration_ratio: float,
    pnl_base_std: float,
    pnl_duration_vol_scale: float,
) -> float:
    """One clipped Gaussian open-price step with a small directional drift."""
    step_return = rng.gauss(0.0, pnl_base_std * (1.0 + pnl_duration_vol_scale * duration_ratio))
    # Small directional drift so long/short trajectories are not perfectly symmetric
    if position == Positions.Long:
        step_return += 0.001 * duration_ratio
    elif position == Positions.Short:
        step_return -= 0.001 * duration_ratio
    if not np.isfinite(step_return):
        step_return = 0.0
    return float(np.clip(step_return, -0.95, 0.95))


def _transformed_open_price(
    position: Positions,
    *,
    params: RewardParams,
    entry_open: float,
    candidate_pnl: float,
    trade_duration: int,
    max_trade_duration_candles: int,
    pnl_floor: float,
) -> tuple[float, float]:
    """Reconstruct the open price from the amplified target PnL."""
    beta = _get_float_param(params, "pnl_amplification_sensitivity")
    hold_ratio = _compute_duration_ratio(trade_duration, max_trade_duration_candles)
    target_pnl = float(np.clip(candidate_pnl * math.tanh(beta * hold_ratio), pnl_floor, 0.15))
    entry_fee_rate, exit_fee_rate = _get_fee_rates(params)
    if position == Positions.Long:
        current_open = entry_open * (1 + entry_fee_rate) * (1 + exit_fee_rate) * (1 + target_pnl)
    else:
        current_open = entry_open * (1 - target_pnl) / ((1 + entry_fee_rate) * (1 + exit_fee_rate))
    current_open = float(max(1e-6, current_open))
    pnl = float(
        np.clip(
            _compute_unrealized_pnl_estimate(
                position,
                entry_open=entry_open,
                current_open=current_open,
                params=params,
            ),
            pnl_floor,
            0.15,
        )
    )
    return current_open, pnl


def _update_simulation_price(
    position: Positions,
    rng: random.Random,
    *,
    params: RewardParams,
    entry_open: float,
    current_open: float,
    sampled_open: float,
    trade_duration: int,
    max_trade_duration_candles: int,
    pnl_floor: float,
    pnl_base_std: float,
    pnl_duration_vol_scale: float,
    max_unrealized_profit: float,
    min_unrealized_profit: float,
) -> tuple[float, float, float, float, float]:
    """Draw one open-price step and update PnL tracking."""
    in_position = position in (Positions.Long, Positions.Short)
    duration_ratio = (
        _compute_duration_ratio(trade_duration, max_trade_duration_candles) if in_position else 0.0
    )
    step_return = _draw_step_return(
        position,
        rng,
        duration_ratio=duration_ratio,
        pnl_base_std=pnl_base_std,
        pnl_duration_vol_scale=pnl_duration_vol_scale,
    )
    # Sample once in both modes; keep the raw market path separate from the
    # transformed price while a position is open.
    transform_unrealized_pnl = in_position and _get_bool_param(params, "unrealized_pnl", False)
    if transform_unrealized_pnl:
        sampled_open = float(max(1e-6, sampled_open * (1.0 + step_return)))
        candidate_open = sampled_open
    else:
        current_open = float(max(1e-6, current_open * (1.0 + step_return)))
        candidate_open = current_open
    if in_position:
        candidate_pnl = float(
            np.clip(
                _compute_unrealized_pnl_estimate(
                    position,
                    entry_open=entry_open,
                    current_open=candidate_open,
                    params=params,
                ),
                pnl_floor,
                0.15,
            )
        )
        if transform_unrealized_pnl:
            current_open, pnl = _transformed_open_price(
                position,
                params=params,
                entry_open=entry_open,
                candidate_pnl=candidate_pnl,
                trade_duration=trade_duration,
                max_trade_duration_candles=max_trade_duration_candles,
                pnl_floor=pnl_floor,
            )
        else:
            pnl = candidate_pnl
        max_unrealized_profit = max(max_unrealized_profit, pnl)
        min_unrealized_profit = min(min_unrealized_profit, pnl)
    else:
        pnl = 0.0
        max_unrealized_profit = 0.0
        min_unrealized_profit = 0.0
    return current_open, sampled_open, pnl, max_unrealized_profit, min_unrealized_profit


def simulate_samples(
    num_samples: int,
    seed: int,
    params: RewardParams,
    base_factor: float,
    profit_aim: float,
    risk_reward_ratio: float,
    max_duration_ratio: float,
    trading_mode: str,
    pnl_base_std: float,
    pnl_duration_vol_scale: float,
) -> pd.DataFrame:
    """Simulate synthetic samples for reward analysis.

    The synthetic generator produces a *coherent trajectory* (state carried across samples)
    so PJRS/PBRS stored-potential mechanics can be exercised realistically.

    Notes
    -----
    - PnL is a state variable while in position (may be non-zero on holds).
    - Neutral states always have pnl=0.
    - Realized PnL appears on the exit step (position still Long/Short).
    """

    source_params = dict(params)
    params = dict(source_params)
    exit_mode = _resolve_exit_potential_mode(
        params.get("exit_potential_mode", DEFAULT_MODEL_REWARD_PARAMETERS["exit_potential_mode"]),
        warn_invalid=True,
        stacklevel=3,
    )
    params["exit_potential_mode"] = exit_mode
    rng = random.Random(seed)
    max_trade_duration_candles = _get_int_param(params, "max_trade_duration_candles")
    short_allowed = _is_short_allowed(trading_mode)
    action_masking = _get_bool_param(params, "action_masking", True)

    # Theoretical PBRS invariance flag
    entry_enabled_raw = _get_bool_param(params, "entry_additive_enabled")
    exit_enabled_raw = _get_bool_param(params, "exit_additive_enabled")

    entry_enabled, exit_enabled, _additives_suppressed = _resolve_additive_enablement(
        exit_mode,
        entry_enabled_raw,
        exit_enabled_raw,
    )
    pbrs_invariant = bool(
        exit_mode in ("canonical", "non_canonical") and not (entry_enabled or exit_enabled)
    )

    max_idle_duration_candles = get_max_idle_duration_candles(
        params, max_trade_duration_candles=max_trade_duration_candles
    )
    max_trade_duration_cap = max(1, _scale_duration(max_trade_duration_candles, max_duration_ratio))

    samples: list[dict[str, float | None]] = []
    prev_potential: float = 0.0

    # Stateful trajectory variables
    position = Positions.Neutral
    trade_duration = 0
    idle_duration = 0
    pnl = 0.0
    max_unrealized_profit = 0.0
    min_unrealized_profit = 0.0
    pnl_floor = -0.15

    # Synthetic market state
    current_open = 1.0
    sampled_open = current_open
    entry_open = current_open

    for _ in range(num_samples):
        action, sample_entry_prob, sample_exit_prob, sample_neutral_prob = _sample_action(
            position,
            rng,
            short_allowed=short_allowed,
            trade_duration=trade_duration,
            max_trade_duration_candles=max_trade_duration_candles,
            idle_duration=idle_duration,
            max_idle_duration_candles=max_idle_duration_candles,
            action_masking=action_masking,
            max_trade_duration_cap=max_trade_duration_cap,
        )

        context = RewardContext(
            current_pnl=pnl,
            trade_duration=trade_duration,
            idle_duration=idle_duration,
            max_unrealized_profit=max_unrealized_profit,
            min_unrealized_profit=min_unrealized_profit,
            position=position,
            action=action,
        )

        (
            position,
            trade_duration,
            idle_duration,
            entry_open,
            max_unrealized_profit,
            min_unrealized_profit,
            sampled_open,
            pnl_floor,
        ) = _advance_simulation_position(
            position,
            action,
            short_allowed=short_allowed,
            trade_duration=trade_duration,
            idle_duration=idle_duration,
            current_open=current_open,
            entry_open=entry_open,
            sampled_open=sampled_open,
            pnl_floor=pnl_floor,
            max_unrealized_profit=max_unrealized_profit,
            min_unrealized_profit=min_unrealized_profit,
            params=params,
        )
        (
            current_open,
            sampled_open,
            pnl,
            max_unrealized_profit,
            min_unrealized_profit,
        ) = _update_simulation_price(
            position,
            rng,
            params=params,
            entry_open=entry_open,
            current_open=current_open,
            sampled_open=sampled_open,
            trade_duration=trade_duration,
            max_trade_duration_candles=max_trade_duration_candles,
            pnl_floor=pnl_floor,
            pnl_base_std=pnl_base_std,
            pnl_duration_vol_scale=pnl_duration_vol_scale,
            max_unrealized_profit=max_unrealized_profit,
            min_unrealized_profit=min_unrealized_profit,
        )

        next_context = RewardContext(
            current_pnl=pnl,
            trade_duration=trade_duration,
            idle_duration=idle_duration,
            max_unrealized_profit=max_unrealized_profit,
            min_unrealized_profit=min_unrealized_profit,
            position=position,
            action=Actions.Neutral,
        )
        breakdown = calculate_reward(
            context,
            params,
            base_factor,
            profit_aim,
            risk_reward_ratio,
            short_allowed=short_allowed,
            action_masking=action_masking,
            prev_potential=prev_potential,
            next_context=next_context,
            terminated=_ == num_samples - 1,
        )
        prev_potential = breakdown.next_potential
        if breakdown.terminal_liquidation:
            next_context = dataclasses.replace(
                next_context,
                position=Positions.Neutral,
                current_pnl=0.0,
                trade_duration=0,
                idle_duration=0,
                max_unrealized_profit=0.0,
                min_unrealized_profit=0.0,
            )

        idle_ratio = context.idle_duration / max(1, max_idle_duration_candles)
        samples.append(
            {
                "episode_id": 0,
                "transition_index": _,
                "pnl": context.current_pnl,
                "trade_duration": context.trade_duration,
                "idle_duration": context.idle_duration,
                "next_pnl": next_context.current_pnl,
                "next_trade_duration": next_context.trade_duration,
                "next_position": float(next_context.position.value),
                "terminated": _ == num_samples - 1,
                "terminal_liquidation": breakdown.terminal_liquidation,
                "exit_pnl": (np.nan if breakdown.exit_pnl is None else breakdown.exit_pnl),
                "duration_ratio": _compute_duration_ratio(
                    context.trade_duration, max_trade_duration_candles
                ),
                "idle_ratio": idle_ratio,
                "position": float(context.position.value),
                "action": int(context.action.value),
                # Sampling diagnostics
                "sample_entry_prob": sample_entry_prob,
                "sample_exit_prob": sample_exit_prob,
                "sample_neutral_prob": sample_neutral_prob,
                "reward": breakdown.total,
                "reward_invalid": breakdown.invalid_penalty,
                "reward_idle": breakdown.idle_penalty,
                "reward_hold": breakdown.hold_penalty,
                "reward_exit": breakdown.exit_component,
                # PBRS components
                "reward_shaping": breakdown.reward_shaping,
                "reward_entry_additive": breakdown.entry_additive,
                "reward_exit_additive": breakdown.exit_additive,
                "prev_potential": breakdown.prev_potential,
                "next_potential": breakdown.next_potential,
                # PBRS columns
                "reward_base": breakdown.base_reward,
                "reward_pbrs_delta": breakdown.pbrs_delta,
                "reward_invariance_correction": breakdown.invariance_correction,
                "is_invalid": float(
                    not _is_valid_action(
                        context.position, context.action, short_allowed=short_allowed
                    )
                ),
                "pbrs_invariant": bool(pbrs_invariant),
            }
        )

    df = pd.DataFrame(samples)
    df.attrs["reward_params"] = source_params

    # Validate critical algorithmic invariants
    _validate_simulation_invariants(df, params)

    return df


def _check_masked_action_invariants(df: pd.DataFrame) -> None:
    """Masked sampling must only emit actions legal for the current position."""
    illegal = [
        (
            df[
                (df["action"] == Actions.Long_exit.value) & (df["position"] != Positions.Long.value)
            ],
            "Long_exit actions without Long position",
        ),
        (
            df[
                (df["action"] == Actions.Short_exit.value)
                & (df["position"] != Positions.Short.value)
            ],
            "Short_exit actions without Short position",
        ),
        (
            df[
                (df["action"] == Actions.Long_enter.value)
                & (df["position"] != Positions.Neutral.value)
            ],
            "Long_enter actions without Neutral position",
        ),
        (
            df[
                (df["action"] == Actions.Short_enter.value)
                & (df["position"] != Positions.Neutral.value)
            ],
            "Short_enter actions without Neutral position",
        ),
    ]
    for violations, label in illegal:
        if len(violations) > 0:
            raise AssertionError(f"Sim: {len(violations)} {label}")


def _check_unmasked_position_invariants(df: pd.DataFrame) -> None:
    """Invalid unmasked actions must not change position before liquidation."""
    changed_on_invalid = df[
        df["is_invalid"].eq(1.0)
        & ~df["terminated"].eq(True)
        & df["next_position"].ne(df["position"])
    ]
    if len(changed_on_invalid) > 0:
        raise AssertionError(f"Sim: {len(changed_on_invalid)} invalid actions changed position")


def _check_duration_and_pnl_invariants(df: pd.DataFrame, eps_pnl: float) -> None:
    """Duration and neutral-state PnL invariants."""
    neutral_with_trade = df[
        (df["position"] == Positions.Neutral.value) & (df["trade_duration"] > 0)
    ]
    if len(neutral_with_trade) > 0:
        raise AssertionError(
            f"Sim: {len(neutral_with_trade)} Neutral positions with non-zero trade_duration"
        )
    inpos_with_idle = df[(df["position"] != Positions.Neutral.value) & (df["idle_duration"] > 0)]
    if len(inpos_with_idle) > 0:
        raise AssertionError(
            f"Sim: {len(inpos_with_idle)} in-position samples with idle_duration > 0"
        )
    neutral_with_pnl = df[(df["position"] == Positions.Neutral.value) & (df["pnl"].abs() > eps_pnl)]
    if len(neutral_with_pnl) > 0:
        raise AssertionError(f"Sim: {len(neutral_with_pnl)} Neutral positions with non-zero pnl")


def _check_exit_reward_invariants(df: pd.DataFrame, eps_reward: float) -> None:
    """Exit rewards belong to voluntary exits or proven terminal liquidations."""
    voluntary_exit = (
        df["position"].eq(Positions.Long.value) & df["action"].eq(Actions.Long_exit.value)
    ) | (df["position"].eq(Positions.Short.value) & df["action"].eq(Actions.Short_exit.value))
    liquidation = df.get("terminal_liquidation", pd.Series(False, index=df.index)).eq(True)
    valid_liquidation = (
        df.get("terminated", pd.Series(False, index=df.index)).eq(True)
        & df.get("next_position", pd.Series(np.nan, index=df.index)).eq(Positions.Neutral.value)
        & (
            (df["position"].isin([Positions.Long.value, Positions.Short.value]) & ~voluntary_exit)
            | (
                df["position"].eq(Positions.Neutral.value)
                & df["action"].isin([Actions.Long_enter.value, Actions.Short_enter.value])
            )
        )
        & np.isfinite(df.get("exit_pnl", pd.Series(np.nan, index=df.index)))
    )
    if (liquidation & ~valid_liquidation).any():
        raise AssertionError("Sim: terminal liquidation lacks a terminal open-position transition")
    non_exit_with_exit_reward = df[
        ~voluntary_exit & ~liquidation & (df["reward_exit"].abs() > eps_reward)
    ]
    if len(non_exit_with_exit_reward) > 0:
        raise AssertionError(
            f"Sim: {len(non_exit_with_exit_reward)} non-exit actions have non-zero exit reward"
        )


def _check_bounded_pnl_invariant(df: pd.DataFrame, thr_extreme: float, eps_pnl: float) -> None:
    """Fee-adjusted prices can differ from the nominal fee product by a few ULPs."""
    extreme_pnl = df[df["pnl"].abs() > thr_extreme + eps_pnl]
    if len(extreme_pnl) > 0:
        max_abs_pnl = float(df["pnl"].abs().max())
        raise AssertionError(
            f"Sim: {len(extreme_pnl)} samples with extreme PnL, max |PnL| = {max_abs_pnl:.6f}"
        )


def _validate_simulation_invariants(df: pd.DataFrame, params: RewardParams) -> None:
    """Fail fast if simulation violates action/state invariants."""
    eps_pnl = float(INTERNAL_GUARDS["sim_zero_pnl_epsilon"])
    eps_reward = float(INTERNAL_GUARDS["sim_zero_reward_epsilon"])
    entry_fee_rate, exit_fee_rate = _get_fee_rates(params)
    thr_extreme = max(
        float(INTERNAL_GUARDS["sim_extreme_pnl_threshold"]),
        (1.0 + entry_fee_rate) * (1.0 + exit_fee_rate) - 1.0,
    )
    if _get_bool_param(params, "action_masking", True):
        _check_masked_action_invariants(df)
    else:
        _check_unmasked_position_invariants(df)
    _check_duration_and_pnl_invariants(df, eps_pnl)
    _check_exit_reward_invariants(df, eps_reward)
    _check_bounded_pnl_invariant(df, thr_extreme, eps_pnl)


def _compute_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics without writing to file."""
    action_summary = df.groupby("action")["reward"].agg(["count", "mean", "std", "min", "max"])
    component_share = df[
        [
            "reward_invalid",
            "reward_idle",
            "reward_hold",
            "reward_exit",
            "reward_shaping",
            "reward_entry_additive",
            "reward_exit_additive",
        ]
    ].apply(lambda col: (col != 0).mean())

    components = [
        "reward_invalid",
        "reward_idle",
        "reward_hold",
        "reward_exit",
        "reward",
    ]
    component_bounds = (
        df[components]
        .agg(["min", "mean", "max"])
        .T.rename(
            columns={
                "min": "component_min",
                "mean": "component_mean",
                "max": "component_max",
            }
        )
        .round(6)
    )

    global_stats = df["reward"].describe(percentiles=[0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])

    return {
        "global_stats": global_stats,
        "action_summary": action_summary,
        "component_share": component_share,
        "component_bounds": component_bounds,
    }


def _binned_stats(
    df: pd.DataFrame,
    column: str,
    target: str,
    bins: Iterable[float],
) -> pd.DataFrame:
    """Return count/mean/std/min/max of target grouped by clipped bins of column."""
    bins_arr = np.asarray(list(bins), dtype=float)
    if bins_arr.ndim != 1 or bins_arr.size < 2:
        raise ValueError("Stats: bins must contain at least two edges")
    clipped = df[column].clip(lower=float(bins_arr[0]), upper=float(bins_arr[-1]))
    categories = pd.cut(
        clipped,
        bins=bins_arr,
        include_lowest=True,
        duplicates="drop",
    )
    return _aggregate_binned_stats(df, target, categories)


def _aggregate_binned_stats(
    df: pd.DataFrame, target: str, categories: pd.Series[Any] | pd.Categorical[str]
) -> pd.DataFrame:
    """Aggregate every bin, including empty bins, without changing reward observations."""
    aggregated = (
        pd.DataFrame({"bin": categories, target: df[target]})
        .dropna(subset=["bin"])
        .groupby("bin", observed=False)[target]
        .agg(["count", "mean", "std", "min", "max"])
    )
    aggregated.index = aggregated.index.astype(str)
    return aggregated


# Three-duration endpoints, pandas' precision=3 rounding, and a factor-two margin.
_DURATION_BIN_FLOAT_MAX: Final[int] = int(np.finfo(float).max) // 6000


def _duration_binned_stats(
    df: pd.DataFrame, column: str, target: str, max_duration: int
) -> pd.DataFrame:
    """Use exact category assignment when candle-valued float bins cannot be rendered."""
    if max_duration <= _DURATION_BIN_FLOAT_MAX:
        return _binned_stats(df, column, target, np.linspace(0, max_duration * 3.0, 13))

    def bin_code(value: Any) -> int:
        if pd.isna(value):
            return -1
        if isinstance(value, (int, np.integer)):
            numerator, denominator = int(value), 1
        elif not np.isfinite(value):
            return 11 if value > 0 else 0
        else:
            numerator, denominator = value.as_integer_ratio()
        # ceil(4 * value / max_duration) - 1 implements right-closed bins exactly.
        return min(11, max(0, (4 * numerator - 1) // (max_duration * denominator)))

    labels = [f"{'[' if i == 0 else '('}{i / 4:g}, {(i + 1) / 4:g}]" for i in range(12)]
    categories = pd.Categorical.from_codes(
        np.fromiter((bin_code(value) for value in df[column]), dtype=np.int8, count=len(df)),
        categories=pd.Index(labels),
        ordered=True,
    )
    aggregated = _aggregate_binned_stats(df, target, categories)
    aggregated.index.name = "duration / max_trade_duration_candles"
    return aggregated


def _compute_relationship_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Return binned stats dict for idle, trade duration and pnl (uniform bins).

    Defensive against missing optional columns (e.g., reward_invalid when synthetic
    test helper omits it). Only present numeric columns are used for correlation.
    Constant columns are dropped and reported.
    """
    reward_params: RewardParams = (
        dict(df.attrs.get("reward_params"))
        if isinstance(df.attrs.get("reward_params"), dict)
        else {}
    )
    max_trade_duration_candles = _get_int_param(reward_params, "max_trade_duration_candles")
    exit_pnl = df.get("exit_pnl", df["pnl"]).fillna(df["pnl"])
    pnl_min = float(exit_pnl.min())
    pnl_max = float(exit_pnl.max())
    if np.isclose(pnl_min, pnl_max):
        pnl_max = pnl_min + 1e-6
    pnl_bins = np.linspace(pnl_min, pnl_max, 13)

    idle_stats = _duration_binned_stats(
        df, "idle_duration", "reward_idle", max_trade_duration_candles
    )
    hold_stats = _duration_binned_stats(
        df, "trade_duration", "reward_hold", max_trade_duration_candles
    )
    exit_stats = _binned_stats(df.assign(exit_pnl=exit_pnl), "exit_pnl", "reward_exit", pnl_bins)

    idle_stats = idle_stats.round(6)
    hold_stats = hold_stats.round(6)
    exit_stats = exit_stats.round(6)

    requested_fields = [
        "reward",
        "reward_invalid",
        "reward_idle",
        "reward_hold",
        "reward_exit",
        "pnl",
        "trade_duration",
        "idle_duration",
    ]
    correlation_fields = [c for c in requested_fields if c in df.columns]
    if not correlation_fields:
        correlation = pd.DataFrame()
        constant_cols: list[str] = []
    else:
        numeric_subset = df[correlation_fields]
        constant_cols = [c for c in numeric_subset.columns if numeric_subset[c].nunique() <= 1]
        filtered = numeric_subset.drop(columns=constant_cols) if constant_cols else numeric_subset
        correlation = filtered.corr().round(4)

    return {
        "idle_stats": idle_stats,
        "hold_stats": hold_stats,
        "exit_stats": exit_stats,
        "correlation": correlation,
        "correlation_dropped": constant_cols,
    }


def _compute_representativity_stats(
    df: pd.DataFrame,
    profit_aim: float,
    risk_reward_ratio: float,
) -> dict[str, Any]:
    """Compute representativity statistics for the reward space."""
    pnl_target = _resolve_pnl_target(profit_aim, risk_reward_ratio)
    total = len(df)
    # Map numeric position codes to readable labels to avoid casting Neutral (0.5) to 0
    pos_label_map = {position.value: position.name for position in Positions}
    pos_labeled = df["position"].map(pos_label_map)
    pos_counts = (
        pos_labeled.value_counts().reindex(["Short", "Neutral", "Long"]).fillna(0).astype(int)
    )
    # Actions are encoded as float enum values, casting to int is safe here
    act_counts = df["action"].astype(int).value_counts().sort_index()

    pnl_above_target = float((df["pnl"] > pnl_target).mean())
    pnl_near_target = float(
        ((df["pnl"] >= 0.8 * pnl_target) & (df["pnl"] <= 1.2 * pnl_target)).mean()
    )
    pnl_extreme = float((df["pnl"].abs() >= 0.14).mean())

    duration_overage_share = float((df["duration_ratio"] > 1.0).mean())
    idle_activated = float((df["reward_idle"] != 0).mean())
    hold_activated = float((df["reward_hold"] != 0).mean())
    exit_activated = float((df["reward_exit"] != 0).mean())

    return {
        "total": total,
        "pos_counts": pos_counts,
        "act_counts": act_counts,
        "pnl_above_target": pnl_above_target,
        "pnl_near_target": pnl_near_target,
        "pnl_extreme": pnl_extreme,
        "duration_overage_share": duration_overage_share,
        "idle_activated": idle_activated,
        "hold_activated": hold_activated,
        "exit_activated": exit_activated,
    }


def _prepare_feature_matrix(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]] | None:
    """Build the numeric feature matrix; None when inputs are unusable."""
    canonical_features = [
        "pnl",
        "trade_duration",
        "idle_duration",
        "duration_ratio",
        "idle_ratio",
        "position",
        "action",
        "is_invalid",
    ]
    available_features = [c for c in canonical_features if c in df.columns]
    # Reward column must exist; if absent produce empty stub outputs
    if "reward" not in df.columns or len(df) == 0 or len(available_features) == 0:
        return None
    X = df[available_features].copy()
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    y = df["reward"].copy()
    # Drop wholly NaN or constant columns (provide no signal)
    drop_cols: list[str] = []
    for col in X.columns:
        col_series = X[col]
        if col_series.isna().all() or col_series.nunique(dropna=True) <= 1:
            drop_cols.append(col)
    if drop_cols:
        X = X.drop(columns=drop_cols)
    return X, y, list(X.columns), drop_cols


def _fit_feature_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    seed: int,
    rf_n_jobs: int,
) -> tuple[RandomForestRegressorType, float] | None:
    """Fit the RandomForest and score it; None when fitting fails."""
    model: RandomForestRegressorType | None = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        random_state=seed,
        n_jobs=rf_n_jobs,
    )
    try:
        model.fit(X_train, y_train)
        return model, float(r2_score(y_test, model.predict(X_test)))
    except Exception:
        return None


def _permutation_importance_df(
    model: RandomForestRegressorType,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    usable_features: list[str],
    *,
    seed: int,
    perm_n_jobs: int,
) -> pd.DataFrame:
    """Permutation importance ranked descending; NaN importances on failure."""
    try:
        perm = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=25,
            random_state=seed,
            n_jobs=perm_n_jobs,
        )
        return (
            pd.DataFrame(
                {
                    "feature": usable_features,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )
    except Exception:
        return pd.DataFrame(
            {
                "feature": usable_features,
                "importance_mean": [np.nan] * len(usable_features),
                "importance_std": [np.nan] * len(usable_features),
            }
        )


def _compute_partial_deps(
    model: RandomForestRegressorType | None,
    X_test: pd.DataFrame,
    skip_partial_dependence: bool,
) -> dict[str, pd.DataFrame]:
    """Partial dependence curves for duration/PnL features, best effort."""
    partial_deps: dict[str, pd.DataFrame] = {}
    if model is None or skip_partial_dependence:
        return partial_deps
    for feature in [f for f in ["trade_duration", "idle_duration", "pnl"] if f in X_test.columns]:
        try:
            pd_result = partial_dependence(
                model,
                X_test,
                [feature],
                grid_resolution=50,
                kind="average",
            )
            value_key = "values" if "values" in pd_result else "grid_values"
            partial_deps[feature] = pd.DataFrame(
                {feature: pd_result[value_key][0], "partial_dependence": pd_result["average"][0]}
            )
        except Exception:
            continue
    return partial_deps


def _feature_analysis_fallback_result(
    *,
    usable_features: list[str],
    dropped_features: list[str],
    n_train: int,
    n_test: int,
    top_feature_override: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame], RandomForestRegressorType | None]:
    """NaN importance stub for unusable feature matrices or failed fits."""
    importance_df = pd.DataFrame(
        {
            "feature": list(usable_features),
            "importance_mean": [np.nan] * len(usable_features),
            "importance_std": [np.nan] * len(usable_features),
        }
    )
    top_feature = top_feature_override
    if top_feature is None:
        top_feature = usable_features[0] if usable_features else None
    analysis_stats = {
        "r2_score": np.nan,
        "n_features": len(usable_features),
        "n_samples_train": int(n_train),
        "n_samples_test": int(n_test),
        "top_feature": top_feature,
        "top_importance": np.nan,
        "dropped_features": list(dropped_features),
        "model_fitted": False,
    }
    return importance_df, analysis_stats, {}, None


def _empty_feature_analysis_result() -> tuple[
    pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame], RandomForestRegressorType | None
]:
    """Empty result when inputs lack a reward column or usable features."""
    return (
        pd.DataFrame(columns=["feature", "importance_mean", "importance_std"]),
        {
            "r2_score": np.nan,
            "n_features": 0,
            "n_samples_train": 0,
            "n_samples_test": 0,
            "top_feature": None,
            "top_importance": np.nan,
            "dropped_features": [],
            "model_fitted": False,
        },
        {},
        None,
    )


def _perform_feature_analysis(
    df: pd.DataFrame,
    seed: int,
    *,
    skip_partial_dependence: bool = False,
    rf_n_jobs: int = 1,
    perm_n_jobs: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, pd.DataFrame], RandomForestRegressorType | None]:
    """Compute feature importances using RandomForestRegressor.

    Parameters
    ----------
    df : pd.DataFrame
        Sample data with 'reward' column and feature columns.
    seed : int
        Random seed for reproducibility.
    skip_partial_dependence : bool, default False
        Skip partial dependence computation.
    rf_n_jobs : int, default 1
        Parallel jobs for RandomForestRegressor.
    perm_n_jobs : int, default 1
        Parallel jobs for permutation_importance.

    Returns
    -------
    importance_df : pd.DataFrame
        Feature importances with columns: feature, importance_mean, importance_std.
    analysis_stats : Dict[str, Any]
        Model performance metrics and feature counts.
    partial_deps : Dict[str, pd.DataFrame]
        Partial dependence plots per feature (empty if skipped).
    model : Optional[RandomForestRegressor]
        Fitted model or None on failure.
    """

    def build_feature_analysis_fallback_result(
        *, usable_features, dropped_features, n_train, n_test, top_feature_override=None
    ):
        return _feature_analysis_fallback_result(
            usable_features=usable_features,
            dropped_features=dropped_features,
            n_train=n_train,
            n_test=n_test,
            top_feature_override=top_feature_override,
        )

    if (
        RandomForestRegressor is None
        or train_test_split is None
        or permutation_importance is None
        or r2_score is None
    ):
        raise ImportError("Stats: feature analysis requires scikit-learn")

    prepared = _prepare_feature_matrix(df)
    if prepared is None:
        return _empty_feature_analysis_result()
    X, y, usable_features, drop_cols = prepared
    if len(usable_features) < 2 or X.isna().any().any():
        return build_feature_analysis_fallback_result(
            usable_features=usable_features,
            dropped_features=drop_cols,
            n_train=0,
            n_test=0,
        )
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed)
    except Exception:
        return build_feature_analysis_fallback_result(
            usable_features=usable_features,
            dropped_features=drop_cols,
            n_train=0,
            n_test=0,
        )
    fitted = _fit_feature_model(X_train, y_train, X_test, y_test, seed=seed, rf_n_jobs=rf_n_jobs)
    if fitted is None:
        return build_feature_analysis_fallback_result(
            usable_features=usable_features,
            dropped_features=drop_cols,
            n_train=len(X_train),
            n_test=len(X_test),
        )
    model, r2_local = fitted
    importance_df = _permutation_importance_df(
        model, X_test, y_test, usable_features, seed=seed, perm_n_jobs=perm_n_jobs
    )
    partial_deps = _compute_partial_deps(model, X_test, skip_partial_dependence)

    if not importance_df.empty and pd.notna(importance_df.iloc[0]["importance_mean"]):
        top_feature = importance_df.iloc[0]["feature"]
    elif usable_features:
        top_feature = usable_features[0]
    else:
        top_feature = None
    top_importance = importance_df.iloc[0]["importance_mean"] if not importance_df.empty else np.nan

    analysis_stats = {
        "r2_score": r2_local,
        "n_features": len(usable_features),
        "n_samples_train": len(X_train),
        "n_samples_test": len(X_test),
        "top_feature": top_feature,
        "top_importance": top_importance,
        "dropped_features": drop_cols,
        "model_fitted": True,
    }

    return importance_df, analysis_stats, partial_deps, model


_PANDAS_OFFSETS = "pandas._libs.tslibs.offsets"
_PANDAS_ARRAYS = "pandas.arrays"
_PANDAS_DTYPES = "pandas.core.dtypes.dtypes"

# Pickle payloads are data only: allow exactly the data-reconstruction
# globals pandas and NumPy use to rebuild frames, arrays and scalars,
# plus plain Python containers. Anything else (including pandas or
# NumPy callables such as read_pickle) is rejected.
_PICKLE_ALLOWED_GLOBALS: Final = frozenset(
    {
        # Plain containers and legacy aliases (protocols 0-1).
        ("builtins", "dict"),
        ("builtins", "list"),
        ("builtins", "tuple"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "slice"),
        ("builtins", "complex"),
        ("builtins", "range"),
        ("builtins", "bytes"),
        ("builtins", "bytearray"),
        ("builtins", "str"),
        ("builtins", "int"),
        ("builtins", "float"),
        ("builtins", "bool"),
        ("builtins", "object"),
        ("__builtin__", "dict"),
        ("__builtin__", "list"),
        ("__builtin__", "tuple"),
        ("__builtin__", "set"),
        ("__builtin__", "frozenset"),
        ("__builtin__", "slice"),
        ("__builtin__", "complex"),
        ("__builtin__", "range"),
        ("__builtin__", "bytes"),
        ("__builtin__", "bytearray"),
        ("__builtin__", "str"),
        ("__builtin__", "int"),
        ("__builtin__", "float"),
        ("__builtin__", "bool"),
        ("__builtin__", "object"),
        ("copyreg", "__newobj__"),
        ("copyreg", "_reconstructor"),
        ("copy_reg", "__newobj__"),
        ("copy_reg", "_reconstructor"),
        ("_codecs", "encode"),
        # Collections, dates and decimals.
        ("collections", "OrderedDict"),
        ("collections", "Counter"),
        ("collections", "defaultdict"),
        ("collections", "deque"),
        ("datetime", "date"),
        ("datetime", "time"),
        ("datetime", "datetime"),
        ("datetime", "timedelta"),
        ("datetime", "timezone"),
        ("decimal", "Decimal"),
        # NumPy arrays, dtypes and scalars.
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy", "bool_"),
        ("numpy", "int8"),
        ("numpy", "int16"),
        ("numpy", "int32"),
        ("numpy", "int64"),
        ("numpy", "uint8"),
        ("numpy", "uint16"),
        ("numpy", "uint32"),
        ("numpy", "uint64"),
        ("numpy", "float16"),
        ("numpy", "float32"),
        ("numpy", "float64"),
        ("numpy", "complex64"),
        ("numpy", "complex128"),
        ("numpy", "object_"),
        ("numpy", "str_"),
        ("numpy", "bytes_"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
        # pandas frames, series, indexes and array reconstructors.
        ("pandas", "DataFrame"),
        ("pandas", "Series"),
        ("pandas", "Index"),
        ("pandas", "RangeIndex"),
        ("pandas", "DatetimeIndex"),
        ("pandas", "TimedeltaIndex"),
        ("pandas", "PeriodIndex"),
        ("pandas", "MultiIndex"),
        ("pandas", "IntervalIndex"),
        ("pandas", "CategoricalIndex"),
        ("pandas", "StringDtype"),
        ("pandas", "Int64Dtype"),
        ("pandas", "Int32Dtype"),
        ("pandas", "Int16Dtype"),
        ("pandas", "Int8Dtype"),
        ("pandas", "UInt64Dtype"),
        ("pandas", "UInt32Dtype"),
        ("pandas", "UInt16Dtype"),
        ("pandas", "UInt8Dtype"),
        ("pandas", "Float64Dtype"),
        ("pandas", "Float32Dtype"),
        ("pandas", "BooleanDtype"),
        (_PANDAS_OFFSETS, "Hour"),
        (_PANDAS_OFFSETS, "Minute"),
        (_PANDAS_OFFSETS, "Second"),
        (_PANDAS_OFFSETS, "Millisecond"),
        (_PANDAS_OFFSETS, "Microsecond"),
        (_PANDAS_OFFSETS, "Nanosecond"),
        (_PANDAS_OFFSETS, "Day"),
        (_PANDAS_OFFSETS, "Week"),
        (_PANDAS_OFFSETS, "MonthBegin"),
        (_PANDAS_OFFSETS, "MonthEnd"),
        (_PANDAS_OFFSETS, "QuarterBegin"),
        (_PANDAS_OFFSETS, "QuarterEnd"),
        (_PANDAS_OFFSETS, "YearBegin"),
        (_PANDAS_OFFSETS, "YearEnd"),
        (_PANDAS_OFFSETS, "BDay"),
        (_PANDAS_OFFSETS, "BusinessDay"),
        (_PANDAS_OFFSETS, "DateOffset"),
        (_PANDAS_OFFSETS, "BusinessMonthBegin"),
        (_PANDAS_OFFSETS, "BusinessMonthEnd"),
        (_PANDAS_OFFSETS, "BusinessQuarterBegin"),
        (_PANDAS_OFFSETS, "BusinessQuarterEnd"),
        (_PANDAS_OFFSETS, "BusinessYearBegin"),
        (_PANDAS_OFFSETS, "BusinessYearEnd"),
        (_PANDAS_OFFSETS, "CustomBusinessDay"),
        (_PANDAS_OFFSETS, "CustomBusinessMonthBegin"),
        (_PANDAS_OFFSETS, "CustomBusinessMonthEnd"),
        (_PANDAS_OFFSETS, "CustomBusinessQuarterBegin"),
        (_PANDAS_OFFSETS, "CustomBusinessQuarterEnd"),
        (_PANDAS_OFFSETS, "CustomBusinessYearBegin"),
        (_PANDAS_OFFSETS, "CustomBusinessYearEnd"),
        ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
        ("pandas._libs.internals", "_unpickle_block"),
        (_PANDAS_ARRAYS, "DatetimeArray"),
        (_PANDAS_ARRAYS, "StringArray"),
        (_PANDAS_ARRAYS, "IntegerArray"),
        (_PANDAS_ARRAYS, "FloatingArray"),
        (_PANDAS_ARRAYS, "BooleanArray"),
        ("pandas.core.indexes.base", "_new_Index"),
        ("pandas.core.indexes.datetimes", "_new_DatetimeIndex"),
        ("pandas.core.indexes.datetimes", "DatetimeIndex"),
        ("pandas.core.indexes.timedeltas", "_new_TimedeltaIndex"),
        ("pandas.core.indexes.period", "_new_PeriodIndex"),
        ("pandas.core.indexes.multi", "_new_MultiIndex"),
        ("pandas.core.indexes.interval", "_new_IntervalIndex"),
        ("pandas.core.indexes.category", "_new_CategoricalIndex"),
        ("pandas.core.indexes.timedeltas", "TimedeltaIndex"),
        ("pandas.core.indexes.period", "PeriodIndex"),
        ("pandas.core.indexes.multi", "MultiIndex"),
        ("pandas.core.indexes.interval", "IntervalIndex"),
        ("pandas.core.indexes.category", "CategoricalIndex"),
        ("pandas.core.arrays.categorical", "Categorical"),
        ("pandas.core.arrays.period", "PeriodArray"),
        ("pandas.core.arrays.interval", "IntervalArray"),
        ("pandas.core.arrays.integer", "IntegerArray"),
        ("pandas.core.arrays.floating", "FloatingArray"),
        ("pandas.core.arrays.boolean", "BooleanArray"),
        ("pandas.core.arrays.numpy_", "NumpyExtensionArray"),
        (_PANDAS_DTYPES, "Int64Dtype"),
        (_PANDAS_DTYPES, "Int32Dtype"),
        (_PANDAS_DTYPES, "Int16Dtype"),
        (_PANDAS_DTYPES, "Int8Dtype"),
        (_PANDAS_DTYPES, "UInt64Dtype"),
        (_PANDAS_DTYPES, "UInt32Dtype"),
        (_PANDAS_DTYPES, "UInt16Dtype"),
        (_PANDAS_DTYPES, "UInt8Dtype"),
        (_PANDAS_DTYPES, "Float64Dtype"),
        (_PANDAS_DTYPES, "Float32Dtype"),
        (_PANDAS_DTYPES, "BooleanDtype"),
        (_PANDAS_DTYPES, "StringDtype"),
        ("pandas.core.frame", "DataFrame"),
        ("pandas.core.series", "Series"),
        ("pandas.core.indexes.base", "Index"),
        ("pandas.core.indexes.range", "RangeIndex"),
        ("pandas.core.internals.managers", "BlockManager"),
        ("pandas.core.internals.managers", "SingleBlockManager"),
    }
)


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only reconstructs allowlisted data globals."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _PICKLE_ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"forbidden pickle global: {module}.{name}")


def _restricted_loads(serialized: bytes) -> Any:
    """Deserialize bytes with the restricted unpickler."""
    return _RestrictedUnpickler(io.BytesIO(serialized)).load()


def _resolve_operator_path(path: Path) -> Path:
    """Resolve an operator-supplied path, rejecting relative escapes.

    Absolute paths are explicit operator intent and pass through. Relative
    paths must stay inside the working directory after resolution, so a
    `..` escape cannot redirect file access outside it.
    """
    if path.is_absolute():
        return path.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(Path.cwd().resolve()):
        raise ValueError(f"path escapes the working directory: {path!r}")
    return resolved


_NUMERIC_EXPECTED: Final = frozenset(
    {"pnl", "trade_duration", "idle_duration", "position", "action", "reward"}
)
_NUMERIC_OPTIONAL: Final = frozenset(
    {
        "reward_exit",
        "exit_pnl",
        "terminal_liquidation",
        "execution_tick",
        "reward_idle",
        "reward_hold",
        "reward_invalid",
        "duration_ratio",
        "idle_ratio",
        "max_unrealized_profit",
        "min_unrealized_profit",
        # Additive / shaping components
        "reward_entry_additive",
        "reward_exit_additive",
        "prev_potential",
        "next_potential",
        "is_invalid",
    }
)


def load_real_episodes(
    path: Path,
    *,
    enforce_columns: bool = True,
    artifact_bytes: bytes | None = None,
) -> pd.DataFrame:
    """Load serialized episodes into normalized DataFrame.

    Parameters
    ----------
    path : Path
        Pickle file path used for diagnostics.
    enforce_columns : bool, default True
        Require all expected columns (raise on missing) or fill with NaN.
    artifact_bytes : bytes, optional
        Exact artifact bytes to deserialize instead of reading the path.

    Returns
    -------
    pd.DataFrame
        Transitions with required columns and numeric coercion; PnL units and
        duration timeframes are not converted.
    """

    try:
        if artifact_bytes is None:
            serialized = _resolve_operator_path(path).read_bytes()
        else:
            serialized = artifact_bytes
        episodes_data = _restricted_loads(serialized)
    except Exception as exc:
        raise ValueError(f"Data: failed to unpickle '{path}': {exc!r}") from exc

    df = _extract_transitions_frame(episodes_data, path)
    _coerce_numeric_columns(df, path)
    _ensure_required_columns(df, enforce_columns=enforce_columns)
    return df


def _transitions_frame_from_dict(candidate: Any, path: Path) -> pd.DataFrame:
    """DataFrame from a top-level 'transitions' payload."""
    if isinstance(candidate, pd.DataFrame):
        return candidate.copy()
    try:
        return pd.DataFrame(list(candidate))
    except TypeError as e:
        raise ValueError(
            f"Data: 'transitions' in '{path}' is not iterable (type {type(candidate)!r})"
        ) from e
    except Exception as e:
        raise ValueError(
            f"Data: could not build DataFrame from 'transitions' in '{path}': {e!r}"
        ) from e


def _transitions_frame_from_episode_list(episodes_data: list, path: Path) -> pd.DataFrame:
    """Concatenate 'transitions' from a list of episode payloads."""
    all_transitions = []
    skipped = 0
    for episode in episodes_data:
        if isinstance(episode, dict) and "transitions" in episode:
            all_transitions.extend(_episode_transition_records(episode["transitions"], path))
        else:
            skipped += 1
    if skipped:
        warnings.warn(
            f"Data: skipped {skipped} episode(s) without 'transitions' when loading '{path}'",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
    try:
        return pd.DataFrame(all_transitions)
    except Exception as e:
        raise ValueError(
            f"Data: could not build DataFrame from transitions in '{path}': {e!r}"
        ) from e


def _episode_transition_records(trans: Any, path: Path) -> list:
    """Transition records from one episode payload."""
    if isinstance(trans, pd.DataFrame):
        return trans.to_dict(orient="records")
    try:
        return list(trans)
    except TypeError as e:
        raise ValueError(
            f"Data: episode 'transitions' is not iterable in '{path}' (type {type(trans)!r})"
        ) from e


def _extract_transitions_frame(episodes_data: Any, path: Path) -> pd.DataFrame:
    """Normalize a deserialized episode payload to a DataFrame."""
    # Top-level dict with 'transitions'
    if isinstance(episodes_data, dict) and "transitions" in episodes_data:
        return _transitions_frame_from_dict(episodes_data["transitions"], path)
    # List of episodes where some entries have 'transitions'
    if isinstance(episodes_data, list) and any(
        isinstance(e, dict) and "transitions" in e for e in episodes_data
    ):
        return _transitions_frame_from_episode_list(episodes_data, path)
    try:
        if isinstance(episodes_data, pd.DataFrame):
            return episodes_data.copy()
        return pd.DataFrame(episodes_data)
    except Exception as e:
        raise ValueError(
            f"Data: could not convert pickled object from '{path}' to DataFrame: {e!r}"
        ) from e


def _coerce_numeric_columns(df: pd.DataFrame, path: Path) -> None:
    """Coerce common numeric fields in place; warn on coercion and infinities."""
    for col in _NUMERIC_EXPECTED | _NUMERIC_OPTIONAL:
        if col not in df.columns:
            continue
        before_na = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coerced = df[col].isna().sum() - before_na
        if coerced > 0:
            frac = coerced / len(df) if len(df) > 0 else 0.0
            warnings.warn(
                f"Data: coerced {coerced} non-numeric value(s) ({frac:.1%}) in column '{col}' to NaN when loading '{path}'",
                RewardDiagnosticsWarning,
                stacklevel=2,
            )
        infinite = df[col].isin((np.inf, -np.inf))
        count_infinite = int(infinite.sum())
        if count_infinite:
            df.loc[infinite, col] = np.nan
            warnings.warn(
                f"Data: replaced {count_infinite} non-finite value(s) in column '{col}' with NaN when loading '{path}'",
                RewardDiagnosticsWarning,
                stacklevel=2,
            )


def _ensure_required_columns(df: pd.DataFrame, *, enforce_columns: bool) -> None:
    """Require or fill required columns; ensure optional numeric columns exist."""
    missing_required = _NUMERIC_EXPECTED - set(df.columns)
    if missing_required:
        if enforce_columns:
            raise ValueError(
                f"Data: missing required columns {sorted(missing_required)}. "
                f"Found: {sorted(df.columns)}"
            )
        warnings.warn(
            f"Data: missing columns {sorted(missing_required)}; filled with NaN when loading (enforce_columns=False)",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        for col in missing_required:
            df[col] = np.nan
    # Ensure all optional numeric columns exist for schema stability
    for opt_col in _NUMERIC_OPTIONAL:
        if opt_col not in df.columns:
            df[opt_col] = np.nan


def _stabilize_divergence(value: float, *, bin_count: int, metric_name: str) -> float:
    """Clamp only roundoff-sized negative divergences to their exact lower bound."""
    if value < 0.0:
        tolerance = 8.0 * np.finfo(float).eps * bin_count
        if value >= -tolerance:
            return 0.0
        raise AssertionError(f"Stats: {metric_name} must be >= 0, got {value:.17g}")
    return value


_DISTRIBUTION_SHIFT_FEATURES: Final[tuple[str, ...]] = ("pnl", "trade_duration", "idle_duration")
_MIN_DISTRIBUTION_SHIFT_OBSERVATIONS: Final[int] = 10


def compute_distribution_shift_metrics(
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame,
    *,
    independent_observations: bool = False,
) -> dict[str, float]:
    """Compute distribution shift metrics between synthetic and real samples.

    Returns KL divergence, JS distance, Wasserstein distance, and KS test
    results for continuous features (pnl, trade_duration, idle_duration).
    The inferential KS p-value is reported only with
    ``independent_observations=True``; the descriptive KS statistic is always
    reported. Identical constant distributions yield exact zero distances
    and, inferentially, p=1.0; constants at different values do not.
    """
    metrics: dict[str, float] = {}
    for feature in _DISTRIBUTION_SHIFT_FEATURES:
        metrics.update(
            _distribution_shift_for_feature(
                feature, synthetic_df, real_df, independent_observations
            )
        )
    # Validate distribution shift metrics bounds
    _validate_distribution_metrics(metrics)
    return metrics


def _distribution_shift_for_feature(
    feature: str,
    synthetic_df: pd.DataFrame,
    real_df: pd.DataFrame,
    independent_observations: bool,
) -> dict[str, float]:
    """Shift metrics for one feature; empty dict when not computable."""
    synth_values = synthetic_df[feature].to_numpy(dtype=float, na_value=np.nan)
    real_values = real_df[feature].to_numpy(dtype=float, na_value=np.nan)
    synth_finite = np.isfinite(synth_values)
    real_finite = np.isfinite(real_values)
    if not synth_finite.all():
        synth_values = synth_values[synth_finite]
    if not real_finite.all():
        real_values = real_values[real_finite]
    if min(len(synth_values), len(real_values)) < _MIN_DISTRIBUTION_SHIFT_OBSERVATIONS:
        return {}
    min_val = min(synth_values.min(), real_values.min())
    max_val = max(synth_values.max(), real_values.max())
    # Guard against degenerate distributions (all values identical)
    if not np.isfinite(min_val) or not np.isfinite(max_val):
        return {}
    if max_val == min_val:
        # All mass at a single point -> shift metrics are all zero by definition
        metrics = {
            f"{feature}_kl_divergence": 0.0,
            f"{feature}_js_distance": 0.0,
            f"{feature}_wasserstein": 0.0,
            f"{feature}_ks_statistic": 0.0,
        }
        if independent_observations:
            metrics[f"{feature}_ks_pvalue"] = 1.0
        return metrics
    return _histogram_shift_metrics(feature, synth_values, real_values, independent_observations)


def _histogram_shift_metrics(
    feature: str,
    synth_values: np.ndarray,
    real_values: np.ndarray,
    independent_observations: bool,
) -> dict[str, float]:
    """KL/JS/Wasserstein/KS metrics from smoothed histograms."""
    min_val = min(synth_values.min(), real_values.min())
    max_val = max(synth_values.max(), real_values.max())
    bins = np.unique(np.linspace(min_val, max_val, 50))
    # Normalize counts before smoothing so proportional histograms stay identical.
    hist_synth, _ = np.histogram(synth_values, bins=bins, density=False)
    hist_real, _ = np.histogram(real_values, bins=bins, density=False)
    hist_synth = hist_synth / hist_synth.sum()
    hist_real = hist_real / hist_real.sum()
    # Add a common epsilon to avoid log(0), then restore unit mass.
    epsilon = float(INTERNAL_GUARDS["histogram_epsilon"])
    hist_synth = hist_synth + epsilon
    hist_real = hist_real + epsilon
    hist_synth = hist_synth / hist_synth.sum()
    hist_real = hist_real / hist_real.sum()
    # KL(synthetic||real): measures how much synthetic diverges from real
    bin_count = len(hist_synth)
    metrics: dict[str, float] = {
        f"{feature}_kl_divergence": _stabilize_divergence(
            float(entropy(hist_synth, hist_real)),
            bin_count=bin_count,
            metric_name=f"{feature} KL divergence",
        )
    }
    # JS distance is the square root of the symmetric JS divergence.
    mixture = 0.5 * (hist_synth + hist_real)
    js_divergence = _stabilize_divergence(
        0.5 * (float(entropy(hist_synth, mixture)) + float(entropy(hist_real, mixture))),
        bin_count=bin_count,
        metric_name=f"{feature} JS divergence",
    )
    metrics[f"{feature}_js_distance"] = math.sqrt(js_divergence)
    metrics[f"{feature}_wasserstein"] = float(stats.wasserstein_distance(synth_values, real_values))
    ks_stat, ks_pval = stats.ks_2samp(synth_values, real_values)
    metrics[f"{feature}_ks_statistic"] = float(ks_stat)
    if independent_observations:
        metrics[f"{feature}_ks_pvalue"] = float(ks_pval)
    return metrics


_UNIT_RANGE = "in [0,1]"

# (suffix, predicate, label, range description) for distribution metric bounds.
_DISTRIBUTION_METRIC_BOUNDS: Final = (
    ("kl_divergence", lambda v: v >= 0, "KL divergence", ">= 0"),
    ("js_distance", lambda v: 0 <= v <= 1, "JS distance", _UNIT_RANGE),
    ("wasserstein", lambda v: v >= 0, "Wasserstein distance", ">= 0"),
    ("ks_statistic", lambda v: 0 <= v <= 1, "KS statistic", _UNIT_RANGE),
    ("pvalue", lambda v: 0 <= v <= 1, "p-value", _UNIT_RANGE),
)


def _validate_distribution_metrics(metrics: dict[str, float]) -> None:
    """Validate mathematical bounds of distribution shift metrics."""
    for key, value in metrics.items():
        if not np.isfinite(value):
            raise AssertionError(f"Stats: distribution metric {key} is not finite: {value}")
        for suffix, predicate, label, description in _DISTRIBUTION_METRIC_BOUNDS:
            if suffix in key and not predicate(value):
                raise AssertionError(f"Stats: {label} {key} must be {description}, got {value:.6f}")


def statistical_hypothesis_tests(
    df: pd.DataFrame,
    *,
    independent_observations: bool,
    adjust_method: str = ADJUST_METHODS[0],
    seed: int = 42,
) -> dict[str, Any]:
    """Statistical hypothesis tests (Spearman, Kruskal-Wallis, Mann-Whitney).

    Requires ``independent_observations=True``; non-finite p-values become
    explicitly non-applicable and are excluded from the finite-only
    Benjamini-Hochberg family.

    Parameters
    ----------
    df : pd.DataFrame
        Synthetic samples.
    adjust_method : {'none','benjamini_hochberg'}
        Optional p-value multiple test correction.
    seed : int
        Random seed for bootstrap resampling.
    """
    if independent_observations is not True:
        raise ValueError("Stats: hypothesis tests require independent_observations=True")
    results: dict[str, Any] = {}
    if (idle := _idle_correlation_test(df, seed)) is not None:
        results["idle_correlation"] = idle
    if (position := _position_reward_test(df)) is not None:
        results["position_reward_difference"] = position
    if (pnl := _pnl_sign_test(df)) is not None:
        results["pnl_sign_reward_difference"] = pnl
    for result in results.values():
        result["applicable"] = bool(np.isfinite(result["p_value"]))
        if not result["applicable"]:
            result["significant"] = None
            result["interpretation"] = "N/A (undefined test statistic)"
            result["p_value_adj"] = np.nan
            result["significant_adj"] = None
    _apply_bh_adjustment(results, adjust_method, alpha=0.05)
    # Validate hypothesis test results
    _validate_hypothesis_test_results(results)
    return results


def _idle_correlation_test(df: pd.DataFrame, seed: int) -> dict[str, Any] | None:
    """Spearman correlation between idle duration and idle reward, with bootstrap CI."""
    idle_mask = df["reward_idle"] != 0
    if idle_mask.sum() < 30:
        return None
    idle_dur = df.loc[idle_mask, "idle_duration"]
    idle_rew = df.loc[idle_mask, "reward_idle"]
    rho, p_val = stats.spearmanr(idle_dur, idle_rew)
    # Bootstrap CI: resample pairs to preserve bivariate structure
    bootstrap_rhos = []
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        idx = rng.choice(len(idle_dur), size=len(idle_dur), replace=True)
        boot_rho, _ = stats.spearmanr(idle_dur.iloc[idx], idle_rew.iloc[idx])
        # Handle NaN case if all values identical in bootstrap sample
        if np.isfinite(boot_rho):
            bootstrap_rhos.append(boot_rho)
    if bootstrap_rhos:
        ci_low, ci_high = np.percentile(bootstrap_rhos, [2.5, 97.5])
    else:
        # Fallback if no valid bootstrap samples
        ci_low, ci_high = np.nan, np.nan
    return {
        "test": "Spearman rank correlation",
        "rho": float(rho),
        "p_value": float(p_val),
        "ci_95": (float(ci_low), float(ci_high)),
        "significant": bool(p_val < 0.05),
        "interpretation": "Strong negative correlation expected"
        if rho < -0.7
        else "Check the logic",
        "n_samples": int(idle_mask.sum()),
    }


def _position_reward_test(df: pd.DataFrame) -> dict[str, Any] | None:
    """Kruskal-Wallis test of reward differences across positions."""
    position_groups = [
        df[df["position"] == pos]["reward"].dropna().values for pos in df["position"].unique()
    ]
    position_groups = [g for g in position_groups if len(g) >= 10]
    if len(position_groups) < 2:
        return None
    if all(np.all(g == position_groups[0][0]) for g in position_groups):
        h_stat, p_val = np.nan, np.nan
    else:
        h_stat, p_val = stats.kruskal(*position_groups)
    n_total = sum(len(g) for g in position_groups)
    epsilon_sq = h_stat / (n_total - 1) if n_total > 1 else 0.0
    if epsilon_sq > 0.14:
        interpretation = "Large effect"
    elif epsilon_sq > 0.06:
        interpretation = "Medium effect"
    else:
        interpretation = "Small effect"
    return {
        "test": "Kruskal-Wallis H",
        "statistic": float(h_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05),
        "effect_size_epsilon_sq": float(epsilon_sq),
        "interpretation": interpretation,
        "n_groups": len(position_groups),
    }


def _pnl_sign_test(df: pd.DataFrame) -> dict[str, Any] | None:
    """Mann-Whitney U test of reward by PnL sign."""
    pnl_positive = df[df["pnl"] > 0]["reward"].dropna()
    pnl_negative = df[df["pnl"] < 0]["reward"].dropna()
    if len(pnl_positive) < 30 or len(pnl_negative) < 30:
        return None
    u_stat, p_val = stats.mannwhitneyu(pnl_positive, pnl_negative)
    n1, n2 = len(pnl_positive), len(pnl_negative)
    rb = 2.0 * (float(u_stat) / float(n1 * n2)) - 1.0 if n1 > 0 and n2 > 0 else np.nan
    if np.isfinite(rb):
        rb = float(np.clip(rb, -1.0, 1.0))
    return {
        "test": "Mann-Whitney U (pnl+ vs pnl-)",
        "statistic": float(u_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05),
        "median_pnl_positive": float(pnl_positive.median()),
        "median_pnl_negative": float(pnl_negative.median()),
        "effect_size_rank_biserial": float(rb) if np.isfinite(rb) else np.nan,
    }


def _apply_bh_adjustment(results: dict[str, Any], adjust_method: str, *, alpha: float) -> None:
    """Benjamini-Hochberg adjustment of applicable p-values, in place."""
    _valid_adjust = set(ADJUST_METHODS)
    if adjust_method not in _valid_adjust:
        raise ValueError(
            f"Stats: unsupported adjust_method '{adjust_method}'. "
            f"Expected one of: {list(ADJUST_METHODS)}"
        )
    if adjust_method not in _valid_adjust - {ADJUST_METHODS[0]} or not results:
        return
    # Collect p-values
    items = [(name, res) for name, res in results.items() if res["applicable"]]
    if not items:
        return
    pvals = np.array([v[1]["p_value"] for v in items])
    m = len(pvals)
    order = np.argsort(pvals)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, m + 1)
    adj = pvals * m / ranks
    # enforce monotonicity
    adj_sorted = np.minimum.accumulate(adj[order][::-1])[::-1]
    adj_final = np.empty_like(adj_sorted)
    adj_final[order] = np.clip(adj_sorted, 0, 1)
    # Attach adjusted p-values and recompute significance
    for (name, res), p_adj in zip(items, adj_final, strict=False):
        res["p_value_adj"] = float(p_adj)
        res["significant_adj"] = bool(p_adj < alpha)
        results[name] = res


def _validate_hypothesis_result(test_name: str, result: dict[str, Any]) -> None:
    """Validate one hypothesis-test result's p-values, effect sizes and CI."""
    if result.get("applicable") is False:
        return
    # (key, predicate, label, range description, allow NaN)
    checks = [
        ("p_value", lambda v: 0 <= v <= 1, "p-value", "not in [0,1] or NaN", True),
        ("p_value_adj", lambda v: 0 <= v <= 1, "adjusted p-value", "not in [0,1] or NaN", True),
        ("effect_size_epsilon_sq", lambda v: v >= 0, "ε²", "must be finite and >= 0", False),
        (
            "effect_size_rank_biserial",
            lambda v: -1 <= v <= 1,
            "rank-biserial correlation",
            "must be finite and in [-1,1]",
            False,
        ),
        ("rho", lambda v: -1 <= v <= 1, "correlation coefficient", "not in [-1,1]", False),
    ]
    for check in checks:
        _validate_hypothesis_field(test_name, result, *check)
    _validate_hypothesis_ci(test_name, result)


def _validate_hypothesis_field(
    test_name: str,
    result: dict[str, Any],
    key: str,
    predicate: Any,
    label: str,
    description: str,
    allow_nan: bool,
) -> None:
    """Validate one numeric field of a hypothesis-test result."""
    if key not in result:
        return
    value = result[key]
    if allow_nan and np.isnan(value):
        return
    if np.isfinite(value) and predicate(value):
        return
    # rho only rejects finite out-of-range values; NaN/Inf pass through.
    if key == "rho" and not np.isfinite(value):
        return
    raise AssertionError(f"Stats: invalid {label} for {test_name}: {value:.6f} {description}")


def _validate_hypothesis_ci(test_name: str, result: dict[str, Any]) -> None:
    """Confidence intervals must be properly ordered."""
    ci = result.get("ci_95")
    if isinstance(ci, (tuple, list)) and len(ci) == 2:
        ci_low, ci_high = ci
        if np.isfinite(ci_low) and np.isfinite(ci_high) and ci_low > ci_high:
            raise AssertionError(
                f"Stats: invalid CI ordering for {test_name}: [{ci_low:.6f}, {ci_high:.6f}]"
            )


def _validate_hypothesis_test_results(results: dict[str, Any]) -> None:
    """Validate statistical properties of hypothesis test results."""
    for test_name, result in results.items():
        _validate_hypothesis_result(test_name, result)


def bootstrap_confidence_intervals(
    df: pd.DataFrame,
    metrics: list[str],
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
    *,
    independent_observations: bool,
    **_legacy_kwargs: Any,
) -> dict[str, tuple[float, float, float]]:
    """Compute bootstrap confidence intervals for metric means.

    Requires ``independent_observations=True``; skips metrics with <10 samples.
    Bounds are raw finite percentile estimates ordered low<=high and are not
    forced to contain the point estimate; constant metrics retain their exact
    degenerate interval in both strict and relaxed modes.

    ``strict_diagnostics`` remains accepted for calling compatibility; it no
    longer affects the calculation.
    """
    if set(_legacy_kwargs) - {"strict_diagnostics"}:
        raise TypeError(
            "bootstrap_confidence_intervals() got unexpected keyword argument(s): "
            f"{', '.join(sorted(set(_legacy_kwargs) - {'strict_diagnostics'}))}"
        )
    if independent_observations is not True:
        raise ValueError("Stats: bootstrap intervals require independent_observations=True")
    if n_bootstrap < 1:
        raise ValueError("Stats: n_bootstrap must be positive")
    alpha = 1 - confidence_level
    lower_percentile = 100 * alpha / 2
    upper_percentile = 100 * (1 - alpha / 2)

    results = {}

    # Advisory: very low bootstrap counts produce unstable CI widths
    min_rec = int(INTERNAL_GUARDS["bootstrap_min_recommended"])
    if n_bootstrap < min_rec:
        warnings.warn(
            f"Stats: n_bootstrap={n_bootstrap} < {min_rec}; confidence intervals may be unstable",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )

    # Local RNG to avoid mutating global NumPy RNG state
    rng = np.random.default_rng(seed)

    for metric in metrics:
        if metric not in df.columns:
            continue

        data = df[metric].dropna()
        if len(data) < 10:
            continue

        # Mean point estimate
        point_est = float(data.mean())

        # Constant distribution detection (all values identical / zero variance)
        data_array = data.values  # speed
        if data_array.size == 0:
            continue
        if np.ptp(data_array) == 0:  # zero range -> constant
            results[metric] = (point_est, point_est, point_est)
            continue

        # Bootstrap resampling
        bootstrap_means = []
        n = len(data_array)
        for _ in range(n_bootstrap):
            indices = rng.integers(0, n, size=n)
            bootstrap_means.append(float(data_array[indices].mean()))

        ci_low = float(np.percentile(bootstrap_means, lower_percentile))
        ci_high = float(np.percentile(bootstrap_means, upper_percentile))

        results[metric] = (point_est, ci_low, ci_high)

    # Validate bootstrap confidence intervals
    _validate_bootstrap_results(results)

    return results


def _validate_bootstrap_results(results: dict[str, tuple[float, float, float]]) -> None:
    """Validate finite estimates and ordered percentile bounds without altering them."""
    for metric, (mean, ci_low, ci_high) in results.items():
        # CI bounds must be finite
        if not (np.isfinite(mean) and np.isfinite(ci_low) and np.isfinite(ci_high)):
            raise AssertionError(
                f"Stats: bootstrap CI for {metric}: non-finite values "
                f"(mean={mean}, ci_low={ci_low}, ci_high={ci_high})"
            )

        # Percentile intervals need not contain the original sample mean.
        if ci_low > ci_high:
            raise AssertionError(
                f"Stats: bootstrap CI for {metric}: ordering violation "
                f"({ci_low:.6f} > {ci_high:.6f})"
            )


def distribution_diagnostics(
    df: pd.DataFrame,
    *,
    independent_observations: bool = False,
    seed: int | None = None,
    strict_diagnostics: bool = False,
) -> dict[str, Any]:
    """Return moments and normality diagnostics for available numeric columns.

    Normality tests are inferential and only run with
    ``independent_observations=True``; the Q-Q fit and higher moments are
    descriptive. Constants retain exact mean/std, mark higher moments as N/A
    and omit tests and Q-Q fits in both strict and relaxed modes.
    """
    diagnostics: dict[str, Any] = {}
    _ = seed  # placeholder to keep signature for future reproducibility extensions
    for col in ["reward", "pnl", "trade_duration", "idle_duration"]:
        if col not in df.columns:
            continue
        data = df[col].dropna().to_numpy(dtype=float)
        if len(data) < 10:
            continue
        diagnostics.update(
            _column_distribution_diagnostics(
                col, data, independent_observations, strict_diagnostics
            )
        )
    _validate_distribution_diagnostics(diagnostics)
    return diagnostics


def _column_distribution_diagnostics(
    col: str,
    data: np.ndarray,
    independent_observations: bool,
    strict_diagnostics: bool,
) -> dict[str, Any]:
    """Moments and normality diagnostics for one numeric column."""
    diagnostics: dict[str, Any] = {
        f"{col}_mean": float(np.mean(data)),
        f"{col}_std": float(np.std(data, ddof=1)),
    }
    if np.ptp(data) == 0:
        diagnostics[f"{col}_skewness"] = None
        diagnostics[f"{col}_kurtosis"] = None
        diagnostics[f"{col}_constant"] = True
        return diagnostics
    skew_v = float(stats.skew(data))
    kurt_v = float(stats.kurtosis(data, fisher=True))
    diagnostics[f"{col}_skewness"] = skew_v
    diagnostics[f"{col}_kurtosis"] = kurt_v
    thr = INTERNAL_GUARDS["moment_extreme_threshold"]
    if abs(skew_v) > thr or abs(kurt_v) > thr:
        msg = f"Stats: extreme moment(s) for {col}: skew={skew_v:.3e}, kurtosis={kurt_v:.3e} exceeds threshold {thr}"
        if strict_diagnostics:
            raise AssertionError(msg)
        warnings.warn(msg, RewardDiagnosticsWarning, stacklevel=2)
    if independent_observations:
        diagnostics.update(_normality_tests(col, data))
    (_osm, _osr), (_slope, _intercept, r) = probplot(data, dist="norm", plot=None)
    diagnostics[f"{col}_qq_r_squared"] = float(r**2)
    return diagnostics


def _normality_tests(col: str, data: np.ndarray) -> dict[str, Any]:
    """Shapiro-Wilk (small samples) and Anderson-Darling normality tests."""
    diagnostics: dict[str, Any] = {}
    if len(data) < 5000:
        sw_stat, sw_pval = stats.shapiro(data)
        diagnostics[f"{col}_shapiro_stat"] = float(sw_stat)
        diagnostics[f"{col}_shapiro_pval"] = float(sw_pval)
        diagnostics[f"{col}_is_normal_shapiro"] = bool(sw_pval > 0.05)
    ad_result = stats.anderson(data, dist="norm")
    diagnostics[f"{col}_anderson_stat"] = float(ad_result.statistic)
    diagnostics[f"{col}_anderson_critical_5pct"] = float(ad_result.critical_values[2])
    diagnostics[f"{col}_is_normal_anderson"] = bool(
        ad_result.statistic < ad_result.critical_values[2]
    )
    return diagnostics


def _validate_distribution_diagnostics(diag: dict[str, Any]) -> None:
    """Validate reported diagnostics without fabricating undefined statistics."""
    for key, value in diag.items():
        _validate_distribution_diagnostic(diag, key, value)


def _validate_distribution_diagnostic(diag: dict[str, Any], key: str, value: Any) -> None:
    """Validate one distribution diagnostic entry."""
    if value is None and key.endswith(("_skewness", "_kurtosis")):
        column = key.rsplit("_", 1)[0]
        if diag.get(f"{column}_constant") is True:
            return
    if value is None or not np.isfinite(value):
        raise AssertionError(f"Stats: distribution diagnostic {key} is not finite: {value}")
    if key.endswith("_shapiro_pval") and not (0 <= value <= 1):
        raise AssertionError(f"Stats: Shapiro p-value {key} must be in [0, 1], got {value}")
    if key.endswith("_qq_r_squared") and not (0 <= value <= 1):
        raise AssertionError(f"Stats: Q-Q R^2 {key} must be in [0, 1], got {value}")


"""PBRS (Potential-Based Reward Shaping) transforms & helpers."""

# === PBRS TRANSFORM FUNCTIONS ===


def _apply_transform_tanh(value: float) -> float:
    """tanh: tanh(x) in (-1, 1)."""
    return float(math.tanh(value))


def _apply_transform_softsign(value: float) -> float:
    """softsign: x / (1 + |x|) in (-1, 1)."""
    x = value
    return float(x / (1.0 + abs(x)))


def _apply_transform_arctan(value: float) -> float:
    """arctan: (2/π) · arctan(x) in (-1, 1)."""
    return float((2.0 / math.pi) * math.atan(value))


def _apply_transform_sigmoid(value: float) -> float:
    """sigmoid: 2σ(x) - 1, σ(x) = 1/(1 + e^(-x)) in (-1, 1)."""
    x = value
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


def _apply_transform_softsign_sqrt(value: float) -> float:
    """softsign_sqrt: x / sqrt(1 + x^2) in (-1, 1)."""
    return float(value / math.hypot(1.0, value))


def _apply_transform_clip(value: float) -> float:
    """clip: clip(x, -1, 1) in [-1, 1]."""
    return float(np.clip(value, -1.0, 1.0))


def apply_transform(transform_name: TransformFunction | str, value: float, **kwargs: Any) -> float:
    """Apply named transform; unknown names fallback to tanh with warning."""
    transforms = {
        "tanh": _apply_transform_tanh,
        "softsign": _apply_transform_softsign,
        "arctan": _apply_transform_arctan,
        "sigmoid": _apply_transform_sigmoid,
        "softsign_sqrt": _apply_transform_softsign_sqrt,
        "clip": _apply_transform_clip,
    }

    if transform_name not in transforms:
        _warn_unknown_mode(
            "potential_transform",
            transform_name,
            transforms.keys(),
            "tanh",
            stacklevel=2,
        )
        return _apply_transform_tanh(value)
    return transforms[transform_name](value, **kwargs)


# === PBRS HELPER FUNCTIONS ===


def _get_potential_gamma(params: RewardParams) -> float:
    """Return validated potential_gamma.

    Process:
    - If missing, unparsable, or non-finite -> POTENTIAL_GAMMA_DEFAULT with warning.
    - If outside [0,1] -> clamp + warning including original value.
    - Guarantee returned float ∈ [0,1].
    """
    raw_gamma = params.get("potential_gamma")
    bounds = _PARAMETER_BOUNDS["potential_gamma"]
    if isinstance(raw_gamma, (int, float, np.integer, np.floating)):
        native_finite = isinstance(raw_gamma, (int, np.integer)) or np.isfinite(raw_gamma)
        if native_finite and not bounds["min"] <= raw_gamma <= bounds["max"]:
            gamma = float(bounds["min"] if raw_gamma < bounds["min"] else bounds["max"])
            warnings.warn(
                f"PBRS: potential_gamma={raw_gamma} outside [0,1]; clamped to {gamma}",
                RewardDiagnosticsWarning,
                stacklevel=2,
            )
            return gamma

    gamma = _get_float_param(params, "potential_gamma", np.nan)
    if not np.isfinite(gamma):
        if "potential_gamma" in params:
            message = (
                f"PBRS: potential_gamma={raw_gamma!r} is invalid or non-finite; "
                f"using default {POTENTIAL_GAMMA_DEFAULT}"
            )
        else:
            message = (
                f"PBRS: potential_gamma not specified; using default {POTENTIAL_GAMMA_DEFAULT}"
            )
        warnings.warn(
            message,
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        return POTENTIAL_GAMMA_DEFAULT

    raw_gamma = float(gamma)
    gamma, reason_parts = _clamp_float_to_bounds("potential_gamma", raw_gamma, strict=False)
    if reason_parts:
        warnings.warn(
            f"PBRS: potential_gamma={raw_gamma} outside [0,1]; clamped to {gamma}",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
    return float(gamma)


# === PBRS IMPLEMENTATION ===


def _get_fee_rates(params: RewardParams) -> tuple[float, float]:
    """Return clamped `(entry_fee_rate, exit_fee_rate)`.

    Semantics follow Freqtrade's `BaseEnvironment` fee helpers:
    - Entry fee is applied as multiplication: `price * (1 + entry_fee_rate)`.
    - Exit fee is applied as division: `price / (1 + exit_fee_rate)`.

    Notes:
    - Supports two tunables (`entry_fee_rate`, `exit_fee_rate`).
    - Missing/non-finite values fall back to the min bound (usually 0.0).
    - Values are clamped to `_PARAMETER_BOUNDS`.

    This function intentionally clamps (never raises) so callers do not need to
    pre-run `validate_reward_parameters()`.
    """

    raw_entry_fee_rate = _get_float_param(params, "entry_fee_rate")
    raw_exit_fee_rate = _get_float_param(params, "exit_fee_rate")

    entry_fee_rate, _ = _clamp_float_to_bounds(
        "entry_fee_rate",
        float(raw_entry_fee_rate),
        strict=False,
    )
    exit_fee_rate, _ = _clamp_float_to_bounds(
        "exit_fee_rate",
        float(raw_exit_fee_rate),
        strict=False,
    )

    return entry_fee_rate, exit_fee_rate


def _apply_entry_fee(price: float, entry_fee_rate: float) -> float:
    return float(price * (1.0 + entry_fee_rate))


def _apply_exit_fee(price: float, exit_fee_rate: float) -> float:
    denom = 1.0 + exit_fee_rate
    if denom <= 0.0 or not np.isfinite(denom):
        return float(price)
    return float(price / denom)


def _compute_unrealized_pnl_estimate(
    position: Positions,
    *,
    entry_open: float,
    current_open: float,
    params: RewardParams,
) -> float:
    """Estimate unrealized PnL using fee application parity with Freqtrade.

    Long:
        entry_price = entry_open * (1 + entry_fee_rate)
        current_price = current_open / (1 + exit_fee_rate)
        pnl = (current_price - entry_price) / entry_price

    Short:
        entry_price = entry_open / (1 + exit_fee_rate)
        current_price = current_open * (1 + entry_fee_rate)
        pnl = (entry_price - current_price) / entry_price
    """

    if position not in (Positions.Long, Positions.Short):
        return 0.0

    if not np.isfinite(entry_open) or entry_open <= 0.0:
        return 0.0
    if not np.isfinite(current_open) or current_open <= 0.0:
        return 0.0

    entry_fee_rate, exit_fee_rate = _get_fee_rates(params)

    if position == Positions.Long:
        current_price = _apply_exit_fee(current_open, exit_fee_rate)
        entry_price = _apply_entry_fee(entry_open, entry_fee_rate)
        if np.isclose(entry_price, 0.0) or not np.isfinite(entry_price):
            return 0.0
        pnl = (current_price - entry_price) / entry_price
    else:
        current_price = _apply_entry_fee(current_open, entry_fee_rate)
        entry_price = _apply_exit_fee(entry_open, exit_fee_rate)
        if np.isclose(entry_price, 0.0) or not np.isfinite(entry_price):
            return 0.0
        pnl = (entry_price - current_price) / entry_price

    if not np.isfinite(pnl):
        return 0.0
    return float(pnl)


def _loss_duration_multiplier(pnl_ratio: float, risk_reward_ratio: float) -> float:
    """Return duration multiplier for loss-side holds."""

    if not np.isfinite(pnl_ratio) or pnl_ratio >= 0.0:
        return 1.0
    if not np.isfinite(risk_reward_ratio) or risk_reward_ratio <= 0.0:
        return 1.0
    return float(risk_reward_ratio)


def _compute_hold_potential(
    pnl: float,
    pnl_target: float,
    duration_ratio: float,
    risk_reward_ratio: float,
    params: RewardParams,
    base_factor: float,
) -> float:
    """Compute PBRS hold potential Φ(s)."""
    if not _get_bool_param(params, "hold_potential_enabled"):
        return _fail_safely("hold_potential_disabled")

    return _compute_pnl_duration_signal(
        kind="hold_potential",
        pnl=pnl,
        pnl_target=pnl_target,
        duration_ratio=duration_ratio,
        params=params,
        scale_key="hold_potential_ratio",
        gain_key="hold_potential_gain",
        transform_pnl_key="hold_potential_transform_pnl",
        transform_dur_key="hold_potential_transform_duration",
        non_finite_key="non_finite_hold_potential",
        risk_reward_ratio=risk_reward_ratio,
        base_factor=base_factor,
    )


def _compute_entry_additive(
    pnl: float,
    pnl_target: float,
    duration_ratio: float,
    params: RewardParams,
    base_factor: float,
) -> float:
    if not _get_bool_param(params, "entry_additive_enabled"):
        return _fail_safely("entry_additive_disabled")
    return _compute_pnl_duration_signal(
        kind="entry_additive",
        pnl=pnl,
        pnl_target=pnl_target,
        duration_ratio=duration_ratio,
        params=params,
        scale_key="entry_additive_ratio",
        gain_key="entry_additive_gain",
        transform_pnl_key="entry_additive_transform_pnl",
        transform_dur_key="entry_additive_transform_duration",
        non_finite_key="non_finite_entry_additive",
        base_factor=base_factor,
    )


def _compute_exit_additive(
    pnl: float,
    pnl_target: float,
    duration_ratio: float,
    params: RewardParams,
    base_factor: float,
) -> float:
    if not _get_bool_param(params, "exit_additive_enabled"):
        return _fail_safely("exit_additive_disabled")
    return _compute_pnl_duration_signal(
        kind="exit_additive",
        pnl=pnl,
        pnl_target=pnl_target,
        duration_ratio=duration_ratio,
        params=params,
        scale_key="exit_additive_ratio",
        gain_key="exit_additive_gain",
        transform_pnl_key="exit_additive_transform_pnl",
        transform_dur_key="exit_additive_transform_duration",
        non_finite_key="non_finite_exit_additive",
        base_factor=base_factor,
    )


def _clamp_exit_potential_decay(params: RewardParams) -> float:
    """Exit potential decay clamped to [0, 1] with diagnostics for invalid values."""
    decay = _get_float_param(params, "exit_potential_decay")
    if not np.isfinite(decay):
        warnings.warn(
            f"PBRS: exit_potential_decay={decay} is non-finite; using 0.0",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        return 0.0
    if decay < 0.0:
        warnings.warn(
            f"PBRS: exit_potential_decay={decay} below 0; clamped to 0.0",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        return 0.0
    if decay > 1.0:
        warnings.warn(
            f"PBRS: exit_potential_decay={decay} above 1; clamped to 1.0",
            RewardDiagnosticsWarning,
            stacklevel=2,
        )
        return 1.0
    return decay


def _compute_exit_potential(
    prev_potential: float,
    params: RewardParams,
    gamma: float,
    *,
    mode: str | None = None,
) -> float:
    """Return exit potential using the selected mode and validated PBRS gamma."""
    mode = _resolve_exit_potential_mode(
        params.get("exit_potential_mode", DEFAULT_MODEL_REWARD_PARAMETERS["exit_potential_mode"])
        if mode is None
        else mode,
        warn_invalid=True,
        stacklevel=3,
    )
    if mode == "canonical" or mode == "non_canonical":
        return _fail_safely("canonical_exit_potential")

    if mode == "progressive_release":
        next_potential = prev_potential * (1.0 - _clamp_exit_potential_decay(params))
    elif mode == "spike_cancel":
        next_potential = (
            prev_potential if gamma <= 0.0 or not np.isfinite(gamma) else prev_potential / gamma
        )
    elif mode == "retain_previous":
        next_potential = prev_potential
    else:
        return _fail_safely("invalid_exit_potential_mode")

    if not np.isfinite(next_potential):
        next_potential = _fail_safely("non_finite_next_exit_potential")
    return float(next_potential)


def compute_pbrs_components(
    current_pnl: float,
    pnl_target: float,
    current_duration_ratio: float,
    next_pnl: float,
    next_duration_ratio: float,
    params: RewardParams,
    *,
    base_factor: float,
    risk_reward_ratio: float,
    prev_potential: float,
    entry_pnl: float,
    is_exit: bool = False,
    is_entry: bool = False,
) -> tuple[float, float, float, float, float]:
    """Compute potential-based reward shaping (PBRS) components.

    This function computes the PBRS shaping terms.

    Canonical PBRS Formula
    ----------------------
    R'(s,a,s') = R(s,a,s') + Δ(s,a,s')

    Non-Canonical PBRS Formula
    --------------------------
    R'(s,a,s') = R(s,a,s') + Δ(s,a,s') + entry_additive + exit_additive

    where:
        Δ(s,a,s') = γ·Φ(s') - Φ(s)  (PBRS shaping term)

    Hold Potential Formula
    ----------------------
    Let:
        r_pnl = pnl / pnl_target
        r_dur = max(duration_ratio, 0)
        scale = base_factor · hold_potential_ratio
        g = gain
        T_pnl, T_dur = configured bounded transforms
        m_dur = 1.0 if r_pnl >= 0 else loss_duration_multiplier(r_pnl, risk_reward_ratio)

    Then:
        Φ_hold(s) = scale · 0.5 · [T_pnl(g·r_pnl) + sign(r_pnl)·m_dur·T_dur(g·r_dur)]
        Loss-side bound: |Φ_hold| <= scale * (1 + risk_reward_ratio) / 2.
        Global bound uses scale * max(1, (1 + risk_reward_ratio) / 2).

    Returns
    -------
    tuple[float, float, float, float, float]
        (reward_shaping, next_potential, pbrs_delta, entry_additive, exit_additive)

        - reward_shaping: Δ(s,a,s') = γ·Φ(s') - Φ(s), the PBRS shaping term
        - next_potential: Φ(s'), the potential function value for next state
        - pbrs_delta: Same as reward_shaping
        - entry_additive: Optional non-PBRS entry bonus (0.0 if disabled or not entry)
        - exit_additive: Optional non-PBRS exit bonus (0.0 if disabled or not exit)

    Notes
    -----
    In canonical mode (exit_potential_mode='canonical'), entry_additive and exit_additive
    are forced to 0.0 to preserve PBRS policy invariance.
    """
    gamma = _get_potential_gamma(params)

    prev_potential = float(prev_potential) if np.isfinite(prev_potential) else 0.0

    exit_mode = _resolve_exit_potential_mode(
        params.get("exit_potential_mode", DEFAULT_MODEL_REWARD_PARAMETERS["exit_potential_mode"]),
        warn_invalid=True,
        stacklevel=3,
    )
    canonical_mode = exit_mode == "canonical"

    hold_potential_enabled = _get_bool_param(params, "hold_potential_enabled")

    if is_exit:
        next_potential = _compute_exit_potential(prev_potential, params, gamma, mode=exit_mode)
        pbrs_delta = gamma * next_potential - prev_potential
        reward_shaping = pbrs_delta
    else:
        if not hold_potential_enabled:
            next_potential = 0.0
            pbrs_delta = 0.0
            reward_shaping = 0.0
        else:
            next_potential = _compute_hold_potential(
                next_pnl,
                pnl_target,
                next_duration_ratio,
                risk_reward_ratio,
                params,
                base_factor,
            )
            pbrs_delta = gamma * next_potential - prev_potential
            reward_shaping = pbrs_delta

    if canonical_mode:
        entry_additive = 0.0
        exit_additive = 0.0
    else:
        cand_entry_add = _compute_entry_additive(entry_pnl, pnl_target, 0.0, params, base_factor)
        cand_exit_add = _compute_exit_additive(
            current_pnl, pnl_target, current_duration_ratio, params, base_factor
        )
        entry_additive = cand_entry_add if is_entry else 0.0
        exit_additive = cand_exit_add if is_exit else 0.0

    if not (
        np.isfinite(reward_shaping)
        and np.isfinite(next_potential)
        and np.isfinite(pbrs_delta)
        and np.isfinite(entry_additive)
        and np.isfinite(exit_additive)
    ):
        return 0.0, 0.0, 0.0, 0.0, 0.0

    return (
        float(reward_shaping),
        float(next_potential),
        float(pbrs_delta),
        float(entry_additive),
        float(exit_additive),
    )


def apply_potential_shaping(
    base_reward: float,
    current_pnl: float,
    pnl_target: float,
    current_duration_ratio: float,
    next_pnl: float,
    next_duration_ratio: float,
    params: RewardParams,
    *,
    base_factor: float,
    risk_reward_ratio: float,
    prev_potential: float,
    entry_pnl: float,
    is_exit: bool = False,
    is_entry: bool = False,
) -> tuple[float, float, float, float, float, float]:
    """Compute total shaped reward and its PBRS/additive components.

    Returns
    -------
    tuple[float, float, float, float, float, float]
        (reward, reward_shaping, next_potential, pbrs_delta, entry_additive, exit_additive)
    """

    reward_shaping, next_potential, pbrs_delta, entry_additive, exit_additive = (
        compute_pbrs_components(
            current_pnl,
            pnl_target,
            current_duration_ratio,
            next_pnl,
            next_duration_ratio,
            params,
            base_factor=base_factor,
            risk_reward_ratio=risk_reward_ratio,
            prev_potential=prev_potential,
            is_exit=is_exit,
            is_entry=is_entry,
            entry_pnl=entry_pnl,
        )
    )

    reward = float(base_reward) + reward_shaping + entry_additive + exit_additive
    if not np.isfinite(reward):
        return float(base_reward), 0.0, 0.0, 0.0, 0.0, 0.0

    return (
        float(reward),
        float(reward_shaping),
        float(next_potential),
        float(pbrs_delta),
        float(entry_additive),
        float(exit_additive),
    )


def _compute_pnl_duration_signal(
    kind: str,
    pnl: float,
    pnl_target: float,
    duration_ratio: float,
    params: RewardParams,
    scale_key: str,
    gain_key: str,
    transform_pnl_key: str,
    transform_dur_key: str,
    non_finite_key: str,
    *,
    base_factor: float,
    risk_reward_ratio: float | None = None,
) -> float:
    """Generic helper for (pnl, duration) bi-component transforms."""
    if not (np.isfinite(pnl) and np.isfinite(pnl_target) and np.isfinite(duration_ratio)):
        return _fail_safely(non_finite_key)
    if pnl_target <= 0.0:
        return _fail_safely(f"{kind}_invalid_pnl_target")

    pnl_ratio = float(pnl / pnl_target)
    duration_ratio = float(max(0.0, duration_ratio))

    ratio = _get_float_param(params, scale_key)
    scale = ratio * base_factor
    gain = _get_float_param(params, gain_key)
    transform_pnl = _get_str_param(params, transform_pnl_key)
    transform_duration = _get_str_param(params, transform_dur_key)

    duration_multiplier = 1.0
    if risk_reward_ratio is not None:
        duration_multiplier = _loss_duration_multiplier(pnl_ratio, risk_reward_ratio)
    if not np.isfinite(duration_multiplier) or duration_multiplier < 0.0:
        duration_multiplier = 1.0

    t_pnl = apply_transform(transform_pnl, gain * pnl_ratio)
    t_dur = apply_transform(transform_duration, gain * duration_ratio)
    pnl_sign = np.sign(pnl_ratio) if not np.isclose(pnl_ratio, 0.0) else 0.0
    value = scale * 0.5 * (t_pnl + pnl_sign * duration_multiplier * t_dur)
    if not np.isfinite(value):
        return _fail_safely(non_finite_key)
    return float(value)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthetic stress-test of the ReforceXY reward shaping logic."
    )
    parser.add_argument(
        "--skip_feature_analysis",
        action="store_true",
        help="Skip feature importance and model-based analysis for all scenarios.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20000,
        help="Number of synthetic state/action samples to generate (default: 20000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--skip_partial_dependence",
        action="store_true",
        help="Skip partial dependence computation to speed up analysis.",
    )
    parser.add_argument(
        "--rf_n_jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs for RandomForestRegressor (default: -1 for all CPUs).",
    )
    parser.add_argument(
        "--perm_n_jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs for permutation_importance (default: -1 for all CPUs).",
    )
    parser.add_argument(
        "--base_factor",
        type=float,
        default=None,
        help=f"Base reward scaling factor (default: {DEFAULT_MODEL_REWARD_PARAMETERS['base_factor']:g}).",
    )
    parser.add_argument(
        "--profit_aim",
        type=float,
        default=0.03,
        help="Target profit threshold (default: 0.03).",
    )
    parser.add_argument(
        "--risk_reward_ratio",
        type=float,
        default=RISK_REWARD_RATIO_DEFAULT,
        help=f"Risk reward ratio multiplier (default: {RISK_REWARD_RATIO_DEFAULT}).",
    )
    parser.add_argument(
        "--max_duration_ratio",
        type=float,
        default=2.5,
        help="Synthetic trade-duration bound multiplier; positions exit at the bound (minimum one candle).",
    )
    parser.add_argument(
        "--pnl_base_std",
        type=float,
        default=0.02,
        help="Base standard deviation for synthetic PnL generation (pre-scaling).",
    )
    parser.add_argument(
        "--pnl_duration_vol_scale",
        type=float,
        default=0.5,
        help="Scaling factor of additional PnL volatility proportional to trade duration ratio.",
    )
    parser.add_argument(
        "--trading_mode",
        type=str.lower,
        choices=list(TRADING_MODES),
        default=TRADING_MODES[0],
        help=("Trading mode to simulate (spot disables shorts). Default: spot."),
    )
    parser.add_argument(
        "--action_masking",
        dest="action_masking",
        action="store_true",
        default=True,
        help="Enable action masking simulation (default: enabled).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("reward_space_outputs"),
        help="Output directory for artifacts (default: reward_space_outputs).",
    )
    parser.add_argument(
        "--params",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override reward parameters, e.g. hold_penalty_ratio=0.5",
    )
    # Dynamically add CLI options for all tunables
    add_tunable_cli_args(parser)
    parser.add_argument(
        "--real_episodes",
        type=Path,
        default=None,
        help="Path to real episodes pickle for distribution shift analysis (optional).",
    )
    parser.add_argument(
        "--strict_diagnostics",
        action="store_true",
        help=(
            "Raise on extreme distribution moments instead of warning. Constant distributions "
            "retain N/A diagnostics in either mode."
        ),
    )
    parser.add_argument(
        "--strict_validation",
        dest="strict_validation",
        action="store_true",
        default=True,
        help="Enable strict parameter validation (raise on out-of-bounds or non-finite reward parameters). Default: enabled.",
    )
    parser.add_argument(
        "--unrealized_pnl",
        action="store_true",
        help=(
            "Simulate fee-aware unrealized PnL while a position is open. This transforms the "
            "retained synthetic price/PnL trajectory and affects unrealized extrema, base and "
            "PBRS rewards when enabled. Simulation-only; disabled by default."
        ),
    )
    return parser


def _verify_pbrs_episode(episode: pd.DataFrame, gamma: float) -> tuple[float, str | None]:
    """Verify one ordered episode; return (max |residual|, failure reason or None)."""
    n = len(episode)
    if not np.array_equal(episode["transition_index"], np.arange(n)):
        return 0.0, "Missing, repeated or unordered transitions"
    terminal = episode["terminated"].to_numpy()
    if not np.array_equal(terminal, np.arange(n) == n - 1):
        return 0.0, "Incomplete episode boundaries"
    prev = episode["prev_potential"].to_numpy(dtype=float)
    nxt = episode["next_potential"].to_numpy(dtype=float)
    shaping = episode["reward_shaping"].to_numpy(dtype=float)
    if not all(np.isfinite(x).all() for x in (prev, nxt, shaping)):
        return 0.0, "Non-finite transition evidence"
    if not np.allclose(nxt[:-1], prev[1:], atol=PBRS_INVARIANCE_TOL, rtol=0):
        return 0.0, "Potential discontinuity between transitions"
    if not np.allclose(shaping, gamma * nxt - prev, atol=PBRS_INVARIANCE_TOL, rtol=0):
        return 0.0, "Local shaping identity violated"
    residual = float(np.dot(gamma ** np.arange(n), shaping) + prev[0] - gamma**n * nxt[-1])
    if abs(residual) > PBRS_INVARIANCE_TOL or abs(nxt[-1]) > PBRS_INVARIANCE_TOL:
        return abs(residual), "Discounted boundary or terminal potential violated"
    return abs(residual), None


def verify_pbrs_trajectory(df: pd.DataFrame, gamma: float) -> dict[str, Any]:
    """Verify complete ordered episodes, local shaping and discounted telescoping.

    Evidence requires episode_id, zero-based contiguous transition_index,
    terminated, prev_potential, next_potential and reward_shaping. Verification
    concerns these observed trajectories, not a proof of policy invariance.
    """
    required = {
        "episode_id",
        "transition_index",
        "terminated",
        "prev_potential",
        "next_potential",
        "reward_shaping",
    }
    if not required.issubset(df.columns) or df.empty:
        return {"verified": False, "reason": "Insufficient ordered trajectory evidence"}
    if not np.isfinite(gamma) or not 0 <= gamma <= 1 or df["episode_id"].isna().any():
        return {"verified": False, "reason": "Invalid discount or episode identity"}
    max_residual = 0.0
    for _, episode in df.groupby("episode_id", sort=False):
        residual, reason = _verify_pbrs_episode(episode, gamma)
        if reason is not None:
            return {"verified": False, "reason": reason}
        max_residual = max(max_residual, residual)
    return {
        "verified": True,
        "reason": "Local identity, continuity and discounted terminal boundary verified",
        "max_discounted_residual": max_residual,
    }


_FEATURE_IMPORTANCE_CSV = "feature_importance.csv"
_MD_SEPARATOR = "---\n\n"


@dataclasses.dataclass
class _StatisticalReportOptions:
    """Optional tuning for write_complete_statistical_analysis."""

    adjust_method: str = ADJUST_METHODS[0]
    stats_seed: int | None = None
    strict_diagnostics: bool = False
    bootstrap_resamples: int = 10000
    skip_partial_dependence: bool = False
    skip_feature_analysis: bool = False
    rf_n_jobs: int = -1
    perm_n_jobs: int = -1


def _fmt_val(v: Any, ndigits: int = 6) -> str:
    """Format a scalar for Markdown tables (Decimal for integers, fixed float)."""
    try:
        if isinstance(v, numbers.Integral):
            return str(Decimal(int(v)))
        elif isinstance(v, numbers.Real):
            fv = float(v)
            if math.isnan(fv):
                return "NaN"
            return f"{fv:.{ndigits}f}"
        return str(v)
    except Exception:
        return str(v)


def _series_to_md(series: pd.Series, value_name: str = "value", ndigits: int = 6) -> str:
    """Render a Series as a two-column Markdown table."""
    lines = [f"| Metric | {value_name} |", "|--------|-----------|"]
    for k, v in series.items():
        lines.append(f"| {k} | {_fmt_val(v, ndigits)} |")
    return "\n".join(lines) + "\n\n"


def _df_to_md(df: pd.DataFrame, index_name: str = "index", ndigits: int = 6) -> str:
    """Render a DataFrame as a Markdown table with an index column."""
    if df.empty:
        return "_No data._\n\n"
    # Prepare header
    cols = list(df.columns)
    header = "| " + index_name + " | " + " | ".join(cols) + " |\n"
    sep = "|" + "-" * (len(index_name) + 2)
    for c in cols:
        sep += "|" + "-" * (len(str(c)) + 2)
    sep += "|\n"
    # Rows
    rows: list[str] = []
    for idx, row in df.iterrows():
        vals = [_fmt_val(row[c], ndigits) for c in cols]
        rows.append("| " + str(idx) + " | " + " | ".join(vals) + " |")
    return header + sep + "\n".join(rows) + "\n\n"


def _write_partial_dependence_placeholders(output_dir: Path) -> None:
    """Header-only partial dependence CSVs for stable outputs."""
    for feature in ["trade_duration", "idle_duration", "pnl"]:
        (output_dir / f"partial_dependence_{feature}.csv").write_text(
            f"{feature},partial_dependence\n", encoding="utf-8"
        )


def _run_feature_analysis(
    df: pd.DataFrame,
    output_dir: Path,
    seed: int,
    *,
    skip_feature_analysis: bool,
    skip_partial_dependence: bool,
    rf_n_jobs: int,
    perm_n_jobs: int,
) -> tuple[pd.DataFrame | None, dict[str, Any] | None, dict[str, pd.DataFrame], bool]:
    """Run feature analysis and write CSVs; return (importance, stats, deps, placeholders)."""
    if skip_feature_analysis or len(df) < 4:
        print("CLI: Skipping feature analysis; insufficient samples or flag set")
        # Feature importance is unavailable when analysis is skipped.
        # Create minimal partial dependence placeholders only if feature analysis was NOT explicitly skipped
        if not skip_feature_analysis and not skip_partial_dependence:
            _write_partial_dependence_placeholders(output_dir)
            return None, None, {}, True
        return None, None, {}, False
    try:
        importance_df, analysis_stats, partial_deps, _model = _perform_feature_analysis(
            df,
            seed,
            skip_partial_dependence=skip_partial_dependence,
            rf_n_jobs=rf_n_jobs if isinstance(rf_n_jobs, int) else 1,
            perm_n_jobs=perm_n_jobs if isinstance(perm_n_jobs, int) else 1,
        )
        # Save feature importance CSV
        importance_df.to_csv(output_dir / _FEATURE_IMPORTANCE_CSV, index=False)
        # Save partial dependence CSVs
        if not skip_partial_dependence:
            for feature, pd_df in partial_deps.items():
                pd_df.to_csv(output_dir / f"partial_dependence_{feature}.csv", index=False)
            return importance_df, analysis_stats, partial_deps, False
        # Create empty files to keep outputs stable
        _write_partial_dependence_placeholders(output_dir)
        return importance_df, analysis_stats, partial_deps, True
    except ImportError:
        print("CLI: Skipping feature analysis; scikit-learn unavailable")
        (output_dir / _FEATURE_IMPORTANCE_CSV).write_text(
            "feature,importance_mean,importance_std\n", encoding="utf-8"
        )
        _write_partial_dependence_placeholders(output_dir)
        return None, None, {}, True


def _compute_enhanced_statistics(
    df: pd.DataFrame,
    real_df: pd.DataFrame | None,
    *,
    seed: int,
    independent_observations: bool,
    adjust_method: str,
    stats_seed: int | None,
    strict_diagnostics: bool,
    bootstrap_resamples: int,
) -> tuple[
    dict[str, Any],
    dict[str, tuple[float, float, float]],
    dict[str, Any],
    dict[str, float] | None,
    str,
]:
    """Hypothesis tests, bootstrap CIs, diagnostics and distribution shift."""
    if isinstance(stats_seed, int):
        test_seed = stats_seed
    elif isinstance(seed, int):
        test_seed = seed
    else:
        test_seed = 42
    hypothesis_tests = (
        statistical_hypothesis_tests(
            df, independent_observations=True, adjust_method=adjust_method, seed=test_seed
        )
        if independent_observations
        else {}
    )
    metrics_for_ci = ["reward", "reward_idle", "reward_hold", "reward_exit", "pnl"]
    # Include PBRS-related metrics when present
    metrics_for_ci.extend(
        col
        for col in ["reward_shaping", "reward_entry_additive", "reward_exit_additive"]
        if col in df.columns
    )
    bootstrap_ci = (
        bootstrap_confidence_intervals(
            df,
            metrics_for_ci,
            independent_observations=True,
            n_bootstrap=int(bootstrap_resamples),
            seed=test_seed,
        )
        if independent_observations
        else {}
    )
    dist_diagnostics = distribution_diagnostics(
        df,
        seed=test_seed,
        strict_diagnostics=strict_diagnostics,
        independent_observations=independent_observations,
    )
    distribution_shift = (
        compute_distribution_shift_metrics(
            df, real_df, independent_observations=independent_observations
        )
        if real_df is not None
        else None
    )
    distribution_shift_unavailable = (
        "no real episodes provided" if real_df is None else "no comparable finite observations"
    )
    if (
        real_df is not None
        and not distribution_shift
        and any(
            np.isfinite(df[feature].to_numpy(dtype=float, na_value=np.nan)).any()
            and np.isfinite(real_df[feature].to_numpy(dtype=float, na_value=np.nan)).any()
            for feature in _DISTRIBUTION_SHIFT_FEATURES
        )
    ):
        distribution_shift_unavailable = (
            "insufficient finite observations; "
            f"at least {_MIN_DISTRIBUTION_SHIFT_OBSERVATIONS} per dataset and feature required"
        )
    return (
        hypothesis_tests,
        bootstrap_ci,
        dist_diagnostics,
        distribution_shift,
        distribution_shift_unavailable,
    )


@dataclasses.dataclass
class _ReportContext:
    """Computed inputs shared by the report section writers."""

    df: pd.DataFrame
    seed: int
    profit_aim: float
    risk_reward_ratio: float
    real_df: pd.DataFrame | None
    independent_observations: bool
    adjust_method: str
    stats_seed: int | None
    strict_diagnostics: bool
    bootstrap_resamples: int
    skip_partial_dependence: bool
    skip_feature_analysis: bool
    rf_n_jobs: int
    perm_n_jobs: int
    reward_params: RewardParams
    classification_metadata_available: bool
    classification_metadata_valid: bool
    raw_exit_potential_mode: Any
    max_trade_duration_candles: int
    summary_stats: dict[str, Any]
    relationship_stats: dict[str, Any]
    representativity_stats: dict[str, Any]
    importance_df: pd.DataFrame | None
    analysis_stats: dict[str, Any] | None
    partial_deps: dict[str, pd.DataFrame]
    partial_dependence_placeholders: bool
    computed_partial_dependence: bool
    hypothesis_tests: dict[str, Any]
    bootstrap_ci: dict[str, tuple[float, float, float]]
    dist_diagnostics: dict[str, Any]
    distribution_shift: dict[str, float] | None
    distribution_shift_unavailable: str
    invariance_status: str | None = None


def _write_report_header(f: Any, ctx: _ReportContext) -> None:
    """Report title and run-configuration table."""
    f.write("# Reward Space Analysis Report\n\n")
    f.write("### Run Configuration\n\n")
    f.write("| Key | Value |\n")
    f.write("|-----|-------|\n")
    f.write(f"| Generated | {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')} |\n")
    f.write(f"| Total Samples | {len(ctx.df):,} |\n")
    f.write(f"| Random Seed | {ctx.seed} |\n")
    _write_run_configuration(f, ctx)
    overrides_pairs = _render_override_pairs(ctx.reward_params)
    if overrides_pairs:
        f.write(f"| Overrides | {', '.join(sorted(overrides_pairs))} |\n")
    else:
        f.write("| Overrides | (none) |\n")
    f.write("\n")
    f.write(_MD_SEPARATOR)


def _write_run_configuration(f: Any, ctx: _ReportContext) -> None:
    """PBRS and tuning rows of the run-configuration table."""
    # Blank separator to visually group core simulation vs PBRS parameters
    f.write("|  |  |\n")
    # Core PBRS parameters exposed in run configuration if present
    exit_mode = (
        _get_str_param(ctx.reward_params, "exit_potential_mode")
        if "exit_potential_mode" in ctx.reward_params
        else "unknown"
    )
    potential_gamma: float | str = (
        _get_potential_gamma(ctx.reward_params)
        if "potential_gamma" in ctx.reward_params
        else "unknown"
    )
    f.write(f"| exit_potential_mode | {exit_mode} |\n")
    f.write(f"| potential_gamma | {potential_gamma} |\n")
    # Additional configuration details
    f.write(f"| max_trade_duration_candles | {Decimal(ctx.max_trade_duration_candles)} |\n")
    max_idle_duration_candles = get_max_idle_duration_candles(
        ctx.reward_params, max_trade_duration_candles=ctx.max_trade_duration_candles
    )
    f.write(f"| max_idle_duration_candles | {Decimal(max_idle_duration_candles)} |\n")
    f.write(f"| strict_diagnostics | {ctx.strict_diagnostics} |\n")
    f.write(f"| skip_feature_analysis | {ctx.skip_feature_analysis} |\n")
    f.write(f"| skip_partial_dependence | {ctx.skip_partial_dependence} |\n")
    f.write(f"| rf_n_jobs | {ctx.rf_n_jobs} |\n")
    f.write(f"| perm_n_jobs | {ctx.perm_n_jobs} |\n")
    if ctx.independent_observations:
        f.write(f"| bootstrap_resamples | {ctx.bootstrap_resamples} |\n")
        f.write(f"| pvalue_adjust_method | {ctx.adjust_method} |\n")
    f.write("|  |  |\n")


def _render_override_pairs(reward_params: RewardParams) -> list[str]:
    """`key=value` pairs for tunables differing from defaults."""
    overrides_pairs: list[str] = []
    if not reward_params:
        return overrides_pairs
    for k, default_v in DEFAULT_MODEL_REWARD_PARAMETERS.items():
        if k in ("exit_potential_mode", "potential_gamma"):
            continue  # already printed explicitly
        try:
            if k in reward_params and reward_params[k] != default_v:
                value = reward_params[k]
                rendered = (
                    str(Decimal(int(value)))
                    if isinstance(value, numbers.Integral) and not isinstance(value, bool)
                    else str(value)
                )
                overrides_pairs.append(f"{k}={rendered}")
        except Exception:
            continue
    return overrides_pairs


def _write_global_statistics(f: Any, ctx: _ReportContext) -> None:
    """Section 1: global statistics, by action, activation rates, ranges."""
    summary_stats = ctx.summary_stats
    f.write("## 1. Global Statistics\n\n")
    f.write("### 1.1 Reward Distribution\n\n")
    f.write(_series_to_md(summary_stats["global_stats"], value_name="reward", ndigits=6))
    f.write("### 1.2 Reward Statistics by Action\n\n")
    action_df = summary_stats["action_summary"].copy()
    # Cast index to int for cleaner display (0,1,2,3,4)
    action_df.index = action_df.index.astype(int)
    if action_df.index.name is None:
        action_df.index.name = "action"
    f.write(_df_to_md(action_df, index_name=action_df.index.name, ndigits=6))
    f.write("### 1.3 Component Activation Rates\n\n")
    f.write("Percentage of samples where each reward component is non-zero:\n\n")
    comp_share = summary_stats["component_share"].copy()
    formatted_rows: list[str] = [
        "| Component | Activation Rate |",
        "|-----------|----------------|",
    ]
    # Enforce deterministic logical ordering of components if present
    preferred_order = [
        "reward_invalid",
        "reward_idle",
        "reward_hold",
        "reward_exit",
        "reward_shaping",
        "reward_entry_additive",
        "reward_exit_additive",
    ]
    for comp in preferred_order:
        if comp in comp_share.index:
            formatted_rows.append(f"| {comp} | {comp_share.loc[comp]:.1%} |")
    f.write("\n".join(formatted_rows) + "\n\n")
    f.write("### 1.4 Component Value Ranges\n\n")
    bounds_df = summary_stats["component_bounds"].copy()
    if bounds_df.index.name is None:
        bounds_df.index.name = "component"
    f.write(_df_to_md(bounds_df, index_name=bounds_df.index.name, ndigits=6))


def _write_representativity(f: Any, ctx: _ReportContext) -> None:
    """Section 2: sample representativity."""
    representativity_stats = ctx.representativity_stats
    f.write(_MD_SEPARATOR)
    f.write("## 2. Sample Representativity\n\n")
    f.write("This section evaluates whether the synthetic samples adequately represent ")
    f.write("the full reward space across different market scenarios.\n\n")
    f.write("### 2.1 Position Distribution\n\n")
    f.write(_series_to_md(representativity_stats["pos_counts"], value_name="count", ndigits=0))
    f.write("### 2.2 Action Distribution\n\n")
    f.write(_series_to_md(representativity_stats["act_counts"], value_name="count", ndigits=0))
    f.write("### 2.3 Critical Regime Coverage\n\n")
    f.write("| Regime | Coverage |\n")
    f.write("|--------|----------|\n")
    f.write(f"| PnL > target | {representativity_stats['pnl_above_target']:.1%} |\n")
    f.write(f"| PnL near target (±20%) | {representativity_stats['pnl_near_target']:.1%} |\n")
    f.write(
        f"| Duration overage (>1.0) | {representativity_stats['duration_overage_share']:.1%} |\n"
    )
    f.write(f"| Extreme PnL (\\|pnl\\|≥0.14) | {representativity_stats['pnl_extreme']:.1%} |\n")
    f.write("\n")
    f.write("### 2.4 Component Activation Rates\n\n")
    f.write("| Component | Activation Rate |\n")
    f.write("|-----------|----------------|\n")
    f.write(f"| Idle penalty | {representativity_stats['idle_activated']:.1%} |\n")
    f.write(f"| Hold penalty | {representativity_stats['hold_activated']:.1%} |\n")
    f.write(f"| Exit reward | {representativity_stats['exit_activated']:.1%} |\n")
    f.write("\n")


def _write_component_analysis(f: Any, ctx: _ReportContext) -> None:
    """Section 3: reward component relationships and PBRS analysis."""
    _write_relationship_stats(f, ctx)

    _write_pbrs_analysis(f, ctx)


def _write_relationship_stats(f: Any, ctx: _ReportContext) -> None:
    """Sections 3.1-3.4: component relationships and correlation matrix."""
    relationship_stats = ctx.relationship_stats

    # Section 3: Reward Component Relationships
    f.write(_MD_SEPARATOR)
    f.write("## 3. Reward Component Analysis\n\n")
    f.write("Analysis of how reward components behave under different conditions.\n\n")

    f.write("### 3.1 Idle Penalty vs Duration\n\n")
    if relationship_stats["idle_stats"].empty:
        f.write("_No idle samples present._\n\n")
    else:
        idle_df = relationship_stats["idle_stats"].copy()
        if idle_df.index.name is None:
            idle_df.index.name = "bin"
        f.write(_df_to_md(idle_df, index_name=idle_df.index.name, ndigits=6))

    f.write("### 3.2 Hold Penalty vs Trade Duration\n\n")
    if relationship_stats["hold_stats"].empty:
        f.write("_No hold samples present._\n\n")
    else:
        hold_df = relationship_stats["hold_stats"].copy()
        if hold_df.index.name is None:
            hold_df.index.name = "bin"
        f.write(_df_to_md(hold_df, index_name=hold_df.index.name, ndigits=6))

    f.write("### 3.3 Exit Reward vs PnL\n\n")
    if relationship_stats["exit_stats"].empty:
        f.write("_No exit samples present._\n\n")
    else:
        exit_df = relationship_stats["exit_stats"].copy()
        if exit_df.index.name is None:
            exit_df.index.name = "bin"
        f.write(_df_to_md(exit_df, index_name=exit_df.index.name, ndigits=6))

    f.write("### 3.4 Correlation Matrix\n\n")
    f.write("Pearson correlation coefficients between key metrics:\n\n")
    corr_df = relationship_stats["correlation"].copy()
    if corr_df.index.name is None:
        corr_df.index.name = "feature"
    f.write(_df_to_md(corr_df, index_name=corr_df.index.name, ndigits=4))
    _dropped = relationship_stats.get("correlation_dropped") or []
    if _dropped:
        dropped_strs: list[str] = [str(x) for x in _dropped]
        f.write("\n_Constant features removed: " + ", ".join(dropped_strs) + "._\n\n")


def _write_pbrs_analysis(f: Any, ctx: _ReportContext) -> None:
    """Section 3.5: PBRS activation, statistics, metrics and invariance."""
    df = ctx.df

    # Section 3.5: PBRS Analysis
    f.write("### 3.5 PBRS (Potential-Based Reward Shaping) Analysis\n\n")

    # Check if PBRS components are present in the data
    pbrs_components = [
        "reward_shaping",
        "reward_entry_additive",
        "reward_exit_additive",
    ]
    pbrs_present = all(col in df.columns for col in pbrs_components)
    ctx.invariance_status = None

    if pbrs_present:
        # PBRS activation rates
        pbrs_activation = {}
        for comp in pbrs_components:
            pbrs_activation[comp.replace("reward_", "")] = (df[comp] != 0).mean()

        f.write("**PBRS Component Activation Rates:**\n\n")
        f.write("| Component | Activation Rate | Description |\n")
        f.write("|-----------|-----------------|-------------|\n")
        f.write(
            f"| Shaping (Φ) | {pbrs_activation['shaping']:.1%} | Potential-based reward shaping |\n"
        )
        f.write(
            f"| Entry Additive | {pbrs_activation['entry_additive']:.1%} | Non-PBRS entry reward |\n"
        )
        f.write(
            f"| Exit Additive | {pbrs_activation['exit_additive']:.1%} | Non-PBRS exit reward |\n"
        )
        f.write("\n")

        # PBRS statistics
        f.write("**PBRS Component Statistics:**\n\n")
        pbrs_stats = df[pbrs_components].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
        pbrs_stats_df = pbrs_stats.round(6).T  # Transpose to make it DataFrame-compatible
        pbrs_stats_df.index.name = "component"
        f.write(_df_to_md(pbrs_stats_df, index_name="component", ndigits=6))
        _write_pbrs_metrics(f, df)

        total_shaping = df["reward_shaping"].sum()
        entry_add_total = df.get("reward_entry_additive", pd.Series([0])).sum()
        exit_add_total = df.get("reward_exit_additive", pd.Series([0])).sum()
        assessment = _assess_pbrs_invariance(ctx)
        ctx.invariance_status = assessment.status

        # Summarize PBRS invariance
        _write_pbrs_invariance_summary(
            f, ctx, assessment, total_shaping, entry_add_total, exit_add_total
        )
    else:
        f.write("_PBRS components not present in this analysis._\n\n")


def _write_pbrs_invariance_summary(
    f: Any,
    ctx: _ReportContext,
    assessment: _PbrsInvarianceAssessment,
    total_shaping: float,
    entry_add_total: float,
    exit_add_total: float,
) -> None:
    """PBRS invariance summary table."""
    f.write("**PBRS Invariance Summary:**\n\n")
    f.write("| Field | Value |\n")
    f.write("|-------|-------|\n")
    f.write(f"| Invariance Status | {assessment.status} |\n")
    f.write(f"| Analysis Note | {assessment.note} |\n")
    f.write(
        f"| Exit Potential Mode | {assessment.exit_potential_mode if assessment.exit_potential_mode is not None else 'unknown'} |\n"
    )
    f.write(
        f"| Entry Additive Enabled | {bool(assessment.entry_additive_enabled_raw) if assessment.entry_additive_enabled_raw is not None else 'unknown'} |\n"
    )
    f.write(
        f"| Exit Additive Enabled | {bool(assessment.exit_additive_enabled_raw) if assessment.exit_additive_enabled_raw is not None else 'unknown'} |\n"
    )
    f.write(
        f"| Entry Additive Effective | {bool(assessment.entry_additive_effective) if ctx.classification_metadata_valid else 'unknown'} |\n"
    )
    f.write(
        f"| Exit Additive Effective | {bool(assessment.exit_additive_effective) if ctx.classification_metadata_valid else 'unknown'} |\n"
    )
    f.write(f"| Σ Shaping Reward | {total_shaping:.6f} |\n")
    f.write(f"| Abs Σ Shaping Reward | {abs(total_shaping):.6e} |\n")
    f.write(f"| Σ Entry Additive | {entry_add_total:.6f} |\n")
    f.write(f"| Σ Exit Additive | {exit_add_total:.6f} |\n\n")


def _write_pbrs_metrics(f: Any, df: pd.DataFrame) -> None:
    """PBRS tracing metrics table (when tracing columns are present)."""

    # PBRS metrics
    pbrs_tracing_cols = ["reward_base", "reward_pbrs_delta", "reward_invariance_correction"]
    if all(col in df.columns for col in pbrs_tracing_cols):
        f.write("**PBRS Metrics:**\n\n")
        f.write("Internal decomposition of reward shaping for diagnostic analysis:\n\n")

        # Calculate key metrics
        mean_base = df["reward_base"].mean()
        std_base = df["reward_base"].std()
        mean_pbrs = df["reward_pbrs_delta"].mean()
        std_pbrs = df["reward_pbrs_delta"].std()
        mean_inv_corr = df["reward_invariance_correction"].mean()
        std_inv_corr = df["reward_invariance_correction"].std()
        max_inv_corr = df["reward_invariance_correction"].abs().max()

        # Calculate ratio of |pbrs_delta| / |base_reward| (only where base_reward != 0)
        base_nonzero = df[df["reward_base"].abs() > 1e-10]
        if len(base_nonzero) > 0:
            pbrs_to_base_ratio = (
                base_nonzero["reward_pbrs_delta"].abs() / base_nonzero["reward_base"].abs()
            ).mean()
        else:
            pbrs_to_base_ratio = 0.0

        f.write("| Metric | Value | Description |\n")
        f.write("|--------|-------|-------------|\n")
        f.write(f"| Mean Base Reward | {mean_base:.6f} | Average reward before PBRS |\n")
        f.write(f"| Std Base Reward | {std_base:.6f} | Variability of base reward |\n")
        f.write(f"| Mean PBRS Delta | {mean_pbrs:.6f} | Average γ·Φ(s') - Φ(s) |\n")
        f.write(f"| Std PBRS Delta | {std_pbrs:.6f} | Variability of PBRS delta |\n")
        f.write(
            f"| Mean Invariance Correction | {mean_inv_corr:.6f} | Average reward_shaping - pbrs_delta |\n"
        )
        f.write(f"| Std Invariance Correction | {std_inv_corr:.6f} | Variability of correction |\n")
        f.write(
            f"| Max \\|Invariance Correction\\| | {max_inv_corr:.6e} | Peak deviation from pure PBRS |\n"
        )
        f.write(
            f"| Mean \\|PBRS\\| / \\|Base\\| Ratio | {pbrs_to_base_ratio:.4f} | Shaping magnitude vs base reward |\n"
        )
        f.write("\n")


@dataclasses.dataclass
class _PbrsInvarianceAssessment:
    """PBRS invariance classification for the invariance summary table."""

    status: str
    note: str
    exit_potential_mode: str | None
    entry_additive_enabled_raw: bool | None
    exit_additive_enabled_raw: bool | None
    entry_additive_effective: bool
    exit_additive_effective: bool


@dataclasses.dataclass
class _PbrsConfiguration:
    """Resolved PBRS configuration evidence."""

    exit_potential_mode: str | None
    entry_additive_enabled_raw: bool | None
    exit_additive_enabled_raw: bool | None
    entry_additive_effective: bool
    exit_additive_effective: bool
    additives_suppressed: bool


def _read_pbrs_configuration(ctx: _ReportContext) -> _PbrsConfiguration:
    """Resolve raw and effective additive enablement from reward parameters."""
    reward_params = ctx.reward_params
    classification_metadata_available = ctx.classification_metadata_available
    classification_metadata_valid = ctx.classification_metadata_valid
    raw_exit_potential_mode = ctx.raw_exit_potential_mode
    if not classification_metadata_available:
        return _PbrsConfiguration(None, None, None, False, False, False)
    exit_potential_mode = (
        raw_exit_potential_mode
        if isinstance(raw_exit_potential_mode, str)
        else repr(raw_exit_potential_mode)
    )
    entry_additive_enabled_raw = _get_bool_param(reward_params, "entry_additive_enabled", False)
    exit_additive_enabled_raw = _get_bool_param(reward_params, "exit_additive_enabled", False)
    if not classification_metadata_valid:
        return _PbrsConfiguration(
            exit_potential_mode,
            entry_additive_enabled_raw,
            exit_additive_enabled_raw,
            False,
            False,
            False,
        )
    entry_additive_effective, exit_additive_effective, additives_suppressed = (
        _resolve_additive_enablement(
            exit_potential_mode, entry_additive_enabled_raw, exit_additive_enabled_raw
        )
    )
    return _PbrsConfiguration(
        exit_potential_mode,
        entry_additive_enabled_raw,
        exit_additive_enabled_raw,
        entry_additive_effective,
        exit_additive_effective,
        additives_suppressed,
    )


def _check_observed_additive_issues(df: pd.DataFrame) -> list[str]:
    """Issues when observed additive columns are missing or non-zero."""
    observed_additive_issues = []
    for column in ("reward_entry_additive", "reward_exit_additive"):
        if column not in df.columns:
            observed_additive_issues.append(f"{column} is missing")
            continue
        observed = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(observed).all():
            observed_additive_issues.append(f"{column} contains non-finite values")
        elif not np.allclose(observed, 0.0, atol=PBRS_INVARIANCE_TOL, rtol=0):
            observed_additive_issues.append(f"{column} contains non-zero values")
    return observed_additive_issues


def _assess_pbrs_invariance(ctx: _ReportContext) -> _PbrsInvarianceAssessment:
    """Classify PBRS invariance evidence without writing the report."""
    df = ctx.df
    reward_params = ctx.reward_params
    classification_metadata_available = ctx.classification_metadata_available
    classification_metadata_valid = ctx.classification_metadata_valid
    raw_exit_potential_mode = ctx.raw_exit_potential_mode
    config = _read_pbrs_configuration(ctx)
    if classification_metadata_available:
        evidence = verify_pbrs_trajectory(df, _get_potential_gamma(reward_params))
    else:
        evidence = {
            "verified": False,
            "reason": "Trajectory verification skipped without reward configuration evidence",
        }
    canonical_configuration = classification_metadata_valid and (
        config.exit_potential_mode in ("canonical", "non_canonical")
        and not (config.entry_additive_effective or config.exit_additive_effective)
    )
    observed_additive_issues = _check_observed_additive_issues(df)
    canonical_observations = not observed_additive_issues
    status = _pbrs_invariance_status(
        classification_metadata_available,
        classification_metadata_valid,
        canonical_configuration,
        evidence,
        canonical_observations,
    )
    invariance_note = _pbrs_invariance_note(
        classification_metadata_available,
        classification_metadata_valid,
        canonical_configuration,
        raw_exit_potential_mode,
        config,
        observed_additive_issues,
        evidence,
    )
    return _PbrsInvarianceAssessment(
        status=status,
        note=invariance_note,
        exit_potential_mode=config.exit_potential_mode,
        entry_additive_enabled_raw=config.entry_additive_enabled_raw,
        exit_additive_enabled_raw=config.exit_additive_enabled_raw,
        entry_additive_effective=config.entry_additive_effective,
        exit_additive_effective=config.exit_additive_effective,
    )


def _pbrs_invariance_status(
    classification_metadata_available: bool,
    classification_metadata_valid: bool,
    canonical_configuration: bool,
    evidence: dict[str, Any],
    canonical_observations: bool,
) -> str:
    """Status label for PBRS invariance evidence."""
    if not classification_metadata_available or not classification_metadata_valid:
        return "Not verified"
    if not canonical_configuration:
        return "Non-canonical: not verified"
    if evidence["verified"] and canonical_observations:
        return "Canonical: observed PBRS verified"
    return "Not verified"


def _pbrs_invariance_note(
    classification_metadata_available: bool,
    classification_metadata_valid: bool,
    canonical_configuration: bool,
    raw_exit_potential_mode: Any,
    config: _PbrsConfiguration,
    observed_additive_issues: list[str],
    evidence: dict[str, Any],
) -> str:
    """Explanation note for PBRS invariance status."""
    invariance_note = evidence["reason"] + ". Raw shaping sums do not certify invariance."
    if not classification_metadata_available:
        invariance_note += " Reward configuration evidence is missing or incomplete."
    elif not classification_metadata_valid:
        invariance_note += (
            " Reward configuration evidence is invalid: "
            f"invalid exit_potential_mode={raw_exit_potential_mode!r}."
        )
    elif not canonical_configuration:
        reasons = []
        if config.exit_potential_mode not in ("canonical", "non_canonical"):
            reasons.append(f"exit_potential_mode='{config.exit_potential_mode}'")
        if config.entry_additive_effective or config.exit_additive_effective:
            additive_types = []
            if config.entry_additive_effective:
                additive_types.append("entry")
            if config.exit_additive_effective:
                additive_types.append("exit")
            reasons.append(f"additives={additive_types}")
        invariance_note += f" Modified for flexibility: {', '.join(reasons)}"
    elif observed_additive_issues:
        invariance_note += (
            " Observed additive components invalid: " + "; ".join(observed_additive_issues) + "."
        )
    elif config.additives_suppressed:
        invariance_note += " Additives are suppressed in canonical mode."
    return invariance_note


def _write_feature_importance(f: Any, ctx: _ReportContext) -> None:
    """Section 4: feature importance analysis."""
    df = ctx.df
    skip_feature_analysis = ctx.skip_feature_analysis
    skip_partial_dependence = ctx.skip_partial_dependence
    importance_df = ctx.importance_df
    analysis_stats = ctx.analysis_stats
    computed_partial_dependence = ctx.computed_partial_dependence

    # Section 4: Feature Importance Analysis
    f.write(_MD_SEPARATOR)
    f.write("## 4. Feature Importance\n\n")
    if skip_feature_analysis or len(df) < 4:
        _write_skipped_feature_importance(
            f, skip_feature_analysis, len(df), skip_partial_dependence
        )
    elif importance_df is None or analysis_stats is None:
        f.write(
            "_Feature analysis unavailable (scikit-learn not installed); placeholder artifacts generated._\n\n"
        )
    else:
        _write_feature_importance_results(
            f, importance_df, analysis_stats, computed_partial_dependence, skip_partial_dependence
        )


def _write_skipped_feature_importance(
    f: Any, skip_feature_analysis: bool, n_samples: int, skip_partial_dependence: bool
) -> None:
    """Skipped feature-importance section."""
    reason = []
    if skip_feature_analysis:
        reason.append("flag --skip_feature_analysis set")
    if n_samples < 4:
        reason.append("insufficient samples <4")
    f.write("Feature Importance - (skipped)\n\n")
    if skip_partial_dependence:
        f.write(
            "_Note: --skip_partial_dependence is redundant when feature analysis is skipped._\n\n"
        )


def _write_feature_importance_results(
    f: Any,
    importance_df: pd.DataFrame,
    analysis_stats: dict[str, Any],
    computed_partial_dependence: bool,
    skip_partial_dependence: bool,
) -> None:
    """Top-10 feature importance table and export notes."""
    f.write(
        "Random Forest within-trajectory descriptive analysis, not independent generalization evidence.\n\n"
    )
    f.write("**Model:** Random Forest Regressor (400 trees)  \n")
    f.write(f"**R² Score:** {analysis_stats['r2_score']:.4f}\n\n")
    f.write("### 4.1 Top 10 Features by Importance\n\n")
    top_imp = importance_df.head(10).copy().reset_index(drop=True)
    # Render as markdown without index column
    header = "| feature | importance_mean | importance_std |\n"
    sep = "|---------|------------------|----------------|\n"
    rows: list[str] = []
    for _, r in top_imp.iterrows():
        rows.append(
            f"| {r['feature']} | {_fmt_val(r['importance_mean'], 6)} | {_fmt_val(r['importance_std'], 6)} |"
        )
    f.write(header + sep + "\n".join(rows) + "\n\n")
    f.write("**Exported Data:**\n")
    f.write("- Full feature importance: `feature_importance.csv`\n")
    if computed_partial_dependence:
        f.write("- Computed partial dependence curves: `partial_dependence_*.csv`\n\n")
    elif skip_partial_dependence:
        f.write("- Partial dependence: header-only placeholders (--skip_partial_dependence)\n\n")
    else:
        f.write("- Partial dependence: no computed curves available\n\n")


def _write_statistical_analysis(f: Any, ctx: _ReportContext) -> None:
    """Section 5: hypothesis tests, CIs, diagnostics, distribution shift."""
    independent_observations = ctx.independent_observations
    distribution_shift = ctx.distribution_shift

    # Section 5: Statistical Analysis
    if ctx.hypothesis_tests or ctx.bootstrap_ci or ctx.dist_diagnostics or distribution_shift:
        f.write(_MD_SEPARATOR)
        f.write("## 5. Statistical Analysis\n\n")
        if not independent_observations:
            f.write(
                "Descriptive trajectory analysis: inferential tests, p-values and confidence intervals are suppressed because independent observations were not declared.\n\n"
            )

        _write_hypothesis_tests(f, ctx)

        _write_bootstrap_ci(f, ctx)

        _write_distribution_diagnostics_section(f, ctx)

        _write_distribution_shift(f, ctx)


def _write_hypothesis_tests(f: Any, ctx: _ReportContext) -> None:
    """Section 5.1: hypothesis tests."""
    hypothesis_tests = ctx.hypothesis_tests

    if hypothesis_tests:
        f.write("### 5.1 Hypothesis Tests\n\n")
        for name, result in hypothesis_tests.items():
            f.write(f"#### {name.replace('_', ' ').title()}\n\n")
            if not result["applicable"]:
                f.write("N/A (undefined test statistic); excluded from the correction family.\n\n")
                continue
            f.write("| Metric | Value |\n|--------|-------|\n")
            for key, value in result.items():
                f.write(f"| {key} | {_fmt_val(value)} |\n")
            f.write("\n")


def _write_bootstrap_ci(f: Any, ctx: _ReportContext) -> None:
    """Section 5.2: bootstrap confidence intervals."""
    bootstrap_ci = ctx.bootstrap_ci
    bootstrap_resamples = ctx.bootstrap_resamples

    # Bootstrap CI
    if bootstrap_ci:
        f.write("### 5.2 Confidence Intervals\n\n")
        f.write(
            f"Bootstrap confidence intervals (95%, {bootstrap_resamples:,} resamples) for key metrics:\n\n"
        )
        f.write("| Metric | Mean | 95% CI Lower | 95% CI Upper | Width |\n")
        f.write("|--------|------|--------------|--------------|-------|\n")
        for metric, (mean, ci_low, ci_high) in bootstrap_ci.items():
            width = ci_high - ci_low
            f.write(f"| {metric} | {mean:.6f} | {ci_low:.6f} | {ci_high:.6f} | {width:.6f} |\n")
        f.write("\n")


def _write_distribution_diagnostics_section(f: Any, ctx: _ReportContext) -> None:
    """Section 5.3: distribution diagnostics."""
    dist_diagnostics = ctx.dist_diagnostics

    # Distribution diagnostics
    if dist_diagnostics:
        f.write("### 5.3 Distribution Diagnostics\n\n")
        f.write(
            "Moments and descriptive Q-Q fit; normality tests require independent observations.\n\n"
        )
        for col in ["reward", "pnl", "trade_duration", "idle_duration"]:
            _write_distribution_diagnostic_column(f, col, dist_diagnostics)


def _write_distribution_shift(f: Any, ctx: _ReportContext) -> None:
    """Section 5.4: distribution shift comparison with real data."""
    distribution_shift = ctx.distribution_shift
    distribution_shift_unavailable = ctx.distribution_shift_unavailable
    independent_observations = ctx.independent_observations

    # Distribution shift (if real data provided)
    if distribution_shift:
        f.write("### 5.4 Distribution Shift Analysis\n\n")
        f.write("Comparison between synthetic and real data distributions:\n\n")
        f.write("| Feature | KL Div | JS Dist | Wasserstein | KS Stat | KS p-value |\n")
        f.write("|---------|--------|---------|-------------|---------|------------|\n")

        for feature in _DISTRIBUTION_SHIFT_FEATURES:
            kl = distribution_shift.get(f"{feature}_kl_divergence", np.nan)
            js = distribution_shift.get(f"{feature}_js_distance", np.nan)
            ws = distribution_shift.get(f"{feature}_wasserstein", np.nan)
            ks_stat = distribution_shift.get(f"{feature}_ks_statistic", np.nan)
            ks_p = distribution_shift.get(f"{feature}_ks_pvalue")
            ks_p_text = "N/A" if ks_p is None else f"{ks_p:.4g}"

            f.write(
                f"| {feature} | {kl:.4f} | {js:.4f} | {ws:.4f} | {ks_stat:.4f} | {ks_p_text} |\n"
            )
        f.write("\n")
        f.write("**Interpretation Guide:**\n\n")
        f.write("| Metric | Threshold | Meaning |\n")
        f.write("|--------|-----------|--------|\n")
        f.write("| KL Divergence | < 0.3 | ✅ Yes: Good representativeness |\n")
        f.write("| JS Distance | < 0.2 | ✅ Yes: Similar distributions |\n")
        if independent_observations:
            f.write(
                "| KS p-value | > 0.05 | Does not reject equality; not proof of equivalence |\n\n"
            )
    else:
        # Placeholder keeps numbering stable and explicit
        f.write("### 5.4 Distribution Shift Analysis\n\n")
        f.write(f"_Not performed ({distribution_shift_unavailable})._\n\n")


def _write_distribution_diagnostic_column(
    f: Any, col: str, dist_diagnostics: dict[str, Any]
) -> None:
    """One column's distribution diagnostic table."""
    if f"{col}_mean" not in dist_diagnostics:
        return
    f.write(f"#### {col.replace('_', ' ').title()}\n\n")
    f.write("| Metric | Value |\n")
    f.write("|--------|-------|\n")
    f.write(f"| Mean | {dist_diagnostics[f'{col}_mean']:.4f} |\n")
    f.write(f"| Std Dev | {dist_diagnostics[f'{col}_std']:.4f} |\n")
    for label, suffix in (("Skewness", "skewness"), ("Kurtosis", "kurtosis")):
        value = dist_diagnostics[f"{col}_{suffix}"]
        rendered = "N/A (constant distribution)" if value is None else f"{value:.4f}"
        f.write(f"| {label} | {rendered} |\n")
    if dist_diagnostics.get(f"{col}_constant", False):
        f.write("| Normality Tests | N/A (constant distribution) |\n")
        f.write("| Q-Q Plot R² | N/A (constant distribution) |\n")
    if f"{col}_shapiro_pval" in dist_diagnostics:
        is_normal = "✅ Yes" if dist_diagnostics[f"{col}_is_normal_shapiro"] else "❌ No"
        f.write(
            f"| Normal? (Shapiro-Wilk) | {is_normal} (p={dist_diagnostics[f'{col}_shapiro_pval']:.4e}) |\n"
        )
    if f"{col}_anderson_stat" in dist_diagnostics:
        f.write(f"| Anderson-Darling stat | {dist_diagnostics[f'{col}_anderson_stat']:.4f} |\n")
        f.write(
            f"| Anderson 5% critical | {dist_diagnostics[f'{col}_anderson_critical_5pct']:.4f} |\n"
        )
        is_normal_anderson = (
            "✅ Yes" if dist_diagnostics.get(f"{col}_is_normal_anderson", False) else "❌ No"
        )
        f.write(f"| Normal? (Anderson-Darling) | {is_normal_anderson} |\n")
    if f"{col}_qq_r_squared" in dist_diagnostics:
        f.write(f"| Q-Q Plot R² | {dist_diagnostics[f'{col}_qq_r_squared']:.4f} |\n")
    f.write("\n")


def _write_report_footer(f: Any, ctx: _ReportContext) -> None:
    """Summary and generated-files footer."""
    df = ctx.df
    skip_feature_analysis = ctx.skip_feature_analysis
    independent_observations = ctx.independent_observations
    distribution_shift = ctx.distribution_shift
    distribution_shift_unavailable = ctx.distribution_shift_unavailable
    importance_df = ctx.importance_df
    analysis_stats = ctx.analysis_stats
    partial_dependence_placeholders = ctx.partial_dependence_placeholders
    computed_partial_dependence = ctx.computed_partial_dependence

    # Footer
    f.write(_MD_SEPARATOR)
    f.write("## Summary\n\n")
    f.write("This comprehensive report includes:\n\n")
    f.write("1. **Global Statistics** - Overall reward distributions and component activation\n")
    f.write("2. **Sample Representativity** - Coverage of critical market scenarios\n")
    f.write(
        "3. **Component Analysis** - Relationships between rewards and conditions (including PBRS)\n"
    )
    if skip_feature_analysis or len(df) < 4:
        f.write("4. **Feature Importance** - (skipped) Machine learning analysis of key drivers\n")
    else:
        f.write("4. **Feature Importance** - Machine learning analysis of key drivers\n")
    f.write(
        "5. **Statistical Analysis** - "
        + (
            "Independent-observation tests and confidence intervals\n"
            if independent_observations
            else "Descriptive diagnostics only; inference suppressed\n"
        )
    )
    if distribution_shift:
        f.write("6. **Distribution Shift** - Comparison with real trading data\n")
    else:
        f.write(f"6. **Distribution Shift** - Not performed ({distribution_shift_unavailable})\n")
    if ctx.invariance_status is not None:
        f.write("7. **PBRS Invariance** - " + ctx.invariance_status + "\n")
    f.write("\n")
    f.write("**Generated Files:**\n")
    _write_generated_files(
        f,
        ctx,
        skip_feature_analysis=skip_feature_analysis,
        importance_df=importance_df,
        analysis_stats=analysis_stats,
        partial_dependence_placeholders=partial_dependence_placeholders,
        computed_partial_dependence=computed_partial_dependence,
    )


def _write_generated_files(
    f: Any,
    ctx: _ReportContext,
    *,
    skip_feature_analysis: bool,
    importance_df: pd.DataFrame | None,
    analysis_stats: dict[str, Any] | None,
    partial_dependence_placeholders: bool,
    computed_partial_dependence: bool,
) -> None:
    """Generated-files list of the summary footer."""
    if not skip_feature_analysis and len(ctx.df) >= 4:
        if importance_df is None or importance_df.empty:
            f.write(
                "- `feature_importance.csv` - Header-only placeholder; feature analysis unavailable\n"
            )
        elif (
            analysis_stats is not None
            and analysis_stats["model_fitted"]
            and np.isfinite(importance_df["importance_mean"]).all()
            and np.isfinite(importance_df["importance_std"]).all()
        ):
            f.write("- `feature_importance.csv` - Complete feature importance rankings\n")
        else:
            f.write(
                "- `feature_importance.csv` - Importance estimates unavailable; feature rows retained\n"
            )
    if partial_dependence_placeholders:
        f.write("- `partial_dependence_*.csv` - Header-only placeholders; no computed curves\n")
    elif computed_partial_dependence:
        f.write("- `partial_dependence_*.csv` - Computed curves for available features\n")


def write_complete_statistical_analysis(
    df: pd.DataFrame,
    output_dir: Path,
    profit_aim: float,
    risk_reward_ratio: float,
    seed: int,
    real_df: pd.DataFrame | None = None,
    *,
    independent_observations: bool = False,
    options: _StatisticalReportOptions | None = None,
    **legacy_kwargs: Any,
) -> None:
    """Generate a single comprehensive statistical analysis report.

    Legacy keyword arguments (``adjust_method``, ``stats_seed``,
    ``strict_diagnostics``, ``bootstrap_resamples``, ``skip_partial_dependence``,
    ``skip_feature_analysis``, ``rf_n_jobs``, ``perm_n_jobs``) remain accepted
    for API compatibility and take precedence over ``options``.
    """
    opts = options if options is not None else _StatisticalReportOptions()
    if legacy_kwargs:
        unknown = set(legacy_kwargs) - {
            f.name for f in dataclasses.fields(_StatisticalReportOptions)
        }
        if unknown:
            raise TypeError(
                f"write_complete_statistical_analysis() got unexpected keyword argument(s): "
                f"{', '.join(sorted(unknown))}"
            )
        opts = dataclasses.replace(opts, **legacy_kwargs)
    adjust_method = opts.adjust_method
    stats_seed = opts.stats_seed
    strict_diagnostics = opts.strict_diagnostics
    bootstrap_resamples = opts.bootstrap_resamples
    skip_partial_dependence = opts.skip_partial_dependence
    skip_feature_analysis = opts.skip_feature_analysis
    rf_n_jobs = opts.rf_n_jobs
    perm_n_jobs = opts.perm_n_jobs
    output_dir = _resolve_operator_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # These names belong to this report; leave all other user files untouched.
    (output_dir / _FEATURE_IMPORTANCE_CSV).unlink(missing_ok=True)
    for feature in ("trade_duration", "idle_duration", "pnl"):
        (output_dir / f"partial_dependence_{feature}.csv").unlink(missing_ok=True)
    report_path = output_dir / "statistical_analysis.md"

    reward_params: RewardParams = (
        dict(df.attrs.get("reward_params"))
        if isinstance(df.attrs.get("reward_params"), dict)
        else {}
    )
    classification_keys = {
        "exit_potential_mode",
        "entry_additive_enabled",
        "exit_additive_enabled",
    }
    classification_metadata_available = classification_keys.issubset(reward_params)
    raw_exit_potential_mode = (
        reward_params.get("exit_potential_mode") if classification_metadata_available else None
    )
    classification_metadata_valid = (
        classification_metadata_available
        and isinstance(raw_exit_potential_mode, str)
        and raw_exit_potential_mode in ALLOWED_EXIT_POTENTIAL_MODES
    )
    max_trade_duration_candles = _get_int_param(reward_params, "max_trade_duration_candles")

    # Compute all statistics
    summary_stats = _compute_summary_stats(df)
    relationship_stats = _compute_relationship_stats(df)
    representativity_stats = _compute_representativity_stats(df, profit_aim, risk_reward_ratio)

    # Model analysis: skip if requested or not enough samples
    importance_df, analysis_stats, partial_deps, partial_dependence_placeholders = (
        _run_feature_analysis(
            df,
            output_dir,
            seed,
            skip_feature_analysis=skip_feature_analysis,
            skip_partial_dependence=skip_partial_dependence,
            rf_n_jobs=rf_n_jobs,
            perm_n_jobs=perm_n_jobs,
        )
    )
    computed_partial_dependence = any(not pd_df.empty for pd_df in partial_deps.values())
    # Enhanced statistics
    (
        hypothesis_tests,
        bootstrap_ci,
        dist_diagnostics,
        distribution_shift,
        distribution_shift_unavailable,
    ) = _compute_enhanced_statistics(
        df,
        real_df,
        seed=seed,
        independent_observations=independent_observations,
        adjust_method=adjust_method,
        stats_seed=stats_seed,
        strict_diagnostics=strict_diagnostics,
        bootstrap_resamples=bootstrap_resamples,
    )

    ctx = _ReportContext(
        df=df,
        seed=seed,
        profit_aim=profit_aim,
        risk_reward_ratio=risk_reward_ratio,
        real_df=real_df,
        independent_observations=independent_observations,
        adjust_method=adjust_method,
        stats_seed=stats_seed,
        strict_diagnostics=strict_diagnostics,
        bootstrap_resamples=bootstrap_resamples,
        skip_partial_dependence=skip_partial_dependence,
        skip_feature_analysis=skip_feature_analysis,
        rf_n_jobs=rf_n_jobs,
        perm_n_jobs=perm_n_jobs,
        reward_params=reward_params,
        classification_metadata_available=classification_metadata_available,
        classification_metadata_valid=classification_metadata_valid,
        raw_exit_potential_mode=raw_exit_potential_mode,
        max_trade_duration_candles=max_trade_duration_candles,
        summary_stats=summary_stats,
        relationship_stats=relationship_stats,
        representativity_stats=representativity_stats,
        importance_df=importance_df,
        analysis_stats=analysis_stats,
        partial_deps=partial_deps,
        partial_dependence_placeholders=partial_dependence_placeholders,
        computed_partial_dependence=computed_partial_dependence,
        hypothesis_tests=hypothesis_tests,
        bootstrap_ci=bootstrap_ci,
        dist_diagnostics=dist_diagnostics,
        distribution_shift=distribution_shift,
        distribution_shift_unavailable=distribution_shift_unavailable,
    )
    # Write comprehensive report
    with report_path.open("w", encoding="utf-8") as f:
        _write_report_header(f, ctx)

        _write_global_statistics(f, ctx)
        _write_representativity(f, ctx)

        _write_component_analysis(f, ctx)

        _write_feature_importance(f, ctx)

        _write_statistical_analysis(f, ctx)

        _write_report_footer(f, ctx)


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    # Validate the output directory before any artifact is written.
    args.out_dir = _resolve_operator_path(args.out_dir)

    params = dict(DEFAULT_MODEL_REWARD_PARAMETERS)
    # Merge CLI tunables first (only those explicitly provided)
    _tunable_keys = set(DEFAULT_MODEL_REWARD_PARAMETERS.keys())
    for key, value in vars(args).items():
        if key in _tunable_keys and value is not None:
            params[key] = value
    # Then apply --params KEY=VALUE overrides (highest precedence)
    params.update(parse_overrides(args.params))

    params_validated, adjustments = validate_reward_parameters(
        params, strict=args.strict_validation
    )
    params = params_validated
    if adjustments:
        # Compact adjustments summary (param: original->adjusted [reason])
        adj_lines = [
            f"  - {k}: {v['original']} -> {v['adjusted']} ({v['reason']})"
            for k, v in adjustments.items()
        ]
        print("CLI: Parameter adjustments applied\n" + "\n".join(adj_lines))

    # Effective values: defaults < explicit flags < --params, resolved once.
    base_factor = _get_float_param(params, "base_factor")
    profit_aim = _get_float_param(params, "profit_aim", float(args.profit_aim))
    risk_reward_ratio = _get_float_param(params, "risk_reward_ratio", float(args.risk_reward_ratio))
    effective_params = {
        "base_factor": base_factor,
        "profit_aim": profit_aim,
        "risk_reward_ratio": risk_reward_ratio,
    }
    params["max_idle_duration_candles"] = get_max_idle_duration_candles(params)
    params["action_masking"] = _to_bool(params.get("action_masking", args.action_masking))
    params["unrealized_pnl"] = bool(args.unrealized_pnl)
    # Deterministic seeds cascade
    random.seed(args.seed)
    np.random.seed(args.seed)
    real_df = None
    real_episodes_sha256 = None
    if args.real_episodes is not None:
        # Fail before any artifact is written for an explicitly requested file.
        print(f"CLI: Loading real episodes from {args.real_episodes}")
        real_episode_bytes = _resolve_operator_path(args.real_episodes).read_bytes()
        real_df = load_real_episodes(args.real_episodes, artifact_bytes=real_episode_bytes)
        real_episodes_sha256 = hashlib.sha256(real_episode_bytes).hexdigest()

    df = simulate_samples(
        num_samples=args.num_samples,
        seed=args.seed,
        params=params,
        base_factor=base_factor,
        profit_aim=profit_aim,
        risk_reward_ratio=risk_reward_ratio,
        max_duration_ratio=args.max_duration_ratio,
        trading_mode=args.trading_mode,
        pnl_base_std=args.pnl_base_std,
        pnl_duration_vol_scale=args.pnl_duration_vol_scale,
    )
    # Post-simulation critical NaN validation (non-PBRS structural columns)
    critical_cols = [
        "pnl",
        "trade_duration",
        "idle_duration",
        "position",
        "action",
        "reward",
        "reward_invalid",
        "reward_idle",
        "reward_hold",
        "reward_exit",
    ]
    nan_issues = {
        c: int(df[c].isna().sum()) for c in critical_cols if c in df.columns and df[c].isna().any()
    }
    if nan_issues:
        raise AssertionError(
            "Sim: NaN values detected in critical simulated columns: "
            + ", ".join(f"{k}={v}" for k, v in nan_issues.items())
        )
    # Derive simulation controls from parsed options, not a parallel option inventory.
    sim_params: dict[str, Any] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in DEFAULT_MODEL_REWARD_PARAMETERS
        and key not in effective_params
        and key not in {"params", "strict_validation"}
    }
    sim_params["action_masking"] = params["action_masking"]
    sim_params["unrealized_pnl"] = params["unrealized_pnl"]
    sim_params["real_episodes_sha256"] = real_episodes_sha256

    df.attrs["simulation_params"] = sim_params
    df.attrs["reward_params"] = dict(params)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "reward_samples.csv"
    df.to_csv(csv_path, index=False)
    sample_output_message = f"Samples saved to {csv_path}"

    # Generate consolidated statistical analysis report (with enhanced tests)
    print("CLI: Generating statistical analysis")

    write_complete_statistical_analysis(
        df,
        args.out_dir,
        profit_aim=profit_aim,
        risk_reward_ratio=risk_reward_ratio,
        seed=args.seed,
        real_df=real_df,
        options=_StatisticalReportOptions(
            strict_diagnostics=bool(getattr(args, "strict_diagnostics", False)),
            skip_partial_dependence=bool(getattr(args, "skip_partial_dependence", False)),
            skip_feature_analysis=bool(getattr(args, "skip_feature_analysis", False)),
            rf_n_jobs=int(getattr(args, "rf_n_jobs", -1)),
            perm_n_jobs=int(getattr(args, "perm_n_jobs", -1)),
        ),
    )
    print(f"CLI: Statistical analysis saved to {args.out_dir / 'statistical_analysis.md'}")
    # Generate manifest summarizing key metrics
    try:
        manifest_path = args.out_dir / "manifest.json"
        resolved_reward_params: dict[str, Any] = {
            key: value
            for key, value in params.items()
            if key not in effective_params and key not in sim_params
        }
        manifest: dict[str, Any] = {
            "generated_at": pd.Timestamp.now().isoformat(),
            "num_samples": len(df),
            "seed": int(args.seed),
            "pnl_target": _resolve_pnl_target(profit_aim, risk_reward_ratio),
            "parameter_adjustments": adjustments,
            "reward_params": resolved_reward_params,
            "effective": effective_params,
        }
        excluded_for_hash = {"out_dir", "real_episodes"}
        sim_params_for_hash: dict[str, Any] = {
            key: sim_params[key] for key in sim_params if key not in excluded_for_hash
        }
        hash_source: dict[str, Any] = {
            **{f"sim::{key}": sim_params_for_hash[key] for key in sorted(sim_params_for_hash)},
            **{
                f"reward::{key}": resolved_reward_params[key]
                for key in sorted(resolved_reward_params)
            },
            **{f"effective::{key}": effective_params[key] for key in sorted(effective_params)},
        }
        hash_source_json = json.dumps(hash_source, sort_keys=True)
        manifest["params_hash"] = hashlib.sha256(hash_source_json.encode("utf-8")).hexdigest()
        manifest["simulation_params"] = sim_params
        with manifest_path.open("w", encoding="utf-8") as mh:
            json.dump(manifest, mh, indent=2)
        print(f"CLI: Manifest saved to {manifest_path}")
    except Exception as exc:
        raise RuntimeError(f"CLI: Manifest generation failed: {exc}") from exc

    print(f"CLI: Generated {len(df):,} synthetic samples")
    print(f"CLI: {sample_output_message}")
    print(f"CLI: Artifacts saved to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
