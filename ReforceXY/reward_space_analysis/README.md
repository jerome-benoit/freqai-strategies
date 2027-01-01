# Reward Space Analysis (ReforceXY)

Deterministic synthetic sampling with diagnostics for reward shaping, penalties,
PBRS invariance.

## Key Capabilities

- Scalable synthetic scenario generation (reproducible)
- Reward component decomposition & bounds checks
- PBRS modes: canonical, non_canonical, progressive_release, spike_cancel,
  retain_previous
- Feature importance & optional partial dependence
- Descriptive distribution diagnostics and real-vs-synthetic shift metrics;
  inferential tests and bootstrap intervals are API-only for explicitly independent observations
- Manifest + parameter hash

## Quick Start

```shell
# Install
cd ReforceXY/reward_space_analysis
uv sync --locked --extra dev

# Run a default analysis
uv run python reward_space_analysis.py --num_samples 20000 --out_dir out

# Run test suite (coverage ≥85% enforced)
uv run --locked --extra dev pytest
```

Minimal selective test example:

```shell
uv run --locked --extra dev pytest -m pbrs -q
```

Full test documentation: [tests/README.md](./tests/README.md).

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Quick Start](#quick-start)
- [Prerequisites](#prerequisites)
- [Common Use Cases](#common-use-cases)
  - [1. Validate Reward Logic](#1-validate-reward-logic)
  - [2. Parameter Sensitivity](#2-parameter-sensitivity)
  - [3. Debug Anomalies](#3-debug-anomalies)
  - [4. Real vs Synthetic](#4-real-vs-synthetic)
- [Trusted pickle inputs](#trusted-pickle-inputs)
- [CLI Parameters](#cli-parameters)
  - [Boolean syntax](#boolean-syntax)
  - [Simulation & Environment](#simulation--environment)
  - [Hybrid Simulation Scalars](#hybrid-simulation-scalars)
  - [Reward & Shaping](#reward--shaping)
  - [Diagnostics & Validation](#diagnostics--validation)
  - [Overrides](#overrides)
  - [Reward Tunables Reference](#reward-tunables-reference)
  - [Exit Attenuation Kernels](#exit-attenuation-kernels)
  - [Transform Functions](#transform-functions)
  - [Skipping Feature Analysis](#skipping-feature-analysis)
  - [Reproducibility](#reproducibility)
  - [Overrides vs --params](#overrides-vs---params)
- [Examples](#examples)
- [Outputs](#outputs)
  - [Main Report (`statistical_analysis.md`)](#main-report-statistical_analysismd)
  - [Data Exports](#data-exports)
  - [Manifest (`manifest.json`)](#manifest-manifestjson)
  - [Distribution Shift Metrics](#distribution-shift-metrics)
- [Advanced Usage](#advanced-usage)
  - [Parameter Sweeps](#parameter-sweeps)
  - [PBRS Configuration](#pbrs-configuration)
  - [Real Data Comparison](#real-data-comparison)
  - [Batch Analysis](#batch-analysis)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
  - [No Output Files](#no-output-files)
  - [Unexpected Reward Values](#unexpected-reward-values)
  - [Slow Execution](#slow-execution)
  - [Memory Errors](#memory-errors)

## Prerequisites

Requirements:

- [Python 3.11+](https://www.python.org/downloads/)
- ≥4GB RAM
- [uv](https://docs.astral.sh/uv/getting-started/installation/) project manager

Setup with uv:

```shell
cd ReforceXY/reward_space_analysis
uv sync --locked --extra dev
```

Run:

```shell
uv run python reward_space_analysis.py --num_samples 20000 --out_dir out
```

## Common Use Cases

### 1. Validate Reward Logic

```shell
uv run python reward_space_analysis.py --num_samples 20000 --out_dir reward_space_outputs
```

Use the report's component decomposition, state/action legality and finite-value
checks, not a required positive exit mean. Losing exits can have negative reward.
The default spot+masking run contains no short positions and no invalid-action
penalties, so those branches are not evaluated by that command.

Exercise distinct regimes explicitly (small diagnostic runs, not economic evidence):

```shell
# Valid short actions as well as longs
uv run python reward_space_analysis.py --num_samples 2000 --seed 42 \
  --trading_mode futures --skip_feature_analysis --out_dir validation_futures
# Invalid-action penalties; attempted shorts in spot must not create short positions
uv run python reward_space_analysis.py --num_samples 2000 --seed 42 \
  --params action_masking=false --skip_feature_analysis --out_dir validation_unmasked
# Active canonical shaping with no additive terms
uv run python reward_space_analysis.py --num_samples 2000 --seed 42 \
  --exit_potential_mode canonical --hold_potential_enabled 1 \
  --entry_additive_enabled 0 --exit_additive_enabled 0 \
  --skip_feature_analysis --out_dir validation_canonical
```

Inspect actual action counts before judging an unexercised branch. The invalid
component follows the configured penalty; the complete shaped reward need not
have the same sign. Idle-penalty monotonicity applies to its component under
fixed parameters, not arbitrary total trajectory rewards. PBRS verification
requires complete ordered trajectories, local shaping identities, adjacent
potential continuity and the discounted terminal boundary. A verified observed
trajectory is not a proof of universal policy invariance. Neither retained-exit
modes nor additive-enabled configurations qualify merely because correction is
zero; both zero-exit modes without effective additives remain eligible.

### 2. Parameter Sensitivity

Single-run example:

```shell
uv run python reward_space_analysis.py \
  --num_samples 30000 \
  --params win_reward_factor=4.0 idle_penalty_ratio=1.5 \
  --out_dir sensitivity_test
```

Compare reward distribution & component share deltas across runs.

### 3. Debug Anomalies

```shell
uv run python reward_space_analysis.py \
  --num_samples 50000 \
  --out_dir debug_analysis
```

Focus: feature importance, shaping activation, invariance drift, extrema.

### 4. Real vs Synthetic

Read [Trusted pickle inputs](#trusted-pickle-inputs) before importing an artifact.

```shell
uv run python reward_space_analysis.py \
  --num_samples 100000 \
  --real_episodes path/to/episode_rewards.pkl \
  --out_dir real_vs_synthetic
```

Generates shift metrics for comparison (see Outputs section).

## Trusted pickle inputs

Only load pickle files produced by a source you trust. Deserialization can
execute arbitrary code **before** column validation. Neither schema checks nor
the recorded SHA-256 makes an untrusted pickle safe.

The CLI requires these numeric columns: `pnl`, `trade_duration`,
`idle_duration`, `position`, `action` and `reward`.
Positions use Short=0, Long=1, Neutral=0.5; actions use Neutral=0,
Long_enter=1, Long_exit=2, Short_enter=3, Short_exit=4. Store numeric values,
not enum objects. Missing required columns fail the CLI. Nonnumeric values and
infinities become NaN with warnings; this is not full semantic validation of a
trading trajectory.

For comparisons with synthetic samples, use the same units and state semantics:

- `pnl` is the current fee-adjusted fractional return (`0.03` means 3%), not
  currency or percentage points. Include unrealized PnL during open-position
  holds, not only realized exit results; neutral-position rows have zero PnL.
- `trade_duration` and `idle_duration` count candles, not minutes or seconds.
  Use a comparable candle timeframe in both datasets.
- Loading coerces numeric values but does not convert units, resample transitions
  or reconstruct missing open-position PnL.

Accepted envelopes:

- A pandas DataFrame or other DataFrame-compatible records/column arrays.
- A dictionary with `transitions` containing a DataFrame or iterable of records.
- A list of episode dictionaries with such `transitions` members. Entries
  without `transitions` are skipped with a warning.

A complete, locally controlled format example (not empirical trading evidence):

```shell
uv run python - <<'PY'
from pathlib import Path
import pickle

rows = [{"pnl": 0.0, "trade_duration": 0, "idle_duration": 1,
         "position": 0.5, "action": 0, "reward": 0.0}]
Path("trusted_episodes.pkl").write_bytes(pickle.dumps({"transitions": rows}))
PY
uv run python reward_space_analysis.py \
  --num_samples 64 --seed 42 --skip_feature_analysis \
  --real_episodes trusted_episodes.pkl --out_dir format_check
```

One row demonstrates loading only: it cannot support a meaningful distribution
comparison or PBRS trajectory verification. For operational comparison, use
trusted recorded transitions with adequate history and the relevant optional
trajectory fields. The Python-only `enforce_columns=False` loader option fills
missing columns with NaN. Only load pickle files from trusted sources:
pickle payloads are loaded through a restricted unpickler limited to
audited data-reconstruction globals (pandas, NumPy, plain Python
collections), which is hardening, not a complete security boundary.

---

## CLI Parameters

### Boolean syntax

Boolean options do not all use the same parser form:

| Options                                                                                             | Accepted direct CLI form      | Meaning                                                                                           |
| --------------------------------------------------------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------- |
| `--skip_feature_analysis`, `--skip_partial_dependence`, `--strict_diagnostics`, `--unrealized_pnl`  | Bare flag, no value           | Absent=false; `--flag false` is invalid.                                                          |
| `--action_masking`                                                                                  | Bare flag, no value           | Already true when absent; disable with `--params action_masking=false`.                           |
| `--strict_validation`                                                                               | Bare flag, no value           | Always true in the CLI; no disable flag or accepted `--params` key.                               |
| `--exit_plateau`, `--hold_potential_enabled`, `--entry_additive_enabled`, `--exit_additive_enabled` | `0` or `1`                    | Integer choices; direct `true`/`false` strings are invalid.                                       |
| `--check_invariants`                                                                                | Numeric value; use `0` or `1` | Generated parser uses float despite boolean semantics; direct `true`/`false` strings are invalid. |

For boolean reward parameters and `action_masking`, `--params` accepts
`true/false`, `1/0`, `yes/no`, `y/n` and `on/off`, case-insensitively.
Prefer `true/false` or `1/0`. Presence flags are not bulk reward parameters.
For example:

```shell
uv run python reward_space_analysis.py --num_samples 64 --seed 42 \
  --hold_potential_enabled 0 --skip_feature_analysis \
  --params hold_potential_enabled=true action_masking=false --out_dir bool_override
```

This resolves hold potential to true and action masking to false. Canonical
reward defaults are merged with explicit direct options, then `--params` takes
highest precedence, irrespective of argument order. Repeated bulk entries for
one key use the last value. Unknown and simulation-only bulk keys fail before
artifacts are written.

### Simulation & Environment

- **`--num_samples`** (int, default: 20000) – Synthetic scenarios. More = better
  stats (slower). Recommended: 10k (quick), 50k (standard), 100k+ (deep).
  (Simulation-only; not overridable via `--params`).
- **`--seed`** (int, default: 42) – Master seed (reuse for identical runs).
  (Simulation-only).
- **`--trading_mode`** (spot|margin|futures, default: spot) – spot: no shorts;
  margin/futures: shorts enabled. (Simulation-only).
- **`--max_duration_ratio`** (float, default: 2.5) – Synthetic trade-duration
  bound: `max(1, trunc(max_trade_duration_candles * max_duration_ratio))`
  candles. At the bound, sampling chooses the valid exit with probability 1.
  This is not a runtime exit timeout. (Simulation-only; not in `--params`).
- **`--pnl_base_std`** (float, default: 0.02) – Base standard deviation for
  synthetic PnL generation (pre-scaling). (Simulation-only).
- **`--pnl_duration_vol_scale`** (float, default: 0.5) – Additional PnL
  volatility scale proportional to trade duration ratio. (Simulation-only).
- **`--real_episodes`** (path, optional) – Trusted episodes pickle for real vs
  synthetic distribution shift metrics. See [the schema and security warning](#trusted-pickle-inputs).
  (Simulation-only; triggers additional outputs when provided).
- **`--unrealized_pnl`** (flag, default: false) – Track a sampled market
  price separately from the retained price within each trade; map its fee-aware
  PnL through duration-based tanh scaling before retaining the mark. Retained
  marks affect exit-efficiency extrema and PnL-dependent rewards. (Simulation-only.)

### Hybrid Simulation Scalars

These parameters influence simulation behavior and reward computation. They can
be overridden via `--params`.

- **`--profit_aim`** (float, default: 0.03) – Profit target threshold (e.g.
  0.03=3%).
- **`--risk_reward_ratio`** (float, default: 2.0) – Risk-reward multiplier.
- **`--action_masking`** (bare flag, default: true) – Disable via
  `--params action_masking=false`. Masking samples only valid actions. Without
  masking, invalid actions have 10% probability except at the forced duration
  exit. They retain the current position's time cost and add the configured
  invalid-action penalty. An independent terminal liquidation can still close
  the position.

### Reward & Shaping

- **`--base_factor`** (float, default: 100.0) – Base reward scale.
- **`--win_reward_factor`** (float, default: 2.0) – Profit overshoot multiplier.

**Duration penalties**: idle / hold scales & powers shape time-cost.

**Exit attenuation**: kernel factors applied to exit duration ratio.

**Efficiency weighting**: scales efficiency contribution.

### Diagnostics & Validation

- **`--check_invariants`** (numeric 0/1, default: true) – Enable post-kernel
  exit-factor guards for non-finite factors and negative factors with nonnegative
  PnL, plus excessive-factor and negative-efficiency warnings. `0` disables these
  guards and warnings; simulation assertions, strict parameter validation and
  statistical validation remain active.
- **`--strict_validation`** (bare flag, always true in CLI) – Enforce parameter
  bounds, finite checks and exact `exit_potential_mode` choices. The CLI cannot
  disable this. Relaxed Python API validation may clamp/canonicalize with
  recorded adjustments; it is not available through `--params`.
- **`--strict_diagnostics`** (flag, default: false) – Raise on extreme distribution
  moments instead of warning. In both modes, constants retain exact mean/std,
  while undefined higher moments, normality tests and Q-Q fits remain N/A.
- **`--exit_factor_threshold`** (float, default: 1000.0) – Emits a warning if
  the absolute value of the exit factor exceeds the threshold.
- **`--skip_feature_analysis`** / **`--skip_partial_dependence`** – Skip feature
  importance or PD grids (see Skipping Feature Analysis section); influence
  runtime only.
- **`--rf_n_jobs`** / **`--perm_n_jobs`** (int, default: -1) – Parallel worker
  counts for RandomForest and permutation importance (-1 = all cores).

Programmatic reward parameters accept Python and NumPy real integer/floating
scalars. Native duration scalars are checked against their bounds before direct
conversion to Python integers, without binary64 narrowing or a fixed-width cap.
Adjustment metadata for finite native durations records the final normalized
integer. Strict validation checks a numeric gamma in its native precision before
normalizing it.
Simulation consumes extended integer durations without a binary64 cap. Ordinary
fractional duration bounds use float-product truncation; extended bounds use the
supplied ratio's exact rational value. Both have a one-candle physical minimum.
Duration relationship tables keep candle
units when their float bounds and labels are safe. At larger scales, the same
12 right-closed uniform bins use exact assignment and explicitly declared
`duration / max_trade_duration_candles` coordinates; the first bin includes zero.
Report configuration retains exact integer durations without changing Python's
integer-string digit limit. Non-finite explicit Python/NumPy trade-duration
overrides in the idle-cap helper use the configured duration, then the canonical
default; an explicit idle threshold retains precedence.

Analysis-specific numeric string/bool coercion is retained; it does not replace
the stricter runtime configuration contract. Direct gamma calculation falls back
to 0.95 for invalid/non-finite input and clamps finite out-of-range values before
narrowing, including extended-precision scalars. Relaxed parameter validation
records its resets/clamps and also checks finite native gamma bounds before
narrowing.
For a trained or resumed learner, supply its effective discount as
`potential_gamma`, not a stale reward/config gamma.

Inferential helpers are available through the programmatic API only and require
`independent_observations=True`. Programmatic callers may pass `stats_seed`
to isolate bootstrap resampling from the simulation seed; the descriptive CLI
does not expose this option. In that mode, bootstrap percentile intervals retain
finite ordered bounds, including exact zero-width intervals for constants; the
interval need not contain the original sample mean.

Bootstrap counts must be positive. The PnL rank-biserial effect is positive when
the first named group (`pnl+`) has higher rewards than the second (`pnl-`).

### Overrides

- **`--out_dir`** (path, default: reward_space_outputs) – Output directory
  (auto-created). (Simulation-only).
- **`--params`** (k=v ...) – Bulk override reward tunables and hybrid simulation
  scalars (`profit_aim`, `risk_reward_ratio`, `action_masking`). Conflicts:
  individual flags vs `--params` ⇒ `--params` wins.

### Reward Tunables Reference

#### Core

| Parameter        | Default | Description                 |
| ---------------- | ------- | --------------------------- |
| `base_factor`    | 100.0   | Base reward scale           |
| `invalid_action` | -2.0    | Penalty for invalid actions |

**Reward composition:**

```text
R_base      = invalid_penalty + idle_penalty + hold_penalty + exit_reward
R_train     = R_base + reward_shaping + entry_additive + exit_additive
R_selection = R_base + entry_additive + exit_additive
```

The invalid penalty is `invalid_action` for an invalid unmasked action, and zero otherwise.

Time costs use the pre-action duration when the action leaves the position
unchanged, including invalid actions. A valid entry has no idle cost; a valid
exit has no hold cost. `exit_reward = pnl * exit_factor` on a valid exit.
Episode termination also adds a liquidation exit reward and any enabled exit
additive at the next marked price if a position remains open.

Training uses `R_train`. Runtime evaluation sums `R_selection` without discounting
for checkpoint selection, HPO and no-improvement stopping. The synthetic `reward`
column remains `R_train`; it is not the runtime selection score or portfolio
profit. Canonical mode suppresses both optional additives.

For transition-faithful Python API calculations, supply the actual `next_context`
after time advances and before terminal liquidation. It is required, with the
resulting position's side, whenever `terminated=True` leaves a position open.
Missing or wrong-side terminal states raise `ValueError`. Without a nonterminal
`next_context`, the helper evaluates its local state approximation, not an
observed market transition.

#### Exit Factor

The exit factor is computed as:

`exit_factor` = `base_factor` · `pnl_target_coefficient` ·
`efficiency_coefficient` · `time_attenuation_coefficient`

Time attenuation reduces the magnitude of both profitable and losing exit
rewards. Holding costs are separate.

##### PnL Target

| Parameter                       | Default | Description                   |
| ------------------------------- | ------- | ----------------------------- |
| `profit_aim`                    | 0.03    | Profit target threshold       |
| `risk_reward_ratio`             | 2.0     | Risk/reward multiplier        |
| `win_reward_factor`             | 2.0     | Profit target bonus factor    |
| `pnl_amplification_sensitivity` | 2.0     | PnL amplification sensitivity |

**Note:** In ReforceXY, `risk_reward_ratio` maps to `rr`.

The CLI does not import the runtime config template. To reproduce its reward
settings, use `--profit_aim 0.025 --max_trade_duration_candles 96
--idle_penalty_ratio 0` with the same effective gamma and entry/exit fees. These
are explicit scenario overrides, not different canonical reward defaults.

**Formula:**

For complete reward calculations, let `pnl_target = profit_aim · risk_reward_ratio`;
replace it by `0.01` when the product is nonpositive, as in the runtime. This
effective target is also used for representativity statistics and the manifest.
The supplied profit aim and risk/reward ratio remain unchanged in idle/hold
penalties. Low-level helpers receiving an explicit nonpositive target retain
their neutral coefficient/zero-signal guards.

Let `pnl_ratio = pnl / pnl_target` when `pnl_target > 0`. The low-level loss
coefficient uses `effective_rr = risk_reward_ratio` if positive, or `2.0` otherwise.
That helper fallback does not make a zero ratio valid for the complete reward
path. Then `loss_threshold = pnl_target / effective_rr` and
`loss_ratio = |pnl| / loss_threshold = |pnl_ratio| · effective_rr`.

- If `pnl_target ≤ 0`: `pnl_target_coefficient = 1.0`
- If `pnl_ratio > 1.0`:
  `pnl_target_coefficient = 1.0 + win_reward_factor · tanh(pnl_amplification_sensitivity · (pnl_ratio - 1.0))`
- If `pnl < -loss_threshold`:
  `pnl_target_coefficient = 1.0 + (win_reward_factor · effective_rr) · tanh(pnl_amplification_sensitivity · (loss_ratio - 1.0))`
- Else: `pnl_target_coefficient = 1.0`

##### Efficiency

| Parameter           | Default | Description                    |
| ------------------- | ------- | ------------------------------ |
| `efficiency_weight` | 1.0     | Efficiency contribution weight |
| `efficiency_center` | 0.5     | Efficiency pivot in [0,1]      |

**Formula:**

Let `max_u = max_unrealized_profit`, `min_u = min_unrealized_profit`,
`range = max_u - min_u`, `ratio = (pnl - min_u)/range`,
`min_range = max(1e-6, 0.01 · pnl_target)`. Then:

- If `np.isclose(pnl, 0.0)` (`abs(pnl) <= 1e-8`):
  `efficiency_coefficient = 1`; otherwise apply the following cases.
- If `range < min_range`: `efficiency_coefficient = 1` (guard against division
  explosion)
- If `pnl > 0`:
  `efficiency_coefficient = 1 + efficiency_weight · (ratio - efficiency_center)`
- If `pnl < 0`:
  `efficiency_coefficient = 1 + efficiency_weight · (efficiency_center - ratio)`
- Else: `efficiency_coefficient = 1`

The calculated coefficient is clamped to a finite nonnegative value. Validated
analysis parameters additionally require
`efficiency_weight · max(efficiency_center, 1 − efficiency_center) ≤ 1`: strict
validation rejects combinations that could need a clamp at either ratio endpoint;
relaxed validation records an adjustment and disables weighting (`weight = 0`).
This accepted-domain restriction is stronger than the runtime's per-state clamp;
direct calculation preserves the runtime formula without applying that validator.

In synthetic `unrealized_pnl` mode, sampled market prices accumulate each
candle's return independently of the transformed, retained price. The
fee-aware sampled PnL is bounded, scaled by the duration-dependent tanh
factor, and converted to the retained price. Exit-efficiency extrema start
with the fee-adjusted PnL at the entry fill and then include each retained
mark; a sampled candidate is never retained as an extremum. Synthetic marks
are capped at +0.15; their lower bound is the lesser of -0.15 and the
fee-adjusted entry PnL. The extreme-PnL check permits that fee loss and
floating-point roundoff at its boundary, but rejects larger excursions.

##### Exit Attenuation

| Parameter               | Default | Description                    |
| ----------------------- | ------- | ------------------------------ |
| `exit_attenuation_mode` | linear  | Kernel mode                    |
| `exit_plateau`          | true    | Flat region before attenuation |
| `exit_plateau_grace`    | 1.0     | Plateau grace ratio            |
| `exit_linear_slope`     | 1.0     | Linear slope                   |
| `exit_power_tau`        | 0.5     | Power kernel tau (0,1]         |
| `exit_half_life`        | 0.5     | Half-life for half_life kernel |

**Formula:**

`time_attenuation_coefficient = kernel_function(duration_ratio)`

where `kernel_function` depends on `exit_attenuation_mode`. See
[Exit Attenuation Kernels](#exit-attenuation-kernels) for detailed formulas.

#### Duration Penalties

| Parameter                    | Default | Description                                                                   |
| ---------------------------- | ------- | ----------------------------------------------------------------------------- |
| `max_trade_duration_candles` | 128     | Trade-duration scale and overtime threshold; not an exit timeout              |
| `max_idle_duration_candles`  | None    | Idle scale; missing/None derives 4× the trade scale; the clock keeps counting |
| `idle_penalty_ratio`         | 1.0     | Idle penalty ratio                                                            |
| `idle_penalty_power`         | 1.025   | Idle penalty exponent                                                         |
| `hold_penalty_ratio`         | 1.0     | Hold penalty ratio                                                            |
| `hold_penalty_power`         | 1.025   | Hold penalty exponent                                                         |

Let `B = base_factor`, `a = profit_aim`, `q = risk_reward_ratio`,
`D = max(1, max_trade_duration_candles)` and
`I = max(1, effective max_idle_duration_candles)`. The time-cost scale is
`C = B * a / q`, distinct from the PnL target `a * q`.

For unchanged positions:

```text
idle_penalty = -C * idle_penalty_ratio * (idle_duration / I)^idle_penalty_power

hold_penalty = 0                                                   if trade_duration / D < 1
             = -C * hold_penalty_ratio
               * (trade_duration / D - 1)^hold_penalty_power        otherwise
```

Idle applies while neutral; hold applies while long or short. Invalid no-op
actions keep these costs, even when `invalid_action=0`. Durations are candles,
not elapsed seconds. An explicit idle scale of zero uses denominator 1; it
does not disable the cost. With exponent zero, `0^0 = 1`, so the hold cost
already applies at its threshold.

#### Validation

| Parameter               | Default | Description                       |
| ----------------------- | ------- | --------------------------------- |
| `check_invariants`      | true    | Invariant enforcement (see above) |
| `exit_factor_threshold` | 1000.0  | Warn on excessive factor          |

#### PBRS (Potential-Based Reward Shaping)

| Parameter                | Default   | Description                          |
| ------------------------ | --------- | ------------------------------------ |
| `potential_gamma`        | 0.95      | Discount factor γ for potential Φ    |
| `exit_potential_mode`    | canonical | Potential release mode               |
| `exit_potential_decay`   | 0.5       | Decay for progressive_release        |
| `hold_potential_enabled` | false     | Enable hold potential Φ              |
| `entry_fee_rate`         | 0.0       | Entry fee rate (`price · (1 + fee)`) |
| `exit_fee_rate`          | 0.0       | Exit fee rate (`price / (1 + fee)`)  |

Direct `calculate_reward()` calls warn on an invalid exit mode before applying the
canonical fallback. `simulate_samples()` emits this warning once per simulation.

PBRS verification is evidence-based, never a raw shaping sum: complete ordered
episodes (contiguous `transition_index`, single terminal), the local identity
`reward_shaping = gamma * next_potential - prev_potential`, temporal potential
continuity, and the discounted terminal boundary residual must all hold with
sufficient ordered data; otherwise the report classifies the observed PBRS as
"Not verified" even in canonical configuration.
Imported or API-created data with an invalid `exit_potential_mode` is reported with
its original value and cannot receive canonical verification.

In canonical mode, the entry/exit additive terms are suppressed even if the
corresponding `*_additive_enabled` flags are set.

Note: `simulate_samples()` generates synthetic trajectories (state carried
across samples) and does not apply any drift correction in post-processing.
Trade duration is zero on entry and advances before each subsequent in-position
reward, including an immediate exit on the next candle. The report summary uses
the same verified/not-verified classification as the detailed PBRS section;
a zero numerical correction alone does not establish canonical invariance.

#### Hold Potential Transforms

| Parameter                           | Default | Description          |
| ----------------------------------- | ------- | -------------------- |
| `hold_potential_ratio`              | 0.001   | Hold potential ratio |
| `hold_potential_gain`               | 1.0     | Gain multiplier      |
| `hold_potential_transform_pnl`      | tanh    | PnL transform        |
| `hold_potential_transform_duration` | tanh    | Duration transform   |

**Hold Potential Formula:**

The hold potential combines PnL and duration signals with an asymmetric duration
multiplier for loss-side holds:

```
Φ_hold(s) = scale · 0.5 · [T_pnl(g·r_pnl) + sign_eps(r_pnl)·m_dur·T_dur(g·r_dur)]
```

where:

- `r_pnl = pnl / pnl_target`
- `sign_eps(r_pnl) = 0` when `abs(r_pnl) <= 1e-8`, otherwise `sign(r_pnl)`;
  this is the near-zero guard applied by `np.isclose(r_pnl, 0.0)`
- `r_dur = max(duration_ratio, 0)`
- `scale = base_factor · hold_potential_ratio`
- `g = hold_potential_gain`
- `T_pnl`, `T_dur` = configured transforms
- `m_dur = 1.0` if `r_pnl ≥ 0` (profit side)
- `m_dur = risk_reward_ratio` if `r_pnl < 0` (loss side)

The loss-side multiplier changes the duration term of the potential, not the
base holding cost or optional additives. It does not establish faster exits
or better financial outcomes for a fitted policy.

#### Entry Additive (Optional)

| Parameter                           | Default | Description           |
| ----------------------------------- | ------- | --------------------- |
| `entry_additive_enabled`            | false   | Enable entry additive |
| `entry_additive_ratio`              | 0.0625  | Ratio                 |
| `entry_additive_gain`               | 1.0     | Gain                  |
| `entry_additive_transform_pnl`      | tanh    | PnL transform         |
| `entry_additive_transform_duration` | tanh    | Duration transform    |

Both optional additives use the same signal, with `k = entry` or `exit`:

```text
A_k(pnl, r_dur) = base_factor * k_additive_ratio * 0.5
                 * [T_pnl(k_additive_gain * r_pnl)
                    + sign_eps(r_pnl) * T_dur(k_additive_gain * max(r_dur, 0))]
```

Use `r_pnl` and `sign_eps` from the hold-potential definition, and the selected
additive's transforms. There is no loss-side `risk_reward_ratio` multiplier.
Entry uses fee-aware PnL at the fill with `r_dur = 0`.

#### Exit Additive (Optional)

| Parameter                          | Default | Description          |
| ---------------------------------- | ------- | -------------------- |
| `exit_additive_enabled`            | false   | Enable exit additive |
| `exit_additive_ratio`              | 0.0625  | Ratio                |
| `exit_additive_gain`               | 1.0     | Gain                 |
| `exit_additive_transform_pnl`      | tanh    | PnL transform        |
| `exit_additive_transform_duration` | tanh    | Duration transform   |

Exit uses PnL and trade duration at the exit fill, with
`r_dur = trade_duration / max(1, max_trade_duration_candles)`. A terminal
liquidation uses the actual next marked PnL and advanced duration instead.
Additives are zero when disabled and are always suppressed in canonical mode.

### Exit Attenuation Kernels

`r` = duration ratio and `grace` = `exit_plateau_grace`.

```text
r* = 0            if exit_plateau and r ≤ grace
r* = r - grace    if exit_plateau and r > grace
r* = r            if not exit_plateau
```

| Mode      | Formula               | Monotonic | Notes                                      | Use Case                             |
| --------- | --------------------- | --------- | ------------------------------------------ | ------------------------------------ |
| sqrt      | 1 / √(1 + r\*)        | Yes       | Sub-linear decay                           | Gentle long-trade penalty            |
| linear    | 1 / (1 + slope · r\*) | Yes       | slope = `exit_linear_slope`                | Balanced duration penalty (default)  |
| power     | (1 + r\*)^(-alpha)    | Yes       | alpha = -ln(tau)/ln(2); tau=1 ⇒ alpha=0    | Tunable decay rate via tau parameter |
| half_life | 2^(-r\* / hl)         | Yes       | hl = `exit_half_life`; r\*=hl ⇒ factor 0.5 | Time-based exponential discount      |

### Transform Functions

| Transform       | Formula                          | Range   | Characteristics   | Use Case                      |
| --------------- | -------------------------------- | ------- | ----------------- | ----------------------------- |
| `tanh`          | tanh(x)                          | (-1, 1) | Smooth sigmoid    | Balanced transforms (default) |
| `softsign`      | x / (1 + \|x\|)                  | (-1, 1) | Linear near 0     | Less aggressive saturation    |
| `arctan`        | (2/π) · arctan(x)                | (-1, 1) | Slower saturation | Wide dynamic range            |
| `sigmoid`       | 2σ(x) - 1, σ(x) = 1/(1 + e^(-x)) | (-1, 1) | Standard sigmoid  | Generic shaping               |
| `softsign_sqrt` | x / √(1 + x²)                    | (-1, 1) | Outlier robust    | Extreme stability             |
| `clip`          | clip(x, -1, 1)                   | [-1, 1] | Hard clipping     | Preserve linearity            |

### Skipping Feature Analysis

Flags hierarchy:

| Scenario                 | `--skip_feature_analysis` | `--skip_partial_dependence` | Feature Importance | Partial Dependence | Report Section 4   |
| ------------------------ | ------------------------- | --------------------------- | ------------------ | ------------------ | ------------------ |
| Default                  | ✗                         | ✗                           | Yes                | Yes                | Full               |
| PD skipped               | ✗                         | ✓                           | Yes                | No                 | PD note            |
| Feature analysis skipped | ✓                         | ✗                           | No                 | No                 | Marked "(skipped)" |
| Both skipped             | ✓                         | ✓                           | No                 | No                 | Marked "(skipped)" |

Auto-skip if `num_samples < 4`.
The table describes requested computation on usable data, not guaranteed results
or file presence. Skipping PD can still produce header-only CSVs; fallback
analysis can leave unavailable importances. See [the export contract](#data-exports).
Reusing an output directory removes only stale analyzer-owned
`feature_importance.csv` and the three `partial_dependence_{trade_duration,idle_duration,pnl}.csv`
files before writing the new report; unrelated files are retained.

### Reproducibility

| Component                             | Controlled By | Notes                                      |
| ------------------------------------- | ------------- | ------------------------------------------ |
| Synthetic sampling                    | `--seed`      | Drives action sampling and PnL noise       |
| RandomForest & permutation importance | `--seed`      | Reproducible splits, trees, and importance |
| Partial dependence grids              | Deterministic | Depends only on fitted model and data      |

The CLI uses `--seed` for every randomized analysis it exposes.

```shell
uv run python reward_space_analysis.py --num_samples 50000 --seed 777
```

### Overrides vs --params

Valid direct options and equivalent `--params` overrides produce the same
parameter values, but boolean syntax differs: see [Boolean syntax](#boolean-syntax).
Bulk overrides win conflicts; a bare presence flag does not accept `false`.

```shell
uv run python reward_space_analysis.py --win_reward_factor 3.0 --idle_penalty_ratio 2.0 --num_samples 15000
uv run python reward_space_analysis.py --params win_reward_factor=3.0 idle_penalty_ratio=2.0 --num_samples 15000
```

`--params` wins on conflicts.

**Simulation** (not allowed in `--params`): `num_samples`, `seed`,
`trading_mode`, `max_duration_ratio`, `out_dir`, `pnl_base_std`,
`pnl_duration_vol_scale`, `real_episodes`, `unrealized_pnl`,
`strict_diagnostics`, `strict_validation`, `skip_feature_analysis`,
`skip_partial_dependence`, `rf_n_jobs`, `perm_n_jobs`.

**Hybrid simulation/params** allowed in `--params`: `profit_aim`,
`risk_reward_ratio`, `action_masking`.

**Reward tunables** (tunable via either direct flag or `--params`) correspond to
those listed under Reward Tunables Reference: Core, Duration Penalties, Exit
Attenuation, Efficiency, Validation, PBRS, Hold/Entry/Exit Potential Transforms.

## Examples

```shell
# Quick test with defaults
uv run python reward_space_analysis.py --num_samples 10000
# Full analysis with custom profit target
uv run python reward_space_analysis.py \
  --num_samples 50000 \
  --profit_aim 0.05 \
  --trading_mode futures \
  --out_dir custom_analysis
# PBRS potential shaping analysis
uv run python reward_space_analysis.py \
  --num_samples 40000 \
  --params hold_potential_enabled=true exit_potential_mode=spike_cancel potential_gamma=0.95 \
  --out_dir pbrs_test
# Real vs synthetic comparison (see Common Use Cases #4)
uv run python reward_space_analysis.py \
  --num_samples 100000 \
  --real_episodes path/to/episode_rewards.pkl \
  --out_dir validation
```

---

## Outputs

### Main Report (`statistical_analysis.md`)

Includes run configuration, global and component statistics, PBRS trajectory
diagnostics, feature importance/partial dependence, descriptive distribution
diagnostics, optional distribution-shift metrics, and a summary. Hypothesis
tests, bootstrap confidence intervals, and inferential p-values appear only for
programmatic calls with `independent_observations=True`; the CLI report is
descriptive.

### Data Exports

| File                       | Description                                                                                                                        |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `reward_samples.csv`       | Raw synthetic samples                                                                                                              |
| `feature_importance.csv`   | Finite importance estimates, a header-only placeholder, or fallback rows with empty importance fields (NaN); see conditions below. |
| `partial_dependence_*.csv` | Computed curves or header-only placeholders; see conditions below.                                                                 |
| `manifest.json`            | Runtime manifest (simulation + reward params + hash)                                                                               |

Header-only PD files are **placeholders, not computed curves**. Their header is
`<feature>,partial_dependence`; the feature-importance placeholder header is
`feature,importance_mean,importance_std`.

| Condition                                                                             | `feature_importance.csv`                                                              | PD CSVs                                                                                                                    |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Feature analysis explicitly skipped                                                   | Not created                                                                           | Not created, regardless of the PD flag.                                                                                    |
| Fewer than 4 rows, PD requested                                                       | Not created                                                                           | Three header-only placeholders.                                                                                            |
| Fewer than 4 rows, PD skipped                                                         | Not created                                                                           | Not created.                                                                                                               |
| At least 4 rows, sklearn unavailable                                                  | Header-only placeholder                                                               | Three header-only placeholders, even with PD skipped.                                                                      |
| At least 4 rows, model fitted with finite importance estimates, PD skipped            | Computed importance estimates                                                         | Three header-only placeholders.                                                                                            |
| At least 4 rows, model fitted with finite importance estimates, PD requested          | Computed importance estimates                                                         | Curves only for returned PD features; possibly none.                                                                       |
| At least 4 rows, sklearn available, no fitted model after preprocessing/split/fitting | Header-only if no usable features; otherwise rows with empty importance fields (NaN). | Three header-only placeholders if PD skipped; otherwise not created.                                                       |
| At least 4 rows, model fitted but importance estimates unavailable                    | Rows with empty importance fields (NaN).                                              | Three header-only placeholders if PD skipped; otherwise curves only for independently returned PD features, possibly none. |

The three reserved PD names use `trade_duration`, `idle_duration` and `pnl`.
At least 4 rows and scikit-learn availability are not sufficient for valid
importance estimates. The helper drops constant and wholly NaN feature columns;
fewer than two usable features, remaining feature NaNs, or split/fitting failure
leave no fitted model. Empty feature sets produce header-only CSVs; retained
features produce rows with NaN importances, serialized as empty numeric fields.
Even with a fitted model, failed or undefined permutation importance can leave
NaN estimates; requested PD computations are independent and may still succeed.

The summary distinguishes PD placeholders from computed curves. The footer labels
feature importance as complete only when the model is fitted and every value in
both `importance_mean` and `importance_std` is finite. Otherwise it identifies
unavailable estimates, retaining feature rows when present or marking a header-only
placeholder. A complete ranking does not certify predictive validity. Existing
analyzer-owned feature/PD artifacts are removed before a new report, as described
under [Skipping Feature Analysis](#skipping-feature-analysis); unrelated files are
retained. `reward_samples.csv`, the report and the manifest are separate outputs;
the manifest is produced after reporting succeeds.

The `sample_entry_prob`, `sample_exit_prob`, and `sample_neutral_prob` columns in
`reward_samples.csv` report marginal probabilities of valid actions when applicable.
With masking disabled, ordinary draws include the 90% valid-action mass; they
are not conditional on drawing a valid action. At the synthetic duration bound,
the corresponding valid exit has probability 1 and invalid actions are not drawn.

### Manifest (`manifest.json`)

| Field                   | Type              | Description                                                                                             |
| ----------------------- | ----------------- | ------------------------------------------------------------------------------------------------------- |
| `generated_at`          | string (ISO 8601) | Generation timestamp (not hashed)                                                                       |
| `num_samples`           | int               | Synthetic samples count                                                                                 |
| `seed`                  | int               | Master random seed                                                                                      |
| `pnl_target`            | float             | Profit target                                                                                           |
| `parameter_adjustments` | object            | Validation coercions, bound clamps, and derived-default adjustments                                     |
| `reward_params`         | object            | Resolved reward tunables, excluding the separate effective scalars                                      |
| `effective`             | object            | Resolved base factor, profit aim, and risk/reward ratio                                                 |
| `simulation_params`     | object            | Resolved simulation/report controls, including action masking, unrealized PnL, and real-data provenance |
| `params_hash`           | string (sha256)   | Hash of effective inputs, excluding output and real-data paths                                          |

The `reward_params`, `effective`, and `simulation_params` maps have disjoint keys. Simulation controls are derived from the parsed CLI options; the invocation-only `params` and `strict_validation` options are excluded. Their resolved effects are recorded in the parameter maps and validation adjustments.

Within the same analyzer revision, identical `params_hash` values mean the resolved configuration and real-episode bytes match. Equivalent flag and `--params` inputs therefore share one hash.

### Distribution Shift Metrics

| Metric            | Definition                            | Notes                                                                         |
| ----------------- | ------------------------------------- | ----------------------------------------------------------------------------- |
| `*_kl_divergence` | KL(synth‖real) = Σ p_s log(p_s / p_r) | 0 ⇒ identical histograms                                                      |
| `*_js_distance`   | √(0.5 KL(p_s‖m) + 0.5 KL(p_r‖m))      | Symmetric, [0,1]                                                              |
| `*_wasserstein`   | 1D Earth Mover's Distance             | Units of feature                                                              |
| `*_ks_statistic`  | KS two-sample statistic               | [0,1]; higher ⇒ divergence                                                    |
| `*_ks_pvalue`     | KS test p-value                       | API-only with `independent_observations=True`; omitted by the descriptive CLI |

Implementation: up to 50 evenly spaced histogram edges (normally 49 bins) with
ε=1e-10. Identical constant distributions have zero distances; constants at
different values are compared normally and can have nonzero distances.

Non-finite numeric values in real episodes are marked missing. Each feature is
compared only when both synthetic and real data contain at least 10 finite
observations; otherwise it is omitted. When none qualify, the report distinguishes
missing episodes, no comparable finite data, and fewer than 10 finite observations
per dataset and comparable feature.

---

## Advanced Usage

### Parameter Sweeps

Loop multiple values:

```shell
for factor in 1.5 2.0 2.5 3.0; do
  uv run python reward_space_analysis.py \
    --num_samples 20000 \
    --params win_reward_factor=$factor \
    --out_dir analysis_factor_$factor
done
```

Combine with other overrides cautiously; use distinct `out_dir` per
configuration.

### PBRS Configuration

Every enabled PBRS transition uses `gamma * next_potential - prev_potential`,
including neutral self-loops that retain potential. Termination clears the
potential in every exit mode. `canonical` suppresses entry/exit additives;
`non_canonical` also has zero exit potential but permits those optional terms.
Both zero-exit modes without effective additives are eligible for observed PBRS
verification. The report's canonical classification describes the shaping form,
not just the literal exit-mode name, and does not guarantee fitted-policy
equivalence. The remaining exit modes (`progressive_release`, `spike_cancel`,
`retain_previous`) can retain history-dependent potential after a voluntary exit;
they are not classified as generally policy-invariant.

### Real Data Comparison

Only import trusted files with [the required schema](#trusted-pickle-inputs).

```shell
uv run python reward_space_analysis.py \
  --num_samples 100000 \
  --real_episodes path/to/episode_rewards.pkl \
  --out_dir real_vs_synthetic
```

For the CLI's descriptive shift metrics, lower values indicate closer
synthetic and real distributions.

### Batch Analysis

(Alternate sweep variant)

```shell
while read target; do
  uv run python reward_space_analysis.py \
    --num_samples 30000 \
    --params profit_aim=$target \
    --out_dir pt_${target}
done <<EOF
0.02
0.03
0.05
EOF
```

---

## Testing

Quick validation:

```shell
uv run --locked --extra dev pytest
```

Selective example:

```shell
uv run --locked --extra dev pytest -m pbrs -q
```

Coverage threshold enforced: 85% (`--cov-fail-under=85` in `pyproject.toml`).
Full coverage, invariants, markers, smoke policy, and maintenance workflow:
[tests/README.md](./tests/README.md).

CI runs the same suite with coverage and a SonarCloud scan on pushes to
`main` and same-repo pull requests targeting `main` in the upstream
repository (Dependabot PRs excluded; project
`freqai-strategies-reward-space-analysis`, default quality gate). During
bootstrap the job does not wait for the gate verdict.

---

## Troubleshooting

### No Output Files

Check permissions, disk space, working directory.

### Unexpected Reward Values

Run tests; inspect overrides; confirm trading mode, PBRS settings, clamps.

### Slow Execution

Lower `--num_samples`; use `--skip_partial_dependence` or
`--skip_feature_analysis`; bound `--rf_n_jobs` and `--perm_n_jobs`. Bootstrap
resamples are Python-API-only (`bootstrap_resamples` with declared independent
observations), not a CLI control; the descriptive CLI does not bootstrap.

### Memory Errors

Reduce samples; ensure 64‑bit Python; batch processing; add RAM/swap.
