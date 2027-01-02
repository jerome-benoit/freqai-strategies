#!/usr/bin/env python3
"""Tests for Potential-Based Reward Shaping (PBRS) mechanics."""

import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import reward_space_analysis
from reward_space_analysis import (
    DEFAULT_MODEL_REWARD_PARAMETERS,
    INTERNAL_GUARDS,
    PBRS_INVARIANCE_TOL,
    Actions,
    Positions,
    _compute_entry_additive,
    _compute_exit_additive,
    _compute_exit_potential,
    _compute_hold_potential,
    _compute_unrealized_pnl_estimate,
    _get_potential_gamma,
    _StatisticalReportOptions,
    apply_potential_shaping,
    simulate_samples,
    validate_reward_parameters,
    write_complete_statistical_analysis,
)

from ..constants import (
    PARAMS,
    PBRS,
    SCENARIOS,
    SEEDS,
    TOLERANCE,
)
from ..helpers import (
    assert_pbrs_invariance_report_classification,
    assert_relaxed_multi_reason_aggregation,
    build_validation_case,
    calculate_reward_with_defaults,
    execute_validation_batch,
)
from ..test_base import RewardSpaceTestBase

pytestmark = pytest.mark.pbrs


class TestSimulationParity(RewardSpaceTestBase):
    """Synthetic durations and reports follow runtime transition semantics."""

    def test_synthetic_duration_cap_closes_trades_without_freezing_the_clock(self):
        """Bound physical trade duration with valid exits and truthful probabilities."""
        scale = SCENARIOS.CLOCK_TRADE_SCALE
        params = self.base_params(
            max_trade_duration_candles=scale,
            action_masking=False,
            hold_potential_enabled=True,
            exit_potential_mode="canonical",
        )
        for ratio in (SCENARIOS.CLOCK_MIN_DURATION_RATIO, SCENARIOS.CLOCK_DURATION_RATIO):
            with self.subTest(ratio=ratio):
                cap = max(1, int(scale * ratio))
                df = simulate_samples(
                    params=params,
                    num_samples=SCENARIOS.SAMPLE_SIZE_LARGE,
                    seed=SEEDS.BASE,
                    base_factor=PARAMS.BASE_FACTOR,
                    profit_aim=PARAMS.PROFIT_AIM,
                    risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                    max_duration_ratio=ratio,
                    trading_mode="futures",
                    pnl_base_std=PARAMS.PNL_STD,
                    pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
                )
                age = forced_exits = 0
                for row in df.itertuples():
                    self.assertEqual(row.trade_duration, age)
                    if row.position != Positions.Neutral.value and age == cap:
                        expected = (
                            Actions.Long_exit
                            if row.position == Positions.Long.value
                            else Actions.Short_exit
                        )
                        self.assertEqual(row.action, expected.value)
                        self.assertEqual(row.sample_exit_prob, 1.0)
                        self.assertEqual(row.is_invalid, 0.0)
                        self.assertEqual(row.next_position, Positions.Neutral.value)
                        forced_exits += 1
                    if row.next_position == Positions.Neutral.value:
                        age = 0
                    elif row.position == Positions.Neutral.value:
                        age = 1
                    else:
                        age += 1
                    self.assertEqual(row.next_trade_duration, age)
                    self.assertLessEqual(age, cap)
                self.assertGreater(forced_exits, 0)
                verification = reward_space_analysis.verify_pbrs_trajectory(
                    df, float(params["potential_gamma"])
                )
                self.assertTrue(verification["verified"], verification)

    def test_terminal_liquidation_requires_the_actual_marked_next_state(self):
        """Reject absent/wrong-side states and retain fee-aware terminal entry losses."""
        fee = SCENARIOS.TERMINAL_ENTRY_FEE
        params = self.base_params(
            base_factor=PARAMS.BASE_FACTOR,
            entry_fee_rate=fee,
            exit_fee_rate=fee,
            hold_potential_enabled=False,
            efficiency_weight=0.0,
        )
        for side, action, pnl in (
            (Positions.Long, Actions.Long_enter, 1 / (1 + fee) ** 2 - 1),
            (Positions.Short, Actions.Short_enter, 1 - (1 + fee) ** 2),
        ):
            with self.subTest(side=side):
                context = self.make_ctx(
                    pnl=0.0,
                    trade_duration=0,
                    idle_duration=0,
                    max_unrealized_profit=0.0,
                    min_unrealized_profit=0.0,
                    position=Positions.Neutral,
                    action=action,
                )
                with self.assertRaisesRegex(ValueError, "next_context"):
                    calculate_reward_with_defaults(context, params, terminated=True)
                wrong = self.make_ctx(
                    pnl=0.0,
                    trade_duration=0,
                    idle_duration=0,
                    max_unrealized_profit=0.0,
                    min_unrealized_profit=0.0,
                    position=Positions.Neutral,
                    action=Actions.Neutral,
                )
                with self.assertRaisesRegex(ValueError, "next_context"):
                    calculate_reward_with_defaults(
                        context, params, terminated=True, next_context=wrong
                    )
                next_context = self.make_ctx(
                    pnl=pnl,
                    trade_duration=1,
                    idle_duration=0,
                    max_unrealized_profit=pnl,
                    min_unrealized_profit=pnl,
                    position=side,
                    action=Actions.Neutral,
                )
                result = calculate_reward_with_defaults(
                    context, params, terminated=True, next_context=next_context
                )
                self.assertTrue(result.terminal_liquidation)
                self.assertAlmostEqualFloat(
                    result.total, PARAMS.BASE_FACTOR * pnl, tolerance=TOLERANCE.IDENTITY_STRICT
                )
                self.assertEqual(result.exit_pnl, pnl)

    def test_neutral_terminal_closes_stored_potential(self):
        context = reward_space_analysis.RewardContext(
            current_pnl=0.0,
            trade_duration=0,
            idle_duration=2,
            max_unrealized_profit=0.0,
            min_unrealized_profit=0.0,
            position=Positions.Neutral,
            action=Actions.Neutral,
        )
        for enabled in (False, True):
            params = self.base_params(
                hold_potential_enabled=enabled,
                potential_gamma=0.8,
                exit_potential_mode="retain_previous",
                entry_additive_enabled=False,
                exit_additive_enabled=False,
            )
            ongoing = reward_space_analysis.calculate_reward(
                context,
                params,
                100.0,
                0.03,
                2.0,
                short_allowed=True,
                action_masking=False,
                prev_potential=0.25,
                terminated=False,
            )
            terminal = reward_space_analysis.calculate_reward(
                context,
                params,
                100.0,
                0.03,
                2.0,
                short_allowed=True,
                action_masking=False,
                prev_potential=0.25,
                terminated=True,
            )
            self.assertAlmostEqualFloat(
                ongoing.next_potential, 0.25, tolerance=TOLERANCE.GENERIC_EQ
            )
            self.assertAlmostEqualFloat(
                terminal.next_potential, 0.0, tolerance=TOLERANCE.GENERIC_EQ
            )
            self.assertAlmostEqualFloat(
                terminal.reward_shaping, -0.25 if enabled else 0.0, tolerance=TOLERANCE.GENERIC_EQ
            )
            self.assertAlmostEqualFloat(
                ongoing.reward_shaping, -0.05 if enabled else 0.0, tolerance=TOLERANCE.GENERIC_EQ
            )
            self.assertAlmostEqualFloat(
                ongoing.total - ongoing.base_reward,
                -0.05 if enabled else 0.0,
                tolerance=TOLERANCE.GENERIC_EQ,
            )
            self.assertAlmostEqualFloat(
                terminal.pbrs_delta, terminal.reward_shaping, tolerance=TOLERANCE.GENERIC_EQ
            )
            self.assertAlmostEqualFloat(
                terminal.total - ongoing.total,
                -0.20 if enabled else 0.0,
                tolerance=TOLERANCE.GENERIC_EQ,
            )
            self.assertEqual(terminal.entry_additive + terminal.exit_additive, 0.0)

    def test_idle_clock_runs_past_threshold_and_hazard_saturates(self):
        from reward_space_analysis import _SAMPLE_DURATION_HAZARD_MAX_PROBABILITY

        params = self.base_params(max_trade_duration_candles=100, max_idle_duration_candles=2)
        df = simulate_samples(
            params=params,
            num_samples=400,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        over = df[df["idle_duration"] > params["max_idle_duration_candles"]]
        self.assertFalse(over.empty, "idle clock must keep counting past its threshold")
        self.assertTrue(
            (
                over["sample_entry_prob"]
                >= _SAMPLE_DURATION_HAZARD_MAX_PROBABILITY - TOLERANCE.IDENTITY_RELAXED
            ).all(),
            "entry hazard must saturate once the clock exceeds the threshold",
        )
        within = df[df["idle_duration"].between(1, params["max_idle_duration_candles"])]
        self.assertTrue(
            (
                within["sample_entry_prob"]
                < _SAMPLE_DURATION_HAZARD_MAX_PROBABILITY - TOLERANCE.IDENTITY_RELAXED
            ).all()
        )
        stretched = df["idle_duration"] / params["max_idle_duration_candles"]
        self.assertLess((df["idle_ratio"] - stretched).abs().max(), TOLERANCE.IDENTITY_STRICT)
        self.assertTrue((df["idle_ratio"] > 1.0).any())

    def test_simulate_durations_match_runtime_step(self):
        """Every in-position candle advances duration, including an immediate exit."""
        df = simulate_samples(
            params=self.base_params(max_trade_duration_candles=100),
            num_samples=200,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        expected_duration = 0
        for row in df.itertuples():
            if row.position != Positions.Neutral.value:
                expected_duration += 1
            else:
                expected_duration = 0
            self.assertEqual(row.trade_duration, expected_duration)

    def test_synthetic_exit_reward_includes_fee_adjusted_entry_pnl(self):
        params = self.base_params(
            unrealized_pnl=False,
            max_trade_duration_candles=100,
            entry_fee_rate=0.0015,
            exit_fee_rate=0.0015,
            exit_attenuation_mode="linear",
            exit_plateau=False,
            hold_potential_enabled=False,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
        )
        actions = [
            (Actions.Long_enter, 1.0, 0.0, 0.0),
            (Actions.Neutral, 0.0, 0.0, 1.0),
            (Actions.Long_exit, 0.0, 1.0, 0.0),
        ]
        with (
            patch.object(reward_space_analysis, "_sample_action", side_effect=actions),
            patch.object(
                reward_space_analysis.random.Random, "gauss", side_effect=[0.02, -0.01, 0.0]
            ),
        ):
            df = simulate_samples(
                params=params,
                num_samples=3,
                seed=SEEDS.BASE,
                base_factor=PARAMS.BASE_FACTOR,
                profit_aim=PARAMS.PROFIT_AIM,
                risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                max_duration_ratio=2.0,
                trading_mode="futures",
                pnl_base_std=PARAMS.PNL_STD,
                pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
            )

        entry_pnl = 1.0 / ((1.0 + params["entry_fee_rate"]) * (1.0 + params["exit_fee_rate"])) - 1.0
        peak_pnl = float(df.iloc[0]["next_pnl"])
        exit_row = df.iloc[-1]
        pnl = float(exit_row["pnl"])
        self.assertLess(entry_pnl, 0.0)
        self.assertGreater(peak_pnl, pnl)
        self.assertGreater(pnl, 0.0)
        efficiency = 1.0 + params["efficiency_weight"] * (
            (pnl - entry_pnl) / (peak_pnl - entry_pnl) - params["efficiency_center"]
        )
        duration_ratio = float(exit_row["trade_duration"]) / params["max_trade_duration_candles"]
        expected = (
            pnl
            * params["base_factor"]
            / (1.0 + params["exit_linear_slope"] * duration_ratio)
            * efficiency
        )
        self.assertAlmostEqualFloat(
            float(exit_row["reward_exit"]),
            expected,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            rtol=TOLERANCE.RELATIVE,
        )

    def test_synthetic_fee_loss_extrema_match_retained_pnl(self):
        for direction in ("long", "short"):
            for transformed in (False, True):
                with self.subTest(direction=direction, transformed=transformed):
                    params = self.base_params(
                        entry_fee_rate=0.1,
                        exit_fee_rate=0.1,
                        unrealized_pnl=transformed,
                        max_trade_duration_candles=1,
                        win_reward_factor=0.0,
                        exit_plateau=False,
                        hold_potential_enabled=False,
                        exit_linear_slope=0.0,
                        entry_additive_enabled=False,
                        exit_additive_enabled=False,
                    )
                    enter = Actions.Long_enter if direction == "long" else Actions.Short_enter
                    exit_action = Actions.Long_exit if direction == "long" else Actions.Short_exit
                    # Cancel the simulator's directional drift to keep both marks flat.
                    innovation = -0.001 if direction == "long" else 0.001
                    with (
                        patch.object(
                            reward_space_analysis,
                            "_sample_action",
                            side_effect=[(enter, 1.0, 0.0, 0.0), (exit_action, 0.0, 1.0, 0.0)],
                        ),
                        patch.object(
                            reward_space_analysis.random.Random,
                            "gauss",
                            side_effect=[innovation, 0.0],
                        ),
                    ):
                        samples = simulate_samples(
                            num_samples=2,
                            seed=SEEDS.BASE,
                            params=params,
                            base_factor=PARAMS.BASE_FACTOR,
                            profit_aim=PARAMS.PROFIT_AIM,
                            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                            max_duration_ratio=2.0,
                            trading_mode="futures",
                            pnl_base_std=PARAMS.PNL_STD,
                            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
                        )

                    fees = (1.0 + params["entry_fee_rate"]) * (1.0 + params["exit_fee_rate"])
                    entry_pnl = 1.0 / fees - 1.0 if direction == "long" else 1.0 - fees
                    expected_pnl = (
                        entry_pnl * math.tanh(params["pnl_amplification_sensitivity"])
                        if transformed
                        else entry_pnl
                    )
                    self.assertLess(expected_pnl, -0.15)
                    first, exit_row = samples.iloc[0], samples.iloc[1]
                    self.assertAlmostEqual(float(first["next_pnl"]), expected_pnl, places=9)
                    self.assertAlmostEqual(float(exit_row["exit_pnl"]), expected_pnl, places=9)
                    efficiency = (
                        1.0 + params["efficiency_weight"] * (params["efficiency_center"] - 1.0)
                        if transformed
                        else 1.0
                    )
                    self.assertAlmostEqual(
                        float(exit_row["reward_exit"]),
                        expected_pnl * params["base_factor"] * efficiency,
                        places=8,
                    )

    def test_synthetic_high_fee_winner_retains_profitable_mark(self):
        """Keep favorable retained PnL and exit reward positive with high fees.

        **Invariant:** pbrs-synthetic-profitable-mark-133
        """
        for direction, innovation in (("long", 0.299), ("short", -0.299)):
            for flat_first in (False, True):
                with self.subTest(direction=direction, flat_first=flat_first):
                    params = self.base_params(
                        unrealized_pnl=True,
                        entry_fee_rate=0.1,
                        exit_fee_rate=0.1,
                        max_trade_duration_candles=1,
                    )
                    enter = Actions.Long_enter if direction == "long" else Actions.Short_enter
                    exit_action = Actions.Long_exit if direction == "long" else Actions.Short_exit
                    actions = [(enter, 1.0, 0.0, 0.0)]
                    # The directional drift completes a 30% favorable market move.
                    innovations = [innovation]
                    if flat_first:
                        actions.append((Actions.Neutral, 0.0, 0.0, 1.0))
                        innovations = [-0.001 if direction == "long" else 0.001, innovation]
                    actions.append((exit_action, 0.0, 1.0, 0.0))
                    innovations.append(0.0)
                    with (
                        patch.object(reward_space_analysis, "_sample_action", side_effect=actions),
                        patch.object(
                            reward_space_analysis.random.Random,
                            "gauss",
                            side_effect=innovations,
                        ),
                    ):
                        samples = simulate_samples(
                            num_samples=len(actions),
                            seed=SEEDS.BASE,
                            params=params,
                            base_factor=PARAMS.BASE_FACTOR,
                            profit_aim=PARAMS.PROFIT_AIM,
                            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                            max_duration_ratio=2.0,
                            trading_mode="futures",
                            pnl_base_std=PARAMS.PNL_STD,
                            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
                        )
                    if flat_first:
                        self.assertLess(float(samples.iloc[0]["next_pnl"]), 0.0)
                    self.assertGreater(float(samples.iloc[-2]["next_pnl"]), 0.0)
                    self.assertGreater(float(samples.iloc[-1]["exit_pnl"]), 0.0)
                    self.assertGreater(float(samples.iloc[-1]["reward_exit"]), 0.0)

    def test_synthetic_high_fee_short_boundary_rejects_real_excess(self):
        """Accept rounding at the fee bound but reject a material loss beyond it.

        **Invariant:** pbrs-synthetic-fee-boundary-134
        """
        params = self.base_params(
            entry_fee_rate=0.1,
            exit_fee_rate=0.1,
            max_trade_duration_candles=1,
        )
        with (
            patch.object(
                reward_space_analysis,
                "_sample_action",
                side_effect=[
                    (Actions.Neutral, 0.0, 0.0, 1.0),
                    (Actions.Short_enter, 1.0, 0.0, 0.0),
                    (Actions.Short_exit, 0.0, 1.0, 0.0),
                ],
            ),
            patch.object(
                reward_space_analysis.random.Random,
                "gauss",
                # Neutral move sets entry price to 1.03; next move cancels short drift.
                side_effect=[0.03, 0.001, 0.0],
            ),
        ):
            samples = simulate_samples(
                num_samples=3,
                seed=SEEDS.BASE,
                params=params,
                base_factor=PARAMS.BASE_FACTOR,
                profit_aim=PARAMS.PROFIT_AIM,
                risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                max_duration_ratio=2.0,
                trading_mode="futures",
                pnl_base_std=PARAMS.PNL_STD,
                pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
            )
        fee_factor = (1.0 + params["entry_fee_rate"]) * (1.0 + params["exit_fee_rate"])
        self.assertAlmostEqual(float(samples.iloc[-1]["pnl"]), 1.0 - fee_factor, places=12)
        beyond_bound = samples.copy()
        beyond_bound.loc[beyond_bound.index[-1], "pnl"] = 1.0 - fee_factor - 0.001
        with self.assertRaisesRegex(AssertionError, "extreme PnL"):
            reward_space_analysis._validate_simulation_invariants(beyond_bound, params)

    def test_unrealized_pnl_retains_sampled_market_path_after_candidate_cap(self):
        """Keep distinct market paths after their first retained PnL is capped.

        **Invariant:** pbrs-synthetic-latent-price-135
        """
        params = self.base_params(unrealized_pnl=True, max_trade_duration_candles=1)
        actions = [
            (Actions.Long_enter, 1.0, 0.0, 0.0),
            (Actions.Neutral, 0.0, 0.0, 1.0),
            (Actions.Long_exit, 0.0, 1.0, 0.0),
        ]

        def sample(first_return: float) -> pd.DataFrame:
            with (
                patch.object(reward_space_analysis, "_sample_action", side_effect=actions),
                patch.object(
                    reward_space_analysis.random.Random,
                    "gauss",
                    # Both first candidates clip at +0.15; the following move is -30%.
                    side_effect=[first_return, -0.301, 0.0],
                ),
            ):
                return simulate_samples(
                    num_samples=len(actions),
                    seed=SEEDS.BASE,
                    params=params,
                    base_factor=PARAMS.BASE_FACTOR,
                    profit_aim=PARAMS.PROFIT_AIM,
                    risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                    max_duration_ratio=2.0,
                    trading_mode="futures",
                    pnl_base_std=PARAMS.PNL_STD,
                    pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
                )

        lower_price = sample(0.599)
        higher_price = sample(0.949)
        self.assertAlmostEqual(
            float(lower_price.iloc[0]["next_pnl"]), float(higher_price.iloc[0]["next_pnl"])
        )
        self.assertGreater(float(lower_price.iloc[1]["next_pnl"]), 0.0)
        self.assertGreater(
            float(higher_price.iloc[1]["next_pnl"]),
            float(lower_price.iloc[1]["next_pnl"]),
        )

    def test_unrealized_pnl_uses_each_sampled_market_move(self):
        """Later Gaussian innovations affect later retained PnL without becoming extrema."""
        params = self.base_params(
            unrealized_pnl=True,
            max_trade_duration_candles=100,
            entry_fee_rate=0.0,
            exit_fee_rate=0.0,
        )
        actions = [
            (Actions.Long_enter, 1.0, 0.0, 0.0),
            (Actions.Neutral, 0.0, 0.0, 0.0),
            (Actions.Neutral, 0.0, 0.0, 0.0),
            (Actions.Long_exit, 0.0, 1.0, 0.0),
        ]

        def run(second_return: float) -> pd.DataFrame:
            with (
                patch.object(reward_space_analysis, "_sample_action", side_effect=actions),
                patch.object(
                    reward_space_analysis.random.Random,
                    "gauss",
                    side_effect=[0.02, second_return, 0.0, 0.0],
                ),
            ):
                return simulate_samples(
                    params=params,
                    num_samples=4,
                    seed=SEEDS.BASE,
                    base_factor=PARAMS.BASE_FACTOR,
                    profit_aim=PARAMS.PROFIT_AIM,
                    risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                    max_duration_ratio=2.0,
                    trading_mode="futures",
                    pnl_base_std=PARAMS.PNL_STD,
                    pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
                )

        baseline = run(0.0)
        changed = run(0.03)
        for column in ("action", "position", "trade_duration"):
            self.assertTrue(baseline[column].equals(changed[column]))
        self.assertAlmostEqualFloat(
            float(baseline.iloc[0]["next_pnl"]),
            float(changed.iloc[0]["next_pnl"]),
            tolerance=TOLERANCE.IDENTITY_STRICT,
        )
        self.assertFalse(
            np.isclose(
                float(baseline.iloc[1]["next_pnl"]),
                float(changed.iloc[1]["next_pnl"]),
                atol=TOLERANCE.IDENTITY_STRICT,
                rtol=0.0,
            )
        )

    def test_unrealized_pnl_mode_shapes_hold_trajectory(self):
        """The flag derives hold prices from a target PnL instead of only feeding Phi."""
        params = self.base_params(
            hold_potential_enabled=True,
            exit_potential_mode="non_canonical",
            max_trade_duration_candles=100,
            unrealized_pnl=True,
            entry_fee_rate=0.0015,
            exit_fee_rate=0.0015,
        )
        df = simulate_samples(
            params=params,
            num_samples=400,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        retained = df.loc[
            df["next_position"].isin([Positions.Long.value, Positions.Short.value]),
            "next_pnl",
        ]
        self.assertFalse(retained.empty)
        derivable = retained[retained.abs() > TOLERANCE.IDENTITY_STRICT]
        self.assertGreater(len(derivable), 0, "synthetic holds must accrue target PnL")
        self.assertTrue((derivable > 0.0).any(), "market innovations must permit profitable PnL")
        self.assertTrue((derivable < 0.0).any(), "market innovations must permit losing PnL")
        self.assertTrue((derivable.abs() <= 0.15).all())
        replay = simulate_samples(
            params=params,
            num_samples=400,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        self.assertTrue(replay["next_pnl"].equals(df["next_pnl"]))

    def test_unrealized_pnl_exit_rewards_include_fill_and_retained_extrema(self):
        """The fee-adjusted fill and retained prices determine exit efficiency."""
        params = self.base_params(
            unrealized_pnl=True,
            max_trade_duration_candles=100,
            entry_fee_rate=0.0015,
            exit_fee_rate=0.0015,
            exit_attenuation_mode="linear",
            exit_plateau=False,
            hold_potential_enabled=False,
        )
        df = simulate_samples(
            params=params,
            num_samples=400,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )

        max_unrealized = -np.inf
        min_unrealized = np.inf
        checked_exits = 0
        risk_reward_ratio = float(
            params.get("risk_reward_ratio", params.get("rr", PARAMS.RISK_REWARD_RATIO))
        )
        pnl_target = float(params.get("profit_aim", PARAMS.PROFIT_AIM)) * risk_reward_ratio
        base_factor = float(params.get("base_factor", PARAMS.BASE_FACTOR))
        min_range = max(
            INTERNAL_GUARDS["efficiency_min_range_epsilon"],
            INTERNAL_GUARDS["efficiency_min_range_fraction"] * pnl_target,
        )

        for row in df.itertuples():
            position = Positions(row.position)
            action = Actions(row.action)
            if position == Positions.Neutral and action in (
                Actions.Long_enter,
                Actions.Short_enter,
            ):
                fee_factor = (1.0 + params["entry_fee_rate"]) * (1.0 + params["exit_fee_rate"])
                entry_pnl = (
                    1.0 / fee_factor - 1.0 if action == Actions.Long_enter else 1.0 - fee_factor
                )
                max_unrealized = min_unrealized = entry_pnl

            if position in (Positions.Long, Positions.Short) and action in (
                Actions.Long_exit,
                Actions.Short_exit,
            ):
                pnl = float(row.pnl)
                duration_ratio = row.trade_duration / params["max_trade_duration_candles"]
                time_coefficient = 1.0 / (1.0 + params["exit_linear_slope"] * duration_ratio)
                pnl_coefficient = 1.0
                pnl_ratio = pnl / pnl_target
                if pnl_ratio > 1.0:
                    pnl_coefficient += params["win_reward_factor"] * math.tanh(
                        params["pnl_amplification_sensitivity"] * (pnl_ratio - 1.0)
                    )
                else:
                    loss_threshold = pnl_target / risk_reward_ratio
                    if pnl < -loss_threshold:
                        loss_ratio = abs(pnl) / loss_threshold
                        pnl_coefficient += (
                            params["win_reward_factor"]
                            * risk_reward_ratio
                            * math.tanh(
                                params["pnl_amplification_sensitivity"] * (loss_ratio - 1.0)
                            )
                        )

                high = max(max_unrealized, pnl)
                low = min(min_unrealized, pnl)
                efficiency = 1.0
                if high - low >= min_range and not np.isclose(pnl, 0.0):
                    ratio = (pnl - low) / (high - low)
                    if pnl > 0.0:
                        efficiency += params["efficiency_weight"] * (
                            ratio - params["efficiency_center"]
                        )
                    else:
                        efficiency += params["efficiency_weight"] * (
                            params["efficiency_center"] - ratio
                        )
                expected = pnl * base_factor * time_coefficient * pnl_coefficient * efficiency
                self.assertAlmostEqualFloat(
                    row.reward_exit,
                    expected,
                    tolerance=TOLERANCE.IDENTITY_RELAXED,
                    rtol=TOLERANCE.RELATIVE,
                )
                checked_exits += 1

            next_position = Positions(row.next_position)
            if next_position in (Positions.Long, Positions.Short):
                max_unrealized = max(max_unrealized, row.next_pnl)
                min_unrealized = min(min_unrealized, row.next_pnl)
            else:
                max_unrealized = min_unrealized = 0.0

        self.assertGreater(checked_exits, 0)

    def test_canonical_report_rejects_offsetting_observed_additives(self):
        """Offsetting non-zero additives cannot certify a canonical trajectory."""
        df = simulate_samples(
            params=self.base_params(
                exit_potential_mode="canonical",
                entry_additive_enabled=False,
                exit_additive_enabled=False,
                hold_potential_enabled=True,
            ),
            num_samples=40,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        df["reward_entry_additive"] = np.tile([1.0, -1.0], len(df) // 2)
        out_dir = self.output_path / "canonical_observed_additives"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        content = (out_dir / "statistical_analysis.md").read_text(encoding="utf-8")
        self.assertIn("| Invariance Status | Not verified |", content)
        self.assertIn("reward_entry_additive contains non-zero values", content)
        self.assertIn("| Σ Entry Additive | 0.000000 |", content)

    def test_report_rejects_invalid_exit_mode_provenance(self):
        """Invalid imported mode metadata cannot certify canonical invariance."""
        df = simulate_samples(
            params=self.base_params(
                exit_potential_mode="canonical",
                entry_additive_enabled=False,
                exit_additive_enabled=False,
                hold_potential_enabled=True,
            ),
            num_samples=40,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        df.attrs["reward_params"]["exit_potential_mode"] = "canoncial"
        out_dir = self.output_path / "invalid_exit_mode_provenance"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        content = (out_dir / "statistical_analysis.md").read_text(encoding="utf-8")
        self.assertIn("| Invariance Status | Not verified |", content)
        self.assertIn("invalid exit_potential_mode='canoncial'", content)
        self.assertIn("| Exit Potential Mode | canoncial |", content)
        self.assertIn("| Entry Additive Effective | unknown |", content)
        self.assertNotIn("Canonical: observed PBRS verified", content)

    def test_non_canonical_report_classifies_both_outputs(self):
        """Zero correction cannot certify a non-canonical potential mode."""
        df = simulate_samples(
            params=self.base_params(
                exit_potential_mode="retain_previous",
                hold_potential_enabled=True,
                entry_additive_enabled=False,
                exit_additive_enabled=False,
                max_trade_duration_candles=100,
            ),
            num_samples=200,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="futures",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        out_dir = self.output_path / "non_canonical_classifies_both"
        write_complete_statistical_analysis(
            df=df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.SAMPLE_SIZE_SMALL,
            ),
        )
        content = (out_dir / "statistical_analysis.md").read_text(encoding="utf-8")
        self.assertRegex(content, r"\| Invariance Status \| [^\n]*Non-canonical")
        self.assertRegex(content, r"PBRS Invariance\*\* - [^\n]*Non-canonical")


class TestPBRS(RewardSpaceTestBase):
    """PBRS mechanics tests (transforms, parameters, potentials, invariance)."""

    # ---------------- Potential transform mechanics ---------------- #

    def test_pbrs_progressive_release_decay_clamped(self):
        """Verify progressive_release decay clamps on a nonterminal exit.

        Tolerance rationale: IDENTITY_RELAXED used for discounted exit-potential checks
        due to accumulated errors from gamma discounting and potential calculations.
        """
        params = self.DEFAULT_PARAMS.copy()
        params.update(
            {
                "potential_gamma": DEFAULT_MODEL_REWARD_PARAMETERS["potential_gamma"],
                "exit_potential_mode": "progressive_release",
                "exit_potential_decay": 5.0,
                "hold_potential_enabled": True,
                "entry_additive_enabled": False,
                "exit_additive_enabled": False,
            }
        )
        current_pnl = 0.02
        current_dur = 0.5
        profit_aim = PARAMS.PROFIT_AIM
        prev_potential = _compute_hold_potential(
            current_pnl,
            profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_dur,
            PARAMS.RISK_REWARD_RATIO,
            params,
            PARAMS.BASE_FACTOR,
        )
        (
            _total_reward,
            reward_shaping,
            next_potential,
            _pbrs_delta,
            _entry_additive,
            _exit_additive,
        ) = apply_potential_shaping(
            base_reward=0.0,
            current_pnl=current_pnl,
            pnl_target=profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=current_dur,
            next_pnl=0.0,
            entry_pnl=0.0,
            next_duration_ratio=0.0,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=True,
            is_entry=False,
            prev_potential=prev_potential,
            params=params,
        )
        self.assertAlmostEqualFloat(next_potential, 0.0, tolerance=TOLERANCE.IDENTITY_RELAXED)
        self.assertAlmostEqualFloat(
            reward_shaping, -prev_potential, tolerance=TOLERANCE.IDENTITY_RELAXED
        )

    def test_spike_cancel_cancels_voluntary_exit_shaping(self):
        """Cancel shaping on a nonterminal exit, without claiming terminal invariance."""
        params = self.DEFAULT_PARAMS.copy()
        params.update(
            {
                "potential_gamma": 0.9,
                "exit_potential_mode": "spike_cancel",
                "hold_potential_enabled": True,
                "entry_additive_enabled": False,
                "exit_additive_enabled": False,
            }
        )
        current_pnl = 0.015
        current_dur = 0.4
        profit_aim = PARAMS.PROFIT_AIM
        prev_potential = _compute_hold_potential(
            current_pnl,
            profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_dur,
            PARAMS.RISK_REWARD_RATIO,
            params,
            PARAMS.BASE_FACTOR,
        )

        gamma = _get_potential_gamma(params)
        expected_next_potential = (
            prev_potential / gamma if gamma not in (0.0, None) else prev_potential
        )
        (
            _total_reward,
            reward_shaping,
            next_potential,
            _pbrs_delta,
            _entry_additive,
            _exit_additive,
        ) = apply_potential_shaping(
            base_reward=0.0,
            current_pnl=current_pnl,
            pnl_target=profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=current_dur,
            next_pnl=0.0,
            entry_pnl=0.0,
            next_duration_ratio=0.0,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=True,
            is_entry=False,
            prev_potential=prev_potential,
            params=params,
        )
        self.assertAlmostEqualFloat(
            next_potential, expected_next_potential, tolerance=TOLERANCE.IDENTITY_RELAXED
        )
        self.assertNearZero(reward_shaping, atol=TOLERANCE.IDENTITY_RELAXED)

    # ---------------- Invariance flags (simulate_samples) ---------------- #

    def test_zero_exit_modes_without_additives_match_verified_episode_flags(self):
        for mode in ("canonical", "non_canonical"):
            with self.subTest(mode=mode):
                params = self.base_params(
                    exit_potential_mode=mode,
                    entry_additive_enabled=False,
                    exit_additive_enabled=False,
                    hold_potential_enabled=True,
                    max_trade_duration_candles=100,
                )
                df = simulate_samples(
                    params=params,
                    num_samples=SCENARIOS.SAMPLE_SIZE_MEDIUM,
                    seed=SEEDS.BASE,
                    base_factor=PARAMS.BASE_FACTOR,
                    profit_aim=PARAMS.PROFIT_AIM,
                    risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                    max_duration_ratio=2.0,
                    trading_mode="margin",
                    pnl_base_std=PARAMS.PNL_STD,
                    pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
                )
                self.assertEqual(set(df["pbrs_invariant"]), {True})
                evidence = reward_space_analysis.verify_pbrs_trajectory(
                    df, _get_potential_gamma(params)
                )
                self.assertTrue(evidence["verified"], evidence["reason"])

    def test_progressive_release_is_not_classified_as_zero_exit_mode(self):
        """Residual-potential modes do not receive the zero-exit configuration flag."""

        params = self.base_params(
            exit_potential_mode="progressive_release",
            exit_potential_decay=0.25,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            hold_potential_enabled=True,
        )
        df = simulate_samples(
            params={**params, "max_trade_duration_candles": 100},
            num_samples=SCENARIOS.SAMPLE_SIZE_MEDIUM,
            seed=SEEDS.BASE,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="margin",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        unique_flags = set(df["pbrs_invariant"].unique().tolist())
        self.assertEqual(unique_flags, {False}, f"Unexpected invariant flags: {unique_flags}")

    # ---------------- Additives and canonical path mechanics ---------------- #

    def test_additive_components_disabled_return_zero(self):
        """Verifies entry/exit additives return zero when disabled."""
        params_entry = {"entry_additive_enabled": False, "entry_additive_ratio": 1.0}
        val_entry = _compute_entry_additive(
            0.5,
            PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            0.3,
            params_entry,
            PARAMS.BASE_FACTOR,
        )
        self.assertEqual(float(val_entry), 0.0)
        params_exit = {"exit_additive_enabled": False, "exit_additive_ratio": 1.0}
        val_exit = _compute_exit_additive(
            0.5,
            PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            0.3,
            params_exit,
            PARAMS.BASE_FACTOR,
        )
        self.assertEqual(float(val_exit), 0.0)

    def test_hold_potential_disabled_forces_zero_potential_on_entry(self):
        """hold_potential_enabled=False: entry sets Φ(next)=0 and no shaping."""
        params = self.base_params(
            hold_potential_enabled=False,
            exit_potential_mode="canonical",
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.93,
        )
        (
            total,
            reward_shaping,
            next_potential,
            pbrs_delta,
            entry_additive,
            exit_additive,
        ) = apply_potential_shaping(
            base_reward=0.25,
            current_pnl=0.0,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=0.0,
            next_pnl=0.01,
            entry_pnl=0.01,
            next_duration_ratio=0.0,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=False,
            is_entry=True,
            prev_potential=0.42,
            params=params,
        )
        self.assertPlacesEqual(next_potential, 0.0, places=TOLERANCE.DECIMAL_PLACES_STRICT)
        self.assertNearZero(reward_shaping, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(pbrs_delta, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(entry_additive, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(exit_additive, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertAlmostEqualFloat(
            total,
            0.25,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="Entry shaping must be suppressed when hold potential disabled",
        )

    def test_hold_potential_disabled_forces_zero_potential_on_hold(self):
        """hold_potential_enabled=False: hold sets Φ(next)=0 and no shaping."""
        params = self.base_params(
            hold_potential_enabled=False,
            exit_potential_mode="canonical",
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.93,
        )
        (
            total,
            reward_shaping,
            next_potential,
            pbrs_delta,
            _entry_additive,
            _exit_additive,
        ) = apply_potential_shaping(
            base_reward=-0.1,
            current_pnl=0.02,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=0.4,
            next_pnl=0.02,
            entry_pnl=0.02,
            next_duration_ratio=0.41,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=False,
            is_entry=False,
            prev_potential=0.5,
            params=params,
        )
        self.assertPlacesEqual(next_potential, 0.0, places=TOLERANCE.DECIMAL_PLACES_STRICT)
        self.assertNearZero(reward_shaping, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(pbrs_delta, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertAlmostEqualFloat(
            total,
            -0.1,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="Hold shaping must be suppressed when hold potential disabled",
        )

    def test_calculate_reward_preserves_potential_when_pbrs_disabled(self):
        """calculate_reward() preserves stored potential when PBRS is disabled."""
        params = self.base_params(
            hold_potential_enabled=False,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            exit_potential_mode="non_canonical",
        )
        ctx = self.make_ctx(position=Positions.Neutral, action=Actions.Neutral)

        prev_potential = 0.37
        breakdown = calculate_reward_with_defaults(ctx, params, prev_potential=prev_potential)

        self.assertAlmostEqualFloat(
            breakdown.prev_potential,
            prev_potential,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="prev_potential must be preserved when PBRS disabled",
        )
        self.assertAlmostEqualFloat(
            breakdown.next_potential,
            prev_potential,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="next_potential must equal prev_potential when PBRS disabled",
        )
        self.assertPlacesEqual(
            breakdown.reward_shaping, 0.0, places=TOLERANCE.DECIMAL_PLACES_STRICT
        )
        self.assertPlacesEqual(breakdown.pbrs_delta, 0.0, places=TOLERANCE.DECIMAL_PLACES_STRICT)
        self.assertAlmostEqualFloat(
            breakdown.total,
            breakdown.base_reward,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="PBRS disabled total must equal base_reward",
        )

    def test_invalid_exit_mode_warns_at_direct_and_simulation_boundaries(self):
        """Invalid direct modes warn once before canonical fallback can disable PBRS."""
        params = self.base_params(
            exit_potential_mode="unsupported",
            hold_potential_enabled=False,
            entry_additive_enabled=True,
            exit_additive_enabled=True,
        )
        context = self.make_ctx(position=Positions.Neutral, action=Actions.Neutral)
        warning_match = "unknown exit_potential_mode 'unsupported'.*falling back to 'canonical'"

        with pytest.warns(
            reward_space_analysis.RewardDiagnosticsWarning, match=warning_match
        ) as direct_warnings:
            breakdown = calculate_reward_with_defaults(context, params)

        self.assertEqual(len(direct_warnings), 1)
        self.assertNearZero(breakdown.reward_shaping, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(breakdown.entry_additive, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(breakdown.exit_additive, atol=TOLERANCE.IDENTITY_STRICT)

        with pytest.warns(
            reward_space_analysis.RewardDiagnosticsWarning, match=warning_match
        ) as simulation_warnings:
            simulated = simulate_samples(
                params=params,
                num_samples=4,
                seed=SEEDS.BASE,
                base_factor=PARAMS.BASE_FACTOR,
                profit_aim=PARAMS.PROFIT_AIM,
                risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                max_duration_ratio=2.0,
                trading_mode="futures",
                pnl_base_std=PARAMS.PNL_STD,
                pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
            )

        self.assertEqual(len(simulation_warnings), 1)
        self.assertEqual(simulated.attrs["reward_params"]["exit_potential_mode"], "unsupported")

    def test_exit_potential_canonical(self):
        """Verifies canonical exit resets potential (no params mutation)."""
        params = self.base_params(
            exit_potential_mode="canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
        )
        params_before = dict(params)

        base_reward = 0.25
        current_pnl = 0.05
        current_duration_ratio = 0.4
        next_pnl = 0.0
        next_duration_ratio = 0.0
        total, shaping, next_potential, _pbrs_delta, _entry_additive, _exit_additive = (
            apply_potential_shaping(
                base_reward=base_reward,
                current_pnl=current_pnl,
                pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
                current_duration_ratio=current_duration_ratio,
                next_pnl=next_pnl,
                entry_pnl=next_pnl,
                next_duration_ratio=next_duration_ratio,
                risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                base_factor=PARAMS.BASE_FACTOR,
                is_exit=True,
                is_entry=False,
                prev_potential=0.789,
                params=params,
            )
        )

        self.assertEqual(params, params_before, "apply_potential_shaping must not mutate params")
        self.assertPlacesEqual(next_potential, 0.0, places=TOLERANCE.DECIMAL_PLACES_STRICT)
        self.assertAlmostEqual(shaping, -0.789, delta=TOLERANCE.IDENTITY_RELAXED)
        residual = total - base_reward - shaping
        self.assertAlmostEqual(residual, 0.0, delta=TOLERANCE.IDENTITY_RELAXED)
        self.assertFinite(float(total), name="total")

    def test_canonical_mode_suppresses_additives_even_if_enabled(self):
        """Verifies canonical mode forces entry/exit additive terms to zero."""
        params = self.base_params(
            exit_potential_mode="canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=True,
            exit_additive_enabled=True,
            entry_additive_ratio=10.0,
            exit_additive_ratio=10.0,
        )

        (
            _total_entry,
            _shaping_entry,
            _next_potential_entry,
            _pbrs_delta_entry,
            entry_additive,
            exit_additive_entry,
        ) = apply_potential_shaping(
            base_reward=0.0,
            current_pnl=0.0,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=0.0,
            next_pnl=0.02,
            entry_pnl=0.02,
            next_duration_ratio=0.0,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=False,
            is_entry=True,
            prev_potential=0.0,
            params=params,
        )
        self.assertNearZero(entry_additive, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(exit_additive_entry, atol=TOLERANCE.IDENTITY_STRICT)

        current_pnl = 0.02
        current_dur = 0.5
        profit_aim = PARAMS.PROFIT_AIM
        prev_potential = _compute_hold_potential(
            current_pnl,
            profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_dur,
            PARAMS.RISK_REWARD_RATIO,
            params,
            PARAMS.BASE_FACTOR,
        )

        (
            _total_exit,
            _shaping_exit,
            _next_potential_exit,
            _pbrs_delta_exit,
            entry_additive_exit,
            exit_additive,
        ) = apply_potential_shaping(
            base_reward=0.0,
            current_pnl=current_pnl,
            pnl_target=profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=current_dur,
            next_pnl=0.0,
            entry_pnl=0.0,
            next_duration_ratio=0.0,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=True,
            is_entry=False,
            prev_potential=prev_potential,
            params=params,
        )

        self.assertNearZero(entry_additive_exit, atol=TOLERANCE.IDENTITY_STRICT)
        self.assertNearZero(exit_additive, atol=TOLERANCE.IDENTITY_STRICT)

    def test_canonical_sweep_does_not_require_param_enforcement(self):
        """Verifies canonical sweep runs without mutating params."""
        params = self.base_params(
            exit_potential_mode="canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
        )
        params_before = dict(params)
        terminal_next_potentials, shaping_values = self._canonical_sweep(params)
        self.assertEqual(params, params_before)
        if terminal_next_potentials:
            self.assertTrue(all(abs(p) < PBRS.TERMINAL_TOL for p in terminal_next_potentials))
        max_abs = max(abs(v) for v in shaping_values) if shaping_values else 0.0
        self.assertLessEqual(max_abs, PBRS.MAX_ABS_SHAPING)

    def test_progressive_release_negative_decay_clamped(self):
        """Verifies negative decay clamping: next potential equals last potential."""
        params = self.base_params(
            exit_potential_mode="progressive_release",
            exit_potential_decay=-0.75,
            hold_potential_enabled=True,
        )
        prev_potential = 0.42
        total, shaping, next_potential, _pbrs_delta, _entry_additive, _exit_additive = (
            apply_potential_shaping(
                base_reward=0.0,
                current_pnl=0.0,
                pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
                current_duration_ratio=0.0,
                next_pnl=0.0,
                entry_pnl=0.0,
                next_duration_ratio=0.0,
                risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                base_factor=PARAMS.BASE_FACTOR,
                is_exit=True,
                prev_potential=prev_potential,
                params=params,
            )
        )
        self.assertPlacesEqual(
            next_potential, prev_potential, places=TOLERANCE.DECIMAL_PLACES_STRICT
        )
        gamma = _get_potential_gamma(params)
        # PBRS shaping Δ = γ·Φ(next) - Φ(prev). Here Φ(next)=Φ(prev) since decay clamps to 0.
        self.assertLessEqual(
            abs(shaping - ((gamma - 1.0) * prev_potential)),
            TOLERANCE.GENERIC_EQ,
        )
        self.assertPlacesEqual(total, shaping, places=TOLERANCE.DECIMAL_PLACES_STRICT)

    def test_potential_gamma_nan_fallback(self):
        """Verifies potential_gamma=NaN fallback to default value."""
        base_params_dict = self.base_params()
        default_gamma = _get_potential_gamma(base_params_dict)
        params_nan = self.base_params(potential_gamma=np.nan, hold_potential_enabled=True)
        res_nan = apply_potential_shaping(
            base_reward=0.1,
            current_pnl=0.03,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=0.2,
            next_pnl=0.035,
            entry_pnl=0.035,
            next_duration_ratio=0.25,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=False,
            prev_potential=0.0,
            params=params_nan,
        )
        params_ref = self.base_params(potential_gamma=default_gamma, hold_potential_enabled=True)
        res_ref = apply_potential_shaping(
            base_reward=0.1,
            current_pnl=0.03,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=0.2,
            next_pnl=0.035,
            entry_pnl=0.035,
            next_duration_ratio=0.25,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=False,
            prev_potential=0.0,
            params=params_ref,
        )
        self.assertLess(
            abs(res_nan[1] - res_ref[1]),
            TOLERANCE.IDENTITY_RELAXED,
            "Unexpected shaping difference under gamma NaN fallback",
        )
        self.assertLess(
            abs(res_nan[0] - res_ref[0]),
            TOLERANCE.IDENTITY_RELAXED,
            "Unexpected total difference under gamma NaN fallback",
        )

    def test_calculate_reward_entry_next_pnl_fee_aware(self):
        """calculate_reward() entry PBRS uses fee-aware next_pnl estimate."""
        params = self.base_params(
            exit_potential_mode="non_canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.9,
            entry_fee_rate=0.001,
            exit_fee_rate=0.001,
        )

        for action in (Actions.Long_enter, Actions.Short_enter):
            ctx = self.make_ctx(
                position=Positions.Neutral, action=action, pnl=0.0, trade_duration=0
            )
            breakdown = calculate_reward_with_defaults(ctx, params, prev_potential=0.0)
            self.assertFinite(float(breakdown.next_potential), name="next_potential")
            # With any nonzero fees, immediate unrealized pnl should be negative.
            self.assertLess(
                breakdown.next_potential,
                0.0,
                f"Expected negative next_potential on entry for action={action}",
            )

    def test_fee_rates_are_clamped_to_parameter_bounds(self):
        """Fee clamping uses _PARAMETER_BOUNDS (max 0.1)."""
        cases = [
            ("entry_fee_rate", self.base_params(entry_fee_rate=999.0, exit_fee_rate=0.0)),
            ("exit_fee_rate", self.base_params(entry_fee_rate=0.0, exit_fee_rate=999.0)),
        ]

        for key, params in cases:
            pnl_clamped = _compute_unrealized_pnl_estimate(
                Positions.Long,
                entry_open=1.0,
                current_open=1.0,
                params=params,
            )
            pnl_expected = _compute_unrealized_pnl_estimate(
                Positions.Long,
                entry_open=1.0,
                current_open=1.0,
                params={**params, key: 0.1},
            )
            self.assertAlmostEqualFloat(
                pnl_clamped,
                pnl_expected,
                tolerance=TOLERANCE.IDENTITY_STRICT,
                msg=f"Expected {key} values above max to clamp to 0.1",
            )

    def test_unrealized_pnl_estimate_uses_division_for_exit_fee(self):
        """Exit fee uses division `open/(1+fee)`."""
        params = self.base_params(entry_fee_rate=0.0, exit_fee_rate=0.1)

        pnl_long = _compute_unrealized_pnl_estimate(
            Positions.Long,
            entry_open=1.0,
            current_open=1.0,
            params=params,
        )
        expected_pnl_long = (1.0 / 1.1 - 1.0) / 1.0
        self.assertAlmostEqualFloat(
            float(pnl_long),
            float(expected_pnl_long),
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="Long entry PnL mismatch for division-based exit fee",
        )

        pnl_short = _compute_unrealized_pnl_estimate(
            Positions.Short,
            entry_open=1.0,
            current_open=1.0,
            params=params,
        )
        expected_pnl_short = (1.0 / 1.1 - 1.0) / (1.0 / 1.1)
        self.assertAlmostEqualFloat(
            float(pnl_short),
            float(expected_pnl_short),
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="Short entry PnL mismatch for division-based exit fee",
        )

    def test_simulate_samples_initializes_pnl_on_entry(self):
        """First in-position candle includes fees and its duration-dependent drift."""
        params = self.base_params(
            exit_potential_mode="non_canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            entry_fee_rate=0.001,
            exit_fee_rate=0.001,
        )

        df = simulate_samples(
            num_samples=80,
            seed=1,
            params=params,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=1.0,
            trading_mode="futures",
            pnl_base_std=0.0,
            pnl_duration_vol_scale=0.0,
        )

        enter_pos = df.reset_index(drop=True)
        enter_mask = enter_pos["action"].to_numpy() == float(Actions.Long_enter.value)
        enter_positions = np.flatnonzero(enter_mask)
        self.assertGreater(len(enter_positions), 0, "Expected at least one Long_enter in sample")

        first_enter_pos = int(enter_positions[0])
        self.assertEqual(
            float(enter_pos.iloc[first_enter_pos]["position"]),
            float(Positions.Neutral.value),
            "Expected Neutral position on Long_enter row",
        )

        next_pos = first_enter_pos + 1
        self.assertLess(next_pos, len(enter_pos), "Sample must include post-entry step")
        self.assertEqual(
            float(enter_pos.iloc[next_pos]["position"]),
            float(Positions.Long.value),
            "Expected Long position immediately after Long_enter",
        )

        expected_pnl = _compute_unrealized_pnl_estimate(
            Positions.Long,
            entry_open=1.0,
            current_open=1.0 + 0.001 / params["max_trade_duration_candles"],
            params=params,
        )
        post_entry_pnl = float(enter_pos.iloc[next_pos]["pnl"])
        self.assertAlmostEqualFloat(
            post_entry_pnl,
            expected_pnl,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="Expected first in-position PnL to include fees and the first candle move",
        )

    def test_calculate_reward_hold_uses_current_duration_ratio(self):
        """calculate_reward() hold next_duration_ratio uses trade_duration."""
        params = self.base_params(
            exit_potential_mode="non_canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.9,
            base_factor=PARAMS.BASE_FACTOR,
        )

        trade_duration = 5
        max_trade_duration_candles = 10

        ctx = self.make_ctx(
            position=Positions.Long,
            action=Actions.Neutral,
            pnl=0.01,
            trade_duration=trade_duration,
        )

        breakdown = calculate_reward_with_defaults(
            ctx,
            {**params, "max_trade_duration_candles": max_trade_duration_candles},
            prev_potential=0.0,
        )

        expected_next_potential = _compute_hold_potential(
            pnl=ctx.current_pnl,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            duration_ratio=(trade_duration / max_trade_duration_candles),
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            params=params,
            base_factor=PARAMS.BASE_FACTOR,
        )
        self.assertAlmostEqualFloat(
            breakdown.next_potential,
            expected_next_potential,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            msg="Hold next_potential mismatch (duration ratio mismatch)",
        )

    # ---------------- Validation parameter batch & relaxed aggregation ---------------- #

    def test_validate_reward_parameters_batch_and_relaxed_aggregation(self):
        """Batch validate strict failures + relaxed multi-reason aggregation via helpers."""
        strict_failures = [
            build_validation_case({"potential_gamma": -0.2}, strict=True, expect_error=True),
            build_validation_case({"hold_potential_ratio": -5.0}, strict=True, expect_error=True),
        ]
        success_case = build_validation_case({}, strict=True, expect_error=False)
        relaxed_case = build_validation_case(
            {
                "potential_gamma": "not-a-number",
                "hold_potential_ratio": "-5.0",
                "max_idle_duration_candles": "nan",
            },
            strict=False,
            expect_error=False,
            expected_reason_substrings=[
                "non_numeric_reset",
                "numeric_coerce",
                "min=",
                "derived_default",
            ],
        )
        execute_validation_batch(
            self,
            [success_case, *strict_failures, relaxed_case],
            validate_reward_parameters,
        )
        params_relaxed = DEFAULT_MODEL_REWARD_PARAMETERS.copy()
        params_relaxed.update(
            {
                "potential_gamma": "not-a-number",
                "hold_potential_ratio": "-5.0",
                "max_idle_duration_candles": "nan",
            }
        )
        assert_relaxed_multi_reason_aggregation(
            self,
            validate_reward_parameters,
            params_relaxed,
            {
                "potential_gamma": ["non_numeric_reset"],
                "hold_potential_ratio": ["numeric_coerce", "min="],
                "max_idle_duration_candles": ["derived_default"],
            },
        )

    def test_native_integer_durations_preserve_exact_values(self):
        """Validation preserves exact duration values and adjustment metadata."""
        values = (
            2**53 + 1,
            np.int64(2**53 + 1),
            np.int64(2**63 - 1),
            np.uint64(2**64 - 1),
            2**200 + 1,
        )
        for key in ("max_trade_duration_candles", "max_idle_duration_candles"):
            for strict in (True, False):
                for value in values:
                    with self.subTest(key=key, strict=strict, value=value):
                        normalized, adjustments = validate_reward_parameters(
                            {key: value}, strict=strict
                        )
                        self.assertEqual(normalized[key], int(value))
                        if isinstance(value, np.integer):
                            self.assertEqual(adjustments[key]["adjusted"], int(value))

    def test_native_duration_bounds_precede_truncation(self):
        """Native floating durations truncate only after their bounds are checked."""
        values = [np.float32(3.75), np.float64(3.75)]
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            values.extend(
                [np.longdouble("9007199254740993.0"), np.longdouble("9007199254740993.5")]
            )
        for key, below_minimum, minimum in (
            ("max_trade_duration_candles", np.longdouble("0.5"), 1),
            ("max_idle_duration_candles", np.longdouble("-0.5"), 0),
        ):
            for value in values:
                for strict in (True, False):
                    with self.subTest(key=key, strict=strict, value=value):
                        normalized, _ = validate_reward_parameters({key: value}, strict=strict)
                        self.assertEqual(normalized[key], int(value))
            with self.subTest(key=key, below_minimum=below_minimum):
                with self.assertRaises(ValueError):
                    validate_reward_parameters({key: below_minimum}, strict=True)
                normalized, _ = validate_reward_parameters({key: below_minimum}, strict=False)
                self.assertEqual(normalized[key], minimum)

    def test_native_finite_gamma_clamps_the_public_reward(self):
        """Finite native discounts outside the domain use endpoints, not a fallback."""
        values = [(np.float64(2.0), 0.0), (np.float64(-1.0), -0.025)]
        if np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp:
            values.extend([(np.longdouble("1e400"), 0.0), (np.longdouble("-1e400"), -0.025)])
        context = reward_space_analysis.RewardContext(
            0.0, 0, 1, 0.0, 0.0, Positions.Neutral, Actions.Neutral
        )
        for gamma, expected_shaping in values:
            with self.subTest(gamma=gamma):
                params = self.base_params(
                    potential_gamma=gamma,
                    hold_potential_enabled=True,
                    exit_potential_mode="retain_previous",
                    idle_penalty_ratio=0.0,
                )
                with self.assertWarns(reward_space_analysis.RewardDiagnosticsWarning):
                    reward = reward_space_analysis.calculate_reward(
                        context,
                        params,
                        100.0,
                        0.03,
                        2.0,
                        short_allowed=True,
                        action_masking=True,
                        prev_potential=0.025,
                    )
                self.assertEqual(reward.reward_shaping, expected_shaping)
                self.assertEqual(reward.total, expected_shaping)

    def test_relaxed_native_gamma_clamps_before_reward_calculation(self):
        """Relaxed finite-native clamps reach the reward; strict validation still rejects."""
        values = [(np.float64(2.0), 1.0), (np.float64(-1.0), 0.0)]
        if np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp:
            values.extend([(np.longdouble("1e400"), 1.0), (np.longdouble("-1e400"), 0.0)])
        context = reward_space_analysis.RewardContext(
            0.0, 0, 1, 0.0, 0.0, Positions.Neutral, Actions.Neutral
        )
        for gamma, expected_gamma in values:
            with self.subTest(gamma=gamma):
                with self.assertRaises(ValueError):
                    validate_reward_parameters({"potential_gamma": gamma}, strict=True)
                normalized, adjustments = validate_reward_parameters(
                    {"potential_gamma": gamma}, strict=False
                )
                self.assertEqual(normalized["potential_gamma"], expected_gamma)
                self.assertEqual(adjustments["potential_gamma"]["adjusted"], expected_gamma)
                params = self.base_params(
                    **normalized,
                    hold_potential_enabled=True,
                    exit_potential_mode="retain_previous",
                    idle_penalty_ratio=0.0,
                )
                reward = reward_space_analysis.calculate_reward(
                    context,
                    params,
                    100.0,
                    0.03,
                    2.0,
                    short_allowed=True,
                    action_masking=True,
                    prev_potential=0.025,
                )
                self.assertEqual(reward.reward_shaping, expected_gamma * 0.025 - 0.025)

    def test_validate_reward_parameters_records_near_bound_clamps_exactly(self):
        """Relaxed validation applies near-bound clamps without approximate-equality suppression."""
        cases = (
            (-1e-12, 0.0, "min=0.0"),
            (1.0 + 1e-12, 1.0, "max=1.0"),
            ("-1e-12", 0.0, "numeric_coerce,min=0.0"),
        )
        for original, expected, expected_reason in cases:
            with self.subTest(original=original):
                params = DEFAULT_MODEL_REWARD_PARAMETERS.copy()
                params["potential_gamma"] = original

                sanitized, adjustments = validate_reward_parameters(params, strict=False)

                self.assertEqual(sanitized["potential_gamma"], expected)
                self.assertEqual(adjustments["potential_gamma"]["original"], original)
                self.assertEqual(adjustments["potential_gamma"]["adjusted"], expected)
                self.assertEqual(adjustments["potential_gamma"]["reason"], expected_reason)
                self.assertEqual(adjustments["potential_gamma"]["validation_mode"], "relaxed")

    def test_validate_reward_parameters_enforces_exit_potential_mode_choice(self):
        """Invalid exit-potential modes raise in strict mode and canonicalize in relaxed mode."""
        params = DEFAULT_MODEL_REWARD_PARAMETERS.copy()
        params["exit_potential_mode"] = "Canonical"

        with self.assertRaisesRegex(ValueError, "exit_potential_mode"):
            validate_reward_parameters(params, strict=True)

        sanitized, adjustments = validate_reward_parameters(params, strict=False)
        self.assertEqual(sanitized["exit_potential_mode"], "canonical")
        self.assertEqual(
            adjustments["exit_potential_mode"],
            {
                "original": "Canonical",
                "adjusted": "canonical",
                "reason": "invalid_choice",
                "validation_mode": "relaxed",
            },
        )

    def test_compute_pbrs_components_neutral_self_loop_retains_potential(self):
        """Neutral self-loops retain potential, mirroring the model."""
        params = self.base_params(hold_potential_enabled=True)
        prev_potential = 0.25
        components = reward_space_analysis.compute_pbrs_components(
            current_pnl=0.0,
            pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=0.0,
            next_pnl=0.0,
            next_duration_ratio=0.0,
            params=params,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            prev_potential=prev_potential,
            entry_pnl=0.0,
            next_position=Positions.Neutral,
        )
        gamma = reward_space_analysis._get_potential_gamma(params)
        self.assertEqual(components[1], prev_potential)
        self.assertAlmostEqual(components[2], gamma * prev_potential - prev_potential)
        self.assertEqual(components[3], 0.0)
        self.assertEqual(components[4], 0.0)

    def test_compute_pbrs_components_invalid_mode_falls_back_to_canonical(self):
        """Direct PBRS calls warn and suppress additives for an invalid mode."""
        params = self.base_params(
            exit_potential_mode="unsupported",
            hold_potential_enabled=True,
            entry_additive_enabled=True,
            exit_additive_enabled=True,
        )

        with self.assertWarnsRegex(
            reward_space_analysis.RewardDiagnosticsWarning,
            "unknown exit_potential_mode 'unsupported'.*falling back to 'canonical'",
        ):
            components = reward_space_analysis.compute_pbrs_components(
                current_pnl=0.02,
                pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
                current_duration_ratio=0.5,
                next_pnl=0.01,
                next_duration_ratio=0.6,
                params=params,
                base_factor=PARAMS.BASE_FACTOR,
                risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                prev_potential=0.25,
                entry_pnl=0.0,
                is_exit=True,
                is_entry=True,
            )

        self.assertEqual(components[1], 0.0)
        self.assertEqual(components[3], 0.0)
        self.assertEqual(components[4], 0.0)

    # ---------------- Exit potential mode comparisons ---------------- #

    def test_compute_exit_potential_mode_differences(self):
        """Exit potential modes: canonical vs spike_cancel shaping magnitude differences."""
        gamma = 0.93
        base_common = {
            "hold_potential_enabled": True,
            "potential_gamma": gamma,
            "entry_additive_enabled": False,
            "exit_additive_enabled": False,
            "hold_potential_ratio": 1.0,
        }
        ctx_pnl = 0.012
        ctx_dur_ratio = 0.3
        params_can = self.base_params(exit_potential_mode="canonical", **base_common)
        prev_phi = _compute_hold_potential(
            ctx_pnl,
            PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
            ctx_dur_ratio,
            PARAMS.RISK_REWARD_RATIO,
            params_can,
            PARAMS.BASE_FACTOR,
        )
        self.assertFinite(prev_phi, name="prev_phi")
        next_phi_can = _compute_exit_potential(prev_phi, params_can, gamma)
        self.assertAlmostEqualFloat(
            next_phi_can,
            0.0,
            tolerance=TOLERANCE.IDENTITY_STRICT,
            msg="Canonical exit must zero potential",
        )
        canonical_delta = -prev_phi
        self.assertAlmostEqualFloat(
            canonical_delta,
            -prev_phi,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            msg="Canonical delta mismatch",
        )
        params_spike = self.base_params(exit_potential_mode="spike_cancel", **base_common)
        next_phi_spike = _compute_exit_potential(prev_phi, params_spike, gamma)
        shaping_spike = gamma * next_phi_spike - prev_phi
        self.assertNearZero(
            shaping_spike,
            atol=TOLERANCE.IDENTITY_RELAXED,
            msg="Spike cancel should nullify shaping delta",
        )
        self.assertGreaterEqual(
            abs(canonical_delta) + TOLERANCE.IDENTITY_STRICT,
            abs(shaping_spike),
            "Canonical shaping magnitude should exceed spike_cancel",
        )

    def test_exit_step_shaping_matches_exit_step_rules(self):
        """Exit step: shaping uses stored prev_potential.

        For canonical mode, next_potential must be 0 and shaping_delta = -prev_potential.
        """

        params = self.base_params(
            exit_potential_mode="canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.94,
        )
        prev_potential = 0.42
        current_pnl = 0.02
        current_dur = 0.5
        profit_aim = PARAMS.PROFIT_AIM
        (
            _total_reward,
            reward_shaping,
            next_potential,
            pbrs_delta,
            _entry_additive,
            _exit_additive,
        ) = apply_potential_shaping(
            base_reward=0.0,
            current_pnl=current_pnl,
            pnl_target=profit_aim * PARAMS.RISK_REWARD_RATIO,
            current_duration_ratio=current_dur,
            next_pnl=0.0,
            entry_pnl=0.0,
            next_duration_ratio=0.0,
            base_factor=PARAMS.BASE_FACTOR,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            is_exit=True,
            is_entry=False,
            prev_potential=prev_potential,
            params=params,
        )
        self.assertPlacesEqual(next_potential, 0.0, places=TOLERANCE.DECIMAL_PLACES_STRICT)
        self.assertAlmostEqualFloat(
            reward_shaping,
            -prev_potential,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            msg="Canonical exit shaping should be -prev_potential",
        )
        self.assertAlmostEqualFloat(
            pbrs_delta,
            -prev_potential,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            msg="Canonical exit PBRS delta should be -prev_potential",
        )

    def test_invalid_action_still_applies_pbrs_shaping(self):
        """Invalid action penalties still flow through PBRS shaping."""

        params = self.base_params(
            max_trade_duration_candles=100,
            exit_potential_mode="canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.9,
            base_factor=PARAMS.BASE_FACTOR,
        )
        pnl_target = PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO
        ctx = self.make_ctx(
            pnl=0.02,
            trade_duration=10,
            idle_duration=0,
            max_unrealized_profit=0.03,
            min_unrealized_profit=0.01,
            position=Positions.Long,
            action=Actions.Short_exit,  # invalid for long
        )

        current_duration_ratio = ctx.trade_duration / params["max_trade_duration_candles"]
        prev_potential = _compute_hold_potential(
            ctx.current_pnl,
            pnl_target,
            current_duration_ratio,
            PARAMS.RISK_REWARD_RATIO,
            params,
            PARAMS.BASE_FACTOR,
        )

        self.assertNotEqual(prev_potential, 0.0)

        breakdown = calculate_reward_with_defaults(
            ctx, params, action_masking=False, prev_potential=prev_potential
        )

        expected_shaping = params["potential_gamma"] * prev_potential - prev_potential
        self.assertAlmostEqualFloat(
            breakdown.reward_shaping,
            expected_shaping,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            msg="Invalid actions should still produce PBRS shaping",
        )
        self.assertAlmostEqualFloat(
            breakdown.total,
            breakdown.invalid_penalty
            + breakdown.reward_shaping
            + breakdown.entry_additive
            + breakdown.exit_additive,
            tolerance=TOLERANCE.IDENTITY_RELAXED,
            msg="Total should decompose for invalid actions",
        )

    def test_simulate_samples_retains_signals_in_canonical_mode(self):
        """simulate_samples() is not drift-corrected; it must not force Σ shaping ~ 0."""

        params = self.base_params(
            exit_potential_mode="canonical",
            hold_potential_enabled=True,
            entry_additive_enabled=False,
            exit_additive_enabled=False,
            potential_gamma=0.92,
        )
        df = simulate_samples(
            params={**params, "max_trade_duration_candles": 120},
            num_samples=SCENARIOS.SAMPLE_SIZE_MEDIUM,
            seed=SEEDS.PBRS_TERMINAL,
            base_factor=PARAMS.BASE_FACTOR,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            max_duration_ratio=2.0,
            trading_mode="margin",
            pnl_base_std=PARAMS.PNL_STD,
            pnl_duration_vol_scale=PARAMS.PNL_DUR_VOL_SCALE,
        )
        abs_sum = float(df["reward_shaping"].abs().sum())
        self.assertFinite(abs_sum, name="abs_sum")
        self.assertLessEqual(float(df["reward_shaping"].abs().max()), PBRS.MAX_ABS_SHAPING)
        # Even with trajectories, Σ can partially cancel; use L1 magnitude instead.
        self.assertGreater(
            abs_sum,
            PBRS_INVARIANCE_TOL,
            "Expected non-trivial shaping magnitudes for canonical mode",
        )

    # ---------------- Statistical shape invariance ---------------- #

    def test_normality_invariance_under_scaling(self):
        """Skewness & excess kurtosis invariant under positive scaling of normal sample."""
        rng = np.random.default_rng(SEEDS.ALTERNATE_2)
        base = rng.normal(0.0, 1.0, size=7000)
        scaled = 5.0 * base

        def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
            m = np.mean(x)
            c = x - m
            m2 = np.mean(c**2)
            m3 = np.mean(c**3)
            m4 = np.mean(c**4)
            skew = m3 / (m2**1.5 + TOLERANCE.NUMERIC_GUARD)
            kurt = m4 / (m2**2 + TOLERANCE.NUMERIC_GUARD) - 3.0
            return (float(skew), float(kurt))

        s_base, k_base = _skew_kurt(base)
        s_scaled, k_scaled = _skew_kurt(scaled)
        self.assertAlmostEqualFloat(s_base, s_scaled, tolerance=TOLERANCE.DISTRIB_SHAPE)
        self.assertAlmostEqualFloat(k_base, k_scaled, tolerance=TOLERANCE.DISTRIB_SHAPE)

    # ---------------- Report classification / formatting ---------------- #

    def test_potential_gamma_boundary_values_stability(self):
        """Potential gamma boundary values (0 and ≈1) produce bounded shaping."""
        for gamma in [0.0, 0.999999]:
            params = self.base_params(
                hold_potential_enabled=True,
                entry_additive_enabled=False,
                exit_additive_enabled=False,
                exit_potential_mode="canonical",
                potential_gamma=gamma,
                hold_potential_ratio=1.0,
            )
            _tot, shap, next_pot, _pbrs_delta, _entry_additive, _exit_additive = (
                apply_potential_shaping(
                    base_reward=0.0,
                    current_pnl=0.02,
                    pnl_target=PARAMS.PROFIT_AIM * PARAMS.RISK_REWARD_RATIO,
                    current_duration_ratio=0.3,
                    next_pnl=0.025,
                    entry_pnl=0.025,
                    next_duration_ratio=0.35,
                    risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
                    base_factor=PARAMS.BASE_FACTOR,
                    is_exit=False,
                    prev_potential=0.0,
                    params=params,
                )
            )
            self.assertFinite(float(shap), name="shaping")
            self.assertFinite(float(next_pot), name="next_potential")
            self.assertLessEqual(abs(shap), PBRS.MAX_ABS_SHAPING)

            # With bounded transforms and hold_potential_ratio=1:
            # |Φ(s)| <= base_factor and |Δ| <= (1+γ)*base_factor
            self.assertLessEqual(abs(float(shap)), (1.0 + gamma) * PARAMS.BASE_FACTOR)

    # Non-owning smoke; ownership: robustness/test_robustness.py:43 (robustness-decomposition-integrity-101)
    # Owns invariant: pbrs-canonical-near-zero-report-116
    @pytest.mark.smoke
    def test_pbrs_canonical_near_zero_report(self):
        """Canonical trajectories with valid PBRS evidence are classified as verified."""

        gamma = DEFAULT_MODEL_REWARD_PARAMETERS["potential_gamma"]
        prev_potentials = np.array([0.0, -1e-7, 1e-7])
        next_potentials = np.array([-1e-7, 1e-7, 0.0])
        small_vals = (gamma * next_potentials - prev_potentials).tolist()
        inv_corr_vals = [0.0] * len(small_vals)

        n = len(small_vals)
        df = pd.DataFrame(
            {
                "reward": np.random.normal(0, 1, n),
                "reward_idle": np.zeros(n),
                "reward_hold": np.random.normal(-0.2, 0.05, n),
                "reward_exit": np.random.normal(0.4, 0.15, n),
                "pnl": np.random.normal(0.01, 0.02, n),
                "trade_duration": np.random.uniform(5, 30, n),
                "idle_duration": np.zeros(n),
                "position": np.random.choice([0.0, 0.5, 1.0], n),
                "action": np.random.randint(0, 3, n),
                "reward_shaping": small_vals,
                "reward_entry_additive": [0.0] * n,
                "reward_exit_additive": [0.0] * n,
                "reward_invariance_correction": inv_corr_vals,
                "reward_invalid": np.zeros(n),
                "duration_ratio": np.random.uniform(0.2, 1.0, n),
                "idle_ratio": np.zeros(n),
                "episode_id": 0,
                "transition_index": np.arange(n),
                "terminated": np.array([False, False, True]),
                "prev_potential": prev_potentials,
                "next_potential": next_potentials,
            }
        )
        df.attrs["reward_params"] = {
            "exit_potential_mode": "canonical",
            "entry_additive_enabled": False,
            "exit_additive_enabled": False,
        }
        out_dir = self.output_path / "canonical_near_zero_report"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        report_path = out_dir / "statistical_analysis.md"
        self.assertTrue(report_path.exists(), "Report file missing for canonical near-zero test")
        content = report_path.read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Canonical: observed PBRS verified", expect_additives=False
        )
        self.assertIn("Raw shaping sums do not certify invariance", content)

    # Non-owning smoke; ownership: robustness/test_robustness.py:43 (robustness-decomposition-integrity-101)
    @pytest.mark.smoke
    def test_pbrs_canonical_suppresses_additives_in_report(self):
        """Canonical exit mode suppresses additives for classification.

        The reward engine suppresses additive terms when exit_potential_mode is "canonical".
        The report should align: classification stays canonical and should not claim
        non-canonical additives involvement.
        """

        gamma = DEFAULT_MODEL_REWARD_PARAMETERS["potential_gamma"]
        prev_potentials = np.array([0.0, -1e-7, 1e-7])
        next_potentials = np.array([-1e-7, 1e-7, 0.0])
        small_vals = (gamma * next_potentials - prev_potentials).tolist()
        inv_corr_vals = [0.0] * len(small_vals)

        n = len(small_vals)
        df = pd.DataFrame(
            {
                "reward": np.random.normal(0, 1, n),
                "reward_idle": np.zeros(n),
                "reward_hold": np.random.normal(-0.2, 0.05, n),
                "reward_exit": np.random.normal(0.4, 0.15, n),
                "pnl": np.random.normal(0.01, 0.02, n),
                "trade_duration": np.random.uniform(5, 30, n),
                "idle_duration": np.zeros(n),
                "position": np.random.choice([0.0, 0.5, 1.0], n),
                "action": np.random.randint(0, 3, n),
                "reward_shaping": small_vals,
                "reward_entry_additive": [0.0] * n,
                "reward_exit_additive": [0.0] * n,
                "reward_invariance_correction": inv_corr_vals,
                "reward_invalid": np.zeros(n),
                "duration_ratio": np.random.uniform(0.2, 1.0, n),
                "idle_ratio": np.zeros(n),
                "episode_id": 0,
                "transition_index": np.arange(3),
                "terminated": np.array([False, False, True]),
                "prev_potential": prev_potentials,
                "next_potential": next_potentials,
            }
        )
        df.attrs["reward_params"] = {
            "exit_potential_mode": "canonical",
            "entry_additive_enabled": True,
            "exit_additive_enabled": True,
        }
        out_dir = self.output_path / "canonical_additives_suppressed"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        report_path = out_dir / "statistical_analysis.md"
        self.assertTrue(report_path.exists(), "Report file missing for canonical additives test")
        content = report_path.read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Canonical: observed PBRS verified", expect_additives=False
        )
        self.assertIn("Additives are suppressed in canonical mode", content)
        self.assertIn("| Entry Additive Enabled | True |", content)
        self.assertIn("| Exit Additive Enabled | True |", content)
        self.assertIn("| Entry Additive Effective | False |", content)
        self.assertIn("| Exit Additive Effective | False |", content)

    # Non-owning boundary; ownership: pbrs/test_pbrs.py:1509
    # Invariant: pbrs-canonical-near-zero-report-116
    def test_singleton_terminal_canonical_report_is_verified(self):
        """A complete one-transition terminal episode is sufficient PBRS evidence."""
        params = self.base_params(
            exit_potential_mode="canonical",
            entry_additive_enabled=False,
            exit_additive_enabled=False,
        )
        previous_potential = 0.25
        shaping = -previous_potential
        df = pd.DataFrame(
            {
                "reward": [shaping],
                "reward_base": [0.0],
                "reward_pbrs_delta": [shaping],
                "reward_shaping": [shaping],
                "reward_invariance_correction": [0.0],
                "reward_invalid": [0.0],
                "reward_idle": [0.0],
                "reward_hold": [0.0],
                "reward_exit": [0.0],
                "reward_entry_additive": [0.0],
                "reward_exit_additive": [0.0],
                "pnl": [0.0],
                "exit_pnl": [0.0],
                "trade_duration": [0],
                "idle_duration": [0],
                "duration_ratio": [0.0],
                "idle_ratio": [0.0],
                "position": [0.0],
                "action": [0],
                "episode_id": [0],
                "transition_index": [0],
                "terminated": [True],
                "prev_potential": [previous_potential],
                "next_potential": [0.0],
            }
        )
        df.attrs["reward_params"] = params
        out_dir = self.output_path / "canonical_singleton_terminal"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.SMOKE_TEST,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        content = (out_dir / "statistical_analysis.md").read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Canonical: observed PBRS verified", expect_additives=False
        )
        self.assertIn(
            "Local identity, continuity and discounted terminal boundary verified", content
        )

    def test_report_without_reward_params_is_not_canonical(self):
        """Canonical certification requires explicit reward configuration evidence."""
        previous_potential = 0.25
        source = pd.DataFrame(
            {
                "reward": [-previous_potential],
                "reward_base": [0.0],
                "reward_pbrs_delta": [-previous_potential],
                "reward_shaping": [-previous_potential],
                "reward_invariance_correction": [0.0],
                "reward_invalid": [0.0],
                "reward_idle": [0.0],
                "reward_hold": [0.0],
                "reward_exit": [0.0],
                "reward_entry_additive": [0.0],
                "reward_exit_additive": [0.0],
                "pnl": [0.0],
                "exit_pnl": [0.0],
                "trade_duration": [0],
                "idle_duration": [0],
                "duration_ratio": [0.0],
                "idle_ratio": [0.0],
                "position": [0.0],
                "action": [0],
                "episode_id": [0],
                "transition_index": [0],
                "terminated": [True],
                "prev_potential": [previous_potential],
                "next_potential": [0.0],
            }
        )
        source.attrs["reward_params"] = {
            "exit_potential_mode": "non_canonical",
            "entry_additive_enabled": False,
            "exit_additive_enabled": False,
        }
        csv_path = self.output_path / "noncanonical_trajectory.csv"
        source.to_csv(csv_path, index=False)
        reloaded = pd.read_csv(csv_path)
        self.assertEqual(reloaded.attrs, {})

        out_dir = self.output_path / "missing_reward_params"
        write_complete_statistical_analysis(
            reloaded,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.SMOKE_TEST,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        content = (out_dir / "statistical_analysis.md").read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Not verified", expect_additives=False
        )
        self.assertIn("Reward configuration evidence is missing or incomplete", content)
        self.assertIn("| Exit Potential Mode | unknown |", content)
        self.assertNotIn("Canonical: observed PBRS verified", content)

    # Owns invariant: pbrs-discounted-evidence-125
    def test_pbrs_canonical_discontinuous_potentials_report(self):
        """Potential discontinuity is sufficient to reject otherwise local PBRS evidence."""

        gamma = DEFAULT_MODEL_REWARD_PARAMETERS["potential_gamma"]
        prev_potentials = np.zeros(5)
        next_potentials = np.array([-1.2e-4, 1.0e-4, -2.0e-4, 1.5e-4, 0.0])
        shaping_vals = (gamma * next_potentials - prev_potentials).tolist()
        inv_corr_vals = [0.0] * len(shaping_vals)
        n = len(shaping_vals)
        df = pd.DataFrame(
            {
                "reward": np.random.normal(0, 1, n),
                "reward_idle": np.zeros(n),
                "reward_hold": np.random.normal(-0.2, 0.1, n),
                "reward_exit": np.random.normal(0.5, 0.2, n),
                "pnl": np.random.normal(0.01, 0.02, n),
                "trade_duration": np.random.uniform(5, 50, n),
                "idle_duration": np.zeros(n),
                "position": np.random.choice([0.0, 0.5, 1.0], n),
                "action": np.random.randint(0, 3, n),
                "reward_shaping": shaping_vals,
                "reward_entry_additive": [0.0] * n,
                "reward_exit_additive": [0.0] * n,
                "reward_invariance_correction": inv_corr_vals,
                "reward_invalid": np.zeros(n),
                "duration_ratio": np.random.uniform(0.2, 1.2, n),
                "idle_ratio": np.zeros(n),
                "episode_id": 0,
                "transition_index": np.arange(5),
                "terminated": np.array([False, False, False, False, True]),
                "prev_potential": prev_potentials,
                "next_potential": next_potentials,
            }
        )
        df.attrs["reward_params"] = {
            "exit_potential_mode": "canonical",
            "entry_additive_enabled": False,
            "exit_additive_enabled": False,
        }
        out_dir = self.output_path / "canonical_warning"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        report_path = out_dir / "statistical_analysis.md"
        self.assertTrue(report_path.exists(), "Report file missing for canonical warning test")
        content = report_path.read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Not verified", expect_additives=False
        )
        self.assertIn("Raw shaping sums do not certify invariance", content)
        self.assertIn("Potential discontinuity between transitions", content)

    # Non-owning smoke; ownership: robustness/test_robustness.py:43 (robustness-decomposition-integrity-101)
    @pytest.mark.smoke
    def test_pbrs_non_canonical_full_report_reason_aggregation(self):
        """Non-canonical configurations never certify observed PBRS."""

        shaping_vals = [0.02, -0.005, 0.007]
        entry_add_vals = [0.003, 0.0, 0.004]
        exit_add_vals = [0.001, 0.002, 0.0]
        n = len(shaping_vals)
        df = pd.DataFrame(
            {
                "reward": np.random.normal(0, 1, n),
                "reward_idle": np.zeros(n),
                "reward_hold": np.random.normal(-0.1, 0.05, n),
                "reward_exit": np.random.normal(0.4, 0.15, n),
                "pnl": np.random.normal(0.01, 0.02, n),
                "trade_duration": np.random.uniform(5, 25, n),
                "idle_duration": np.zeros(n),
                "position": np.random.choice([0.0, 0.5, 1.0], n),
                "action": np.random.randint(0, 5, n),
                "reward_shaping": shaping_vals,
                "reward_entry_additive": entry_add_vals,
                "reward_exit_additive": exit_add_vals,
                "reward_invalid": np.zeros(n),
                "duration_ratio": np.random.uniform(0.1, 1.0, n),
                "idle_ratio": np.zeros(n),
                "episode_id": 0,
                "transition_index": np.arange(3),
                "terminated": np.array([False, False, True]),
                "prev_potential": np.array([0.0, 0.02, -0.005]),
                "next_potential": np.array([0.02, -0.005, 0.0]),
            }
        )
        df.attrs["reward_params"] = {
            "exit_potential_mode": "progressive_release",
            "entry_additive_enabled": True,
            "exit_additive_enabled": True,
        }
        out_dir = self.output_path / "non_canonical_full_report"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        report_path = out_dir / "statistical_analysis.md"
        self.assertTrue(
            report_path.exists(), "Report file missing for non-canonical full report test"
        )
        content = report_path.read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Non-canonical: not verified", expect_additives=True
        )
        self.assertIn("| Exit Potential Mode | progressive_release |", content)

    # Non-owning smoke; ownership: robustness/test_robustness.py:43 (robustness-decomposition-integrity-101)
    @pytest.mark.smoke
    def test_pbrs_non_canonical_mode_only_reason(self):
        """Non-canonical exit mode with additives disabled -> not verified."""

        shaping_vals = [0.002, -0.0005, 0.0012]
        total_shaping = sum(shaping_vals)
        self.assertGreater(abs(total_shaping), PBRS_INVARIANCE_TOL)
        n = len(shaping_vals)
        df = pd.DataFrame(
            {
                "reward": np.random.normal(0, 1, n),
                "reward_idle": np.zeros(n),
                "reward_hold": np.random.normal(-0.15, 0.05, n),
                "reward_exit": np.random.normal(0.3, 0.1, n),
                "pnl": np.random.normal(0.01, 0.02, n),
                "trade_duration": np.random.uniform(5, 40, n),
                "idle_duration": np.zeros(n),
                "position": np.random.choice([0.0, 0.5, 1.0], n),
                "action": np.random.randint(0, 5, n),
                "reward_shaping": shaping_vals,
                "reward_entry_additive": [0.0] * n,
                "reward_exit_additive": [0.0] * n,
                "reward_invalid": np.zeros(n),
                "duration_ratio": np.random.uniform(0.2, 1.2, n),
                "idle_ratio": np.zeros(n),
                "episode_id": 0,
                "transition_index": np.arange(n),
                "terminated": np.array([False, False, True]),
                "prev_potential": np.array([0.0, 0.002, -0.0005]),
                "next_potential": np.array([0.002, -0.0005, 0.0]),
            }
        )
        df.attrs["reward_params"] = {
            "exit_potential_mode": "retain_previous",
            "entry_additive_enabled": False,
            "exit_additive_enabled": False,
        }
        out_dir = self.output_path / "non_canonical_mode_only"
        write_complete_statistical_analysis(
            df,
            output_dir=out_dir,
            profit_aim=PARAMS.PROFIT_AIM,
            risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
            seed=SEEDS.BASE,
            options=_StatisticalReportOptions(
                skip_feature_analysis=True,
                skip_partial_dependence=True,
                bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS,
            ),
        )
        report_path = out_dir / "statistical_analysis.md"
        self.assertTrue(
            report_path.exists(), "Report file missing for non-canonical mode-only reason test"
        )
        content = report_path.read_text(encoding="utf-8")
        assert_pbrs_invariance_report_classification(
            self, content, "Non-canonical: not verified", expect_additives=False
        )
        self.assertIn("| Exit Potential Mode | retain_previous |", content)


# Owns invariant: pbrs-absence-shift-placeholder-118
def test_pbrs_absence_and_distribution_shift_placeholder(tmp_path, monkeypatch):
    """Report generation without PBRS columns triggers absence + shift placeholder."""

    n = 90
    rng = np.random.default_rng(SEEDS.CANONICAL_SWEEP)
    df = pd.DataFrame(
        {
            "reward": rng.normal(0.05, 0.02, n),
            "reward_idle": np.concatenate(
                [
                    rng.normal(-0.01, 0.003, n // 2),
                    np.zeros(n - n // 2),
                ]
            ),
            "reward_hold": rng.normal(0.0, 0.01, n),
            "reward_exit": rng.normal(0.04, 0.015, n),
            "pnl": rng.normal(0.0, 0.05, n),
            "trade_duration": rng.uniform(5, 25, n),
            "idle_duration": rng.uniform(1, 20, n),
            "position": rng.choice([0.0, 0.5, 1.0], n),
            "action": rng.integers(0, 3, n),
            "reward_invalid": np.zeros(n),
            "duration_ratio": rng.uniform(0.2, 1.0, n),
            "idle_ratio": rng.uniform(0.0, 0.8, n),
        }
    )
    out_dir = tmp_path / "pbrs_absence_and_shift_placeholder"

    def _minimal_summary_stats(_df):
        comp_share = pd.Series([], dtype=float)
        action_summary = pd.DataFrame(
            columns=pd.Index(["count", "mean", "std", "min", "max"]),
            index=pd.Index([], name="action"),
        )
        component_bounds = pd.DataFrame(
            columns=pd.Index(["component_min", "component_mean", "component_max"]),
            index=pd.Index([], name="component"),
        )
        global_stats = pd.Series([], dtype=float)
        return {
            "global_stats": global_stats,
            "action_summary": action_summary,
            "component_share": comp_share,
            "component_bounds": component_bounds,
        }

    monkeypatch.setattr(reward_space_analysis, "_compute_summary_stats", _minimal_summary_stats)
    write_complete_statistical_analysis(
        df,
        output_dir=out_dir,
        profit_aim=PARAMS.PROFIT_AIM,
        risk_reward_ratio=PARAMS.RISK_REWARD_RATIO,
        seed=SEEDS.BASE,
        options=_StatisticalReportOptions(
            skip_feature_analysis=True,
            skip_partial_dependence=True,
            bootstrap_resamples=SCENARIOS.BOOTSTRAP_MINIMAL_ITERATIONS // 2,
        ),
    )
    report_path = out_dir / "statistical_analysis.md"
    assert report_path.exists(), "Report file missing for PBRS absence test"
    content = report_path.read_text(encoding="utf-8")
    assert "_PBRS components not present in this analysis._" in content
    assert "_Not performed (no real episodes provided)._" in content


if __name__ == "__main__":
    unittest.main()
