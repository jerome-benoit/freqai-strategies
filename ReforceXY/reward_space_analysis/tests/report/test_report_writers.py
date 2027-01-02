"""Focused tests for report section writers (PR #440 residual helpers)."""

from __future__ import annotations

import io

import pandas as pd

import reward_space_analysis as m

from ..test_base import RewardSpaceTestBase


def _ctx(**overrides) -> m._ReportContext:
    """Minimal report context with writers defaults."""
    base = {
        "df": pd.DataFrame(),
        "seed": 42,
        "profit_aim": 0.02,
        "risk_reward_ratio": 2.0,
        "real_df": None,
        "independent_observations": True,
        "options": m._StatisticalReportOptions(
            adjust_method="holm",
            stats_seed=None,
            strict_diagnostics=False,
            bootstrap_resamples=100,
            skip_partial_dependence=True,
            skip_feature_analysis=True,
            rf_n_jobs=1,
            perm_n_jobs=1,
        ),
        "reward_params": {},
        "classification_metadata_available": False,
        "classification_metadata_valid": False,
        "raw_exit_potential_mode": None,
        "max_trade_duration_candles": 50,
        "summary_stats": {},
        "relationship_stats": {},
        "representativity_stats": {},
        "importance_df": None,
        "analysis_stats": None,
        "partial_deps": {},
        "partial_dependence_placeholders": False,
        "computed_partial_dependence": False,
        "hypothesis_tests": {},
        "bootstrap_ci": {},
        "dist_diagnostics": {},
        "distribution_shift": None,
        "distribution_shift_unavailable": "no real data",
    }
    base.update(overrides)
    return m._ReportContext(**base)


class TestReportWriters(RewardSpaceTestBase):
    def test_distribution_shift_writer_with_real_data(self) -> None:
        """Section 5.4 renders the comparison table when real data exists."""
        shift: dict[str, float] = {}
        for feature in ("pnl", "trade_duration", "idle_duration"):
            shift[f"{feature}_kl_divergence"] = 0.1
            shift[f"{feature}_js_distance"] = 0.05
            shift[f"{feature}_wasserstein"] = 0.02
            shift[f"{feature}_ks_statistic"] = 0.1
            shift[f"{feature}_ks_pvalue"] = 0.2
        f = io.StringIO()
        m._write_distribution_shift(f, _ctx(distribution_shift=shift))
        out = f.getvalue()
        self.assertIn("5.4 Distribution Shift Analysis", out)
        self.assertIn("| pnl | 0.1000 | 0.0500 | 0.0200 | 0.1000 | 0.2 |", out)
        self.assertIn("KS p-value", out)

    def test_distribution_shift_writer_without_real_data(self) -> None:
        """Section 5.4 shows the not-performed placeholder without real data."""
        f = io.StringIO()
        m._write_distribution_shift(f, _ctx(distribution_shift=None))
        out = f.getvalue()
        self.assertIn("_Not performed (no real data)._", out)
        self.assertNotIn("| Feature |", out)

    def test_distribution_diagnostic_column_renders_full_table(self) -> None:
        """Full per-column diagnostic table covers normal, constant, and missing branches."""
        diag = {
            "reward_mean": 0.1,
            "reward_std": 0.02,
            "reward_skewness": 0.3,
            "reward_kurtosis": -0.1,
            "reward_shapiro_pval": 0.42,
            "reward_is_normal_shapiro": True,
            "reward_anderson_stat": 0.3,
            "reward_anderson_critical_5pct": 0.787,
            "reward_is_normal_anderson": True,
            "reward_qq_r_squared": 0.99,
        }
        f = io.StringIO()
        m._write_distribution_diagnostic_column(f, "reward", diag)
        out = f.getvalue()
        self.assertIn("#### Reward", out)
        self.assertIn("| Mean | 0.1000 |", out)
        self.assertIn("Shapiro-Wilk", out)
        self.assertIn("Anderson-Darling", out)
        self.assertIn("Q-Q Plot R", out)

        # Missing column -> no output.
        empty = io.StringIO()
        m._write_distribution_diagnostic_column(empty, "pnl", diag)
        self.assertEqual(empty.getvalue(), "")

        # Constant distribution + N/A moments.
        const_diag = {
            "pnl_mean": 0.0,
            "pnl_std": 0.0,
            "pnl_skewness": None,
            "pnl_kurtosis": None,
            "pnl_constant": True,
        }
        f2 = io.StringIO()
        m._write_distribution_diagnostic_column(f2, "pnl", const_diag)
        self.assertIn("N/A (constant distribution)", f2.getvalue())

    def test_pbrs_invariance_note_noncanonical(self) -> None:
        """Note covers non-canonical mode and enabled additives."""
        cfg = m._PbrsConfiguration(
            exit_potential_mode="flexible",
            entry_additive_enabled_raw=True,
            exit_additive_enabled_raw=False,
            entry_additive_effective=True,
            exit_additive_effective=False,
            additives_suppressed=False,
        )
        note = m._pbrs_invariance_note(
            True,
            True,
            False,
            "flexible",
            cfg,
            [],
            {"verified": True, "reason": "verified"},
        )
        self.assertIn("exit_potential_mode='flexible'", note)
        self.assertIn("additives=['entry']", note)

    def test_pbrs_invariance_note_missing_configuration(self) -> None:
        """Note reports missing configuration evidence when unavailable."""
        config = m._PbrsConfiguration(None, None, None, False, False, False)
        note = m._pbrs_invariance_note(
            False,
            False,
            False,
            None,
            config,
            [],
            {"verified": False, "reason": "skipped"},
        )
        self.assertIn("Reward configuration evidence is missing or incomplete.", note)

    def test_pbrs_invariance_note_invalid_mode(self) -> None:
        """Note reports invalid exit_potential_mode when metadata is invalid."""
        config = m._PbrsConfiguration(
            exit_potential_mode="bad",
            entry_additive_enabled_raw=False,
            exit_additive_enabled_raw=False,
            entry_additive_effective=False,
            exit_additive_effective=False,
            additives_suppressed=False,
        )
        note = m._pbrs_invariance_note(
            True,
            False,
            False,
            "bad",
            config,
            [],
            {"verified": False, "reason": "skipped"},
        )
        self.assertIn("invalid exit_potential_mode='bad'.", note)

    def test_pbrs_invariance_note_observed_additive_issues(self) -> None:
        """Note reports observed additive issues in canonical mode."""
        config = m._PbrsConfiguration(
            exit_potential_mode="canonical",
            entry_additive_enabled_raw=False,
            exit_additive_enabled_raw=False,
            entry_additive_effective=False,
            exit_additive_effective=False,
            additives_suppressed=False,
        )
        note = m._pbrs_invariance_note(
            True,
            True,
            True,
            "canonical",
            config,
            ["reward_entry_additive contains non-zero values"],
            {"verified": True, "reason": "verified"},
        )
        self.assertIn("Observed additive components invalid", note)

    def test_pbrs_invariance_note_suppressed_canonical(self) -> None:
        """Note reports suppressed additives in canonical mode."""
        config = m._PbrsConfiguration(
            exit_potential_mode="canonical",
            entry_additive_enabled_raw=False,
            exit_additive_enabled_raw=False,
            entry_additive_effective=False,
            exit_additive_effective=False,
            additives_suppressed=True,
        )
        note = m._pbrs_invariance_note(
            True,
            True,
            True,
            "canonical",
            config,
            [],
            {"verified": True, "reason": "verified"},
        )
        self.assertIn("Additives are suppressed in canonical mode.", note)
