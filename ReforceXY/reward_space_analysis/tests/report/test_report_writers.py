"""Focused tests for report section writers (PR #440 residual helpers)."""

from __future__ import annotations

import io

import pandas as pd

import reward_space_analysis as m


def _ctx(**overrides) -> m._ReportContext:
    """Minimal report context with writers defaults."""
    base = {
        "df": pd.DataFrame(),
        "seed": 42,
        "profit_aim": 0.02,
        "risk_reward_ratio": 2.0,
        "real_df": None,
        "independent_observations": True,
        "adjust_method": "holm",
        "stats_seed": None,
        "strict_diagnostics": False,
        "bootstrap_resamples": 100,
        "skip_partial_dependence": True,
        "skip_feature_analysis": True,
        "rf_n_jobs": 1,
        "perm_n_jobs": 1,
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


def test_distribution_shift_writer_with_real_data() -> None:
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
    assert "5.4 Distribution Shift Analysis" in out
    assert "| pnl | 0.1000 | 0.0500 | 0.0200 | 0.1000 | 0.2 |" in out
    assert "KS p-value" in out


def test_distribution_shift_writer_without_real_data() -> None:
    """Section 5.4 shows the not-performed placeholder without real data."""
    f = io.StringIO()
    m._write_distribution_shift(f, _ctx(distribution_shift=None))
    assert "_Not performed (no real data)._ " in f.getvalue() or "no real data" in f.getvalue()


def test_distribution_diagnostic_column_renders_full_table() -> None:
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
    assert "#### Reward" in out
    assert "| Mean | 0.1000 |" in out
    assert "Shapiro-Wilk" in out
    assert "Anderson-Darling" in out
    assert "Q-Q Plot R" in out

    # Missing column -> no output.
    empty = io.StringIO()
    m._write_distribution_diagnostic_column(empty, "pnl", diag)
    assert empty.getvalue() == ""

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
    assert "N/A (constant distribution)" in f2.getvalue()


def test_pbrs_invariance_note_noncanonical() -> None:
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
    assert "exit_potential_mode='flexible'" in note
    assert "additives=['entry']" in note
