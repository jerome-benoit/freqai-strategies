"""Strategy configuration logging contract; requires the Freqtrade QA image."""

import unittest
from typing import Any

from qa_support import QaTestCase, temporary_directory, model_config, temporary_directory
from QuickAdapterV3 import (
    COMBINED_AGGREGATIONS,
    FILL_BANDWIDTHS,
    LABEL_COLUMNS,
    WEIGHT_STRATEGIES,
    QuickAdapterV3,
)
from Utils import format_number

BANNER = "QuickAdapter Strategy Configuration"

RICH_WEIGHTING: dict[str, Any] = {
    "default": {
        "strategy": WEIGHT_STRATEGIES[8],
        "aggregation": COMBINED_AGGREGATIONS[5],
        "softmax_temperature": 1.5,
        "fill_method": "epsilon_gaussian",
        "fill_epsilon": 1e-6,
        "fill_epsilon_baseline": 0.01,
        "fill_sigma_candles": 5.0,
        "fill_bandwidth": FILL_BANDWIDTHS[1],
        "fill_sigma_min_candles": 2.0,
        "fill_bandwidth_neighbors": 5,
        "fill_bandwidth_alpha": 0.5,
        "support_policy": "min",
        "min_pivot_equivalent_count": 10,
        "min_positive_label_weight_fraction": 0.1,
        "min_effective_sample_size": 5,
    },
    "columns": {},
}
RICH_SMOOTHING: dict[str, Any] = {
    "default": {"method": "savgol", "window_candles": 5, "polyorder": 2, "mode": "nearest"},
    "columns": {},
}


class StrategyConfigurationLoggingTest(QaTestCase):
    """The configuration log keeps its order, warnings and attribution."""

    def capture(self, *, rich: bool) -> tuple[list[Any], QuickAdapterV3]:
        with temporary_directory() as directory:
            config = model_config(directory)
            freqai = config.setdefault("freqai", {})
            freqai["label_weighting"] = (
                RICH_WEIGHTING
                if rich
                else {"default": {"strategy": "none", "fill_method": "epsilon"}, "columns": {}}
            )
            freqai["label_smoothing"] = (
                RICH_SMOOTHING if rich else {"default": {"method": "none"}, "columns": {}}
            )
            model = QuickAdapterV3(config)
            model.freqai_info = config["freqai"]
            model._fit_live_predictions_candles = 30

            with self.assertLogs("QuickAdapterV3", level="DEBUG") as captured:
                model._log_strategy_configuration()

            return list(captured.records), model

    def _section_headers(self) -> list[str]:
        label_headers = []
        for label_col in LABEL_COLUMNS:
            label_headers.append(f"Label [{label_col}]:")
        return [*label_headers, "Reversal Confirmation:", "Exit Pricing:", "Protections:"]

    def _assert_only_orchestrator_logs(self, records: list[Any]) -> None:
        """Section text is logged by the orchestrator; validation by the parser."""
        self.assertEqual(
            {record.funcName for record in records if record.funcName != "_validate_params"},
            {"_log_strategy_configuration"},
        )
        self.assertFalse(
            any(
                record.funcName.startswith("_log_")
                and record.funcName != "_log_strategy_configuration"
                for record in records
            )
        )

    def test_default_config_sections_are_ordered_and_attributed(self):
        records, _ = self.capture(rich=False)

        self.assertTrue(records)
        self._assert_only_orchestrator_logs(records)
        self.assertEqual(records[0].getMessage(), "=" * 60)
        self.assertEqual(records[1].getMessage(), BANNER)
        messages = [record.getMessage() for record in records]
        headers = [
            message
            for message in messages
            if message in self._section_headers()
            or message == "Custom Stoploss:"
            or message.startswith("Exit Stages:")
        ]
        self.assertEqual(
            headers,
            [
                *self._section_headers()[:-1],
                "Custom Stoploss:",
                next(message for message in messages if message.startswith("Exit Stages:")),
                "Protections:",
            ],
        )
        stages = [message for message in messages if message.startswith("  stage ")]
        self.assertEqual(len(stages), len(QuickAdapterV3.exit_stages))
        self.assertEqual(
            [int(message.split("stage ")[1].split(":")[0]) for message in stages],
            sorted(QuickAdapterV3.exit_stages),
        )

    def test_rich_config_renders_nested_sections_with_same_attribution(self):
        records, _ = self.capture(rich=True)

        self.assertTrue(records)
        self._assert_only_orchestrator_logs(records)
        messages = [record.getMessage() for record in records]
        label_block = [
            "  Weighting",
            "    strategy",
            "    metric_coefficients",
            "    aggregation",
            "    softmax_temperature",
            "    fill_method",
            "    fill_epsilon",
            "    fill_epsilon_baseline",
            "    fill_sigma_candles",
            "    fill_bandwidth",
            "    fill_sigma_min_candles",
            "    fill_bandwidth_neighbors",
            "    fill_bandwidth_alpha",
            "    support_policy",
            "    min_pivot_equivalent_count",
            "    min_positive_label_weight_fraction",
            "    min_effective_sample_size",
            "  Smoothing",
            "    method",
            "    window_candles",
            "    polyorder",
            "    mode",
        ]
        prefixes = [
            message.split(":")[0]
            for message in messages
            if message.startswith(("  Weighting:", "  Smoothing:", "    "))
        ]
        self.assertEqual(prefixes, [p for _ in LABEL_COLUMNS for p in label_block])
        for expected in (
            "    strategy: combined",
            "    aggregation: softmax",
            "    softmax_temperature: 1.5",
            "    fill_bandwidth_neighbors: 5",
            "    polyorder: 2",
            "    mode: nearest",
        ):
            self.assertIn(expected, messages)
        self.assertTrue(
            any(
                record.levelno == 30 and "Smoothing method 'savgol'" in record.getMessage()
                for record in records
            )
        )

    def test_validation_warnings_precede_the_banner(self):
        records, _ = self.capture(rich=True)
        messages = [record.getMessage() for record in records]
        banner = messages.index(BANNER)

        self.assertTrue(any("fill_epsilon_baseline" in message for message in messages[:banner]))
        self.assertTrue(any("support_policy" in message for message in messages[:banner]))

    def test_exit_stages_report_computed_instance_fractions(self):
        records, model = self.capture(rich=False)
        stages = [record for record in records if record.getMessage().startswith("  stage ")]

        self.assertEqual(len(stages), len(model.exit_stage_natr_multiplier_fractions))
        for record in stages:
            stage = int(record.getMessage().split("stage ")[1].split(":")[0])
            self.assertIn(
                format_number(model.exit_stage_natr_multiplier_fractions[stage]),
                record.getMessage(),
            )
            self.assertIn(
                format_number(model.exit_stage_stake_fractions[stage]),
                record.getMessage(),
            )


if __name__ == "__main__":
    unittest.main()
