"""Configuration validation helpers for the regressor constructor."""

from qa_support import QaTestCase

from quickadapter.user_data.freqaimodels.QuickAdapterRegressorV3 import QuickAdapterRegressorV3


class ModelConfigurationValidationTest(QaTestCase):
    def test_valid_configuration_is_accepted(self):
        result = QuickAdapterRegressorV3._validate_model_configuration(
            ["BTC/USDT"], {"identifier": "quickadapter"}
        )
        self.assertIsNone(result)

    def test_missing_pairs_are_rejected(self):
        for pairs in (None, []):
            with self.assertRaises(ValueError):
                QuickAdapterRegressorV3._validate_model_configuration(
                    pairs, {"identifier": "quickadapter"}
                )

    def test_missing_identifier_is_rejected(self):
        for freqai_info in ({}, {"identifier": ""}, {"identifier": "   "}):
            with self.assertRaises(ValueError):
                QuickAdapterRegressorV3._validate_model_configuration(["BTC/USDT"], freqai_info)
