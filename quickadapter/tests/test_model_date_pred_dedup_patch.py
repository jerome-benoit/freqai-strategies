"""QuickAdapter entry point for the shared FreqAI date_pred dedup patch tests."""

import date_pred_dedup_patch_cases as cases

from quickadapter.user_data.freqaimodels import QuickAdapterRegressorV3

cases.module = QuickAdapterRegressorV3


class DatePredDedupPatchTests(cases.DatePredDedupPatchTests):
    """Run the shared cases against the QuickAdapter drawer patch."""
