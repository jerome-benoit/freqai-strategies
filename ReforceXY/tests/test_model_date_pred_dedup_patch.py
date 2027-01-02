"""ReforceXY entry point for the shared FreqAI date_pred dedup patch tests."""

import date_pred_dedup_patch_cases as cases

from ReforceXY.user_data.freqaimodels import ReforceXY

cases.module = ReforceXY


class DatePredDedupPatchTests(cases.DatePredDedupPatchTests):
    """Run the shared cases against the ReforceXY drawer patch."""
