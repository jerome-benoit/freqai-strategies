"""ReforceXY entry point for the shared FreqAI date_pred dedup patch tests."""

import importlib.util
from pathlib import Path

from ReforceXY.user_data.freqaimodels import ReforceXY

_spec = importlib.util.spec_from_file_location(
    "date_pred_dedup_patch_cases",
    Path(__file__).resolve().parents[2]
    / "quickadapter"
    / "tests"
    / "date_pred_dedup_patch_cases.py",
)
cases = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cases)
cases.module = ReforceXY


class DatePredDedupPatchTests(cases.DatePredDedupPatchTests):
    """Run the shared cases against the ReforceXY drawer patch."""
