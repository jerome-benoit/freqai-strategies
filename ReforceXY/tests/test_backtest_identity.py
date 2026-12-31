"""Unit tests for the implementation fingerprint identity helper."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import BacktestIdentity
import freqtrade
from BacktestIdentity import implementation_fingerprint
from freqtrade.exceptions import OperationalException
from qa_support import QaTestCase


class _PlainStrategy:
    """Test double defined here; its file anchors a bounded local scan root."""


class ImplementationFingerprintTest(QaTestCase):
    def test_fingerprint_is_deterministic_and_role_sensitive(self):
        first = implementation_fingerprint({"strategy": _PlainStrategy})
        second = implementation_fingerprint({"strategy": _PlainStrategy})
        other_role = implementation_fingerprint({"model": _PlainStrategy})
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_role)

    def test_fingerprint_uses_resolver_snapshot_override(self):
        with_source = type("Dyn", (), {"__module__": __name__, "__source__": "value = 1\n"})
        without_source = type("Dyn", (), {"__module__": __name__})
        self.assertNotEqual(
            implementation_fingerprint({"strategy": with_source}),
            implementation_fingerprint({"strategy": without_source}),
        )

    def test_fingerprint_skips_builtin_modules(self):
        skipped = type("Dyn", (), {"__module__": "sys"})
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "local_source.py"
            local.write_text("value = 1\n")
            with_file = type("Dyn", (), {"__module__": "sys", "__file__": str(local)})
            self.assertIsInstance(implementation_fingerprint({"strategy": skipped}), str)
            # Same qualname and module: only the resolvable __file__ changes the
            # fingerprint, proving the builtin-module class was skipped.
            self.assertNotEqual(
                implementation_fingerprint({"strategy": skipped}),
                implementation_fingerprint({"strategy": with_file}),
            )

    def test_fingerprint_skips_installed_library_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "local_source.py"
            local.write_text("value = 1\n")
            installed = type("Dyn", (), {"__file__": freqtrade.__file__})
            local_source = type("Dyn", (), {"__file__": str(local)})
            self.assertIsInstance(implementation_fingerprint({"strategy": installed}), str)
            # Same qualname: the installed-library source is excluded, the local
            # file is hashed, so the fingerprints must differ.
            self.assertNotEqual(
                implementation_fingerprint({"strategy": installed}),
                implementation_fingerprint({"strategy": local_source}),
            )

    def test_fingerprint_raises_when_source_unlocatable(self):
        class _Orphan:
            __module__ = "missing_module_xyz"

        with self.assertRaises(OperationalException) as caught:
            implementation_fingerprint({"strategy": _Orphan})
        self.assertIn("cannot locate Python source", str(caught.exception))

    def test_fingerprint_raises_for_non_python_source(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "model.so"
            artifact.write_bytes(b"\x00")

            class _Native:
                __file__ = str(artifact)

            with self.assertRaises(OperationalException) as caught:
                implementation_fingerprint({"strategy": _Native})
        self.assertIn("Python source is required", str(caught.exception))

    def test_fingerprint_selects_rl_dependencies(self):
        # Same qualname, differing only by module: the dependency set must follow
        # the RL package, not the class name.
        rl = type("Dyn", (), {"__module__": "freqtrade.freqai.RL.ppo"})
        regression = type("Dyn", (), {"__module__": "freqtrade.freqai.models.custom"})
        captured: list[tuple[str, ...]] = []

        def record_versions(dependencies):
            captured.append(tuple(dependencies))
            return dict.fromkeys(dependencies)

        with mock.patch.object(
            BacktestIdentity, "_dependency_versions", side_effect=record_versions
        ):
            implementation_fingerprint({"model": rl})
            implementation_fingerprint({"model": regression})
        self.assertIn("stable-baselines3", captured[0])
        self.assertNotIn("xgboost", captured[0])
        self.assertIn("xgboost", captured[1])
        self.assertNotIn("stable-baselines3", captured[1])


if __name__ == "__main__":
    unittest.main()
