"""Unit tests for the implementation fingerprint identity helper."""

import tempfile
import unittest
from pathlib import Path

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
        class _Builtin:
            __module__ = "sys"

        self.assertIsInstance(implementation_fingerprint({"strategy": _Builtin}), str)

    def test_fingerprint_skips_installed_library_sources(self):
        class _Installed:
            __file__ = freqtrade.__file__

        self.assertIsInstance(implementation_fingerprint({"strategy": _Installed}), str)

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
        class _RL:
            __module__ = "freqtrade.freqai.RL.ppo"

        class _Regression:
            __module__ = "freqtrade.freqai.models.custom"

        self.assertNotEqual(
            implementation_fingerprint({"model": _RL}),
            implementation_fingerprint({"model": _Regression}),
        )


if __name__ == "__main__":
    unittest.main()
