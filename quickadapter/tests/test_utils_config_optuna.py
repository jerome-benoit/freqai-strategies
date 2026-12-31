"""Edge-case tests for config migration and Optuna best-params saving."""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import Utils
from qa_support import QaTestCase
from Utils import CONFIG_DEPRECATIONS, migrate_config, optuna_save_best_params

PAIR = "BTC/USDT"
HP_NAMESPACE = Utils._OPTUNA_NAMESPACES.hp
LABEL_NAMESPACE = Utils._OPTUNA_NAMESPACES.label


def mock_logger():
    return mock.Mock(name="logger")


def config_with(old_path, old_value, new_path=None, new_value="__absent__"):
    config = {}
    target = config
    for key in old_path.split(".")[:-1]:
        target = target.setdefault(key, {})
    target[old_path.rsplit(".", 1)[-1]] = old_value
    if new_value != "__absent__" and new_path:
        target = config
        for key in new_path.split(".")[:-1]:
            target = target.setdefault(key, {})
        target[new_path.rsplit(".", 1)[-1]] = new_value
    return config


def value_at(config, path):
    value = config
    for key in path.split("."):
        if key not in value:
            return "__missing__"
        value = value[key]
    return value


def has_only_predicate_free_renames():
    return [row for row in CONFIG_DEPRECATIONS if row[1] and row[2] is None]


class TestMigrateConfigEdges(QaTestCase):
    def test_obsolete_value_is_removed(self):
        obsolete = next(row for row in CONFIG_DEPRECATIONS if row[1] is None)
        old_path, _new_path, _predicate, _guidance = obsolete
        config = config_with(old_path, {"a": 1})
        migrate_config(config, mock_logger())
        self.assertEqual(value_at(config, old_path), "__missing__")

    def test_same_section_rename_moves_the_value(self):
        rename = next(
            row
            for row in has_only_predicate_free_renames()
            if row[1].rsplit(".", 1)[0] == row[0].rsplit(".", 1)[0]
        )
        old_path, new_path, _predicate, _guidance = rename
        config = config_with(old_path, 1, new_path)
        migrate_config(config, mock_logger())
        self.assertEqual(value_at(config, old_path), "__missing__")
        self.assertEqual(value_at(config, new_path), 1)

    def test_cross_section_rename_moves_the_value(self):
        rename = next(
            row
            for row in has_only_predicate_free_renames()
            if row[1].rsplit(".", 1)[0] != row[0].rsplit(".", 1)[0]
        )
        old_path, new_path, _predicate, _guidance = rename
        config = config_with(old_path, 1, new_path)
        migrate_config(config, mock_logger())
        self.assertEqual(value_at(config, old_path), "__missing__")
        self.assertEqual(value_at(config, new_path), 1)

    def test_existing_new_value_wins(self):
        rename = has_only_predicate_free_renames()[0]
        old_path, new_path, _predicate, _guidance = rename
        config = config_with(old_path, 1, new_path, 2)
        migrate_config(config, mock_logger())
        self.assertEqual(value_at(config, old_path), "__missing__")
        self.assertEqual(value_at(config, new_path), 2)

    def test_second_run_is_a_no_op(self):
        rename = has_only_predicate_free_renames()[0]
        old_path, new_path, _predicate, _guidance = rename
        config = config_with(old_path, 1, new_path)
        migrate_config(config, mock_logger())
        snapshot = json.dumps(config, sort_keys=True, default=str)
        migrate_config(config, mock_logger())
        self.assertEqual(json.dumps(config, sort_keys=True, default=str), snapshot)

    def test_missing_value_is_a_no_op(self):
        config = {"unrelated": {"value": 1}}
        migrate_config(config, mock_logger())
        self.assertEqual(config, {"unrelated": {"value": 1}})

    def test_predicate_rows_warn_only_on_match_without_moving_values(self):
        sentinel = object()
        for old_path, _new_path, predicate, _guidance in (
            row for row in CONFIG_DEPRECATIONS if row[2] is not None
        ):
            candidates = (0, 1, False, True, "", "x", None, 2.5)
            matching = next((value for value in candidates if predicate(value)), sentinel)
            nonmatching = next((value for value in candidates if not predicate(value)), sentinel)
            for value, expect_warning in ((matching, True), (nonmatching, False)):
                if value is sentinel:
                    continue
                with self.subTest(old_path=old_path, value=value):
                    config = config_with(old_path, value)
                    logger = mock_logger()
                    migrate_config(config, logger)
                    self.assertEqual(value_at(config, old_path), value)
                    self.assertEqual(logger.warning.called, expect_warning)


class TestOptunaBestParamsEdges(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.storage = self.root / "storage"

    def tearDown(self):
        self._temp.cleanup()

    def best_params_path(self, namespace=HP_NAMESPACE):
        return Utils._optuna_best_params_path(self.storage, PAIR, namespace)

    def save(
        self,
        *,
        namespace=HP_NAMESPACE,
        params=None,
        selection_metadata=None,
        objective_identity=None,
        preexisting=None,
        symlink=False,
    ):
        params = params or {"max_depth": 3}
        target = self.best_params_path(namespace)
        target.parent.mkdir(parents=True, exist_ok=True)
        if preexisting is not None:
            target.write_text(preexisting, encoding="utf-8")
            target.chmod(0o640)
        if symlink:
            other = self.storage / "other.json"
            other.write_text("{}", encoding="utf-8")
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(other)
        optuna_save_best_params(
            self.storage,
            PAIR,
            namespace,
            params,
            mock_logger(),
            selection_metadata=selection_metadata,
            objective_identity=objective_identity,
        )
        return target

    def test_label_payload_carries_schema_and_selection_metadata(self):
        target = self.save(
            namespace=LABEL_NAMESPACE,
            selection_metadata={"trial": 3},
        )
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["selection_metadata"], {"trial": 3})
        self.assertIn("schema_version", payload)

    def test_objective_payload_carries_objective_identity(self):
        target = self.save(objective_identity="rmse")
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["objective_identity"], "rmse")
        self.assertEqual(payload["params"], {"max_depth": 3})

    def test_plain_payload_has_no_wrapper(self):
        target = self.save()
        payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload, {"max_depth": 3})

    def test_existing_mode_is_preserved(self):
        target = self.save(preexisting="{}")
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)

    def test_symlink_target_is_rejected(self):
        with self.assertRaises(OSError):
            self.save(symlink=True)

    def test_chown_failure_is_reported_by_metadata_helper(self):
        fake_file = mock.Mock()
        fake_file.fileno.return_value = 5
        original = os.stat_result((0o100640, 1, 0, 4096, 1, 0, 0, 0, 0, 0))
        temp = os.stat_result((0o100600, 2, 0, 4096, 2, 0, 0, 0, 0, 0))
        with (
            mock.patch("Utils.os.fstat", return_value=temp),
            mock.patch("Utils.os.fchown", side_effect=PermissionError("no cap")),
            mock.patch("Utils.os.fchmod"),
        ):
            skipped, error = Utils._preserve_optuna_best_params_metadata(fake_file, original)
        self.assertTrue(skipped)
        self.assertIsInstance(error, PermissionError)

    def test_matching_owner_skips_chown_and_keeps_mode(self):
        fake_file = mock.Mock()
        fake_file.fileno.return_value = 5
        original = os.stat_result((0o100640, 7, 8, 4096, 7, 8, 0, 0, 0, 0))
        temp = os.stat_result((0o100600, 7, 8, 4096, 7, 8, 0, 0, 0, 0))
        with (
            mock.patch("Utils.os.fstat", return_value=temp),
            mock.patch("Utils.os.fchown") as fchown,
            mock.patch("Utils.os.fchmod") as fchmod,
        ):
            skipped, error = Utils._preserve_optuna_best_params_metadata(fake_file, original)
        self.assertFalse(skipped)
        self.assertIsNone(error)
        fchown.assert_not_called()
        fchmod.assert_called_once()

    def test_discard_temporary_file_returns_cleanup_error(self):
        class BrokenPath:
            name = "broken.tmp"

            def unlink(self, missing_ok=False):
                raise OSError("cannot unlink")

        self.assertIsNotNone(Utils._discard_optuna_temporary_best_params(BrokenPath()))

    def test_discard_temporary_file_success_returns_none(self):
        class QuietPath:
            def unlink(self, missing_ok=False):
                return None

        self.assertIsNone(Utils._discard_optuna_temporary_best_params(QuietPath()))


if __name__ == "__main__":
    unittest.main()
