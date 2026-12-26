"""Guards the coverage gate itself; requires the Freqtrade QA image."""

import configparser
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree as ET

from coverage.config import DEFAULT_EXCLUDE, DEFAULT_PARTIAL, DEFAULT_PARTIAL_ALWAYS, CoverageConfig
from coverage.files import find_python_files
from coverage.misc import join_regex
from coverage.parser import PythonParser
from qa_support import COVERAGERC, MEASURED_TREE, REPO_ROOT, QaTestCase, temporary_directory

FLOOR = "fail_under"
PLACES = "precision"
BRANCH = "branch"
NAMESPACE_PACKAGES = "include_namespace_packages"
OMIT = "omit"
INCLUDE = "include"
# Minimum accepted branch-inclusive coverage over the complete measured tree.
MINIMUM_FLOOR = 70.0
EXCLUSION_KEYS = (
    OMIT,
    INCLUDE,
    "patch",
    "exclude_lines",
    "exclude_also",
    "partial_branches",
    "partial_also",
    "partial_branches_always",
)
COVERAGERC_SECTIONS = ["report", "run"]
COVERAGERC_SECTION_MESSAGE = (
    "coverage accepts a [coverage:run] section form; the bare parser used by this class sees it "
    "literally, so every other guard would KeyError or read an empty section"
)
COVERAGE_RUNNER = REPO_ROOT / "scripts" / "run-coverage.sh"


def _branch_counts(parser: PythonParser) -> dict[int, int]:
    """Exactly what Analysis._total_branches() sums — coverage/results.py:148-150.

    `arcs()` is built from the AST alone and never consults `excluded`, so an arc-set
    comparison on it is identically green in every scenario. `exit_counts()` is that set
    with excluded endpoints dropped, and the raw dict differs at count-1 entries, so the
    `> 1` filter is both necessary and sufficient.
    """
    return {line: n for line, n in parser.exit_counts().items() if n > 1}


def _legal_options(section: str) -> set[str]:
    """Option names coverage binds in `section`, read from its own option table.

    `spec[1]` is `"section:option"`; `spec[0]` is the ATTRIBUTE name and differs for five
    of the eight exclusion keys (`run_include` vs `include`, `exclude_list` vs
    `exclude_lines`, …). Reading `spec[0]` would falsely red any legal `omit`.
    """
    return {
        spec[1].split(":")[1]
        for spec in CoverageConfig.CONFIG_FILE_OPTIONS
        if spec[1].startswith(f"{section}:") and spec[1] != "run:_crash"
    }


class CoverageFloorTest(QaTestCase):
    def setUp(self):
        super().setUp()
        self.text = COVERAGERC.read_text()
        self.parser = configparser.ConfigParser()
        self.parser.read_string(self.text)

    def _raw_floor(self) -> str:
        """Extract fail_under by whole-line partitioning, not by regex.

        A regex such as ^fail_under\\s*=\\s*(\\S+) pulls the leading digits out of
        `fail_under = 10        # measured ...` and passes, so it cannot see the
        malformation that actually breaks the run. Whole-line partitioning yields the
        comment too, and float() then rejects it, which is the behaviour we want.
        """
        for line in self.text.splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == FLOOR:
                return value.strip()
        raise AssertionError(f"{FLOOR} is absent from {COVERAGERC}")

    def test_a_the_config_declares_exactly_the_run_and_report_sections(self):
        # Runs first alphabetically among the `test_…` names, because every other method in
        # this class reaches `self.parser` and a `[coverage:run]`-prefixed file makes that
        # access raise before any assertion here could report the real cause.
        self.assertEqual(
            sorted(self.parser.sections()),
            COVERAGERC_SECTIONS,
            COVERAGERC_SECTION_MESSAGE,
        )

    def test_the_floor_is_a_percentage_in_range(self):
        value = float(self._raw_floor())
        self.assertGreater(value, 0.0)
        self.assertLessEqual(value, 100.0)

    def test_the_floor_carries_its_measurement_provenance(self):
        """A recorded measurement must be dated, final, and sufficient for its floor."""
        lines = [line.strip() for line in self.text.splitlines()]
        index = next(i for i, line in enumerate(lines) if line.partition("=")[0].strip() == FLOOR)
        annotation = " ".join(lines[max(0, index - 2) : index])
        self.assertIn("measured", annotation)
        self.assertNotIn("PROVISIONAL", annotation)
        self.assertRegex(annotation, r"\d{4}-\d{2}-\d{2}")
        found = re.search(r"measured[^%]*?([0-9]+(?:\.[0-9]+)?)%", annotation)
        self.assertIsNotNone(found, "the floor must record the measurement it relies on")
        self.assertGreaterEqual(float(found.group(1)), float(self._raw_floor()))

    def test_branch_tracing_is_enabled(self):
        # Without it, every guard — an early return, a raise — counts as covered the
        # moment its `if` is evaluated, and the gate measures nothing useful.
        self.assertTrue(self.parser.getboolean("run", BRANCH))

    def test_unexecuted_files_stay_in_the_denominator(self):
        self.assertTrue(self.parser.getboolean("report", NAMESPACE_PACKAGES))

    def test_precision_is_fine_enough_for_the_gate_to_compare_what_it_prints(self):
        # coverage's predicate is `round(total, precision) < fail_under`, so at 0 a run
        # up to half a point BELOW the floor passes, and the same divergence reaches the
        # CLI exit code.
        precision = self.parser.getint("report", PLACES)
        self.assertGreaterEqual(precision, 1)

    def test_the_floor_is_bound_in_the_section_coverage_reads_it_from(self):
        # coverage binds fail_under as `report:fail_under` ONLY. The same key under [run]
        # is silently inert, which would leave the gate dead while the value, the
        # numeric floor and range checks still passed.
        self.assertIn(FLOOR, self.parser["report"])
        self.assertNotIn(FLOOR, self.parser["run"])

    def test_no_production_code_is_excluded_by_any_other_key(self):
        # `omit` was only the first way to shrink the denominator: `exclude_lines`,
        # `exclude_also` and the partial_* family are the same lever under other names.
        # An UNRECOGNISED key only warns (`config.py:349-354`), so a misplaced key is
        # silently inert rather than fatal — the danger is an unnoticed no-op.
        for section in COVERAGERC_SECTIONS:
            for key in EXCLUSION_KEYS:
                with self.subTest(section=section, key=key):
                    self.assertNotIn(key, self.parser[section])

    def test_every_present_option_is_a_legal_name_for_its_section(self):
        # The eight-key absence assertion cannot see a TYPO — `exclude_line` is not
        # `exclude_lines` — and a typo is silently inert. Reading the legal names from
        # coverage's own option table also makes the guard self-update on a rename.
        for section in COVERAGERC_SECTIONS:
            legal = _legal_options(section)
            for key in self.parser[section]:
                with self.subTest(section=section, key=key):
                    self.assertIn(
                        key,
                        legal,
                        "coverage would warn and ignore this option, so the gate would be "
                        "weaker than it reads",
                    )

    def test_the_floor_is_never_lowered(self):
        # `.coveragerc` and README.md:545 both say "raise only, never lower", but nothing
        # enforced it. Raising the floor stays free, which is exactly the direction the
        # policy allows.
        self.assertGreaterEqual(float(self._raw_floor()), MINIMUM_FLOOR)

    def _assert_source_exclusions(self, tree: Path):
        # The SOURCE side of the same lever. coverage applies DEFAULT_EXCLUDE by
        # regex-searching the raw file text, so a pragma inside a string literal removes a
        # real statement, and `while True:` / `if True:` remove branch units — 27% of this
        # denominator — with no config key reachable at all. Parsing twice, once with the
        # defaults and once without, is exact by construction: coverage applies them only
        # when `self.exclude` is truthy, so the difference is the lever and nothing else.
        measured = {Path(p) for p in find_python_files(str(tree), True)}
        self.assertEqual(
            measured,
            set(tree.rglob("*.py")),
            "the guard must audit exactly the files coverage measures; find_python_files also "
            "admits .pyw and rejects odd-character names, so a future one turns this red with "
            "no coverage defect",
        )
        for path in sorted(measured):
            baseline = PythonParser(filename=str(path))
            baseline.parse_source()
            guarded = PythonParser(filename=str(path), exclude=join_regex(DEFAULT_EXCLUDE))
            guarded.parse_source()
            with self.subTest(module=path.name):
                self.assertEqual(
                    set(baseline.statements),
                    set(guarded.statements),
                    "coverage's default exclusions remove these statements with no config key",
                )
                self.assertEqual(
                    _branch_counts(baseline),
                    _branch_counts(guarded),
                    "coverage's default exclusions remove these branch units with no config key",
                )
                # Asserted on `baseline`: both parsers read the file identically, so naming
                # `guarded` would imply a dependency that does not exist. lines_matching is
                # not token-aware, so a comment mentioning `while True:` fails this too —
                # stricter is the safe direction, and it is documented rather than discovered.
                self.assertEqual(
                    set(),
                    baseline.lines_matching(join_regex(DEFAULT_PARTIAL + DEFAULT_PARTIAL_ALWAYS)),
                    "a branch-level default exclusion matches here",
                )

    def test_no_production_source_widens_coverage_s_default_exclusions(self):
        self._assert_source_exclusions(MEASURED_TREE)

    def test_the_config_is_the_one_coverage_resolves(self):
        # coverage looks for `.coveragerc` in the directory it is run from and does not
        # search parents, so this runs from the strategy directory with the variable
        # emptied (`config.py:652-653` tests it for truthiness, so "" is unset).
        result = subprocess.run(
            [sys.executable, "-m", "coverage", "debug", "config"],
            cwd=COVERAGERC.parent,
            env={**os.environ, "COVERAGE_RCFILE": ""},
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
        found = re.search(r"^\s*config_file:[ \t]*(.+?)[ \t]*$", result.stdout, re.MULTILINE)
        self.assertIsNotNone(found, result.stdout + result.stderr)
        self.assertEqual(COVERAGERC.resolve(), Path(found.group(1)).resolve())

    def _run_coverage(self, floor, *, tests_pass=True, xml_path=None, cwd=None):
        with temporary_directory() as directory:
            source = directory / "source"
            tests = directory / "tests"
            source.mkdir()
            tests.mkdir()
            (source / "sample.py").write_text(
                "def choose(flag):\n    if flag:\n        return 1\n    return 2\n"
            )
            expected = 1 if tests_pass else 2
            (tests / "test_sample.py").write_text(
                "import unittest\nfrom sample import choose\n"
                "class SampleTest(unittest.TestCase):\n"
                "    def test_one_branch(self):\n"
                f"        self.assertEqual(choose(True), {expected})\n"
            )
            rcfile = directory / ".coveragerc"
            rcfile.write_text(
                f"[run]\nbranch = True\nsource = {source}\n[report]\nfail_under = {floor}\n"
            )
            env = {
                **os.environ,
                "PYTHONPATH": str(source),
                "COVERAGE_RCFILE": str(rcfile),
                "COVERAGE_FILE": str(directory / ".coverage"),
            }
            env.pop("COVERAGE_XML", None)
            if xml_path is not None:
                env["COVERAGE_XML"] = str(xml_path)
            return subprocess.run(
                ["sh", str(COVERAGE_RUNNER), "-s", str(tests), "-v"],
                cwd=cwd or directory,
                env=env,
                text=True,
                capture_output=True,
                check=False,
                timeout=60,
            )

    def test_the_runner_propagates_the_actual_coverage_report_status(self):
        # The same passing suite covers only one branch: 100 fails, 50 passes.
        for floor, expected_status in ((100, 2), (50, 0)):
            with self.subTest(floor=floor):
                result = self._run_coverage(floor)
                self.assertEqual(result.returncode, expected_status, result.stdout + result.stderr)

    def test_the_runner_preserves_a_test_failure_even_above_the_coverage_floor(self):
        result = self._run_coverage(50, tests_pass=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_the_runner_writes_the_xml_report_at_coverage_xml(self):
        # Sonar consumes the exact path named by COVERAGE_XML; a fallback to
        # coverage.xml in the working directory leaves the scan without data.
        with temporary_directory() as output:
            xml = output / "ReforceXY.xml"
            result = self._run_coverage(50, xml_path=xml, cwd=output)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(xml.is_file(), result.stdout + result.stderr)
            self.assertFalse((output / "coverage.xml").exists())
            root = ET.parse(xml).getroot()
            self.assertEqual(root.tag, "coverage")
            self.assertEqual(root.attrib["lines-valid"], "4")
            self.assertEqual(root.attrib["lines-covered"], "3")
            self.assertEqual(root.attrib["branches-valid"], "2")
            self.assertEqual(root.attrib["branches-covered"], "1")
            classes = root.findall("./packages/package/classes/class")
            self.assertEqual(
                [(node.attrib["name"], node.attrib["filename"]) for node in classes],
                [("sample.py", "sample.py")],
            )
            lines = {
                node.attrib["number"]: node.attrib for node in classes[0].findall("./lines/line")
            }
            self.assertEqual(lines["3"]["hits"], "1")
            self.assertEqual(lines["4"]["hits"], "0")
            self.assertEqual(lines["2"].get("branch"), "true")
            self.assertEqual(lines["2"].get("condition-coverage"), "50% (1/2)")

    def test_the_runner_never_writes_the_xml_report_on_failure(self):
        # Stale or partial XML from a red run would be imported as current coverage.
        for floor, tests_pass, expected_status in ((100, True, 2), (50, False, 1)):
            with self.subTest(floor=floor, tests_pass=tests_pass), temporary_directory() as output:
                xml = output / "ReforceXY.xml"
                result = self._run_coverage(floor, tests_pass=tests_pass, xml_path=xml)
                self.assertEqual(result.returncode, expected_status, result.stdout + result.stderr)
                self.assertFalse(xml.exists(), result.stdout + result.stderr)

    def test_the_source_is_the_measured_tree(self):
        self.assertEqual(
            [line.strip() for line in self.parser["run"]["source"].splitlines() if line.strip()],
            ["ReforceXY/user_data"],
        )

    def test_no_other_option_declares_a_measurement_root(self):
        # `source`, `source_pkgs` and `source_dirs` are three ways of telling coverage
        # what to measure, and `plugins` can replace the file reporter that decides it.
        # Any of them alongside `source` is either a silent second root or a silent
        # change of instrument, and no other guard can see it: the spelling check
        # accepts them because coverage binds them legally.
        for key in ("source_pkgs", "source_dirs", "plugins"):
            with self.subTest(option=key):
                self.assertNotIn(
                    key,
                    self.parser["run"],
                    f"run:{key} adds a measurement surface the gate does not account for",
                )


class CoverageProvenanceRegressionTest(QaTestCase):
    def test_actual_denominator_guards_reject_config_and_source_exclusions(self):
        baseline = COVERAGERC.read_text()
        cases = (
            ("source_dirs = elsewhere", "test_no_other_option_declares_a_measurement_root"),
            ("plugins = plugin", "test_no_other_option_declares_a_measurement_root"),
            ("patch = subprocess", "test_no_production_code_is_excluded_by_any_other_key"),
            ("exclude_line = return", "test_every_present_option_is_a_legal_name_for_its_section"),
        )
        for option, method in cases:
            with self.subTest(option=option), temporary_directory() as directory:
                fixture = directory / ".coveragerc"
                fixture.write_text(baseline.replace("[run]", f"[run]\n{option}"))
                result = unittest.TestResult()
                with mock.patch.dict(globals(), COVERAGERC=fixture):
                    CoverageFloorTest(method).run(result)
                self.assertEqual(result.errors, [])
                self.assertEqual(len(result.failures), 1)
        for source in (
            "def omitted():\n    ...\n",
            "def choose(flag):\n    if True:\n        return flag\n    return None\n",
            'def choose(flag):\n    marker = "# pragma: no cover"\n    return flag\n',
        ):
            with self.subTest(source=source), temporary_directory() as directory:
                (directory / "sample.py").write_text(source)
                with self.assertRaises(AssertionError):
                    CoverageFloorTest()._assert_source_exclusions(directory)

    def test_actual_guard_rejects_invalid_and_accepts_final_dated_measurements(self):
        """Run the real guard against fixture files, including stale but valid provenance."""
        baseline = COVERAGERC.read_text()
        cases = (
            ("", False),
            ("# measured 76.0%", False),
            ("# measured 2026-10-02", False),
            ("# measured 2026-10-02 at 69.9%", False),
            ("# measured 2026-10-02 at 76.0% PROVISIONAL", False),
            ("# measured 2026-10-02 at 70.0%", True),
            ("# measured 2026-10-02 at 76.0%", True),
            ("# measured 2000-01-01 at 76.0%", True),
        )
        for annotation, valid in cases:
            with self.subTest(annotation=annotation), temporary_directory() as directory:
                fixture = directory / ".coveragerc"
                fixture.write_text(
                    "\n".join(
                        annotation if line.startswith("# measured") else line
                        for line in baseline.splitlines()
                    )
                )
                result = unittest.TestResult()
                with mock.patch.dict(globals(), COVERAGERC=fixture):
                    CoverageFloorTest("test_the_floor_carries_its_measurement_provenance").run(
                        result
                    )
                self.assertEqual(result.testsRun, 1)
                self.assertEqual(result.errors, [])
                self.assertEqual(len(result.failures), 0 if valid else 1)


if __name__ == "__main__":
    unittest.main()
