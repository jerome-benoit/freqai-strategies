#!/bin/sh
# Run unittest discovery and propagate both test and coverage-report failures.
set -eu

python -m coverage run -m unittest discover "$@"
if [ -n "${COVERAGE_XML:-}" ]; then
  python -m coverage xml -o "${COVERAGE_XML}"
fi
echo "::group::Coverage"
status=0
python -m coverage report || status=$?
echo "::endgroup::"
exit "$status"
