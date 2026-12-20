#!/bin/bash
# Thin wrapper around scripts/build_report_assets.py; see its --help for the options.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec env PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON:-python3}" scripts/build_report_assets.py "$@"
