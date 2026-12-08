#!/usr/bin/env bash
# Reproduce every number, test and figure in results/ (about 2 minutes, CPU only, no API key).
set -euo pipefail
python -m src.build_curated
python -m src.backtest
python -m src.behavior_tests
python -m src.live_demo
python -m src.make_figures
python -m tests.test_llm_loop_mock
