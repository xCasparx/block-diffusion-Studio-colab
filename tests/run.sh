#!/bin/bash
# 跑全部测试（不需要 GPU / Colab）
set -e
cd "$(dirname "$0")/.."
python3 tests/test_adapters.py
python3 tests/test_server.py
python3 tests/test_flung.py
