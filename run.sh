#!/bin/bash
# Colab 单元格里只跑这一行：bash /content/bds/run.sh
# 改要跑什么 -> 改这个文件 -> git push -> 单元格 Ctrl+Enter
# 这样单元格内容永远不用重打，避免 GUI 输入出错。
set -u
cd /content/bds || exit 1
git pull -q 2>/dev/null

TASK="${1:-${TASK:-all}}"
echo "== 任务: $TASK =="

case "$TASK" in
  all)      python3 bench/all_in_one.py ;;
  build)    python3 bench/build_zaya.py ;;
  diag)     echo "diag_zaya.py 已归档到 bench/archive/（问题已解决，留作追溯）" ;;
  probe)    python3 bench/bringup_zaya.py ;;
  *)        echo "未知任务: $TASK（可选 all/build/diag/probe）" ;;
esac
