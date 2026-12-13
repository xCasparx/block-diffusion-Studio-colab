#!/bin/bash
# 用 colab CLI 跑脚本：建会话 -> 上传 -> 执行 -> 停会话
#
# 用法：
#   bash tools/colab_run.sh <脚本路径> [会话名] [--keep]
#
# 例：
#   bash tools/colab_run.sh bench/all_in_one.py zaya
#   bash tools/colab_run.sh bench/build_zaya.py zaya --keep
set -u
SCRIPT="${1:?用法: colab_run.sh <脚本> [会话名] [--keep]}"
SESS="${2:-work}"
KEEP="${3:-}"
BASE=$(basename "$SCRIPT")

[ -f "$SCRIPT" ] || { echo "找不到脚本: $SCRIPT"; exit 1; }

echo "== 1) 建会话 $SESS（T4）=="
colab new -s "$SESS" --gpu T4 2>&1 | grep -E "READY|Error|error|Unavailable" | tail -2

echo "== 2) 上传 $BASE =="
colab upload -s "$SESS" "$SCRIPT" "/content/$BASE" 2>&1 | grep -vE "^$|new version|silence" | tail -2

echo "== 3) 执行 =="
colab exec -s "$SESS" -f "/content/$BASE" --timeout 0 2>&1 | grep -vE "new version|silence this check"

if [ "$KEEP" != "--keep" ]; then
  echo "== 4) 停会话 =="
  colab stop "$SESS" 2>&1 | grep -vE "new version|silence" | tail -1
else
  echo "== 会话 $SESS 已保留（用完记得 colab stop $SESS）=="
fi
