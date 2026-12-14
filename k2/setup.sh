#!/bin/bash
# K2-Horizon-3.7B —— 用官方预编译二进制（不用编 45 分钟）
#
#   bash k2/setup.sh
#
# 实测 T4：47.44 tok/s（GPU），模型占显存 3.8 GB。
#
# 三个坑（都踩过）：
#   1. 预编译包解压出子目录 llama-b11454/，二进制在里面
#   2. 必须用 cuda-12.8 的包（13.4 的 PTX 比 Colab 驱动的 13.0 新，报
#      "PTX was compiled with an unsupported toolchain"）
#   3. LD_LIBRARY_PATH 必须含 /usr/lib64-nvidia（驱动库 libcuda.so.1），
#      否则 --list-devices 显示 (none)，静默退回 CPU
set -e

VER=b11454
BASE="https://github.com/ggml-org/llama.cpp/releases/download/$VER"
ROOT=/content/bk2
DIST=$ROOT/llama-$VER
CUDART=$ROOT/cudart
MODEL=/content/models/k2.gguf
PORT=${K2_PORT:-8898}

# ── 1) 二进制 ────────────────────────────────────────────
if [ ! -x "$DIST/llama-server" ]; then
  echo "[1] 下载 llama.cpp $VER（cuda-12.8, x64）"
  mkdir -p "$ROOT" "$CUDART"
  curl -sL --max-time 900 -o /content/llama-bin.tgz \
    "$BASE/llama-$VER-bin-ubuntu-cuda-12.8-x64.tar.gz"
  tar xzf /content/llama-bin.tgz -C "$ROOT"

  echo "[1b] 下载 CUDA 运行时（594 MB）"
  curl -sL --max-time 900 -o /content/cudart.tgz \
    "$BASE/cudart-llama-$VER-bin-ubuntu-cuda-12.8-x64.tar.gz"
  tar xzf /content/cudart.tgz -C "$CUDART"
fi

# 找 libcudart 所在目录
CUDART_LIB=$(dirname "$(find "$CUDART" -name 'libcudart.so.12' | head -1)")
export LD_LIBRARY_PATH="$DIST:$CUDART_LIB:/usr/lib64-nvidia"

# ── 2) 自检：必须能看到 CUDA0 ────────────────────────────
echo "[2] 设备自检"
DEVS=$("$DIST/llama-server" --list-devices 2>&1 | grep -c "CUDA0" || true)
if [ "$DEVS" -eq 0 ]; then
  echo "  ✗ 看不到 CUDA0 —— 检查 /usr/lib64-nvidia 是否存在"
  "$DIST/llama-server" --list-devices 2>&1 | head -5
  exit 1
fi
echo "  ✓ CUDA0 可用"

# ── 3) 模型 ──────────────────────────────────────────────
# 注意：仓库叫 K2-Horizon-3.7B-GGUF，但文件名叫 K2-Horizon-4B-*
if [ ! -f "$MODEL" ] || [ "$(stat -c%s "$MODEL" 2>/dev/null || echo 0)" -lt 3000000000 ]; then
  echo "[3] 下载 Q5_K_M（3.6 GB）"
  mkdir -p /content/models
  curl -sL -C - --retry 5 -o "$MODEL" \
    "https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/resolve/main/K2-Horizon-4B-Q5_K_M.gguf"
fi

# ── 4) 起服务 ────────────────────────────────────────────
if ! curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/v1/models"; then
  echo "[4] 启动 llama-server :$PORT"
  pkill -f "llama-server" 2>/dev/null || true
  sleep 2
  # env 必须内联：export 在 setsid nohup 下不生效（踩过）
  setsid nohup env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
    "$DIST/llama-server" -m "$MODEL" \
    --host 127.0.0.1 --port "$PORT" -ngl 99 -c 8192 \
    > /content/k2-server.log 2>&1 < /dev/null &
  for i in $(seq 1 180); do
    if curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/v1/models"; then break; fi
    sleep 2
  done
fi

echo
echo "✅ 完成"
echo "   服务: http://127.0.0.1:$PORT/v1"
echo "   显存: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
echo "   测速: curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \\"
echo "           -d '{\"model\":\"k2\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":60}'"
