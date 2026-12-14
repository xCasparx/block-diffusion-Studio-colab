#!/bin/bash
# K2-Horizon-3.7B 独立构建 —— 不和主项目的 llama.cpp 混
#
#   bash k2/setup.sh
#
# 主项目钉 4838ffb0（给 bd.cpp 用），K2 需要 ≥ b11454（架构支持合入点），
# 两个版本不兼容，所以源码目录、构建目录、二进制全部独立。
set -e

TAG=b11454                 # K2-Horizon 架构在这个 release 合入主线
SRC=/content/src-k2
BUILD=/content/bk2
MODEL_DIR=/content/models
MODEL=$MODEL_DIR/K2-Horizon-3.7B-Q5_K_M.gguf
PORT=${K2_PORT:-8898}
NGL=${K2_NGL:-99}

mkdir -p "$SRC" "$MODEL_DIR"

# ── 1) 源码 ──────────────────────────────────────────────
if [ ! -f "$SRC/ggml/include/ggml.h" ]; then
  echo "[1] 拉 llama.cpp @ $TAG"
  curl -sL --max-time 400 -o /tmp/k2-src.tgz \
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$TAG"
  tar xzf /tmp/k2-src.tgz -C "$SRC" --strip-components=1
fi

# ── 2) 编译 llama-server（分段，断点续）──────────────────
if [ ! -f "$BUILD/bin/llama-server" ]; then
  echo "[2] 编译（约 20 分钟，2 核）"
  pip install -q ninja 2>/dev/null || true
  if [ ! -d "$BUILD" ]; then
    cmake -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
      > /content/k2-cmake.log 2>&1
  fi
  timeout "${SEG:-1080}" cmake --build "$BUILD" -j"$(nproc)" \
    --target llama-server > /content/k2-build.log 2>&1 || true
fi

if [ ! -f "$BUILD/bin/llama-server" ]; then
  echo
  echo "⚠️  还没编完。重跑本脚本会接着编（ninja 增量）。"
  exit 0
fi

# ── 3) 下模型 ────────────────────────────────────────────
if [ ! -f "$MODEL" ] || [ "$(stat -c%s "$MODEL" 2>/dev/null || echo 0)" -lt 2000000000 ]; then
  echo "[3] 下载 Q5_K_M（约 2.6 GB）"
  curl -sL -C - --retry 5 -o "$MODEL" \
    "https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF/resolve/main/K2-Horizon-3.7B-Q5_K_M.gguf"
fi

# ── 4) 起服务（如果没在跑）──────────────────────────────
if ! curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/v1/models"; then
  echo "[4] 启动 llama-server :$PORT"
  setsid nohup "$BUILD/bin/llama-server" -m "$MODEL" \
    --host 127.0.0.1 --port "$PORT" -ngl "$NGL" -c 8192 \
    > /content/k2-server.log 2>&1 < /dev/null &
  for i in $(seq 1 90); do
    if curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/v1/models"; then break; fi
    sleep 2
  done
fi

echo
echo "✅ 完成"
echo "   服务: http://127.0.0.1:$PORT/v1"
echo "   模型: $MODEL ($(du -h "$MODEL" | cut -f1))"
echo
echo "把 k2/models.fragment.json 合进 webapp/models.json，然后重启工作室。"
