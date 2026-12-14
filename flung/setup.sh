#!/bin/bash
# FLUNG-8B 独立构建 —— 不和主项目的 llama.cpp 混
#
#   bash flung/setup.sh
#
# 分段编译：每段 SEG 秒后把 build 目录打包到 /content/flung-state.tgz，
# 会话被回收也不丢。重跑本脚本会自动接着编。
set -e

SEG=${SEG:-1080}          # 每段 18 分钟
SRC=/content/src-flung     # 独立源码目录（和主项目的 /content/src 分开）
BUILD=/content/bflung
MODEL_DIR=/content/models
MODEL=$MODEL_DIR/FLUNG-8B-5.6G-Q5_K_M.gguf
STATE=/content/flung-state.tgz
BASE_COMMIT=0a06981

mkdir -p "$SRC" "$MODEL_DIR"

# ── 1) 源码（钉死 commit）────────────────────────────────
if [ ! -f "$SRC/ggml/include/ggml.h" ]; then
  echo "[1] 拉 llama.cpp @ $BASE_COMMIT"
  curl -sL --max-time 300 -o /tmp/flung-src.tgz \
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$BASE_COMMIT"
  tar xzf /tmp/flung-src.tgz -C "$SRC" --strip-components=1
fi
cd "$SRC"

# ── 2) 打补丁 ────────────────────────────────────────────
if [ ! -f .flung-patched ]; then
  echo "[2] 打上游补丁 llama.cpp-flung.patch"
  curl -sL --max-time 120 -o /tmp/flung.patch \
    "https://huggingface.co/therealluro/Luro-FLUNG-8B-Heretic-GGUF/resolve/\
f2ea354102aa4dd6c5897705cc58870ecbf0503d/llama.cpp-flung.patch"
  git apply /tmp/flung.patch
  touch .flung-patched

  # 可选：每步输出（失败不影响块级可视化）
  echo "[2b] 尝试加每步输出（可选）"
  if python3 "$(dirname "$0")/stream_steps.py" "$SRC"; then
    touch .flung-steps
  else
    echo "     跳过 —— 退化成块级可视化"
  fi
fi

# ── 3) 恢复上次的构建进度 ────────────────────────────────
if [ -f "$STATE" ] && [ ! -d "$BUILD" ]; then
  echo "[3] 恢复上次的 build 目录"
  tar xzf "$STATE" -C /content
fi

# ── 4) 编译（分段）───────────────────────────────────────
if [ ! -f "$BUILD/bin/llama-flung-cli" ]; then
  echo "[4] 编译（最多 ${SEG}s）"
  pip install -q ninja 2>/dev/null || true
  if [ ! -d "$BUILD" ]; then
    # 注意：不能加 -DLLAMA_BUILD_EXAMPLES=OFF —— flung 的目标定义在
    # examples/flung/CMakeLists.txt 里，关掉 examples 就找不到
    # llama-flung-cli 这个 target（实测报 unknown target）
    cmake -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DLLAMA_BUILD_TESTS=OFF > /content/flung-cmake.log 2>&1
  fi
  timeout $SEG cmake --build "$BUILD" -j"$(nproc)" \
    --target llama-flung-cli llama-flung-server > /content/flung-build.log 2>&1 || true
fi

# ── 5) 没编完就存档，下次接着来 ──────────────────────────
if [ ! -f "$BUILD/bin/llama-flung-cli" ]; then
  echo "[5] 未完成，打包 build 目录"
  tar czf "$STATE" -C /content bflung
  ls -la "$STATE"
  echo
  echo "⚠️  还没编完。重跑本脚本会接着编（已编的目标会跳过）。"
  exit 0
fi

# ── 6) 下模型 ────────────────────────────────────────────
if [ ! -f "$MODEL" ] || [ "$(stat -c%s "$MODEL" 2>/dev/null || echo 0)" -lt 5000000000 ]; then
  echo "[6] 下载 Q5_K_M（5.6 GB）"
  curl -sL -C - --retry 5 -o "$MODEL" \
    "https://huggingface.co/Me-Daniel/FLUNG-8B-GGUF/resolve/main/FLUNG-8B-5.6G-Q5_K_M.gguf"
fi

echo
echo "✅ 完成"
echo "   CLI : $BUILD/bin/llama-flung-cli"
echo "   模型: $MODEL ($(du -h "$MODEL" | cut -f1))"
echo "   每步事件: $([ -f "$SRC/.flung-steps" ] && echo '有' || echo '没有（块级）')"
