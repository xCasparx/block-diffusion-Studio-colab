#!/bin/bash
# FLUNG-8B —— 10 秒恢复 CUDA 产物（不用再编 76 分钟）
#
#   bash flung/restore.sh
#
# 产物：GitHub Release v1.0-flung-cuda / flung-bin.tgz（59 MB，bin/ 含
#       llama-flung-cli + libllama + libggml-cuda）
# 模型：FLUNG-8B-5.6G-Q5_K_M.gguf（5.6 GB，HuggingFace）
set -e
BIN_TGZ="https://github.com/xCasparx/block-diffusion-Studio-colab/releases/download/v1.0-flung-cuda/flung-bin.tgz"
MODEL="/content/models/FLUNG-8B-5.6G-Q5_K_M.gguf"

mkdir -p /content/bflung /content/models

if [ ! -x /content/bflung/bin/llama-flung-cli ]; then
  echo "[1] 下 CUDA 产物（59 MB）"
  curl -sL --retry 5 -o /tmp/flung-bin.tgz "$BIN_TGZ"
  tar xzf /tmp/flung-bin.tgz -C /content/bflung
fi

if [ ! -f "$MODEL" ] || [ "$(stat -c%s "$MODEL" 2>/dev/null || echo 0)" -lt 5000000000 ]; then
  echo "[2] 下模型（5.6 GB）"
  curl -sL -C - --retry 5 -o "$MODEL" \
    "https://huggingface.co/Me-Daniel/FLUNG-8B-GGUF/resolve/main/FLUNG-8B-5.6G-Q5_K_M.gguf"
fi

ls -la /content/bflung/bin/llama-flung-cli
echo "✓ FLUNG 就绪"
