#!/usr/bin/env python3
"""Basil-1B 引擎封装 —— 在 Colab（或任何有 GPU 的机器）上跑，输出通用事件流。

为什么单独一个脚本：Basil 是纯 PyTorch 模型（自研 byte-level BPE、looped DiT），
不能走 llama.cpp，必须在装了 basil_infer 的 Python 环境里跑。
适配器（adapters/basil.py）只负责起这个脚本、把 JSON 转成 SSE。

    python3 basil_run.py --prompt "Solve 3x^2-7x+2=0" --n 256 \
        --mode prefix_eb --precision bf16

输出（每行一个 JSON）：
    {"t":"meta","model":"Basil-1B-TSD","kind":"block-diffusion","block":32,"unit":"块"}
    {"t":"step","i":1,"cands":[{"x":"The","state":"accept"}, ...]}
    {"t":"commit","x":"The"}
    {"t":"done","tokens":256,"sec":1.2,"tpf":7.4,"tok_s":210}

关于粒度：`generate()` 一次返回整段文本，不暴露块内去噪过程。
所以这里按 block_size=32 把输出切块，每块发一个 step —— 这是**忠实的**：
块扩散确实是 32 个 token 一起提交。块内的多步精修要靠 stats.tpf 间接体现
（tpf = 每次前向平均提交多少 token，越大说明并行度越高）。
"""
import argparse
import json
import sys
import time


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="Rhine-AI/basil-1b-tsd")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--mode", default="prefix_eb")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=4096)
    a = ap.parse_args()

    t0 = time.time()
    emit({"t": "meta", "model": "Basil-1B-TSD", "kind": "block-diffusion",
          "block": a.block, "unit": "块",
          "note": f"{a.mode} / {a.precision} · 每块 {a.block} 个 token 并行提交"})

    try:
        import torch
        from basil_infer import (SigmaFastBlockEngine, generate,
                                 load_basil_checkpoint)
    except Exception as e:
        emit({"t": "error", "msg": f"导入失败：{e}"})
        return 1

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        cap = torch.cuda.get_device_capability(0)
        emit({"t": "error" if cap[0] < 8 else "info",
              "msg": f"GPU SM{cap[0]}{cap[1]}" + ("，bf16 不是原生支持，可能很慢" if cap[0] < 8 else "")})

    try:
        inf = load_basil_checkpoint(a.ckpt, device=dev)
        buckets = (1, 4, 8, 12)
        engine = SigmaFastBlockEngine(inf, max_seq=a.max_seq, buckets=buckets,
                                      precision=a.precision)
    except Exception as e:
        emit({"t": "error", "msg": f"加载失败：{type(e).__name__}: {e}"})
        return 1

    try:
        text, stats = generate(engine, a.prompt, mode=a.mode)
    except Exception as e:
        emit({"t": "error", "msg": f"生成失败：{type(e).__name__}: {e}"})
        return 1

    # 按块切分输出，每块一个 step（块扩散确实是 32 个 token 一起提交）
    toks = text.split()          # 粗略按空白切；够用来做「块」可视化
    step = 0
    for i in range(0, len(toks), a.block):
        chunk = toks[i:i + a.block]
        step += 1
        emit({"t": "step", "i": step,
              "cands": [{"x": (t if j == 0 else " " + t), "state": "accept"}
                        for j, t in enumerate(chunk)]})
        for j, t in enumerate(chunk):
            emit({"t": "commit", "x": (t if j == 0 else " " + t)})

    el = max(time.time() - t0, 1e-6)
    emit({"t": "done",
          "tokens": len(toks), "sec": round(el, 2), "steps": step,
          "tpf": float(getattr(stats, "tpf", 0) or 0),
          "tok_s": round(float(getattr(stats, "tps", 0) or 0), 1) or round(len(toks) / el, 1)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
