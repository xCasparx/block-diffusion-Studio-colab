#!/usr/bin/env python3
"""Basil-1B 引擎封装 —— 带块内去噪可视化。

关键技巧：不改上游源码，而是**包装 `engine.forward_block`**。
采样器每做一次去噪/验证都会调用它，`xt` 就是当前块的 32 个位置；
再从调用者帧里取 `frozen`（哪些位置已定稿）和 `b`（块号），
就能逐步发出「这个块现在长什么样」。

    python3 basil_run.py --prompt "What is 17*23?" --n 64

输出（每行一个 JSON）：
    {"t":"meta","model":"Basil-1B-TSD","kind":"block-diffusion","block":32,"unit":"去噪步"}
    {"t":"step","i":3,"blk":1,"cands":[{"x":"def","state":"accept"},...]}
    {"t":"commit","x":"def"}
    {"t":"done","tokens":441,"sec":310.9,"tpf":3.8,"steps":112}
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
    ap.add_argument("--no-steps", action="store_true",
                    help="只按块发事件，不发块内去噪步")
    a = ap.parse_args()

    t0 = time.time()
    emit({"t": "meta", "model": "Basil-1B-TSD", "kind": "block-diffusion",
          "block": a.block, "unit": "去噪步",
          "note": f"{a.mode} / {a.precision} · 块内 {a.block} 个位置逐步定稿"})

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
        emit({"t": "info",
              "msg": f"GPU SM{cap[0]}{cap[1]}" +
                     ("，bf16 不是原生支持，会慢一些" if cap[0] < 8 else "")})

    try:
        inf = load_basil_checkpoint(a.ckpt, device=dev)
        engine = SigmaFastBlockEngine(inf, max_seq=a.max_seq,
                                      buckets=(1, 4, 8, 12),
                                      precision=a.precision)
    except Exception as e:
        emit({"t": "error", "msg": f"加载失败：{type(e).__name__}: {e}"})
        return 1

    # ── 钩子：每次 forward_block 都看一眼块里现在是什么 ──────────
    state = {"step": 0, "blk": -1}
    orig_fb = engine.forward_block

    def decode_one(tok):
        try:
            return inf.decode([tok], skip_special_tokens=False) or ""
        except Exception:
            return ""

    def hooked(*args, **kw):
        out = orig_fb(*args, **kw)
        if a.no_steps:
            return out
        try:
            loc = sys._getframe(1).f_locals
            frozen = loc.get("frozen")
            valid = loc.get("valid")
            blk = loc.get("b", state["blk"])
            xt = args[0] if args else kw.get("xt")
            row = xt[0].tolist()
            frz = frozen.tolist() if frozen is not None else [False] * len(row)
            vld = valid.tolist() if valid is not None else [True] * len(row)

            state["step"] += 1
            state["blk"] = blk
            cands = []
            for i, tok in enumerate(row):
                if not vld[i]:
                    continue
                cands.append({"x": decode_one(tok),
                              "state": "accept" if frz[i] else "pending"})
            if cands:
                emit({"t": "step", "i": state["step"], "blk": blk,
                      "cands": cands})
        except Exception as e:
            emit({"t": "info", "msg": f"钩子跳过：{type(e).__name__}"})
        return out

    engine.forward_block = hooked

    try:
        text, stats = generate(engine, a.prompt, mode=a.mode)
    except Exception as e:
        emit({"t": "error", "msg": f"生成失败：{type(e).__name__}: {e}"})
        return 1

    # ── 定稿：把整段文本按块切分提交（钩子已经画过过程了）────────
    toks = text.split()
    for i in range(0, len(toks), a.block):
        chunk = toks[i:i + a.block]
        for j, t in enumerate(chunk):
            emit({"t": "commit", "x": (t if j == 0 else " " + t)})

    el = max(time.time() - t0, 1e-6)
    emit({"t": "done",
          "tokens": len(toks), "sec": round(el, 2), "steps": state["step"],
          "tpf": float(getattr(stats, "tpf", 0) or 0),
          "tok_s": round(float(getattr(stats, "tps", 0) or 0), 1) or round(len(toks) / el, 1)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
