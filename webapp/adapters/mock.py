"""Mock 适配器 —— 不加载任何模型，回放一段固定的去噪过程。

用途：
  1. 没有 GPU 时测 UI / API（`--model mock`）
  2. 调试前端渲染，不用等模型
  3. 演示（界面效果和真模型一样，只是内容是假的）

配置：models.json 里
    {"id":"mock","adapter":"mock","name":"Mock（演示用）","enabled":true,
     "kind":"block-diffusion","block":8,"delay":0.12}
"""

from __future__ import annotations

import time
from typing import Iterator

from .base import Adapter

# 一段真实的块扩散轨迹：每块 8 个位置，分两步定稿
SCRIPT = [
    ("<think>", ["<think>", "\n", "The", " user", " wants"], [" a", " Python", " function"]),
    ("", ["to", " check", " if", " a", " number", " is"], [" prime", "."]),
    ("", ["I", " should"], [" write", " a", " loop"]),
    ("", ["from", " 2", " to", " the", " square"], [" root"]),
    ("", ["and", " check", " divisibility", "."], ["\n"]),
    ("", ["Let", " me"], [" write", " it"]),
    ("", [":"], ["\n"]),
    ("", ["def", " is_prime", "(", " n", ")"], [":"]),
]


class MockAdapter(Adapter):
    kind = "block-diffusion"
    unit = "去噪步"
    block = 8
    note = "演示用：固定的块扩散轨迹，不加载模型"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.id = cfg.get("id", "mock")
        self.name = cfg.get("name", "Mock（演示用）")
        self.kind = cfg.get("kind", "block-diffusion")
        self.block = int(cfg.get("block", 8))

    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        self.start_clock()
        yield self.meta_event()

        delay = float(self.cfg.get("delay", 0.12))
        n_step = 0
        n_tok = 0
        for blk_i, (first, mid, rest) in enumerate(SCRIPT, start=1):
            # 第一步：先定稿前半（first + mid）
            done = ([first] if first else []) + mid
            cands = [{"x": x, "state": "accept"} for x in done]
            cands += [{"x": "", "state": "pending"}] * (self.block - len(cands))
            n_step += 1
            yield {"t": "step", "i": n_step, "blk": blk_i, "cands": cands}
            for x in done:
                n_tok += 1
                yield {"t": "commit", "x": x}
            time.sleep(delay)

            # 第二步：把剩下的填满
            cands2 = [{"x": x, "state": "accept"} for x in done + rest]
            cands2 += [{"x": "", "state": "pending"}] * (self.block - len(cands2))
            n_step += 1
            yield {"t": "step", "i": n_step, "blk": blk_i, "cands": cands2}
            for x in rest:
                n_tok += 1
                yield {"t": "commit", "x": x}
            yield {"t": "stats", "tok_s": round(n_tok / max(self.elapsed(), 1e-6), 1),
                   "steps": n_step}
            time.sleep(delay)

        yield {"t": "done", "tokens": n_tok, "sec": round(self.elapsed(), 2),
               "steps": n_step, "tok_s": round(n_tok / max(self.elapsed(), 1e-6), 1)}
