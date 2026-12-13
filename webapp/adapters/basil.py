"""Basil-1B（TSD）适配器 —— 块扩散（uniform-state block diffusion, block=32）。

Basil 是纯 PyTorch 模型（自研 byte-level BPE + looped DiT），不走 llama.cpp。
所以这个适配器起的是 `engines/basil_run.py`，由它加载模型并输出事件。

配置（models.json）：
    python        python 解释器（默认 sys.executable）
    engine        basil_run.py 的路径
    ckpt          HuggingFace 仓库名，默认 Rhine-AI/basil-1b-tsd
    mode          prefix_eb（bf16 峰值精度）| gated_of | self_of | ancestral | stepwise
    precision     bf16（T4/Ampere 可用）| fp8（需要 SM90+）
    block         32
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Iterator

from .base import Adapter


class BasilAdapter(Adapter):
    kind = "block-diffusion"
    unit = "块"
    block = 32
    note = "每块 32 个 token 并行去噪后一起提交；tpf 越高说明并行度越高"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.id = cfg.get("id", "basil")
        self.name = cfg.get("name", "Basil-1B-TSD")

    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        engine = self.cfg.get("engine") or os.path.join(here, "engines", "basil_run.py")
        # 远端执行时要用远端解释器，不能用本地 sys.executable
        remote = (self.cfg.get("via") or "").lower() == "colab"
        py = self.cfg.get("python") or ("python3" if remote else sys.executable)

        cmd = [
            py, engine,
            "--ckpt", self.cfg.get("ckpt", "Rhine-AI/basil-1b-tsd"),
            "--prompt", prompt,
            "--n", str(n),
            "--mode", self.cfg.get("mode", "prefix_eb"),
            "--precision", self.cfg.get("precision", "bf16"),
            "--block", str(self.cfg.get("block", 32)),
        ]

        self.start_clock()
        yield self.meta_event()

        cmd = self.wrap(cmd)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, bufsize=1)
        except Exception as e:
            yield {"t": "error", "msg": f"启动失败：{e}"}
            return

        n_tok = 0
        n_step = 0
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue

            t = ev.get("t")
            if t == "step":
                n_step += 1
                yield {"t": "step", "i": ev.get("i", n_step),
                       "blk": ev.get("blk"), "cands": ev.get("cands", [])}
            elif t == "commit":
                n_tok += 1
                yield {"t": "commit", "x": ev.get("x", "")}
                if n_tok % 32 == 0:
                    el = max(time.time() - self._t0, 1e-6)
                    yield {"t": "stats", "tok_s": round(n_tok / el, 1),
                           "steps": n_step}
            elif t == "error":
                yield {"t": "error", "msg": ev.get("msg", "未知错误")}
            elif t == "info":
                yield {"t": "info", "msg": ev.get("msg", "")}
            elif t == "done":
                yield {"t": "done", "tokens": ev.get("tokens", n_tok),
                       "sec": ev.get("sec"), "steps": ev.get("steps", n_step),
                       "tok_s": ev.get("tok_s"), "tpf": ev.get("tpf")}
                proc.wait()
                return

        rc = proc.wait()
        if rc != 0:
            err = (proc.stderr.read() or "")[-500:]
            yield {"t": "error", "msg": f"引擎退出码 {rc}：{err.strip()[:240]}"}
        el = max(time.time() - self._t0, 1e-6)
        yield {"t": "done", "tokens": n_tok, "sec": round(el, 2),
               "steps": n_step, "tok_s": round(n_tok / el, 1)}
