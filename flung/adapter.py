"""FLUNG-8B 适配器 —— 可选模块，删掉 flung/ 不影响其他模型。

FLUNG 的 CLI（打了补丁的 llama.cpp）行为：

  · stdout 上**逐块**输出纯文本（每块 128 个 token，无换行、无 JSON）
  · `-v` 在 stderr 打一行统计：`[N tokens, M blocks, X forwards/block, T s, Y tok/s]`
  · 如果打了 `flung/stream_steps.py`，还会每步吐一行 JSON（`{"t":"step",...}`）

所以这里有两条路：

  1. **有每步事件**（stream_steps=True）：用 JSON 重建，正文从最后一个 accept 步取
  2. **没有**：把 stdout 的文本块当成 commit，每次读到数据算一个"步"（块级）

配置（models.json）：

    {"id": "flung", "adapter": "flung", "via": "exec", "session": "seg",
     "bin": "/content/bflung/bin/llama-flung-cli",
     "gguf": "/content/models/FLUNG-8B-5.6G-Q5_K_M.gguf",
     "block": 128, "steps": 64, "stream_steps": true}
"""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import threading
from typing import Iterator

# flung/ 是仓库根的独立包，不是 webapp/adapters 的子包，
# 所以不能用相对导入。webapp/ 在 sys.path 上（server.py 从那儿跑）。
from adapters.base import Adapter


class FlungAdapter(Adapter):
    kind = "block-diffusion"
    unit = "去噪步"
    block = 128
    note = "FLUNG-8B：每块 128 个位置，32~64 步去噪（Black Forest Labs）"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.id = cfg.get("id", "flung")
        self.name = cfg.get("name", "FLUNG-8B")
        self.kind = cfg.get("kind", "block-diffusion")
        self.block = int(cfg.get("block", 128))
        self.note = cfg.get("note", self.note)
        self.steps = int(cfg.get("steps", 64))
        self.stream_steps = bool(cfg.get("stream_steps", True))

    # ── 命令行 ────────────────────────────────────────────
    def _cmd(self, prompt: str, n: int):
        inner = [
            self.cfg["bin"],
            "-m", self.cfg["gguf"],
            "-p", prompt,
            "-n", str(n),
            "--steps", str(self.steps),
            "-ngl", str(self.cfg.get("ngl", 99)),
            "-v",
        ]
        if self.cfg.get("temp") is not None:
            inner += ["--temp", str(self.cfg["temp"])]
        return self.wrap(inner)

    def _drain_err(self, proc):
        try:
            for line in proc.stderr:
                self._err.append(line.decode("utf-8", errors="replace").rstrip())
                if len(self._err) > 200:
                    del self._err[:100]
        except Exception:
            pass

    # ── 主流程 ────────────────────────────────────────────
    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        self.start_clock()
        yield self.meta_event()

        env = dict(os.environ)
        if self.stream_steps:
            env["FLUNG_STREAM_STEPS"] = "1"

        try:
            # 用二进制管道：text=True 和 os.read 混用会有缓冲问题
            proc = subprocess.Popen(
                self._cmd(prompt, n),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, env=env,
            )
            # stderr 必须后台排空 —— -v 会打大量日志，管道 64KB 写满后
            # 子进程阻塞在 pipe_write，stdout 永远不出数据 → 死锁
            # （同一个坑在 serve_session 和 notebook 里都踩过）
            self._err = []
            self._err_thread = threading.Thread(target=self._drain_err, args=(proc,), daemon=True)
            self._err_thread.start()
        except Exception as e:
            yield {"t": "error", "msg": f"启动失败：{e}"}
            return

        buf = ""
        raw_parts: list[str] = []    # 没有每步事件时的正文（每块一段）
        last_step = None
        n_step = 0

        def drain(chunk: str) -> list[dict]:
            """把新到的文本切成完整的行，返回要发的事件。

            打了 stream_steps 的 CLI 每步吐一行 JSON；纯文本块没有换行，
            所以会留在 buf 里，最后一次性处理。
            """
            nonlocal buf, last_step, n_step
            buf += chunk
            out = []
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                s = line.strip()
                if not s:
                    continue
                ev = None
                if s.startswith("{"):
                    try:
                        ev = json.loads(s)
                    except Exception:
                        ev = None
                if isinstance(ev, dict) and ev.get("t") == "step":
                    n_step += 1
                    last_step = ev
                    out.append({"t": "step", "i": n_step,
                                "blk": ev.get("blk"),
                                "cands": ev.get("cands", [])})
                elif ev is None:
                    raw_parts.append(line)   # 纯文本块
            return out

        fd = proc.stdout.fileno()
        while True:
            r, _, _ = select.select([fd], [], [], 1.0)
            if not r:
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            for ev in drain(chunk.decode("utf-8", errors="replace")):
                yield ev

        # 收尾：缓冲里可能还有没换行的尾巴
        if buf:
            raw_parts.append(buf)

        proc.wait()
        # 等排空线程读完 —— 不等的话 _err 里可能还没出现统计行（竞态）
        self._err_thread.join(timeout=3)

        # 正文：有每步事件就用最后一步的 accept 重建，否则用纯文本
        if last_step:
            final = [c for c in last_step.get("cands", [])
                     if c.get("state") == "accept"]
            if not final:
                # --stable-stop 提前结束时，最后一步的 i 不是 steps-1，
                # 所以 state 全是 pending（实测 i=0..4 而 steps=64）。
                # 但最后一步的 ids 就是最终提交的 token，直接用它们。
                final = [c for c in last_step.get("cands", []) if c.get("x")]
            for c in final:
                if c.get("x"):
                    yield {"t": "commit", "x": c["x"]}
            tokens = len(final)
        else:
            text = "".join(raw_parts)
            if text:
                yield {"t": "commit", "x": text}
            tokens = len(text.split())

        # stderr 的统计行：`[N tokens, M blocks, X forwards/block, T s, Y tok/s]`
        # 注意不能直接 proc.stderr.read() —— 排空线程已经在读了，抢不到。
        engine_tps = None
        try:
            for line in self._err:
                m = re.search(r"([0-9.]+) tok/s", line)
                if m:
                    engine_tps = float(m.group(1))
        except Exception:
            pass

        el = max(self.elapsed(), 1e-6)
        yield {"t": "done", "tokens": tokens, "sec": round(el, 2),
               "steps": n_step,
               "tok_s": round(engine_tps or (tokens / el), 1)}
