"""Clover-35B 适配器 —— 区块扩散（block diffusion），作为「块扩散」类模型的模板。

⚠️ 这个适配器是**接口模板**，还没接真引擎。
   要跑通，需要给 `bd.cpp` 加一个 `--stream-steps` 输出，让它每步吐一行 JSON：

       {"step":3,"cands":[{"x":"def","s":0.91,"state":"accept"}, ...]}
       {"block_done":1,"text":"def is_prime(n):","tokens":2}

   现在 bd.cpp 的 `--stream` 只在每块定稿后吐一行，看不到块内的去噪过程。
   块内过程恰恰是这个工作室最该展示的东西。

## 块扩散和自投机的区别（前端要能体现）

| | 自投机 ZAYA | 块扩散 Clover |
| --- | --- | --- |
| 一步做什么 | 16 个 mask 位并行猜 | 一个块内的 mask 位反复精修 |
| 步数 | 每步定稿 1~16 个 token | 一个块要好几步才定稿 |
| 关键指标 | 接受率 | 每块步数、联合置信度 |
| 可视化重点 | 哪些草稿被接受 | 同一个位置在几步之间怎么变 |

所以前端对 block-diffusion 要显示「位置 × 步数」的网格，而不是一行 chip。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Iterator

from .base import Adapter


class CloverAdapter(Adapter):
    kind = "block-diffusion"
    unit = "去噪步"
    block = 8
    note = "每个块反复去噪，按置信度从高到低逐步定稿"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.id = cfg.get("id", "clover")
        self.name = cfg.get("name", "Clover-35B-A3B")

    def _env(self):
        env = dict(os.environ)
        parts = [self.cfg.get("bin_dir", "")] + [p for p in self.cfg.get("ld_library_path", []) if p]
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join([p for p in parts if p] + ([cur] if cur else []))
        return env

    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        self.start_clock()
        yield self.meta_event()

        # 常驻模式：模型只加载一次（实测加载 102s、生成 0.9s，所以这个很重要）
        if self.cfg.get("persistent"):
            yield from self._generate_persistent(prompt, n)
            return

        cmd = [
            self.cfg["bin"],
            "-m", self.cfg["gguf"],
            "-p", prompt,
            "-n", str(n),
            "--block", str(self.cfg.get("block", 8)),
            "--stream",          # 每块定稿后吐一行
            "--stream-steps",    # 块内每步去噪都吐一行（可视化用）
        ]
        if self.cfg.get("preview"):
            cmd.append("--preview")
        if self.cfg.get("steps_pb"):
            cmd += ["--steps", str(self.cfg["steps_pb"])]

        cmd = self.wrap(cmd)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, bufsize=1)
            self._proc = proc          # close() 要用它来「停止生成」
        except Exception as e:
            yield {"t": "error", "msg": f"启动失败：{e}"}
            return

        n_tok = 0
        n_step = 0
        engine_tps = None   # bd.cpp 自己报的 tok/s（不含模型加载）
        for line in proc.stdout:
            line = line.strip()
            # bd.cpp 的统计行：`[bd] 24 tokens, 3 blocks, 6 steps, 1.2s, 19.44 tok/s`
            if line.startswith("[bd]") and "tok/s" in line:
                import re as _re
                m = _re.search(r"([0-9.]+) tok/s", line)
                if m:
                    engine_tps = float(m.group(1))
                continue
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
            elif isinstance(t, str) and t not in ("step", "commit", "done",
                                                  "error", "info", "meta"):
                # bd.cpp 的 --stream 格式：{"t":"<文本>"}（注意 t 就是文本本身）
                n_tok += max(1, len(t.split()))
                yield {"t": "commit", "x": t}
            elif t == "done":
                yield {"t": "done", "tokens": ev.get("tokens", n_tok),
                       "sec": ev.get("seconds"), "steps": n_step,
                       "tok_s": round(n_tok / max(self.elapsed(), 1e-6), 1)}
                proc.wait()
                return

        rc = proc.wait()
        if rc != 0:
            err = (proc.stderr.read() or "")[-400:]
            yield {"t": "error", "msg": f"引擎退出码 {rc}：{err.strip()[:200]}"}
        el = max(self.elapsed(), 1e-6)
        # 优先用引擎自报的速度（不含模型加载），否则退回总耗时估算
        tps = engine_tps if engine_tps else round(n_tok / el, 1)
        yield {"t": "done", "tokens": n_tok, "sec": round(el, 2),
               "steps": n_step, "tok_s": round(tps, 1)}

    # ── 常驻模式 ──────────────────────────────────────────
    _sessions: dict = {}          # bin+gguf -> ServeSession（类级，跨请求复用）

    def _session(self):
        from .serve_session import ServeSession
        key = (self.cfg["bin"], self.cfg["gguf"], self.cfg.get("steps_pb"))
        sess = CloverAdapter._sessions.get(key)
        if sess is None or not sess.alive():
            inner = [
                self.cfg["bin"], "-m", self.cfg["gguf"],
                "--serve", "--stream", "--stream-steps",
                "--block", str(self.cfg.get("block", 8)),
                "--steps", str(self.cfg.get("steps_pb", 8)),
                "-n", str(self.cfg.get("n_default", 256)),
                "-ngl", str(self.cfg.get("ngl", 99)),
            ]
            env = dict(os.environ)
            env.update({k: str(v) for k, v in (self.cfg.get("env") or {}).items()})
            sess = ServeSession(self.wrap(inner), env, name="clover")
            CloverAdapter._sessions[key] = sess
        return sess

    def _generate_persistent(self, prompt: str, n: int) -> Iterator[dict]:
        sess = self._session()
        n_tok = 0
        n_step = 0
        tps = None
        for ev in sess.ask(prompt):
            t = ev.get("t")
            if t == "step":
                n_step += 1
                yield {"t": "step", "i": ev.get("i", n_step),
                       "blk": ev.get("blk"), "cands": ev.get("cands", [])}
            elif t == "commit":
                n_tok += 1
                yield {"t": "commit", "x": ev.get("x", "")}
            elif t == "done_raw":
                e = ev["ev"]
                if e.get("text"):
                    yield {"t": "commit", "x": e["text"]}
                    n_tok = max(n_tok, int(e.get("tokens", 0)))
                sec = float(e.get("seconds", 0) or 0)
                if sec > 0 and e.get("tokens"):
                    tps = round(int(e["tokens"]) / sec, 1)
            elif t == "error":
                yield ev
                return

        el = max(self.elapsed(), 1e-6)
        yield {"t": "done", "tokens": n_tok, "sec": round(el, 2),
               "steps": n_step, "tok_s": tps or round(n_tok / el, 1)}

    # ── 停止生成 ──────────────────────────────────────────
    def close(self):
        """客户端断开（点了「停止」）时 server 会调这个 —— 杀掉子进程。
        常驻模式（persistent）不杀：那个 session 是跨请求共享的。"""
        if self.cfg.get("persistent"):
            return
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._proc = None
