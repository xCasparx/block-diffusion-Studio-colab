"""ZAYA1.5-8B-Diffusion 适配器 —— 自投机（self-speculative）解码。

引擎是自写的 `zaya-bd`（见 app/zaya.cpp），`--stream` 每轮吐一行 JSON：

    {"t":"round","p":11,"acc":2,"d":[{"x":"\\n","a":1},{"x":"The","a":0}, ...]}

d[0] 是模型自己选的 token（一定接受），后面是草稿。本适配器把它翻译成通用事件。

配置（models.json 里）：
    bin           zaya-bd 可执行文件
    gguf          模型文件
    backend_dir   llama.cpp 后端 .so 所在目录
    ld_library_path  可选，追加到 LD_LIBRARY_PATH
    mode          double（默认）| ar
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Iterator

from .base import Adapter


class ZayaAdapter(Adapter):
    kind = "speculative"
    unit = "草稿"
    block = 16
    note = "一步填 16 个 mask 位，用因果注意力验证，接受多少算多少"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.id = cfg.get("id", "zaya")
        self.name = cfg.get("name", "ZAYA1.5-8B-Diffusion")

    def _env(self):
        env = dict(os.environ)
        extra = [self.cfg.get("bin_dir", ""), self.cfg.get("backend_dir", "")]
        extra += [p for p in self.cfg.get("ld_library_path", []) if p]
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join([p for p in extra if p] + ([cur] if cur else []))
        return env

    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        cmd = [
            self.cfg["bin"],
            "-m", self.cfg["gguf"],
            "-p", prompt,
            "-n", str(n),
            "-c", str(self.cfg.get("ctx", 2048)),
            "--mode", self.cfg.get("mode", "double"),
            "--stream",
            "--verbose", "1",
            "--backend-dir", self.cfg["backend_dir"],
        ]

        self.start_clock()
        yield self.meta_event()

        cmd = self.wrap(cmd)
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, env=self._env(),
            )
        except Exception as e:
            yield {"t": "error", "msg": f"启动失败：{e}"}
            return

        n_tok = 0
        n_acc = 0
        n_draft = 0
        n_step = 0
        last_emit = 0.0

        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue

            t = ev.get("t")
            if t == "tok":
                n_tok += 1
                yield {"t": "commit", "x": ev.get("x", "")}

            elif t == "round":
                n_step += 1
                acc = int(ev.get("acc", 0))
                drafts = ev.get("d", [])
                n_acc += acc
                n_draft += len(drafts)

                cands = []
                for i, d in enumerate(drafts):
                    ok = (i == 0) or bool(d.get("a"))
                    cands.append({
                        "x": d.get("x", ""),
                        "state": "accept" if ok else "reject",
                    })
                yield {"t": "step", "i": n_step, "cands": cands}

                # 被接受的部分提交
                for d in drafts[: max(1, acc + 1)]:
                    n_tok += 1
                    yield {"t": "commit", "x": d.get("x", "")}

                now = time.time()
                if now - last_emit > 0.12:
                    last_emit = now
                    el = max(now - self._t0, 1e-6)
                    yield {"t": "stats",
                           "tok_s": round(n_tok / el, 1),
                           "accept_rate": round(100.0 * n_acc / max(n_draft, 1), 1),
                           "steps": n_step,
                           "acc": n_acc,
                           "draft": n_draft}

        rc = proc.wait()
        if rc != 0:
            err = (proc.stderr.read() or "")[-400:]
            yield {"t": "error", "msg": f"引擎退出码 {rc}：{err.strip()[:200]}"}

        el = max(time.time() - self._t0, 1e-6)
        yield {"t": "done",
               "tokens": n_tok, "sec": round(el, 2), "steps": n_step,
               "accept": n_acc, "draft": n_draft,
               "accept_rate": round(100.0 * n_acc / max(n_draft, 1), 1),
               "tok_s": round(n_tok / el, 1)}
