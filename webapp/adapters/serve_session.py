"""常驻引擎会话 —— 解决「每个请求都重新加载 12.5 GB 模型」的问题。

实测（Clover 35B，T4）：
    总耗时 103 秒，其中生成 0.9 秒，模型加载 102 秒
    → 99% 的时间在加载

`bd --serve` 是 bd.cpp 自带的常驻模式：从 stdin 读一行 prompt，
往 stdout 写事件。模型只加载一次。

    请求：<prompt>\n
    响应：流式事件（--stream / --stream-steps）+ {"done":1,"tokens":N,...}

**限制**：常驻进程不能跨 `colab exec` 调用存活。
所以只有工作室服务跑在 Colab 本机（`via: local`）时才用得上。

    {"id":"clover", "via":"local", "persistent": true, ...}
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Iterator


class ServeSession:
    """一个常驻的 `bd --serve` 进程。线程安全（串行化请求）。"""

    def __init__(self, cmd: list[str], env: dict, name: str = "engine"):
        self.cmd = cmd
        self.env = env
        self.name = name
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._err_lines: list[str] = []
        self._start()

    # ── 生命周期 ──────────────────────────────────────────
    def _start(self):
        # errors="replace" 是必须的：bd.cpp 按字节级 BPE 吐 token piece，
        # 单个 token 可能是半个多字节字符（中文/emoji），严格解码会直接崩。
        self._proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, errors="replace",
            bufsize=1, env=self.env,
        )
        # stderr 必须有人在读 —— 否则管道写满 64KB 后引擎会卡死（踩过）
        threading.Thread(target=self._drain_err, daemon=True).start()

    def _drain_err(self):
        try:
            for line in self._proc.stderr:
                self._err_lines.append(line.rstrip())
                if len(self._err_lines) > 200:
                    del self._err_lines[:100]
        except Exception:
            pass

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def restart(self):
        self.close()
        self._start()

    def close(self):
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            # 三个管道都要关 —— 不然 ResourceWarning: unclosed file
            # （进程退出后 fd 还在，长期运行会泄漏）
            for f in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if f:
                        f.close()
                except Exception:
                    pass
        self._proc = None

    # ── 请求 ──────────────────────────────────────────────
    def ask(self, prompt: str, timeout: float = 600) -> Iterator[dict]:
        """发一条 prompt，逐个 yield 引擎吐的事件。"""
        with self._lock:
            if not self.alive():
                self.restart()

            try:
                self._proc.stdin.write(prompt.replace("\n", " ") + "\n")
                self._proc.stdin.flush()
            except Exception as e:
                yield {"t": "error", "msg": f"写入失败：{e}"}
                self.restart()
                return

            t0 = time.time()
            while True:
                if time.time() - t0 > timeout:
                    yield {"t": "error", "msg": "引擎超时"}
                    self.restart()
                    return
                line = self._proc.stdout.readline()
                if not line:
                    err = " / ".join(self._err_lines[-3:])
                    yield {"t": "error", "msg": f"引擎退出：{err[:200]}"}
                    self.restart()
                    return

                s = line.strip()
                if not s:
                    continue
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except Exception:
                    continue

                # 结束标记
                if ev.get("done") or "text" in ev:
                    yield {"t": "done_raw", "ev": ev}
                    return
                if "error" in ev:
                    yield {"t": "error", "msg": str(ev["error"])}
                    return
                # 流式事件
                if ev.get("t") == "step":
                    yield {"t": "step", "i": ev.get("i"), "blk": ev.get("blk"),
                           "cands": ev.get("cands", [])}
                elif isinstance(ev.get("t"), str):
                    # bd.cpp 的 --stream：{"t":"<文本>"}
                    yield {"t": "commit", "x": ev["t"]}
