"""适配器基类 —— 所有扩散/投机模型都实现这个接口。

设计目标：网页只认「事件」，不认模型。以后加新模型（LLaDA、Dream、Clover、
任何块扩散/掩码扩散/自投机模型）只需要写一个 adapter，前端一行不改。

## 统一事件协议（v2）

适配器 yield 的每个事件是一个 dict，`t` 字段区分类型：

    {"t": "meta",   "model": str, "kind": str, "block": int, "unit": str}
        kind: "speculative"（自投机） | "block-diffusion"（块扩散）
              | "masked-diffusion"（整段掩码扩散） | "ar"（纯自回归）
        unit: 前端显示的单位，比如 "草稿" / "去噪步"

    {"t": "step",   "i": int, "cands": [{"x": str, "state": str, "score": float?}]}
        state: "accept" | "reject" | "pending"
        —— 一步就是「一次并行提出若干个候选」。前端把它画成一行。

    {"t": "commit", "x": str}
        —— 确定下来的 token，前端写进正文。

    {"t": "stats",  "tok_s": float, "accept_rate": float, "steps": int, ...}
        —— 可选，实时统计。

    {"t": "done",   "tokens": int, "sec": float, ...}
    {"t": "error",  "msg": str}

## 一个 adapter 最少要做的

    class MyAdapter(Adapter):
        kind = "block-diffusion"
        unit = "去噪步"

        def prepare(self): ...          # 可选：加载/编译/检查
        def generate(self, prompt, n):  # 必须实现：yield 上面的事件
            ...
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Iterator


class Adapter:
    """所有适配器的基类。"""

    #: 模型标识（对应 models.json 的 id）
    id: str = ""
    #: 展示名
    name: str = ""
    #: 类型：speculative / block-diffusion / masked-diffusion / ar
    kind: str = "ar"
    #: 前端显示的单位
    unit: str = "步"
    #: 一次并行提出多少个候选（用于前端布局提示）
    block: int = 1
    #: 一句话说明，前端可以显示
    note: str = ""

    def __init__(self, cfg: dict):
        self.cfg = cfg or {}
        self._t0 = 0.0

    # ── 生命周期 ──────────────────────────────────────────────
    def prepare(self) -> None:
        """加载模型、编译、检查文件等。可以抛异常，server 会转成 error 事件。"""

    def close(self) -> None:
        """释放资源（子进程等）。"""

    # ── 核心 ──────────────────────────────────────────────────
    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        """生成。必须 yield meta/step/commit/done。"""
        raise NotImplementedError

    # ── 远程执行 ──────────────────────────────────────────────
    def wrap(self, cmd: list) -> list:
        """把命令包成「在 Colab 会话里跑」。

        models.json 里写 "via": "colab", "session": "zaya"，
        命令就会变成 `colab ssh -s zaya -- <cmd...>`。
        好处：stdout 直接流回来，不用端口转发、不用 SSH 隧道。
        """
        env = self.cfg.get("env") or {}
        inner = [str(c) for c in cmd]
        if env:
            # `env K=V ... cmd` —— 远端 shell 会正确解析
            inner = ["env"] + [f"{k}={v}" for k, v in env.items()] + inner
        via = (self.cfg.get("via") or "").lower()
        # 会话名优先级：环境变量 > models.json > 默认。
        # 硬编码会话名很脆（会话改名后整个服务 500，踩过），所以留了 env 覆盖。
        sess = (os.environ.get("COLAB_SESSION")
                or self.cfg.get("session")
                or "colab")
        if via == "colab":
            return ["colab", "ssh", "-s", sess, "--"] + inner

        if via == "exec":
            # 走内核而不是 SSH：`colab ssh` 一次只能一个连接（429），
            # `colab exec` 没这个限制，更适合「服务器反复起子进程」的场景。
            import os as _os
            import tempfile
            # ipykernel 的 stdout 没有 fileno()，不能直接继承给子进程。
            # 用管道逐行转发。
            code = (
                "import subprocess, sys\n"
                f"_p = subprocess.Popen({inner!r}, stdout=subprocess.PIPE,\n"
                "                      stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                "for _line in _p.stdout:\n"
                "    sys.stdout.write(_line)\n"
                "    sys.stdout.flush()\n"
                "_p.wait()\n"
            )
            fd, path = tempfile.mkstemp(prefix="studio_cmd_", suffix=".py")
            with _os.fdopen(fd, "w") as f:
                f.write(code)
            return ["colab", "exec", "-s", sess, "-f", path, "--timeout", "0"]

        return inner

    # ── 工具 ──────────────────────────────────────────────────
    def meta_event(self) -> dict:
        return {
            "t": "meta",
            "model": self.name or self.id,
            "kind": self.kind,
            "block": self.block,
            "unit": self.unit,
            "note": self.note,
        }

    def elapsed(self) -> float:
        return time.time() - self._t0 if self._t0 else 0.0

    def start_clock(self) -> None:
        self._t0 = time.time()


class ProcRunner:
    """跑子进程，逐行读 stdout；stderr 后台排空。

    为什么要有它：`stderr=subprocess.PIPE` 但没人读 → 管道写满 64KB 后
    子进程阻塞在 write() 上，整个生成卡死（serve_session 踩过，已修；
    但 zaya / basil / clover 的非常驻路径之前还是裸 Popen，同样的坑）。

    用法：
        r = ProcRunner(cmd, env=env)
        for ev in r.events(): ...       # 或 for line in r.lines(): ...
        rc = r.wait()
        err = r.stderr_tail()
    """

    def __init__(self, cmd, env=None):
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env, errors="replace",
        )
        self._err: list[str] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        try:
            for line in self.proc.stderr:
                with self._lock:
                    self._err.append(line)
                    if len(self._err) > 400:      # 只留最后一段
                        del self._err[:200]
        except Exception:
            pass

    def lines(self):
        """stdout 原始行（含非 JSON 的统计行，如 bd.cpp 的 `[bd] ...`）。"""
        for line in self.proc.stdout:
            yield line

    def events(self):
        """stdout 里的 JSON 行（解析失败 / 非 JSON 行静默跳过）。"""
        for line in self.lines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

    def wait(self) -> int:
        return self.proc.wait()

    def stderr_tail(self, n: int = 400) -> str:
        with self._lock:
            return "".join(self._err)[-n:]

    def terminate(self):
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass
