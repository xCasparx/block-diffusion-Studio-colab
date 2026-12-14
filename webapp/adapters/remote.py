"""通用 OpenAI 兼容远端适配器 —— 一个适配器解锁所有「自带 API」的引擎。

为什么需要它：越来越多的推理引擎自己就提供 OpenAI 兼容接口，
不需要我们再写一个解码器：

| 引擎 | 命令 | 适用 |
| --- | --- | --- |
| `llama-server` | `llama-server -m x.gguf --port 8898` | 任意 GGUF（含 K2-Horizon） |
| `vllm serve` | `vllm serve MODEL --port 8898` | HF 权重 |
| `sglang serve` | `sglang serve --model-path ...` | K2-Horizon / Uno-Plus |

所以我们只要做一件事：**把它的 SSE 流转成我们的事件协议**。

配置（models.json）：

    {"id": "k2", "adapter": "remote", "kind": "ar",
     "base_url": "http://127.0.0.1:8898", "model_name": "k2-horizon",
     "max_tokens": 1024, "temperature": 1.0, "top_p": 0.95}

    # 也可以让它自己拉起引擎（Colab 上方便）
    {"id": "k2", "adapter": "remote",
     "base_url": "http://127.0.0.1:8898",
     "spawn": ["/content/bk2/bin/llama-server", "-m", "/content/models/k2.gguf",
               "--port", "8898", "-ngl", "99", "-c", "8192"]}

**注意**：远端是 AR 模型时没有「步」的概念，所以只发 commit + stats，
前端会显示成纯流式（和 ZAYA 的 AR 路径一样）。
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Iterator

from .base import Adapter


# 哪些 spawn 命令已经拉起过（类级，跨请求复用）——
# server.py 每个请求都 build 一个新 adapter，用实例变量的话
# 每次请求都会再拉一个引擎（实测会堆进程）
_SPAWNED: dict = {}


class RemoteAdapter(Adapter):
    kind = "ar"
    unit = "token"
    block = 1
    note = "OpenAI 兼容远端（llama-server / vLLM / SGLang）"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.id = cfg.get("id", "remote")
        self.name = cfg.get("name", "Remote")
        self.kind = cfg.get("kind", "ar")
        self.block = int(cfg.get("block", 1))
        self.note = cfg.get("note", self.note)
        self.base_url = (cfg.get("base_url") or "http://127.0.0.1:8080").rstrip("/")
        self.model_name = cfg.get("model_name") or self.id
        self._proc = None
        self._spawned = False

    # ── 引擎自启 ──────────────────────────────────────────
    def _ensure_engine(self):
        """配置了 spawn 就负责把引擎拉起来（只拉一次，跨请求）。"""
        spawn = self.cfg.get("spawn")
        if not spawn or not self.cfg.get("base_url"):
            return
        key = (self.base_url, tuple(spawn))
        if key in _SPAWNED:
            return
        _SPAWNED[key] = True
        if self._healthy():
            return

        env = dict(os.environ)
        env.update({k: str(v) for k, v in (self.cfg.get("env") or {}).items()})
        try:
            self._proc = subprocess.Popen(
                self.cfg["spawn"], env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as e:
            _SPAWNED.pop(key, None)      # 失败了要能重试
            raise RuntimeError(f"引擎启动失败：{e}")

        # 等它起来（大模型加载要时间）
        deadline = time.time() + float(self.cfg.get("startup_timeout", 300))
        while time.time() < deadline:
            if self._healthy():
                return
            if self._proc.poll() is not None:
                _SPAWNED.pop(key, None)
                raise RuntimeError("引擎进程退出了，检查 spawn 命令和显存")
            time.sleep(2)
        _SPAWNED.pop(key, None)
        raise RuntimeError("引擎启动超时")

    def _healthy(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/v1/models", method="GET")
            with urllib.request.urlopen(req, timeout=4) as r:
                return r.status == 200
        except Exception:
            return False

    # ── 生成 ──────────────────────────────────────────────
    def generate(self, prompt: str, n: int) -> Iterator[dict]:
        self.start_clock()
        yield self.meta_event()

        try:
            self._ensure_engine()
        except Exception as e:
            yield {"t": "error", "msg": str(e)}
            return

        body = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(n or self.cfg.get("max_tokens", 512)),
            "stream": True,
        }
        for k in ("temperature", "top_p", "top_k", "repetition_penalty"):
            if self.cfg.get(k) is not None:
                body[k] = self.cfg[k]

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            # Connection: close 是必须的 —— 引擎默认 keep-alive，
            # 不关连接的话 for raw in r 在最后一块之后会一直阻塞，
            # SSE 永远不 flush（实测 300 秒超时，但引擎那边 0.9 秒就生成完了）
            headers={"Content-Type": "application/json",
                     "Accept": "text/event-stream",
                     "Connection": "close"},
            method="POST",
        )

        n_chunk = 0
        n_char = 0
        try:
            with urllib.request.urlopen(req, timeout=float(self.cfg.get("timeout", 900))) as r:
                for raw in r:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        d = json.loads(payload)
                    except Exception:
                        continue

                    if "error" in d:
                        yield {"t": "error", "msg": str(d["error"])[:200]}
                        return

                    for ch in d.get("choices") or []:
                        delta = ch.get("delta") or {}
                        # 推理模型（K2-Horizon 等）把思考放在 reasoning_content，
                        # 只读 content 的话小 max_tokens 下会拿到空串。
                        think = delta.get("reasoning_content") or ""
                        piece = (delta.get("content") or "")
                        if think and not self.cfg.get("hide_reasoning"):
                            piece = think + piece
                        if not piece:
                            continue
                        n_chunk += 1
                        n_char += len(piece)
                        # AR 模型没有「步」，但前端要看到进展 ——
                        # 每 4 个 chunk 发一个空 step，让时间线动起来
                        if n_chunk % 4 == 0:
                            yield {"t": "step", "i": n_chunk,
                                   "blk": None, "cands": []}
                        yield {"t": "commit", "x": piece}
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            yield {"t": "error", "msg": f"HTTP {e.code}：{detail}"}
            return
        except Exception as e:
            yield {"t": "error", "msg": f"请求失败：{type(e).__name__} {e}"}
            return

        el = max(self.elapsed(), 1e-6)
        yield {"t": "done", "tokens": n_chunk, "sec": round(el, 2),
               "steps": n_chunk, "tok_s": round(n_chunk / el, 1)}

    def close(self):
        if self._proc and self.cfg.get("kill_on_close") and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self._proc = None
