#!/usr/bin/env python3
"""扩散模型工作室 —— 通用后端。

它不认模型，只认 models.json 里的 adapter。加新模型：
  1. 写一个 adapters/xxx.py（继承 Adapter，yield 通用事件）
  2. 在 adapters/__init__.py 的 REGISTRY 注册
  3. 在 models.json 加一条
前端一行不用改。

启动：
    python3 webapp/server.py --port 8000
    python3 webapp/server.py --port 8000 --models path/to/models.json
"""
import argparse
import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from adapters import build as build_adapter

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

STATE = {
    "models_path": os.path.join(HERE, "models.json"),
    "models": [],        # 原始配置
    "index": {},         # id -> cfg
}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


def load_models(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ms = [m for m in data.get("models", []) if m.get("enabled", True)]
    STATE["models"] = ms
    STATE["index"] = {m["id"]: m for m in ms}
    return ms


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def end_headers(self):
        # 所有响应都带 CORS —— 别的网页/工具可以直接调 /v1 接口
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/models":
            return self.api_models()
        if u.path == "/api/gen":
            return self.api_gen(u.query)
        if u.path == "/v1/models":
            return self.oai_models()
        if u.path == "/health":
            return self.health()
        return self.serve_static(u.path)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            return self.jerr(400, "invalid JSON")
        if u.path == "/v1/chat/completions":
            return self.oai_chat(body)
        if u.path == "/v1/completions":
            return self.oai_completions(body)
        return self.jerr(404, "unknown endpoint")

    # ── 静态 ─────────────────────────────────────────────────
    def serve_static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        fp = os.path.normpath(os.path.join(STATIC, path.lstrip("/")))
        if not fp.startswith(STATIC) or not os.path.isfile(fp):
            self.send_error(404)
            return
        with open(fp, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(os.path.splitext(fp)[1], "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # ── 模型清单 ─────────────────────────────────────────────
    def api_models(self):
        out = []
        for m in STATE["models"]:
            try:
                a = build_adapter(m)
                out.append({"id": m["id"], "name": a.name, "kind": a.kind,
                            "unit": a.unit, "block": a.block, "note": a.note})
            except Exception as e:
                out.append({"id": m.get("id"), "name": m.get("name", m.get("id")),
                            "kind": "unknown", "error": str(e)})
        body = json.dumps({"models": out}, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", MIME[".json"])
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def health(self):
        b = json.dumps({
            "status": "ok",
            "models": [m["id"] for m in STATE["models"]],
            "time": int(time.time()),
        }, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", MIME[".json"])
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def jerr(self, code, msg):
        b = json.dumps({"error": {"message": msg, "type": "invalid_request_error"}},
                       ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", MIME[".json"])
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    # ── OpenAI 兼容 ──────────────────────────────────────────
    def oai_models(self):
        data = []
        for m in STATE["models"]:
            data.append({"id": m["id"], "object": "model",
                         "created": 0, "owned_by": "studio"})
        b = json.dumps({"object": "list", "data": data},
                       ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", MIME[".json"])
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _pick(self, model):
        cfg = STATE["index"].get(model)
        if cfg is None and STATE["models"]:
            cfg = STATE["models"][0]
        return cfg

    def _prompt_from_messages(self, msgs):
        """把 OpenAI messages 压成一个 prompt。

        我们的引擎都只吃纯文本，所以取最后一条 user 消息；
        如果有多轮，用简单的角色前缀拼起来。
        """
        if not msgs:
            return ""
        if len(msgs) == 1:
            return str(msgs[0].get("content", ""))
        parts = []
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content
                                  if isinstance(c, dict))
            if role == "system":
                parts.append(f"[system] {content}")
            elif role == "assistant":
                parts.append(f"[assistant] {content}")
            else:
                parts.append(content)
        return "\n".join(parts)

    def _collect(self, cfg, prompt, n):
        """跑一次生成，收集成 (text, tokens, err)。非流式接口共用。"""
        text = ""
        tokens = 0
        adapter = None
        try:
            adapter = build_adapter(cfg)
            for ev in adapter.generate(prompt, n):
                if ev.get("t") == "commit":
                    text += ev.get("x", "")
                    tokens += 1
                elif ev.get("t") == "error":
                    return text, tokens, ev.get("msg", "engine error")
        except Exception as e:
            return text, tokens, str(e)
        finally:
            # 之前非流式路径没关 adapter —— clover 的子进程会残留
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
        return text, tokens, None

    def _completion_id(self):
        return "chatcmpl-" + os.urandom(8).hex()

    def oai_chat(self, body):
        model = body.get("model") or (STATE["models"][0]["id"] if STATE["models"] else "")
        cfg = self._pick(model)
        if not cfg:
            return self.jerr(400, "no model configured")
        prompt = self._prompt_from_messages(body.get("messages") or [])
        if not prompt.strip():
            return self.jerr(400, "empty messages")
        n = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
        n = max(8, min(1024, n))
        stream = bool(body.get("stream"))

        cid = self._completion_id()
        created = int(time.time())

        if not stream:
            text, usage_tok, err = self._collect(cfg, prompt, n)
            if err:
                return self.jerr(500, err)
            resp = {
                "id": cid, "object": "chat.completion", "created": created,
                "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 0, "completion_tokens": usage_tok,
                          "total_tokens": usage_tok},
            }
            b = json.dumps(resp, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", MIME[".json"])
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return

        # 流式
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def chunk(delta, finish=None):
            obj = {"id": cid, "object": "chat.completion.chunk",
                   "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta,
                                "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

        chunk({"role": "assistant", "content": ""})
        adapter = None
        try:
            adapter = build_adapter(cfg)
            for ev in adapter.generate(prompt, n):
                t = ev.get("t")
                if t == "commit" and ev.get("x"):
                    chunk({"content": ev.get("x")})
                elif t == "error":
                    self.wfile.write(b"data: " + json.dumps(
                        {"error": {"message": ev.get("msg", "")}},
                        ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
        except Exception as e:
            try:
                self.wfile.write(b"data: " + json.dumps(
                    {"error": {"message": str(e)}}).encode() + b"\n\n")
            except Exception:
                pass
        finally:
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass
        chunk({}, finish="stop")
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def oai_completions(self, body):
        model = body.get("model") or (STATE["models"][0]["id"] if STATE["models"] else "")
        cfg = self._pick(model)
        if not cfg:
            return self.jerr(400, "no model configured")
        prompt = body.get("prompt") or ""
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        if not str(prompt).strip():
            return self.jerr(400, "empty prompt")
        n = max(8, min(1024, int(body.get("max_tokens") or 256)))
        text, _tok, err = self._collect(cfg, str(prompt), n)
        if err:
            return self.jerr(500, err)
        resp = {"id": "cmpl-" + os.urandom(6).hex(), "object": "text_completion",
                "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}]}
        b = json.dumps(resp, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", MIME[".json"])
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    # ── 生成（SSE）───────────────────────────────────────────
    def api_gen(self, query):
        q = urllib.parse.parse_qs(query)
        prompt = (q.get("prompt", [""])[0] or "").strip()
        model_id = q.get("model", [""])[0]
        try:
            n = max(8, min(512, int(q.get("n", ["160"])[0])))
        except (TypeError, ValueError):
            n = 160
        if not prompt:
            self.send_error(400, "empty prompt")
            return
        cfg = STATE["index"].get(model_id) or (STATE["models"][0] if STATE["models"] else None)
        if not cfg:
            self.send_error(400, "no model configured")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        adapter = None
        try:
            adapter = build_adapter(cfg)
            for ev in adapter.generate(prompt, n):
                t = ev.get("t", "msg")
                self.wfile.write(sse(t, {k: v for k, v in ev.items() if k != "t"}))
                self.wfile.flush()
        except Exception as e:
            try:
                self.wfile.write(sse("error", {"msg": str(e)}))
                self.wfile.flush()
            except Exception:
                pass
        finally:
            # HTTP/1.1 + 没有 Content-Length/chunked，不主动关的话
            # 客户端会一直等下一块数据（SSE 没有「结束」标记）。
            self.close_connection = True
            if adapter is not None:
                try:
                    adapter.close()
                except Exception:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--models", default=STATE["models_path"])
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()

    ms = load_models(a.models)
    print(f"[studio] 模型: {[m['id'] for m in ms]}", flush=True)
    print(f"[studio] http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
