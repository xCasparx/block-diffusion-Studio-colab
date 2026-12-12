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

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/models":
            return self.api_models()
        if u.path == "/api/gen":
            return self.api_gen(u.query)
        return self.serve_static(u.path)

    # ── 静态 ─────────────────────────────────────────────────
    def serve_static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        fp = os.path.normpath(os.path.join(STATIC, path.lstrip("/")))
        if not fp.startswith(STATIC) or not os.path.isfile(fp):
            self.send_error(404)
            return
        body = open(fp, "rb").read()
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

    # ── 生成（SSE）───────────────────────────────────────────
    def api_gen(self, query):
        q = urllib.parse.parse_qs(query)
        prompt = (q.get("prompt", [""])[0] or "").strip()
        model_id = q.get("model", [""])[0]
        n = max(8, min(512, int(q.get("n", ["160"])[0])))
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
