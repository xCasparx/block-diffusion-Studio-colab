#!/usr/bin/env python3
"""ZAYA 草稿可视化服务。

后端不做推理，只做两件事：
  1. 起 zaya-bd 子进程，把它的 JSON 事件转发成 SSE
  2. 托管静态页面

启动：
    python3 webapp/server.py --port 8000 --model /content/zaya/xxx.gguf \
        --bin /content/zaya/zaya-bd --backend-dir /content/zaya/llama-b13171

页面：http://127.0.0.1:8000
"""
import argparse
import json
import os
import queue
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

CFG = {
    "model": "",
    "bin": "",
    "backend_dir": "",
    "mode": "double",
    "ctx": "2048",
}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}


def sse_pack(event, data):
    """打包一条 SSE。data 里不能有裸换行。"""
    body = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ── 静态文件 ──────────────────────────────────────────────
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/gen"):
            return self.handle_gen()
        if path in ("/", "/index.html"):
            path = "/index.html"
        fp = os.path.normpath(os.path.join(STATIC, path.lstrip("/")))
        if not fp.startswith(STATIC) or not os.path.isfile(fp):
            self.send_error(404)
            return
        ext = os.path.splitext(fp)[1]
        with open(fp, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(ext, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    # ── 生成（SSE）────────────────────────────────────────────
    def handle_gen(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        prompt = (q.get("prompt", [""])[0] or "").strip()
        n = max(8, min(512, int(q.get("n", ["160"])[0])))
        mode = q.get("mode", [CFG["mode"]])[0]
        if mode not in ("double", "ar"):
            mode = "double"
        if not prompt:
            self.send_error(400, "empty prompt")
            return

        cmd = [
            CFG["bin"], "-m", CFG["model"],
            "-p", prompt, "-n", str(n), "-c", CFG["ctx"],
            "--mode", mode, "--stream", "--verbose", "1",
            "--backend-dir", CFG["backend_dir"],
        ]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        t0 = time.time()
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, bufsize=1)
        except Exception as e:
            self.wfile.write(sse_pack("error", {"msg": str(e)}))
            self.wfile.flush()
            return

        # 统计
        n_tok = 0
        n_acc = 0
        n_draft = 0
        n_round = 0

        def read_stderr():
            for line in proc.stderr:
                if "decode 失败" in line or "模型加载失败" in line:
                    q2.put(("error", line.strip()))

        q2 = queue.Queue()
        threading.Thread(target=read_stderr, daemon=True).start()

        self.wfile.write(sse_pack("start", {"mode": mode, "n": n}))
        self.wfile.flush()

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
                self.wfile.write(sse_pack("tok", {"x": ev.get("x", "")}))
            elif t == "round":
                n_round += 1
                acc = int(ev.get("acc", 0))
                drafts = ev.get("d", [])
                n_acc += acc
                n_draft += len(drafts)
                self.wfile.write(sse_pack("round", {
                    "p": ev.get("p"),
                    "acc": acc,
                    "d": drafts,
                    "stat": {
                        "rounds": n_round,
                        "acc": n_acc,
                        "draft": n_draft,
                        "rate": round(100.0 * n_acc / max(n_draft, 1), 1),
                        "tok_s": round(n_tok / max(time.time() - t0, 1e-6), 1),
                    },
                }))
            self.wfile.flush()

        rc = proc.wait()
        while not q2.empty():
            _, msg = q2.get()
            self.wfile.write(sse_pack("error", {"msg": msg}))
        self.wfile.write(sse_pack("done", {
            "rc": rc,
            "sec": round(time.time() - t0, 2),
            "tokens": n_tok,
            "rounds": n_round,
            "accept": n_acc,
            "draft": n_draft,
            "rate": round(100.0 * n_acc / max(n_draft, 1), 1),
        }))
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--backend-dir", required=True)
    ap.add_argument("--mode", default="double")
    ap.add_argument("--ctx", default="2048")
    a = ap.parse_args()

    CFG.update(model=a.model, bin=a.bin, backend_dir=a.backend_dir,
               mode=a.mode, ctx=a.ctx)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"[webapp] http://127.0.0.1:{a.port}  mode={a.mode}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
