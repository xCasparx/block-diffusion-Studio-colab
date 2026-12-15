"""端到端测试：起真实 server，走 /api/gen 的 SSE 和 OpenAI 接口。

不需要 GPU —— 用 mock 模型。
验证的是：server 的 SSE 格式、事件顺序、连接关闭、OpenAI 兼容层。
"""

import json
import os
import subprocess
import sys
import time
import unittest
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WEBAPP = os.path.join(HERE, "..", "webapp")
sys.path.insert(0, WEBAPP)

PORT = 8077
BASE = f"http://127.0.0.1:{PORT}"


def start_server():
    p = subprocess.Popen(
        [sys.executable, os.path.join(WEBAPP, "server.py"), "--port", str(PORT)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        cwd=WEBAPP, start_new_session=True)
    for _ in range(50):
        try:
            urllib.request.urlopen(f"{BASE}/", timeout=1)
            return p
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("server 没起来")


def read_sse(url, timeout=60):
    """读 SSE，返回 [(event, data_dict), ...]。读完（连接关闭）才返回。"""
    out = []
    with urllib.request.urlopen(url, timeout=timeout) as r:
        cur = None
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur = line[6:].strip()
            elif line.startswith("data:"):
                try:
                    out.append((cur, json.loads(line[5:].strip())))
                except Exception:
                    pass
    return out


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = start_server()

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=5)
        except Exception:
            cls.proc.kill()

    def test_index(self):
        with urllib.request.urlopen(f"{BASE}/", timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertIn(b"<!DOCTYPE html>", r.read())

    def test_models(self):
        with urllib.request.urlopen(f"{BASE}/api/models", timeout=5) as r:
            d = json.loads(r.read())
        ids = [m["id"] for m in d["models"]]
        self.assertIn("mock", ids)

    def test_sse_event_order(self):
        """SSE 必须以 meta 开头、以 done 结尾，而且连接会关闭。"""
        evs = read_sse(f"{BASE}/api/gen?model=mock&prompt=hi&n=24")
        types = [e for e, _ in evs]
        self.assertEqual(types[0], "meta")
        self.assertEqual(types[-1], "done")
        self.assertIn("step", types)
        self.assertIn("commit", types)

    def test_sse_connection_closes(self):
        """不关连接的话客户端会一直等（实测挂到 300 秒）。"""
        t0 = time.time()
        read_sse(f"{BASE}/api/gen?model=mock&prompt=hi&n=16")
        self.assertLess(time.time() - t0, 30, "SSE 没在生成结束后关闭连接")

    def test_health(self):
        with urllib.request.urlopen(f"{BASE}/health", timeout=5) as r:
            d = json.loads(r.read())
        self.assertEqual(d["status"], "ok")
        self.assertIn("mock", d["models"])

    def test_cors_header(self):
        with urllib.request.urlopen(f"{BASE}/v1/models", timeout=5) as r:
            self.assertEqual(r.headers.get("Access-Control-Allow-Origin"), "*")

    def test_options_preflight(self):
        req = urllib.request.Request(f"{BASE}/v1/chat/completions", method="OPTIONS")
        with urllib.request.urlopen(req, timeout=5) as r:
            self.assertEqual(r.status, 204)
            self.assertIn("POST", r.headers.get("Access-Control-Allow-Methods", ""))

    def test_openai_completions(self):
        body = json.dumps({"model": "mock", "prompt": "hi", "max_tokens": 16}).encode()
        req = urllib.request.Request(f"{BASE}/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())
        self.assertIn("choices", d)
        self.assertTrue(d["choices"][0]["text"])

    def test_openai_chat(self):
        body = json.dumps({
            "model": "mock",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 24,
        }).encode()
        req = urllib.request.Request(
            f"{BASE}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())
        self.assertIn("choices", d)
        self.assertTrue(d["choices"][0]["message"]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
