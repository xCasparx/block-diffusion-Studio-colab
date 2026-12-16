"""适配器协议测试 —— 不需要 GPU，不需要 Colab。

用假引擎（本地 HTTP SSE 服务 / 假 bd 脚本）验证事件协议。
这些 bug 都是上真机才发现的，现在本地就能拦：

  · remote 的 SSE 读取阻塞（Connection: close）
  · reasoning_content 丢失（K2 那类推理模型）
  · serve_session 的 stderr 死锁（管道写满 → 引擎卡死）

跑法：
    cd webapp && python3 ../tests/test_adapters.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
WEBAPP = os.path.join(HERE, "..", "webapp")
sys.path.insert(0, WEBAPP)

from adapters.remote import RemoteAdapter          # noqa: E402
from adapters.serve_session import ServeSession    # noqa: E402


# ── 假 OpenAI 引擎 ────────────────────────────────────────
class FakeOpenAI(BaseHTTPRequestHandler):
    """最小 SSE 服务器，模仿 llama-server 的 /v1/chat/completions。"""

    mode = "normal"          # normal | reasoning | error
    seen_headers = {}

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        FakeOpenAI.seen_headers = dict(self.headers)

        if FakeOpenAI.mode == "error":
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "boom"}}).encode())
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = ["Hello", " world"]
        if FakeOpenAI.mode == "reasoning":
            chunks = ["Thinking...", " done."]
        for i, c in enumerate(chunks):
            delta = {"content": c} if FakeOpenAI.mode != "reasoning" else {"reasoning_content": c}
            self.wfile.write(
                f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.02)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *a):
        pass


def start_fake(mode="normal"):
    FakeOpenAI.mode = mode
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def events_of(adapter, prompt="hi", n=16):
    return list(adapter.generate(prompt, n))


# ── 假 bd（--serve 模式）─────────────────────────────────
FAKE_BD = r'''#!/usr/bin/env python3
import sys, json, time
# 模仿 bd --serve --stream --stream-steps：
# stderr 打一堆日志（测死锁），stdout 打 step / commit / done
for i in range(400):
    sys.stderr.write("[fake] loading block %d " % i + "x" * 200 + "\n")
sys.stderr.flush()
for s in range(3):
    cands = [{"x": "hi", "state": "accept"} if k < 2 else {"x": "", "state": "pending"}
             for k in range(4)]
    sys.stdout.write(json.dumps({"t": "step", "i": s + 1, "blk": 0, "cands": cands}) + "\n")
    sys.stdout.flush()
    time.sleep(0.01)
sys.stdout.write(json.dumps({"t": "hi there"}) + "\n")
sys.stdout.flush()
sys.stdout.write(json.dumps({"done": 1, "tokens": 2, "steps": 3, "seconds": 0.5}) + "\n")
sys.stdout.flush()
'''


class TestRemoteAdapter(unittest.TestCase):
    """remote 适配器 —— OpenAI 兼容远端。"""

    def test_normal_stream(self):
        srv, url = start_fake("normal")
        try:
            a = RemoteAdapter({"id": "t", "base_url": url, "model_name": "m"})
            evs = events_of(a)
            commits = [e["x"] for e in evs if e["t"] == "commit"]
            self.assertEqual("".join(commits), "Hello world")
            self.assertEqual(evs[0]["t"], "meta")
            self.assertEqual(evs[-1]["t"], "done")
            self.assertGreaterEqual(evs[-1]["tokens"], 2)
        finally:
            srv.shutdown()

    def test_reasoning_content(self):
        """K2 那类推理模型：内容在 reasoning_content，不能丢。"""
        srv, url = start_fake("reasoning")
        try:
            a = RemoteAdapter({"id": "t", "base_url": url, "model_name": "m"})
            evs = events_of(a)
            text = "".join(e["x"] for e in evs if e["t"] == "commit")
            self.assertIn("Thinking", text)
            self.assertIn("done", text)
        finally:
            srv.shutdown()

    def test_hide_reasoning(self):
        srv, url = start_fake("reasoning")
        try:
            a = RemoteAdapter({"id": "t", "base_url": url, "model_name": "m",
                               "hide_reasoning": True})
            evs = events_of(a)
            text = "".join(e["x"] for e in evs if e["t"] == "commit")
            self.assertEqual(text, "")
        finally:
            srv.shutdown()

    def test_error_response(self):
        srv, url = start_fake("error")
        try:
            a = RemoteAdapter({"id": "t", "base_url": url, "model_name": "m"})
            evs = events_of(a)
            self.assertTrue(any(e["t"] == "error" for e in evs))
        finally:
            srv.shutdown()

    def test_connection_close_header(self):
        """SSE 流要 Connection: close，否则读到最后一块会阻塞。"""
        srv, url = start_fake("normal")
        try:
            a = RemoteAdapter({"id": "t", "base_url": url, "model_name": "m"})
            events_of(a)
            hdrs = {k.lower(): v for k, v in FakeOpenAI.seen_headers.items()}
            self.assertEqual(hdrs.get("connection", "").lower(), "close")
        finally:
            srv.shutdown()


class TestServeSession(unittest.TestCase):
    """常驻会话 —— bd --serve 的封装。"""

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".py")
        os.write(fd, FAKE_BD.encode())
        os.close(fd)
        os.chmod(self.path, 0o755)

    def tearDown(self):
        try:
            os.unlink(self.path)
        except OSError:
            pass

    def test_ask_events(self):
        s = ServeSession([sys.executable, self.path], os.environ.copy(), "fake")
        try:
            evs = list(s.ask("hi"))
            types = [e["t"] for e in evs]
            self.assertEqual(types.count("step"), 3)
            self.assertEqual(types.count("commit"), 1)
            self.assertEqual(types.count("done_raw"), 1)
        finally:
            s.close()

    def test_stderr_does_not_deadlock(self):
        """stderr 写 40KB+ 不能卡死（真机踩过的死锁）。"""
        s = ServeSession([sys.executable, self.path], os.environ.copy(), "fake")
        try:
            t0 = time.time()
            evs = list(s.ask("hi"))
            self.assertLess(time.time() - t0, 5, "被 stderr 管道卡住了")
            self.assertTrue(any(e["t"] == "done_raw" for e in evs))
        finally:
            s.close()

    def test_restart_after_death(self):
        s = ServeSession([sys.executable, self.path], os.environ.copy(), "fake")
        try:
            list(s.ask("hi"))
            s._proc.kill()
            s._proc.wait()
            self.assertFalse(s.alive())
            evs = list(s.ask("hi again"))     # 应该自动重启
            self.assertTrue(any(e["t"] == "done_raw" for e in evs))
        finally:
            s.close()




class TestCloverPersistent(unittest.TestCase):
    """clover 的常驻模式（ServeSession）—— 10.6× 加速那条路径。"""

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".py")
        os.write(fd, FAKE_BD.encode())
        os.close(fd)
        os.chmod(self.path, 0o755)
        from adapters.clover import CloverAdapter
        CloverAdapter._sessions.clear()

    def tearDown(self):
        from adapters.clover import CloverAdapter
        for s in CloverAdapter._sessions.values():
            try:
                s.close()
            except Exception:
                pass
        CloverAdapter._sessions.clear()
        try:
            os.unlink(self.path)
        except OSError:
            pass

    def test_persistent_generate(self):
        from adapters.clover import CloverAdapter
        a = CloverAdapter({
            "id": "clover", "bin": self.path, "gguf": "/nonexistent",
            "persistent": True, "steps_pb": 8, "block": 8, "n_default": 32,
        })
        evs = list(a.generate("hi", 16))
        types = [e["t"] for e in evs]
        self.assertEqual(types[0], "meta")
        self.assertIn("step", types)
        self.assertIn("commit", types)
        self.assertEqual(types[-1], "done")

    def test_session_reused(self):
        """第二次请求不该重启进程（同一个 session）。"""
        from adapters.clover import CloverAdapter
        a = CloverAdapter({
            "id": "clover", "bin": self.path, "gguf": "/nonexistent",
            "persistent": True, "steps_pb": 8, "block": 8, "n_default": 32,
        })
        list(a.generate("hi", 16))
        s1 = list(CloverAdapter._sessions.values())[0]
        list(a.generate("hi again", 16))
        s2 = list(CloverAdapter._sessions.values())[0]
        self.assertIs(s1, s2)



class TestStderrDrain(unittest.TestCase):
    """非常驻路径（clover / zaya / basil 的裸 Popen）也要排空 stderr。

    之前只有 serve_session 有后台 drain 线程；zaya/basil/clover 是裸 Popen
    + stderr=PIPE 没人读 —— 引擎写满 64KB 管道就卡死。
    现在统一走 base.ProcRunner。
    """

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".py")
        os.write(fd, FAKE_BD.encode())
        os.close(fd)
        os.chmod(self.path, 0o755)

    def tearDown(self):
        try:
            os.unlink(self.path)
        except OSError:
            pass

    def test_clover_non_persistent_no_deadlock(self):
        from adapters.clover import CloverAdapter
        a = CloverAdapter({
            "id": "clover", "bin": self.path, "gguf": "/nonexistent",
            "block": 8, "steps_pb": 8, "persistent": False,
        })
        t0 = time.time()
        evs = list(a.generate("hi", 8))
        self.assertLess(time.time() - t0, 5, "被 stderr 管道卡住了")
        types = [e["t"] for e in evs]
        self.assertEqual(types[0], "meta")
        self.assertIn("step", types)
        self.assertEqual(types[-1], "done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
