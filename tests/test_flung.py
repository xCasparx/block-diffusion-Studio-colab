"""FLUNG 适配器测试 —— 用假 CLI 验证解析逻辑，不需要真模型。

假 CLI 模仿 llama-flung-cli 的行为：
  · FLUNG_STREAM_STEPS=1 时每步吐一行 JSON（带 blk）
  · 否则只吐纯文本（块级）
  · -v 往 stderr 打日志
"""

import os
import stat
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.insert(0, ROOT)

from flung.adapter import FlungAdapter  # noqa: E402

FAKE_CLI = r'''#!/usr/bin/env python3
import sys, os, json, time

if os.environ.get("FLUNG_STREAM_STEPS"):
    # 两块，每块 3 步；最后一步 accept
    for blk in range(2):
        for s in range(3):
            cands = []
            for k in range(4):
                last = (s == 2)
                cands.append({"x": "ab"[k % 2], "state": "accept" if last else "pending",
                              "chg": 1 if s > 0 else 0})
            print(json.dumps({"t": "step", "i": s, "blk": blk, "cands": cands}), flush=True)
            time.sleep(0.005)
else:
    sys.stdout.write("hello"); sys.stdout.flush()
    time.sleep(0.01)
    sys.stdout.write(" world"); sys.stdout.flush()

# -v 的统计行（stderr），同时打一堆日志测死锁
for i in range(300):
    sys.stderr.write("[fake] " + "x" * 200 + "\n")
sys.stderr.write("[4 tokens, 2 blocks, 2.0 forwards/block, 0.50 s, 8.0 tok/s]\n")
sys.stderr.flush()
'''


class TestFlungAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fd, cls.cli = tempfile.mkstemp(suffix=".py")
        os.write(fd, FAKE_CLI.encode())
        os.close(fd)
        os.chmod(cls.cli, os.stat(cls.cli).st_mode | stat.S_IEXEC)

    @classmethod
    def tearDownClass(cls):
        try:
            os.unlink(cls.cli)
        except OSError:
            pass

    def make(self, **kw):
        cfg = {"id": "flung", "bin": self.cli, "gguf": "/nonexistent",
               "steps": 3, "stream_steps": True}
        cfg.update(kw)
        return FlungAdapter(cfg)

    def test_step_events_with_blk(self):
        a = self.make()
        evs = list(a.generate("hi", 8))
        steps = [e for e in evs if e["t"] == "step"]
        self.assertEqual(len(steps), 6)
        self.assertEqual({e["blk"] for e in steps}, {0, 1})   # blk 必须有
        self.assertEqual(evs[0]["t"], "meta")

    def test_commits_from_last_step(self):
        a = self.make()
        evs = list(a.generate("hi", 8))
        text = "".join(e["x"] for e in evs if e["t"] == "commit")
        self.assertTrue(len(text) > 0)

    def test_stderr_does_not_deadlock(self):
        """-v 的日志写 60KB+ 不能卡死。"""
        a = self.make()
        t0 = time.time()
        evs = list(a.generate("hi", 8))
        self.assertLess(time.time() - t0, 5, "被 stderr 管道卡住了")
        self.assertEqual(evs[-1]["t"], "done")

    def test_tps_from_stderr(self):
        a = self.make()
        evs = list(a.generate("hi", 8))
        self.assertEqual(evs[-1]["tok_s"], 8.0)

    def test_stable_stop_all_pending(self):
        """--stable-stop 提前结束：最后一步 i 不是 steps-1，state 全是 pending。
        这时要退回用最后一步的 cands 当正文（实测正文为空 bug）。"""
        # 用 steps=99 让假 CLI 的 i 永远到不了 steps-1
        a = self.make(steps=99)
        evs = list(a.generate("hi", 8))
        text = "".join(e["x"] for e in evs if e["t"] == "commit")
        self.assertTrue(len(text) > 0, "全是 pending 时正文不能为空")
        self.assertEqual(evs[-1]["t"], "done")

    def test_raw_text_fallback(self):
        """没打 stream_steps 补丁时退化成块级纯文本。"""
        a = self.make(stream_steps=False)
        evs = list(a.generate("hi", 8))
        text = "".join(e["x"] for e in evs if e["t"] == "commit")
        self.assertEqual(text.strip(), "hello world")
        self.assertEqual(evs[-1]["t"], "done")


if __name__ == "__main__":
    unittest.main(verbosity=2)
