#!/usr/bin/env python3
"""FLUNG-8B 一键构建 —— 用 `colab run` 跑（跑完自动释放 VM）。

    colab run --gpu T4 --timeout 0 flung_build.py

为什么用 colab run 而不是 colab new + ssh：
  · colab new 的 session 本地心跳一停（~20 分钟不碰）就被回收
  · colab run 的 VM 在脚本运行期间一直连着，结束（含异常）自动释放
  · 这个脚本会打印进度，所以 --timeout 0 下不会超时

步骤：拉源码 0a06981 → 打 flung 补丁 → 注入每步输出 → cmake → ninja
      → 下模型 5.6GB → 跑一次验证（每步 JSON 事件 + tok/s）
"""
import os
import subprocess
import sys
import time

T0 = time.time()


def mark(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def run(cmd, check=True, env=None, tail=6):
    print(f"$ {cmd}", flush=True)
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run(cmd, shell=True, env=e, capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if out:
        lines = out.rstrip().splitlines()
        for l in lines[-tail:]:
            print("   " + l[:200], flush=True)
    if check and r.returncode != 0:
        print(f"!! 失败 rc={r.returncode}", flush=True)
        sys.exit(r.returncode)
    return r


SRC = "/content/src-flung"
BUILD = "/content/bflung"
MODEL = "/content/models/FLUNG-8B-5.6G-Q5_K_M.gguf"
PATCH = ("https://huggingface.co/therealluro/Luro-FLUNG-8B-Heretic-GGUF/"
         "resolve/f2ea354102aa4dd6c5897705cc58870ecbf0503d/llama.cpp-flung.patch")
STEPS = ("https://raw.githubusercontent.com/xCasparx/block-diffusion-Studio-colab/"
         "main/flung/stream_steps.py")

# ── 1) 源码 ──────────────────────────────────────────────
if not os.path.exists(f"{SRC}/ggml/include/ggml.h"):
    mark("拉 llama.cpp @ 0a06981")
    run("curl -sL --max-time 300 -o /tmp/flung-src.tgz "
        "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/0a06981")
    os.makedirs(SRC, exist_ok=True)
    run(f"tar xzf /tmp/flung-src.tgz -C {SRC} --strip-components=1")

# ── 2) 补丁 ──────────────────────────────────────────────
mark("打上游补丁")
run(f"curl -sL --max-time 120 -o /tmp/flung.patch '{PATCH}'")
run(f"cd {SRC} && git apply /tmp/flung.patch")

# ── 3) 每步输出注入 ──────────────────────────────────────
mark("注入每步输出")
run(f"curl -sL --max-time 60 -o /tmp/stream_steps.py {STEPS}")
r = run(f"python3 /tmp/stream_steps.py {SRC}", check=False)
if r.returncode != 0:
    mark("⚠ stream_steps 注入失败（可选）—— 退化成块级可视化")

# ── 4) cmake ─────────────────────────────────────────────
mark("cmake configure")
run("pip install -q ninja")
run(f"cmake -S {SRC} -B {BUILD} -G Ninja -DCMAKE_BUILD_TYPE=Release "
    "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF")

# ── 5) 编译 ──────────────────────────────────────────────
mark(f"编译 llama-flung-cli（{os.cpu_count()} 核）")
run(f"cmake --build {BUILD} -j{os.cpu_count()} --target llama-flung-cli")

# ── 6) 模型 ──────────────────────────────────────────────
if not os.path.exists(MODEL) or os.path.getsize(MODEL) < 5_000_000_000:
    mark("下载 Q5_K_M（5.6 GB）")
    os.makedirs("/content/models", exist_ok=True)
    run(f"curl -sL -C - --retry 5 -o {MODEL} "
        "https://huggingface.co/Me-Daniel/FLUNG-8B-GGUF/resolve/main/FLUNG-8B-5.6G-Q5_K_M.gguf")

# ── 6b) 上传构建产物到 GitHub Release（以后不用再编 73 分钟）──
GH_TOKEN = os.environ.get("GH_TOKEN")
if GH_TOKEN:
    import json as _json, urllib.request as _ur
    REPO = "xCasparx/block-diffusion-Studio-colab"
    TAG = "v1.0-flung-cuda"
    mark("打包 bin/ 并上传 Release")
    run("tar czf /content/flung-bin.tgz -C /content/bflung bin")
    size = os.path.getsize("/content/flung-bin.tgz")
    print(f"   产物 {size/1e6:.1f} MB", flush=True)

    def _api(url, data=None, method="GET", ctype="application/json"):
        req = _ur.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {GH_TOKEN}",
            "Accept": "application/vnd.github+json",
            "Content-Type": ctype,
        })
        with _ur.urlopen(req, timeout=600) as r:
            return _json.loads(r.read())

    try:
        rel = _api(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}")
    except Exception:
        rel = _api(f"https://api.github.com/repos/{REPO}/releases",
                   data=_json.dumps({"tag_name": TAG, "name": "FLUNG-8B CUDA build",
                                     "body": "FLUNG-8B CUDA 构建产物（bin/ 含 llama-flung-cli + 库）。"}).encode(),
                   method="POST")
    # 删旧资产（同名）
    for a in rel.get("assets", []):
        if a["name"] == "flung-bin.tgz":
            _api(a["url"], method="DELETE")
    up = rel["upload_url"].split("{")[0] + "?name=flung-bin.tgz"
    data = open("/content/flung-bin.tgz", "rb").read()
    req = _ur.Request(up, data=data, method="POST", headers={
        "Authorization": f"Bearer {GH_TOKEN}",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/octet-stream"})
    with _ur.urlopen(req, timeout=900) as r:
        print("   上传:", _json.loads(r.read()).get("browser_download_url"), flush=True)

# ── 7) 验证 ──────────────────────────────────────────────
mark("跑一次验证（GPU）")
run(f"FLUNG_STREAM_STEPS=1 timeout 300 {BUILD}/bin/llama-flung-cli "
    f"-m {MODEL} -p 'Hi' -n 16 -ngl 99 -v > /content/flung-run.log 2>&1", check=False, tail=0)
print("--- 统计行 ---", flush=True)
run("grep -E 'tok/s|blocks' /content/flung-run.log | tail -2", check=False)
print("--- step 事件数 ---", flush=True)
run("grep -c '^{' /content/flung-run.log", check=False)
print("--- 第一条 step 事件 ---", flush=True)
run("grep '^{' /content/flung-run.log | head -1 | cut -c1-200", check=False)
print("--- 正文 ---", flush=True)
run(r"grep -v '^{' /content/flung-run.log | grep -v '^\[' | tail -2", check=False)
mark("完成")
