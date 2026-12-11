"""探测：ZAYA1.5-8B-Diffusion 在 T4 上跑 AR 有多快。

用 llama.cpp 官方预编译包（b13171，含 zaya1 架构）+ Q4_K_M GGUF。
"""
import os, re, subprocess, sys, time

W = "/content/zaya"
os.makedirs(W, exist_ok=True)
TAG = "b13171"
BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"

BIN = f"{W}/llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
RT = f"{W}/cudart-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
GGUF = f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"


def _ok(path, want_gz):
    """校验：文件存在、够大、且真的是 gzip（1f 8b）或 GGUF（47 47 55 46）。"""
    if not os.path.exists(path):
        return False
    n = os.path.getsize(path)
    if n < 5 * 2**20:
        return False
    with open(path, "rb") as f:
        magic = f.read(4)
    if want_gz:
        return magic[:2] == b"\x1f\x8b"
    return magic == b"GGUF"


def get(url, dst, want_gz=False, mirrors=()):
    if _ok(dst, want_gz):
        print(f"  已有 {os.path.basename(dst)} ({os.path.getsize(dst)/2**20:.0f} MB)", flush=True)
        return
    if os.path.exists(dst):
        os.remove(dst)
    # 直连失败时依次试镜像（代理环境常见 502 / 返回 HTML）
    cands = [url] + [m + url for m in mirrors]
    for i, u in enumerate(cands):
        print(f"  下载 {os.path.basename(dst)} … (源 {i+1}/{len(cands)})", flush=True)
        subprocess.run(["curl", "-L", "-C", "-", "--retry", "3", "--retry-delay", "2",
                        "-sS", "--max-time", "1800", "-o", dst, u])
        if _ok(dst, want_gz):
            print(f"    ✓ {os.path.getsize(dst)/2**20:.0f} MB", flush=True)
            return
        got = os.path.getsize(dst) / 2**20 if os.path.exists(dst) else 0
        print(f"    ✗ 无效（{got:.0f} MB，前 4 字节不是预期格式）", flush=True)
        if os.path.exists(dst):
            os.remove(dst)
    raise RuntimeError(f"所有源都失败: {url}")


print("[1] llama.cpp 预编译包", flush=True)
MIRROR = ("https://ghproxy.net/", "https://gh-proxy.com/")
get(f"{BASE}/llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", BIN, want_gz=True, mirrors=MIRROR)
subprocess.run(["tar", "xzf", BIN, "-C", W], check=True)

# cudart 是可选：Colab 自带 CUDA 运行时，多数情况不需要。
# 566MB 在代理下容易失败，失败就跳过，靠系统 CUDA。
try:
    get(f"{BASE}/cudart-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", RT, want_gz=True, mirrors=MIRROR)
    subprocess.run(["tar", "xzf", RT, "-C", W], check=True)
    print("  cudart 已解压", flush=True)
except Exception as e:
    print(f"  cudart 跳过（{e}）—— 用系统 CUDA", flush=True)
print("  解压完成", flush=True)

# 找 llama-cli
cli = None
for root, _, files in os.walk(W):
    for f in files:
        if f == "llama-cli":
            cli = os.path.join(root, f)
            break
    if cli:
        break
print("  llama-cli:", cli, flush=True)
if not cli:
    sys.exit(1)

libdir = os.path.dirname(cli)
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = f"{libdir}:{env.get('LD_LIBRARY_PATH','')}"

print("\n[2] 模型 Q4_K_M (5.61GB)", flush=True)
get("https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/resolve/main/"
    "Zaya1.5-8B-Diffusion-Q4_K_M.gguf", GGUF, want_gz=False)
print(f"  大小 {os.path.getsize(GGUF)/2**30:.2f} GiB", flush=True)

print("\n[3] 起 llama-server 测速度", flush=True)
srv = None
for root, _, files in os.walk(W):
    if "llama-server" in files:
        srv = os.path.join(root, "llama-server")
        break
print("  llama-server:", srv, flush=True)
if not srv:
    sys.exit(1)

PORT = 8899
log = open(f"{W}/server.log", "wb")
proc = subprocess.Popen([srv, "-m", GGUF, "-ngl", "99", "-c", "4096",
                         "--host", "127.0.0.1", "--port", str(PORT),
                         "--temp", "0.6", "--top-p", "0.95", "--no-warmup"],
                        env=env, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)

import json, urllib.request
ok = False
for i in range(180):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as h:
            if h.status == 200:
                ok = True
                break
    except Exception:
        pass
    if proc.poll() is not None:
        break
    time.sleep(2)

if not ok:
    print("  服务没起来，日志末尾：", flush=True)
    print(open(f"{W}/server.log", errors="ignore").read()[-1500:], flush=True)
    sys.exit(1)
print("  服务就绪", flush=True)

body = json.dumps({
    "messages": [{"role": "user",
                  "content": "Write a Python function that checks whether a number is prime."}],
    "max_tokens": 256, "temperature": 0.6, "top_p": 0.95,
    "chat_template_kwargs": {"enable_thinking": False},
}).encode()
t0 = time.time()
rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                            headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=1200) as h:
    j = json.loads(h.read())
el = time.time() - t0

txt = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
tm = j.get("timings") or {}
print(f"\n  墙钟 {el:.1f}s", flush=True)
if tm:
    print(f"  prompt {tm.get('prompt_n')} tok / {tm.get('prompt_ms',0)/1000:.1f}s "
          f"({tm.get('prompt_per_second',0):.1f} tok/s)", flush=True)
    print(f"  生成 {tm.get('predicted_n')} tok / {tm.get('predicted_ms',0)/1000:.1f}s "
          f"→ **{tm.get('predicted_per_second',0):.1f} tok/s**", flush=True)
print(f"  输出 {len(txt)} 字符", flush=True)
print("  HEAD:", txt[:220].replace("\n", " "), flush=True)
print("  TAIL:", txt[-140:].replace("\n", " "), flush=True)

proc.terminate()
print("\nPROBE_DONE", flush=True)
