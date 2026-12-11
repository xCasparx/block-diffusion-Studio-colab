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


def get(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 10 * 2**20:
        print(f"  已有 {os.path.basename(dst)}", flush=True)
        return
    print(f"  下载 {os.path.basename(dst)} …", flush=True)
    r = subprocess.run(["curl", "-L", "-C", "-", "--retry", "5", "-sS", "-o", dst, url])
    if r.returncode != 0 or not os.path.exists(dst):
        raise RuntimeError(f"下载失败: {url}")


print("[1] llama.cpp 预编译包", flush=True)
get(f"{BASE}/llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", BIN)
get(f"{BASE}/cudart-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz", RT)
for t in (BIN, RT):
    subprocess.run(["tar", "xzf", t, "-C", W], check=True)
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
    "Zaya1.5-8B-Diffusion-Q4_K_M.gguf", GGUF)
print(f"  大小 {os.path.getsize(GGUF)/2**30:.2f} GiB", flush=True)

print("\n[3] 跑起来（n=128，看架构是否支持）", flush=True)
t0 = time.time()
r = subprocess.run(
    [cli, "-m", GGUF, "-ngl", "99", "-c", "4096", "--temp", "0.6", "--top-p", "0.95",
     "-p", "Write a Python function that checks whether a number is prime.", "-n", "128", "-no-cnv"],
    env=env, capture_output=True, text=True, timeout=1800)
el = time.time() - t0
print("  rc =", r.returncode, f"| {el:.0f}s", flush=True)

out = r.stdout
err = r.stderr
m = re.search(r"([\d.]+) tokens per second", err)
if not m:
    m = re.search(r"([\d.]+) t/s", err)
print(f"  速度: {m.group(1) if m else '?'} tok/s", flush=True)
print(f"  输出 {len(out)} 字符", flush=True)
print("  HEAD:", out[:200].replace("\n", " "), flush=True)
print("  TAIL:", out[-160:].replace("\n", " "), flush=True)
if r.returncode != 0:
    print("  --- stderr 末尾 ---", flush=True)
    print("\n".join(err.splitlines()[-18:]), flush=True)

print("\nPROBE_DONE", flush=True)
