"""一次性拉起 ZAYA：下载 -> 诊断 GPU -> 必要时从源码编译 -> 测速。

用法（Colab 里一行）：
    !cd /content && curl -sL <repo>/tar.gz|tar xz -C /tmp && mv /tmp/...-main bds && python3 bds/bench/bringup_zaya.py
"""
import glob, json, os, re, subprocess, sys, time, urllib.request

W = "/content/zaya"
TAG = "b13171"
BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}"
GGUF = f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"
os.makedirs(W, exist_ok=True)


def ok(path, magic=None, minmb=5):
    if not os.path.exists(path) or os.path.getsize(path) < minmb * 2**20:
        return False
    if magic:
        with open(path, "rb") as f:
            return f.read(len(magic)) == magic
    return True


def fetch(urls, dst, magic=None, minmb=5):
    if ok(dst, magic, minmb):
        print(f"  ✓ 已有 {os.path.basename(dst)} ({os.path.getsize(dst)/2**20:.0f} MB)", flush=True)
        return True
    if os.path.exists(dst):
        os.remove(dst)
    for i, u in enumerate(urls, 1):
        print(f"  下载 {os.path.basename(dst)} [源 {i}/{len(urls)}]", flush=True)
        t0 = time.time()
        # 关键：低速 30s（<64KB/s）就中断，否则卡住的源会一直等
        r = subprocess.run(["curl", "-L", "-sS", "--connect-timeout", "15",
                            "--speed-limit", "65536", "--speed-time", "30",
                            "--max-time", "900", "-o", dst, u],
                           capture_output=True, text=True)
        el = time.time() - t0
        got = os.path.getsize(dst)/2**20 if os.path.exists(dst) else 0
        if ok(dst, magic, minmb):
            print(f"    ✓ {got:.0f} MB / {el:.0f}s", flush=True)
            return True
        err = (r.stderr or "").strip().splitlines()
        print(f"    ✗ {got:.0f} MB / {el:.0f}s {err[-1][:80] if err else ''}", flush=True)
        if os.path.exists(dst):
            os.remove(dst)
    return False


MIRRORS = ("https://ghproxy.net/", "https://gh-proxy.com/", "https://ghfast.top/")

# ── 1) 二进制 ──────────────────────────────────────────────────
print("\n[1] llama.cpp 预编译包（含 zaya1）", flush=True)
# 关键：二进制必须和系统 CUDA 主版本一致，否则 libggml-cuda.so 会静默加载失败。
sysmajor = "13"
for d in glob.glob("/usr/local/cuda-*"):
    m = re.search(r"cuda-(\d+)\.", d)
    if m:
        sysmajor = m.group(1)
        break
print(f"  系统 CUDA 主版本: {sysmajor}", flush=True)

# 关键：二进制的 CUDA 版本必须 <= 驱动支持的版本。
# 13.5 的 PTX 在 13.0 驱动上会报 "unsupported toolchain"，所以优先用低版本。
variants = ["12.8", "12.4", "13.0", "13.5"]
tgz = None
for v in variants:
    name = f"llama-{TAG}-bin-ubuntu-cuda-{v}-x64.tar.gz"
    dst = f"{W}/{name}"
    u = f"{BASE}/{name}"
    print(f"  尝试 CUDA {v} 版…", flush=True)
    if fetch([u] + [m + u for m in MIRRORS], dst, b"\x1f\x8b"):
        tgz = dst
        break
if not tgz:
    sys.exit("二进制下载失败")
import shutil
subprocess.run(["tar", "xzf", tgz, "-C", W], check=True)
D = f"{W}/llama-{TAG}"
# 若目录里同时存在多个版本的 .so，清掉重解压，避免混用
print("  包内 CUDA 后端:", [f for f in os.listdir(D) if "cuda" in f.lower() and f.endswith(".so")], flush=True)

# ── 2) 模型 ────────────────────────────────────────────────────
print("\n[2] 模型 Q4_K_M", flush=True)
mu = ("https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/resolve/main/"
      "Zaya1.5-8B-Diffusion-Q4_K_M.gguf")
if not fetch([mu], GGUF, b"GGUF", minmb=1000):
    sys.exit("模型下载失败")

# ── 3) GPU 诊断 ────────────────────────────────────────────────
print("\n[3] GPU 诊断", flush=True)
syscuda = sorted(glob.glob("/usr/local/cuda*/lib64") + glob.glob("/usr/local/cuda*/targets/*/lib"))
print("  系统 CUDA 目录:", syscuda[:3] or "无", flush=True)
cuda_so = [f for f in os.listdir(D) if "cuda" in f.lower() and f.endswith(".so")]
print("  包内 CUDA 后端:", cuda_so or "❌ 无", flush=True)

# 关键：libggml-cuda.so 需要 libcuda.so.1（NVIDIA 驱动库，不在 CUDA 工具链里）。
# Colab 上它可能在 /usr/lib64-nvidia 或 julia artifact 目录下 —— 全找出来加上。
drv = []
for pat in ("/usr/lib64-nvidia/libcuda.so.1",
            "/root/.julia/artifacts/*/lib/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/local/cuda*/compat/libcuda.so.1"):
    drv += [os.path.dirname(p) for p in glob.glob(pat)]
drv = list(dict.fromkeys(drv))
print("  驱动库目录:", drv or "❌ 没找到 libcuda.so.1", flush=True)

# 12.8 的二进制要 libcudart.so.12 / libcublas.so.12，系统只有 13.x。
# 用 pip 装 CUDA 12 运行时（比下 566MB 的 cudart 包快得多）。
print("  安装 CUDA 12 运行时库（pip）…", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"],
               capture_output=True)
# Colab 预装了 nvidia-cuda-runtime-cu12 / nvidia-cublas-cu12，路径固定：
c12 = []
for pat in ("/usr/local/lib/python3*/dist-packages/nvidia/cuda_runtime/lib",
            "/usr/local/lib/python3*/dist-packages/nvidia/cublas/lib",
            "/usr/local/lib/python3*/site-packages/nvidia/cuda_runtime/lib",
            "/usr/local/lib/python3*/site-packages/nvidia/cublas/lib"):
    c12 += [d for d in glob.glob(pat) if os.path.isdir(d)]
c12 = list(dict.fromkeys(c12))
print("  CUDA 12 库目录:", c12 or "❌ 没找到", flush=True)
for d in c12:
    have = [f for f in os.listdir(d) if "cudart" in f or "cublas" in f]
    print(f"    {d}: {have[:4]}", flush=True)

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = ":".join([D] + c12 + drv + syscuda + ["/usr/lib64-nvidia"])
# 这个构建用动态后端加载，必须显式告诉它 CUDA 后端在哪
# 不设 GGML_BACKEND_PATH：它只能指定单个 .so，设了就只剩一个后端，
# 而 llama.cpp 建 buffer 列表时必须同时有 CPU + CUDA。
# 默认会扫描可执行文件所在目录，libcuda.so.1 到位后就能两个都加载。
env.pop("GGML_BACKEND_PATH", None)

def gpu_used():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return -1

print("\n[4] 起服务看显存", flush=True)
subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
time.sleep(1)
logp = f"{W}/boot.log"
log = open(logp, "wb")
p = subprocess.Popen([f"{D}/llama-server", "-m", GGUF, "-ngl", "99", "-c", "2048",
                      "--port", "8899", "--no-warmup"],
                     env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
# 等「模型真正加载完」——health 200 只说明进程起来了，权重可能还在搬
loaded = False
for i in range(80):
    time.sleep(3)
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        txt = ""
    if "model loaded" in txt or "llama_model_load: model size" in txt:
        loaded = True
        break
    if p.poll() is not None:
        break
print(f"  模型加载完成: {loaded}（等了 {i*3}s）", flush=True)
time.sleep(5)
used = gpu_used()
print(f"  显存占用: {used} MiB", flush=True)

if used <= 500:
    txt = open(logp, errors="ignore").read()
    print("  ❌ 没用 GPU。日志关键行：", flush=True)
    for l in [x for x in txt.splitlines() if any(k in x.lower() for k in
              ("cuda", "backend", "device", "error", "fail", "offload"))][:12]:
        print("   ", l[:150], flush=True)
    print("\n  需要从源码编译。见 docs/RESEARCH.md 的「编译方案」。", flush=True)
    sys.exit(0)

print("\n[5] 测速", flush=True)
for _ in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8899/health", timeout=2) as h:
            if h.status == 200:
                break
    except Exception:
        time.sleep(2)

body = json.dumps({"messages": [{"role": "user",
                                 "content": "Write a Python function that checks whether a number is prime."}],
                   "max_tokens": 256, "temperature": 0.6, "top_p": 0.95,
                   "chat_template_kwargs": {"enable_thinking": False}}).encode()
t0 = time.time()
rq = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", data=body,
                            headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=1200) as h:
    j = json.loads(h.read())
tm = j.get("timings") or {}
txt = (j["choices"][0]["message"]["content"] or "")
print(f"  生成 {tm.get('predicted_n')} tok / {tm.get('predicted_ms',0)/1000:.1f}s "
      f"→ **{tm.get('predicted_per_second',0):.1f} tok/s**", flush=True)
print(f"  墙钟 {time.time()-t0:.1f}s | 输出 {len(txt)} 字符", flush=True)
print("  HEAD:", txt[:200].replace("\n", " "), flush=True)
print("\nBRINGUP_DONE", flush=True)
