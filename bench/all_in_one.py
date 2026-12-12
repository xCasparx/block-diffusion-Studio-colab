"""新服务器一键：下载 -> 验证 GPU -> 编译 zaya-bd -> 测 AR 和 double。

一次跑完，输出精简（只打印关键行），避免日志刷屏。
"""
import glob, os, subprocess, sys, time

W = "/content/zaya"
TAG = "b13171"
D = f"{W}/llama-{TAG}"
INC = f"{W}/inc"
GGUF = f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"
SRC = "/content/bds/app/zaya.cpp"
OUT = f"{W}/zaya-bd"
os.makedirs(W, exist_ok=True)
os.makedirs(INC, exist_ok=True)


def ok(p, magic=None, minmb=5):
    if not os.path.exists(p) or os.path.getsize(p) < minmb * 2**20:
        return False
    if magic:
        with open(p, "rb") as f:
            return f.read(len(magic)) == magic
    return True


def fetch(urls, dst, magic=None, minmb=5):
    if ok(dst, magic, minmb):
        print(f"  ✓ {os.path.basename(dst)} ({os.path.getsize(dst)/2**20:.0f} MB)", flush=True)
        return True
    if os.path.exists(dst):
        os.remove(dst)
    for i, u in enumerate(urls, 1):
        t0 = time.time()
        subprocess.run(["curl", "-L", "-sS", "--connect-timeout", "15",
                        "--speed-limit", "65536", "--speed-time", "30",
                        "--max-time", "900", "-o", dst, u])
        got = os.path.getsize(dst)/2**20 if os.path.exists(dst) else 0
        if ok(dst, magic, minmb):
            print(f"  ✓ {got:.0f} MB / {time.time()-t0:.0f}s", flush=True)
            return True
        print(f"  ✗ 源{i} {got:.0f} MB", flush=True)
        if os.path.exists(dst):
            os.remove(dst)
    return False


MIR = ("https://ghproxy.net/", "https://gh-proxy.com/")

# ── 1) 二进制（CUDA 12.8：13.x 的 PTX 在 13.0 驱动上跑不了）
print("[1] llama.cpp 预编译包", flush=True)
u = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
tgz = f"{W}/llama-{TAG}-cuda128.tar.gz"
if not fetch([u] + [m + u for m in MIR], tgz, b"\x1f\x8b"):
    sys.exit("二进制下载失败")
if not os.path.exists(D):
    subprocess.run(["tar", "xzf", tgz, "-C", W], check=True)

# ── 2) 模型
print("\n[2] 模型 Q4_K_M", flush=True)
mu = "https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion-GGUF/resolve/main/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"
if not fetch([mu], GGUF, b"GGUF", minmb=1000):
    sys.exit("模型下载失败")

# ── 3) 环境变量（四个条件）
print("\n[3] 组装环境", flush=True)
N = "/usr/local/lib/python3.13/dist-packages/nvidia"
c12 = [d for d in (f"{N}/cuda_runtime/lib", f"{N}/cublas/lib") if os.path.isdir(d)]
drv = []
for pat in ("/usr/lib64-nvidia/libcuda.so.1", "/root/.julia/artifacts/*/lib/libcuda.so.1",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/local/cuda*/compat/libcuda.so.1"):
    drv += [os.path.dirname(p) for p in glob.glob(pat)]
drv = list(dict.fromkeys(drv))
syscuda = sorted(glob.glob("/usr/local/cuda*/lib64"))
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = ":".join([D] + c12 + drv + ["/usr/lib64-nvidia"] + syscuda)
env.pop("GGML_BACKEND_PATH", None)
print(f"  CUDA12: {len(c12)} 个 | 驱动: {len(drv)} 个 | 系统 CUDA: {len(syscuda)} 个", flush=True)

# ── 4) 头文件 + 编译
print("\n[4] 编译 zaya-bd", flush=True)
BASE = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{TAG}"
for h in ("include/llama.h", "ggml/include/ggml.h", "ggml/include/ggml-cpu.h",
          "ggml/include/ggml-backend.h", "ggml/include/ggml-opt.h",
          "ggml/include/ggml-alloc.h", "ggml/include/ggml-cpp.h", "ggml/include/gguf.h"):
    dst = os.path.join(INC, os.path.basename(h))
    if not (os.path.exists(dst) and os.path.getsize(dst) > 100):
        subprocess.run(["curl", "-sL", "-o", dst, f"{BASE}/{h}"])
r = subprocess.run(["g++", "-O2", "-std=c++17", "-o", OUT, SRC, f"-I{INC}", f"-L{D}",
                    "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{D}"],
                   capture_output=True, text=True)
print("  rc =", r.returncode, flush=True)
if r.returncode != 0:
    errs = [l for l in (r.stderr or "").splitlines() if "error:" in l]
    print(f"  {len(errs)} 个错误:", flush=True)
    for l in errs[:12]:
        print("  ", l[:200], flush=True)
    sys.exit(1)
print("  ✓ 45KB 产物就绪" if os.path.getsize(OUT) > 10000 else "  ? 产物异常", flush=True)

# ── 5) 测两种模式
P = "Write a Python function that checks whether a number is prime."
for mode in ("double", "double-u2048"):
    print(f"\n[5] 模式 {mode}", flush=True)
    t0 = time.time()
    extra = ["--ubatch", "2048"] if mode == "double-u2048" else []
    m2 = "double" if mode.startswith("double") else mode
    r = subprocess.run([OUT, "-m", GGUF, "-p", P, "-n", "24", "--mode", m2, "-c", "2048",
                        "--backend-dir", D, "--verbose", "2"] + extra,
                       env=env, capture_output=True, text=True, timeout=1800)
    # 只打印我们自己的统计行
    for l in (r.stderr or "").splitlines():
        if l.startswith("[zaya]") or "比对" in l or "草稿" in l:
            print("  " + l, flush=True)
    print(f"  墙钟 {time.time()-t0:.0f}s | 输出 {(r.stdout or '').strip()[:120]!r}", flush=True)
    if r.returncode != 0:
        tail = [x for x in (r.stderr or "").splitlines() if "error" in x.lower() or "fail" in x.lower()]
        for l in tail[:4]:
            print("  ERR", l[:150], flush=True)

print("\nALL_IN_ONE_DONE", flush=True)
