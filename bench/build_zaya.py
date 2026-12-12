"""编译 zaya.cpp：用 b13171 的预编译 .so + 同版本头文件。"""
import glob, os, subprocess, sys

W = "/content/zaya"
TAG = "b13171"
D = f"{W}/llama-{TAG}"
INC = f"{W}/inc"
SRC = "/content/bds/app/zaya.cpp"
OUT = f"{W}/zaya-bd"
BASE = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{TAG}"

os.makedirs(INC, exist_ok=True)

print("[1] 取头文件", flush=True)
headers = ["include/llama.h", "ggml/include/ggml.h", "ggml/include/ggml-cpu.h",
           "ggml/include/ggml-backend.h", "ggml/include/ggml-opt.h",
           "ggml/include/ggml-alloc.h", "ggml/include/ggml-cpp.h",
           "ggml/include/gguf.h"]
for h in headers:
    dst = os.path.join(INC, os.path.basename(h))
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
        continue
    subprocess.run(["curl", "-sL", "-o", dst, f"{BASE}/{h}"])
    ok = os.path.exists(dst) and os.path.getsize(dst) > 100
    print(f"  {os.path.basename(h):<20} {'✓' if ok else '✗'} "
          f"{os.path.getsize(dst) if os.path.exists(dst) else 0} B", flush=True)

print("\n[2] 包内库", flush=True)
libs = sorted(os.path.basename(f) for f in glob.glob(f"{D}/*.so*"))
print("  ", libs, flush=True)
if not any("libllama" in l for l in libs):
    print("  ❌ 没有 libllama.so —— 预编译包不带库，只能从源码编译", flush=True)
    sys.exit(1)

print("\n[3] 编译", flush=True)
cmd = ["g++", "-O2", "-std=c++17", "-o", OUT, SRC,
       f"-I{INC}", f"-L{D}", "-lllama", "-lggml", "-lggml-base",
       f"-Wl,-rpath,{D}"]
r = subprocess.run(cmd, capture_output=True, text=True)
print("  rc =", r.returncode, flush=True)
if r.returncode != 0:
    errs = [l for l in (r.stderr or "").splitlines() if "error:" in l]
    print(f"  --- {len(errs)} 个错误 ---", flush=True)
    for l in errs[:15]:
        print("  ", l[:200], flush=True)
    sys.exit(1)
print("  ✓ 产物:", OUT, os.path.getsize(OUT) // 1024, "KB", flush=True)

print("\n[4] 跑 AR 基线", flush=True)
N = "/usr/local/lib/python3.13/dist-packages/nvidia"
J = glob.glob("/root/.julia/artifacts/*/lib")
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = ":".join([D, f"{N}/cuda_runtime/lib", f"{N}/cublas/lib",
                                   *J, "/usr/lib64-nvidia",
                                   "/usr/local/cuda-13.0/lib64"])
# 不设 GGML_BACKEND_PATH：它只能指定单个 .so，设了就只剩一个后端，
# 而 llama.cpp 建 buffer 列表时必须同时有 CPU + CUDA。
# 默认会扫描可执行文件所在目录，libcuda.so.1 到位后就能两个都加载。
env.pop("GGML_BACKEND_PATH", None)

P = "Write a Python function that checks whether a number is prime."
for mode in ("ar", "double"):
    print(f"\n===== {mode} =====", flush=True)
    r = subprocess.run([OUT, "-m", f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf",
                        "-p", P, "-n", "128", "--mode", mode, "-c", "2048"],
                       env=env, capture_output=True, text=True, timeout=1800)
    print(r.stderr.strip()[-900:], flush=True)
    print("  输出:", (r.stdout or "").strip()[:180].replace("\n", " "), flush=True)
    if r.returncode != 0:
        print("  rc =", r.returncode, flush=True)

print("\nBUILD_ZAYA_DONE", flush=True)
