"""查 llama.cpp 预编译包的 CUDA 后端为什么没加载。"""
import os, subprocess

W = "/content/zaya"
D = f"{W}/llama-b13171"

print("=== 包内文件 ===", flush=True)
for f in sorted(os.listdir(D)):
    p = os.path.join(D, f)
    if os.path.isfile(p):
        print(f"  {f:<44} {os.path.getsize(p)/2**20:8.1f} MB", flush=True)

print("\n=== 是否有 CUDA 后端 ===", flush=True)
cuda_so = [f for f in os.listdir(D) if "cuda" in f.lower() and f.endswith(".so")]
print("  ", cuda_so or "❌ 没有 cuda 后端 .so", flush=True)

print("\n=== 系统 CUDA ===", flush=True)
for d in ("/usr/local/cuda/lib64", "/usr/local/cuda-12.8/lib64", "/usr/local/cuda-12.4/lib64"):
    if os.path.isdir(d):
        libs = [f for f in os.listdir(d) if f.startswith(("libcudart", "libcublas", "libcuda"))]
        print(f"  {d}: {len(libs)} 个相关库", flush=True)
        for l in libs[:6]:
            print(f"    {l}", flush=True)
print("  nvcc:", subprocess.run(["bash", "-c", "which nvcc || echo none"],
                                capture_output=True, text=True).stdout.strip(), flush=True)

print("\n=== 动态库依赖检查 ===", flush=True)
for so in cuda_so:
    p = os.path.join(D, so)
    r = subprocess.run(["ldd", p], capture_output=True, text=True)
    miss = [l.strip() for l in r.stdout.splitlines() if "not found" in l]
    print(f"  {so}: {'❌ 缺 ' + str(len(miss)) + ' 个' if miss else '✓ 依赖完整'}", flush=True)
    for m in miss[:8]:
        print(f"     {m}", flush=True)

print("\n=== 直接跑看报错 ===", flush=True)
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = D + ":/usr/local/cuda/lib64"
r = subprocess.run([f"{D}/llama-cli", "--version"], env=env, capture_output=True, text=True)
print("  rc =", r.returncode, flush=True)
print("  stdout:", (r.stdout or "")[:300], flush=True)
print("  stderr:", (r.stderr or "")[:600], flush=True)

print("\nCUDA_DIAG_DONE", flush=True)
