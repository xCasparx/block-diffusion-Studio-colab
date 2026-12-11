"""让 ZAYA 用上 GPU。

思路：预编译包的 CUDA 后端加载失败（显存 0 MiB）-> 多半缺 cudart/cublas。
先试系统 CUDA，再试补 cudart，最后报告缺什么。
"""
import glob, os, subprocess, sys

W = "/content/zaya"
D = f"{W}/llama-b13171"
TAG = "b13171"

print("=== 1) 包里的 .so ===", flush=True)
sos = sorted(f for f in os.listdir(D) if f.endswith(".so"))
for f in sos:
    print(f"  {f:<40} {os.path.getsize(os.path.join(D,f))/2**20:7.1f} MB", flush=True)

cuda_so = [f for f in sos if "cuda" in f.lower()]
print(f"\n  CUDA 后端: {cuda_so or '❌ 无'}", flush=True)

print("\n=== 2) 系统 CUDA 库 ===", flush=True)
found = []
for d in glob.glob("/usr/local/cuda*/lib64") + glob.glob("/usr/local/cuda*/targets/*/lib"):
    if os.path.isdir(d):
        for pat in ("libcudart.so*", "libcublas.so*", "libcublasLt.so*"):
            hit = glob.glob(os.path.join(d, pat))
            if hit:
                found.append((d, pat, len(hit)))
for d, pat, n in sorted(set(found)):
    print(f"  {d}: {pat} x{n}", flush=True)
if not found:
    print("  ❌ 系统没有 libcudart/libcublas", flush=True)

print("\n=== 3) ldd：CUDA 后端缺什么 ===", flush=True)
missing = []
for so in cuda_so:
    r = subprocess.run(["ldd", os.path.join(D, so)], capture_output=True, text=True)
    miss = [l.split("=>")[0].strip() for l in r.stdout.splitlines() if "not found" in l]
    missing.extend(miss)
    print(f"  {so}: {'❌ ' + str(len(miss)) + ' 个缺失' if miss else '✓ 完整'}", flush=True)
    for m in miss[:10]:
        print(f"     {m}", flush=True)

print("\n=== 4) 用系统 CUDA 试跑 ===", flush=True)
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = ":".join(filter(None, [
    D,
    *glob.glob("/usr/local/cuda*/lib64"),
    *glob.glob("/usr/local/cuda*/targets/*/lib"),
]))
r = subprocess.run([f"{D}/llama-cli", "--version"], env=env, capture_output=True, text=True)
print("  llama-cli --version rc =", r.returncode, flush=True)
print("  ", (r.stdout or r.stderr or "").strip().splitlines()[:3], flush=True)

# 关键：带 LD_LIBRARY_PATH 跑一次极短生成，看显存
print("\n=== 5) 带系统 CUDA 起服务，看显存 ===", flush=True)
subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
log = open(f"{W}/boot2.log", "wb")
p = subprocess.Popen([f"{D}/llama-server", "-m", f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf",
                      "-ngl", "99", "-c", "2048", "--port", "8899"],
                     env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
import time
time.sleep(45)
r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader"], capture_output=True, text=True)
print("  显存:", r.stdout.strip() or r.stderr.strip(), flush=True)

txt = open(f"{W}/boot2.log", errors="ignore").read()
hits = [l for l in txt.splitlines() if any(k in l.lower() for k in
        ("cuda", "offload", "device", "backend", "error"))]
print(f"  日志 {len(txt.splitlines())} 行，关键行 {len(hits)} 条：", flush=True)
for l in hits[:12]:
    print("   ", l[:140], flush=True)

if "MiB" in (r.stdout or "") and not (r.stdout or "").startswith("0 "):
    print("\n✅ GPU 生效了！", flush=True)
    import json, urllib.request
    for _ in range(40):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8899/health", timeout=2) as h:
                break
        except Exception:
            time.sleep(2)
    body = json.dumps({"messages": [{"role": "user", "content": "Say hi."}],
                       "max_tokens": 64, "temperature": 0}).encode()
    rq = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", data=body,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=600) as h:
        j = json.loads(h.read())
    tm = j.get("timings") or {}
    print(f"  → {tm.get('predicted_per_second',0):.1f} tok/s", flush=True)
else:
    print("\n❌ 仍是 CPU。缺的库见上面 ldd 输出。", flush=True)

print("\nFIXGPU_DONE", flush=True)
