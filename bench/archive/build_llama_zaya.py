"""从源码编译 llama.cpp（CUDA sm_75），验证 GPU 后测 ZAYA。

预编译包在这个环境里 --list-devices 返回 (none)，后端注册失效 -> 只能自己编。
"""
import glob, json, os, subprocess, sys, time, urllib.request

W = "/content/zaya"
SRC = "/content/lcpp"
GGUF = f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"
BIN = f"{W}/build/bin"

print("[1] 拉源码", flush=True)
if not os.path.isdir(f"{SRC}/src"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ggml-org/llama.cpp", SRC], check=True)
r = subprocess.run(["git", "-C", SRC, "log", "-1", "--format=%h %cd", "--date=short"],
                   capture_output=True, text=True)
print("  ", r.stdout.strip(), flush=True)
print("  zaya1.cpp:", os.path.exists(f"{SRC}/src/models/zaya1.cpp"), flush=True)

print("\n[2] cmake 配置（CUDA, sm_75）", flush=True)
subprocess.run(["cmake", "-S", SRC, "-B", f"{SRC}/build",
                "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75",
                "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=OFF",
                "-DCMAKE_BUILD_TYPE=Release"], check=True)

print("\n[3] 编译（约 25~40 分钟）", flush=True)
t0 = time.time()
r = subprocess.run(["cmake", "--build", f"{SRC}/build", "-j2",
                    "--target", "llama-cli", "llama-server"],
                   capture_output=True, text=True)
print(f"  rc = {r.returncode} | {time.time()-t0:.0f}s", flush=True)
if r.returncode != 0:
    print("  --- 错误 ---", flush=True)
    print("\n".join((r.stderr or "").splitlines()[-20:]), flush=True)
    sys.exit(1)

cli = f"{SRC}/build/bin/llama-cli"
print("  产物:", cli, os.path.exists(cli), flush=True)

print("\n[4] 验证设备", flush=True)
r = subprocess.run([cli, "--list-devices"], capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip(), flush=True)
if "CUDA0" not in (r.stdout + r.stderr):
    print("  ❌ 仍然没有 CUDA 设备", flush=True)
    sys.exit(1)

print("\n[5] 起服务测 ZAYA", flush=True)
subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
logp = f"{W}/build_boot.log"
log = open(logp, "wb")
srv = f"{SRC}/build/bin/llama-server"
p = subprocess.Popen([srv, "-m", GGUF, "-ngl", "99", "-c", "4096",
                      "--port", "8899", "--no-warmup"],
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

for i in range(100):
    time.sleep(3)
    try:
        txt = open(logp, errors="ignore").read()
    except Exception:
        txt = ""
    if "offloading" in txt or "server is listening" in txt:
        break
    if p.poll() is not None:
        break

txt = open(logp, errors="ignore").read()
print("  GPU 相关日志：", flush=True)
for l in [x for x in txt.splitlines() if any(k in x.lower() for k in
          ("cuda", "offload", "device", "tesla"))][:8]:
    print("   ", l[:140], flush=True)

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
rq = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", data=body,
                            headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=1800) as h:
    j = json.loads(h.read())
tm = j.get("timings") or {}
txt = (j["choices"][0]["message"]["content"] or "")
print(f"\n  生成 {tm.get('predicted_n')} tok / {tm.get('predicted_ms',0)/1000:.1f}s "
      f"→ **{tm.get('predicted_per_second',0):.1f} tok/s**", flush=True)
print("  HEAD:", txt[:200].replace("\n", " "), flush=True)
print("\nBUILD_DONE", flush=True)
