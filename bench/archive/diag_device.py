"""诊断 ZAYA 为什么只有 6.7 tok/s：是 GPU 还是 CPU。"""
import os, re, subprocess, time

W = "/content/zaya"
TAG = "b13171"
SRV = f"{W}/llama-{TAG}/llama-server"
GGUF = f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"
LOG = f"{W}/boot.log"

print("存在性:", os.path.exists(SRV), os.path.exists(GGUF), flush=True)
print("模型大小: %.2f GiB" % (os.path.getsize(GGUF) / 2**30), flush=True)

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = f"{W}/llama-{TAG}:" + env.get("LD_LIBRARY_PATH", "")

subprocess.run(["pkill", "-f", "llama-server"], capture_output=True)
time.sleep(1)

log = open(LOG, "wb")
p = subprocess.Popen([SRV, "-m", GGUF, "-ngl", "99", "-c", "2048", "--port", "8899"],
                     env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("已启动，等待 40s…", flush=True)
time.sleep(40)

print("\n=== 显存占用 ===", flush=True)
r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader"], capture_output=True, text=True)
print("  ", r.stdout.strip() or r.stderr.strip(), flush=True)

print("\n=== 启动日志关键行 ===", flush=True)
txt = open(LOG, errors="ignore").read()
pats = ("cuda", "offload", "device", "backend", "CUDA", "layer", "error", "warn", "arch")
hits = [l for l in txt.splitlines() if any(k in l for k in pats)]
for l in hits[:25]:
    print("  ", l[:150], flush=True)

print(f"\n（日志共 {len(txt.splitlines())} 行，命中 {len(hits)} 行）", flush=True)

# 顺便测一次生成，看 tok/s
print("\n=== 测一次生成 ===", flush=True)
import json, urllib.request
for i in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8899/health", timeout=2) as h:
            if h.status == 200:
                break
    except Exception:
        time.sleep(2)

body = json.dumps({"messages": [{"role": "user", "content": "Say hello in one sentence."}],
                   "max_tokens": 48, "temperature": 0}).encode()
t0 = time.time()
rq = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions", data=body,
                            headers={"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=600) as h:
    j = json.loads(h.read())
tm = j.get("timings") or {}
print(f"  墙钟 {time.time()-t0:.1f}s | 生成 {tm.get('predicted_n')} tok "
      f"→ {tm.get('predicted_per_second', 0):.1f} tok/s", flush=True)
print("  文本:", (j["choices"][0]["message"]["content"] or "")[:100].replace("\n", " "), flush=True)

print("\nDIAG_DONE", flush=True)
