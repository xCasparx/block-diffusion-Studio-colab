"""诊断：为什么只输出 'o<think>' 就停。"""
import glob, os, subprocess

W = "/content/zaya"; TAG = "b13171"; D = f"{W}/llama-{TAG}"
GGUF = f"{W}/Zaya1.5-8B-Diffusion-Q4_K_M.gguf"
OUT = f"{W}/zaya-bd"
N = "/usr/local/lib/python3.13/dist-packages/nvidia"
drv = []
for pat in ("/usr/lib64-nvidia/libcuda.so.1", "/root/.julia/artifacts/*/lib/libcuda.so.1",
            "/usr/local/cuda*/compat/libcuda.so.1"):
    drv += [os.path.dirname(p) for p in glob.glob(pat)]
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = ":".join([D, f"{N}/cuda_runtime/lib", f"{N}/cublas/lib",
                                   *drv, "/usr/lib64-nvidia",
                                   *sorted(glob.glob("/usr/local/cuda*/lib64"))])

P = "Write a Python function that checks whether a number is prime."

print("=== 参考：llama-cli 同一 prompt ===", flush=True)
r = subprocess.run([f"{D}/llama-cli", "-m", GGUF, "-ngl", "99", "-c", "2048",
                    "-p", P, "-n", "32", "-no-cnv" if False else "--no-conversation"],
                   env=env, capture_output=True, text=True, timeout=900)
print("  rc =", r.returncode, flush=True)
print("  stdout:", (r.stdout or "").strip()[:300].replace("\n", "\\n"), flush=True)
if r.returncode != 0:
    for l in (r.stderr or "").splitlines()[-6:]:
        print("  E", l[:140], flush=True)

print("\n=== 我的 AR，n=32，打 token id ===", flush=True)
r = subprocess.run([OUT, "-m", GGUF, "-p", P, "-n", "32", "--mode", "ar",
                    "-c", "2048", "--backend-dir", D, "--verbose", "2"],
                   env=env, capture_output=True, text=True, timeout=900)
for l in (r.stderr or "").splitlines():
    if l.startswith("[zaya]"):
        print("  " + l, flush=True)
print("  stdout:", repr((r.stdout or "")[:200]), flush=True)
