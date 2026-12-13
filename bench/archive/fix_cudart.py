"""提供 libcudart.so.12：先试 pip，再找全盘，最后下 cudart 包。"""
import glob, os, subprocess, sys

W = "/content/zaya"
TAG = "b13171"

print("[1] pip 装 CUDA 12 运行时（显示输出）", flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install",
                    "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"],
                   capture_output=True, text=True)
print("  rc =", r.returncode, flush=True)
for l in (r.stdout or "").splitlines()[-6:]:
    print("  ", l[:120], flush=True)
if r.returncode != 0:
    for l in (r.stderr or "").splitlines()[-6:]:
        print("  ERR", l[:120], flush=True)

print("\n[2] 全盘找 libcudart.so.12", flush=True)
hits = []
for pat in ("/usr/local/lib/python3*/**/libcudart.so.12*",
            "/usr/lib/**/libcudart.so.12*",
            "/opt/**/libcudart.so.12*"):
    hits += glob.glob(pat, recursive=True)
print("  找到:", hits[:4] or "无", flush=True)

if not hits:
    print("\n[3] 下 cudart 包（566MB）", flush=True)
    u = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/cudart-llama-{TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    dst = f"{W}/cudart.tar.gz"
    for i, base in enumerate(["", "https://ghproxy.net/", "https://gh-proxy.com/"], 1):
        print(f"  源 {i}/3", flush=True)
        subprocess.run(["curl", "-L", "-sS", "--connect-timeout", "15",
                        "--speed-limit", "65536", "--speed-time", "60",
                        "--max-time", "1800", "-o", dst, base + u])
        if os.path.exists(dst) and os.path.getsize(dst) > 100 * 2**20:
            with open(dst, "rb") as f:
                if f.read(2) == b"\x1f\x8b":
                    print(f"  ✓ {os.path.getsize(dst)/2**20:.0f} MB", flush=True)
                    subprocess.run(["tar", "xzf", dst, "-C", W], check=True)
                    hits = glob.glob(f"{W}/**/libcudart.so.12*", recursive=True)
                    print("  解压后:", hits[:3], flush=True)
                    break
        print("  ✗", flush=True)

if hits:
    print("\n✅ 有 libcudart.so.12 了:", os.path.dirname(hits[0]), flush=True)
else:
    print("\n❌ 还是没拿到 libcudart.so.12", flush=True)
print("\nCUDART_DONE", flush=True)
