#!/usr/bin/env python3
"""Colab 多账号管理：存 token、切换、轮换。

colab CLI 的 token 固定在 ~/.config/colab-cli/token.json，
这里把它按账号存到 ~/.colab-tokens/<name>.json，用的时候复制回去。

用法：
    python3 tools/colab_acct.py list              # 列出已存账号 + 额度
    python3 tools/colab_acct.py save <name>       # 把当前 token 存成 <name>
    python3 tools/colab_acct.py use <name>        # 切到 <name>
    python3 tools/colab_acct.py rotate            # 逐个试 GPU，用第一个能拿到的
    python3 tools/colab_acct.py whoami            # 当前用的是谁

登录（需要浏览器授权）：
    python3 tools/colab_acct.py login <name>
    —— 会打印一个 URL，浏览器打开授权后把授权码粘回来
"""
import json, os, shutil, subprocess, sys

TOKDIR = os.path.expanduser("~/.colab-tokens")
TOKFILE = os.path.expanduser("~/.config/colab-cli/token.json")
PKG = os.path.expanduser(
    "~/.local/share/uv/tools/google-colab-cli/lib/python3.13/site-packages")


def _tok(name):
    return os.path.join(TOKDIR, f"{name}.json")


def _email(tok_path):
    """从 id_token 里解出邮箱（不联网）。"""
    try:
        d = json.load(open(tok_path))
        it = d.get("id_token")
        if not it:
            return "?"
        import base64
        body = it.split(".")[1]
        body += "=" * (-len(body) % 4)
        j = json.loads(base64.urlsafe_b64decode(body))
        return j.get("email", "?")
    except Exception:
        return "?"


def cmd_list():
    os.makedirs(TOKDIR, exist_ok=True)
    names = sorted(f[:-5] for f in os.listdir(TOKDIR) if f.endswith(".json"))
    if not names:
        print("还没有存任何账号。用 login <name> 登录。")
        return
    cur = _email(TOKFILE) if os.path.exists(TOKFILE) else "?"
    print(f"{'账号':<12}{'邮箱':<34}{'当前'}")
    print("-" * 60)
    for n in names:
        e = _email(_tok(n))
        print(f"{n:<12}{e:<34}{'← 在用' if e == cur else ''}")


def cmd_save(name):
    if not os.path.exists(TOKFILE):
        print(f"❌ 没有 {TOKFILE}，先完成登录")
        return 1
    os.makedirs(TOKDIR, exist_ok=True)
    shutil.copy2(TOKFILE, _tok(name))
    print(f"✓ 已保存 {name} -> {_tok(name)}  ({_email(_tok(name))})")
    return 0


def cmd_use(name):
    src = _tok(name)
    if not os.path.exists(src):
        print(f"❌ 没有账号 {name}（先 login/save）")
        return 1
    os.makedirs(os.path.dirname(TOKFILE), exist_ok=True)
    shutil.copy2(src, TOKFILE)
    print(f"✓ 已切到 {name}  ({_email(TOKFILE)})")
    return 0


def cmd_whoami():
    if not os.path.exists(TOKFILE):
        print("未登录")
        return 1
    print(_email(TOKFILE))
    return 0


def _try_gpu(name, timeout=240):
    """切到 name 并试着建一个 GPU 会话，成功返回 True。"""
    cmd_use(name)
    r = subprocess.run(["colab", "new", "-s", f"probe_{name}", "--gpu", "T4"],
                       capture_output=True, text=True, timeout=timeout)
    ok = "Session READY" in (r.stdout + r.stderr)
    if ok:
        subprocess.run(["colab", "stop", f"probe_{name}"], capture_output=True)
    return ok


def cmd_rotate():
    names = sorted(f[:-5] for f in os.listdir(TOKDIR) if f.endswith(".json"))
    if not names:
        print("没有可用账号")
        return 1
    for n in names:
        print(f"试 {n} ({_email(_tok(n))}) …", end=" ", flush=True)
        try:
            if _try_gpu(n):
                print("✓ 拿到 GPU")
                print(f"\n当前使用：{n}")
                return 0
        except Exception as e:
            pass
        print("✗")
    print("\n所有账号都没有 GPU 额度了")
    return 1


def cmd_login(name):
    """交互式登录：打印 URL，等用户粘授权码。"""
    code = f"""
import sys
sys.path.insert(0, {PKG!r})
from colab_cli.auth import get_credentials
get_credentials()
print("LOGIN_OK")
"""
    print("=" * 70)
    print("浏览器里完成授权后，把授权码粘回来（回车结束）")
    print("=" * 70)
    r = subprocess.run([sys.executable, "-c", code], text=True)
    if r.returncode == 0 and os.path.exists(TOKFILE):
        return cmd_save(name)
    print("❌ 登录没完成")
    return 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    c = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    fn = {"list": cmd_list, "whoami": cmd_whoami, "rotate": cmd_rotate,
          "save": lambda: cmd_save(arg), "use": lambda: cmd_use(arg),
          "login": lambda: cmd_login(arg)}
    if c not in fn or (c in ("save", "use", "login") and not arg):
        print(__doc__)
        sys.exit(1)
    sys.exit(fn[c]() or 0)
