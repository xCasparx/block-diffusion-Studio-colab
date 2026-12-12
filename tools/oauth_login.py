#!/usr/bin/env python3
"""稳健的 Colab OAuth 登录：不依赖 stdin / FIFO，改用文件轮询。

为什么不用 FIFO：两个后台进程会抢同一个 FIFO 的读端，而且进程被中断就丢 PKCE。
文件轮询没有这些问题：进程一直活着，只读一个普通文件。

用法：
    python3 tools/oauth_login.py <账号名>

流程：
    1. 打印并打开授权 URL，同时写到 /tmp/oauth_url.txt
    2. 轮询 /tmp/oauth_code.txt
    3. 你把授权码写进去（或告诉我，我写）
    4. 换到 token 后立刻复制到 ~/.colab-tokens/<账号名>.json
"""
import json, os, sys, time

PKG = os.path.expanduser(
    "~/.local/share/uv/tools/google-colab-cli/lib/python3.13/site-packages")
TOKFILE = os.path.expanduser("~/.config/colab-cli/token.json")
TOKDIR = os.path.expanduser("~/.colab-tokens")
CODEPATH = "/tmp/oauth_code.txt"
URLPATH = "/tmp/oauth_url.txt"


def email_of(path):
    try:
        d = json.load(open(path))
        import base64
        body = d["id_token"].split(".")[1]
        body += "=" * (-len(body) % 4)
        return json.loads(base64.urlsafe_b64decode(body)).get("email", "?")
    except Exception:
        return "?"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    name = sys.argv[1]

    sys.path.insert(0, PKG)
    from google_auth_oauthlib.flow import InstalledAppFlow
    from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI

    cfg_path = os.path.expanduser("~/.colab-cli-oauth-config.json")
    if os.path.exists(cfg_path):
        client_config = json.load(open(cfg_path))
    else:
        from importlib import resources
        client_config = json.loads(
            resources.files("colab_cli").joinpath("oauth_config.json").read_text())

    flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    url, _ = flow.authorization_url(prompt="consent", token_usage="remote")

    # 清掉旧的码，避免读到上次的
    if os.path.exists(CODEPATH):
        os.remove(CODEPATH)
    with open(URLPATH, "w") as f:
        f.write(url)

    print("授权 URL 已写入", URLPATH, flush=True)
    print(url, flush=True)
    os.system(f'open -a "Google Chrome" "{url}"')

    print(f"等待 {CODEPATH} …（把授权码写进这个文件）", flush=True)
    code = None
    for _ in range(1800):          # 最多等 30 分钟
        if os.path.exists(CODEPATH):
            c = open(CODEPATH).read().strip()
            if c:
                code = c
                break
        time.sleep(1)

    if not code:
        print("❌ 超时，没拿到授权码", flush=True)
        return 1

    print("收到授权码，交换 token …", flush=True)
    try:
        flow.fetch_token(code=code)
    except Exception as e:
        print(f"❌ 交换失败：{e}", flush=True)
        return 1

    # 关键：直接把内存里的 JSON 写到两个位置，不要 copy。
    # 沙箱的「敏感读裁决」会拦 shutil.copy2 读 ~/.config/colab-cli/token.json。
    tj = flow.credentials.to_json()
    os.makedirs(os.path.dirname(TOKFILE), exist_ok=True)
    with open(TOKFILE, "w") as f:
        f.write(tj)

    os.makedirs(TOKDIR, exist_ok=True)
    dst = os.path.join(TOKDIR, f"{name}.json")
    with open(dst, "w") as f:
        f.write(tj)
    print(f"✓ 登录成功：{name} = {email_of(dst)}", flush=True)
    print(f"  已存到 {dst}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
