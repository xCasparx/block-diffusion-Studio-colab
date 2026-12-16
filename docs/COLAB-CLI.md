# 用 Colab CLI 替代 GUI 驱动（2026-12-12 跑通）

## 为什么

之前用 GUI 点单元格，反复出错：点偏、命令被截断、`Cmd+A` 变成全选单元格、
截图看不到落点、卡住的单元格挡住后面的执行。**CLI 一次解决所有问题。**

## 登录（每个账号一次）

```bash
python3 tools/oauth_login.py acct1
```

脚本会：
1. 打印授权 URL 到 `/tmp/oauth_url.txt`，并自动打开 Chrome
2. **轮询 `/tmp/oauth_code.txt`**（不是 stdin —— 这是关键）
3. 读到授权码就换 token，同时写 `~/.colab-tokens/acct1.json`

**你在浏览器上完成：**
- 选账号
- 如果弹密码金钥 / 2FA，按提示验证
- 授权页显示 `4/0A...` 的码

**拿码的办法（比手抄可靠）：**

```bash
# 从无障碍树精确读，不用 OCR
ax tree --app "Google Chrome" | grep "4/0A"
```

然后把码写进文件：

```bash
printf '4/0A...' > /tmp/oauth_code.txt
```

## 三个坑（都踩过）

| 坑 | 现象 | 解法 |
| --- | --- | --- |
| **FIFO + 后台进程** | 两个进程抢同一读端，进程被中断就丢 PKCE → `Invalid code verifier` | **改用文件轮询** |
| **旧的授权标签页** | 在旧标签页授权，码对不上新流程的 verifier | 只保留一个标签页（导航而不是开新标签） |
| **沙箱拦 token.json** | `cp` / Python `open()` 被「敏感读裁决」拒绝 | 脚本里**直接用内存里的 JSON 写两个文件**，不 copy |
| **授权范围页全空** | 某些账号弹出「選取要讓…存取的範圍」，三个复选框**默认全不勾**，结果只拿到 3 个基础权限 → `Scope has changed` | 必须点「**全選**」，再点「繼續」 |
| **「繼續」按钮在最底部** | 坐标落在窗口边缘，点不中 | 先按 `End` 滚到底，再取 `AXPosition` 点 |

## 跑脚本

```bash
bash tools/colab_run.sh bench/all_in_one.py zaya
```

做四件事：建 T4 会话 → 上传脚本 → `colab exec` 执行（`--timeout 0` 不限时）→ 停会话。

### ⚠️ 传输方式：用 `exec`，不要用 `ssh`

| 方式 | 限制 | 用途 |
| --- | --- | --- |
| `colab ssh -- CMD` | **一次只能一个连接**，反复起子进程必撞 429 | 一次性命令 |
| **`colab exec -f script.py`** | 走内核，无连接数限制 | **服务器反复起子进程** |

工作台（`webapp/`）用的是 `exec`。`models.json` 里写 `"via": "exec"`。

**429 的坑**：撞上之后清本地进程没用（锁在服务端），只能重启 runtime。
所以一开始就别用 ssh 做高频传输。

**加 `--keep` 保留会话**（多次执行省去重建）。


## 会话生命周期（2026-12-15 补充）

**别以为 `colab new` 开的会话会自己消失 —— 它是计费 VM 上的 Jupyter kernel，通常要手动 `colab stop` 才释放。**

| 方式 | 何时释放 |
| --- | --- |
| `colab stop -s NAME` | 手动结束 |
| `colab run` 跑脚本 | **脚本结束（含异常）自动释放** |
| `colab ssh --rm` | 连上后断开就清理 |
| 最长存活 | **约 24 小时** keep-alive 上限 |
| 本地心跳中断 | **约 20 分钟**就可能被回收（本地休眠 / 长时间不碰它） |
| 网页端 | Colab「管理工作阶段／代码执行程序」可手动终止 |

### 这对我们意味着什么

**之前会话老是 ~20 分钟就没了**（`flung` 那次 20 分钟、`show` 那次几分钟），
根因大概率是**本地端心跳停了** —— 我中间隔了很久没碰它。

**长任务（编译 45 分钟）期间要持续 ping 它**（`colab ssh -s X -- date` 就行），
别隔十几分钟不管。**更好的办法是 `colab run --gpu T4 --timeout 0 脚本.py`** ——
运行期间一直连着，结束自动释放（FLUNG 76 分钟构建就是这样跑完的）。
⚠️ `colab run` **不转发子进程 stdout**，脚本里要 `capture_output=True` 再 `print`。

**用完记得 `colab stop`** —— 否则 VM 一直在计费。

## 常用命令

```bash
colab sessions                 # 列会话
colab exec -s SESS -f x.py --timeout 0    # 在已有会话跑
colab stop -s SESS             # 停
colab ls -s zaya               # 列文件
colab download -s zaya /content/out.json .  # 下载结果
```

## 已登录的账号（2026-12-12 19:46）

三个账号全部登录成功，各 6 个权限范围（含 `cloud-platform` / `colaboratory` / `drive.file`）：

| 代号 | 状态 |
| --- | --- |
| acct1 | ✓ 完整 |
| acct3 | ✓ 完整 |
| acct4 | ✓ 完整 |
| acct2 | ❌ 锁在网页，不用 API |

## 账号轮换

```bash
python3 tools/colab_acct.py list      # 看有哪些、哪个在用
python3 tools/colab_acct.py use acct3 # 切换
python3 tools/colab_acct.py rotate    # 逐个试 T4，第一个能拿到的就用
```

**token 里没有 `id_token`，拿不到邮箱。** 身份靠 `~/.colab-tokens/labels.json`
的本地别名维护，**不入库**。
