# 计划与进度

> **这是唯一的进度权威记录。** 其他文档只记专题细节，不记进度。
> 最后更新：2026-12-16 21:00

---

## 一句话现状

**工作台跑通了**：六个模型（ZAYA / Clover / Basil / FLUNG / K2 / Mock）都能在网页和 OpenAI API 上用，
Clover / Basil / FLUNG 的块内去噪过程可以实时看到。**ZAYA 的块扩散已确认不可行**（权重缺失）。
FLUNG-8B（T4 12.6 tok/s，产物在 Release）和 K2-Horizon（AR，47.4 tok/s）已接入并启用。

---

## 已完成

| 项 | 结果 | 证据 |
| --- | --- | --- |
| ZAYA 在 T4 上跑通 GPU | 64.6 tok/s（llama-server） | `docs/RESEARCH.md` |
| ZAYA 自写解码器 AR | **500 tok/s**（2ms/token） | `app/zaya.cpp` |
| 修掉 12 个真 bug | 见文末「踩过的坑」 | 各次 commit |
| 定位 CCA 递推记忆限制 | `seq_rm` 会清空唯一格，必须快照回滚 | `docs/history/STATUS-2026-12-12.md` |
| **确认 ZAYA BD 不可行** | GGUF 缺 0.67B 扩散头 | 手写 GGUF 解析，1163 个张量里 0 个 diffusion |
| 通用工作室架构 | 适配器 + 模型清单 + 统一事件协议 | `webapp/` |
| Basil-1B-TSD 接入 | T4 上 7.3 tok/s，tpf 3.85 | 真机验证 |
| Clover 接入 + `--stream-steps` | 13.5 tok/s，块内去噪可见 | 真机验证 |
| **Clover CUDA 构建** | 13.5 tok/s（CPU 的 135 倍） | 分段编译，产物 34.9 MB |
| **输出退化修复** | 根因是每块只去噪 2 步 | `docs/QUALITY-FIX.md` |
| OpenAI 兼容 API | `/v1/models`、`/v1/chat/completions`（流式+非流式）、`/v1/completions` | 真模型验证 |
| 多账号 Colab 管理 | 钥匙串切换（**文件切换是无效的**） | `tools/colab_acct.py` |
| 编译速度优化 | ninja 快 2.5×，分段编译可行 | `docs/BUILD-SPEED.md` |
| 传输方式重构 | `colab ssh` → `colab exec`（绕开 429） | `adapters/base.py` |
| **模型加载 102s → 一次** | 第 2 次起 10.4s（**10.6×**） | `adapters/serve_session.py` |
| 界面重做 | 暖炭+琥珀、左右分栏、块分隔、刚定稿高亮 | `static/style.css` |
| 界面大改（v2） | 浅色纸本主题、左侧模型栏、可拖分栏、API 弹窗 | `static/` |
| 一体化 Notebook | 21 个 cell（含 FLUNG / K2 两节），Colab 里直接看块内去噪 | `studio.ipynb` |
| **CUDA 产物托管到 Release** | 34.9 MB，**10 秒恢复**（原来要编 45 分钟） | `v1.0-cuda-sm75` |
| **Notebook 预编译方案验证** | 2 秒下产物 + 4 秒编 bd.cpp + CUDA0 确认 | 真机 |
| **Notebook 核心 cell 验证** | **13.15 tok/s · 17 步 · 232 字符** | 真机 |
| **协议测试套件** | 26 个用例，本地十几秒，不需要 GPU | `tests/` |
| **FLUNG-8B 端到端（CPU）** | 编译通过、模型加载、step 事件带 blk、适配器解析 | 真机 |
| FLUNG-8B 独立模块 | 可整体删除，已验证隔离 | `flung/` |
| **通用 OpenAI 远端适配器** | 一个适配器解锁 llama-server / vLLM / SGLang | `adapters/remote.py` |
| **K2-Horizon-3.7B** | **47.4 tok/s**（T4 GPU，3.8 GB 显存） | `k2/` |
| K2 端到端验证 | SSE 40 commit / 0.9s；OpenAI API 通 | 真机 |

---

### ✅ P1 已完成（2026-12-13 23:50）—— 模型加载从 102 秒降到一次

**实测（Clover 35B，T4，CUDA）：**

```
第 1 次（含加载）: 110.2s
第 2 次:          10.4s
第 3 次:          10.6s
→ 10.6×
```

**根因量化**：原来总耗时 103 秒里，生成只占 0.9 秒，**加载 102 秒（99%）**。

**做法**：`bd.cpp` 自带 `--serve` 常驻模式（stdin 读 prompt、stdout 写事件）。
新增 `webapp/adapters/serve_session.py` 管理它：

| 细节 | 为什么 |
| --- | --- |
| **stderr 后台线程排空** | 不读的话管道写满 64KB，引擎直接卡死（踩过，浪费 20 分钟） |
| 请求串行化（lock） | 一个进程同时只能处理一条 |
| 崩溃自动重启 | `alive()` 检查 + `restart()` |
| 类级 session 字典 | 跨请求复用，`bin+gguf+steps` 做 key |

配置：`models.json` 里加 `"persistent": true`。
**仅限 `via: local`**（服务跑在 Colab 本机），因为常驻进程不能跨 `colab exec` 存活。

**遗留**：第 2 次仍有 10.4 秒（24 个 token）。引擎自报生成约 1.4 秒，
所以还有约 9 秒开销没定位 —— 可能是 `--serve` 每请求都重做 prefill，
或者 chat 模板的系统提示较长。**下次接着查。**

---

## 待做

### 计划表（按优先级）

| # | 任务 | 价值 | 成本 | 依赖 | 状态 |
| --- | --- | --- | --- | --- | --- |
| **P2** | Basil 块内多步精修 | 中：能看到 32 位逐位收敛 | 2h（要改 basil_run 的 hook） | 无 | 待做 |
| **P3** | 部署成可分享链接 | 中：别人能直接用 | 1h | 无 | ✅ localhost.run 隧道通了（deploy.sh，免费层域名会轮换） |
| **P5** | FLUNG-8B 真机构建 | 高：块 128 的可视化最好看 | 1.5h | 无 | ✅ T4 12.6 tok/s 验证通过，产物在 Release `v1.0-flung-cuda` |
| **P6** | K2 Uno-Plus（扩散自投机） | 高：唯一能跑的正统块扩散自投机 | 4h+（SGLang + HF 导出 + 无 FA3） | 需先解决 T4 无 FA3 | 只写了分析 |
| **P4** | ZAYA AR 速度压榨 | 低：已经 500 tok/s | 30min | 无 | 低优先 |

**建议顺序：P2 → P6 → P4**（P5、P3 已完成）

- **P2 最值**：Basil 块内 32 位逐位收敛，改一个 hook 就有。
- **P6 最难**：T4 没有 FA3 是硬伤，要换后端，风险最高。
- **P4 最不急**：500 tok/s 已经够用。

---

### P2 · Basil 的块内多步精修

**问题**：Basil 现在能看到「32 个位置从噪声到定稿」，
但块内每步的变化不准确（`acc` 计数不单调）。

**原因**：钩子从调用者帧读 `frozen`，在多节点草稿批
（`nodes_xt_buf[:n_nodes]`）时会和 `xt[0]` 不同步。

**怎么做**：改成从 `engine.forward_block` 的返回值里取，而不是读帧。

**风险**：中。上游代码一改就失效。

---

### P3 · 部署成可分享的链接 — ✅ 已通（localhost.run 隧道）

**结果**（2026-12-16）：`ssh -R 80:localhost:8071 nokey@localhost.run`
→ `https://<随机>.app.lhr.life`，index / api / health 都是 200。

**踩的坑**：
- **代理环境**：`HTTP_PROXY` 会拦截 CONNECT → 502 是代理返回的，不是隧道
  （测公网链接要 `curl --noproxy "*"`）
- **localhost.run 免费层**：域名会轮换（要 grep 日志拿最新域名），
  请求被限速（~2.7s/次）
- **cloudflared quick tunnel**：间歇性 429（Tunnelstore 限流）；
  成功拿到 URL 但 DNS 查不到（DoH 也 NXDOMAIN）
- **serveo.net**：随机子域名可用（实测 200，~1.8s）；固定子域名要注册 SSH key

**局限**：本地 server + 隧道进程得一直活着；真实模型还需要 Colab 会话
（`colab exec`）。Mock 不需要 Colab，可以直接演示。

**脚本**：`deploy.sh`（起 server + 开隧道 + 打印 URL）、`url.sh`（查当前域名）

---

### P4 · ZAYA 的 AR 速度再压榨

现在 500 tok/s 已接近 T4 极限（prefill 480ms 偏慢，可以试 CUDA graph）。
**低优先级**，收益有限。

---

### P6 · K2-Horizon 的 Uno-Plus（真正的扩散自投机）

**已经做进去的是 K2 的 GGUF（AR），不是扩散。** 真正的扩散变体是
`IFM/K2-Horizon-3.7B-Uno-Plus`：

| 部件 | 参数 |
| --- | --- |
| Skip-layer 块扩散 LoRA | rank 128，alpha 2048，作用在 36 层中的 18 层 |
| 因果头 | rank 256，让草稿位置依赖前一个 |
| 块大小 | 8（推荐 `b8`） |
| 接受长度 | 3.81 token / 次 |
| 加速 | 2.26×（H200，并发 1） |

**为什么没做**：
1. 需要 `MBZUAI-IFM/uno-plus` 的**专用 SGLang 引擎**（不是原版）
2. 要先把 xLLM 的 DCP checkpoint **导出成 HF 格式**
3. 官方 recipe 用 **FlashAttention-3**，**T4 是 SM75 没有 FA3**
4. 训练用了 8 台 H200

**如果要做**：T4 上用 SGLang 的 flashinfer/triton 后端替代 FA3，
先跑通 `b4` 小块的正确性，再谈速度。

---

### P5 · 接入 FLUNG-8B（Black Forest Labs）— ✅ T4 12.6 tok/s 验证通过

**为什么值得**：这是**块扩散最正统的实现** —— BFL 把 FLUX 的 flow matching 搬到文本，
**块大小 128**（Clover 是 8、Basil 是 32），32~64 步去噪，**每步出 4.8~6.5 个 token**。
可视化的观赏性是现有模型里最强的。

**模型**：`black-forest-labs/flung-8b`，7.9B（含 embedding 9.0B），Qwen3 tokenizer，
CC BY-NC 4.0（**仅限非商用研究**）。

**关键障碍：原版 llama.cpp 跑不了。**

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 0a06981
curl -LO https://huggingface.co/therealluro/Luro-FLUNG-8B-Heretic-GGUF/resolve/f2ea354102aa4dd6c5897705cc58870ecbf0503d/llama.cpp-flung.patch
git apply llama.cpp-flung.patch
cmake -B build && cmake --build build --target llama-flung-cli llama-flung-server
```

**接入路径（比 Clover 简单）**：`llama-flung-server` **自带 OpenAI 兼容 API**，
所以不需要写适配器 —— 让我们的 server 转发过去就行。

**成本**：编一次 llama.cpp（T4 实测 76 分钟）+ 下 5.6 GB 模型（产物已托管 Release，10 秒恢复）。
**T4 显存**：Q5_K_M 5.6 GB，KV cache 0.49 MB/token，15 GB 够用。

**风险**：patch 基于特定 commit（`0a06981`），和我们现在用的 `4838ffb0` 不同 ——
**要单独一份源码目录**，不能复用。

**✅ 已完成（2026-12-13 22:50）**：`flung/` 独立模块

| 文件 | 作用 |
| --- | --- |
| `flung/setup.sh` | 独立源码目录 + 打补丁 + 分段编译 + 下模型 |
| `flung/adapter.py` | 适配器（有每步事件用事件，没有退回块级） |
| `flung/stream_steps.py` | 可选：给 FLUNG 加每步输出（文本替换，幂等，带锚点自检） |
| `flung/models.fragment.json` | 要合并的配置 |

**隔离已验证**：`mv flung /tmp/` 后服务照常启动，模型列表少一个而已
（`adapters/__init__.py` 用 try/except 导入，`models.json` 里 `enabled:true`）。

**已验证（2026-12-16）**：T4 上 12.59 tok/s，step 事件带 `blk`，适配器端到端
`{meta:1, step:7, commit:9, done:1}`。产物在 Release `v1.0-flung-cuda`，
`flung/restore.sh` 10 秒恢复（`setup.sh` 是完整构建，76 分钟）。

---

## 已作废（不要重走）

### ⛔ ZAYA 的块内双向补丁

**曾经以为**：改 `llama.cpp` 的 `build_attn_inp_kq_mask`，让 `causal_attn` 支持
「前缀因果 + 块内双向」，就能让 ZAYA 的 BD 跑起来。

**为什么作废**：
1. GGUF 里没有 `diffusion_markov_head` / `diffusion_output_layer` / draft heads
2. 官方明确说扩散解码需要 vLLM 的 `zaya` 镜像，且 T4 不在支持列表
3. cortiq 文档显示：Clover 的 GDN 块算子**带专属权重**
   （`bd_gdn_conv_right_weight`、`bd_gdn_softmax_scalars`），不是改 mask 能变出来的

**教训**：动大手术前先确认权重在不在。

---

### ⛔ 关掉 MMQ 来省编译时间

**曾经以为**：`-DGGML_CUDA_MMQ=OFF` 能少编几个文件。

**为什么作废**：MMQ 是 Q4 模型在 GPU 上快的根本。关掉后 Clover 只有 0.63 tok/s，
**省 10 分钟编译，赔 20 倍运行速度。**

---

### ⛔ 用文件切换 Colab 账号

**曾经以为**：把 token 复制到 `~/.config/colab-cli/token.json` 就能换账号。

**为什么作废**：新版 CLI 把 token 存在**系统钥匙串**，`token.json` 只是旧版迁移路径、
只读一次。写文件是静默无效的 —— 一直在用第一个账号，那些 `Service Unavailable`
全是它的额度问题。**必须用 `keyring.set_password()`。**

---

### ⛔ 用 `colab ssh` 做传输

**为什么作废**：一次只允许一个连接，服务器反复起子进程必然撞 429。
清本地进程没用（锁在服务端），只能重启 runtime。
**改用 `colab exec`（走内核）。**

---

## 踩过的坑（代码层面，别再犯）

### stderr 管道不排空 = 死锁（2026-12-14）

**症状**：进程跑 3 分钟零输出，日志停在上一行。

**定位**：`faulthandler` 指到 `for line in p.stdout`，同时子进程 `wchan=pipe_write`、
显存 105 MiB（模型没加载）。

**根因**：`stderr=subprocess.PIPE` 但没人读。子进程写满 64KB 管道后阻塞在
`pipe_write` → 永远不写 stdout → 父进程永远等 → 死锁。

**修法**：后台线程排空 stderr（顺便取 `[bd] ... tok/s`）。
**同一个坑踩了两次**（`serve_session.py` 和 `studio.ipynb`），以后凡是
`PIPE` 就配一个 drain 线程。

**2026-12-16 补**：`zaya` / `basil` / `clover` 的非常驻路径还是裸 Popen ——
统一改走 `base.ProcRunner`（Popen + drain 线程 + `events()`/`stderr_tail()`），
并加了测试 `test_clover_non_persistent_no_deadlock`。

### CUDA 后端静默退回 CPU（2026-12-14）

`LD_LIBRARY_PATH` 缺 `/usr/lib64-nvidia`（驱动库 `libcuda.so.1`）时，
`--list-devices` 显示 `(none)`，程序**不报错**，直接跑 CPU（慢 20 倍）。

**判断方法不是看日志**（有的版本不打 CUDA0 行），而是：
`nvidia-smi --query-gpu=memory.used --format=csv,noheader` —— 有占用才是真用上 GPU。

另外 `export LD_LIBRARY_PATH` 在 `setsid nohup` 下不生效，要写成
`setsid nohup env LD_LIBRARY_PATH=... ./prog`。

### 预编译二进制对不上 GGUF（2026-12-14）

| 版本 | 结果 |
| --- | --- |
| `b11454` 预编译 | 不认 `clover_moe` 架构 |
| `b13265` 预编译 | 认架构但 schema 变了（缺 `expert_shared_count`） |
| **我们 `4838ffb0` 源码构建** | ✅ 能跑我们的 GGUF |

**结论**：Clover 只能用我们自己编的产物（已托管到 Release `v1.0-cuda-sm75`）。

| # | 坑 | 症状 |
| ---: | --- | --- |
| 1 | AR 循环 logits 索引写死成 `toks.size()-1` | 每轮重复采样同一分布，输出 `o<think>` 就停 |
| 2 | 草稿被拒仍提交被拒的草稿 | 违反投机解码铁律，永远在提交垃圾 |
| 3 | 草稿起始位置错位（`p` vs `p+1`） | 位置对不上 |
| 4 | 兜底分支重复 decode 同一位置 | `rc=-1`，日志里同一 pos 被解两次 |
| 5 | 验证后 `seq_rm` 想按位置截断 | CCA 递推记忆只有一个格，直接清空 |
| 6 | `llama_set_causal_attn` 每次都调 | 图缓存失效，prefill 117 秒 |
| 7 | `n_ubatch=2048` | 首次 decode 分配巨大缓冲 |
| 8 | 套模板时 `add_special=true` | 又加一个 BOS，prompt 畸形 |
| 9 | ipykernel 的 stdout 没有 `fileno()` | `subprocess.run(stdout=sys.stdout)` 崩 |
| 10 | 路径含 "token" 被沙箱敏感读拦截 | `shutil.copy2` 静默失败，切账号无效 |
| 11 | 每块只去噪 2 步 | 输出退化重复（`ocumentedocumented`） |
| 12 | 硬编码 Colab 会话名 | 会话改名后整个服务 500 |
