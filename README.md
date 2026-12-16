# Block Diffusion Studio

**一个通用的扩散模型工作台**：本地网页 + OpenAI 兼容 API，后端跑在 Colab T4 上。

加新模型只要写一个适配器（约 40 行），前端一行不用改。

---

## 当前状态（2026-12-16）

| 模型 | 参数 | 解码方式 | T4 速度 | 状态 |
| --- | --- | --- | ---: | --- |
| **ZAYA1.5-8B-Diffusion** | 8.8B / 1.3B 激活 | 自投机（16 mask 位） | **500 tok/s**（AR） | ⚠️ **只有 AR 可用**，BD 不可行 |
| **Clover-35B-A3B** | 35B / 3B 激活 | 块扩散（block 8） | **13.5 tok/s** | ✅ 完整可用 |
| **Basil-1B-TSD** | 1B | 块扩散（block 32） | **7.3 tok/s** | ✅ 完整可用 |
| `mock` | — | 回放固定轨迹 | 即时 | 演示 / 测客户端 |
| `FLUNG-8B`（可选） | 7.9B | 块扩散（block 128） | **T4 12.6 tok/s**（CPU 0.3） | 🧩 独立模块，见 [flung/](flung/) |
| **K2-Horizon-3.7B** | 3.7B | **AR**（512K 上下文） | **47.4 tok/s** | 🧩 独立模块，见 [k2/](k2/) |

### 为什么 ZAYA 的 BD 不可行

**不是算法问题，是权重不在。** 用 HTTP Range 读了 ZAYA 的 Q4_K_M GGUF 头，手写解析：

```
version=3  tensors=1163  kv=40
含 diffusion/draft/markov 的: 0
```

而原始 BF16 权重里有 `diffusion_markov_head`（rank-256）、`diffusion_output_layer`、
`draft-heads.safetensors`（**1.34 GB**，官方说「扩散草稿头另计 0.67B」）。
**转 GGUF 时整条扩散输出通路被丢掉了。**

官方也只支持 vLLM 的 `zaya` 镜像，且要求 Blackwell / H200 —— **T4 不在名单**。

**所以 ZAYA 的定位是「一个很快的普通 AR 模型」，不是块扩散。**
详见 [docs/ZAYA-BD-DESIGN.md](docs/ZAYA-BD-DESIGN.md)。

---

## 两种用法

| 方式 | 适合 | 入口 |
| --- | --- | --- |
| **一体化 Notebook** | 想在 Colab 里直接看、边改边试 | [studio.ipynb](studio.ipynb) |
| **网页工作室** | 想要完整可视化 + OpenAI API | `webapp/server.py` |

**Notebook 从零到看到块内去噪，全程约 4 分钟**：
下载 CUDA 产物 2 秒 + 编译 bd.cpp 4 秒 + 模型 2 分钟 + 首次加载 100 秒。

CUDA 构建产物托管在 GitHub Release：
`https://github.com/xCasparx/block-diffusion-Studio-colab/releases/download/v1.0-cuda-sm75/llama-cuda-sm75-mmq.tgz`
（34.9 MB，**10 秒恢复，不用编 45 分钟**）

## 快速开始

```bash
# 1. 起服务（本地）
cd webapp && python3 server.py --port 8060

# 2. 打开界面
open http://127.0.0.1:8060

# 3. 或者用 OpenAI 客户端
python3 -c "
from openai import OpenAI
c = OpenAI(base_url='http://127.0.0.1:8060/v1', api_key='EMPTY')
print(c.chat.completions.create(model='clover',
      messages=[{'role':'user','content':'Write a prime checker'}]).choices[0].message.content)
"
```

**没有 GPU 也能试**：`model='mock'` 不加载任何模型，回放一段固定的块扩散轨迹。

### 接口一览

网页右上角「**API**」按钮里有同样的表 + 可复制的 cURL / Python / JS 片段 + 一个「試一試」按钮。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/v1/models` | 模型列表（OpenAI 格式） |
| `POST` | `/v1/chat/completions` | 对话补全，支持 `stream: true` |
| `POST` | `/v1/completions` | 文本补全 |
| `GET` | `/api/gen?model=&prompt=&n=` | SSE 流，带每步去噪事件（`step` / `commit` / `done`） |
| `GET` | `/api/models` | 工作室模型清单（含 `kind` / `block` / `unit`） |
| `GET` | `/health` | 健康检查（`status` + 已启用模型） |

所有响应带 `Access-Control-Allow-Origin: *`，支持 `OPTIONS` 预检 —— 别的网页可以直接调。

---

## 架构

```
┌─────────────────────────┐        ┌──────────────────────────┐
│ 本地：server.py          │        │ Colab T4                 │
│  · 网页（步骤时间线）     │  exec  │  · Clover  /content/bd    │
│  · /v1/chat/completions │ ─────► │  · Basil   basil_infer    │
│  · /api/gen（SSE）       │ ◄───── │  · ZAYA    zaya-bd        │
└─────────────────────────┘  stdout└──────────────────────────┘
```

**传输用 `colab exec`（走内核），不是 `colab ssh`** ——
后者一次只允许一个连接，服务器反复起子进程时必然撞 429。

**统一事件协议**（前端只认这个）：

| 事件 | 字段 |
| --- | --- |
| `meta` | `model, kind, block, unit, note` |
| `step` | `i, blk, cands:[{x, state, score?}]` |
| `commit` | `x` |
| `stats` / `done` / `error` | 见 [webapp/README.md](webapp/README.md) |

`state` 三态：`accept`（绿，已定稿）/ `pending`（黄，还在去噪）/ `reject`（灰淡出）。

---

## 目录

```
webapp/          通用工作台（后端 + 前端 + 适配器）
  adapters/      zaya / clover / basil / mock / remote（+ flung 可选，try/except 导入）
  engines/       basil_run.py（纯 PyTorch 模型的引擎封装）
  models.json    模型清单（会话名可用 COLAB_SESSION 覆盖）
app/zaya.cpp     ZAYA 的自投机解码器（AR 可用，BD 不可行）
app/bd.cpp       Clover 的块扩散解码器（--serve 常驻 / --stream-steps 每步事件）
flung/           FLUNG-8B 可选模块（独立构建；restore.sh 10 秒恢复）
k2/              K2-Horizon 可选模块（llama-server，AR）
bench/           一次性诊断脚本（已归档到 archive/）
tools/           Colab 账号管理 / 登录 / 运行
docs/            见下
deploy.sh        公网隧道（localhost.run）；url.sh 查当前域名
# CUDA 构建产物不在仓库里 —— 托管在 GitHub Release：
#   v1.0-cuda-sm75   Clover 的 libllama/libggml（34.9 MB）
#   v1.0-flung-cuda  FLUNG 的 llama-flung-cli + 库（59 MB）
```

## 测试

**不需要 GPU，不需要 Colab**，本地十几秒跑完（用假引擎 + mock 模型，26 个用例）：

```bash
bash tests/run.sh
```

| 文件 | 覆盖 |
| --- | --- |
| `tests/test_adapters.py` | remote 的 SSE 读取 / reasoning_content / 错误处理；serve_session 的 stderr 死锁、崩溃重启；clover 常驻路径（session 复用）；非常驻路径 stderr 死锁（ProcRunner） |
| `tests/test_server.py` | 真起 server 走 `/api/gen` 的 SSE 事件顺序、连接关闭、OpenAI 兼容层、`/health`、CORS |
| `tests/test_flung.py` | FLUNG 适配器：step 事件带 blk、从最后一步取正文、stderr 不死锁、纯文本回退 |

**这些用例都是真机踩过的坑**（SSE 阻塞、stderr 死锁、推理模型空输出），
现在本地就能拦住。

## 文档

| 文件 | 内容 |
| --- | --- |
| [docs/PLAN.md](docs/PLAN.md) | **当前计划与已完成清单**（唯一权威的进度记录） |
| [flung/README.md](flung/README.md) | **FLUNG-8B 可选模块**（可整体删除） |
| [k2/README.md](k2/README.md) | **K2-Horizon 可选模块**（可整体删除，含 Uno-Plus 分析） |
| [docs/BUILD-SPEED.md](docs/BUILD-SPEED.md) | 编译速度实测：ninja 快 2.5×、分段编译、Clover CUDA 41 分钟 / FLUNG CUDA 76 分钟 |
| [docs/QUALITY-FIX.md](docs/QUALITY-FIX.md) | 输出退化重重复的根因：每块去噪步数太少 |
| [docs/COLAB-CLI.md](docs/COLAB-CLI.md) | Colab CLI 用法与六个坑 |
| [docs/RESEARCH.md](docs/RESEARCH.md) | 三个模型的调研记录（历史，部分结论已更新） |
| [docs/ZAYA-BD-DESIGN.md](docs/ZAYA-BD-DESIGN.md) | ZAYA 块扩散的设计与失败分析（历史） |

---

## 关键数字（备忘）

| 项 | 值 |
| --- | --- |
| ZAYA AR 稳态 | 2ms/token ≈ 500 tok/s |
| Clover（CUDA，steps=8） | 13.5 tok/s |
| Clover（CPU） | 0.1 tok/s |
| Basil（T4，bf16） | 7.3 tok/s，tpf 3.85 |
| Clover CUDA 构建（ninja，分段） | 4 段共 ~70 分钟，产物 34.9 MB |
| FLUNG CUDA 构建（2 核 nvcc） | 76 分钟（模板实例化占大头），产物 59 MB |
| CPU 构建（ninja） | 4 分 45 秒 |
| Colab 免费层 runtime 上限 | 持续高负载 40~60 分钟后被回收 |
