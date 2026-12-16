# FLUNG-8B 接入（可选模块 · 可整体删除）

Black Forest Labs 的 **FLUNG-8B** —— 块扩散最正统的实现：
**块 128**（Clover 是 8、Basil 是 32），32~64 步去噪，每步出 4.8~6.5 token。

> ⚠️ **CC BY-NC 4.0，仅限非商用研究。** 要商用的话这个模块不能要。

---

## 为什么单独放一个目录

FLUNG **不能用原版 llama.cpp 跑** —— 它需要 `llama.cpp-flung.patch`
（基于 commit `0a06981`，和我们主项目用的 `4838ffb0` 不同）。

**所以它需要：独立的源码目录、独立的构建、独立的二进制。**
全部塞在这个 `flung/` 里，不和主项目混。

## 删除方法（三步，不留残渣）

```bash
rm -rf flung/                                    # ① 删目录
# ② 从 webapp/models.json 删掉 id 为 "flung" 的那一条
# ③ 不用管 adapters/__init__.py —— 它是 try/except 导入的
```

**第 ③ 步是关键**：`webapp/adapters/__init__.py` 里对 flung 的导入包在
`try/except ImportError` 里，目录删了服务照样启动，只是模型列表里少一个。

---

## 启用方法

```bash
bash flung/restore.sh        # 10 秒恢复二进制 + 下 5.6 GB 模型
# 或从头构建（76 分钟）：bash flung/setup.sh
```

然后：

```bash
COLAB_SESSION=你的会话 python3 webapp/server.py --port 8060
```

模型列表里会出现 `FLUNG-8B`。

---

## 验证结果（2026-12-16，T4 GPU）

```
Hello! How can I help you today? [9 tokens, 1 blocks, 9.0 forwards/block, 0.72 s, 12.59 tok/s]
```

**12.59 tok/s**（CPU 是 0.3，40×）。9 条 step 事件带 `blk`，适配器端到端：

```
事件统计: {'meta': 1, 'step': 7, 'commit': 9, 'done': 1}
正文: 'Hello! How can I help you today?'
done: {"t":"done","tokens":9,"sec":4.26,"steps":7,"tok_s":10.6}
```

**产物已托管**：Release `v1.0-flung-cuda` / `flung-bin.tgz`（59 MB）。
新会话不用再编 76 分钟：

```bash
bash flung/restore.sh     # 10 秒恢复二进制 + 下模型
```

**构建耗时**：T4 上 2 核编 CUDA 要 76 分钟（4567 秒），大头是
`template-instances/*.cu`（每个 ~1.5 分钟，CMake 无条件 glob，没法跳）。

**用 `colab run` 跑构建**（`flung/flung_build.py`）：
- `colab new + ssh` 的会话，本地心跳停 ~20 分钟就被回收（踩了两次）
- `colab run` 在脚本运行期间一直连着，结束自动释放
- ⚠️ `colab run` **不转发子进程 stdout** → 脚本里要 `capture_output=True` 再 `print`
- ⚠️ 下模型时 curl 偶发 rc=92（HTTP/2 stream 错误）→ 用 `curl -C -` 续传重试

## 验证结果（2026-12-15，CPU）

**整条链路通了**（0.3 tok/s，CPU 慢是正常的）：

```
事件统计: {'meta': 1, 'step': 5, 'commit': 8, 'done': 1}
正文: 'Hi! How can I help you today'
done: {"t": "done", "tokens": 8, "sec": 30.82, "steps": 5, "tok_s": 0.3}
```

每步 JSON 带 `blk`，前端能画块分隔线。

**CPU 构建约 4 分钟**（`-DGGML_CUDA=OFF`）；CUDA 构建 **76 分钟**（2 核 nvcc，
大头是模板实例化），产物已放到 Release `v1.0-flung-cuda` 方便恢复。

## 构建踩过的坑（2026-12-15）

**1. `-DLLAMA_BUILD_EXAMPLES=OFF` 会让 `llama-flung-cli` 目标不存在。**

flung 的目标定义在 `examples/flung/CMakeLists.txt`，关掉 examples 就
`ninja: error: unknown target 'llama-flung-cli'`。setup.sh 已经去掉这个参数。

**2. `stream_steps.py` 的 JSON 一开始没带 `blk`** —— 前端靠它画块分隔线和
`b3` 标签，缺了可视化就少分组。已加块计数器（`i == 0` 时递增）。

**2b. `stream_steps.py` 注入里 `vocab` 不在作用域。**
`sample_block` 只有 `n_vocab` 成员，没有 `vocab` 变量 →
`error: 'vocab' was not declared`。改成从 ctx 反查：
`llama_model_get_vocab(llama_get_model(ctx))`。

**2c. `--stable-stop` 提前结束 → 正文为空。**
`last_step` 判断是 `i == steps-1`，但 stable-stop 让块在 i=4 就结束（steps=64）→
所有 state 都是 `pending` → 适配器找不到 accept → 正文空。
修法：没有 accept 时用最后一步的 cands（它们就是最终 ids）。

**3. `stderr=PIPE` 必须后台排空** —— `-v` 会打大量日志，管道写满后子进程
阻塞在 `pipe_write`（同一个坑在 `serve_session` 和 notebook 里都踩过）。
已加 `_drain_err` 线程，统计改从线程收集的 `_err` 里读（不能再
`proc.stderr.read()`，会和线程抢）。

## 目录

| 文件 | 作用 |
| --- | --- |
| `restore.sh` | **10 秒恢复**：从 Release 下 `flung-bin.tgz` + 下模型 |
| `setup.sh` | 从头构建：独立源码目录 + 打补丁 + 分段编译 + 下模型（76 分钟） |
| `flung_build.py` | `colab run` 一键构建脚本（拉源码→补丁→cmake→ninja→模型→验证→上传） |
| `adapter.py` | 适配器（读 CLI 的 JSON 事件，退回纯文本） |
| `stream_steps.py` | 给 FLUNG 的 CLI 加每步输出（文本替换，幂等，带锚点自检） |
| `models.fragment.json` | 要合并进 `webapp/models.json` 的配置 |

## 可视化粒度

| 情况 | 能看到什么 |
| --- | --- |
| **只打上游补丁** | 每块 128 个 token 一次出现（块级） |
| **加上 `stream_steps.py`** | 每步的当前估计，能看出 128 个位置在 32~64 步里怎么收敛 |

上游的 `-v` 只打一行统计（`N tokens, M blocks, X forwards/block`），**没有每步信息**。
所以想要逐步可视化必须打第二个补丁（`stream_steps.py`）—— **已在 T4 验证**（9 条 step 事件带 `blk`）。

## 速度预期

| 量化 | 大小 | M5 Pro 实测 |
| --- | ---: | ---: |
| Q8_0 | 7.6 GB | 16.9 tok/s |
| Q6_K | 6.3 GB | 16.6 tok/s |
| Q5_K_M | 5.6 GB | 16.9 tok/s |

T4 实测 Q5_K_M **12.59 tok/s**（模型 5.6 GB + KV cache 0.49 MB/token，15 GB 够用）。
