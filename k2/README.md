# K2-Horizon-3.7B 接入（可选模块 · 可整体删除）

IFM 的 **K2-Horizon-3.7B** —— 3.7B dense、**512K 上下文**、推理很强
（HMMT Feb 2026 70.5 / SWE-bench 68.6 / GPQA 65.4）。

> 训练数据、训练代码、评测代码全部开源。

---

## ⚠️ 先搞清楚两件事

**1. K2-Horizon 本体是 AR 模型，不是扩散模型。**

它和 Clover / Basil / FLUNG 不是一类。放进工作室后显示为 `kind: "ar"`，
右边的时间线只会跟着 token 流动，**没有块内去噪过程可看**。

**2. 真正和扩散有关的是 Uno-Plus，但它是另一条路。**

`IFM/K2-Horizon-3.7B-Uno-Plus` 是一个**块扩散自投机适配器**：

| 部件 | 作用 |
| --- | --- |
| Skip-layer 块扩散 LoRA（rank 128，alpha 2048） | 作用在 36 层中的 **18 层**，一次前向草拟整块 |
| rank 256 因果头 | 让每个草稿位置依赖前一个 |
| 块大小 | **8**（推荐 `b8`） |
| 接受长度 | 3.81 token / 次草拟-验证 |
| 加速 | **2.26×**（并发 1，H200 实测） |

**但它要 SGLang + 专用引擎（`MBZUAI-IFM/uno-plus`），而且必须先导出 HF 格式。**
**GGUF 里只有 base 模型，不含这个 LoRA。**

---

## 两条路

### A · GGUF + llama.cpp（本模块默认走这条）

**能跑，但不是扩散。**

- 需要 llama.cpp **≥ b11454**（K2-Horizon 架构在这个版本合入主线）
- 我们主项目钉的是 `4838ffb0`，**所以必须单独一份源码目录**
- 模型：`IFM/K2-Horizon-3.7B-GGUF`，Q5_K_M 约 2.6 GB

```bash
bash k2/setup.sh        # 约 20 分钟（T4 上编 llama.cpp）
```

编完会启动 `llama-server`（自带 OpenAI 兼容 API），
我们的 `remote` 适配器直接转发过去。

**为什么用 llama-server 而不是自己写解码器**：AR 模型没有块的概念，
自己写一遍只是重复造轮子，而 `llama-server` 的 SSE 流是现成且经过验证的。

### B · Uno-Plus（真正的扩散自投机）

**没做。** 原因是工具链门槛：

1. 需要 `MBZUAI-IFM/uno-plus` 的**专用 SGLang 引擎**（不是原版 SGLang）
2. 需要先把 xLLM 的 DCP checkpoint **导出成 HF 格式**
3. 官方 recipe 用 **FlashAttention-3**，而 **T4 是 SM75，没有 FA3**
4. 训练用了 8 台 H200，适配器本身是 rank 128 LoRA + rank 256 头

**如果要做**，最小可行路径是：T4 上用 SGLang 的 `flashinfer`/`triton` 后端替代 FA3，
先跑通 `b4` 小块的正确性，再谈速度。

---

## 删除方法

```bash
rm -rf k2/
# 再从 webapp/models.json 删掉 id 为 "k2" 的那条
```

`remote` 适配器是通用的（不依赖 K2），**删 k2/ 不影响它**。

---

## 目录

| 文件 | 作用 |
| --- | --- |
| `setup.sh` | 独立源码目录 + 编译 llama-server + 下 GGUF |
| `models.fragment.json` | 要合并进 `webapp/models.json` 的配置 |

## 速度预期（T4）

没实测。参考：3.7B Q5_K_M 在 T4 上大概 15~25 tok/s（带宽受限）。
K2 的强项是推理质量，不是速度。
