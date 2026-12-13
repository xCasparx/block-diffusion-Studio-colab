> ⚠️ **历史文档（2026-12-11 调研）**。部分结论已被后续实测推翻：
> ZAYA 那一行的「可能，需自己接」是**错的** —— GGUF 缺了 0.67B 扩散头，
> BD 在 llama.cpp 上根本做不了。basil 已经从「待接入」变成「已接入」。
> 当前状态见 [PLAN.md](PLAN.md)。
> 保留这份是因为它对三个模型的**架构差异**分析得很好，那部分仍然有效。

---

# 模型调研（2026-12-11）

三个目标模型，**先搞清楚各自在 T4 上能不能跑 BD，再动手。**

---

## 一、结论速览

| 模型 | 参数 | 真 BD？ | T4 上能跑 BD？ | 路径 |
| --- | --- | --- | --- | --- |
| **Clover-35B-A3B** | 35B / 3B 激活 | ✅ 块扩散 | ✅ **已实现** | 自写 `bd.cpp` |
| **ZAYA1.5-8B-Diffusion** | 8.8B / 1.3B 激活 | ⚠ 自投机（非块扩散） | ⚠ **可能，需自己接** | GGUF + 自写解码器 |
| **basil-1b-tsd** | 1B | ✅ **真块扩散** | ✅ **官方引擎 bf16 可跑** | 官方 Python 包 |

---

## 二、ZAYA1.5-8B-Diffusion

### 它到底是什么

**不是 Clover 那种「块扩散」，是「自投机」（self-speculative）**：

> One set of weights drafts a block of tokens with one-step masked diffusion
> and verifies it autoregressively **in the same forward pass**.

- 一次前向同时处理 **8 个因果验证位 + 16 个 mask 位**
- 从 mask 位草拟 **7 个 token**，用同一批 logits 验证
- 平均接受 2.2 个 → 每次前向提交 **3.2 个 token**
- **输出分布与 AR 完全一致（无损）**，不是 Clover 那种会退化的并行解码

### 架构

| 项 | 值 |
| --- | --- |
| 参数 | 8.8B 总 / 1.3B 激活（MoE，16 专家 top-1） |
| 层 | 40 层，hidden 2048 |
| 注意力 | **CCA（压缩卷积注意力）** + 循环状态 |
| 词表 | 262,272（embedding 与 LM head 共享） |
| 上下文 | 131,072 |
| KV cache | 40 KiB/token（BF16） |
| draft head | `dspark_markov`，rank 256，**0.67B，在单独的 `draft-heads.safetensors`** |

### 为什么官方说 T4 不行

**vLLM 镜像 `vllm/vllm-openai:zaya` 只支持 Blackwell / H200 / MI355X / DGX Spark。**
T4 是 sm_75，远低于要求。

### GGUF 现状（关键）

**官方有 GGUF**：`Zyphra/ZAYA1.5-8B-Diffusion-GGUF`

| 量化 | 大小 | 显存（权重） | T4 可行性 |
| --- | ---: | ---: | --- |
| Q4_K_M | 5.61 GB | 5.62 GiB | ✅ 宽裕 |
| Q5_K_M | 6.48 GB | 6.43 GiB | ✅ |
| Q6_K | 7.40 GB | 7.28 GiB | ✅ |
| Q8_0 | 9.53 GB | 9.39 GiB | ⚠ 加 KV 后紧 |
| BF16 | 17.78 GB | — | ❌ 超显存 |

**但 GGUF README 明说：**

> These files run the model in **AR mode**, diffusion / multi-token decoding
> is **not yet supported** in our llama.cpp.

**llama.cpp 的 `src/models/zaya1.cpp`（337 行）只加载基础模型**
（CCA + MoE + 循环内存），grep 不到任何 draft / markov / mask 张量。

### 但有一条路：基础权重本身会块扩散

**官方训练说明**：

> Continued pretraining from the ZAYA1 base checkpoint with the training setup TiDAR introduced:
> **next-token prediction plus a cross-entropy loss on fully masked blocks**,
> with attention that is **causal over the prefix and bidirectional within the block**.

**这意味着：**

1. 基础权重（GGUF 里有的那些）**已经会用 mask 位做块内双向预测**
2. draft head（0.67B）只是**提高接受率的精修**，不是「能不能做」的前提
3. 所以 **可以像 Clover 的 preview 模式那样，用 LM head 在 mask 位直接出草稿**

**config 里的关键参数：**

```json
"single_forward": {
  "block_size": 16,
  "draft_head_type": "dspark_markov",
  "markov_rank": 256,
  "mask_token_id": 4
}
```

**实现路径（自写解码器，类似 bd.cpp）：**

```
1. 起一个 batch：8 个已定稿 token（因果）+ 16 个 mask token（id=4）
2. 该次 decode 设 causal_attn = false（块内双向）
3. 从 16 个 mask 位的 logits 取 top-k 草稿
4. 用 8 个因果位的 logits 验证草稿
5. 提交被接受的前缀，重复
```

**风险：**

| 风险 | 说明 |
| --- | --- |
| **CCA 循环状态** | 和 Clover 的 GDN 同类问题：块内双向会污染状态，需要快照回滚 |
| **没有 draft head** | 接受率会低于官方（2.2 个 → 可能 1~1.5 个） |
| **llama.cpp 是否暴露 causal_attn** | 有 `llama_set_causal_attn()`，Clover 用过 |
| **mask token 4 是否正确** | 需要验证（config 里写的是 4） |

### 实测：T4 上跑起来了，但只有 6.7 tok/s（2026-12-11 22:40）

**跑通了**：llama.cpp 官方预编译包 `b13171`（含 `zaya1` 架构）+ Q4_K_M GGUF（5.23 GiB）。

```
prompt 29 tok / 1.8s (15.7 tok/s)
生成 140 tok / 20.8s → 6.7 tok/s
```

**输出质量正常**（英文，写了一个 `is_prime` 函数，结构完整）。

**但 6.7 tok/s 慢得反常**：Clover 是 35B/3B 激活、39 tok/s；ZAYA 是 8.8B/1.3B，反而只有 1/6。

> 📌 **后来更正**：Clover 的 39 tok/s 是当时的 AR 通路实测；接入块扩散（`--stream-steps` + 8 步去噪）
> 之后是 **13.5 tok/s**，两者不是同一个东西。当前数字见 [PLAN.md](PLAN.md)。

**可能原因（待验证）：**

| 猜测 | 依据 | 怎么验 |
| --- | --- | --- |
| **退回 CPU** | 5.23GB / 6.7 tok/s ≈ 149ms/token，正好是 CPU 带宽量级（~35GB/s） | 看启动日志的 `offloading N layers to GPU`；`nvidia-smi` 看显存占用 |
| **缺 cudart** | 官方包分 `llama-...` 和 `cudart-...` 两个，后者 566MB 在代理下下载失败，我跳过了 | 补上 cudart 再测 |
| **CCA 逐 token 状态更新** | 和 Clover 的 GDN cpy 问题同类 | `nsys` 看 kernel 分布 |
| **262k 词表的 LM head** | 537M 参数，Q4 下 268MB/token | 算一下理论带宽下限 |

#### 排查过程（4 个错误假设，最后定位）

| # | 假设 | 验证 | 结论 |
| ---: | --- | --- | --- |
| 1 | 缺 cudart 包 | 补下载 566MB | ❌ 不是（依赖 `ldd` 检查 0 缺失） |
| 2 | CUDA 版本不匹配（系统 13.0 vs 包 12.8） | 换 13.5 版 | ❌ 不是 |
| 3 | 显存检查太早 | 等日志 "model loaded" | ❌ 不是（模型确实在 RAM 里） |
| 4 | **预编译包的后端注册失效** | `llama-cli --list-devices` | ✅ **`Available devices: (none)`** |

**决定性证据：**

```
$ llama-cli --list-devices
Available devices:
  (none)
```

**连 CPU 都没注册。** 说明 b13171 这个预编译包的动态后端加载机制在这个环境里完全失效
（`libggml-cuda.so` 依赖完整，但 registry 里一个设备都没有）。

**启动日志也印证**：只有 10 行，没有 `ggml_cuda_init: found 1 CUDA devices`，
没有 `load_tensors: offloading 40 layers to GPU`，而且 "model loaded" 在 0.5 秒内完成
（5.2GB 不可能这么快，实际是走了另一条路径）。

#### ✅ 最终解决：四个条件缺一不可（2026-12-12 00:30）

**不用编译。** 预编译包能跑，但必须同时满足：

| # | 条件 | 说明 | 怎么来的 |
| ---: | --- | --- | --- |
| 1 | **二进制用 CUDA 12.8 版** | 13.5 版的 PTX 在 13.0 驱动上报 `unsupported toolchain` | 驱动的 CUDA 版本必须 ≥ 二进制 |
| 2 | **`libcuda.so.1`** | NVIDIA 驱动库，**不在 CUDA 工具链里** | `/root/.julia/artifacts/*/lib` 或 `/usr/lib64-nvidia` |
| 3 | **`libcudart.so.12` / `libcublas.so.12`** | 12.8 二进制要 CUDA 12 运行时，系统只有 13.x | **pip 已装**：`nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12`<br>路径 `/usr/local/lib/python3.13/dist-packages/nvidia/*/lib` |
| 4 | **`GGML_BACKEND_PATH`** | 这个构建用动态后端加载，必须显式指向 `.so` | `=$D/libggml-cuda.so`（**单个文件，不认冒号分隔**） |

**完整环境变量：**

```bash
D=/content/zaya/llama-b13171
N=/usr/local/lib/python3.13/dist-packages/nvidia
J=/root/.julia/artifacts/4683b79a013af4321cd330b53d9449143097d481/lib

export LD_LIBRARY_PATH=$D:$N/cuda_runtime/lib:$N/cublas/lib:$J:/usr/lib64-nvidia:/usr/local/cuda-13.0/lib64
export GGML_BACKEND_PATH=$D/libggml-cuda.so
```

**验证：**

```
$ llama-cli --list-devices
Available devices:
  CUDA0: Tesla T4 (14912 MiB, 14807 MiB free)
```

### 实测结果：6.7 → **64.6 tok/s（9.6 倍）**

| | 显存 | 速度 | 输出 |
| --- | ---: | ---: | --- |
| CPU（之前） | 0 MiB | 6.7 tok/s | 正常 |
| **GPU（现在）** | **5567 MiB** | **64.6 tok/s** | `is_prime` 函数，结构完整 |

**64.6 tok/s 比 Clover 的 AR（39）快 65%，而且 ZAYA 是 SWE-bench 61.1% 的模型。**

**这个数字改变了整个项目的判断：ZAYA 在 T4 上完全可用。**

### 备用方案：只跑 AR

**如果 BD 走不通，AR 本身也有价值：**

- 1.3B 激活 + 5.6GB Q4 → T4 上应该很快（估 40~70 tok/s）
- SWE-bench Verified 61.1%，16 项平均 49.5% —— **比 Clover 强得多**
- 支持工具调用 + reasoning（`reasoning_content`）

**所以最坏情况：ZAYA 作为「高质量 AR 模型」加入，BD 只对 Clover 和 basil 生效。**

---

## 三、basil-1b-tsd

### 它是真块扩散

> **Uniform-state block diffusion, block size 32**: each block starts as random tokens
> and is refined in parallel; earlier blocks stay fixed and are cached.

**和 Clover 同一类**（块内并行细化），但更纯粹：没有因果前缀，每块从随机 token 开始。

### 架构

| 项 | 值 |
| --- | --- |
| 参数 | 1,000,251,648 |
| 结构 | **Looped diffusion transformer**：2 prelude + 5 core（推理时循环 4×）+ 7 coda = **29 块/前向** |
| 宽度 | 2048，32 heads |
| 块大小 | **32** |
| 上下文 | 4096（预训练）/ 16384（微调） |
| 词表 | 65,536（自研 byte-level BPE） |
| 领域 | **数学 + 代码**（英文） |

### T4 可行性：**可以**

> `--precision bf16` **works on any modern CUDA GPU**; `--precision fp8` needs Hopper or Blackwell (SM90+).

**bf16 在 T4 上可以跑。** 1B 参数 bf16 ≈ 2GB，29 块/前向。

### 推理方式

**官方 Python 包，不是 llama.cpp：**

```bash
git clone https://github.com/Rhine-AI-Lab/basil.git
cd basil && uv sync
uv run basil-infer --ckpt Rhine-AI/basil-1b-tsd --mode prefix_eb --precision bf16
```

```python
from basil_infer import SigmaFastBlockEngine, generate, load_basil_checkpoint
inf = load_basil_checkpoint("Rhine-AI/basil-1b-tsd", device="cuda")
engine = SigmaFastBlockEngine(inf, max_seq=4864, buckets=(1, 4, 8, 12), precision="bf16")
text, stats = generate(engine, "Solve 3x^2 - 7x + 2 = 0.", mode="gated_of")
```

**四种模式（速度 / 准确率权衡）：**

| 模式 | 精度 | 准确率 | 速度（H200） |
| --- | --- | ---: | ---: |
| `prefix_eb` | bf16 | **50.93%** | 903 tok/s |
| `gated_of` | fp8 | 48.68% | 1,318 |
| `self_of` | fp8 | 47.10% | 1,459 |

**T4 只能用 bf16 → `prefix_eb` 模式。**

### TSD 是什么

> each block's commit-time top-K teacher distribution is distilled into earlier denoising steps

**把「最终提交时的分布」蒸馏到「早期去噪步」** → 早期步置信度更准 → 并行接受率 +11~17%。

**这正是我们之前看过的 Temporal Self-Distillation 论文（arXiv 2609.15177）的落地模型。**
我们当时判断「需要 80GB 卡训练，做不到」—— 现在有人做好了权重。

### 风险

| 风险 | 说明 |
| --- | --- |
| **不是 GGUF** | 要装 Python 依赖（torch + 官方包），Colab 上可行但重 |
| **领域窄** | 只会数学和代码，GPQA-Diamond 只有 26~31% |
| **英文only** | 中文可能很差 |
| **非确定性** | 块起始噪声依赖 batch 顺序，同 prompt 多次结果不同 |

---

## 四、建议的实施顺序

**按「能最快验证 BD 可行性」排序：**

| # | 做什么 | 为什么先做 |
| ---: | --- | --- |
| 1 | ~~ZAYA AR 实测~~ | ✅ **已完成：6.7 tok/s（异常慢，待查是否 CPU）** |
| 1b | **查清 6.7 tok/s 的原因**（补 cudart / 看日志） | 决定 ZAYA 值不值得继续 |
| 2 | **ZAYA BD 原型**（自写解码器） | 用 mask 位 + causal_attn=false，先看接受率和质量 |
| 3 | **basil 装上跑通** | 官方引擎，bf16，验证 T4 能不能跑 |
| 4 | **统一界面** | 三个模型 + 各自的可调参数 |

**第 1 步是决定性的：ZAYA 在 T4 上的 AR 速度决定了整个项目的可行性。**

---

## 五、自定义设置（用户要求「更多自定义」）

**按模型分组，而不是一个大杂烩：**

### 通用（三个模型都有）
- 最大输出长度
- 温度 / top-p / top-k / repetition penalty
- 是否启用思考（thinking）
- 流式开关

### Clover
- 块大小（2/3/4/8）
- 提交阈值（joint / floor）
- 采样 vs 贪心

### ZAYA
- **解码模式：AR / BD（自投机）**
- 块大小（16，config 默认）
- 草稿数（7）
- 验证位（8）
- draft temperature scale

### basil
- **模式：prefix_eb / gated_of / self_of**
- 块大小（32）
- 采样桶（buckets）
- think / no-think

**人性化：**
- 每个参数带**默认值 + 一句话说明 + 推荐范围**
- 预设（preset）：`最快` / `均衡` / `最准`
- 实时显示 tok/s 和接受率
