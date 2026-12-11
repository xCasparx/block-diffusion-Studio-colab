# Block Diffusion Studio · Colab

在**免费 Colab T4（15 GB）**上跑三个**块扩散 / 自投机**语言模型，带一个统一的网页界面。

| 模型 | 参数 | 解码方式 | T4 状态 |
| --- | --- | --- | --- |
| **Clover-35B-A3B** | 35B / 3B 激活 | 块扩散（自写解码器） | ✅ 已验证 |
| **ZAYA1.5-8B-Diffusion** | 8.8B / 1.3B 激活 | 自投机（8 验证位 + 16 mask 位） | 🔬 调研中 |
| **basil-1b-tsd** | 1B | 均匀态块扩散（block 32） | 📋 待接入 |

**完整调研见 [docs/RESEARCH.md](docs/RESEARCH.md)** —— 三个模型在 T4 上能不能跑 BD、各自的瓶颈、实现路径。

---

## 为什么值得做

**块扩散（block diffusion）理论上能一次前向出多个 token**，但实际能不能提速，
取决于三个东西：

1. **模型本身训练时是否支持块内并行**（Clover 和 basil 支持，ZAYA 是另一种机制）
2. **硬件是否被 launch 开销主导**（T4 是，5720 次 kernel/步 × 4.5μs ≈ 26ms）
3. **精度是否够**（3 bit 级不足以支撑块内联合预测，实测过）

**这个仓库把三个模型放在同一个界面上，用同一套方法测，给出可比的结论。**

---

## 三个模型的定位

### Clover-35B-A3B（已验证）

- **块扩散**，block=2/3，24~31 tok/s
- 实测 b2 是 4/4 提示词可靠、2048 token 仍干净；b3 快 30% 但只有 2/4
- **已在 [clover-35b-colab](https://github.com/xCasparx/clover-35b-colab) 完整验证**

### ZAYA1.5-8B-Diffusion（调研中）

- **不是块扩散，是「自投机」**：同一套权重一次前向草拟 7 个 token 并因果验证
- **输出分布与 AR 完全一致（无损）**，不像 Clover 会退化
- 8.8B / 1.3B 激活，SWE-bench 61.1%（比 Clover 强很多）
- **官方 vLLM 只支持 Blackwell/H200**，T4 够不着
- **GGUF 只能跑 AR**（官方明说 diffusion 未支持）
- **但**：训练时用了「fully masked blocks 的交叉熵 + 块内双向」→ 基础权重会块扩散
- **待验证**：能不能用 mask 位 + `causal_attn=false` 自己接出 BD

### basil-1b-tsd（待接入）

- **真块扩散**：uniform-state，block 32，每块从随机 token 开始细化
- 1B 参数，**bf16 在任意 CUDA GPU 上可跑**（T4 可以）
- 官方 Python 引擎（`basil-infer`），不是 llama.cpp
- TSD = 把「提交时的分布」蒸馏到「早期去噪步」→ 并行接受率 +11~17%
- **领域窄**：只会数学和代码，英文

---

## 目录

| 路径 | 内容 |
| --- | --- |
| `docs/RESEARCH.md` | **三个模型的完整调研**：架构、显存、推理路径、风险 |
| `bench/probe_zaya.py` | ZAYA 在 T4 上的 AR 速度探测 |
| `app/` | 统一服务（待建） |

---

## 状态

**调研阶段。** 正在验证 ZAYA 在 T4 上的可行性和 basil 的接入成本。

结论会写进 `docs/RESEARCH.md`，**包括走不通的路**——这个仓库的价值一半在「什么不行」。
