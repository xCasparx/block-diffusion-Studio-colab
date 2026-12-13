> ⚠️ **历史文档（2026-12-11 调研）**。部分结论已被后续实测推翻：
> ZAYA 那一行的「可能，需自己接」是**错的** —— GGUF 缺了 0.67B 扩散头，
> BD 在 llama.cpp 上根本做不了。basil 已经从「待接入」变成「已接入」。
> 当前状态见 [PLAN.md](PLAN.md)。
> 保留这份是因为它对三个模型的**架构差异**分析得很好，那部分仍然有效。

---

# ZAYA 的双向推进设计（2026-12-11）

> 目标：在 T4 上用 GGUF 权重实现 ZAYA 的多 token 解码，**块内双向**。

---

## 一、官方怎么做的

### single_forward（推荐，但我们做不了）

> 8 causal verify positions and 16 mask positions per pass, 7 drafts per pass

**一次前向里同时放 8 个验证位和 16 个 mask 位。** 要这样，attention mask 必须是
「前缀因果 + 块内双向」的混合模式 —— llama.cpp 的 `causal_attn` 只有全开/全关两档，
做不到混合。

### double_forward（我们能做）

> A separate mask-position pass after each verification pass; 15 drafts per pass

**拆成两次前向：**

```
Pass 1（因果）：验证上一轮的草稿
   batch = [p..p+7]，8 个真实 token，causal_attn = true
   → 得到每个位置的 argmax，和草稿比对

Pass 2（双向）：草拟下一块
   batch = [p+8..p+23]，16 个 mask token（id=4），causal_attn = false
   → 块内互相可见，从 16 个位置的 logits 取草稿
```

**`causal_attn` 是 llama.cpp 的运行时开关（`llama_set_causal_attn()`），
两次前向分别设成 true / false 即可 —— 这正是「双向推进」的落地点。**

---

## 二、为什么能用 LM head 代替 draft head

官方有 `draft-heads.safetensors`（0.67B，`dspark_markov`，rank 256），**不在 GGUF 里**。

但官方训练说明：

> Continued pretraining ... **next-token prediction plus a cross-entropy loss on
> fully masked blocks**, with attention that is **causal over the prefix and
> bidirectional within the block**.

**这意味着基础权重本身就被训练过「用 mask 位预测 token」**，LM head 在 mask 位上
的输出是可用的草稿。draft head 只是把接受率从「还行」提到「2.2 个/次」。

**预期差异：**

| | 每次接受 | 每次前向 | 有效吞吐 |
| --- | ---: | ---: | ---: |
| 官方（有 draft head） | 2.2 | 1 | 3.2 token/前向 |
| **我们（LM head）** | **1~1.5（估）** | 2（double） | **0.5~0.75 token/前向** |

**注意：double_forward 是 2 次前向，所以「每次接受 1.5 个」也只有 0.75 个/前向 ——
可能还不如 AR。** 这是必须实测才知道的。

---

## 三、实现骨架

```cpp
// 状态：已提交前缀 seq，长度 p
// 一轮：
//   1) 验证：decode(seq[p-8..p-1], causal=true) -> logits[i] 预测 seq[i+1]
//      与上一轮草稿比对，取最长一致前缀 k
//   2) 提交：seq.append(draft[0..k])
//   3) 草拟：snapshot -> decode([MASK]*16 @ p+k, causal=false) -> 取 argmax
//      restore 快照（块内双向会污染 CCA 递推状态，必须回滚）
//   4) 下一轮
```

### 关键参数

| 参数 | 值 | 来源 |
| --- | --- | --- |
| mask token id | **4** | config.json `single_forward.mask_token_id` |
| 块大小 | **16** | config.json `single_forward.block_size` |
| 草稿数 | 7（官方）/ 15（double） | 模型卡 |
| 验证位 | 8 | 模型卡 |
| 采样 | temp 0.6 / top-p 0.95 | 模型卡推荐 |

### 三个难点

**1. CCA 递推状态**

40 层全是 CCA（压缩卷积注意力）+ 循环状态，和 Clover 的 GDN 同类问题：
**块内双向会让 mask 位的贡献进入递推状态**，必须用快照回滚。

llama.cpp 的 `llama_state_seq_get_data` / `llama_state_seq_set_data` 可用
（Clover 就是这么做的）。

**2. mask 位的 logits**

`llama_batch.logits[i] = true` 只对需要的位置算。16 个 mask 位都要，成本可接受
（Clover 实测多算一个 logit 只值 0.7ms）。

**3. 词表 262k**

LM head 是 262272 × 2048 = 537M 参数，Q4 下约 268MB/前向。
**argmax over 262k 的 CPU 成本不可忽视** —— Clover 的经验：CPU logit 处理曾占 28%。

---

## 四、验收标准

**先做 AR 基线，再做 BD，对比：**

| 指标 | 怎么测 |
| --- | --- |
| AR 基线 tok/s | llama-server 直接跑（已有：**6.7 tok/s**，待 GPU 修复后重测） |
| BD tok/s | 自写解码器 |
| 接受率 | 每轮接受 token 数 / 草稿数 |
| 质量 | 同 prompt，对比输出是否连贯、有无重复循环 |

**判定：BD 必须 > AR 才有意义。** 如果 double_forward 的 2 次前向摊不平，
就说明这条路在 T4 上不成立 —— 和 Clover 的结论一致（刷新前向是结构性成本）。

---

## 五、如果 double_forward 不够快

**唯一能省掉一次前向的办法是 single_forward，那需要混合 attention mask。**

**这要改 llama.cpp 的图构建**（`llama-graph.cpp` 的 `build_attn_inp_kq_mask`）：
给不同位置的 query 配不同的可见范围。

**可行性参考**：Clover 的 `--preview` 就是这么做的（`llama_set_causal_attn` 逐次切换），
但那是**整批**切换，不是**逐位置**。

**逐位置 mask 的改法：**

```cpp
// 现在的 mask 是 (n_kv, n_tokens) 的因果矩阵
// 需要改成：前 8 行按因果，后 16 行对彼此可见
for (int i = 0; i < n_tokens; ++i) {
    for (int j = 0; j < n_kv; ++j) {
        bool visible = (j <= i) ||                      // 因果
                       (i >= 8 && j >= 8 && j <= i) ||  // 块内双向（后半段）
                       (i >= 8 && j < 8);               // mask 位能看到前缀
        mask[i][j] = visible ? 0.0f : -INFINITY;
    }
}
```

**工作量：改 llama.cpp + 重编（约 30 分钟一轮），风险中等。**

---

## 六、现在的状态

| 步骤 | 状态 |
| --- | --- |
| GGUF 下载 | ✅ Q4_K_M 5.23 GiB |
| llama.cpp 预编译包 | ❌ `--list-devices` 返回 `(none)`，后端注册失效 |
| **从源码编译** | 🔄 **进行中**（CUDA sm_75，约 25~40 分钟） |
| AR 基线测速 | ⏳ 等编译完 |
| BD 解码器 | 📋 待写 |
