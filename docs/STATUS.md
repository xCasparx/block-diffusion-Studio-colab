# 当前状态（2026-12-12 01:55）

## 已完成

### 1. ZAYA 在 T4 上跑通 GPU（重要突破）

**四个条件缺一不可**，排查花了很久，因为每层都掩盖下一层：

| # | 条件 | 说明 |
| ---: | --- | --- |
| 1 | 二进制用 **CUDA 12.8** 版 | 13.5 的 PTX 在 13.0 驱动上报 `unsupported toolchain` |
| 2 | **`libcuda.so.1`** | NVIDIA 驱动库，**不在 CUDA 工具链里**；在 `/root/.julia/artifacts/*/lib` 或 `/usr/lib64-nvidia` |
| 3 | **`libcudart.so.12` / `libcublas.so.12`** | 12.8 二进制要 CUDA 12 运行时，系统只有 13.x；pip 的 `nvidia-*-cu12` 已装，路径 `/usr/local/lib/python3.13/dist-packages/nvidia/*/lib` |
| 4 | **不要设 `GGML_BACKEND_PATH`** | 它只能指定单个 `.so`，设了就只剩一个后端 → `no CPU backend found` |

**结果：显存 5567 MiB，64.6 tok/s（llama-server）。**

### 2. 自写解码器 `app/zaya.cpp`

- **AR 模式**：稳定后 **1~2ms/token（约 600 tok/s）**，比 llama-server 快 10 倍
  （llama-server 的 `n_ubatch=2048` 有浪费）
- **double_forward**：因果验证 + 双向草拟，用 `llama_set_causal_attn()` 逐次切换
- 快照回滚：`llama_state_seq_get_data/set_data`（84ms）

### 3. 修掉的 bug（每一个都真实存在）

| bug | 现象 |
| --- | --- |
| `llama_set_causal_attn` 每次都调 | 图缓存失效 |
| `n_ubatch=2048` | 首次 decode 分配巨大缓冲，prefill 117s |
| 快照大小在 decode 前取 | 得到 0，回滚是空操作 → mask 污染 CCA 状态 |
| **AR 循环 logits 索引写死** | 每轮都从 prefill 最后一个位置采样 → 输出 `o<think>` 就停 |
| top-p 采样越界 | 会返回截断集合之外的 token |
| 没套 chat template | 聊天模型喂原始文本退化 |
| `ggml_backend_load_all()` 扫不到 .so | 二进制在外层目录，要 `_from_path` |

## 未完成

### 1. double_forward 还没验证

**最后一次跑的数据（不可信，因为上面几个 bug 还没修）：**
```
轮数 64 | 接受 67/71 (94.1%) | 平均每轮接受 1.05
输出 'AAGUEAGUEAGUEerale...'   ← 退化
```
**修完 bug 后还没重跑。这是明天的第一件事。**

### 2. single_forward 需要打补丁

**llama.cpp 的 `causal_attn` 只有全开/全关**，做不到「前缀因果 + 块内双向」的混合 mask。
要改 `build_attn_inp_kq_mask`，加逐位置可见性。

**设计已写好在 `docs/ZAYA-BD-DESIGN.md`。**

### 3. ✅ 多账号登录（2026-12-12 19:50 跑通）

**已用 CLI 登录 acct1，并成功建出 T4 会话（`Session READY`，`Tesla T4, 15360 MiB`）。**

**关键：彻底不用 GUI 了**，详见 `docs/COLAB-CLI.md`。

```bash
python3 tools/oauth_login.py acct1    # 文件轮询，不会丢 PKCE
bash tools/colab_run.sh bench/all_in_one.py zaya   # 建会话→上传→执行→停会话
```

### 3b. 旧方案（已废弃）

**账号管理器 `tools/colab_acct.py` 已写好**（list/use/save/rotate）。

**登录脚本 `tools/oauth_login.py` 改成文件轮询**——之前的 FIFO 方案不可靠：
两个后台进程抢同一个 FIFO 的读端，进程一被中断就丢 PKCE。

**账号情况（用户提供）：**

| # | 代号 | 状态 |
| ---: | --- | --- |
| 1 | acct1 | ✅ 可用（今天额度用完，明天恢复） |
| 2 | acct2 | ❌ **锁在网页，不能用 API** |
| 3 | acct3 | ✅ 可用（需 iPad 2FA） |
| 4 | acct4 | ✅ 可用 |

**实际能轮换的是 acct1 / acct3 / acct4。acct2 跳过。**

**明天（只登录 1 / 3 / 4）：**
```bash
python3 tools/oauth_login.py acct1
python3 tools/oauth_login.py acct3     # 需要 iPad 2FA
python3 tools/oauth_login.py acct4
python3 tools/colab_acct.py list
python3 tools/colab_acct.py rotate     # 自动挑有额度的
```

## 明天的最短路径

1. **登录 1~2 个账号**（`oauth_login.py`，文件轮询不会再丢）
2. `python3 bench/all_in_one.py` —— 重编译 + 测 AR 和 double
3. **看 double_forward 的真实接受率和 tok/s**
4. 如果 double 不划算（2 次前向摊不平），再决定要不要打 single_forward 的补丁
5. 之后才做网页端和**具象化草稿**（用户最看重的功能）

## 关键数字（备忘）

| 项 | 值 |
| --- | --- |
| ZAYA AR（llama-server） | 64.6 tok/s |
| ZAYA AR（自写，稳态） | 1~2ms/token ≈ 600 tok/s |
| ZAYA 显存 | 5567 MiB（Q4_K_M 5.23 GiB） |
| mask token id | **4** |
| block size | **16** |
| 草稿数（double） | 15 |
| 验证位 | 8 |
| 词表 | 262,147 |
| EOS / EOT | 1 / 106 |

## 2026-12-13 00:30 进展（CLI 驱动，1.5 小时）

### ✅ AR 模式完全跑通

```
输出 105 字符 | 1.6s
单 token 解码: 49 24 2 2 2 2 2 2 ms      ← 稳态 2ms/token ≈ 500 tok/s
输出 '<think>\nWe need to write a Python function that checks whether a number is prime. The user asks: "Write a'
```

**之前「只输出 `o<think>` 就停」的 bug 确认是 logits 索引写死，已修。**

### ✅ double_forward 的接受率逻辑修好了

**两个致命 bug：**

| bug | 证据 |
| --- | --- |
| 草稿被拒仍提交被拒的草稿（违反投机解码铁律） | `比对[0]: 预测=1882 实际=818`，而 1882 正是下一轮草稿第一个 |
| 草稿起始位置错位（应在 p+1，p 已被 nt 占） | — |

**修完后接受率从 0% → 22.7%，平均每轮接受 2.83 个。**

### ❌ 但草稿的 decode 全部失败

```
❌ decode 失败 rc=-1 (n_tokens=1 pos0=20 causal=1)
❌ decode 失败 rc=-1 (n_tokens=16 pos0=22 causal=0)
```

**`llama_decode` 返回 -1（找不到 KV 槽位）。所以草稿读的是上一次验证的残留 logits，
导致草稿「成对重复」（`1882[We] 1882[We] 107[ ] 107[ ]`），输出是垃圾。**

**最诡异的地方：同样的 `n_tokens=1 pos0=20 causal=1` 在 AR 模式成功，在 double 模式失败。**

**下一步排查方向：**
1. 对比 AR 和 double 在第一次 decode 前的状态差异（double 里多了一次 `sample_at` 和 `E.seq.push_back`）
2. 怀疑 `cp.n_ubatch = 512` 对 CCA 递推记忆不友好（llama-server 用 2048 是能跑的）
3. 或者递推记忆要求 `llama_memory_seq_rm` 在每次 decode 前调用

**对照组结论：`--draft-causal` 开关没有区别 —— 因为 decode 根本没跑，不是注意力模式的问题。**

## 2026-12-13 01:45 —— 定位到 CCA 递推记忆的结构性限制

### 已修的三个 bug（都是真 bug）

| # | bug | 症状 |
| ---: | --- | --- |
| 1 | 草稿被拒仍提交被拒的草稿 | 违反投机解码铁律，永远在提交垃圾 |
| 2 | 草稿起点错位（p vs p+1） | 位置对不上 |
| 3 | 草稿为空时兜底分支**重复 decode 同一位置** | `rc=-1`，日志里能看到同一个 pos 20 被解两次 |

修完 3 后草稿质量明显变好：
```
第1轮草稿: 818[The] 2430[ user] 8150[ wants] 215401[isPrime] ...
```
前 4 个都合理。

### 卡在：CCA 递推记忆不能按位置截断

**现象：**
```
❌ decode 失败 rc=-1 (n_tokens=16 pos0=22 causal=0)
```

**原因链：**

1. ZAYA 的 40 层全是 CCA，llama.cpp 用 `llama_memory_recurrent` 实现
2. **递推记忆整个序列只有一个「格」**（`pos_min == pos_max == 19`，实测确认），
   它保存的是压缩后的历史，**不是按位置索引的 KV**
3. 所以我原来的做法「验证时把 [nt]+draft 全解码，再 `seq_rm` 掉未接受的部分」**根本不可行** ——
   `seq_rm(22, -1)` 会把唯一那个格删掉，序列状态整个清空
4. 之后在 22 解码就 `rc=-1`（找不到槽位）

### 正确的做法（下次直接照这个写）

**递推记忆必须「快照 → 试算 → 回滚 → 重新提交」：**

```
loop:
  snapshot()                          // 状态在 p-1
  decode([nt]+draft, at p, causal)    // 验证
  acc = 最长匹配前缀
  nt_next = argmax_at(acc)            // logits 在 restore 后仍在
  restore()                           // 回滚到 p-1（唯一正确的截断方式）
  decode([nt]+draft[0..acc-1], at p, causal)   // 正式提交，推进记忆
  p = p0 + 1 + acc
  nt = nt_next
  snapshot()
  decode(16 masks, at p, causal=false)   // 草拟
  draft = argmax(1..15)                  // 跳过 index 0（那是 nt 的位置）
  restore()
```

**代价：每轮 3 次前向（验证 + 提交 + 草拟）+ 2 次快照。**
**这基本上抵消了投机解码的收益 —— 和 Clover 的结论一致：刷新/回滚是结构性成本。**

**所以真正的判断可能是：ZAYA 的 BD 在 T4 上不划算。**
**但先把这个正确版本写出来实测，再下结论。**

### 实测数字（AR，可信）

| 项 | 值 |
| --- | --- |
| prefill（20 token） | 480ms |
| 稳态单 token | **2ms → 约 500 tok/s** |
| 输出质量 | 正常、连贯 |

## 2026-12-13 02:05 —— 结论：llama.cpp 的 causal_attn 对 ZAYA 无效

### 结构问题已解决

按「快照 → 验证 → 回滚 → 重新提交」重写后，**所有 decode 都成功了**（不再 rc=-1）。
CCA 递推记忆只能整体回滚，不能 `seq_rm` 按位置截断 —— 这条经验是确定的。

### 但草稿质量不行

| 尝试 | 接受率 |
| --- | ---: |
| 草稿起点错（nt 未进上下文） | 0.3% |
| **把 nt 放进 mask batch** | **3.8%** |
| 官方（有 draft head） | ~2.2 个/次 |

**草稿长这样：**
```
第2轮草稿: 92721[modelVersion] 136116[isComposite] 131406[MouseEnter] ...
```

### 决定性证据：causal_attn 开关没有效果

**用 `--draft-causal` 跑对照组，草稿和双向模式完全一样（逐 token 相同）。**

说明 `llama_set_causal_attn(ctx, false)` 对这个 CCA 模型**没有真正切换注意力模式** ——
llama.cpp 的 causal 标志可能只影响 `llama_memory_hybrid` 的 KV 部分，
而 ZAYA 的 40 层 CCA 走的是递推路径，读不到这个标志。

**所以「块内双向」在 llama.cpp 上做不出来，除非改图构建（`build_attn_inp_kq_mask`）
给不同 query 位置配不同的可见范围 —— 那就是 single_forward 补丁的工作量。**

### 最终判断

| 方案 | 状态 | 数字 |
| --- | --- | --- |
| AR（纯自回归） | ✅ 完全可用 | **500 tok/s**（2ms/token） |
| double_forward（llama.cpp 现成接口） | ❌ 草稿无效 | 3.8% 接受率，输出退化 |
| single_forward（需改 llama.cpp） | 📋 未开始 | 理论 2 倍，风险高 |

**ZAYA 在 T4 上作为普通 AR 模型完全可用，500 tok/s 比 Clover 的 39 快 12 倍。
但它的「块扩散」特性在 llama.cpp 上发挥不出来 —— 需要打补丁才行。**

### 如果继续，下一步

1. 改 `build_attn_inp_kq_mask`，加「前缀因果 + 块内双向」的混合 mask
2. 需要重新编译 llama.cpp（约 60 分钟，2 核）
3. 或者换 vLLM（官方支持 single_forward，但 T4 + 8.8B 的显存可能不够）
