# 待辦計劃（2026-12-13 上午整理）

> 狀態：**暫時擱置**，等用戶決定優先級。
> 每項都寫了「為什麼做、怎麼做、風險」。

---

## ⛔ P0 已作廢（2026-12-13 13:10 查證）

**結論：ZAYA 的塊擴散在 llama.cpp / GGUF 上根本不可能做，不是補丁能解決的。**

### 證據鏈

**1. GGUF 缺了整個擴散輸出通路**

用 HTTP Range 讀 Q4_K_M 的前 20MB、手寫解析 GGUF v3 頭：

```
version=3  tensors=1163  kv=40
含 diffusion/draft/markov 的: 0
前3: output_norm.weight, res_scale_in.bias, res_scale_in.weight
后3: blk.39.ffn_router_out.weight, blk.39.ssm_conv1d.bias, blk.39.ssm_conv1d.weight
```

**而原始 BF16 權重裏有：**
- `diffusion_markov_head.w1` / `w2`（rank-256 的 Markov 頭）
- `diffusion_output_layer.weight`
- `draft-heads.safetensors`（**1.34 GB**）

**轉 GGUF 時全被丟掉了。** 官方模型卡寫明：「diffusion draft heads 另計 0.67B」。

**2. 所以我們的自寫解碼器一直在用錯的輸出頭**

草稿是亂碼（`modelVersion` / `MouseEnter`）、接受率 3.8%、`causal_attn` 開關無效
—— 全部由此解釋。**不是注意力模式的問題，是權重不在。**

**3. 官方只支持 vLLM，而且 T4 不在名單**

模型卡原文：
> Diffusion decoding needs the vLLM `zaya` images.
> Hugging Face Transformers loads the checkpoint as `ZayaForCausalLM` ...
> **but decodes autoregressively: it skips the diffusion draft heads, so there is no speedup.**

vLLM 支持列表：Blackwell (GB200/B200/B300)、H200、DGX Spark、MI355X。
**T4（SM75）不在其中。**

**4. 參考實現的關鍵細節（來自 cortiq 的 docs/CLOVER.md）**

Clover 的 `draft` 模式做法和我們收斂到的設計一致：

> one preview of `[pending token, masks]` proposes a block, one causal forward
> verifies it, the accepted prefix plus one token go out and the state rewinds to them

**但 GDN 層跑的是「block operator」，不是普通因果更新：**
- 因果卷積抽頭覆蓋 `[conv state | block]`，**外加塊內右向三行**
- 每 value head 對塊內 l2 歸一化的 key 做 softmax
- 一個 history slot，值是 clean state 的讀出按該行 gate 衰減
- MoE 整塊共享一個 expert 集合（Clover 每層約 15/256）

**而且這些算子帶自己的權重**（`bd_gdn_conv_right_weight.safetensors`、
`bd_gdn_softmax_scalars.safetensors`）。**不是改 mask 能變出來的。**

### 經濟性（cortiq 實測，RTX 5090）

| 模式 | prose | code |
| --- | ---: | ---: |
| `ar` 因果 | **120** | **121** |
| `draft` 16 行自投機 | 42 | 104 |
| `denoise` 塊去噪 | 18–26 | 63–95 |

**純因果最快。** 自投機只在 code 上勉強打平。這和我們在 Clover、ZAYA 上的觀察一致。

### 那我們現在有什麼

**AR 500 tok/s（T4）** —— 官方 B200 上是 1,215 tok/s，但 B200 比 T4 快一個數量級。
**所以我們的實現其實已經很接近硬體極限了。**

**塊擴散的可視化用 Basil-1B 來展示**（已接入，tpf 3.85，能跑）。

---

## ~~P0 · ZAYA 的塊內雙向補丁~~（作廢，見上）

**為什麼**：ZAYA 是塊擴散模型，但 `llama.cpp` 的 `causal_attn` 對它的 40 層 CCA 無效
（實測：`--draft-causal` 開關前後草稿逐 token 相同）。所以草稿是基於錯誤的注意力模式算的，
接受率只有 3.8%，輸出退化。**不修這個，ZAYA 的「擴散」特性就展示不出來。**

**怎麼做**：
1. 在 `ggml-cpu` / `ggml-cuda` 的 `build_attn_inp_kq_mask` 加逐位置可見性
   - 前綴（已提交的 token）：只看自己和更早 → 因果
   - 當前塊（mask 位）：塊內互相可見 → 雙向
2. 新增 `llama_set_block_attn(ctx, block_start, block_size)`，或複用 `causal_attn` 加一個
   `block_attn_size` 參數
3. 重編 llama.cpp（2 核約 60 分鐘）

**風險**：
- 要動 ggml 內核，CUDA 和 CPU 兩套都要改，容易出錯
- 改完可能發現 CCA 的遞推路徑根本不走 attn mask（那就白改）

**驗收標準**：`zaya-bd --mode double` 的接受率從 3.8% 升到 30%+，輸出連貫。

---

## ✅ P1 已完成（2026-12-13 14:38）

**真機端到端跑通：本地 UI → `colab ssh` → 遠端 Basil-1B → SSE → 瀏覽器。**

实测截图：
```
擴散模型工作室   [Basil-1B-TSD ▾] 區塊擴散     7.3 tok/s  14步
輸出：<think> Okay, I need to write a Python function to check if a number is prime...
      ...def is_prime(n): if n <= 1: return False; if n == 2: return True;
      if n % 2 == 0: return False; max_divisor = int(n**0.5) + 1
步驟時間線：#10 32/32  #11 32/32  #12 32/32  #13 32/32  #14 25/25
完成 · 441 tok / 310.98s · 14 步
```

**架构：本地 UI + 远端引擎，不需要端口转发。**
`models.json` 写 `"via":"colab","session":"zaya"`，适配器把命令包成
`colab ssh -s zaya -- env PYTHONPATH=... python3 /content/bds/webapp/engines/basil_run.py`。

### 踩到的坑（都会复发，记下来）

| 坑 | 现象 | 解法 |
| --- | --- | --- |
| **SSH 隧道走不通** | `--proxy-mode` 报 `Permission denied (publickey)` | 放弃隧道，改用 `colab ssh -- CMD` 流式执行 |
| **SSH 端点消失** | `Endpoint not found (HTTP 404): this runtime does not expose the /colab/ssh endpoint` | runtime 被重建过；`colab stop` + `colab new` 重建 |
| **SSH 只能一个连接** | `Already-active SSH session (HTTP 429)` | 清掉残留 `colab ssh` 进程；不行就重启 runtime |
| **本地路径跑到远端** | `python3: can't open file '/Users/apple/...'` | `via=colab` 时用 `python3` 和远端绝对路径 |
| **警告被当致命错误** | SM75 的 bf16 提示让前端关掉连接 | 引擎发 `info` 而不是 `error`，前端 info 不关流 |
| **后台进程被 shell 杀掉** | 服务启动后立刻 `ERR_CONNECTION_REFUSED` | 用 `run_in_background`，不要 `(cmd &)` |

### 已知体验问题

**Basil 的 `generate()` 一次性返回全文，所以生成期间界面空白 2~5 分钟，
最后所有 step 一起涌出。** 这是引擎限制（P2 要解决的就是这个）。

---

## ~~P1 · 真機串起來~~（已完成，见上）

**為什麼**：後端和前端分別驗證過了（Colab 真後端 / 本地 mock 前端），
但**還沒在真模型上跑過完整鏈路**。

**怎麼做**：
```bash
# Colab
python3 webapp/server.py --port 8000
# 本地
ssh -L 8000:127.0.0.1:8000 ...
open http://127.0.0.1:8000
```

**風險**：低。主要是 SSH 隧道穩定性。

**驗收**：瀏覽器裏選模型 → 生成 → 看到步驟時間線滾動。

---

## ✅ P2 已完成（2026-12-13 14:25）

**塊內去噪過程現在實時可見。**

实测截图（n=32，一个块）：
```
#238 b32  8/32  [adr][DNA][pseudocode][Sets][vlsopd][analytical][verling]...
#239 b32  6/32  [adr][DNA][pseudocode][Sets][vlsopd][analytical][verlng]...
#240 b32 16/32  ...逐渐变成真实 token...
#241 b32 24/32  ...
```

**`8/32 → 24/32` 是这个块已定稿的位置数在增长**，chip 从随机噪声逐步收敛成真 token。
输出同时是正确的质数判定函数。

### 做法：包装 `forward_block`，不改上游源码

```python
orig_fb = engine.forward_block
def hooked(*args, **kw):
    out = orig_fb(*args, **kw)
    loc = sys._getframe(1).f_locals      # ← 拿调用者的局部变量
    frozen = loc.get("frozen")           # 哪些位置已定稿
    valid  = loc.get("valid")            # 哪些位置属于这个块
    blk    = loc.get("b")                # 块号
    xt     = args[0]                     # 块的 32 个位置
    emit({"t":"step","i":n,"blk":blk,"cands":[...]})
    return out
engine.forward_block = hooked
```

采样器每做一次去噪/验证都会调 `forward_block`，`xt` 就是块当前的样子。
**钩子用 try/except 包死，绝不影响生成。**

### 已知小问题

**`acc` 计数不单调**（`8/32` → `6/32`）。可能因为 `sys._getframe(1)` 在多节点草稿批
（`nodes_xt_buf[:n_nodes]`）时取到的 `frozen` 与 `xt[0]` 不同步。
**不影响可视化效果，但数字不准。**

**提交的文本仍然是生成结束后一次性出现**（引擎不暴露 per-block commit）。

---

## ~~P2 · Basil 的塊內去噪可視化~~（已完成，见上）

**為什麼**：現在 Basil 只能按 block=32 切塊，看不到「同一個位置在幾步之間怎麼變」。
而那個過程才是塊擴散最該展示的。

**怎麼做**：
1. 讀 `basil_infer/samplers.py`，看 `prefix_eb` / `ancestral` 的循環結構
2. 加一個 `step_callback`（或在 `engines/basil_run.py` 裏 monkey-patch）
3. 每次去噪發一個 `step`，state 用 `pending`，定稿時轉 `accept`

**風險**：中。要改上游代碼或用 monkey-patch，上游更新會失效。

**驗收**：界面上同一個位置的 token 從亂碼逐步收斂。

---

## ✅ P3 已完成（2026-12-13 16:22）

**Clover 的块内去噪也接进来了，而且正文能按块流式输出。**

实测（CPU-only 构建，n=16）：
```
输出：<think>
      The user wants a Python function to check if a number is prime.

步骤时间线：
#1  b1  5/8  [<think>][⏎][The][ user][ wants][·][·][·]
#2  b1  8/8  [<think>][⏎][The][ user][ wants][ a][ Python][ function]
#3  b2  6/8  [to][ check][ if][ a][ number][ is][·][·]
#4  b2  8/8  [to][ check][ if][ a][ number][ is][ prime][.]
```

**这是块扩散最标准的画面：一个块 8 个位置，先定稿 5 个（置信度高的），
下一步把剩下的 3 个填满。** `·` 就是还没定稿的 mask 位。

### 改动

**`bd.cpp` 加 `--stream-steps`**（约 40 行）：每步去噪吐一行
```json
{"t":"step","i":2,"blk":1,"cands":[{"x":"<think>","state":"accept"},...]}
```
`state=accept` 已定稿、`pending` 还是 mask。

**`clover.py` 适配器重写**成直通通用协议。

### 踩到的坑

| 坑 | 现象 | 解法 |
| --- | --- | --- |
| **`--stream` 的文本事件没有 `tokens` 字段** | 正文一直空着 | 格式是 `{"t":"<文本>"}`，**`t` 本身就是文本** |
| **`A && B && C &` 把整条链后台化** | 构建脚本没写进去 | 拆成两次 `colab ssh` |
| **SSH 只能一个连接** | 同时发两个请求 → 429 | 一次只能跑一个生成 |

### 构建成本（备忘）

CPU-only 构建 llama.cpp：**约 12 分钟**（`-DGGML_CUDA=OFF`，`-j4`）。
模型 12.3GB 下载约 2 分钟。
**但 CPU 推理极慢（约 0.9 tok/s）**，16 个 token 要 3~4 分钟。
要实用必须编 CUDA 版（约 60 分钟）。

---

## ~~P3 · Clover 的 `--stream-steps`~~（已完成，见上）

**為什麼**：`clover-app/bd.cpp` 已有可跑的 BD（19.6 tok/s），但 `--stream` 只在每塊定稿後吐一行。

**怎麼做**：在 `bd.cpp` 的塊內去噪循環裏加一行 JSON 輸出。

**風險**：低。改自己的代碼。

---

## P4 · ZAYA 在 T4 上的速度再壓榨

**現狀**：AR 穩態 2ms/token ≈ 500 tok/s（比 llama-server 快 10 倍）。
**還有空間嗎**：prefill 480ms 偏慢，可以試 CUDA graph 捕獲。

**風險**：低優先級，收益有限。

---

## 已完成的（供對照）

| 項 | 結果 |
| --- | --- |
| ZAYA 在 T4 上跑通 GPU | 64.6 tok/s（llama-server） |
| 自寫解碼器 AR | **500 tok/s** |
| 修掉 7 個真 bug | 見 `docs/STATUS.md` |
| 定位 CCA 遞推記憶限制 | `seq_rm` 會清空唯一格，必須快照回滾 |
| 通用工作室架構 | 適配器 + 模型清單 + 統一事件協議 |
| 接入 Basil-1B-TSD | T4 上 11.4 tok/s，tpf 3.85 |
| 多帳號 Colab 管理 | `tools/colab_acct.py` + `oauth_login.py` |
| CLI 驅動替代 GUI | `tools/colab_run.sh` |

---

## 2026-12-13 17:50 —— 账号切换真根因 + 传输方式重构

### 根因：token 存在 macOS 钥匙串，不在文件里

用户质疑「你是不是把三个账号都打开了」，查证后发现**更严重的问题：账号切换从来没生效过**。

```
KEYRING_SERVICE_NAME = "google-colab-cli"
KEYRING_USERNAME     = "oauth_token"
LEGACY_TOKEN_PATH    = ~/.config/colab-cli/token.json
    # "Plaintext token location used before tokens moved to the keyring. Read once"
```

**新版 colab CLI 把 token 存在系统钥匙串，`token.json` 只是旧版迁移路径、只读一次。**
所以所有「写文件切账号」都是静默无效的 —— 一直在用 acct1，那些
`Service Unavailable` 全是 acct1 的额度问题，跟 acct3/acct4 无关。

**改成 `keyring.set_password('google-colab-cli','oauth_token', json)` 后，
acct3 立刻拿到了 T4。** 用户判断是对的。

### 传输方式：`colab ssh` → `colab exec`

**`colab ssh` 一次只允许一个连接**，服务器反复起子进程时必然撞
`Already-active SSH session (HTTP 429)`。清本地进程没用（锁在服务端），
只能重启 runtime。

**改用 `colab exec -s SESS -f script.py`：走内核，没有连接数限制。**

坑：ipykernel 的 stdout 没有 `fileno()`，不能 `subprocess.run(stdout=sys.stdout)`，
要改成管道逐行转发。

### 现在全部打通

```
本地 OpenAI API  →  colab exec  →  Colab GPU 上的 Clover/Basil  →  SSE 流回
```

实测：
- `POST /v1/chat/completions` → `{"content":"<think>\nThe user said me to say"}`
- 界面：4 步块内去噪，5/8 → 8/8，正文按块出现

**Clover 在 CPU 上只有 0.1 tok/s（14 token / 97 秒）** —— 要实时必须编 CUDA。
