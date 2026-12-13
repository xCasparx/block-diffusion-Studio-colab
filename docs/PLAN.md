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

## P1 · 真機串起來（工作室能不能用）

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

## P2 · Basil 的塊內去噪可視化

**為什麼**：現在 Basil 只能按 block=32 切塊，看不到「同一個位置在幾步之間怎麼變」。
而那個過程才是塊擴散最該展示的。

**怎麼做**：
1. 讀 `basil_infer/samplers.py`，看 `prefix_eb` / `ancestral` 的循環結構
2. 加一個 `step_callback`（或在 `engines/basil_run.py` 裏 monkey-patch）
3. 每次去噪發一個 `step`，state 用 `pending`，定稿時轉 `accept`

**風險**：中。要改上游代碼或用 monkey-patch，上游更新會失效。

**驗收**：界面上同一個位置的 token 從亂碼逐步收斂。

---

## P3 · Clover 的 `--stream-steps`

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
