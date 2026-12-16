# 擴散模型工作室

一個通用的**擴散/投機模型可視化工作台**。它不綁定任何模型 ——
加新模型只要寫一個適配器，前端一行都不用改。

## 它長什麼樣

```
┌───────────┬───────────────────────────────────┬──────────────┐
│ 模型       │ 輸出                               │ 步驟時間線     │
│ ● Mock     │ <think>                            │ 塊 b0         │
│   Clover   │ We need to write a Python function │ #1 1/8 [Py]…  │
│   Basil    │ that checks whether a number is …  │ #2 3/8 [that] │
│   ZAYA     │                                    │ 塊 b1         │
│   K2       │                                    │ #3 0/8 …      │
│   FLUNG    │                                    │              │
├───────────┴───────────────────────────────────┴──────────────┤
│ [ 輸入提示詞…                                   ]  [ 生成 ]    │
└──────────────────────────────────────────────────────────────┘
```

浅色「纸本实验室」主题：左侧模型栏 + 中间输出 + 右侧时间线（可拖分栏）。
顶栏「API」按钮打开接口文档弹窗（含 cURL / Python / JS 片段 + 「試一試」）。

**綠色 chip = 被採納（寫進正文），灰色淡出 = 被丟棄。**
一眼就能看出模型這一步猜得準不準。

## OpenAI 兼容 API

任何 OpenAI 客戶端都能直接接，`base_url` 指向本服務即可：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8060/v1", api_key="EMPTY")

# 非流式
r = client.chat.completions.create(
    model="clover",
    messages=[{"role": "user", "content": "Write a prime checker"}],
    max_tokens=256,
)
print(r.choices[0].message.content)

# 流式
for chunk in client.chat.completions.create(
    model="basil", messages=[{"role": "user", "content": "What is 17*23?"}],
    max_tokens=128, stream=True,
):
    print(chunk.choices[0].delta.content or "", end="")
```

支持：

| 端点 | 说明 |
| --- | --- |
| `GET /v1/models` | 列出模型（`mock` / `basil` / `clover` / `zaya` / `k2` / `flung`） |
| `POST /v1/chat/completions` | 流式 + 非流式 |
| `POST /v1/completions` | 传统补全 |
| `GET /api/gen?model=&prompt=&n=` | SSE 流，带每步去噪事件（前端用） |
| `GET /api/models` | 工作室模型清单（含 `kind` / `block` / `unit`） |
| `GET /health` | 健康检查 |

所有响应带 `Access-Control-Allow-Origin: *`，支持 `OPTIONS` 预检。

**注意**：`messages` 会被压成一个 prompt（多轮用 `[role] content` 拼接）。
引擎只吃纯文本，没有真正的多轮对话状态。

**`model` 可选 `mock`** —— 不加载任何模型，回放一段固定的块扩散轨迹，
用来测客户端或演示界面，不烧 GPU。

## 跑起来

```bash
python3 webapp/server.py --port 8060
# 換清單：--models path/to/models.json
```

## 加一個新模型（三步）

### 1. 寫適配器 `adapters/你的模型.py`

```python
from .base import Adapter

class MyAdapter(Adapter):
    kind = "block-diffusion"   # speculative | block-diffusion | masked-diffusion | ar
    unit = "去噪步"             # 前端顯示的單位
    block = 8                   # 一步並行多少個候選
    note = "一句話說明"

    def generate(self, prompt, n):
        self.start_clock()
        yield self.meta_event()
        # 起你的引擎，把它的輸出翻譯成通用事件
        for step in engine(prompt, n):
            yield {"t": "step", "i": step.i,
                   "cands": [{"x": c.text, "state": c.state, "score": c.conf}
                             for c in step.cands]}
            for tok in step.committed:
                yield {"t": "commit", "x": tok}
        yield {"t": "done", "tokens": ..., "sec": self.elapsed()}
```

### 2. 註冊 `adapters/__init__.py`

```python
from .mine import MyAdapter
REGISTRY = {..., "mine": MyAdapter}
```

### 3. 加進 `models.json`

```json
{"id": "mine", "adapter": "mine", "name": "顯示名",
 "bin": "...", "gguf": "...", "enabled": true}
```

## 事件協議（前端只認這個）

| 事件 | 欄位 | 說明 |
| --- | --- | --- |
| `meta` | `model, kind, block, unit, note` | 開頭一次 |
| `step` | `i, cands:[{x, state, score?}]` | 一步 = 一次並行提候選 |
| `commit` | `x` | 確定下來的 token |
| `stats` | `tok_s, accept_rate, steps, acc, draft` | 實時統計（可選） |
| `done` | `tokens, sec, steps, accept_rate, tok_s` | 結束 |
| `error` | `msg` | 出錯 |

`state` 取值：`accept`（綠）/ `reject`（灰淡出）/ `pending`（黃，去噪中）

## 已支援

| 模型 | 類型 | 狀態 | T4 實測 |
| --- | --- | --- | --- |
| ZAYA1.5-8B-Diffusion | 自投機 | ⚠️ **僅 AR 可用**（GGUF 缺擴散頭） | 500 tok/s（AR） |
| **Basil-1B-TSD** | 區塊擴散 | ✅ 完整可用 | 7.3 tok/s，tpf 3.85 |
| **Clover-35B-A3B** | 區塊擴散 | ✅ **完整可用** | **13.5 tok/s** |
| **K2-Horizon-3.7B** | **AR**（512K 上下文） | ✅ 可用（非擴散） | **47.4 tok/s** |
| **FLUNG-8B**（可選） | 區塊擴散（block 128） | ✅ 完整可用（先 `bash flung/restore.sh`） | **12.6 tok/s** |
| `mock` | 回放 | ✅ 演示/測客戶端 | 即時 |

### Basil-1B-TSD 接線筆記

**它不是 GGUF，是純 PyTorch 模型**（自研 byte-level BPE 65k + looped DiT，
block=32，每次前向跑 29 個 block），必須走 `basil_infer` 這個 Python 包。

```bash
git clone https://github.com/Rhine-AI-Lab/basil.git /content/basil
export PYTHONPATH=/content/basil/src     # ← 不要 pip install，见下面
python3 webapp/engines/basil_run.py --prompt "What is 17*23?" --n 64
```

**坑：`basil-infer` 的 `pyproject.toml` 要求 Python `<3.13,>=3.12`，Colab 是 3.13.18，
`pip install -e .` 直接报错。** 但它是纯 Python 包（`src/basil_infer`），
**把 `src` 加进 `PYTHONPATH` 就能导入，不用装** —— 依赖 torch/triton/tokenizers/
safetensors/huggingface-hub 在 Colab 上都现成。

**T4 上 bf16 不是原生支持**（SM75），会打印警告但能跑，只是慢：
H200 上 903 tok/s → **T4 上 7~11 tok/s**（视输出长度，短输出摊薄加载开销后偏高）。
约 80~120 倍差距，主要是 T4 没有原生 bf16（SM75）+ Triton 内核不针对它优化。

### Clover 的块内过程怎么来的

给 `bd.cpp` 加了 `--stream-steps`（约 40 行）：每步去噪吐一行
```json
{"t":"step","i":2,"blk":1,"cands":[{"x":"<think>","state":"accept"},...]}
```
`state=accept` 已定稿、`pending` 还是 mask。

**关键参数 `--steps 8`**：默认每块只去噪 2 步，质量会崩
（输出 `ocumentedocumented` 这种重复）。8 步是甜蜜点，32 步没有更好。
代价是速度从 19.4 降到 13.5 tok/s。详见 [../docs/QUALITY-FIX.md](../docs/QUALITY-FIX.md)。

## 本地看界面（不需要模型）

`models.json` 里自带 `mock`（回放固定的块扩散轨迹，不加载任何模型）：

```bash
python3 webapp/server.py --port 8060
open http://127.0.0.1:8060      # 左侧选 Mock，点生成
```
