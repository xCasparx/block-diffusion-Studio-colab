# 擴散模型工作室

一個通用的**擴散/投機模型可視化工作台**。它不綁定任何模型 ——
加新模型只要寫一個適配器，前端一行都不用改。

## 它長什麼樣

```
┌──────────────────────────────────────────────────────────┐
│ 擴散模型工作室   [ZAYA1.5-8B ▾] 自投機   9.3 tok/s 23.5% │
├──────────────────────────────────────────────────────────┤
│ 輸出                                                      │
│ <think>                                                   │
│ We need to write a Python function that checks ...        │
├──────────────────────────────────────────────────────────┤
│ 步驟時間線                                                │
│ #9  2/8  [Python][function][that][checks]...              │
│ #10 1/8  [that][checks][whether][a]...                    │
└──────────────────────────────────────────────────────────┘
```

**綠色 chip = 被採納（寫進正文），灰色淡出 = 被丟棄。**
一眼就能看出模型這一步猜得準不準。

## OpenAI 兼容 API

任何 OpenAI 客戶端都能直接接，`base_url` 指向本服務即可：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8012/v1", api_key="EMPTY")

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
| `GET /v1/models` | 列出模型（`mock` / `basil` / `clover` / `zaya`） |
| `POST /v1/chat/completions` | 流式 + 非流式 |
| `POST /v1/completions` | 传统补全 |

**注意**：`messages` 会被压成一个 prompt（多轮用 `[role] content` 拼接）。
引擎只吃纯文本，没有真正的多轮对话状态。

**`model` 可选 `mock`** —— 不加载任何模型，回放一段固定的块扩散轨迹，
用来测客户端或演示界面，不烧 GPU。

## 跑起来

```bash
python3 webapp/server.py --port 8000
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
| ZAYA1.5-8B-Diffusion | 自投機 | ✅ 已接 | 500 tok/s（AR 穩態） |
| **Basil-1B-TSD** | **區塊擴散** | ✅ **已接** | **11.4 tok/s，tpf=3.85** |
| Clover-35B-A3B | 區塊擴散 | ⚠️ 接口就緒，需要 `bd.cpp` 加 `--stream-steps` | — |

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
H200 上 903 tok/s → T4 上 11.4 tok/s（约 80 倍差距，主要是 bf16 模拟 + Triton 内核不优化 SM75）。

**為什麼 Clover 還不能跑**：現在 `bd.cpp --stream` 只在每塊定稿後吐一行，
看不到塊內的去噪過程。而塊內過程恰恰是塊擴散最該展示的東西
（同一個位置在幾步之間怎麼從亂碼變成確定的 token）。

## 本地看界面（不需要模型）

```bash
python3 /tmp/mockstudio.py   # 假事件流
open http://127.0.0.1:8766
```
