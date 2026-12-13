# 輸出退化重複：根因與修復

> 2026-12-13 20:50 解決。

## 現象

```
simple, clear codeocumentedocumented doc include includestringstring explainingstringstringstring usage usage
```

`ocumentedocumented`、`stringstring`、`usage usage` —— 看起來像流式輸出重複，
但**不是**。`--stream` 的 `out_n0` 邏輯是對的（每塊只發新增的部分）。

**是真的模型退化。**

## 根因：每塊去噪步數太少

`bd.cpp` 默認按置信度閾值提交，實測日誌：

```
[bd] steps/block: min 2 p50 2 p90 2 max 2 | capped 1/2 (50%)
```

**每塊 8 個位置只去噪 2 步就要定稿** —— 一步提交 4 個 token，
模型根本沒有足夠的機會修正。塊擴散的質量完全依賴去噪步數。

## 修復：`--steps 8`

| 配置 | 速度 | 質量 |
| --- | ---: | --- |
| 默認（2 步） | 19.4 tok/s | ❌ 嚴重重複 |
| **`--steps 8`** | **13.5 tok/s** | ✅ **完全乾淨** |
| `--steps 32` | 13.2 tok/s | ✅ 同樣乾淨（沒有更好） |
| `--steps 8 --temp 0.3` | 16.5 tok/s | ❌ 重複更嚴重 |

**關鍵發現：**
1. **8 步是甜蜜點** —— 32 步沒有更好，只慢不划算
2. **加溫度反而更糟** —— greedy（temp=0）在這個模型上最穩
3. **代價是 30% 速度**（19.4 → 13.5），但質量從不可用變成可用

## 為什麼加溫度會變差

塊擴散在每步要對多個位置同時決策，採樣噪聲會讓「已經定稿的位置」和
「還在去噪的位置」產生矛盾，下一步又被這個矛盾帶偏。
**greedy 至少保證每步的決策是自洽的。**

## 實際效果

```
<think>
The user wants a Python function that adds two numbers. This is a straightforward request.
I should provide a simple, clear implementation with:

1. A function definition using `def` keyword
2. Parameters for the two numbers
```

**零重複，結構清晰。** 13.5 tok/s 對演示完全夠用。

## 配置

`webapp/models.json`：
```json
{"id": "clover", "steps_pb": 8, ...}
```

适配器会自动加 `--steps 8`。

---

## 界面参考：FLUNG-8B 的官方演示

BFL 的 demo（`spaces/black-forest-labs/flung-8b`）对块扩散的可视化做得很好。
**学了三个想法，没抄实现：**

| 他们的做法 | 我们的实现 |
| --- | --- |
| 每个 token 用透明度编码置信度（CSS 变量 `--c`） | 暂未做 —— 需要引擎吐 confidence |
| 「这一步变了的 token」用底部描边标出 | ✅ **纯前端 diff 实现**：上一步 pending、这步 accept → 加琥珀下划 |
| 64 个细刻度条表示整块填充进度 | ✅ 每行一条 46px 进度条 |
| 图例用色块说明状态 | ✅ 时间线顶部图例 |
| 空状态用虚线框 + 斜纹底 | ✅ 借鉴形式，用我们的配色 |

**没抄的**：他们的米白/紫罗兰配色、Gradio 结构、整体布局。
我们保持暖炭 + 琥珀的仪器感。
