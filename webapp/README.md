# 草稿可視化网页

把 ZAYA 每轮的草稿 token 画出来：**✓ 绿色=被接受（写入正文）、✗ 淡出=被丢弃**。

## 跑起来

```bash
# Colab 上（模型和二进制要先准备好，见 docs/COLAB-CLI.md）
python3 webapp/server.py \
  --port 8000 \
  --model /content/zaya/Zaya1.5-8B-Diffusion-Q4_K_M.gguf \
  --bin /content/zaya/zaya-bd \
  --backend-dir /content/zaya/llama-b13171
```

打开 `http://127.0.0.1:8000`。

## 本地看界面（不需要模型）

```bash
python3 /tmp/mockweb.py     # 假事件流，只验证 UI
open http://127.0.0.1:8765
```

## 结构

| 文件 | 作用 |
| --- | --- |
| `server.py` | 起 `zaya-bd` 子进程，把 JSON 事件转 SSE，托管静态页 |
| `static/index.html` | 布局：输出区 + 草稿区 + 输入栏 |
| `static/style.css` | 暗色主题 |
| `static/app.js` | SSE 订阅、草稿 chip 渲染、统计 |

## 事件协议

`zaya-bd --stream` 每轮输出一行 JSON：

```json
{"t":"round","p":11,"acc":2,"d":[{"x":"\n","a":1},{"x":"The","a":0}, ...]}
```

- `d[0]` 是模型自己的 token（一定 `a=1`）
- 后面 15 个是草稿，`a` 表示是否被接受
- 前端把 `a=1` 的写进正文，`a=0` 的淡出留痕
