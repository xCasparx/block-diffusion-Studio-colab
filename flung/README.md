# FLUNG-8B 接入（可选模块 · 可整体删除）

Black Forest Labs 的 **FLUNG-8B** —— 块扩散最正统的实现：
**块 128**（Clover 是 8、Basil 是 32），32~64 步去噪，每步出 4.8~6.5 token。

> ⚠️ **CC BY-NC 4.0，仅限非商用研究。** 要商用的话这个模块不能要。

---

## 为什么单独放一个目录

FLUNG **不能用原版 llama.cpp 跑** —— 它需要 `llama.cpp-flung.patch`
（基于 commit `0a06981`，和我们主项目用的 `4838ffb0` 不同）。

**所以它需要：独立的源码目录、独立的构建、独立的二进制。**
全部塞在这个 `flung/` 里，不和主项目混。

## 删除方法（三步，不留残渣）

```bash
rm -rf flung/                                    # ① 删目录
# ② 从 webapp/models.json 删掉 id 为 "flung" 的那一条
# ③ 不用管 adapters/__init__.py —— 它是 try/except 导入的
```

**第 ③ 步是关键**：`webapp/adapters/__init__.py` 里对 flung 的导入包在
`try/except ImportError` 里，目录删了服务照样启动，只是模型列表里少一个。

---

## 启用方法

```bash
bash flung/setup.sh          # 约 45 分钟（分段编译，可断点续）
```

然后：

```bash
COLAB_SESSION=你的会话 python3 webapp/server.py --port 8060
```

模型列表里会出现 `FLUNG-8B`。

---

## 目录

| 文件 | 作用 |
| --- | --- |
| `setup.sh` | 独立源码目录 + 打两个补丁 + 分段编译 + 下模型 |
| `adapter.py` | 适配器（读 CLI 的 JSON 事件，退回纯文本） |
| `stream-steps.patch` | **可选**：给 FLUNG 的 CLI 加每步输出（未验证） |
| `models.fragment.json` | 要合并进 `webapp/models.json` 的配置 |

## 可视化粒度

| 情况 | 能看到什么 |
| --- | --- |
| **只打上游补丁** | 每块 128 个 token 一次出现（块级） |
| **加上 `stream-steps.patch`** | 每步的当前估计，能看出 128 个位置在 32~64 步里怎么收敛 |

上游的 `-v` 只打一行统计（`N tokens, M blocks, X forwards/block`），**没有每步信息**。
所以想要逐步可视化必须打第二个补丁 —— 但那个补丁**没在真机上验证过**。

## 速度预期

| 量化 | 大小 | M5 Pro 实测 |
| --- | ---: | ---: |
| Q8_0 | 7.6 GB | 16.9 tok/s |
| Q6_K | 6.3 GB | 16.6 tok/s |
| Q5_K_M | 5.6 GB | 16.9 tok/s |

T4 上没测过。Q5_K_M 5.6 GB + KV cache（0.49 MB/token）在 15 GB 里够用。
