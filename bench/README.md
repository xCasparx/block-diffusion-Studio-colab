# bench/ —— 一次性诊断脚本

## 保留的（还有用）

| 文件 | 作用 |
| --- | --- |
| `all_in_one.py` | 完整流程：下载模型 → 编译 `zaya.cpp` → 测 AR 和 double |
| `build_zaya.py` | 只编译 `zaya.cpp` |
| `bringup_zaya.py` | 环境准备：CUDA 库路径、后端组装 |

## archive/ —— 已归档

`diag_*.py` / `fix_*.py` / `probe_*.py` / `build_llama_zaya.py`

**都是排查特定问题时的临时脚本**，问题已解决，留着只为追溯。
不要直接跑 —— 里面的路径和参数都是当时的状态，早就变了。

## 注意

`all_in_one.py` 里的 double_forward 部分**已经证明不可行**
（GGUF 缺扩散头，见 [../docs/PLAN.md](../docs/PLAN.md)），
它现在只用来验证 AR 通路是否正常。
