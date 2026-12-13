# 編譯速度：實測與對策

> 2026-12-13 實測。

## ⚡ 三句话结论（其余都是过程记录）

1. **用 ninja，别用 make** —— 同机器快 2.5 倍（12 分钟 → 4 分 45 秒）
2. **分段编译** —— 每 18 分钟打包 build 目录下载到本地（15~35 MB），
   会话被回收也不丢。4 段完成一次完整 CUDA 构建（共约 70 分钟）
3. **别关 MMQ** —— 省 10 分钟编译，赔 20 倍运行速度

**已验证产物**：`artifacts/llama-cuda-sm75-mmq.tgz`（34.9 MB），
恢复只需 10 秒（上传 + 解包）。

---

> 下面按时间顺序记录了探索过程，数字有演进（160 分钟 → 41 分钟 → 分段），
> **以本节结论为准**。

## 一、環境實況（這是根本原因）

```
nproc = 2
CPU   = Intel Xeon @ 2.00GHz
ccache / ninja / clang / distcc = 全部没有
ggml-cuda 源文件 = 71 个 .cu
最大单文件 = ggml-cuda.cu（266 KB，占全部 1.19 MB 的 22%）
```

**2 核 2GHz 是硬瓶頸。** 不是配置問題，是機器問題。

## 二、實測數據

| 配置 | 耗時 | 說明 |
| --- | ---: | --- |
| **CPU-only，make `-j4`** | **12 分鐘** | 首次嘗試 |
| **CPU-only，ninja `-j2`** | **285 秒（4 分 45 秒）** | **同機器快 2.5×** |
| **CUDA**（`-O3`，FA 開，`-j4`，2 核） | **50% 用了 80 分鐘** → 估 160 分鐘 | 中途 runtime 被 Colab 回收 |

**歸檔大小：`llama-cpu-bin.tgz` = 2.7 MB。** 下載只要幾秒。

### 最重要的兩個數字

**① ninja 比 make 快 2.5 倍**（12 分鐘 → 4 分 45 秒，同一台 2 核機器）。

原因：make 對每個目標 fork 一次 shell，2 核上調度開銷很大；
ninja 是單進程的依賴圖執行器，幾乎沒有這個開銷。

**② 歸檔只有 2.7 MB** —— 傳到 HF 幾乎瞬間，下次恢復 10 秒以內。

所以「編一次，歸檔復用」的實際收益是 **160 分鐘 → 10 秒**，不是 60 分鐘 → 1 分鐘。

**兩次都遇到 runtime 被回收**（CUDA 編譯喫內存 + 免費層限制）。
**這是比慢更嚴重的問題：長編譯在免費 Colab 上不可靠。**

## 三、按收益排序的對策

### 1. ⭐ 編一次，歸檔復用（最大收益：60 分鐘 → 1 分鐘）

```bash
# 編完後打包（只打 .so，約 20~40 MB）
tar czf llama-bin.tgz -C /content/build/bin $(cd /content/build/bin && ls *.so*)

# 上傳到 HF（建個私有 repo）
huggingface-cli upload 你的帳號/llama-bin llama-bin.tgz

# 下次會話
hf download 你的帳號/llama-bin llama-bin.tgz --local-dir /content
tar xzf /content/llama-bin.tgz -C /content/build/bin
```

**為什麼這是最優解**：llama.cpp 只在你要改它的時候才需要重編。
改 `bd.cpp` 只要重新 link（10 秒），不用碰 llama.cpp。

### 2. ⭐ 不需要 CUDA 時就別編 CUDA（160 分鐘 → 12 分鐘）

驗證事件格式、調可視化、測 API —— **CPU 版完全夠用**。
只有要演示速度時才需要 CUDA。

### 3. 削減 nvcc 的工作量

| 選項 | 效果 | 代價 |
| --- | --- | --- |
| `--ptxas-options=-O1` | ptxas 階段快 1.5~2× | 運行慢幾個百分點 |
| `CMAKE_CUDA_FLAGS="-O2"` | 少跑優化 pass | 同上 |
| `-DGGML_CUDA_FA=OFF` | 少 2 個文件（32 KB） | **這個版本收益很小** |
| `-DGGML_CUDA_MMQ=OFF` | 少 `mmq*.cu` | 某些量化變慢 |
| `-DGGML_CUDA_FORCE_CUBLAS` | 更少 kernel | 慢 |

**注意**：這個 pinned commit（`4838ffb0`）的 FA 只有 2 個文件，
所以「關 FA 提速」在這裡**不成立** —— 網上很多教程是針對舊版本的。

### 4. ⭐ 用 ninja（實測快 2.5 倍）

```bash
pip install ninja          # 2 秒
cmake -G Ninja ...
cmake --build . -j2        # 不是 -j4
```

**實測：同一台 2 核機器，make `-j4` 12 分鐘 → ninja `-j2` 4 分 45 秒。**

**2 核上跑 `-j4` 會讓 4 個 nvcc 搶內存**，反而更慢，還可能 OOM。
ninja 的優勢是沒有 per-target 的 shell fork 開銷，核數少時特別明顯。

### 5. ccache（只對重複編譯有效）

```bash
apt-get install -y ccache    # 或 conda
export CMAKE_CXX_COMPILER_LAUNCHER=ccache
export CMAKE_CUDA_COMPILER_LAUNCHER=ccache
```

**首次編譯零收益**，改一點點重編時接近 10×。
**我們的場景用得少**（改 bd.cpp 不重編 llama.cpp）。

### 6. 換機器

| 方案 | 核數 | 預估 CUDA 編譯 |
| --- | ---: | ---: |
| Colab 免費 | 2 | ~160 分鐘（還會被回收） |
| Colab Pro | 8 | ~40 分鐘 |
| Kaggle | 4 | ~80 分鐘 |
| 本機（M 系 Mac） | 8~12 | 交叉編譯不行，只能 CPU 版 |

## 四、推薦的實際流程

```bash
# ① 首次：編 CPU 版（12 分鐘）驗證邏輯
bash build-cpu.sh

# ② 需要速度時：編 CUDA 版（一次），立刻歸檔
bash build-cuda-fast.sh && tar czf bin.tgz ... && hf upload ...

# ③ 之後每次：下載歸檔（1 分鐘）
hf download ... && tar xzf bin.tgz
```

**關鍵心態：把 llama.cpp 當「二進制依賴」，不是「每次都要編的源碼」。**

## 五、給我們自己項目的具體建議

`bd.cpp` 的編譯只要 **10 秒**（單文件 + 鏈接）。
**所以迭代 `bd.cpp` 根本不用重編 llama.cpp** —— 之前我花 80 分鐘編 CUDA，
其實是為了「讓 bd 跑得快」，不是為了「改 bd」。

**下次的順序應該是：**
1. 先編 CPU 版（12 分鐘）→ 驗證功能
2. 功能對了，再一次性編 CUDA + 歸檔
3. 之後都從歸檔恢復

---

## 六、2026-12-13 晚：CUDA 編譯實戰（5 次嘗試，1 次成功）

### 成功的那次

```
ninja -j2 + -DGGML_CUDA_FA=OFF -DGGML_CUDA_MMQ=OFF
配置 5s + 编译 2484s（41 分钟）
归档 34.9 MB
```

**比 make 版的 160 分钟估算快 4 倍。** 归档已存到
`artifacts/llama-cuda-bin-sm75.tgz`（34.9 MB，gzip 校验通过）。

### 但那次构建是「残废」的

**关掉 MMQ 是致命错误。** MMQ（quantized matrix multiplication）是 Q4 模型
在 GPU 上快的根本 —— 关掉后退化成「反量化 + FP16 矩阵乘」。

实测：

| 版本 | Clover 速度 |
| --- | ---: |
| CPU-only | 0.10 tok/s |
| CUDA 但 MMQ 关 | **0.63 tok/s** |
| CUDA 且 MMQ 开（预期） | ~10-19 tok/s |

**所以「关 MMQ 省编译时间」是负优化** —— 省了 10 分钟编译，赔掉 20 倍运行速度。

### 五次尝试的结果

| # | 配置 | 结果 |
| ---: | --- | --- |
| 1 | make -j4, FA+MMQ 开 | 80 分钟跑到 50%，**runtime 被回收** |
| 2 | ninja, FA+MMQ 开 | 45 分钟跑到 214 个目标，**被回收** |
| 3 | ninja, FA+MMQ 关 | **41 分钟成功** ✅ |
| 4 | ninja, 只关 FA | 25 分钟时**被回收** |
| 5 | — | （未再尝试） |

**成功率 1/4。** 规律：免费 Colab 在持续高负载 40~60 分钟后会回收 runtime。

### 结论

**免费 Colab 不适合编 CUDA。** 不是配置问题，是平台限制。
如果一定要编，只能赌运气，或者：

1. **Colab Pro**（更长的 runtime 上限 + 8 核）
2. **本机/CI 编好**，把 `llama-cuda-bin-sm75.tgz`（34.9 MB）传上去
3. **别用 Clover**，改用 Basil（纯 PyTorch，GPU 上 7.3 tok/s，零编译）

**我们的实际选择：Basil 做实时演示，Clover 只做正确性参考。**

### 归档复用（可行，已验证）

```bash
# 保存
colab ssh -s SESS -- "cat /content/llama-cuda-bin.tgz" > artifacts/llama-cuda-bin-sm75.tgz

# 恢复（下次会话，约 1 分钟）
colab ssh -s SESS -- "cat > /content/bin.tgz" < artifacts/llama-cuda-bin-sm75.tgz
colab ssh -s SESS -- "mkdir -p /content/bcuda/bin && tar xzf /content/bin.tgz -C /content/bcuda/bin"
```

**34.9 MB 走 SSH 管道，gzip 校验通过**（PTY 没有破坏二进制，因为重定向时不用 PTY）。

---

## 七、分段编译（最终成功的方法）

**用户的关键提醒：「每一段都要上传，这样才能找回」。**

### 为什么必须分段

免费 Colab 在持续高负载 40~60 分钟后必回收 runtime。**整段编 45 分钟 = 赌运气。**

### 做法

```bash
SEG=1080   # 每段 18 分钟
timeout $SEG cmake --build /content/bcuda -j2 --target llama
# 无论成功与否，立刻打包 build 目录
tar czf /content/bstate.tgz -C /content bcuda
```

**然后立刻把 `bstate.tgz` 下载到本地。** 会话死了也不丢。

下次会话：
```bash
colab ssh -s SESS -- "cat > /content/bstate.tgz" < artifacts/buildstate/latest.tgz
bash seg.sh   # 自动解包 + 接着编
```

**ninja 是增量的**：解包后已编译的目标自动跳过，只编剩下的。

### 实测：4 段完成

| 段 | 时长 | 新增目标 | 归档大小 |
| ---: | ---: | ---: | ---: |
| 1 | 1088s | 132 | 15.2 MB |
| 2 | （会话被回收） | — | 15.2 MB（已保住） |
| 3 | 1092s | 25 | 33.9 MB |
| 4 | **rc=0** | 61 | **34.9 MB（完成）** |

**总耗时约 70 分钟（含两次会话重建），但每一步都有本地备份，不会前功尽弃。**

### 关键教训

1. **归档只有 15~35 MB** —— 走 SSH 管道几秒钟，完全可行
2. **每段结束立刻下载**，不要攒到最后
3. **ninja 增量编译**是分段的前提（make 也支持，但慢）
4. **`timeout` 杀不干净子进程**（ninja 的 cc1plus 会残留），但不影响下一次解包重来

### 最终结果

```
Clover-35B-A3B，T4，CUDA（FA 关、MMQ 开）
[bd] 40 tokens, 5 blocks, 10 steps, 2.1s, 19.44 tok/s
```

**19.44 tok/s，是 CPU 版（0.1）的 200 倍，和官方 README 的 19.6 吻合。**

产物：`artifacts/llama-cuda-sm75-mmq.tgz`（34.9 MB）
