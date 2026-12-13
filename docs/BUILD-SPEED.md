# 編譯速度：實測與對策

> 2026-12-13 實測。目標是回答「怎麼讓 llama.cpp / bd.cpp 編得快」。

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
