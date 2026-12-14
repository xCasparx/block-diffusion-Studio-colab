// clover-bd —— 自己写的区块扩散去噪（Block Diffusion）驱动
//
// 算法照 DiffuSpace 的 modeling_clover_moe.py::generate：
//   1. prompt 做一次 causal prefill
//   2. 每个块填满 mask_token，然后循环：
//        回到「块之前的干净状态」→ 只跑这 32 个 token → 取 logits
//        → 屏蔽 mask_token → 贪心 argmax → softmax 置信度
//        → 按置信度降序，取「累积联合置信度 >= joint」的最长前缀一起提交
//        直到整块定稿
//   3. 定稿的块写进 cache，快照新状态，进入下一块
//
// 关键：混合 GDN 的递推状态没法按位置回滚，所以每步要回到「块之前」的干净状态。
// 做法：PARTIAL_ONLY 快照（只存递推状态，不碰 KV）+ llama_memory_seq_rm 丢掉块窗口的 KV。
// 快照留在显存（ON_DEVICE，62.8MB），回滚只要 1.2ms；过 PCIe 则是 18.9ms。
//
// 默认 block=2：块内联合歧义小，2 个 token 一步即可定稿，512 token 约 19.6 tok/s。
// block=8 约 12.3、block=16 约 10.0、block=32 约 5.8（块越大，每 token 步数越高）。
//
// 实测分解（block=2，512 token）：前向 35ms/次、回滚 1.2ms、CPU logit 12ms/步。
//
// 两种模式：
//   clover-bd -m ... -p "..."     单次生成
//   clover-bd -m ... --serve      常驻，从 stdin 读 prompt，往 stdout 写一行 JSON
#include "llama.h"
#if __has_include(<ggml-backend.h>)
#include <ggml-backend.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// ── 全局开关与计时（必须放在 include 之后：用到 std::vector）
static double g_rest_ms    = 0.0;   // 状态回滚累计
static double g_logit_ms   = 0.0;   // CPU 侧 logit 处理累计
static double g_refresh_ms = 0.0;
static double g_submit_ms  = 0.0;   // llama_decode 的 CPU 提交耗时
static double g_gpuwait_ms = 0.0;   // 同步时剩余等待（GPU 实际执行）
static double g_ref_submit_ms = 0.0;  // refresh 的 llama_decode 提交耗时
static double g_ref_wait_ms   = 0.0;   // 每块定稿后的重编 + 快照
static long   g_rest_n     = 0;
static int    g_ovr_experts = 0;    // --experts 覆盖专家数，0 = 不覆盖
static int    g_logit_k    = 0;     // --logit-k 只给前 K 个 pending 位置算 logits（测过：8→1 只省 5ms）
// 以下三个是实验开关，实测无效（详见 docs/BD-STAGE4.md），保留以便复现：
static int    g_adaptive   = 0;
static int    g_rep_guard  = 0;
static float  g_top_p = 1.0f;    // --top-p P：核采样（1.0 = 不限制）
static bool   g_cur_causal = true;   // 当前上下文的注意力是否因果
static int    g_accept_exact = 1;  // 1=严格匹配(默认) 0=阈值规则 p>=min(ratio, delta*e^-H)
static float  g_accept_ratio = 1.0f;
static float  g_accept_delta = 0.6f;
static int    g_stream = 0;      // --stream：每块定稿后立刻把新 token 输出成一行 JSON
static int    g_stream_steps = 0; // --stream-steps：块内每步去噪都吐一行（给可视化用）
static int    g_blk_idx = 0;      // 当前块序号（只给 --stream-steps 用）
static int    g_step_seq = 0;     // 全局步骤序号
static int    g_preview = 0;      // --preview：非因果注意力（启用预览路径的块内双向）
static int    g_force_causal = 0;  // --causal：强制因果注意力（关闭预览路径的块内双向）
static int    g_rep_throttle = 0;  // --rep-throttle：检测到重复就本步只提交 1 个
static int    g_pipeline = 0;   // --pipeline：把上一块的真实 token 一起解码，省掉 refresh
static int    g_refresh_every = 1;  // --refresh-every N：每 N 块才刷新一次（摊薄刷新成本）
static int    g_no_refresh = 0;  // --no-refresh：定稿后不重编（KV 里留 mask 的痕迹，实验用）
static int    g_early_stop = 0;  // --early-stop N：argmax 连续 N 步不变就停止去噪（FLUNG 的做法）
static float  g_rep_pen = 0.9f;  // --rep-pen P：近期出现过的 token 的 logit 惩罚
static float  g_temp = 0.0f;    // --temp T：0 = argmax（贪心），>0 = 按温度采样
static unsigned g_rng = 12345u;  // 采样用随机数
static int    g_steps_pb = 0;   // --steps N：每块固定 N 步（0 = 用阈值）
static int    g_rs_seq_override = -1;  // --rs-seq N 覆盖 n_rs_seq（-1 = 用 block+1）
static int    g_logits_all = 1;     // 1 = 始终给所有位置算 logits（out_ids 恒定 -> CUDA Graph 可复用）     // --rep-guard K 检测尾部周期重复，回滚重试
static int    g_commit_at  = -1;
static float  g_floor_conf = 0.f;   // --floor 单点置信度下限（测过：到 0.45 都拦不住重复）
static std::vector<int> g_blk_steps;  // 每块实际用了多少步
static int    g_blk_capped = 0;       // 用满上限且仍有未定稿位置的块数

static const int   MASK_ID   = 151669;
static const int   BLOCK     = 2;   // 2 token/块：联合歧义小，一步即可定稿（19 tok/s）
static const float THRESHOLD = 0.95f;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o;
}

struct Engine {
    llama_model       * model = nullptr;
    llama_context     * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    llama_batch         batch {};
    int   n_vocab = 0;
    int   block = BLOCK;
    int   max_steps = BLOCK;
    float joint   = 0.30f;   // SetCommit: 提交集合的联合置信度下限
    int   n_ctx = 4096;
    bool  replay = true;         // 默认整段重放：快照路径在本模型上不可靠（见 README）
    bool  ondevice = true;       // 快照留显存：62.8MB 不必过 PCIe，回滚 18.9 -> 1.2 ms
    bool  s2d2 = false;          // 自推测：块去噪当 drafter，AR 校验当 verifier
    int   draft_steps = 6;       // drafter 步数上限
    std::vector<uint8_t> snap;   // 块之前的干净状态快照
};

static bool init(Engine & E, const std::string & path, int ngl, int n_ctx, int block,
                 int max_steps, bool replay) {
#if defined(GGML_BACKEND_DL) || __has_include(<ggml-backend.h>)
    // 新版 llama.cpp（含官方预编译包）的后端是运行时加载的插件：
    // 不调这个的话 llama_model_load_from_file 会报 "no backends are loaded"。
    // 从源码静态链接的构建里这个函数是空操作，不影响。
    ggml_backend_load_all();
#endif
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    static llama_model_kv_override kvo[2];
    if (g_ovr_experts > 0) {
        memset(&kvo, 0, sizeof(kvo));
        snprintf(kvo[0].key, sizeof(kvo[0].key), "clover_moe.expert_used_count");
        kvo[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo[0].val_i64 = g_ovr_experts;
        snprintf(kvo[1].key, sizeof(kvo[1].key), "llama.expert_used_count");
        kvo[1].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo[1].val_i64 = g_ovr_experts;
        mp.kv_overrides = kvo;
    }
    E.model = llama_model_load_from_file(path.c_str(), mp);
    if (!E.model) return false;
    E.vocab = llama_model_get_vocab(E.model);

    auto cp = llama_context_default_params();
    cp.n_ctx    = n_ctx;
    cp.n_batch  = n_ctx;
    // n_ubatch=block 会让程序静默失败（实测 block=2 时无任何输出），保持 256 下限
    cp.n_ubatch = std::max(block, 256);
    cp.no_perf  = true;
    // n_rs_seq 必须覆盖块内并发位置；设成 1 会让 state save/restore 失败并降级到 replay（实测 13 -> 2.6 tok/s）
    // n_rs_seq 非零时，delta-net 每层要做 (n_rs_seq+1) 次 cpy 搬移 conv 历史窗口
    // （src/models/delta-net-base.cpp:493 的循环）。block=2 时是 4 次/层 × 40 层 = 160 次/步。
    // 我们的回滚用自己的 snapshot（llama_state_seq_get_data），理论上不需要它 —— 用 --rs-seq 0 验证。
    cp.n_rs_seq = (uint32_t) (g_rs_seq_override >= 0 ? g_rs_seq_override : block + 1);
    // 关键：llama_context 默认 causal_attn = (attention_type == CAUSAL)。
    // Clover 的预览路径要求「前缀因果 + 块内双向」，必须显式设为 NON_CAUSAL，
    // 否则块内 token 互相看不见 -> 大块必然退化。
    E.ctx = llama_init_from_model(E.model, cp);
    // --causal：强制因果注意力。用于验证「块内双向（预览路径）」到底有没有起作用。
    if (g_force_causal) {
        llama_set_causal_attn(E.ctx, true);
        fprintf(stderr, "[bd] forced causal attention\n");
    }
    if (!E.ctx) return false;

    E.mem       = llama_get_memory(E.ctx);
    E.batch     = llama_batch_init(std::max(n_ctx, block), 0, 1);
    E.n_vocab   = llama_vocab_n_tokens(E.vocab);
    E.block     = block;
    E.max_steps = std::min(max_steps, block);
    E.n_ctx     = n_ctx;
    E.replay    = replay;
    return true;
}

// 把 seq（前缀，可选）+ blk（当前块）喂进去；logits 只为块的 pending 位置打开
static bool decode_block(Engine & E, const std::vector<llama_token> & seq,
                         const std::vector<llama_token> & blk,
                         const std::vector<char> & want_logits, bool with_prefix,
                         int prepend = 0, int causal = -1) {
    // prepend > 0：只把前缀最后 prepend 个 token 一起解码（流水线模式），
    // 它们会重写自己位置的 KV —— 顺便修好上一块留下的 mask 痕迹。
    const int base = with_prefix ? (int) seq.size() : prepend;
    E.batch.n_tokens = base + (int) blk.size();

    if (with_prefix) {
        for (int i = 0; i < (int) seq.size(); ++i) {
            E.batch.token[i]     = seq[i];
            E.batch.pos[i]       = i;
            E.batch.n_seq_id[i]  = 1;
            E.batch.seq_id[i][0] = 0;
            E.batch.logits[i]    = false;
        }
    }
    if (!with_prefix && prepend > 0) {
        const int start = (int) seq.size() - prepend;
        for (int i = 0; i < prepend; ++i) {
            E.batch.token[i]     = seq[start + i];
            E.batch.pos[i]       = start + i;
            E.batch.n_seq_id[i]  = 1;
            E.batch.seq_id[i][0] = 0;
            E.batch.logits[i]    = false;
        }
    }
    for (int i = 0; i < (int) blk.size(); ++i) {
        const int idx = base + i;
        E.batch.token[idx]     = blk[i];
        E.batch.pos[idx]       = (int) seq.size() + i;
        E.batch.n_seq_id[idx]  = 1;
        E.batch.seq_id[idx][0] = 0;
        // g_logits_all: 恒定请求所有位置的 logits —— out_ids 不再随 pending 变化，
        // CUDA Graph 才能复用（否则每步重捕获 37k 节点的图，约 35ms）。
        E.batch.logits[idx]    = (g_logits_all || want_logits[i]) ? true : false;
    }
    // 预览路径：块内双向；前缀/刷新/校验：因果。切换会重建图，但形状本来就在变。
    if (causal >= 0 && (bool) causal != g_cur_causal) {
        llama_set_causal_attn(E.ctx, (bool) causal);
        g_cur_causal = (bool) causal;
    }
    const double _s0 = now_ms();
    const bool okk = llama_decode(E.ctx, E.batch) == 0;
    const double _s1 = now_ms();
    llama_synchronize(E.ctx);            // 分离「CPU 提交」与「GPU 执行」
    const double _s2 = now_ms();
    g_submit_ms  += _s1 - _s0;
    g_gpuwait_ms += _s2 - _s1;
    return okk;
}

static bool snapshot(Engine & E) {
    // PARTIAL_ONLY: 只存递推(GDN)状态，不拷 KV —— KV 由 seq_rm 处理
    const uint32_t flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY |
                           (E.ondevice ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0);
    size_t need = llama_state_seq_get_size_ext(E.ctx, 0, flags);
    if (need == 0) return false;
    E.snap.resize(need);
    return llama_state_seq_get_data_ext(E.ctx, E.snap.data(), E.snap.size(), 0, flags) > 0;
}

static bool restore(Engine & E) {
    if (E.snap.empty()) return false;
    const uint32_t flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY |
                           (E.ondevice ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0);
    double _t = now_ms();
    size_t _r = llama_state_seq_set_data_ext(E.ctx, E.snap.data(), E.snap.size(), 0, flags);
    g_rest_ms += now_ms() - _t; ++g_rest_n;   // TIMING
    return _r > 0;
}

// 检测尾部是否有短周期重复：取最后 n 个 token，试周期 1..4，
// 若某个周期连续重复 >= 3 次，返回该周期；否则返回 0。
// 注意：不能用「置信度」判断重复 —— 重复是自我强化的，模型对它是高置信度的。
// 检测 seq 尾部是否出现「短周期重复」。
// window = 回看多少个 token；max_period = 检查的最大周期。
// 要求窗口内至少有 3 个完整周期才算重复。
//
// 修过的 bug：原实现把调用方的「开关值」当成 window 传进来（--rep-guard 1 → n=1），
// 而函数开头 `if (n < 4) return 0` 让它直接返回 —— 所以 --rep-guard 从来没生效过。
// 现在 window 由调用方按固定公式算，与开关值解耦。
static int tail_period(const std::vector<llama_token> & seq, int window, int max_period) {
    const int len = (int) seq.size();
    const int n = window < 12 ? 12 : window;
    if (len < n) return 0;
    const int base = len - n;
    for (int p = 1; p <= max_period; ++p) {
        if (n < p * 3) continue;
        bool ok = true;
        for (int i = base + p * 3; i < len && ok; ++i) {
            if (seq[i] != seq[i - p]) ok = false;
        }
        if (ok) return p;
    }
    return 0;
}

static bool generate(Engine & E, const std::string & prompt, int n_predict,
                     std::string & out_text, int & n_tokens, int & n_steps, double & secs,
                     int & n_blocks) {
    llama_memory_clear(E.mem, true);
    E.snap.clear();

    std::string text = prompt;
    const char * tmpl = llama_model_chat_template(E.model, nullptr);
    if (tmpl) {
        llama_chat_message msg = { "user", prompt.c_str() };
        std::vector<char> buf(prompt.size() * 2 + 512);
        int need = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
        if (need > 0 && need <= (int) buf.size()) text.assign(buf.data(), need);
    }

    std::vector<llama_token> toks(text.size() + 64);
    int n_tok = llama_tokenize(E.vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), false, true);
    if (n_tok < 0) {
        toks.resize(-n_tok);
        n_tok = llama_tokenize(E.vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), false, true);
    }
    if (n_tok <= 0) return false;
    toks.resize(n_tok);
    if (n_tok + E.block >= E.n_ctx) return false;

    // ---- prefill ----
    E.batch.n_tokens = n_tok;
    for (int i = 0; i < n_tok; ++i) {
        E.batch.token[i]     = toks[i];
        E.batch.pos[i]       = i;
        E.batch.n_seq_id[i]  = 1;
        E.batch.seq_id[i][0] = 0;
        E.batch.logits[i]    = false;
    }
    if (llama_decode(E.ctx, E.batch) != 0) return false;

    std::vector<llama_token> seq = toks;
    std::vector<llama_token> out;
    std::vector<int16_t> hist(E.n_vocab, 0);
    std::vector<float>   adj_buf;
    std::vector<llama_token> pos_stub;   // 仅用于给 decode_block 提供基准位置   // 直索引，避免每词一次哈希查找
    int total_steps = 0, blocks = 0;
    bool use_snap = !E.replay && snapshot(E);
    bool state_clean = use_snap;   // true = 当前状态正好是干净的前缀
    double t_rest = 0, t_fwd = 0;   // TIMING

    // 预填充也走 decode_block，它的耗时不属于任何 step —— 进循环前清零
    g_submit_ms = 0; g_gpuwait_ms = 0; g_ref_submit_ms = 0; g_ref_wait_ms = 0;
    double t0 = now_ms();

    // FastLLM 的 bonus 机制：上一轮被拒位置的采样结果，作为下一块的第 0 位。
    // 这样块内第一个位置是【真实 token】而不是 mask —— 后面的 mask 能看到真实上下文，
    // 而不是互相看 mask。这是它和我们最大的结构性差异。
    llama_token bonus_tok = -1;

    int cap_boost = 1;      // 重试时加倍步数
    bool retried  = false;  // 本块是否已经重试过
    while ((int) out.size() < n_predict && (int) seq.size() + E.block <= E.n_ctx) {
        const size_t block_start = seq.size();
        const size_t out_before  = out.size();
        if (g_stream_steps) ++g_blk_idx;
        std::vector<llama_token> blk(E.block, MASK_ID);
        std::vector<char> pending(E.block, 1);
        int left = E.block, steps = 0;
        // early-stop：argmax 连续 N 步不变就认定收敛，把剩余位置一起定稿（FLUNG-8B 的做法）
        std::vector<llama_token> prev_pred(E.block, MASK_ID);
        int stable = 0;
        // 第 0 位放上一轮的 bonus（真实 token），不参与预测
        if (bonus_tok >= 0) {
            blk[0] = bonus_tok;
            pending[0] = 0;
            --left;
        }
        std::vector<llama_token> pred(E.block, MASK_ID);

        const int step_cap = (E.s2d2 ? E.draft_steps : E.max_steps) * cap_boost;

        // ── 1) drafter：块并行去噪（S2D2 下故意跑得激进、步数封顶）
        const int cap_soft = step_cap;
        const int cap_hard = g_adaptive > 0 ? step_cap * g_adaptive : step_cap;
        const int cap_hard_eff = cap_hard;
        bool filled_final = false;
        while (left > 0 && steps < (steps < cap_soft ? cap_soft : cap_hard)) {
            bool ok = false;
            bool with_prefix = true;
            // 流水线：把上一块的 block 个 token 一起解码，省掉 refresh
            const int pp = g_pipeline ? std::min<int>(E.block, (int) seq.size()) : 0;
            // ── 保守版跨块流水：最后一步用上一步的预测填满，解码一次同时完成
            //    「定稿」和「状态刷新」，省掉每块一次的 refresh 前向。
            // 默认关闭：只有显式 --commit-at N 才启用（对 block=2 会丢掉最后一步的 logits）
            const int commit_at = g_commit_at > 0 ? g_commit_at : 999;
            if (steps + 1 >= commit_at && left > 0) {
                int filled = 0;
                for (int i = 0; i < E.block; ++i) {
                    if (pending[i] && pred[i] != MASK_ID) {
                        blk[i] = pred[i]; pending[i] = 0; --left; ++filled;
                    }
                }
                if (left == 0 && filled > 0) filled_final = true;
            }
            // 测量用：只给前 g_logit_k 个 pending 位置算 logits（g_logit_k=0 表示全部）
            std::vector<char> want = pending;
            if (g_logit_k > 0) {
                int cnt = 0;
                for (int i = 0; i < E.block; ++i) {
                    if (!pending[i]) continue;
                    if (cnt++ >= g_logit_k) want[i] = 0;
                }
            }
            if (g_pipeline || (use_snap && state_clean)) {
                // 上一块 refresh 之后状态已经是干净的前缀，直接解码，省一次回滚
                with_prefix = false;
                double _t = now_ms();
                ok = decode_block(E, seq, blk, want, false, g_pipeline ? pp : 0, g_preview ? 0 : 1);
                t_fwd += now_ms() - _t;
            } else if (use_snap) {
                with_prefix = false;
                double _t = now_ms();
                // 只丢掉块窗口的 KV（前缀保持不动），再恢复递推状态
                if (!llama_memory_seq_rm(E.mem, 0, (llama_pos) seq.size(), -1)) {
                    // 丢不掉块窗口就别用快照路径，退回全量重编
                    use_snap = false; with_prefix = true;
                } else {
                    ok = restore(E);
                }
                t_rest += now_ms() - _t;   // TIMING
                if (ok && !with_prefix) {
                    _t = now_ms();
                    ok = decode_block(E, seq, blk, want, false, g_pipeline ? pp : 0, g_preview ? 0 : 1);
                    t_fwd += now_ms() - _t;   // TIMING
                }
                if (!ok) { use_snap = false; with_prefix = true; }
            }
            if (with_prefix) {
                llama_memory_clear(E.mem, true);
                double _t = now_ms();
                ok = decode_block(E, seq, blk, want, true, 0, 1);
                t_fwd += now_ms() - _t;   // TIMING
                if (!ok) { fprintf(stderr, "[bd] decode failed\n"); return false; }
            }
            state_clean = false;   // 块窗口已写进 KV
            if (filled_final) { ++steps; ++total_steps; break; }   // 填满即定稿，无需 logits
            const int logits_base = with_prefix ? (int) seq.size() : (g_pipeline ? pp : 0);
            ++steps; ++total_steps;

            double _tl = now_ms();
            std::vector<float> conf(E.block, 0.f);
            for (int i = 0; i < E.block; ++i) {
                if (!pending[i]) continue;
                const float * lg = llama_get_logits_ith(E.ctx, logits_base + i);
                if (!lg) continue;
                // 一次扫描把「惩罚后的 logits」写进缓冲并取最大值；
                // 第二次只在缓冲上求和（无哈希查找、无函数调用）
                if ((int) adj_buf.size() < E.n_vocab) adj_buf.resize(E.n_vocab);
                int best = -1; float bv = -INFINITY;
                for (int v = 0; v < E.n_vocab; ++v) {
                    if (v == MASK_ID) continue;
                    float x = lg[v];
                    if (hist[v] > 0) {
                        x -= g_rep_pen;
                        x = x > 0 ? x / 1.05f : x * 1.05f;
                    }
                    adj_buf[v] = x;
                    if (x > bv) { bv = x; best = v; }
                }
                // exp(x-max) < 2e-9 的项对 float 求和毫无影响，直接跳过。
                // 实测只有几十~几百项需要真正算 exp，其余一次比较就够。
                const float cut = bv - 20.0f;
                double sum = 0.0;
                for (int v = 0; v < E.n_vocab; ++v) {
                    if (v == MASK_ID) continue;
                    const float d = adj_buf[v];
                    if (d < cut) continue;
                    sum += (double) expf(d - bv);
                }
                if (g_temp > 0.f) {
                    // 温度采样：贪心会在扩散解码里陷入重复循环（forty forty forty），
                    // 采样能打散它。官方 diffusion 参数里也有 alg_temp / gumbel noise。
                    double s2 = 0.0;
                    for (int v = 0; v < E.n_vocab; ++v) {
                        if (v == MASK_ID) continue;
                        const float d = adj_buf[v];
                        if (d < cut) continue;
                        s2 += (double) expf((d - bv) / g_temp);
                    }
                    // top-p（核采样）：先算阈值，把累积概率超过 p 的尾巴切掉。
                    // FLUNG-8B 的默认采样是 temp 0.3 + top-p 0.9。
                    float pcut = -INFINITY;
                    if (g_top_p < 1.0f && s2 > 0.0) {
                        double acc2 = 0.0;
                        for (int v = 0; v < E.n_vocab; ++v) {
                            if (v == MASK_ID) continue;
                            const float d = adj_buf[v];
                            if (d < cut) continue;
                            acc2 += (double) expf((d - bv) / g_temp) / s2;
                            if (acc2 >= (double) g_top_p) { pcut = d; break; }
                        }
                    }
                    g_rng = g_rng * 1664525u + 1013904223u;
                    const double r = (g_rng >> 8) / 16777216.0 * s2;
                    double acc = 0.0; int pick = best;
                    for (int v = 0; v < E.n_vocab; ++v) {
                        if (v == MASK_ID) continue;
                        const float d = adj_buf[v];
                        if (d < cut || d < pcut) continue;
                        acc += (double) expf((d - bv) / g_temp);
                        if (acc >= r) { pick = v; break; }
                    }
                    pred[i] = pick;
                    conf[i] = s2 > 0 ? (float) (expf((adj_buf[pick] - bv) / g_temp) / s2) : 0.f;
                } else {
                    pred[i] = best;
                    conf[i] = sum > 0 ? (float) (1.0 / sum) : 0.f;
                }
            }
            g_logit_ms += now_ms() - _tl;

            // ── 重复节流：尾部出现连续重复就本步只提交 1 个
            // 根因：重复的 token 置信度极高（p>0.99），阈值拦不住，一步提交十几个 -> 雪崩。
            // 这里不是回滚（--rep-guard 那样），只是降速，让后续步有机会纠正。
            int max_commit = E.block;
            if (g_rep_throttle && seq.size() >= 6) {
                const int n = (int) seq.size();
                // 周期 1（aa）或周期 2（abab）连续出现 -> 判定重复
                const bool p1 = seq[n-1] == seq[n-2] && seq[n-2] == seq[n-3];
                const bool p2 = seq[n-1] == seq[n-3] && seq[n-2] == seq[n-4] &&
                                seq[n-3] == seq[n-5] && seq[n-4] == seq[n-6];
                if (p1 || p2) max_commit = 1;
            }

            // ── early stop（FLUNG-8B）：argmax 连续 N 步不变 -> 认为已收敛
            if (g_early_stop > 0) {
                bool same = true;
                for (int i = 0; i < E.block; ++i) {
                    if (pending[i] && pred[i] != prev_pred[i]) { same = false; break; }
                }
                for (int i = 0; i < E.block; ++i) prev_pred[i] = pred[i];
                stable = same ? stable + 1 : 0;
                if (stable >= g_early_stop) {
                    for (int i = 0; i < E.block; ++i) {
                        if (pending[i] && pred[i] != MASK_ID) {
                            blk[i] = pred[i]; pending[i] = 0; --left;
                        }
                    }
                    if (left == 0) break;   // 走正常收尾（refresh 仍会执行）
                }
            }

            // SetCommit：不按单点阈值提交，而是按置信度降序，
            // 取「累积联合置信度 >= joint」的最长前缀一起提交。
            // 逐点看都可靠但联合矛盾的情况，会被联合乘积挡住。
            std::vector<int> ord;
            for (int i = 0; i < E.block; ++i) if (pending[i]) ord.push_back(i);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return conf[a] > conf[b]; });
            int moved = 0; double cum = 1.0;
            if (g_steps_pb > 0) {
                // 官方 LLaDA 调度：每步固定提交 k = ceil(剩余 / 剩余步数) 个，
                // 不看阈值。get_num_transfer_tokens() 的等价形式。
                // 这样 mask 数量均匀下降，模型始终面对「合理的 mask 密度」。
                const int rem_steps = std::max(1, g_steps_pb - (steps - 1));
                const int k = std::max(1, (left + rem_steps - 1) / rem_steps);
                for (int idx : ord) {
                    if (moved >= k) break;
                    blk[idx] = pred[idx]; pending[idx] = 0; --left; ++moved;
                    if (moved >= max_commit) break;
                }
            } else {
                for (int idx : ord) {
                    // 单点保护：置信度太低的位置不提交，留到下一步细化。
                    // ord 按置信度降序，所以一旦低于下限就可以整体停止。
                    if (g_floor_conf > 0.f && conf[idx] < g_floor_conf) break;
                    double c = std::max(1e-6, (double) conf[idx]);
                    if (moved > 0 && cum * c < (double) E.joint) break;
                    cum *= c;
                    blk[idx] = pred[idx]; pending[idx] = 0; --left; ++moved;
                }
            }
            if (moved == 0 && !ord.empty()) {
                int i0 = ord[0];
                blk[i0] = pred[i0]; pending[i0] = 0; --left; moved = 1;
            }

            // --stream-steps：把这一步的块状态吐出去（前端画「块内收敛」）
            if (g_stream_steps) {
                const llama_vocab * v = llama_model_get_vocab(E.model);
                printf("{\"t\":\"step\",\"i\":%d,\"blk\":%d,\"cands\":[",
                       ++g_step_seq, g_blk_idx);
                bool first = true;
                for (int i = 0; i < E.block; ++i) {
                    char pb[64] = {0};
                    int pl = 0;
                    const char * st = "pending";
                    if (!pending[i]) {
                        pl = llama_token_to_piece(v, blk[i], pb, sizeof(pb), 0, false);
                        st = "accept";
                    }
                    // JSON 转义
                    std::string esc;
                    for (int k = 0; k < pl; ++k) {
                        unsigned char c = (unsigned char) pb[k];
                        if (c == '"' || c == '\\') { esc += '\\'; esc += (char) c; }
                        else if (c == '\n') esc += "\\n";
                        else if (c == '\r') esc += "\\r";
                        else if (c == '\t') esc += "\\t";
                        else if (c < 0x20) esc += ' ';
                        else esc += (char) c;
                    }
                    printf("%s{\"x\":\"%s\",\"state\":\"%s\"}", first ? "" : ",",
                           esc.c_str(), st);
                    first = false;
                }
                printf("]}\n");
                fflush(stdout);
            }

            if (moved == 0) break;
        }

        g_blk_steps.push_back(steps);
        if (left > 0) ++g_blk_capped;
        // 步数封顶后仍未定稿的位置，用最后一步的 argmax 填上（交给 verifier 裁决）
        for (int i = 0; i < E.block; ++i) {
            if (pending[i] && pred[i] != MASK_ID) blk[i] = pred[i];
        }

        // ── 2) verifier：一次前向做自回归校验（S2D2 的关键）
        int accept = E.block;
        if (E.s2d2) {
            std::vector<char> all_logits(E.block, 1);
            // 验证器不要 clear + 全量重编前缀（O(n)，比草稿还贵）。
            // 和步进循环一样：丢掉块窗口的 KV + 恢复递推状态，只编这 block 个 token。
            if (use_snap) {
                if (!llama_memory_seq_rm(E.mem, 0, (llama_pos) seq.size(), -1) || !restore(E) ||
                    !decode_block(E, seq, blk, all_logits, false, 0, 1)) {
                    fprintf(stderr, "[bd] verify decode failed\n");
                    return false;
                }
            } else {
                llama_memory_clear(E.mem, true);
                if (!decode_block(E, seq, blk, all_logits, true, 0, 1)) {
                    fprintf(stderr, "[bd] verify decode failed\n");
                    return false;
                }
            }
            ++total_steps;
            // 关键：logits 在 batch 里的下标取决于是否带前缀。
            // 快照路径 with_prefix=false -> 块从 batch 索引 0 开始；
            // 全量路径 with_prefix=true  -> 块从 seq.size() 开始。
            // 早先这里固定用 seq.size()+i，快照路径下越界拿到 NULL，
            // 被 `if (!lg) continue` 静默跳过 -> accept 永远是 E.block（验证器形同虚设）。
            // 因果路径下是「下一 token 预测」：位置 i 的 logits 预测 token i+1。
            // （之前写成 blk[i] vs logits[i] —— 自己预测自己，永远不匹配，
            //   accept 恒为 1，输出几个词就停。）
            const int vbase = use_snap ? 0 : (int) seq.size();
            for (int i = 0; i + 1 < E.block; ++i) {
                const float * lg = llama_get_logits_ith(E.ctx, vbase + i);
                if (!lg) continue;
                int best = -1; float bv = -INFINITY;
                for (int v = 0; v < E.n_vocab; ++v) {
                    if (v == MASK_ID) continue;
                    float x = lg[v];
                    if (hist[v] > 0) {
                        x -= g_rep_pen;
                        x = x > 0 ? x / 1.05f : x * 1.05f;
                    }
                    if (x > bv) { bv = x; best = v; }
                }
                // 判定：exact 要求完全一致；阈值规则是 FastLLM 的默认
                //   p(draft) >= min(accept_ratio, accept_delta * exp(-entropy))
                // 低熵（高置信）时更宽松，高熵时更严格。
                bool ok = (best == blk[i + 1]);
                if (!ok && !g_accept_exact && blk[i + 1] != MASK_ID) {
                    double sum = 0.0;
                    for (int v = 0; v < E.n_vocab; ++v) {
                        if (v == MASK_ID) continue;
                        float x = lg[v];
                        if (hist[v] > 0) {
                            x -= g_rep_pen;
                            x = x > 0 ? x / 1.05f : x * 1.05f;
                        }
                        sum += exp((double) (x - bv));
                    }
                    if (sum > 0.0) {
                        float xd = lg[blk[i + 1]];
                        if (hist[blk[i + 1]] > 0) {
                            xd -= g_rep_pen;
                            xd = xd > 0 ? xd / 1.05f : xd * 1.05f;
                        }
                        const double pd = exp((double) (xd - bv)) / sum;
                        // 熵（用同一遍 softmax 的分布）
                        double H = 0.0;
                        for (int v = 0; v < E.n_vocab; ++v) {
                            if (v == MASK_ID) continue;
                            float x = lg[v];
                            if (hist[v] > 0) {
                                x -= g_rep_pen;
                                x = x > 0 ? x / 1.05f : x * 1.05f;
                            }
                            const double pv = exp((double) (x - bv)) / sum;
                            if (pv > 1e-12) H -= pv * log(pv);
                        }
                        const double thr = std::min((double) g_accept_ratio,
                                                    (double) g_accept_delta * exp(-H));
                        ok = pd >= thr;
                    }
                }
                if (getenv("BD_VERIFY_DEBUG")) {
                    fprintf(stderr, "[v] pos=%d draft=%d best=%d %s\n", i, blk[i + 1], best,
                            ok ? "accept" : "reject");
                }
                if (!ok) {                     // 第一个不被接受的位置：用校验器的结果覆盖并截断
                    blk[i + 1] = best;
                    accept = i + 1;
                    break;
                }
            }
        }

        // ── 3) 收下被接受的 token
        const size_t out_n0 = out.size();
        bool eog = false;
        for (int i = 0; i < accept && (int) out.size() < n_predict; ++i) {
            if (llama_vocab_is_eog(E.vocab, blk[i])) { eog = true; break; }
            out.push_back(blk[i]);
            if (blk[i] < (int) hist.size()) hist[blk[i]]++;
            seq.push_back(blk[i]);
        }
        // --stream：本块刚定稿的 token 立刻吐出去（一行 JSON），让前端能边生成边显示。
        // 这是「感知流畅度」的关键：块扩散一次产 2~3 个 token，成批到达；
        // 前端拿到后按固定速率平滑输出，就不会有一卡一卡的感觉。
        if (g_stream && out.size() > out_n0) {
            std::string piece;
            char pb[256];
            for (size_t k = out_n0; k < out.size(); ++k) {
                int n = llama_token_to_piece(E.vocab, out[k], pb, sizeof pb, 0, true);
                if (n > 0) piece.append(pb, n);
            }
            if (!piece.empty()) {
                std::string js = "{\"t\":\"" + json_escape(piece) + "\"}\n";
                fwrite(js.data(), 1, js.size(), stdout);
                fflush(stdout);
            }
        }
        // 新的 bonus：第一个未被接受位置的预测。被拒位置不浪费，
        // 下一块直接用它当第 0 位（FastLLM 的做法）。
        bonus_tok = -1;
        if (!eog && accept < E.block && pred[accept] != MASK_ID) {
            bonus_tok = pred[accept];
        }

        if (eog) break;

        // 定稿后：丢掉块窗口的 KV、恢复递推状态、只重编刚提交的那几个 token。
        // 不做这一步的话，下一块的 restore 会退回旧状态，位置跳变 ->
        // "the tokens of sequence 0 in the input batch have inconsistent sequence positions"
        // 注意：不能 llama_memory_clear 之后全量重编 —— 那是 O(n)，块越小越亏。
        // 每 N 块才刷新：把刷新的固定成本摊到 N 个块上。
        // 代价：中间块的状态带 mask 痕迹（只累积 N-1 块）。
        // 诊断：GDN 递推状态的范数。若单调衰减到接近 0，说明「记忆」在流失。
        if (getenv("BD_STATE_DEBUG") && !E.snap.empty()) {
            // 跳过序列化头部（magic + n_tokens + 各张量尺寸），否则量到的是头部字段
            const size_t hdr = 64;
            const float * sp = reinterpret_cast<const float *>(E.snap.data() + hdr);
            const size_t nf = (E.snap.size() - hdr) / sizeof(float);
            double acc = 0.0, mx = 0.0;
            for (size_t k = 0; k < nf; ++k) {
                const double v = sp[k];
                acc += v * v;
                if (std::fabs(v) > mx) mx = std::fabs(v);
            }
            fprintf(stderr, "[st] block=%d tokens=%zu bytes=%zu L2=%.4g max=%.4g\n",
                    blocks, seq.size(), E.snap.size(), std::sqrt(acc), mx);
        }

        const bool do_refresh = (g_refresh_every <= 1) || (blocks % g_refresh_every == 0);
        if (!do_refresh) {
            // 不刷新，但保持「状态可用」——下一块直接从当前状态继续解码
            state_clean = true;
        } else if (g_pipeline) {
            // 流水线模式：块内 mask 的 KV 会在下一块解码时被真实 token 覆盖，
            // 所以这里不做 refresh。递推状态继续前进（会带一点 mask 的痕迹）。
            state_clean = false;
        } else if (g_no_refresh) {
            // 实验：跳过重编。块内 mask 位置的 KV 保持不动，
            // 下一块直接在其后继续 —— 如果质量能守住，就是 1 前向/块。
            state_clean = false;
        } else if (use_snap && filled_final) {
            // 最后一步解码用的就是定稿 token，KV/递推状态已经正确 —— 只更新快照，不重编。
            // 注意：快照必须刷新，否则下一步 restore 会退回上一块的状态（位置错乱）。
            if (!snapshot(E)) use_snap = false;
            else state_clean = true;
        } else if (use_snap) {
            const double _tr = now_ms();
            // 只重编本块定稿的 n_new 个 token（O(block)），前缀 KV 原样保留。
            // 早先版本用 accept（=E.block）当下标，eog 提前退出时会算错 -> 输出退化。
            const size_t n_new = seq.size() - block_start;
            std::vector<llama_token> committed(seq.begin() + block_start, seq.end());
            std::vector<char>        none_log(n_new, 0);
            // 只丢块窗口的 KV。失败必须降级，否则会在旧位置上重复写。
            const bool rm_ok = llama_memory_seq_rm(E.mem, 0, (llama_pos) block_start, -1);
            // 前缀内容用不到（with_prefix=false 时只需 seq.size() 当基准位置），
            // 用 stub 避免每块复制整个前缀。
            pos_stub.resize(block_start);
            // refresh 也走 decode_block，它的 submit 要单独统计（否则会混进 step 的账）
            const double _ps = g_submit_ms, _pw = g_gpuwait_ms;
            const bool _rok = rm_ok && restore(E) &&
                (n_new == 0 || decode_block(E, pos_stub, committed, none_log, false, 0, 1));
            g_ref_submit_ms += g_submit_ms - _ps;  g_submit_ms  = _ps;
            g_ref_wait_ms   += g_gpuwait_ms - _pw; g_gpuwait_ms = _pw;
            if (_rok && snapshot(E)) {
                state_clean = true;
            } else {
                use_snap = false;
                fprintf(stderr, "[bd] snapshot refresh failed (rm=%d), falling back to replay\n",
                        (int) rm_ok);
            }
            g_refresh_ms += now_ms() - _tr;
        }
        ++blocks;

        // ── 重复守卫：尾部出现短周期重复就回滚这一块，加倍步数重做。
        // 只重试一次；重试成功则复位。代价只在退化时发生。
        if (g_rep_guard > 0 && !retried &&
            tail_period(seq, 16 * g_rep_guard, 6) > 0) {
            fprintf(stderr, "[bd] repetition detected at block %d, retrying with %dx steps\n",
                    blocks, cap_boost * 2);
            out.resize(out_before);
            seq.resize(block_start);
            llama_memory_seq_rm(E.mem, 0, (llama_pos) block_start, -1);
            if (restore(E)) {
                retried   = true;
                cap_boost = 2;
                --blocks;
                continue;
            }
        }
        retried   = false;
        cap_boost = 1;

        // 位置断言：KV 里的最大位置必须等于已提交 token 数 - 1。
        // 这类不一致不会崩，只会让后续 decode 变慢/变乱（踩过一次：漏 snapshot -> 2.99 tok/s）。
        {
            const llama_pos pmax = llama_memory_seq_pos_max(E.mem, 0);
            const llama_pos want = (llama_pos) seq.size() - 1;
            if (pmax != want) {
                fprintf(stderr, "[bd] WARN: pos_max=%d but expected %d "
                        "(kv/state drift; output may degrade)\n", (int) pmax, (int) want);
            }
        }

        if (accept <= 0) break;            // 防御：一个都没接受
    }

    {
        const double nst = std::max(1, total_steps);
        const double gen = std::max(1.0, now_ms() - t0);
        fprintf(stderr, "[bd] breakdown per step: fwd %.1f | cpu-logit %.1f | restore %.1f | refresh %.1f ms\n",
                t_fwd / nst, g_logit_ms / nst, t_rest / nst, g_refresh_ms / nst);
        fprintf(stderr, "[bd]   refresh total %.1fs over %d blocks (%.0f%% of gen)\n",
                g_refresh_ms / 1000.0, blocks, 100.0 * g_refresh_ms / gen);
        if (!g_blk_steps.empty()) {
            std::vector<int> v = g_blk_steps;
            std::sort(v.begin(), v.end());
            const int n = (int) v.size();
            fprintf(stderr, "[bd] steps/block: min %d p50 %d p90 %d max %d | capped %d/%d (%.0f%%)\n",
                    v.front(), v[n/2], v[(int)(n*0.9)], v.back(), g_blk_capped, n,
                    100.0 * g_blk_capped / n);
        }
        {
            const llama_perf_context_data pd = llama_perf_context(E.ctx);
            fprintf(stderr, "[bd]   graph: n_reused=%d / n_p_eval=%d (reuse %.0f%%)\n",
                    pd.n_reused, pd.n_p_eval + pd.n_eval,
                    pd.n_reused * 100.0 / std::max(1, pd.n_p_eval + pd.n_eval));
        }
        fprintf(stderr, "[bd]   step: submit %.1f | gpu-wait %.1f ms\n",
                g_submit_ms / nst, g_gpuwait_ms / nst);
        fprintf(stderr, "[bd]   refresh: submit %.1f | gpu-wait %.1f ms (per block)\n",
                g_ref_submit_ms / (blocks ? blocks : 1), g_ref_wait_ms / (blocks ? blocks : 1));
        fprintf(stderr, "[bd]   (cpu-logit %.0f%% of gen, restore %.0f%%)\n",
                100.0 * g_logit_ms / gen, 100.0 * t_rest / gen);
    }
    secs     = (now_ms() - t0) / 1000.0;
    n_tokens = (int) out.size();
    n_steps  = total_steps;
    n_blocks = blocks;

    char piece[256];
    out_text.clear();
    for (auto t : out) {
        int n = llama_token_to_piece(E.vocab, t, piece, sizeof(piece), 0, true);
        if (n > 0) out_text.append(piece, n);
    }
    if (g_rest_n > 0)
        fprintf(stderr, "[bd] snapshot size = %.1f MB\n", E.snap.size() / 1048576.0);
        fprintf(stderr, "[bd] restore avg = %.1f ms  (n=%ld, total %.1fs)\n",
                g_rest_ms / g_rest_n, g_rest_n, g_rest_ms / 1000.0);
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt;
    int   n_predict = 512, ngl = 99, n_ctx = 4096, block = BLOCK, max_steps = BLOCK;
    float joint = 0.30f;
    bool  serve = false, replay = true, ondevice = true, s2d2 = false;
    int   draft_steps = 6;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-m") model_path = next();
        else if (a == "-p") prompt     = next();
        else if (a == "-n") n_predict  = std::stoi(next());
        else if (a == "-ngl") ngl      = std::stoi(next());
        else if (a == "-c") n_ctx      = std::stoi(next());
        else if (a == "--block") block = std::stoi(next());
        else if (a == "--steps") max_steps = std::stoi(next());
        else if (a == "--joint") joint = std::stof(next());
        else if (a == "--experts") g_ovr_experts = std::stoi(next());
        else if (a == "--logit-k") g_logit_k = std::stoi(next());
        else if (a == "--adaptive") g_adaptive = std::stoi(next());
        else if (a == "--rep-guard") g_rep_guard = std::stoi(next());
        else if (a == "--logits-all") g_logits_all = std::stoi(next());
        else if (a == "--rs-seq") g_rs_seq_override = std::stoi(next());
        else if (a == "--steps") g_steps_pb = std::stoi(next());
        else if (a == "--temp") g_temp = std::stof(next());
        else if (a == "--rep-pen") g_rep_pen = std::stof(next());
        else if (a == "--top-p") g_top_p = std::stof(next());
        else if (a == "--early-stop") g_early_stop = std::stoi(next());
        else if (a == "--no-refresh") g_no_refresh = 1;
        else if (a == "--refresh-every") g_refresh_every = std::max(1, std::stoi(next()));
        else if (a == "--pipeline") g_pipeline = 1;
        else if (a == "--rep-throttle") g_rep_throttle = 1;
        else if (a == "--causal") g_force_causal = 1;
        else if (a == "--preview") g_preview = 1;
        else if (a == "--stream") g_stream = 1;
        else if (a == "--stream-steps") g_stream_steps = 1;
        else if (a == "--accept-threshold") g_accept_exact = 0;
        else if (a == "--accept-ratio") g_accept_ratio = std::stof(next());
        else if (a == "--accept-delta") g_accept_delta = std::stof(next());
        else if (a == "--commit-at") g_commit_at = std::stoi(next());
        else if (a == "--floor") g_floor_conf = std::stof(next());
        else if (a == "--replay") replay = true;
        else if (a == "--snapshot") replay = false;
        else if (a == "--ondevice") ondevice = true;
        else if (a == "--no-ondevice") ondevice = false;
        else if (a == "--s2d2") s2d2 = true;
        else if (a == "--draft-steps") draft_steps = std::stoi(next());
        else if (a == "--serve") serve = true;
    }
    if (model_path.empty()) { fprintf(stderr, "need -m\n"); return 1; }

    Engine E;
    if (!init(E, model_path, ngl, n_ctx, block, max_steps, replay)) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    E.ondevice = ondevice;
    E.s2d2 = s2d2;
    E.draft_steps = draft_steps > 0 ? draft_steps : 6;
    E.joint = joint;
    fprintf(stderr, "[bd] ready (block=%d joint=%.2f ctx=%d mode=%s%s%s)\n",
            block, joint, n_ctx, replay ? "replay" : "snapshot",
            ondevice ? "/on-device" : "", s2d2 ? " +S2D2" : "");

    if (!serve) {
        if (prompt.empty()) { fprintf(stderr, "need -p or --serve\n"); return 1; }
        std::string txt; int nt = 0, ns = 0, nb = 0; double sec = 0;
        if (!generate(E, prompt, n_predict, txt, nt, ns, sec, nb)) {
            fprintf(stderr, "gen failed\n"); return 1;
        }
        printf("%s\n", txt.c_str());
    fprintf(stderr, "[bd] %d tokens, %d blocks, %d steps, %.1fs, %.2f tok/s\n",
                nt, nb, ns, sec, nt / (sec > 0 ? sec : 1));
        return 0;
    }

    char * line = nullptr;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&line, &cap, stdin)) > 0) {
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0) continue;
        std::string txt; int nt = 0, ns = 0, nb = 0; double sec = 0;
        bool ok = generate(E, std::string(line, len), n_predict, txt, nt, ns, sec, nb);
        if (!ok) {
            printf("{\"error\":\"generate_failed\"}\n");
        } else if (g_stream) {
            // 流式模式：文本已经逐块吐过了，这里只发结束标记 + 统计
            printf("{\"done\":1,\"tokens\":%d,\"steps\":%d,\"seconds\":%.2f}\n", nt, ns, sec);
        } else {
            printf("{\"text\":\"%s\",\"tokens\":%d,\"steps\":%d,\"seconds\":%.2f}\n",
                   json_escape(txt).c_str(), nt, ns, sec);
        }
        fflush(stdout);
    }
    free(line);
    llama_batch_free(E.batch);
    llama_free(E.ctx);
    llama_model_free(E.model);
    llama_backend_free();
    return 0;
}
