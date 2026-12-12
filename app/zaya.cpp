// zaya-bd —— ZAYA1.5-8B-Diffusion 的投机解码驱动
//
// ZAYA 不是块扩散，是「自投机」：
//   同一套权重草拟一块 token（一步 masked diffusion），再用因果注意力验证。
//   输出分布与 AR 完全一致（无损）。
//
// 官方有两种模式（模型卡的 --speculative-config）：
//   single_forward  8 个因果验证位 + 16 个 mask 位，同一次前向，7 草稿
//                   —— 需要「前缀因果 + 块内双向」的混合 mask，
//                      llama.cpp 只有全开/全关两档，需要补丁
//   double_forward  每次验证后单独跑一次 mask 位，15 草稿
//                   —— 用 llama_set_causal_attn 逐次切换即可，不用补丁
//
// 本文件实现 double_forward 和 ar 两种；single 需要 patched llama.cpp。
//
// 为什么能不用 draft head：
//   官方训练说明「next-token prediction plus a cross-entropy loss on fully
//   masked blocks, attention causal over the prefix and bidirectional within
//   the block」—— 基础权重本身就会用 mask 位预测，LM head 可直接当草稿头。
//   draft head（0.67B, dspark_markov rank 256）只是把接受率提高，不在 GGUF 里。
//
// 用法：
//   zaya-bd -m model.gguf -p "..." --mode double -n 256 --stream
//   zaya-bd -m model.gguf -p "..." --mode ar -n 256

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ── 配置 ──────────────────────────────────────────────────────────────
static const int   MASK_ID      = 4;    // config.json single_forward.mask_token_id
static const int   BLOCK        = 16;   // config.json single_forward.block_size
static const int   DRAFTS       = 15;   // double_forward: 15 草稿
static const int   VERIFY       = 8;    // 验证窗口

static std::string g_model, g_prompt;
static int   g_mode      = 0;      // 0=double 1=ar 2=single
static int   g_n         = 256;
static int   g_ctx       = 4096;
static int   g_ngl       = 99;
static int   g_stream    = 0;
static float g_temp      = 0.6f;
static float g_topp      = 0.95f;
static int   g_verbose   = 1;
static int   g_draft_causal = 0;
static int   g_ubatch = 512;   // 1=草稿也用因果注意力（对照实验）
static std::string g_backend_dir;   // 后端 .so 所在目录（--backend-dir 或 ZAYA_BACKEND_DIR）

// ── 计时 ──────────────────────────────────────────────────────────────
static double g_verify_ms = 0, g_draft_ms = 0, g_prefill_ms = 0, g_snap_ms = 0;
static int    g_cur_causal = -1;   // -1=未知；只在变化时才调 llama_set_causal_attn
static double g_tok_ms[64];        // 前若干 token 的耗时
static int    g_tok_n = 0;
static long   g_n_draft = 0, g_n_accept = 0, g_n_pass = 0;

struct Engine {
    llama_model    * model = nullptr;
    llama_context  * ctx   = nullptr;
    llama_batch      batch{};
    llama_memory_t   mem   = nullptr;
    int              n_vocab = 0;
    std::vector<llama_token> seq;      // 已提交
    // 快照
    std::vector<uint8_t> snap;
    size_t               snap_size = 0;
};

// JSON 字符串转义（只需要处理引号/反斜杠/控制字符）
static std::string jesc(const std::string & in) {
    std::string o;
    o.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o;
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// 取第 i 个输出位置的 logits 里概率最高的 token
static llama_token argmax_at(Engine & E, int i) {
    const float * lg = llama_get_logits_ith(E.ctx, i);
    if (!lg) return 0;
    int best = 0;
    float bv = lg[0];
    for (int v = 1; v < E.n_vocab; ++v) {
        if (lg[v] > bv) { bv = lg[v]; best = v; }
    }
    return (llama_token) best;
}

// 用 top-p / 温度采一个 token（v1 只在草稿首位用，其余贪心）
static llama_token sample_at(Engine & E, int i, float temp, float topp) {
    const float * lg = llama_get_logits_ith(E.ctx, i);
    if (!lg) return 0;
    if (temp <= 0.0f) return argmax_at(E, i);

    std::vector<std::pair<float, int>> v;
    v.reserve(E.n_vocab);
    float mx = lg[0];
    for (int k = 1; k < E.n_vocab; ++k) if (lg[k] > mx) mx = lg[k];
    double sum = 0;
    for (int k = 0; k < E.n_vocab; ++k) {
        float p = std::exp((lg[k] - mx) / temp);
        v.push_back({p, k});
        sum += p;
    }
    std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.first > b.first; });
    // 先截出 top-p 集合，再在集合内按权重采（不能遍历整个 v）
    double cum = 0, lim = topp * sum;
    size_t keep = v.size();
    for (size_t i = 0; i < v.size(); ++i) {
        cum += v[i].first;
        if (cum >= lim) { keep = i + 1; break; }
    }
    double r = (double) rand() / RAND_MAX * cum;
    double c = 0;
    for (size_t i = 0; i < keep; ++i) {
        c += v[i].first;
        if (c >= r) return (llama_token) v[i].second;
    }
    return (llama_token) v[0].second;
}

// 提交一个 batch：tokens 从 pos 开始，seq_id 都是 0
// want_logits[i] 为 true 的位置会算 logits
static bool decode_range(Engine & E, const std::vector<llama_token> & toks,
                         llama_pos pos0, bool causal,
                         const std::vector<char> & want_logits) {
    if (toks.empty()) return true;
    // 只在变化时调用：每次调用可能让计算图缓存失效
    if ((int) causal != g_cur_causal) {
        llama_set_causal_attn(E.ctx, causal);
        g_cur_causal = (int) causal;
    }

    E.batch.n_tokens = (int) toks.size();
    for (int i = 0; i < (int) toks.size(); ++i) {
        E.batch.token[i]     = toks[i];
        E.batch.pos[i]       = pos0 + i;
        E.batch.n_seq_id[i]  = 1;
        E.batch.seq_id[i][0] = 0;
        E.batch.logits[i]    = (want_logits.empty() || want_logits[i]) ? 1 : 0;
    }
    if (g_verbose >= 3) {
        fprintf(stderr, "  [batch] n=%d tok0=%d pos0=%d nseq=%d seq0=%d log0=%d\n",
                E.batch.n_tokens, E.batch.token[0], E.batch.pos[0],
                E.batch.n_seq_id[0], E.batch.seq_id[0][0], E.batch.logits[0]);
    }
    int rc = llama_decode(E.ctx, E.batch);
    if (rc != 0 && g_verbose >= 1) {
        fprintf(stderr, "[zaya] ❌ decode 失败 rc=%d (n_tokens=%d pos0=%d causal=%d)\n",
                rc, (int) toks.size(), (int) pos0, (int) causal);
    }
    return rc == 0;
}

static void snapshot(Engine & E) {
    double t = now_ms();
    // 懒取：decode 之前状态是空的，get_size 会返回 0（那就是个空快照）
    if (E.snap_size == 0) E.snap_size = llama_state_seq_get_size(E.ctx, 0);
    E.snap.resize(E.snap_size);
    llama_state_seq_get_data(E.ctx, E.snap.data(), E.snap.size(), 0);
    g_snap_ms += now_ms() - t;
}

static void restore(Engine & E) {
    double t = now_ms();
    llama_state_seq_set_data(E.ctx, E.snap.data(), E.snap.size(), 0);
    g_snap_ms += now_ms() - t;
}

static bool load(Engine & E) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = g_ngl;
    E.model = llama_model_load_from_file(g_model.c_str(), mp);
    if (!E.model) {
        fprintf(stderr, "[zaya] 模型加载失败（后端目录=%s）\n",
                g_backend_dir.empty() ? "(默认)" : g_backend_dir.c_str());
        return false;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx   = g_ctx;
    // n_ubatch 太大会让首次 decode 分配巨大缓冲 + 图捕获极慢（实测 117s）
    cp.n_batch  = std::max(g_ctx, BLOCK + VERIFY);
    cp.n_ubatch = g_ubatch;   // 可调：CCA 递推记忆可能对 ubatch 敏感
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    E.ctx = llama_init_from_model(E.model, cp);
    if (!E.ctx) { fprintf(stderr, "[zaya] ctx 创建失败\n"); return false; }

    E.mem     = llama_get_memory(E.ctx);
    E.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(E.model));
    E.batch   = llama_batch_init(std::max(g_ctx, BLOCK + VERIFY), 0, 1);

    // 快照大小在第一次 decode 之后才知道（此时状态为空，get_size 返回 0）
    return true;
}

// ── AR 基线 ───────────────────────────────────────────────────────────
static std::string run_ar(Engine & E) {
    std::string out;
    // ZAYA 是聊天模型，必须套模板，否则输出会退化成乱码
    std::string prompt = g_prompt;
    {
        const llama_chat_message msg = { "user", g_prompt.c_str() };
        std::vector<char> buf(g_prompt.size() + 4096);
        // 新版签名没有 model 参数，模板要先从模型元数据里取
        const char * tmpl = llama_model_chat_template(E.model, nullptr);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true,
                                          buf.data(), (int) buf.size());
        if (n > 0 && n <= (int) buf.size()) {
            prompt.assign(buf.data(), n);
            if (g_verbose) fprintf(stderr, "[zaya] 套用 chat template（%d 字节）\n", n);
        } else {
            if (g_verbose) fprintf(stderr, "[zaya] chat template 不可用，用原始 prompt\n");
        }
    }
    std::vector<llama_token> toks(g_ctx);
    // add_special=false：chat template 已经包含 <|im_start|> 等特殊 token，再加 BOS 会让 prompt 畸形
    int np = llama_tokenize(llama_model_get_vocab(E.model), prompt.c_str(),
                            (int) prompt.size(), toks.data(), (int) toks.size(),
                            false, true);
    if (np < 0) { fprintf(stderr, "[zaya] tokenize 失败\n"); return out; }
    if (g_verbose >= 2) {
        fprintf(stderr, "[zaya] prompt %d tokens:", np);
        for (int i = 0; i < std::min(np, 20); ++i) fprintf(stderr, " %d", toks[i]);
        fprintf(stderr, "\n");
    }
    toks.resize(np);

    double t0 = now_ms();
    std::vector<char> wl(toks.size(), 0);
    wl.back() = 1;
    decode_range(E, toks, 0, true, wl);
    g_prefill_ms = now_ms() - t0;

    E.seq = toks;
    llama_pos p = (llama_pos) toks.size();

    // 每轮 decode 后 logits 都在索引 0（batch 只有一个 token），
    // 不能一直读 prefill 的最后一个位置。
    int logit_idx = (int) toks.size() - 1;
    for (int i = 0; i < g_n; ++i) {
        llama_token nt = sample_at(E, logit_idx, g_temp, g_topp);
        if (nt == llama_vocab_eos(llama_model_get_vocab(E.model))) break;
        E.seq.push_back(nt);

        char buf[256];
        int len = llama_token_to_piece(llama_model_get_vocab(E.model), nt, buf, sizeof(buf), 0, false);
        if (len > 0) out.append(buf, len);
        if (g_stream) {
            printf("{\"t\":\"tok\",\"x\":\"%s\"}\n", jesc(std::string(buf, std::max(len, 0))).c_str());
            fflush(stdout);
        }
        if (g_verbose >= 2) fprintf(stderr, "  gen %d: %d %s\n", i, nt, std::string(buf, std::max(len,0)).c_str());

        std::vector<llama_token> one = { nt };
        std::vector<char> w1 = { 1 };
        double tt = now_ms();
        decode_range(E, one, p++, true, w1);
        if (g_tok_n < 64) g_tok_ms[g_tok_n++] = now_ms() - tt;
        logit_idx = 0;   // 单 token batch 的 logits 在索引 0
    }
    return out;
}

// ── double_forward：因果验证 + 双向草拟 ────────────────────────────────
static std::string run_double(Engine & E) {
    std::string out;
    std::string prompt = g_prompt;
    {
        const llama_chat_message msg = { "user", g_prompt.c_str() };
        std::vector<char> buf(g_prompt.size() + 4096);
        // 新版签名没有 model 参数，模板要先从模型元数据里取
        const char * tmpl = llama_model_chat_template(E.model, nullptr);
        int n = llama_chat_apply_template(tmpl, &msg, 1, true,
                                          buf.data(), (int) buf.size());
        if (n > 0 && n <= (int) buf.size()) prompt.assign(buf.data(), n);
    }
    std::vector<llama_token> toks(g_ctx);
    int np = llama_tokenize(llama_model_get_vocab(E.model), prompt.c_str(),
                            (int) prompt.size(), toks.data(), (int) toks.size(),
                            false, true);
    if (np < 0) return out;
    if (g_verbose >= 2) {
        fprintf(stderr, "[zaya] prompt %d tokens:", np);
        for (int i = 0; i < std::min(np, 20); ++i) fprintf(stderr, " %d", toks[i]);
        fprintf(stderr, "\n");
    }
    toks.resize(np);

    // prefill
    double t0 = now_ms();
    std::vector<char> wl(toks.size(), 0);
    wl.back() = 1;
    bool pf_ok = decode_range(E, toks, 0, true, wl);
    g_prefill_ms = now_ms() - t0;
    E.seq = toks;
    if (g_verbose >= 1) {
        fprintf(stderr, "[zaya] prefill ok=%d n=%zu | mem pos_max=%d pos_min=%d\n",
                (int) pf_ok, toks.size(),
                (int) llama_memory_seq_pos_max(E.mem, 0),
                (int) llama_memory_seq_pos_min(E.mem, 0));
    }

    // 第一个 token
    llama_token nt = sample_at(E, (int) toks.size() - 1, g_temp, g_topp);
    E.seq.push_back(nt);
    (void) 0;
    {
        char buf[256];
        int len = llama_token_to_piece(llama_model_get_vocab(E.model), nt, buf, sizeof(buf), 0, false);
        if (len > 0) out.append(buf, len);
        if (g_stream) {
            printf("{\"t\":\"tok\",\"x\":\"%s\"}\n", jesc(std::string(buf, std::max(len, 0))).c_str());
            fflush(stdout);
        }
    }

    llama_pos p = (llama_pos) toks.size();   // nt 在 p 位置，尚未 decode
    std::vector<llama_token> draft;          // 上一轮草稿
    // ── 主循环 ────────────────────────────────────────────────────
    // CCA 递推记忆整个序列只有一个格，不能按位置截断（seq_rm 会清空状态）。
    // 所以必须：快照 -> 试算 -> 回滚 -> 重新提交已接受的部分。
    //
    // 状态：E.seq 已提交 p 个 token；nt = 位置 p 的 token（已定，尚未 decode）
    //       draft = 位置 p+1..p+15 的草稿
    while ((int) E.seq.size() < (int) toks.size() + g_n) {

        // A) 快照（此时记忆停在 p-1）
        snapshot(E);

        // B) 验证：[nt] + draft 一起因果解码，L[i] 预测位置 p+i+1
        std::vector<llama_token> ver;
        ver.push_back(nt);
        for (auto d : draft) ver.push_back(d);
        if ((int) ver.size() > VERIFY + 1) ver.resize(VERIFY + 1);

        double tv = now_ms();
        std::vector<char> wv(ver.size(), 1);
        decode_range(E, ver, p, true, wv);
        g_verify_ms += now_ms() - tv;

        int acc = 0;
        for (size_t i = 0; i < draft.size() && i + 1 < ver.size(); ++i) {
            llama_token pred = argmax_at(E, (int) i);
            if (g_verbose >= 2 && g_n_pass <= 3 && i < 4) {
                fprintf(stderr, "  比对[%zu]: 预测=%d 草稿=%d %s\n",
                        i, pred, draft[i], pred == draft[i] ? "✓" : "✗");
            }
            if (pred == draft[i]) acc++;
            else break;
        }
        g_n_pass++;
        g_n_accept += acc;

        // 下一个 nt：模型在拒绝点的预测（必须在 restore 前取，logits 还在）
        llama_token nt_next = (acc < (int) ver.size()) ? argmax_at(E, acc) : nt;

        // C) 部分接受 -> 回滚，只把已接受的部分重新提交（推进记忆）
        //    全接受 -> 验证那次已经把记忆推到 p+acc，不用重做
        if (acc < (int) draft.size()) {
            restore(E);
            std::vector<llama_token> commit;
            commit.push_back(nt);
            for (int i = 0; i < acc; ++i) commit.push_back(draft[i]);
            std::vector<char> wc(commit.size(), 0);
            wc.back() = 1;
            decode_range(E, commit, p, true, wc);
        }

        auto piece_of = [&](llama_token t) {
            char buf[256];
            int len = llama_token_to_piece(llama_model_get_vocab(E.model), t,
                                           buf, sizeof(buf), 0, false);
            return std::string(buf, std::max(len, 0));
        };
        auto emit = [&](llama_token t) {
            E.seq.push_back(t);
            std::string pcs = piece_of(t);
            out += pcs;
        };

        // 流式：一轮一个事件，前端据此把「接受的」写成正文、「被拒的」显示成幽灵
        if (g_stream) {
            printf("{\"t\":\"round\",\"p\":%d,\"acc\":%d,\"d\":[", (int) p, acc);
            printf("{\"x\":\"%s\",\"a\":1}", jesc(piece_of(nt)).c_str());
            for (size_t i = 0; i < draft.size(); ++i) {
                printf(",{\"x\":\"%s\",\"a\":%d}",
                       jesc(piece_of(draft[i])).c_str(), (int) (i < (size_t) acc));
            }
            printf("]}\n");
            fflush(stdout);
        }

        emit(nt);
        for (int i = 0; i < acc; ++i) emit(draft[i]);
        p += 1 + acc;
        nt = nt_next;

        if ((int) E.seq.size() >= (int) toks.size() + g_n) break;

        // D) 草拟：位置 p..p+15（nt 尚未 decode，所以从 p 开始）
        //    draft[0] 是位置 p 的猜测（= nt 的位置），我们保留模型的 nt，
        //    只用 draft[1..] 作为 p+1.. 的草稿。
        snapshot(E);
        double td = now_ms();
        // 关键：把 nt 一起放进去，否则 mask 位看不到位置 p 的真实 token，
        // 草稿就是基于错误前缀算的（实测接受率 0.3%）。
        std::vector<llama_token> masks;
        masks.push_back(nt);                       // 位置 p
        for (int i = 0; i < BLOCK; ++i) masks.push_back(MASK_ID);   // p+1..p+16
        std::vector<char> wm(masks.size(), 1);
        decode_range(E, masks, p, g_draft_causal != 0, wm);
        g_draft_ms += now_ms() - td;

        std::vector<llama_token> newdraft;
        // masks[0] 是 nt（位置 p），mask 位从 index 1 开始
        for (int i = 1; i <= DRAFTS && i <= BLOCK; ++i) newdraft.push_back(argmax_at(E, i));
        g_n_draft += (long) newdraft.size();

        if (g_verbose >= 2 && g_n_pass <= 3) {
            fprintf(stderr, "[zaya] 第%ld轮草稿:", g_n_pass);
            for (size_t k = 0; k < newdraft.size() && k < 8; ++k) {
                char b2[64];
                int l2 = llama_token_to_piece(llama_model_get_vocab(E.model),
                                              newdraft[k], b2, sizeof(b2), 0, false);
                std::string piece(b2, std::max(l2, 0));
                for (auto & c : piece) if (c == '\n') c = ' ';
                fprintf(stderr, " %d[%s]", newdraft[k], piece.c_str());
            }
            fprintf(stderr, "\n");
        }

        restore(E);          // 丢掉 mask 位的污染（递推记忆只能整体回滚）
        draft = newdraft;
    }
    return out;
}

static void usage() {
    printf("用法: zaya-bd -m model.gguf -p \"prompt\" [--mode double|ar|single] [-n N]\n");
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-m")      g_model = next();
        else if (a == "-p")      g_prompt = next();
        else if (a == "-n")      g_n = std::stoi(next());
        else if (a == "-c")      g_ctx = std::stoi(next());
        else if (a == "-ngl")    g_ngl = std::stoi(next());
        else if (a == "--temp")  g_temp = std::stof(next());
        else if (a == "--top-p") g_topp = std::stof(next());
        else if (a == "--stream") g_stream = 1;
        else if (a == "--mode") {
            std::string m = next();
            g_mode = (m == "ar") ? 1 : (m == "single") ? 2 : 0;
        }
        else if (a == "--verbose") g_verbose = std::stoi(next());
        else if (a == "--draft-causal") g_draft_causal = 1;
        else if (a == "--ubatch") g_ubatch = std::stoi(next());
        else if (a == "--backend-dir") g_backend_dir = next();
        else if (a == "-h" || a == "--help") { usage(); return 0; }
    }
    if (g_model.empty()) { usage(); return 1; }

    if (g_backend_dir.empty()) {
        const char * e = getenv("ZAYA_BACKEND_DIR");
        if (e) g_backend_dir = e;
    }

    srand(1234);
    llama_backend_init();
    // 关键：自定义二进制必须自己加载后端（llama-cli 是在 common_init 里做的）。
    // 会扫描可执行文件所在目录，CPU 和 CUDA 一起加载。
    // 后端 .so 可能不在可执行文件旁边（比如二进制放在外层目录），
    // 所以优先用显式目录；没有就用默认扫描。
    if (!g_backend_dir.empty()) {
        if (g_verbose) fprintf(stderr, "[zaya] 从 %s 加载后端\n", g_backend_dir.c_str());
        ggml_backend_load_all_from_path(g_backend_dir.c_str());
    } else {
        ggml_backend_load_all();
    }

    Engine E;
    if (!load(E)) return 1;

    double t0 = now_ms();
    std::string text;
    if (g_mode == 1) {
        text = run_ar(E);
    } else if (g_mode == 2) {
        fprintf(stderr, "[zaya] single_forward 需要 patched llama.cpp（混合 mask），"
                        "当前版本未实现，回退到 double\n");
        text = run_double(E);
    } else {
        text = run_double(E);
    }
    double el = (now_ms() - t0) / 1000.0;

    fprintf(stderr, "\n[zaya] 模式=%s 输出 %zu 字符 | %.1fs | %.1f tok/s\n",
            g_mode == 1 ? "ar" : "double", text.size(), el,
            (double) (E.seq.size()) / std::max(el, 1e-6));
    fprintf(stderr, "[zaya] 前向: prefill %.0fms | 验证 %.0fms | 草拟 %.0fms | 快照 %.0fms\n",
            g_prefill_ms, g_verify_ms, g_draft_ms, g_snap_ms);
    if (g_tok_n > 0) {
        fprintf(stderr, "[zaya] 单 token 解码: ");
        for (int i = 0; i < std::min(g_tok_n, 8); ++i) fprintf(stderr, "%.0f ", g_tok_ms[i]);
        fprintf(stderr, "ms\n");
    }
    if (g_mode != 1) {
        fprintf(stderr, "[zaya] 轮数 %ld | 接受 %ld / 草拟 %ld (%.1f%%) | 平均每轮接受 %.2f\n",
                g_n_pass, g_n_accept, g_n_draft,
                g_n_draft ? 100.0 * g_n_accept / g_n_draft : 0.0,
                g_n_pass ? (double) g_n_accept / g_n_pass : 0.0);
    }
    if (!g_stream) printf("%s\n", text.c_str());

    llama_batch_free(E.batch);
    llama_free(E.ctx);
    llama_model_free(E.model);
    llama_backend_free();
    return 0;
}
