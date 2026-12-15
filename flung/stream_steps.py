#!/usr/bin/env python3
"""给 FLUNG 的 CLI 加「每步输出」（可选）。

上游的 `-v` 只打一行统计，没有每步信息，所以块内收敛过程看不到。
这个脚本在 sample_block() 的 argmax 之后插一段，每步吐一行 JSON。

**用文本替换而不是 unified diff** —— diff 的行号一对不上就失败，
而锚点字符串（`ids[r] = argmax(...)`）很稳，改完还能自检。

    python3 flung/stream_steps.py /content/src-flung

幂等：已经打过就直接退出。
"""
import sys
from pathlib import Path

ANCHOR = "for_rows(n, [&](int r, int) { ids[r] = argmax(lg[r], n_vocab); });"
MARK = "FLUNG_STREAM_STEPS"

INJECT = r'''
            // ── 可选：每步吐一行 JSON 给可视化用（flung/stream_steps.py 插入）──
            if (getenv("FLUNG_STREAM_STEPS")) {
                const bool last_step = (i == cfg.steps - 1);
                // 块计数器：i 每块重置为 0，借它判断是不是新块
                static int blk_counter = -1;
                if (i == 0) blk_counter++;
                printf("{\"t\":\"step\",\"i\":%d,\"blk\":%d,\"cands\":[", i, blk_counter);
                // sample_block 里没有 vocab 变量（只有 n_vocab 成员）—— 从 ctx 反查
                const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
                for (int r = 0; r < n; ++r) {
                    char pbuf[128] = {0};
                    int pl = llama_token_to_piece(vocab, ids[r], pbuf, sizeof(pbuf), 0, false);
                    std::string esc;
                    for (int j = 0; j < pl; ++j) {
                        unsigned char c = (unsigned char) pbuf[j];
                        if (c == '"' || c == '\\') { esc += '\\'; esc += (char) c; }
                        else if (c == '\n')        { esc += "\\n"; }
                        else if (c < 0x20)         { esc += ' '; }
                        else                       { esc += (char) c; }
                    }
                    const int chg = (i > 0 && ids[r] != prev[r]) ? 1 : 0;
                    printf("%s{\"x\":\"%s\",\"state\":\"%s\",\"chg\":%d}",
                           r ? "," : "", esc.c_str(),
                           last_step ? "accept" : "pending", chg);
                }
                printf("]}\n");
                fflush(stdout);
            }
'''


def main(root):
    root = Path(root)
    hits = list(root.glob("examples/flung/*.h")) + list(root.glob("examples/flung/*.cpp"))
    target = None
    for f in hits:
        if ANCHOR in f.read_text(encoding="utf-8", errors="ignore"):
            target = f
            break
    if target is None:
        print("✗ 没找到锚点（上游代码可能变了）→ 退化成块级可视化，不影响构建")
        return 1

    src = target.read_text(encoding="utf-8")
    if MARK in src:
        print(f"✓ 已经打过补丁：{target.name}")
        return 0

    if "#include <cstdlib>" not in src:
        src = src.replace("#include <cstdio>", "#include <cstdio>\n#include <cstdlib>", 1)

    src = src.replace(ANCHOR, ANCHOR + INJECT, 1)
    target.write_text(src, encoding="utf-8")
    print(f"✓ 已插入每步输出：{target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "/content/src-flung"))
