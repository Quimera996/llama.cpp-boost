// The pool inputs of the sparse attention of Qwen4 (llama_memory_hybrid_idx_context::set_input_kpool), with the list of the
// new pools and with the pass over all pools (LLAMA_QSA_POOL_LIST_DISABLE=1): the same bytes for random decodes, edits, copies
// and restored states of one and of several sequences. No graph is computed.

#include "../src/llama-batch.h"
#include "../src/llama-context.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-model.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static void set_disabled(bool disabled) {
#ifdef _WIN32
    _putenv_s("LLAMA_QSA_POOL_LIST_DISABLE", disabled ? "1" : "0");
#else
    setenv("LLAMA_QSA_POOL_LIST_DISABLE", disabled ? "1" : "0", 1);
#endif
}

struct token_pos {
    llama_seq_id seq;
    llama_pos    pos;
};

struct pool_inputs {
    std::vector<std::vector<uint8_t>> data; // of all input tensors of all ubatches
    uint32_t n_pass    = 0; // pools that set_input_kpool went through
    uint32_t n_regular = 0; // ubatches without uploaded tables
    uint32_t n_ubatch  = 0;
};

struct side {
    llama_context_ptr ctx;
    bool              disabled;

    llama_memory_hybrid_idx * mem() const {
        auto * res = dynamic_cast<llama_memory_hybrid_idx *>(ctx->get_memory());
        assert(res != nullptr && res->get_mem_idx() != nullptr);
        return res;
    }

    // what llama_decode does with the memory
    bool decode(const std::vector<token_pos> & tokens, pool_inputs & res) const {
        set_disabled(disabled);

        common_batch batch(ctx.get());
        for (const auto & t : tokens) {
            batch.add(1, t.pos, t.seq, true);
        }
        const auto & model = ctx->get_model();
        llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
        assert(balloc.init(*batch.get(), model.vocab, false));

        auto mctx = mem()->init_batch(balloc, 64, false);
        if (mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            mctx = mem()->init_batch(balloc, 64, false); // sequences share cells: the first try only grew the pool bound
        }
        if (mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            return false;
        }

        do {
            assert(mctx->apply());
            inputs(*static_cast<llama_memory_hybrid_idx_context *>(mctx.get()), res);
        } while (mctx->next());

        return true;
    }

    void inputs(const llama_memory_hybrid_idx_context & mctx, pool_inputs & res) const {
        const llama_ubatch & ubatch = mctx.get_ubatch();

        const int64_t kpool  = mem()->get_kpool();
        const int64_t n_new  = mctx.get_n_kpool_new();
        const int64_t n_tok  = ubatch.n_tokens;
        const bool   regular = mem()->get_kpool_by_order() && mctx.get_kpool_regular(); // only Qwen4 can go without tables
        const int64_t n_pool = mctx.get_n_kpool(regular); // without tables the indexer reads the pooled keys in place

        ggml_context_ptr c { ggml_init({ 16*ggml_tensor_overhead(), nullptr, true }) };
        ggml_tensor * pool_cells = regular ? nullptr : ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, n_pool);
        ggml_tensor * pool_idxs  = regular ? nullptr : ggml_new_tensor_2d(c.get(), GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * pool_mask  = ggml_new_tensor_2d(c.get(), GGML_TYPE_F16, n_pool, n_tok);
        ggml_tensor * tail_idxs  = ggml_new_tensor_2d(c.get(), GGML_TYPE_I32, kpool - 1, n_tok);
        ggml_tensor * new_idxs   = ggml_new_tensor_2d(c.get(), GGML_TYPE_I32, kpool, n_new);
        ggml_tensor * new_rep    = ggml_new_tensor_1d(c.get(), GGML_TYPE_I64, n_new);
        ggml_tensor * new_pos    = ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, 4*n_new);
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(c.get(), ggml_backend_cpu_buffer_type()) };
        ggml_backend_buffer_clear(buf.get(), 0x5a); // a value that is not written shows

        mctx.set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_idxs, new_rep, &ubatch, new_pos);

        // a token sees the complete pools of its sequence up to itself, all sequences start at 0 and have no gaps
        for (int64_t i = 0; i < n_tok; ++i) {
            const ggml_fp16_t * row = (const ggml_fp16_t *) pool_mask->data + i*n_pool;
            const ggml_fp16_t * first = std::find(row, row + n_pool, ggml_fp32_to_fp16(0.0f));
            const int64_t n_seen = std::min<int64_t>((ubatch.pos[i] + 1)/kpool, row + n_pool - first);
            assert(n_seen == (ubatch.pos[i] + 1)/kpool);
            assert(std::all_of(first, first + n_seen, [](ggml_fp16_t x) { return ggml_fp16_to_fp32(x) == 0.0f; }));
            assert(std::all_of(first + n_seen, row + n_pool, [](ggml_fp16_t x) { return ggml_fp16_to_fp32(x) == -INFINITY; }));
            assert(std::all_of(row, first, [](ggml_fp16_t x) { return ggml_fp16_to_fp32(x) == -INFINITY; }));
        }

        for (const ggml_tensor * t : { pool_cells, pool_idxs, pool_mask, tail_idxs, new_idxs, new_rep, new_pos }) {
            if (t != nullptr) {
                const uint8_t * data = (const uint8_t *) t->data;
                res.data.emplace_back(data, data + ggml_nbytes(t));
            }
        }
        res.n_pass    += mctx.get_n_kpool_pass();
        res.n_regular += regular;
        res.n_ubatch  += 1;
    }
};

static void test(llama_model * model, uint32_t n_seq, bool unified, int n_steps) {
    const uint32_t n_ctx_seq = 2048;

    side sides[2];
    for (int i = 0; i < 2; ++i) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx           = n_ctx_seq*n_seq;
        params.n_ubatch        = 64;
        params.n_seq_max       = n_seq;
        params.n_rs_seq        = 4; // the recurrent state can go back a few words
        params.kv_unified      = unified;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        sides[i] = { llama_context_ptr(llama_init_from_model(model, params)), i == 0 };
        assert(sides[i].ctx);
    }

    std::mt19937 rng(n_seq*2 + unified);
    const auto pos_next = [&](llama_seq_id s) {
        return llama_memory_seq_pos_max(sides[0].mem(), s) + 1;
    };

    pool_inputs total[2];
    std::map<std::string, int> n_ops;
    std::vector<int> n_last(n_seq, 0); // words of the last decode of each sequence

    for (int step = 0; step < n_steps; ++step) {
        const llama_seq_id s = rng() % n_seq;
        const int op = rng() % 200;

        if ((op < 2 || (n_last[s] == 5 && op < 100)) && pos_next(s) > 8) {
            // cut the end, as after a rejected draft, or drop everything where the recurrent state cannot go back
            const llama_pos p0 = pos_next(s) - 1 - rng() % 4;
            bool ok[2];
            for (int i = 0; i < 2; ++i) {
                ok[i] = llama_memory_seq_rm(sides[i].mem(), s, p0, -1);
                if (!ok[i]) {
                    assert(llama_memory_seq_rm(sides[i].mem(), s, -1, -1));
                }
            }
            assert(ok[0] == ok[1]);
            n_ops[ok[0] ? "cut" : "drop"]++;
        } else if (op < 7 && n_seq > 1) {
            const llama_seq_id dst = (s + 1) % n_seq;
            for (auto & side : sides) {
                assert(llama_memory_seq_rm(side.mem(), dst, -1, -1));
                llama_memory_seq_cp(side.mem(), s, dst, -1, -1);
                // a copy between streams is applied by the next update
                auto update = side.mem()->init_update(side.ctx.get(), false);
                if (update->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
                    assert(update->apply());
                }
            }
            n_ops["copy"]++;
        } else if (op < 9 && pos_next(s) > 0) {
            // into the same or another sequence
            const llama_seq_id dst = rng() % n_seq;
            size_t n_read[2];
            for (int i = 0; i < 2; ++i) {
                llama_context * ctx = sides[i].ctx.get();
                std::vector<uint8_t> state(llama_state_seq_get_size(ctx, s));
                llama_state_seq_get_data(ctx, state.data(), state.size(), s);
                assert(llama_memory_seq_rm(sides[i].mem(), dst, -1, -1));
                n_read[i] = llama_state_seq_set_data(ctx, state.data(), state.size(), dst);
            }
            assert(n_read[0] == n_read[1] && n_read[0] > 0);
            n_ops["restore"]++;
        }

        // mostly single words, of one or of all sequences
        std::vector<token_pos> tokens;
        const int n = op % 20 == 0 ? 1 + rng() % 200 : op % 20 == 1 ? 5 : 1;
        const bool all = rng() % 3 == 0;
        for (llama_seq_id i = 0; i < (llama_seq_id) n_seq; ++i) {
            if (!all && i != s) {
                continue;
            }
            if (pos_next(i) + n > (llama_pos) n_ctx_seq/2) {
                for (auto & side : sides) {
                    assert(llama_memory_seq_rm(side.mem(), i, -1, -1));
                }
                n_ops["full"]++;
            }
            n_last[i] = n;
            const llama_pos p0 = pos_next(i);
            for (int j = 0; j < n; ++j) {
                tokens.push_back({ i, p0 + j });
            }
        }

        pool_inputs res[2];
        const bool ok = sides[0].decode(tokens, res[0]);
        assert(ok == sides[1].decode(tokens, res[1]));
        assert(ok);
        assert(res[0].n_ubatch == res[1].n_ubatch && res[0].n_regular == res[1].n_regular);
        assert(res[0].data == res[1].data);
        for (int i = 0; i < 2; ++i) {
            total[i].n_pass    += res[i].n_pass;
            total[i].n_regular += res[i].n_regular;
            total[i].n_ubatch  += res[i].n_ubatch;
        }
    }

    printf("%u sequence(s), %s: %u ubatches with the same inputs, %u without tables; pools passed: %u with the list, %u without;",
            n_seq, unified ? "unified" : "streams", total[1].n_ubatch, total[1].n_regular, total[1].n_pass, total[0].n_pass);
    for (const auto & [name, n] : n_ops) {
        printf(" %s %d", name.c_str(), n);
    }
    printf("\n");

    if (n_seq == 1 && sides[1].mem()->get_kpool_by_order()) {
        // the step is used
        assert(total[1].n_regular > total[1].n_ubatch/2);
        assert(total[1].n_pass < total[0].n_pass/10);
    } else {
        assert(total[1].n_pass == total[0].n_pass);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL_DIR (from test-llama-archs -o)\n", argv[0]);
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    // pools of consecutive cells, and pools of consecutive positions
    for (const char * name : { "qwen4exp-moe.gguf", "glm5-next-moe.gguf" }) {
        printf("%s\n", name);
        llama_model_ptr model(llama_model_load_from_file((std::string(argv[1]) + "/" + name).c_str(), params));
        assert(model);

        test(model.get(), 1, true,  3000);
        test(model.get(), 1, false, 1000);
        test(model.get(), 3, true,  2000);
        test(model.get(), 3, false, 2000);
    }

    llama_backend_free();
    printf("OK\n");
    return 0;
}
