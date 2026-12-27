#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    float  rel_bias_scale = 1.0f; // of the relative-position bias of Inkling 2
    float  sink_scale     = 1.0f; // of its sink projection
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// the relative-position bias and the sinks of Inkling 2 are small with random weights: a test of how the attention adds them makes
// them larger
static void fill_rel_bias(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v *= params.rel_bias_scale;
    }
}

static void fill_sink_proj(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v *= params.sink_scale;
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssm_a",          fill_ssm_a        },
    { "_resid_",        fill_resid_gate   },
    { "exp_probs_b",    fill_exp_probs_b  },
    { "ffn.act",        fill_ffn_act      },
    { "rope_freqs",     fill_rope_factors },
    { "rope_factors",   fill_rope_factors },
    { "attn_rel_bias",  fill_rel_bias     },
    { "attn_sink_proj", fill_sink_proj    },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp16(tmp.size());
        ggml_fp32_to_bf16_row(tmp.data(), tmp16.data(), tmp.size());
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_Q8_0 || tensor->type == GGML_TYPE_Q6_K) {
        std::vector<uint8_t> tmp8(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, tmp.data(), tmp8.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        ggml_backend_tensor_set(tensor, tmp8.data(), 0, tmp8.size());
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_INKLING2_LOOP: // looped layers: the visits of a layer read the same experts, the MoE cache shares their slots
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

// the types of the attention projections of an Inkling 2 test model
enum attn_types {
    ATTN_F32,
    ATTN_Q8_0,
    ATTN_MIXED, // as in the released files with mixed types: BF16 sinks, and in every layer one Q6_K weight
};

static const char * attn_types_name(const attn_types types) {
    return types == ATTN_F32 ? "F32 projections" : types == ATTN_Q8_0 ? "Q8_0 projections" : "mixed projections";
}

// ATTN_MIXED leaves these neighbours in Q8_0 (blocks 1 and 3 have full attention): block 0 k, v, rel; block 1 q, gate, k, v;
// block 2 q, gate and v, rel; block 3 k, v, rel
static ggml_type get_attn_type(const attn_types types, const uint32_t il, const std::string & name) {
    if (types != ATTN_MIXED) {
        return types == ATTN_F32 ? GGML_TYPE_F32 : GGML_TYPE_Q8_0;
    }
    if (name == "attn_sink_proj") {
        return GGML_TYPE_BF16;
    }
    return name == (il == 1 ? "attn_rel" : il == 2 ? "attn_k" : "attn_gate") ? GGML_TYPE_Q6_K : GGML_TYPE_Q8_0;
}

// looped: an inkling2 file in the earlier looped layout (one block per visit), loaded as inkling2_loop
// types: of the attention projections (Inkling 2 only)
// gqa3: 6 heads of size 128 over 2 K/V heads, the head size and GQA ratio of Inkling 2 Mini, for the banded attention (Inkling 2 only)
static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0, const bool looped = false, const attn_types types = ATTN_F32,
        const bool gqa3 = false) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = gqa3 ? 768 : types != ATTN_F32 ? 256 : 128; // CUDA pads the last row of a quantized weight to 512 values, as for the 2304 of the released model
        n_head  = gqa3 ? 6 : 4;
        n_ff    = 24;
        n_layer = looped || arch == LLM_ARCH_INKLING2_LOOP ? 4 : 3; // looped: prelude, two visits of the core, coda
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE) {
        n_head_kv = 2; // GQA coverage
    } else if (gqa3) {
        n_head_kv = 2;
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == 1 ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_KOLIBRI1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1 (full attention) and 2 (SWA), coda 3; the loader adds slots 4 and 5 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(3));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        } else if (looped) {
            // the same model in the earlier layout, the second visit of the core is stored as block 2
            ms.add_kv(LLM_KV_LOOP_CORE_START, uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_CORE_END,   uint32_t(2));
            ms.add_kv(LLM_KV_NUM_LOOPS,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK,  uint32_t(8));
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            const uint32_t phys = looped && i >= 2 ? i - 1 : i;
            pattern[i] = phys % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    if (arch == LLM_ARCH_INKLING) {
        // all required: load_arch_hparams asserts each is nonzero
        ms.add_kv(LLM_KV_INKLING_D_REL,               uint32_t(16));
        ms.add_kv(LLM_KV_INKLING_REL_EXTENT,          uint32_t(8));
        ms.add_kv(LLM_KV_INKLING_REL_EXTENT_SWA,      uint32_t(4));
        ms.add_kv(LLM_KV_INKLING_SHORTCONV_KERNEL,    uint32_t(3));
        ms.add_kv(LLM_KV_INKLING_DENSE_BLOCK_COUNT,   uint32_t(1));
        ms.add_kv(LLM_KV_INKLING_LOGIT_SCALE_DENOM,   16.0f);
        ms.add_kv(LLM_KV_INKLING_LOG_SCALING_N_FLOOR, uint32_t(n_ctx));
        ms.add_kv(LLM_KV_INKLING_LOG_SCALING_ALPHA,   0.0f);
        ms.add_kv(LLM_KV_INKLING_UNPADDED_VOCAB_SIZE, n_vocab);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        1.0f);
    }
    if (arch == LLM_ARCH_DIFFUSION_GEMMA) {
        // ISWA: the loader reads the SWA head lengths unconditionally, and they
        // are separate keys from the non-SWA pair above.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd/n_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd/n_head);
        // canvas_length splits the forward at P = n_tokens - canvas_length and
        // the loader rejects anything <= 0. Kept well under the 128 tokens the
        // backend comparison decodes, so both halves of that split are exercised.
        ms.add_kv(LLM_KV_DIFFUSION_CANVAS_LENGTH, uint32_t(16));
        // diffusion-gemma needs a mix: with every layer sliding, the non-SWA mask
        // is built and used by nothing, so ggml-alloc never gives it a buffer and
        // set_input dereferences a null one. A real model has both kinds of layer.
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP || looped ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);

        if (types != ATTN_F32) {
            // the names of src/llama-arch.cpp (LLM_TENSOR_NAMES) as literals: the library does not export LLM_TN
            for (const char * name : { "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel", "attn_sink_proj",
                    "attn_k_conv_proj", "attn_v_conv_proj" }) {
                t.type = get_attn_type(types, il, name);
                ggml_format_name(&t, "blk.%" PRIu32 ".%s.weight", il, name);
                gguf_add_tensor(ms.gguf_ctx, &t);
            }
        }
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const float rel_bias_scale = 1.0f, const float sink_scale = 1.0f) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, rel_bias_scale, sink_scale };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool is_gpu(ggml_backend_dev_t dev) {
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

// token by token generation
static std::vector<float> get_logits_single_token(llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_memory_clear(llama_get_memory(lctx), true);

    common_batch batch(lctx);
    std::vector<float> logits;
    logits.reserve(tokens.size()*n_vocab);
    for (uint32_t pos = 0; pos < tokens.size(); pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
        const float * logits_ith = llama_get_logits_ith(lctx, 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
    }

    return logits;
}

// the logits must match a decode of the whole batch
static double check_single_token_decode(llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    return nmse(logits_ref, get_logits_single_token(model, lctx, tokens));
}

struct decode_trace {
    std::vector<ggml_op>     nodes;   // the ops with the views
    std::vector<std::string> ops;     // the ops without the views, a CONCAT with its dim
    std::vector<std::string> weights; // what the matmuls read as src0
    std::vector<std::string> merged;  // the merged weights among them, see post_load_data of llama_model_inkling2 and llama_model_inkling2_loop
    int                      n_rel_exact = 0; // the products with Rcur that are asked to be exact FP32 (GGML_PREC_F32_PEDANTIC)
    int                      n_mix       = 0; // the depth mixes of Inkling 2: a softmax over products with stacked rows, not that of an attention
    int                      n_mix_exact = 0; // the two products of a depth mix that are asked to be exact FP32
    int                      n_q_pos     = 0; // the banded attentions that get the position of the query and not those of the cells

    // the values that show the six attention projections of each layer visit of the Inkling 2 graph: Qcur, Kcur, Vcur and Rcur, which
    // the graph names, the gate after its sigmoid ("gate-<n>") and the bias table, which holds the sinks ("bias-<n>", a dense attention)
    bool                                      capture = false;
    std::map<std::string, std::vector<float>> proj;
    std::string                               proj_key; // of the node that was asked for
    int                                       n_gate = 0;
    int                                       n_bias = 0;

    // the Q projection of the first layer, where it is a matmul of its own with one column ("q0"): what the device computed, and the
    // same product with F32 activations, computed here from the weight and the input
    std::vector<float> q0;
    std::vector<float> q0_ref;

    // w . x in double: w of any type with a to_float [n_in, n_out], x F32 [n_in]
    static std::vector<float> mul_mat_ref(const ggml_tensor * w, const ggml_tensor * x) {
        const int64_t n_in  = w->ne[0];
        const int64_t n_out = w->ne[1];
        const ggml_type_traits * traits = ggml_get_type_traits(w->type);
        GGML_ASSERT(traits->to_float != nullptr && x->type == GGML_TYPE_F32 && ggml_nelements(x) == n_in && ggml_is_contiguous(w) && ggml_is_contiguous(x));

        std::vector<uint8_t> w_data(ggml_nbytes(w));
        std::vector<float>   x_data(n_in);
        ggml_backend_tensor_get(w, w_data.data(), 0, w_data.size());
        ggml_backend_tensor_get(x, x_data.data(), 0, ggml_nbytes(x));

        const size_t       row_size = ggml_row_size(w->type, n_in);
        std::vector<float> row(n_in);
        std::vector<float> y(n_out);
        for (int64_t i = 0; i < n_out; ++i) {
            traits->to_float(w_data.data() + i*row_size, row.data(), n_in);
            double sum = 0.0;
            for (int64_t j = 0; j < n_in; ++j) {
                sum += (double) row[j]*x_data[j];
            }
            y[i] = sum;
        }
        return y;
    }

    // the key of a node to capture, empty for the others
    std::string get_proj_key(const ggml_tensor * t) {
        if (t->type != GGML_TYPE_F32) {
            return "";
        }
        // "Qcur-<layer>" and so on, not the views that take their names from it
        for (const char * prefix : { "Qcur-", "Kcur-", "Vcur-", "Rcur-" }) {
            const size_t n = strlen(prefix);
            if (strncmp(t->name, prefix, n) == 0) {
                return t->name[n] != '\0' && strspn(t->name + n, "0123456789") == strlen(t->name + n) ? t->name : "";
            }
        }
        // the sigmoid of the gate projection: a matmul of its own, or a view of the stacked matmul
        if (t->op == GGML_OP_UNARY && strcmp(ggml_op_desc(t), "SIGMOID") == 0) {
            const ggml_tensor * mm = t->src[0]->op == GGML_OP_MUL_MAT ? t->src[0] : t->src[0]->view_src;
            if (mm != nullptr && mm->op == GGML_OP_MUL_MAT) {
                const std::string weight = ggml_get_name(mm->src[0]);
                if (weight.find(".attn_gate.") != std::string::npos || weight.find(".attn_proj.merged") != std::string::npos) {
                    return "gate-" + std::to_string(n_gate++);
                }
            }
        }
        // the bias table minus the sinks: PAD -> MUL_MAT -> SUB
        if (t->op == GGML_OP_SUB && t->src[0]->op == GGML_OP_MUL_MAT && t->src[0]->src[0]->op == GGML_OP_PAD) {
            return "bias-" + std::to_string(n_bias++);
        }
        if (t->op == GGML_OP_MUL_MAT && strcmp(ggml_get_name(t->src[0]), "blk.0.attn_q.weight") == 0 && ggml_nelements(t->src[1]) == t->src[0]->ne[0]) {
            return "q0";
        }
        return "";
    }
};

// the ops of the decode of one batch in the order they run, with a K/V cache of type_kv
// capture: also the values of the named attention projections. The graph is then computed in pieces that end at them
static decode_trace trace_decode(llama_model * model, const std::vector<llama_token> & tokens, const ggml_type type_kv = GGML_TYPE_F16,
        const bool capture = false) {
    decode_trace trace;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx             = 0;
    ctx_params.n_threads         = 4;
    ctx_params.n_threads_batch   = 4;
    ctx_params.n_ubatch          = 64;
    ctx_params.type_k            = type_kv;
    ctx_params.type_v            = type_kv;
    ctx_params.cb_eval_user_data = &trace;
    ctx_params.cb_eval           = [](ggml_tensor * t, bool ask, void * user_data) {
        decode_trace & trace = *(decode_trace *) user_data;
        if (!ask) {
            // a projection that was asked for: read it and go on
            std::vector<float> & data = trace.proj_key == "q0" ? trace.q0 : trace.proj[trace.proj_key];
            data.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            if (trace.proj_key == "q0") {
                trace.q0_ref = decode_trace::mul_mat_ref(t->src[0], t->src[1]);
            }
            return true;
        }
        if (ask) {
            trace.nodes.push_back(t->op);
            trace.n_rel_exact += t->op == GGML_OP_MUL_MAT && strncmp(t->src[1]->name, "Rcur-", 5) == 0 && t->op_params[0] == GGML_PREC_F32_PEDANTIC;
            // the rows of a mix are a CONCAT, or a single norm: the K of an attention is neither
            auto is_mix_rows = [](const ggml_tensor * rows) { return rows->op == GGML_OP_CONCAT || rows->op == GGML_OP_RMS_NORM; };
            trace.n_mix       += t->op == GGML_OP_SOFT_MAX && t->src[0]->op == GGML_OP_MUL_MAT && is_mix_rows(t->src[0]->src[0]);
            trace.n_mix_exact += t->op == GGML_OP_MUL_MAT && t->op_params[0] == GGML_PREC_F32_PEDANTIC &&
                (is_mix_rows(t->src[0]) || t->src[1]->op == GGML_OP_SOFT_MAX);
            trace.n_q_pos     += t->op == GGML_OP_FLASH_ATTN_EXT_BANDED && t->src[7] == nullptr && t->src[8] != nullptr;
        }
        if (ask && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE) {
            std::string op = ggml_op_desc(t);
            if (t->op == GGML_OP_CONCAT) {
                op += std::to_string(t->op_params[0]);
            }
            trace.ops.push_back(op);

            const std::string suffix = ".merged";
            const std::string weight = t->op == GGML_OP_MUL_MAT ? ggml_get_name(t->src[0]) : "";
            if (!weight.empty()) {
                trace.weights.push_back(weight);
            }
            if (weight.size() > suffix.size() && weight.compare(weight.size() - suffix.size(), suffix.size(), suffix) == 0) {
                trace.merged.push_back(weight);
            }
        }
        trace.proj_key = trace.capture ? trace.get_proj_key(t) : "";
        return !trace.proj_key.empty();
    };

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    common_batch batch(lctx.get());
    for (size_t pos = 0; pos < tokens.size(); pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    trace = {};
    trace.capture = capture;
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
    return trace;
}

// the CUDA backend fuses the loop controllers by the exact order of their ops (ggml_cuda_match_loop_ctrl), so a change of the
// graph turns the fusion off without an error: count the chains. For a model on the CPU, which runs the ops in the order of the
// graph (Metal reorders them)
static int count_loop_ctrl_chains(llama_model * model, const std::vector<llama_token> & tokens, const bool merged) {
    const std::vector<std::string> ops = trace_decode(model, tokens).ops;

    const std::vector<std::string> chain = merged ?
        std::vector<std::string>{ "CONCAT1", "RMS_NORM", "MUL_MAT", "MUL_MAT", "TANH", "MUL", "SUB", "TANH", "MUL", "ADD" } :
        std::vector<std::string>{ "CONCAT0", "MUL_MAT", "MUL_MAT", "TANH", "MUL", "SUB", "MUL_MAT", "TANH", "MUL", "ADD" };

    int n_chains = 0;
    for (auto it = ops.begin(); (it = std::search(it, ops.end(), chain.begin(), chain.end())) != ops.end(); it += chain.size()) {
        n_chains++;
    }
    return n_chains;
}

// the CUDA backend fuses the relative-position bias of the dense attention only if its three nodes follow each other, views
// included (ggml_cuda_try_fuse_rel_bias): count them. For a model on the CPU, as above
static int count_rel_bias_chains(const std::vector<ggml_op> & nodes) {
    const std::vector<ggml_op> chain = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };

    int n_chains = 0;
    for (auto it = nodes.begin(); (it = std::search(it, nodes.end(), chain.begin(), chain.end())) != nodes.end(); it += chain.size()) {
        n_chains++;
    }
    return n_chains;
}

// the inkling2_loop loader merges the loop controls (4 per core layer) unless LLAMA_MERGED_CTRL_DISABLE is set
// returns -1 if the build may keep them separate on these devices
static int expected_merged_ctrl(const std::vector<ggml_backend_dev_t> & devs, const int n_ctrl) {
    const char * disable = getenv("LLAMA_MERGED_CTRL_DISABLE");
    if (disable && atoi(disable) != 0) {
        return 0;
    }
    const bool gpu = std::any_of(devs.begin(), devs.end(), is_gpu);
    // KleidiAI stores F32 weights in its own layout, which can not be merged
    return !gpu && strstr(llama_print_system_info(), "KLEIDIAI") != nullptr ? -1 : n_ctrl;
}

// the forms of the loop controller that the CUDA backend fuses, from its log (ggml_cuda_try_fuse_loop_ctrl), which has one line for
// each form in every backend context
enum loop_ctrl_fused_form {
    LOOP_CTRL_FUSED_QKV      = 1, // one token, merged weights: the q, k and v controls
    LOOP_CTRL_FUSED_FFN      = 2, // one token, merged weights: the ffn control
    LOOP_CTRL_FUSED_SEPARATE = 4, // separate weights
};

static int parse_loop_ctrl_fused(const char * text) {
    if (strstr(text, "loop controller fused") == nullptr) {
        return 0;
    }
    if (strstr(text, "separate weights") != nullptr) {
        return LOOP_CTRL_FUSED_SEPARATE;
    }
    return strstr(text, "one per controller") != nullptr ? LOOP_CTRL_FUSED_QKV : LOOP_CTRL_FUSED_FFN;
}

// the forms that must have been fused after a decode of one token and one of two, 0 if the fusion does not run on these devices
static int expected_loop_ctrl_fused(const std::vector<ggml_backend_dev_t> & devs, const bool merged) {
    for (const char * name : { "GGML_CUDA_DISABLE_LOOP_CTRL_FUSION", "GGML_CUDA_DISABLE_FUSION" }) {
        const char * disable = getenv(name);
        if (disable && atoi(disable) != 0) {
            return 0;
        }
    }
    if (devs.empty() || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(devs[0])), "CUDA") != 0) {
        return 0;
    }
    return merged ? LOOP_CTRL_FUSED_QKV | LOOP_CTRL_FUSED_FFN | LOOP_CTRL_FUSED_SEPARATE : LOOP_CTRL_FUSED_SEPARATE;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// sets a variable of the environment for the life of the object, nullptr: not set. Then it has its old value again
struct env_guard {
    const char * name;
    bool         was_set;
    std::string  old;
    env_guard(const char * name, const char * value) : name(name), was_set(getenv(name) != nullptr), old(was_set ? getenv(name) : "") {
        set_env(name, value);
    }
    ~env_guard() { set_env(name, was_set ? old.c_str() : nullptr); }
    env_guard(const env_guard &) = delete;
    env_guard & operator=(const env_guard &) = delete;
};

// whether LLAMA_KV_QPOS_DISABLE is set: no decode step takes the query position alone (llama_kv_cache::get_cells_are_pos)
static bool kv_qpos_disabled() {
    const char * disable = getenv("LLAMA_KV_QPOS_DISABLE");
    return disable && atoi(disable) != 0;
}

// whether the CUDA backend fuses the relative-position bias of the dense attention (ggml_cuda_try_fuse_rel_bias): not with these variables
static bool cuda_fuses_rel_bias() {
    for (const char * name : { "GGML_CUDA_DISABLE_REL_BIAS_FUSION", "GGML_CUDA_DISABLE_FUSION" }) {
        const char * disable = getenv(name);
        if (disable && atoi(disable) != 0) {
            return false;
        }
    }
    return true;
}

// what the log callback of test_backends collects for the checks of the Inkling 2 graph. The parts of the loader are from the last load,
// the forms are those seen since they were reset: a context of the CUDA backend logs each form once
struct inkling2_log {
    int  n_merged_ctrl   = -1;    // see llama_model_inkling2_loop::post_load_data
    int  n_stacked_attn  = -1;    // the layers with stacked attention projections, see llama_model_inkling2::post_load_data
    int  n_stacked_runs  = -1;    // and their stacks
    int  n_pass_msg      = 0;     // the layers whose messages are one mix, see llama_model_inkling2_loop::post_load_data
    int  loop_ctrl_fused = 0;     // see loop_ctrl_fused_form
    bool rel_bias_fused  = false; // the first relative-position bias (ggml_cuda_try_fuse_rel_bias)
    bool kernel_q4       = false; // the first run of the banded decode kernel for one token over q4_0 K and V (fattn_banded_vec_launch)
    int  kv_store_fused  = 0;     // see kv_store_fused_form
    int  depth_mix_fused = 0;     // see depth_mix_fused_form
};

// the compute capability of a CUDA device, 890 for 8.9, 0 for other devices: the launch counter of a kernel returns it too
static int cuda_compute_capability(ggml_backend_dev_t dev) {
    typedef uint64_t (*launches_t)(ggml_backend_dev_t dev, int * cc);
    launches_t launches_fn = (launches_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_moe_vec_small_k_launches");
    int cc = 0;
    if (launches_fn) {
        launches_fn(dev, &cc);
    }
    return cc;
}

// whether the loader stacks the Q8_0 attention projections of every layer on CUDA
static bool stacks_attn() {
    const char * disable = getenv("LLAMA_STACKED_ATTN_DISABLE");
    return !disable || atoi(disable) == 0;
}

// what the loader stacks where it stacks: runs of two or more neighbours in Q8_0. The matmuls are those of one token
struct attn_stacks {
    int n_layer  = 0; // the layers of the file with a stack
    int n_run    = 0; // the stacks of these layers
    int n_matmul = 0; // the matmuls of a stack, over the visits of the layers
    int n_single = 0; // the matmuls of a single projection
};

// split: the K projection of block 1 is in another buffer
static attn_stacks expected_attn_stacks(const llm_arch arch, const bool looped, const attn_types types, const bool split = false) {
    // the layers of the file and their visits, see get_gguf_ctx: those after the first layer have the later visits
    const int n_layer = arch == LLM_ARCH_INKLING2_LOOP ? 4 : 3;
    const int n_visit = arch == LLM_ARCH_INKLING2_LOOP ? 6 : looped ? 4 : 3;
    // a later visit has the three inputs as one tensor only with merged loop controls
    const char * no_merged_ctrl = getenv("LLAMA_MERGED_CTRL_DISABLE");
    const bool   later_kv       = !no_merged_ctrl || atoi(no_merged_ctrl) == 0;

    attn_stacks res;
    for (int il = 0; il < n_layer; ++il) {
        const bool later = il >= 1 && il <= n_visit - n_layer;
        int  n_run  = 0;
        int  len    = 0;
        bool has_kv = false;
        auto end_run = [&]() {
            n_run += len > 1;
            for (int visit = 0; visit < (later ? 2 : 1); ++visit) {
                const bool stacked = len > 1 && (visit == 0 || later_kv || !has_kv);
                res.n_matmul += stacked;
                res.n_single += stacked ? 0 : len;
            }
            len    = 0;
            has_kv = false;
        };
        for (const std::string name : { "attn_q", "attn_gate", "attn_k", "attn_v", "attn_rel", "attn_sink_proj" }) {
            const bool separate = get_attn_type(types, il, name) != GGML_TYPE_Q8_0 || (split && il == 1 && name == "attn_k");
            if (separate) {
                end_run();
            }
            len++;
            has_kv |= name == "attn_k" || name == "attn_v";
            if (separate) {
                end_run();
            }
        }
        end_run();
        res.n_run   += n_run;
        res.n_layer += n_run > 0;
    }
    return res;
}

// the stacks must be there on CUDA. The CPU has none (check_stacked_attn)
static std::string check_is_stacked(const llm_arch arch, const bool looped, const bool cuda, const attn_types types, const inkling2_log & log) {
    const attn_stacks expected = cuda && stacks_attn() ? expected_attn_stacks(arch, looped, types) : attn_stacks{};
    return log.n_stacked_attn == expected.n_layer && log.n_stacked_runs == expected.n_run ? "" :
        std::to_string(log.n_stacked_attn) + " layers stacked in " + std::to_string(log.n_stacked_runs) + " runs, not " +
        std::to_string(expected.n_layer) + " in " + std::to_string(expected.n_run);
}

// Inkling 2 with Q8_0 attention projections: on CUDA and Metal the loader stacks those of a layer (llama_model_inkling2::post_load_data)
// and a single token takes one matmul for the six, or for each run of neighbours in Q8_0 (types: ATTN_MIXED). log: filled by the log
// callback at each load. Returns what is wrong, empty if nothing
// The logits do not show a projection that is read from the wrong column or row of the stack (the test model attends almost
// evenly, whatever Q and K are), so the projections that the graph names are compared too
static std::string check_stacked_attn(const llm_arch arch, const bool looped, const std::vector<ggml_backend_dev_t> & devs, const bool cuda,
        const std::vector<llama_token> & tokens, const size_t seed, const float stdev, const attn_types types, inkling2_log & log, const bool verbose) {
    const char * env = "LLAMA_STACKED_ATTN_DISABLE";
    if (getenv(env) != nullptr) {
        return "";
    }
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, looped, types);

    // the layers of the file and their visits, see get_gguf_ctx
    const int n_layer = arch == LLM_ARCH_INKLING2_LOOP ? 4 : 3;
    const int n_visit = arch == LLM_ARCH_INKLING2_LOOP ? 6 : looped ? 4 : 3;

    const llama_model_tensor_buft_override split_overrides[] = {
        { "blk\\.1\\.attn_k\\.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<float> ref_batch;
    std::vector<float> ref_single;
    std::map<std::string, std::vector<float>> ref_proj;
    // CUDA rounds the activations of several columns of a Q8_0 matmul to 8 bits, and those of a single column too, except on NVIDIA
    // compute capability 10.0 and above, where a single column keeps F32 activations (ggml_cuda_should_use_mmvq_f32). Only there the
    // stack of three columns is a coarser computation than the separate matmuls. The test cannot ask for the compute capability:
    // it compares the Q projection of the first layer (one column) with the same product computed here with F32 activations.
    // 8-bit activations are off by about 1e-5 (the CPU backend rounds them too, it is no reference)
    bool coarse_stack = false;
    enum { SEPARATE, STACKED, SPLIT };
    for (const int mode : { SEPARATE, STACKED, SPLIT }) {
        const std::string name = mode == SEPARATE ? "separate" : mode == STACKED ? "stacked" : "split";

        log.n_stacked_attn = -1;
        log.n_stacked_runs = -1;
        std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx;
        {
            const env_guard guard(env, mode == SEPARATE ? "1" : nullptr);
            model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, false, mode == SPLIT ? split_overrides : nullptr);
        }

        // split: a weight of block 1 (full attention, looped) in another buffer ends the run before it
        attn_stacks expected = expected_attn_stacks(arch, looped, types, mode == SPLIT);
        if (mode == SEPARATE) {
            expected = { 0, 0, 0, 6*n_visit };
        }
        if (log.n_stacked_attn != expected.n_layer || log.n_stacked_runs != expected.n_run) {
            return name + ": " + std::to_string(log.n_stacked_attn) + " layers stacked in " + std::to_string(log.n_stacked_runs) + " runs, not " +
                std::to_string(expected.n_layer) + " in " + std::to_string(expected.n_run);
        }

        const std::vector<float> batch  = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        const std::vector<float> single = get_logits_single_token(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        const decode_trace trace = trace_decode(model_and_ctx.first.get(), { tokens[0] }, GGML_TYPE_F16, true);
        const std::map<std::string, std::vector<float>> & proj = trace.proj;
        if (mode == SEPARATE) {
            ref_batch  = batch;
            ref_single = single;
            ref_proj   = proj;

            if ((int) proj.size() != 6*n_visit || trace.q0.empty() || trace.q0.size() != trace.q0_ref.size()) {
                return name + ": " + std::to_string(proj.size()) + " projections found, not " + std::to_string(6*n_visit) +
                    (trace.q0.empty() ? ", and no Q projection of the first layer" : "");
            }
            const double nmse_q0 = nmse(trace.q0_ref, trace.q0);
            coarse_stack = cuda && nmse_q0 < 1e-9;
            if (verbose) {
                LOG("\ncheck_stacked_attn: %s, one Q8_0 column against F32 activations: NMSE %.2e, %s\n", attn_types_name(types), nmse_q0,
                        coarse_stack ? "a stack of three columns is coarser" : cuda ? "a stack is the same computation" : "not CUDA");
            }
        }
        // the same dot products on the same device, but for the matmul that runs on the CPU, and for a coarse stack (one token)
        const double nmse_max    = mode == SPLIT ? 1e-4 : 1e-7;
        const double nmse_batch  = nmse(ref_batch,  batch);
        const double nmse_single = nmse(ref_single, single);
        if (!(nmse_batch <= nmse_max) || !(nmse_single <= (coarse_stack ? 1e-4 : nmse_max)) || !(nmse(batch, single) <= 1e-4)) {
            char buf[128];
            snprintf(buf, sizeof(buf), ": NMSE batch %.2e, single %.2e, single vs. batch %.2e", nmse_batch, nmse_single, nmse(batch, single));
            return name + buf;
        }

        // each projection of the first token. A projection from the wrong column or row of the stack is off by 1e-2 or more.
        // The same dot products give 1e-13 (Metal), and up to 1e-8 after a layer whose F16 K/V cache rounded a value the other way
        // split: the K projection of block 1 comes from the CPU (Metal: NMSE 4e-5 to 9e-5)
        const double nmse_proj_max = mode == SPLIT || coarse_stack ? 1e-3 : 1e-6;
        if (proj.size() != ref_proj.size()) {
            return name + ": " + std::to_string(proj.size()) + " projections found, not " + std::to_string(ref_proj.size());
        }
        // the one that is off most: the others follow from it
        std::string proj_worst;
        double      nmse_worst = 0.0;
        for (const auto & [proj_name, values] : proj) {
            const auto ref = ref_proj.find(proj_name);
            const double nmse_proj = ref != ref_proj.end() && ref->second.size() == values.size() ? nmse(ref->second, values) : INFINITY;
            if (!(nmse_proj <= nmse_worst)) {
                proj_worst = proj_name;
                nmse_worst = nmse_proj;
            }
        }
        if (!(nmse_worst <= nmse_proj_max)) {
            char buf[64];
            snprintf(buf, sizeof(buf), ": NMSE %.2e", nmse_worst);
            return name + ", " + proj_worst + buf;
        }

        // the matmuls of the graph: one per visit for each run and for each other projection
        int n_matmul_stack    = 0;
        int n_matmul_separate = 0;
        for (const std::string & weight : trace_decode(model_and_ctx.first.get(), { tokens[0] }).weights) {
            if (weight.find(".attn_proj.merged") != std::string::npos) {
                n_matmul_stack++;
            }
            for (const char * name : { "attn_q", "attn_gate", "attn_k", "attn_v", "attn_rel", "attn_sink_proj" }) {
                for (int il = 0; il < n_layer; ++il) {
                    n_matmul_separate += weight == "blk." + std::to_string(il) + "." + name + ".weight";
                }
            }
        }
        if (n_matmul_stack != expected.n_matmul || n_matmul_separate != expected.n_single) {
            return name + ": " + std::to_string(n_matmul_stack) + " stacked and " + std::to_string(n_matmul_separate) + " separate matmuls, not " +
                std::to_string(expected.n_matmul) + " and " + std::to_string(expected.n_single);
        }
    }
    return "";
}

// One attention op of a run of check_kv_q4: what the backend computed, and the same computed here from the inputs of the op.
// For a query and a head, over the cells that the mask (or the causal op) leaves:
//   weight = exp(scale*Q.K + mask + bias), out = sum(weight*V)/(exp(sink) + sum(weight))
// - FLASH_ATTN_EXT: bias = table[indices[cell, query], head, query] (ggml_flash_attn_ext_add_indexed_bias), or none: it is in the mask
// - FLASH_ATTN_EXT_BANDED: bias = rel[distance, head, query] for 0 <= distance < extent, the distance from the positions of the
//   cells if the op has them, else from the cell numbers and the position of the query if the op has that, else from the cell
//   numbers with the queries at the last cells; a causal op takes no cell at a negative distance (ggml.h)
// K and V are read as the cache holds them: a quantized row has the values that every kernel reads. The sums are in double, so
// "exact" has none of what the kernels round: the CPU kernels and the dense one-query CUDA kernel quantize Q to 8 bits for a
// quantized K, the dense CUDA kernel for several queries reads an F16 copy of K and V and sums in half precision (fattn-vec.cuh,
// fattn-tile.cuh)
struct kv_q4_attn {
    bool               banded = false;
    char               form   = '-';  // banded: see banded_form
    std::vector<float> out;   // [n_embd_head, n_head, n_tokens], what "kqv_out-<layer>" names
    std::vector<float> exact; // the same from the inputs; empty: an op that is not one of the forms above
    std::vector<float> q;     // the queries as the op got them
    std::vector<float> bias;  // [n_kv, n_head, n_tokens]: mask + bias - sink, -inf for a cell that is not taken
    double             rel_err = -1.0; // banded: how far its bias is from the product of the table and Rcur in double, see rel_exact_err
    bool               rel_f32 = false; // banded: whether that product is asked to be exact FP32 (GGML_PREC_F32_PEDANTIC)
    uint64_t           kv_hash = 0;    // of the bytes of K and V as the op read them (FNV-1a)

    // what a FLASH_ATTN_EXT_BANDED has besides K, V, Q, the bias and the sinks:
    // 'p': the positions of the cells and of the queries, 'q': the position of the query only, and no mask but the causal flag,
    // 'm': a mask and cell distances, '?': anything else
    static char banded_form(const ggml_tensor * op) {
        const bool causal = ((const int32_t *) op->op_params)[6] != 0;
        if (op->src[7] != nullptr && op->src[8] != nullptr) {
            return 'p';
        }
        if (op->src[7] == nullptr && op->src[8] != nullptr && op->src[3] == nullptr && causal) {
            return 'q';
        }
        return op->src[7] == nullptr && op->src[8] == nullptr && op->src[3] != nullptr && !causal ? 'm' : '?';
    }

    static std::vector<uint8_t> bytes(const ggml_tensor * t) {
        std::vector<uint8_t> data(ggml_nbytes(t));
        ggml_backend_tensor_get(t, data.data(), 0, data.size());
        return data;
    }

    // the rows of K or V as floats, [n_embd_head, n_head_kv, n_kv]; hash: updated with their bytes
    static std::vector<float> rows(const ggml_tensor * t, uint64_t & hash) {
        const std::vector<uint8_t> data = bytes(t);
        const ggml_type_traits * traits = ggml_get_type_traits(t->type);
        const size_t row_size = ggml_row_size(t->type, t->ne[0]);
        std::vector<float> res(t->ne[0]*t->ne[1]*t->ne[2]);
        for (int64_t c = 0; c < t->ne[1]; c++) {
            for (int64_t g = 0; g < t->ne[2]; g++) {
                const uint8_t * src = data.data() + c*t->nb[1] + g*t->nb[2];
                float         * dst = res.data() + (c*t->ne[2] + g)*t->ne[0];
                if (traits->to_float != nullptr) {
                    traits->to_float(src, dst, t->ne[0]);
                } else {
                    memcpy(dst, src, t->ne[0]*sizeof(float));
                }
                for (size_t i = 0; i < row_size; i++) {
                    hash = (hash ^ src[i])*0x100000001b3ull;
                }
            }
        }
        return res;
    }

    template <typename T>
    static T at(const std::vector<uint8_t> & data, const size_t offset) {
        T value;
        GGML_ASSERT(offset + sizeof(T) <= data.size());
        memcpy(&value, data.data() + offset, sizeof(T));
        return value;
    }

    // mul: the MUL_MAT of the bias table [n_relative, n_rows] and Rcur [n_relative, n_head (x n_tokens), ...] that has just run
    // returns the largest difference to the same product in double, -1 for other shapes
    // (the bias of the banded attention is a plain MUL_MAT. The CUDA backend gives it to its float vector kernel if it has 64
    // rows or more and 8 columns or less, else to cuBLAS, whose handle allows TF32: ggml_cuda_mul_mat, cublas_handle(). TF32
    // moved the bias of this test by 2e-3 to 5e-3 on an RTX 4070, so the graph asks for exact FP32)
    static double rel_exact_err(const ggml_tensor * mul) {
        const ggml_tensor * w = mul->src[0];
        const ggml_tensor * r = mul->src[1];
        if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->ne[0] != r->ne[0] || w->ne[2]*w->ne[3] != 1 ||
                r->ne[3] != 1 || mul->ne[0] != w->ne[1] || mul->ne[1] != r->ne[1] || mul->ne[2] != r->ne[2] || !ggml_is_contiguous(mul)) {
            return -1.0;
        }
        const std::vector<uint8_t> w_data = bytes(w);
        const std::vector<uint8_t> r_data = bytes(r);
        const std::vector<uint8_t> y_data = bytes(mul);
        double err = 0.0;
        for (int64_t it = 0; it < r->ne[2]; it++) {
            for (int64_t ih = 0; ih < r->ne[1]; ih++) {
                for (int64_t row = 0; row < w->ne[1]; row++) {
                    double sum = 0.0;
                    for (int64_t i = 0; i < w->ne[0]; i++) {
                        sum += (double) at<float>(w_data, i*w->nb[0] + row*w->nb[1])*at<float>(r_data, i*r->nb[0] + ih*r->nb[1] + it*r->nb[2]);
                    }
                    err = std::max(err, fabs(sum - at<float>(y_data, row*mul->nb[0] + ih*mul->nb[1] + it*mul->nb[2])));
                }
            }
        }
        return err;
    }

    // op: a FLASH_ATTN_EXT or FLASH_ATTN_EXT_BANDED node that has just run, so that its inputs are still what it read
    static kv_q4_attn read(const ggml_tensor * op) {
        const ggml_tensor * q     = op->src[0];
        const ggml_tensor * k     = op->src[1];
        const ggml_tensor * v     = op->src[2];
        const ggml_tensor * mask  = op->src[3];
        const ggml_tensor * sinks = op->src[4];

        kv_q4_attn res;
        res.banded = op->op == GGML_OP_FLASH_ATTN_EXT_BANDED;
        res.form   = res.banded ? banded_form(op) : '-';
        res.out.resize(ggml_nelements(op));
        ggml_backend_tensor_get(op, res.out.data(), 0, ggml_nbytes(op));

        // the bias of the dense op, and of the banded one with its positions and its causal flag (op parameter 6, ggml-impl.h)
        const ggml_tensor * table   = res.banded ? nullptr : op->src[6];
        const ggml_tensor * indices = res.banded ? nullptr : op->src[7];
        const ggml_tensor * rel     = res.banded ? op->src[6] : nullptr;
        const ggml_tensor * k_pos   = res.banded ? op->src[7] : nullptr;
        const ggml_tensor * q_pos   = res.banded ? op->src[8] : nullptr;
        const bool          causal  = res.banded && ((const int32_t *) op->op_params)[6] != 0;

        // scale, ALiBi bias, soft cap
        const float * params = (const float *) op->op_params;

        const int64_t n_embd_head = q->ne[0];
        const int64_t n_tokens    = q->ne[1];
        const int64_t n_head      = q->ne[2];
        const int64_t n_kv        = k->ne[1];
        const int64_t n_head_kv   = k->ne[2];
        const bool    known       = q->type == GGML_TYPE_F32 && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1 && op->src[5] == nullptr &&
            k->ne[0] == n_embd_head && v->ne[0] == n_embd_head && v->ne[1] == n_kv && v->ne[2] == n_head_kv && n_head % n_head_kv == 0 &&
            (k->type == GGML_TYPE_F32 || ggml_get_type_traits(k->type)->to_float != nullptr) &&
            (v->type == GGML_TYPE_F32 || ggml_get_type_traits(v->type)->to_float != nullptr) &&
            params[1] == 0.0f && params[2] == 0.0f &&
            (mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->ne[0] == n_kv && mask->ne[1] >= n_tokens && mask->ne[3] == 1)) &&
            (sinks == nullptr || sinks->type == GGML_TYPE_F32) &&
            (res.banded ? rel != nullptr && rel->type == GGML_TYPE_F32 && rel->ne[3] == 1 && (k_pos == nullptr || q_pos != nullptr) &&
                          (k_pos == nullptr || (k_pos->type == GGML_TYPE_I32 && k_pos->ne[1] == 1)) &&
                          (q_pos == nullptr || (q_pos->type == GGML_TYPE_I32 && q_pos->ne[1] == 1))
                        : (table == nullptr) == (indices == nullptr) &&
                          (table == nullptr || (table->type == GGML_TYPE_F32 && indices->type == GGML_TYPE_I32)));
        if (!known) {
            return res;
        }

        const std::vector<uint8_t> q_data     = bytes(q);
        res.kv_hash = 0xcbf29ce484222325ull;
        const std::vector<float>   k_rows     = rows(k, res.kv_hash);
        const std::vector<float>   v_rows     = rows(v, res.kv_hash);
        const std::vector<uint8_t> mask_data  = mask  ? bytes(mask)  : std::vector<uint8_t>();
        const std::vector<uint8_t> sink_data  = sinks ? bytes(sinks) : std::vector<uint8_t>();
        const std::vector<uint8_t> bias_data  = res.banded ? bytes(rel) : table ? bytes(table) : std::vector<uint8_t>();
        const std::vector<uint8_t> index_data = indices ? bytes(indices) : std::vector<uint8_t>();
        const std::vector<uint8_t> k_pos_data = k_pos ? bytes(k_pos) : std::vector<uint8_t>();
        const std::vector<uint8_t> q_pos_data = q_pos ? bytes(q_pos) : std::vector<uint8_t>();

        res.exact.resize(res.out.size());
        res.q.resize(n_embd_head*n_head*n_tokens);
        res.bias.resize(n_kv*n_head*n_tokens);

        std::vector<double> logit(n_kv);
        std::vector<double> sum_v(n_embd_head);
        for (int64_t iq = 0; iq < n_tokens; iq++) {
            for (int64_t ih = 0; ih < n_head; ih++) {
                const int64_t ig    = ih/(n_head/n_head_kv);
                float       * q_row = res.q.data() + (iq*n_head + ih)*n_embd_head;
                memcpy(q_row, q_data.data() + iq*q->nb[1] + ih*q->nb[2], n_embd_head*sizeof(float));

                const bool   has_sink = sinks != nullptr;
                const double sink     = has_sink ? at<float>(sink_data, ih*sinks->nb[0] + (sinks->ne[1] > 1 ? iq*sinks->nb[1] : 0)) : 0.0;

                double logit_max = has_sink ? sink : -INFINITY;
                for (int64_t ic = 0; ic < n_kv; ic++) {
                    double add = mask ? ggml_fp16_to_fp32(at<ggml_fp16_t>(mask_data, ic*mask->nb[0] + iq*mask->nb[1] + (ih % mask->ne[2])*mask->nb[2])) : 0.0;
                    if (res.banded) {
                        int64_t dist = iq + (n_kv - n_tokens) - ic;
                        if (k_pos) {
                            const int32_t pos = at<int32_t>(k_pos_data, ic*k_pos->nb[0]);
                            dist = pos < 0 ? -1 : (int64_t) at<int32_t>(q_pos_data, iq*q_pos->nb[0]) - pos;
                        } else if (q_pos) {
                            dist = (int64_t) at<int32_t>(q_pos_data, iq*q_pos->nb[0]) - ic;
                        }
                        if (causal && dist < 0) {
                            add = -INFINITY;
                        } else if (dist >= 0 && dist < rel->ne[0]) {
                            add += at<float>(bias_data, dist*rel->nb[0] + ih*rel->nb[1] + iq*rel->nb[2]);
                        }
                    } else if (table) {
                        const int32_t bin = at<int32_t>(index_data, ic*indices->nb[0] + iq*indices->nb[1]);
                        GGML_ASSERT(bin >= 0 && bin < table->ne[0]);
                        add += at<float>(bias_data, bin*table->nb[0] + ih*table->nb[1] + iq*table->nb[2]);
                    }
                    res.bias[(iq*n_head + ih)*n_kv + ic] = add - sink;

                    logit[ic] = -INFINITY;
                    if (add != -INFINITY) {
                        const float * k_row = k_rows.data() + (ic*n_head_kv + ig)*n_embd_head;
                        double kq = 0.0;
                        for (int64_t i = 0; i < n_embd_head; i++) {
                            kq += (double) q_row[i]*k_row[i];
                        }
                        logit[ic] = params[0]*kq + add;
                        logit_max = std::max(logit_max, logit[ic]);
                    }
                }

                double sum = has_sink ? exp(sink - logit_max) : 0.0;
                std::fill(sum_v.begin(), sum_v.end(), 0.0);
                for (int64_t ic = 0; ic < n_kv; ic++) {
                    if (logit[ic] == -INFINITY) {
                        continue;
                    }
                    const double  weight = exp(logit[ic] - logit_max);
                    const float * v_row  = v_rows.data() + (ic*n_head_kv + ig)*n_embd_head;
                    sum += weight;
                    for (int64_t i = 0; i < n_embd_head; i++) {
                        sum_v[i] += weight*v_row[i];
                    }
                }
                for (int64_t i = 0; i < n_embd_head; i++) {
                    res.exact[(iq*n_head + ih)*n_embd_head + i] = sum > 0.0 ? sum_v[i]/sum : 0.0;
                }
            }
        }
        return res;
    }
};

// one run of check_kv_q4: the generation after a prompt, batch by batch
struct kv_q4_run {
    typedef std::map<std::string, std::vector<uint8_t>> memory_t;

    struct batch_t {
        std::vector<float>                logits;
        std::map<std::string, kv_q4_attn> attn;        // the attention ops by the layer of "kqv_out-<layer>"
        std::vector<std::string>          attn_layers; // their layers, in the order they ran
        memory_t                          memory;      // the tensors of the memory by name, after the batch
    };
    std::vector<batch_t> batches;

    size_t n_bytes_token = 0;     // at most what one token stores in the quantized K and V
    int    n_banded      = 0;     // the attention ops of the generation
    int    n_dense       = 0;
    bool   generating    = false;

    const ggml_tensor * op_read = nullptr; // the attention op that ran last, until the graph names its output
    kv_q4_attn          attn_read;
    const ggml_tensor * rel_read = nullptr; // the bias product of a banded attention that ran last
    double              rel_err  = -1.0;
    bool                rel_f32  = false;
    std::string         error;             // an attention output that is not the output of the op before it

    // "kqv_out-<layer>", not the views that take their names from it
    static bool is_attn_out(const ggml_tensor * t) {
        const size_t n = strlen("kqv_out-");
        return strncmp(t->name, "kqv_out-", n) == 0 && t->name[n] != '\0' && strspn(t->name + n, "0123456789") == strlen(t->name + n);
    }

    // whether the K and V of a layer, which its attention reads, have the same bytes in two memories
    // their names: "cache_k_l<layer>" and "cache_v_l<layer>", with a tag of the cache before the k or v and " (view)" behind
    static bool same_kv(const memory_t & a, const memory_t & b, const std::string & layer) {
        bool found = false;
        for (const auto & [name, data] : a) {
            const std::string base = name.substr(0, name.find(' '));
            const bool is_kv = base.rfind("cache_", 0) == 0 && base.size() > layer.size() + 3 &&
                (base.compare(base.size() - layer.size() - 3, std::string::npos, "k_l" + layer) == 0 ||
                 base.compare(base.size() - layer.size() - 3, std::string::npos, "v_l" + layer) == 0);
            if (!is_kv) {
                continue;
            }
            const auto it = b.find(name);
            if (it == b.end() || it->second != data) {
                return false;
            }
            found = true;
        }
        return found;
    }
};

// the first n_prompt tokens as one batch, a hole of n_hole positions in it with the positions behind the hole shifted down
// (0: none), then the other tokens in batches of n_batch tokens
// sync: after each batch the memory takes the bytes that this run had after the same batch, so that the next batch starts from them
static kv_q4_run run_kv_q4(llama_model * model, const std::vector<llama_token> & tokens, const uint32_t n_prompt, const uint32_t n_batch,
        const uint32_t n_hole, const kv_q4_run * sync) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    kv_q4_run run;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx             = 0;
    ctx_params.n_threads         = 4;
    ctx_params.n_threads_batch   = 4;
    ctx_params.n_ubatch          = 64;
    ctx_params.type_k            = GGML_TYPE_Q4_0;
    ctx_params.type_v            = GGML_TYPE_Q4_0;
    ctx_params.cb_eval_user_data = &run;
    ctx_params.cb_eval           = [](ggml_tensor * t, bool ask, void * user_data) {
        kv_q4_run & run = *(kv_q4_run *) user_data;
        if (!run.generating) {
            return !ask;
        }
        // the bias of a banded attention: table . Rcur. Not the one of a dense attention (PAD -> MUL_MAT -> SUB): the CUDA backend
        // fuses those three nodes only if they run together
        const bool is_rel = t->op == GGML_OP_MUL_MAT && t->src[0]->op != GGML_OP_PAD && strncmp(t->src[1]->name, "Rcur-", 5) == 0;
        if (!ask && is_rel) {
            run.rel_err  = kv_q4_attn::rel_exact_err(t);
            run.rel_f32  = t->op_params[0] == GGML_PREC_F32_PEDANTIC; // ggml_prec_set_acc
            run.rel_read = t;
            return true;
        }
        if (!ask) {
            // an attention op that was asked for: read it with its inputs and go on
            run.attn_read = kv_q4_attn::read(t);
            run.op_read   = t;
            if (t->op == GGML_OP_FLASH_ATTN_EXT_BANDED && run.rel_read != nullptr && (t->src[6] == run.rel_read || t->src[6]->view_src == run.rel_read)) {
                run.attn_read.rel_err = run.rel_err;
                run.attn_read.rel_f32 = run.rel_f32;
            }
            run.rel_read = nullptr;
            return true;
        }
        if (is_rel || t->op == GGML_OP_FLASH_ATTN_EXT_BANDED || t->op == GGML_OP_FLASH_ATTN_EXT) {
            run.n_banded += t->op == GGML_OP_FLASH_ATTN_EXT_BANDED;
            run.n_dense  += t->op == GGML_OP_FLASH_ATTN_EXT;
            return true;
        }
        if (t->type == GGML_TYPE_F32 && kv_q4_run::is_attn_out(t)) {
            // the name of the output of that op: a view of it
            kv_q4_run::batch_t & batch = run.batches.back();
            const std::string    layer = t->name + strlen("kqv_out-");
            if (run.op_read == nullptr || t->view_src != run.op_read || batch.attn.count(layer) != 0) {
                run.error = std::string(t->name) + " is not the output of one attention op";
            } else {
                batch.attn[layer] = std::move(run.attn_read);
                batch.attn_layers.push_back(layer);
            }
            run.op_read = nullptr;
        }
        return false;
    };
    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_prompt; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
    if (n_hole > 0) {
        const llama_pos p0 = n_prompt/3;
        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, p0, p0 + n_hole)) {
            throw std::runtime_error("failed to remove tokens");
        }
        llama_memory_seq_add(llama_get_memory(lctx.get()), 0, p0 + n_hole, -1, -(llama_pos) n_hole);
    }

    run.generating = true;
    for (uint32_t i0 = n_prompt; i0 < tokens.size(); i0 += n_batch) {
        const uint32_t n = std::min<uint32_t>(n_batch, tokens.size() - i0);
        run.batches.emplace_back();
        batch.clear();
        for (uint32_t i = 0; i < n; i++) {
            batch.add(tokens[i0 + i], i0 + i - n_hole, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
        if (!run.error.empty()) {
            throw std::runtime_error(run.error);
        }
        kv_q4_run::batch_t & cur = run.batches.back();
        for (uint32_t i = 0; i < n; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx.get(), i);
            cur.logits.insert(cur.logits.end(), logits_ith, logits_ith + n_vocab);
        }

        size_t n_bytes = 0;
        for (ggml_tensor * t : llama_memory_get_tensors(llama_get_memory(lctx.get()))) {
            std::vector<uint8_t> & data = cur.memory[ggml_get_name(t)];
            data.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, data.data(), 0, data.size());
            if (ggml_is_quantized(t->type)) {
                n_bytes += data.size();
            }
            if (sync != nullptr && run.batches.size() <= sync->batches.size()) {
                const kv_q4_run::memory_t & memory = sync->batches[run.batches.size() - 1].memory;
                const auto it = memory.find(ggml_get_name(t));
                if (it != memory.end() && it->second.size() == data.size()) {
                    ggml_backend_tensor_set(t, it->second.data(), 0, it->second.size());
                }
            }
        }
        run.n_bytes_token = n_bytes/llama_n_ctx(lctx.get()) + 1;
    }
    run.generating = false;
    return run;
}

// Inkling 2 with q4_0 K and V, heads of size 128 and 3 Q heads per K/V head, on CUDA or on the CPU:
// - a decode step takes the banded attention in the full-attention layers from LLAMA_INKLING_BANDED_Q4_MIN_KV cells on
// - a ubatch of 4 tokens takes the banded attention in every layer when the F16 copy of the cache, which the dense attention makes
//   on CUDA, is over LLAMA_INKLING_DENSE_COPY_MAX_MIB
// Both are choices for layers on CUDA. On the CPU they are made with LLAMA_INKLING_AS_CUDA, which tests the graph without a CUDA device.
// The banded path must give what the dense one gives, token by token over one reused graph, with the cells in the order of the
// positions and also after a hole and a context shift (the banded attention then takes the positions of the cells).
//
// The paths are compared over the last tokens, after a prompt that fills the memory in the same way for both. Their outputs are
// not compared with each other: the kernels do not round alike (kv_q4_attn), and a q4_0 store turns a difference of the last bits
// into a whole quantization step now and then (in a quant, or in the scale of a block), which moves the logits by up to 5e-4,
// more than a missing sink does. Each attention op is compared with its exact value instead, the value that its own inputs give in
// double precision (kv_q4_attn):
// - a banded op must give its exact value to nmse_kernel: the kernel computes what the graph asked for
// - the bias of a banded op, the product of the table and Rcur, must be asked to be exact FP32 and be the product in double to
//   rel_max. LLAMA_INKLING_BANDED_BIAS_TF32=n takes the request from batches of n tokens or more: then it must not be asked,
//   and on CUDA, where cuBLAS takes it with TF32, it is only printed and the exact values below get a sanity limit
// - the two ops of a layer must take the same cells, whatever the values are
// - if the K and V of the layer and of the layers that ran before it in the batch have the same bytes in both runs, the two ops
//   must have the same mask + bias - sink in each cell to bias_max. And if the outputs of the layers before it are also the same to
//   nmse_close, so that the two ops got their inputs from the same values, their exact values must agree to nmse_exact: the graphs
//   asked for the same attention. The first banded attention of every batch must qualify: before it both graphs run the same ops on
//   the same bytes, on CUDA too. The later ones may not, a rounding difference can change a quant of their K and V
// - the logits must match to nmse_logits, nmse_logits_q or nmse_logits_cuda. On the CPU that is below what a bias at a wrong distance
//   gives, on CUDA only a backstop for larger errors: the checks above find a wrong distance there
// - after each batch the banded run takes the memory of the dense one, so that every batch starts from the same bytes
// kernel_q4: set by the log callback when the CUDA decode kernel runs for one token over q4_0 K and V, once in each context
// returns what is wrong, empty if nothing
static std::string check_kv_q4(const llm_arch arch, const bool looped, const std::vector<ggml_backend_dev_t> & devs, const bool cuda,
        const std::vector<llama_token> & tokens, const size_t seed, const float stdev, bool & kernel_q4, const bool verbose) {
    const char * env_min_kv  = "LLAMA_INKLING_BANDED_Q4_MIN_KV";
    const char * env_as_cuda = "LLAMA_INKLING_AS_CUDA";
    const char * env_copy    = "LLAMA_INKLING_DENSE_COPY_MAX_MIB";
    // the user chose the paths
    for (const char * name : { env_min_kv, env_as_cuda, env_copy, "LLAMA_INKLING_DENSE_NMAX", "LLAMA_INKLING_DENSE_KV_MAX", "LLAMA_INKLING_BANDED_POS",
            "LLAMA_INKLING_BANDED_CAUSAL" }) {
        if (getenv(name) != nullptr) {
            LOG("\ncheck_kv_q4: skipped, %s is set and chooses the attention paths\n", name);
            return "";
        }
    }
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, looped, ATTN_F32, true);
    // a large bias and large sinks, so that the logits show them too
    llama_model_ptr  model    = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, nullptr, 400.0f, 16.0f);

    // the visits of the full-attention layers and of all layers, see get_gguf_ctx
    const int n_full  = arch == LLM_ARCH_INKLING2_LOOP ? 3 : looped ? 2 : 1;
    const int n_visit = arch == LLM_ARCH_INKLING2_LOOP ? 6 : looped ? 4 : 3;

    // The test model: K.Q is below 0.01, the bias is within 5 and the sinks within 10 or so, and the attention is spread over many
    // cells. An error e in a logit or a sink then moves the output by about e^2 (NMSE).
    //
    // The exact values of two ops that got the same inputs up to rounding: 7e-12 or less (CPU, 9000 ops of 72 runs). Where the
    // outputs before them differ by more than that rounding, they differ by up to 5 times as much. A wrong graph: 2e-5 or more
    // without the sinks (the weakest one found), more than 1 with the bias at the next distance or with cell positions that are
    // off by one
    const double nmse_exact  = 1e-7;
    // the same if the bias of one of them is a cuBLAS product with TF32, off by 2e-3 to 5e-3 (rel_max): a sanity limit
    const double nmse_tf32   = 1e-3;
    const double nmse_close  = 1e-11;
    // A banded op against its exact value. The CPU kernel: 4e-11 or less, it quantizes Q to 8 bits. The CUDA decode kernel sums in
    // FP32 with Q as it is. A kernel that drops the bias of one distance: 5e-7 or more
    const double nmse_kernel = 1e-8;
    // A dense op against its exact value, or a banded one that GGML_CUDA_BANDED_NO_VEC gives to a kernel with an F16 copy: only a
    // sanity limit. The dense CUDA kernel for several queries sums in half precision: 5e-7 to 9e-7 measured on an RTX 4070
    const double nmse_dense  = 1e-2;
    // mask + bias - sink of a cell, with the same K and V: 5e-5 or less (CPU), and it follows the outputs before it, which the
    // half precision above moves by 1e-3 of their size. Without the sinks, or with the bias at the next distance: 4 or more
    const double bias_max    = 0.5;
    // The bias product of a banded op against the product in double, for a bias within 15 or so: 3e-6 or less in FP32 (CPU),
    // 2e-3 to 5e-3 with TF32 (RTX 4070, cuBLAS, a table of 16 rows and 6 heads)
    const double rel_max     = 1e-4;
    // The logits of a batch. A bias at the next distance moves them by 5e-3 to 0.7. On the CPU: 6e-12 or less if the batch stored
    // the same K and V in both runs, and up to 3e-5 if a rounding difference changed some quants. On CUDA such quants moved them
    // by up to 5e-4 (RTX 4070, without the memory of the dense run after each batch), and the dense kernel sums in half precision:
    // that limit is above the smallest effect of a wrong distance
    const double nmse_logits      = 1e-8;
    const double nmse_logits_q    = 1e-3;
    const double nmse_logits_cuda = 3e-2;

    // the prompt, in ubatches of 64 and 56 tokens that none of the variables below changes
    const uint32_t n_prompt = tokens.size() - 8;
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // no request for an exact bias product of the banded attention in batches of this many tokens or more (0: none), see
    // inkling2_banded_bias_tf32
    const char * env_rel_tf32 = getenv("LLAMA_INKLING_BANDED_BIAS_TF32");
    const int    rel_tf32_min = env_rel_tf32 != nullptr ? std::max(0, atoi(env_rel_tf32)) : 0;

    if (!cuda) {
        // layers that are not on CUDA do not take its choices. The dense attention makes no F16 copy there, so no limit of the copy
        // turns the banded attention on
        {
            const env_guard guard(env_copy, "0");
            const kv_q4_run run = run_kv_q4(model.get(), tokens, n_prompt, 4, 0, nullptr);
            if (run.n_banded != 0 || run.n_dense != (int) run.batches.size()*n_visit) {
                return "4 tokens on the CPU, no F16 copy: " + std::to_string(run.n_banded) + " banded and " + std::to_string(run.n_dense) +
                    " dense attentions in " + std::to_string(run.batches.size()) + " batches, not 0 and " + std::to_string(n_visit) + " in each";
            }
        }
        // and the bias product of the banded attention is asked to be exact, one matrix for all tokens, for a layer on CUDA only
        const std::vector<llama_token> batch_tokens(tokens.begin(), tokens.begin() + 16);
        for (const char * value : { (const char *) nullptr, "1" }) {
            const env_guard guard(env_as_cuda, value);
            const decode_trace trace      = trace_decode(model.get(), batch_tokens);
            const int          n_banded   = std::count(trace.nodes.begin(), trace.nodes.end(), GGML_OP_FLASH_ATTN_EXT_BANDED);
            const int          n_expected = value == nullptr || (rel_tf32_min > 0 && rel_tf32_min <= (int) batch_tokens.size()) ? 0 : n_visit;
            if (n_banded != n_visit || trace.n_rel_exact != n_expected) {
                return std::string("16 tokens on the CPU") + (value ? " with the choices of CUDA" : "") + ": " + std::to_string(n_banded) +
                    " banded attentions and " + std::to_string(trace.n_rel_exact) + " exact bias products, not " + std::to_string(n_visit) +
                    " and " + std::to_string(n_expected);
            }
        }
    }

    // the CPU makes the choices of CUDA
    const env_guard as_cuda(env_as_cuda, cuda ? nullptr : "1");

    // the banded attention without its decode kernel
    const char * env_no_vec = getenv("GGML_CUDA_BANDED_NO_VEC");
    const bool   no_vec     = cuda && env_no_vec != nullptr && atoi(env_no_vec) != 0;

    if (verbose && rel_tf32_min > 0) {
        LOG("\ncheck_kv_q4: LLAMA_INKLING_BANDED_BIAS_TF32 is set: from %d tokens on the bias product of the banded attention is not asked to be exact%s\n",
                rel_tf32_min, cuda ? ", it is not checked and the exact values of two ops may differ by 1e-3" : "");
    }

    // without its fusion the bias table of the dense attention comes from cuBLAS with TF32 too, while the banded product stays exact
    const bool dense_tf32 = cuda && !cuda_fuses_rel_bias();
    if (dense_tf32) {
        LOG("\ncheck_kv_q4: the fusion of the relative-position bias is off, so the bias of the dense attention has TF32 precision: "
                "the exact values of two ops may differ by %.0e, not %.0e\n", nmse_tf32, nmse_exact);
    }

    // n_banded: the banded attentions of the graph of a batch
    auto compare = [&](const std::string & name, const kv_q4_run & ref, const kv_q4_run & run, const int n_banded) -> std::string {
        const int n_batches = run.batches.size();
        if (run.n_banded != n_batches*n_banded || run.n_dense != n_batches*(n_visit - n_banded)) {
            return name + ": " + std::to_string(run.n_banded) + " banded and " + std::to_string(run.n_dense) + " dense attentions in " +
                std::to_string(n_batches) + " batches, not " + std::to_string(n_banded) + " and " + std::to_string(n_visit - n_banded) + " in each";
        }
        if (run.batches.size() != ref.batches.size()) {
            return name + ": the runs do not have the same batches";
        }
        std::string err;
        int    n_strict        = 0;
        int    n_strict_banded = 0;
        double d_exact_max     = 0.0;
        double e_max[2]        = { 0.0, 0.0 }; // dense, banded
        double rel_err_max     = 0.0;
        for (int b = 0; b < n_batches; b++) {
            const kv_q4_run::batch_t & x = ref.batches[b];
            const kv_q4_run::batch_t & y = run.batches[b];
            if (x.logits.size() != y.logits.size() || x.attn_layers != y.attn_layers || (int) y.attn_layers.size() != n_visit || (int) y.attn.size() != n_visit ||
                    x.memory.size() != y.memory.size()) {
                return name + ": the runs do not have the same logits, attention outputs or memory tensors";
            }

            // the bytes of the quantized K and V that differ after this batch: rounding changes a few of those that the batch
            // stored, another store changes most of them
            size_t n_diff = 0;
            for (const auto & [tensor, data] : y.memory) {
                const auto it = x.memory.find(tensor);
                if (it == x.memory.end() || it->second.size() != data.size()) {
                    return name + ": the runs do not have the same memory tensors";
                }
                for (size_t i = 0; i < data.size() && tensor.rfind("cache_r", 0) != 0; i++) {
                    n_diff += data[i] != it->second[i];
                }
            }

            const bool rel_tf32 = rel_tf32_min > 0 && y.logits.size()/n_vocab >= (size_t) rel_tf32_min;

            // the attention ops, in the order they ran
            bool same  = true; // the K and V of this layer and of those before it
            bool close = true; // the outputs of the layers before it
            bool first = true; // no banded attention before it in the batch
            for (const std::string & layer : y.attn_layers) {
                const auto it_x = x.attn.find(layer);
                const auto it_y = y.attn.find(layer);
                if (it_x == x.attn.end() || it_y == y.attn.end() || it_x->second.out.size() != it_y->second.out.size()) {
                    return name + ": no attention output of layer " + layer;
                }
                const kv_q4_attn & ax = it_x->second;
                const kv_q4_attn & ay = it_y->second;
                if (ax.exact.size() != ax.out.size() || ay.exact.size() != ay.out.size() || ax.q.size() != ay.q.size() || ax.bias.size() != ay.bias.size()) {
                    return name + ": an attention op of layer " + layer + " that the test cannot compute";
                }
                const double d_out   = nmse(ax.out, ay.out);
                const double d_exact = nmse(ax.exact, ay.exact);
                const double e_x     = nmse(ax.exact, ax.out);
                const double e_y     = nmse(ay.exact, ay.out);
                // the K and V of the layer after the batch, and as the two ops read them: nothing else writes them in the batch
                const bool same_left = kv_q4_run::same_kv(x.memory, y.memory, layer);
                const bool same_read = ax.kv_hash == ay.kv_hash;
                same = same && same_left && same_read;
                const bool compared = same && close;

                // what the two ops got: the queries, and the mask with the bias and the sink of each cell
                const double d_q         = nmse(ax.q, ay.q);
                double       d_bias      = 0.0;
                int          n_mask_diff = 0;
                for (size_t i = 0; i < ax.bias.size(); i++) {
                    if ((ax.bias[i] == -INFINITY) != (ay.bias[i] == -INFINITY)) {
                        n_mask_diff++;
                    } else if (ax.bias[i] != -INFINITY) {
                        d_bias = std::max(d_bias, (double) fabsf(ax.bias[i] - ay.bias[i]));
                    }
                }

                char buf[400];
                // the NMSE of the outputs and of the exact values of the two runs and what their inputs differ by, then each op
                // against its own exact value
                snprintf(buf, sizeof(buf), ", batch %d, layer %s (%s): outputs %.2e, exact values %.2e (queries %.2e, mask + bias - sink off by up to %.2e, "
                        "%d cells taken by one op only), off its exact value: the %s op of the reference %.2e, this op %.2e", b, layer.c_str(),
                        ay.banded ? "banded" : "dense", d_out, d_exact, d_q, d_bias, n_mask_diff, ax.banded ? "banded" : "dense", e_x, e_y);
                if (ay.rel_err >= 0.0) {
                    snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), ", its bias product by up to %.2e", ay.rel_err);
                    rel_err_max = std::max(rel_err_max, ay.rel_err);
                }
                if (verbose) {
                    LOG("check_kv_q4: %s%s, K and V %s%s%s\n", name.c_str(), buf, same ? "the same" : "differ here or before",
                            same_left != same_read ? same_left ? " (the same after the batch, not as the ops read them)" : " (the same as the ops read them, not after the batch)" : "",
                            compared ? "" : same ? ", an output before it differs: the exact values are not compared" : ": the exact values are not compared");
                }
                e_max[ax.banded] = std::max(e_max[ax.banded], e_x);
                e_max[ay.banded] = std::max(e_max[ay.banded], e_y);
                if (n_mask_diff != 0 && err.empty()) {
                    err = name + buf + ": the two ops do not take the same cells";
                }
                if (same && !(d_bias <= bias_max) && err.empty()) {
                    err = name + buf + ": the two ops do not have the same bias and sinks";
                }
                if (ay.banded && err.empty()) {
                    if (ay.rel_err < 0.0) {
                        err = name + buf + ": no bias product of the banded attention that the test can compute";
                    } else if (ay.rel_f32 == rel_tf32) {
                        err = name + buf + ": the bias product of the banded attention is " + (rel_tf32 ? "" : "not ") + "asked to be exact FP32";
                    } else if (!(cuda && rel_tf32) && !(ay.rel_err <= rel_max)) {
                        err = name + buf + ": the bias product of the banded attention is not exact";
                    }
                }
                if (compared) {
                    n_strict++;
                    n_strict_banded += ay.banded;
                    d_exact_max = std::max(d_exact_max, d_exact);
                    if (!(d_exact <= (dense_tf32 || (cuda && rel_tf32) ? nmse_tf32 : nmse_exact)) && err.empty()) {
                        err = name + buf + ": the two ops did not get the same attention to compute";
                    }
                }
                if (!(e_y <= (ay.banded && !no_vec ? nmse_kernel : nmse_dense)) && err.empty()) {
                    err = name + buf + ": the " + (ay.banded ? "banded" : "dense") + " attention is not what its inputs give";
                }
                // up to the first banded attention both graphs are the same ops on the same bytes
                if (ay.banded && first && !compared && err.empty()) {
                    err = name + buf + ": the first banded attention of the batch was not compared, " +
                        (same ? "an output before it differs" : "the K and V differ here or before");
                }
                first = first && !ay.banded;
                close = close && d_out <= nmse_close;
            }

            const size_t n_stored = y.logits.size()/n_vocab*run.n_bytes_token;
            if (n_diff > n_stored/8 && err.empty()) {
                err = name + ", batch " + std::to_string(b) + ": " + std::to_string(n_diff) + " bytes of the K and V differ, of at most " +
                    std::to_string(n_stored) + " that the batch stored";
            }

            const double nmse_val = nmse(x.logits, y.logits);
            if (verbose) {
                // and of each token of the batch
                std::string per_token;
                for (size_t i = 0; (i + 1)*n_vocab <= y.logits.size() && y.logits.size() > n_vocab; i++) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "%s%.2e", i ? " " : ", per token ", nmse(
                            std::vector<float>(x.logits.begin() + i*n_vocab, x.logits.begin() + (i + 1)*n_vocab),
                            std::vector<float>(y.logits.begin() + i*n_vocab, y.logits.begin() + (i + 1)*n_vocab)));
                    per_token += buf;
                }
                LOG("check_kv_q4: %s, batch %d: logits NMSE %.2e%s, %zu bytes of the K and V differ\n", name.c_str(), b, nmse_val, per_token.c_str(), n_diff);
            }
            if (!(nmse_val <= (cuda ? nmse_logits_cuda : n_diff > 0 ? nmse_logits_q : nmse_logits)) && err.empty()) {
                char buf[128];
                snprintf(buf, sizeof(buf), ", batch %d: logits NMSE %.2e", b, nmse_val);
                err = name + buf;
            }
        }
        if (verbose) {
            LOG("check_kv_q4: %s: exact values of %d attention ops compared (at most %.2e), %d of them banded, of %d; "
                    "off their exact values by at most: dense kernels %.2e, banded kernels %.2e, bias products of the banded ops %.2e\n",
                    name.c_str(), n_strict, d_exact_max, n_strict_banded, n_batches*n_visit, e_max[0], e_max[1], rel_err_max);
        }
        return err;
    };

    if (verbose) {
        LOG("\n");
    }
    for (const uint32_t n_hole : { 0, 16 }) {
        const std::string layout = n_hole ? "a hole and a shift, " : "";

        // one token. The cache of 256 cells is below and at the threshold; never: the reference
        // form: what the banded attention gets, see banded_form. The mask only with LLAMA_KV_QPOS_DISABLE
        struct one_token { const char * min_kv; char form; };
        kv_q4_run ref;
        for (const one_token & cfg : { one_token { "-1", '-' }, one_token { "257", '-' }, one_token { "256", 'm' }, one_token { "256", 'q' } }) {
            const char * min_kv = cfg.min_kv;
            const bool   banded = atoi(min_kv) == 256;
            const bool   qpos   = cfg.form == 'q' && !kv_qpos_disabled();
            const char   form   = !banded ? '-' : n_hole ? 'p' : qpos ? 'q' : 'm';
            kernel_q4 = false;
            kv_q4_run run;
            {
                const env_guard guard(env_min_kv, min_kv);
                const env_guard guard_qpos("LLAMA_KV_QPOS_DISABLE", qpos ? nullptr : "1");
                run = run_kv_q4(model.get(), tokens, n_prompt, 1, n_hole, ref.batches.empty() ? nullptr : &ref);
            }
            if (ref.batches.empty()) {
                ref = run;
            }
            const std::string name = layout + "one token, banded from " + min_kv + " cells" + (banded && !qpos ? ", LLAMA_KV_QPOS_DISABLE" : "");
            const std::string err  = compare(name, ref, run, banded ? n_full : 0);
            if (!err.empty()) {
                return err;
            }
            for (const kv_q4_run::batch_t & b : run.batches) {
                for (const auto & [layer, attn] : b.attn) {
                    if (attn.banded && attn.form != form) {
                        return name + ": the banded attention of layer " + layer + " has the form '" + attn.form + "', not '" + form + "'";
                    }
                }
            }
            // the kernel must run when the graph is banded, and only then
            if (cuda && kernel_q4 != banded && !no_vec) {
                return name + ": the banded decode kernel " + (banded ? "did not run" : "ran");
            }
        }

        // 4 tokens: dense by default, the copy of 256 cells is small; no copy allowed: banded in every layer
        ref = {};
        for (const char * copy_max : { (const char *) nullptr, "0" }) {
            kv_q4_run run;
            {
                const env_guard guard(env_copy, copy_max);
                run = run_kv_q4(model.get(), tokens, n_prompt, 4, n_hole, ref.batches.empty() ? nullptr : &ref);
            }
            if (ref.batches.empty()) {
                ref = run;
            }
            const std::string err = compare(layout + (copy_max ? "4 tokens, no F16 copy" : "4 tokens"), ref, run, copy_max ? n_visit : 0);
            if (!err.empty()) {
                return err;
            }
        }
    }
    return "";
}

// The decode steps of Inkling 2 with q4_0 K and V whose banded attention gets the position of the query and nothing else that
// depends on the cells (llama_kv_cache::get_cells_are_pos), through what a server does with a chat: a checkpoint and a rollback,
// batches between the steps, a hole, a context shift, a saved and restored state, a cleared memory, a cache that grows past 256
// cells. The same steps run with LLAMA_KV_QPOS_DISABLE=1, which gives the attention the full mask, and with
// LLAMA_KV_QPOS_CHECK=1, which compares the query position with that mask in every step and aborts if they differ
struct kv_qpos_run {
    std::vector<std::vector<float>> logits; // of each decode step
    std::string                     forms;  // and the form of its banded attentions (kv_q4_attn::banded_form), '-' without one, 'x' if they differ
    char                            form     = '-';
    int                             n_reused = 0; // the batches that took the graph of the batch before
};

static kv_qpos_run run_kv_qpos(llama_model * model, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    kv_qpos_run run;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx             = 512;
    ctx_params.n_batch           = 512;
    ctx_params.n_ubatch          = 64;
    ctx_params.n_threads         = 4;
    ctx_params.n_threads_batch   = 4;
    ctx_params.type_k            = GGML_TYPE_Q4_0;
    ctx_params.type_v            = GGML_TYPE_Q4_0;
    ctx_params.cb_eval_user_data = &run;
    ctx_params.cb_eval           = [](ggml_tensor * t, bool ask, void * user_data) {
        kv_qpos_run & run = *(kv_qpos_run *) user_data;
        if (ask && t->op == GGML_OP_FLASH_ATTN_EXT_BANDED) {
            const char form = kv_q4_attn::banded_form(t);
            run.form = run.form == '-' || run.form == form ? form : 'x';
        }
        return !ask;
    };
    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    llama_memory_t mem = llama_get_memory(lctx.get());

    common_batch batch(lctx.get());
    llama_pos pos    = 0;
    size_t    i_next = 0; // the tokens do not repeat with the positions, so that a stale cell shows
    auto decode = [&](const uint32_t n) {
        batch.clear();
        for (uint32_t i = 0; i < n; i++) {
            batch.add(tokens[i_next++ % tokens.size()], pos++, 0, i + 1 == n);
        }
        run.form = '-';
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
    };
    auto steps = [&](const int n) {
        for (int i = 0; i < n; i++) {
            decode(1);
            const float * logits = llama_get_logits_ith(lctx.get(), 0);
            run.logits.emplace_back(logits, logits + n_vocab);
            run.forms += run.form;
        }
        run.forms += ' ';
    };
    auto save = [&](const llama_state_seq_flags flags) {
        std::vector<uint8_t> data(llama_state_seq_get_size_ext(lctx.get(), 0, flags));
        if (llama_state_seq_get_data_ext(lctx.get(), data.data(), data.size(), 0, flags) != data.size()) {
            throw std::runtime_error("failed to save the state");
        }
        return data;
    };
    auto restore = [&](const std::vector<uint8_t> & data, const llama_state_seq_flags flags) {
        if (llama_state_seq_set_data_ext(lctx.get(), data.data(), data.size(), 0, flags) != data.size()) {
            throw std::runtime_error("failed to restore the state");
        }
    };
    auto remove = [&](const llama_pos p0, const llama_pos p1) {
        if (!llama_memory_seq_rm(mem, 0, p0, p1)) {
            throw std::runtime_error("failed to remove tokens");
        }
    };

    decode(40);
    steps(4);

    // a context checkpoint of the server: the state of the window and the convolutions, the rest is rolled back
    const llama_pos            pos_ckpt = pos;
    const std::vector<uint8_t> ckpt     = save(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    steps(3);
    restore(ckpt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    remove(pos_ckpt, -1);
    pos = pos_ckpt;
    steps(3);

    // prompt tails between the steps
    decode(4);
    steps(2);
    decode(33);
    steps(2);

    const llama_pos            pos_full = pos;
    const std::vector<uint8_t> full     = save(LLAMA_STATE_SEQ_FLAGS_NONE);

    // a hole, which the next tokens fill: cells that are not the positions
    remove(10, 14);
    steps(6);

    // back to the saved chat
    restore(full, LLAMA_STATE_SEQ_FLAGS_NONE);
    pos = pos_full;
    steps(2);

    // a hole of one cell: 2, 3 and 4 cells fewer at their positions than a chat without a hole has
    remove(10, 11);
    steps(3);

    // one position moved to the next: every cell is in use and the new tokens are at their positions, one cell is not
    restore(full, LLAMA_STATE_SEQ_FLAGS_NONE);
    pos = pos_full;
    llama_memory_seq_add(mem, 0, 10, 11, 1);
    steps(3);

    // a context shift
    restore(full, LLAMA_STATE_SEQ_FLAGS_NONE);
    pos = pos_full;
    remove(10, 14);
    llama_memory_seq_add(mem, 0, 14, -1, -4);
    pos -= 4;
    steps(6);

    // cells behind the free ones that repeat earlier positions: the sequence is in cells [0, pos] in order, but the mask also shows
    // the others, so it stays
    restore(full, LLAMA_STATE_SEQ_FLAGS_NONE);
    pos = pos_full;
    steps(2);
    remove(pos - 18, pos - 10);
    llama_memory_seq_add(mem, 0, pos - 10, -1, -18);
    pos -= 18;
    steps(3);

    // a rollback to the checkpoint removes them. Nothing else changes for the graph, so only the query position tells the graph of
    // the step before from the one that this step must have (can_reuse)
    restore(ckpt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    remove(pos_ckpt, -1);
    pos = pos_ckpt;
    steps(3);

    // another chat
    llama_memory_clear(mem, true);
    pos = 0;
    decode(20);
    steps(2);

    // the saved chat in an empty memory, as a server restores a slot after it loaded the model
    llama_memory_clear(mem, true);
    restore(full, LLAMA_STATE_SEQ_FLAGS_NONE);
    pos = pos_full;
    steps(2);

    // over a boundary of the padded n_kv: another graph
    decode(252 - pos);
    steps(8);

    run.n_reused = llama_perf_context(lctx.get()).n_reused;

    return run;
}

// returns what is wrong, empty if nothing
// types: of the attention projections, whose Q8_0 weights are stacked on CUDA. log: filled by the log callback at each load
static std::string check_kv_qpos(const llm_arch arch, const bool looped, const std::vector<ggml_backend_dev_t> & devs, const bool cuda,
        const std::vector<llama_token> & tokens, const size_t seed, const float stdev, const attn_types types, inkling2_log & log, const bool verbose) {
    for (const char * name : { "LLAMA_INKLING_BANDED_Q4_MIN_KV", "LLAMA_INKLING_AS_CUDA", "LLAMA_INKLING_BANDED_POS", "LLAMA_INKLING_BANDED_CAUSAL" }) {
        if (getenv(name) != nullptr) {
            LOG("\ncheck_kv_qpos: skipped, %s is set and chooses the attention paths\n", name);
            return "";
        }
    }
    log.n_stacked_attn = -1;
    log.n_stacked_runs = -1;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, looped, types, true);
    llama_model_ptr  model    = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, nullptr, 400.0f, 16.0f);
    const std::string err_stack = check_is_stacked(arch, looped, cuda, types, log);
    if (!err_stack.empty()) {
        return err_stack;
    }

    const env_guard as_cuda("LLAMA_INKLING_AS_CUDA", cuda ? nullptr : "1");
    const env_guard min_kv ("LLAMA_INKLING_BANDED_Q4_MIN_KV", "0");

    kv_qpos_run ref;
    kv_qpos_run run;
    {
        const env_guard disable("LLAMA_KV_QPOS_DISABLE", "1");
        ref = run_kv_qpos(model.get(), tokens);
    }
    {
        const env_guard check("LLAMA_KV_QPOS_CHECK", "1");
        run = run_kv_qpos(model.get(), tokens);
    }

    std::string       forms_run = "qqqq qqq qqq qq qq pppppp qq ppp ppp pppppp qq mmm qqq qq qq qqqqqqqq ";
    std::string       forms_ref = forms_run;
    std::replace(forms_ref.begin(), forms_ref.end(), 'q', 'm');
    if (kv_qpos_disabled()) {
        forms_run = forms_ref; // the user turned it off: both runs are without it
    }
    if (ref.forms != forms_ref || run.forms != forms_run) {
        return "the banded attentions of the steps have the forms '" + run.forms + "', not '" + forms_run + "', and with LLAMA_KV_QPOS_DISABLE '" +
            ref.forms + "', not '" + forms_ref + "'";
    }

    // one graph for consecutive steps, or the test does not show a stale one. After the rollback that follows the repeated positions
    // the run with the mask keeps its graph, and the other one must build another
    const int n_rebuilt = kv_qpos_disabled() ? 0 : 1;
    if (run.n_reused < 20 || run.n_reused + n_rebuilt != ref.n_reused) {
        return std::to_string(run.n_reused) + " graphs reused, and " + std::to_string(ref.n_reused) + " with LLAMA_KV_QPOS_DISABLE, not " +
            std::to_string(n_rebuilt) + " more";
    }

    // The bias table of the two graphs has another number of rows, so on CUDA (cuBLAS) its last bits may differ, and a q4_0 store may
    // turn that into a quantization step: the limits of check_kv_q4 for that case (nmse_logits_cuda, nmse_logits_q). An Apple M5
    // gives the same bits in both runs. A bias at the next distance moves the logits by 5e-3 or more
    const double nmse_max = cuda ? 3e-2 : 1e-3;
    double       nmse_run = 0.0;
    for (size_t i = 0; i < run.logits.size(); i++) {
        const double e = nmse(ref.logits[i], run.logits[i]);
        nmse_run = std::max(nmse_run, e);
        if (!(e <= nmse_max)) {
            return "step " + std::to_string(i) + ": the logits differ from those with LLAMA_KV_QPOS_DISABLE by NMSE " + std::to_string(e);
        }
    }
    if (verbose) {
        LOG("check_kv_qpos: %s, %zu steps, forms %s: logits NMSE at most %.2e, %d graphs reused\n", attn_types_name(types),
                run.logits.size(), run.forms.c_str(), nmse_run, run.n_reused);
    }
    return "";
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_INKLING:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DIFFUSION_GEMMA:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

// the K/V store of one token that the CUDA backend fused, from its log (ggml_cuda_try_fuse_kv_store), which has one line for each form
// in every backend context
enum kv_store_fused_form {
    KV_STORE_FUSED        = 1, // the layers with a sliding window
    KV_STORE_FUSED_FACTOR = 2, // with a factor of Q: the full-attention layers
    KV_STORE_NOT_FUSED    = 4, // found, but not fused
};

static int parse_kv_store_fused(const char * text) {
    if (strstr(text, "K/V store NOT fused") != nullptr) {
        return KV_STORE_NOT_FUSED;
    }
    if (strstr(text, "K/V store fused") == nullptr) {
        return 0;
    }
    return strstr(text, "with a factor of Q") != nullptr ? KV_STORE_FUSED_FACTOR : KV_STORE_FUSED;
}

// the depth mixes that the CUDA backend fused, from its log (ggml_cuda_try_fuse_depth_mix), which has one line for each form in every
// backend context
enum depth_mix_fused_form {
    DEPTH_MIX_EVEN    = 1,  // an even number of rows
    DEPTH_MIX_ODD     = 2,  // an odd number of rows
    DEPTH_MIX_QUERIES = 4,  // more than one query: the attention mixes of the full-attention layers
    DEPTH_MIX_NO_NORM = 8,  // a mix whose current input was normalized by a kernel of its own
    DEPTH_MIX_MEMORY  = 16, // found, but not fused because of what its output overlaps
};

static int parse_depth_mix_fused(const char * text) {
    if (strstr(text, "depth mix NOT fused") != nullptr) {
        return DEPTH_MIX_MEMORY;
    }
    if (strstr(text, "depth mix fused") == nullptr) {
        return 0;
    }
    return (strstr(text, "odd number of rows") != nullptr ? DEPTH_MIX_ODD     : DEPTH_MIX_EVEN) |
           (strstr(text, "several queries")    != nullptr ? DEPTH_MIX_QUERIES : 0) |
           (strstr(text, "without the norm")   != nullptr ? DEPTH_MIX_NO_NORM : 0);
}

// the forms that batches of one token must show, has_odd: a looped model. The others have one block, so two rows in every mix
static int expected_depth_mix_fused(const bool has_odd) {
    return DEPTH_MIX_EVEN | DEPTH_MIX_QUERIES | (has_odd ? DEPTH_MIX_ODD : 0);
}

// Inkling 2 with rotated q4_0 K and V: the CUDA backend clips, normalizes, rotates and stores the Q, K and V of one token in one kernel
// (ggml_cuda_match_kv_store), which must leave the bytes of the separate kernels in the cache.
// - the graph with the choices of CUDA must have the ops of that chain one after the other, once per visit, and those of the
//   relative-position bias
// - on CUDA: the same tokens with and without the fusion must give the same bytes in the whole memory after each token. The graph is
//   reused, so a cache row that a captured kernel keeps from an earlier token shows too
// - and the same logits to nmse_logits. Not the same bits: the fusion keeps the inputs of Q allocated for longer, which can move other
//   tensors in the compute buffer, and other fusions (L2 clip, short convolution, loop control) run or not by what overlaps. Such a
//   change can also reach the memory, first the F32 state of the convolutions (cache_r): the message names every tensor that differs
// The same bytes are asked on compute capability 8.9 only, where they were measured. On another card the compiler may round in another way
// (kv-store.cu), so there an eighth of the bytes stored so far may differ, as in check_kv_q4, and the logits by its nmse_logits_q
//
// types: with Q8_0 or mixed attention projections, the combinations that the released models run with: on CUDA a decode step then has the
// stacks of the projections, the K/V store, the dense and the banded attention, the latter with the position of the query, the loop controllers and
// the depth mixes in one graph, and the log of the run with the K/V store must show all of them. Every batch has one token, so that no
// form comes from a larger one
// log: filled by the log callback. Returns what is wrong, empty if nothing
static std::string check_kv_store(const llm_arch arch, const bool looped, const std::vector<ggml_backend_dev_t> & devs, const bool cuda,
        const std::vector<llama_token> & tokens, const size_t seed, const float stdev, const attn_types types, inkling2_log & log, const bool verbose) {
    const char * env_min_kv  = "LLAMA_INKLING_BANDED_Q4_MIN_KV";
    const char * env_as_cuda = "LLAMA_INKLING_AS_CUDA";
    const char * env_disable = "GGML_CUDA_DISABLE_KV_STORE_FUSION";
    for (const char * name : { env_min_kv, env_as_cuda, env_disable, "GGML_CUDA_DISABLE_FUSION", "LLAMA_ATTN_ROT_DISABLE" }) {
        if (getenv(name) != nullptr) {
            LOG("\ncheck_kv_store: skipped, %s is set\n", name);
            return "";
        }
    }
    // the other parts of the combination, unless the user turned one off
    bool combined = types != ATTN_F32;
    for (const char * name : { "LLAMA_STACKED_ATTN_DISABLE", "LLAMA_MERGED_CTRL_DISABLE", "LLAMA_MERGED_LOOP_MSG_DISABLE", "LLAMA_DEPTH_MIX_REUSE_DISABLE",
            "LLAMA_KV_QPOS_DISABLE", "LLAMA_INKLING_BANDED_POS", "LLAMA_INKLING_BANDED_CAUSAL", "GGML_CUDA_BANDED_NO_VEC", "GGML_CUDA_DISABLE_LOOP_CTRL_FUSION",
            "GGML_CUDA_DISABLE_REL_BIAS_FUSION", "GGML_CUDA_DISABLE_INKLING2_MIX_FUSION" }) {
        if (combined && getenv(name) != nullptr) {
            LOG("\ncheck_kv_store: the parts of the graph besides the K/V store are not checked, %s is set\n", name);
            combined = false;
        }
    }
    const env_guard as_cuda(env_as_cuda, cuda ? nullptr : "1");

    log.n_stacked_attn = -1;
    log.n_stacked_runs = -1;
    log.n_pass_msg     = 0;
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, looped, types, true);
    llama_model_ptr  model    = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER);
    const std::string err_stack = check_is_stacked(arch, looped, cuda, types, log);
    if (!err_stack.empty()) {
        return err_stack;
    }
    // the earlier looped layout does not merge the queries of its messages
    const int n_pass_msg_expected = arch == LLM_ARCH_INKLING2_LOOP ? 2 : 0;
    if (combined && log.n_pass_msg != n_pass_msg_expected) {
        return "the messages of " + std::to_string(log.n_pass_msg) + " layers are one mix, not of " + std::to_string(n_pass_msg_expected);
    }

    // the visits of the full-attention layers and of all layers, see get_gguf_ctx
    const int n_full  = arch == LLM_ARCH_INKLING2_LOOP ? 3 : looped ? 2 : 1;
    const int n_visit = arch == LLM_ARCH_INKLING2_LOOP ? 6 : looped ? 4 : 3;

    // the limit of check_kv_q4 for the logits of two runs that stored the same K and V, which differ by rounding only (6e-12 or less on
    // the CPU). A bias at the next distance moves them by 5e-3 or more
    const bool   same_bytes  = cuda && cuda_compute_capability(devs[0]) == 890;
    // with Q8_0 projections a rounding difference can also move an 8-bit activation by a step
    const double nmse_logits = !same_bytes ? 1e-3 : types != ATTN_F32 ? 1e-6 : 1e-8;
    const char * layout_note = ". If only this fails and KV_STORE of test-backend-ops passes: the fusion changes the layout of the compute "
        "buffer, and other fusions (L2 clip, short convolution, loop control) choose their kernels by overlap, which changes the rounding";

    // the dense and the banded attention in the full-attention layers
    for (const char * min_kv : { "-1", "0" }) {
        const env_guard   guard(env_min_kv, min_kv);
        const std::string name = std::string("banded from ") + min_kv + " cells";
        const bool        banded = atoi(min_kv) == 0;

        const decode_trace               trace = trace_decode(model.get(), { tokens[0] }, GGML_TYPE_Q4_0);
        const std::vector<std::string> & ops   = trace.ops;
        if (combined) {
            const int n_stack = std::count_if(trace.merged.begin(), trace.merged.end(), [](const std::string & weight) {
                return weight.find(".attn_proj.merged") != std::string::npos; });
            const int n_stack_expected = cuda ? expected_attn_stacks(arch, looped, types).n_matmul : 0;
            if (n_stack != n_stack_expected || trace.n_q_pos != (banded ? n_full : 0)) {
                return name + ": " + std::to_string(n_stack) + " stacked matmuls and " + std::to_string(trace.n_q_pos) +
                    " banded attentions with the position of the query only, not " + std::to_string(n_stack_expected) + " and " +
                    std::to_string(banded ? n_full : 0);
            }
        }
        // the dense attentions, whose bias is fused too
        const int n_bias          = count_rel_bias_chains(trace.nodes);
        const int n_bias_expected = banded ? n_visit - n_full : n_visit;
        if (n_bias != n_bias_expected) {
            return name + ": " + std::to_string(n_bias) + " relative-position bias chains, not " + std::to_string(n_bias_expected);
        }
        for (const bool factor : { false, true }) {
            std::vector<std::string> chain = { "MUL", "L2_NORM", "SCALE", "MUL_MAT", "L2_NORM", "SCALE", "MUL_MAT", "RMS_NORM", "MUL_MAT", "SET_ROWS", "SET_ROWS" };
            if (factor) {
                chain.insert(chain.begin() + 3, "MUL");
            }
            int n_chains = 0;
            for (auto it = ops.begin(); (it = std::search(it, ops.end(), chain.begin(), chain.end())) != ops.end(); it += chain.size()) {
                n_chains++;
            }
            const int n_expected = factor ? n_full : n_visit - n_full;
            if (n_chains != n_expected) {
                return name + ": " + std::to_string(n_chains) + " K/V store chains " + (factor ? "with" : "without") + " a factor of Q, not " +
                    std::to_string(n_expected);
            }
        }
        if (!cuda) {
            continue;
        }

        struct step_t {
            std::vector<float>                          logits;
            std::map<std::string, std::vector<uint8_t>> memory;
        };
        std::vector<step_t> runs[2]; // without the fusion, with it
        for (const bool fuse : { false, true }) {
            const env_guard disable(env_disable, fuse ? nullptr : "1");
            log.kv_store_fused  = 0;
            log.loop_ctrl_fused = 0;
            log.depth_mix_fused = 0;
            log.rel_bias_fused  = false;
            log.kernel_q4       = false;

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_ubatch        = 64;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.type_k          = GGML_TYPE_Q4_0;
            ctx_params.type_v          = GGML_TYPE_Q4_0;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            const size_t   n_prompt = types != ATTN_F32 ? 1 : tokens.size()/2;
            const size_t   n_end    = types != ATTN_F32 ? tokens.size()/2 : tokens.size();

            common_batch batch(lctx.get());
            for (size_t pos = 0; pos < n_prompt; pos++) {
                batch.add(tokens[pos], pos, 0, types != ATTN_F32);
            }
            for (size_t pos = n_prompt; ; pos++) {
                if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("failed to decode batch");
                }
                if (pos > n_prompt) {
                    step_t & step = runs[fuse].emplace_back();
                    const float * logits = llama_get_logits_ith(lctx.get(), 0);
                    step.logits.assign(logits, logits + n_vocab);
                    for (ggml_tensor * t : llama_memory_get_tensors(llama_get_memory(lctx.get()))) {
                        std::vector<uint8_t> & data = step.memory[ggml_get_name(t)];
                        data.resize(ggml_nbytes(t));
                        ggml_backend_tensor_get(t, data.data(), 0, data.size());
                    }
                }
                if (pos == n_end) {
                    break;
                }
                batch.clear();
                batch.add(tokens[pos], pos, 0, true);
            }

            const int fused_expected = fuse ? KV_STORE_FUSED | KV_STORE_FUSED_FACTOR : 0;
            if (log.kv_store_fused != fused_expected) {
                return name + (fuse ? ", fused" : ", not fused") + ": the log shows the forms " + std::to_string(log.kv_store_fused) +
                    " of the K/V store, not " + std::to_string(fused_expected);
            }
            if (combined && fuse) {
                const bool has_loop  = arch == LLM_ARCH_INKLING2_LOOP || looped;
                const int  loop_ctrl = has_loop ? LOOP_CTRL_FUSED_QKV | LOOP_CTRL_FUSED_FFN : 0;
                const int  depth_mix = expected_depth_mix_fused(has_loop);
                // the sliding-window layers are dense in both graphs
                if (log.loop_ctrl_fused != loop_ctrl || log.depth_mix_fused != depth_mix || !log.rel_bias_fused || log.kernel_q4 != banded) {
                    return name + ": with the K/V store the log shows the forms " + std::to_string(log.loop_ctrl_fused) + " of the loop controller and " +
                        std::to_string(log.depth_mix_fused) + " of the depth mix, not " + std::to_string(loop_ctrl) + " and " + std::to_string(depth_mix) +
                        ", the relative-position bias " + (log.rel_bias_fused ? "fused" : "NOT fused") + ", and the banded decode kernel " +
                        (log.kernel_q4 ? "ran" : "did not run") + (log.kernel_q4 != banded ? ", which is wrong" : "");
                }
            }
        }

        double nmse_max = 0.0;
        for (size_t i = 0; i < runs[0].size(); i++) {
            std::string diff; // the tensors that differ after this token
            size_t n_diff_kv = 0; // the bytes of the quantized ones
            size_t n_row     = 0; // the bytes of a token in them
            for (const auto & [tensor, ref] : runs[0][i].memory) {
                const auto it = runs[1][i].memory.find(tensor);
                if (it == runs[1][i].memory.end() || it->second.size() != ref.size()) {
                    return name + ": the runs do not have the same memory tensors";
                }
                size_t n_diff = 0;
                for (size_t j = 0; j < ref.size(); j++) {
                    n_diff += ref[j] != it->second[j];
                }
                if (n_diff != 0) {
                    diff += (diff.empty() ? "" : ", ") + tensor + " (" + std::to_string(n_diff) + " bytes)";
                }
                // not the state of the convolutions
                if (tensor.rfind("cache_r", 0) != 0) {
                    n_diff_kv += n_diff;
                    n_row     += ref.size()/256; // the cells of the test model, see get_gguf_ctx
                }
            }
            if (same_bytes ? !diff.empty() : n_diff_kv > (i + 1)*n_row/8) {
                return name + ", token " + std::to_string(i) + ": the memory is not that of the separate kernels: " + diff + layout_note;
            }
            const double nmse_val = nmse(runs[0][i].logits, runs[1][i].logits);
            nmse_max = std::max(nmse_max, nmse_val);
            if (!(nmse_val <= nmse_logits)) {
                char buf[128];
                snprintf(buf, sizeof(buf), ", token %zu: the logits differ from those of the separate kernels by NMSE %.2e", i, nmse_val);
                return name + buf + layout_note;
            }
        }
        if (verbose) {
            LOG("check_kv_store: %s, %s: %zu tokens, %s memory with and without the fusion, logits NMSE at most %.2e\n",
                    attn_types_name(types), name.c_str(), runs[1].size(), same_bytes ? "the same" : "nearly the same", nmse_max);
        }
    }
    return "";
}

// The depth mixes of Inkling 2 for one token: on CUDA the graph has them in the order that the backend fuses into one kernel
// (ggml_cuda_try_fuse_depth_mix) and builds the first mix of a pass once, and on every device the messages of a looped model are one
// mix for each pass where the loader merged their queries (llama_model_inkling2_loop::post_load_data).
// - the graph with the choices of CUDA has every mix in that order, no mixes besides those and the messages, and exact products for the
//   messages of a whole pass
// - each part must leave the logits as they are without it
// - on CUDA: the forms in the log, and none that was found but not fused
// - without the choices of CUDA the queries of the messages are not merged in host memory
// types: of the attention projections, whose Q8_0 weights are stacked on CUDA. log: filled by the log callback
// Returns what is wrong, empty if nothing
static std::string check_depth_mix(const llm_arch arch, const bool looped, const std::vector<ggml_backend_dev_t> & devs, const bool cuda,
        const std::vector<llama_token> & tokens, const size_t seed, const float stdev, const attn_types types, inkling2_log & log, const bool verbose) {
    const char * env_msg   = "LLAMA_MERGED_LOOP_MSG_DISABLE";
    const char * env_reuse = "LLAMA_DEPTH_MIX_REUSE_DISABLE";
    const char * env_fuse  = "GGML_CUDA_DISABLE_INKLING2_MIX_FUSION";
    for (const char * name : { env_msg, env_reuse, env_fuse, "LLAMA_INKLING_AS_CUDA", "GGML_CUDA_DISABLE_FUSION" }) {
        if (getenv(name) != nullptr) {
            LOG("\ncheck_depth_mix: skipped, %s is set\n", name);
            return "";
        }
    }
    // heads of 128 values: CUDA has no flash attention with a relative bias for the heads of 32 values of the smaller model
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, looped, types, true);
    if (!cuda) {
        log.n_pass_msg = 0;
        get_model(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER);
        if (log.n_pass_msg != 0) {
            return "the messages of " + std::to_string(log.n_pass_msg) + " layers in host memory are one mix";
        }
    }
    const env_guard as_cuda("LLAMA_INKLING_AS_CUDA", cuda ? nullptr : "1");

    // the visits, the first of which has no attention mix, and the output. A looped model has two passes, and the second one starts
    // with the attention mix of the first one, see get_gguf_ctx
    const bool loop    = arch == LLM_ARCH_INKLING2_LOOP;
    const int  n_visit = loop ? 6 : looped ? 4 : 3;
    const int  n_mix   = 2*n_visit;
    const int  n_again = loop || looped ? 1 : 0;
    const int  n_core  = loop ? 2 : looped ? 1 : 0; // the looped visits

    struct config {
        const char * name;
        bool         msg;
        bool         reuse;
        bool         fuse;
    };
    // the first one is the reference
    std::vector<config> configs = { { "all off", false, false, true }, { "messages once per pass", true, false, true },
        { "mixes in one order", false, true, true }, { "all on", true, true, true } };
    if (cuda) {
        configs.push_back({ "all on, separate kernels", true, true, false });
    }

    // the separate products of the messages and of the mixes with an odd number of rows are TF32 on CUDA. Mixes with the
    // messages of another layer move the logits by more than that
    // Q8_0 projections: a last bit that differs can move an 8-bit activation by a step, so the limit is higher there on CUDA (8e-5 is
    // common). The run with F32 projections is the strict one
    const double nmse_max = !cuda ? 1e-10 : types != ATTN_F32 ? 3e-4 : 1e-5;

    std::vector<float> ref;
    for (const config & c : configs) {
        const env_guard guard_msg  (env_msg,   c.msg   ? nullptr : "1");
        const env_guard guard_reuse(env_reuse, c.reuse ? nullptr : "1");
        const env_guard guard_fuse (env_fuse,  c.fuse  ? nullptr : "1");
        const std::string name = c.name;

        log.n_stacked_attn = -1;
        log.n_stacked_runs = -1;
        log.n_pass_msg     = 0;
        llama_model_ptr   model      = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER);
        const int         n_pass_msg = log.n_pass_msg;
        const std::string err_stack  = check_is_stacked(arch, looped, cuda, types, log);
        if (!err_stack.empty()) {
            return name + ": " + err_stack;
        }
        // the earlier layout keeps the queries of a layer in two tensors
        const int n_pass_msg_expected = loop && c.msg ? n_core : 0;
        if (n_pass_msg != n_pass_msg_expected) {
            return name + ": the messages of " + std::to_string(n_pass_msg) + " layers are one mix, not of " + std::to_string(n_pass_msg_expected);
        }

        // with the views: the backend asks for these nodes one after the other
        const std::vector<ggml_op> chain = { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_MUL_MAT };
        for (const size_t n_tokens : { 1, 2 }) {
            const decode_trace trace = trace_decode(model.get(), { tokens.begin(), tokens.begin() + n_tokens });
            int n_chains = 0;
            for (auto it = trace.nodes.begin(); (it = std::search(it, trace.nodes.end(), chain.begin(), chain.end())) != trace.nodes.end(); it += chain.size()) {
                n_chains++;
            }
            const bool one               = n_tokens == 1;
            const bool pass_msg          = one && n_pass_msg > 0;
            const int  n_chains_expected = one && c.reuse ? n_mix - n_again : 0;
            const int  n_mix_expected    = n_mix - (one && c.reuse ? n_again : 0) + (pass_msg ? 1 : n_core);
            const int  n_exact_expected  = pass_msg ? 2 : 0;
            if (n_chains != n_chains_expected || trace.n_mix != n_mix_expected || trace.n_mix_exact != n_exact_expected) {
                return name + ", " + std::to_string(n_tokens) + " tokens: " + std::to_string(n_chains) + " chains, " + std::to_string(trace.n_mix) +
                    " mixes and " + std::to_string(trace.n_mix_exact) + " exact products, not " + std::to_string(n_chains_expected) + ", " +
                    std::to_string(n_mix_expected) + " and " + std::to_string(n_exact_expected);
            }
        }

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx           = 0;
        ctx_params.n_ubatch        = 64;
        ctx_params.n_threads       = 4;
        ctx_params.n_threads_batch = 4;
        log.depth_mix_fused = 0;
        llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
        if (!lctx) {
            throw std::runtime_error("failed to create llama context");
        }
        const std::vector<float> logits = get_logits_single_token(model.get(), lctx.get(), { tokens.begin(), tokens.begin() + 32 });
        const int                fused  = log.depth_mix_fused;

        // the kernel takes the mixes in the one order only
        const int fused_expected = c.reuse && c.fuse ? expected_depth_mix_fused(loop || looped) : 0;
        if (cuda && fused != fused_expected) {
            return name + ": the log shows the forms " + std::to_string(fused) + " of the depth mix, not " + std::to_string(fused_expected);
        }

        if (ref.empty()) {
            ref = logits;
            continue;
        }
        const double err = nmse(ref, logits);
        if (!(err <= nmse_max)) {
            char buf[96];
            snprintf(buf, sizeof(buf), ": the logits differ from those without it by NMSE %.2e", err);
            return name + buf;
        }
        if (verbose) {
            LOG("check_depth_mix: %s, %s: logits NMSE %.2e\n", attn_types_name(types), c.name, err);
        }
    }
    return "";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t : inkling2_log {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        user_data_t * ud = (user_data_t *) user_data;
        sscanf(text, "post_load_data: merged %d loop controls", &ud->n_merged_ctrl);
        sscanf(text, "post_load_data: stacked the attention projections of %d layers in %d runs", &ud->n_stacked_attn, &ud->n_stacked_runs);
        ud->loop_ctrl_fused |= parse_loop_ctrl_fused(text);
        ud->rel_bias_fused  |= strstr(text, "relative-position bias fused") != nullptr;
        ud->kernel_q4       |= strstr(text, "banded decode kernel, K q4_0, V q4_0, 1 queries") != nullptr;
        ud->kv_store_fused  |= parse_kv_store_fused(text);
        ud->depth_mix_fused |= parse_depth_mix_fused(text);
        sscanf(text, "post_load_data: loop messages once per pass for one token, %d layers", &ud->n_pass_msg);
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        bool                            host_experts; // keep the experts in host memory, see host_experts_test
        size_t                          moe_cache_size;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, bool host_experts = false, size_t moe_cache_size = 0)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), host_experts(host_experts), moe_cache_size(moe_cache_size) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, true);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, true, 1536*1024);
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        // diffusion-gemma belongs here for the same reason as the other diffusion
        // decoders: it sets causal_attn = false, so the whole batch is one
        // encoder pass and n_ubatch must not be capped below n_tokens.
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1 || arch == LLM_ARCH_DIFFUSION_GEMMA;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            // inkling2 has no dense config, that pass runs the earlier looped layout
            const bool looped = !moe && arch == LLM_ARCH_INKLING2;
            if (!moe && moe_mandatory(arch) && !looped) {
                continue;
            }
            const std::string config_name = looped ? "Looped" : moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe || looped, 0, looped);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.host_experts && (!(moe || looped) || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.host_experts ? host_experts_overrides : nullptr;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[32] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty());
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (looped) {
                            char desc[128];
                            llama_model_desc(model_and_ctx_cpu.first.get(), desc, sizeof(desc));
                            if (std::string(desc).rfind("inkling2_loop ", 0) != 0) {
                                throw std::runtime_error("the looped inkling2 layout did not load as inkling2_loop: " + std::string(desc));
                            }
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        ud.n_merged_ctrl = -1;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // the looped layers take other matmuls for a single token (merged loop controls)
                        if (arch == LLM_ARCH_INKLING2_LOOP || looped) {
                            // split: the q, k and v controls of block 1 are separate
                            auto check = [&](llama_model * model, llama_context * lctx, const int n_expected, const char * name, const bool split = false) {
                                const int    n_merged    = ud.n_merged_ctrl;
                                const double nmse_single = check_single_token_decode(model, lctx, tokens, logits_dev);
                                const bool   count_ok    = n_expected < 0 || n_merged == n_expected;
                                if (count_ok && nmse_single <= 1e-4) {
                                    if (n_expected < 0) {
                                        return;
                                    }
                                    // the graph must read what the loader merged. One looped visit of a layer: two matmuls for q, k and v
                                    // (3 controls), one for ffn (1 control)
                                    const std::vector<std::string> merged = trace_decode(model, { tokens[0] }).merged;
                                    const int n_ffn    = n_expected == 0 ? 0 : looped ? 1 : 2;
                                    const int n_matmul = (n_expected - n_ffn)/3*2 + n_ffn;
                                    const bool split_ok = !split || std::none_of(merged.begin(), merged.end(),
                                            [](const std::string & weight) { return weight.rfind("blk.1.loop_qkv_", 0) == 0; });
                                    if ((int) merged.size() == n_matmul && split_ok) {
                                        return;
                                    }
                                    if (test_ok) {
                                        status_nmse = "\033[1;31mFAIL\033[0m (" + std::string(name) + " graph)";
                                        snprintf(nmse_str, sizeof(nmse_str), "(%d != %d)", (int) merged.size(), n_matmul);
                                    }
                                    test_ok = false;
                                    return;
                                }
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (" + std::string(name) + ")";
                                    if (count_ok) {
                                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_single);
                                    } else {
                                        snprintf(nmse_str, sizeof(nmse_str), "(%d != %d)", n_merged, n_expected);
                                    }
                                }
                                test_ok = false;
                            };

                            // 4 controls per core layer: two core layers, one in the earlier layout
                            const int n_expected = expected_merged_ctrl(dc.devs, looped ? 4 : 8);
                            check(model_and_ctx_dev.first.get(), lctx_dev, n_expected, "single");

                            // each core layer has one looped visit: two chains if merged (q, k and v, and ffn), else four
                            const int n_expected_cpu = expected_merged_ctrl({}, looped ? 4 : 8);
                            if (n_expected_cpu >= 0 && test_ok) {
                                const int n_layer_core = looped ? 1 : 2;
                                // two tokens take the separate weights
                                for (const size_t n_tokens : { 1, 2 }) {
                                    const bool merged            = n_expected_cpu > 0 && n_tokens == 1;
                                    const int  n_chains          = count_loop_ctrl_chains(model_and_ctx_cpu.first.get(), { tokens.begin(), tokens.begin() + n_tokens }, merged);
                                    const int  n_chains_expected = n_layer_core*(merged ? 2 : 4);
                                    if (n_chains != n_chains_expected && test_ok) {
                                        test_ok = false;
                                        status_nmse = "\033[1;31mFAIL\033[0m (chains, " + std::to_string(n_tokens) + " tokens)";
                                        snprintf(nmse_str, sizeof(nmse_str), "(%d != %d)", n_chains, n_chains_expected);
                                    }
                                }
                            }

                            // the CUDA backend must fuse them, not only find them in the graph
                            if (const int fused_expected = expected_loop_ctrl_fused(dc.devs, n_expected != 0)) {
                                // each trace has a context of its own, which logs the forms it fuses
                                ud.loop_ctrl_fused = 0;
                                trace_decode(model_and_ctx_dev.first.get(), { tokens[0] });
                                trace_decode(model_and_ctx_dev.first.get(), { tokens[0], tokens[1] });
                                if ((ud.loop_ctrl_fused & fused_expected) != fused_expected && test_ok) {
                                    test_ok = false;
                                    status_nmse = "\033[1;31mFAIL\033[0m (fused forms)";
                                    snprintf(nmse_str, sizeof(nmse_str), "(%d != %d)", ud.loop_ctrl_fused & fused_expected, fused_expected);
                                }
                            }

                            // one weight in another buffer: the q, k and v controls of that layer stay separate
                            if (dc.devs.size() == 1 && is_gpu(dc.devs[0]) && !dc.host_experts) {
                                const llama_model_tensor_buft_override split_ctrl_overrides[] = {
                                    { looped ? "blk\\.1\\.loop_k_gain" : "blk\\.1\\.loop_k_ctrl_gain", ggml_backend_cpu_buffer_type() },
                                    { nullptr, nullptr },
                                };
                                ud.n_merged_ctrl = -1;
                                auto model_and_ctx_split = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, split_ctrl_overrides);
                                check(model_and_ctx_split.first.get(), model_and_ctx_split.second.get(), std::max(0, n_expected - 3), "fallback", true);
                            }
                        }

                        if ((arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) && dc.devs.size() == 1 && !dc.host_experts) {
                            const std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dc.devs[0]));
                            for (const attn_types types : { ATTN_Q8_0, ATTN_MIXED }) {
                                const std::string err = reg != "CUDA" && reg != "MTL" ? "" :
                                    check_stacked_attn(arch, looped, dc.devs, reg == "CUDA", tokens, seed, stdev, types, ud, verbosity >= LOG_LEVEL_INFO);
                                if (err.empty()) {
                                    continue;
                                }
                                LOG("\n%s: stacked attention, %s, %s\n", __func__, attn_types_name(types), err.c_str());
                                if (test_ok) {
                                    // not the NMSE vs. CPU of the row, which passed
                                    status_nmse = "\033[1;31mFAIL\033[0m (stacked)";
                                    snprintf(nmse_str, sizeof(nmse_str), "(see above)");
                                }
                                test_ok = false;
                            }
                        }

                        if ((arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) && dc.devs.size() == 1 && !dc.host_experts) {
                            const std::string reg  = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dc.devs[0]));
                            const bool        cuda = reg == "CUDA";

                            const bool        info = verbosity >= LOG_LEVEL_INFO;

                            // what each check found, all of them run
                            std::vector<std::string> errs;
                            auto add_err = [&](const std::string & name, const std::string & err) {
                                if (!err.empty()) {
                                    errs.push_back(name + ": " + err);
                                }
                            };
                            if (cuda || reg == "CPU") {
                                add_err("check_kv_q4", check_kv_q4(arch, looped, dc.devs, cuda, tokens, seed, stdev, ud.kernel_q4, info));
                                for (const attn_types types : { ATTN_F32, ATTN_Q8_0, ATTN_MIXED }) {
                                    const std::string proj = std::string(", ") + attn_types_name(types);
                                    add_err("check_kv_qpos"   + proj, check_kv_qpos  (arch, looped, dc.devs, cuda, tokens, seed, stdev, types, ud, info));
                                    add_err("check_kv_store"  + proj, check_kv_store (arch, looped, dc.devs, cuda, tokens, seed, stdev, types, ud, info));
                                    add_err("check_depth_mix" + proj, check_depth_mix(arch, looped, dc.devs, cuda, tokens, seed, stdev, types, ud, info));
                                }
                            }

                            // the relative-position bias of a dense attention on CUDA: one chain per visit, for one token and for two.
                            // Without a CUDA device: the CPU graph with the choices of CUDA has them, and has none without
                            const int n_visit = arch == LLM_ARCH_INKLING2_LOOP ? 6 : looped ? 4 : 3;
                            for (const size_t n_tokens : { 1, 2 }) {
                                const std::vector<llama_token> batch_tokens(tokens.begin(), tokens.begin() + n_tokens);
                                int n_chains = 0;
                                if (cuda) {
                                    n_chains = count_rel_bias_chains(trace_decode(model_and_ctx_dev.first.get(), batch_tokens).nodes);
                                } else if (getenv("LLAMA_INKLING_AS_CUDA") == nullptr) {
                                    const int n_chains_cpu = count_rel_bias_chains(trace_decode(model_and_ctx_cpu.first.get(), batch_tokens).nodes);
                                    if (n_chains_cpu != 0) {
                                        add_err("graph", std::to_string(n_chains_cpu) + " relative-position bias chains in a graph that is not for CUDA");
                                    }
                                    const env_guard as_cuda("LLAMA_INKLING_AS_CUDA", "1");
                                    n_chains = count_rel_bias_chains(trace_decode(model_and_ctx_cpu.first.get(), batch_tokens).nodes);
                                } else {
                                    n_chains = n_visit;
                                }
                                if (n_chains != n_visit) {
                                    add_err("graph", std::to_string(n_chains) + " relative-position bias chains for " + std::to_string(n_tokens) +
                                        " tokens, not " + std::to_string(n_visit));
                                }
                            }
                            // and the CUDA backend fuses it: the context of the trace logs it
                            if (cuda && cuda_fuses_rel_bias()) {
                                ud.rel_bias_fused = false;
                                trace_decode(model_and_ctx_dev.first.get(), { tokens[0] });
                                if (!ud.rel_bias_fused) {
                                    add_err("graph", "the relative-position bias was not fused");
                                }
                            }
                            for (const std::string & err : errs) {
                                LOG("\n%s: relative attention, %s\n", __func__, err.c_str());
                                if (test_ok) {
                                    // not the NMSE vs. CPU of the row, which passed
                                    status_nmse = "\033[1;31mFAIL\033[0m (rel attn)";
                                    snprintf(nmse_str, sizeof(nmse_str), "(see above)");
                                }
                                test_ok = false;
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    // the looped layout loads as inkling2_loop, which is not saved
                    if (llama_arch_supports_save(arch) && !looped && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            // the hidden states of the prefix depend on the absolute position:
            // mistral-large4 scales attention by position, hunyuan/maincoder apply q/k norm weights after RoPE
            const bool pos_dependent = arch == LLM_ARCH_MISTRAL_LARGE4 || arch == LLM_ARCH_HUNYUAN_MOE ||
                                       arch == LLM_ARCH_HUNYUAN_DENSE  || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // exaone4 is SWA only with 64 layers, smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_EXAONE4 ? 64 : arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        return test_backends(arch_filter, seed, stdev, verbosity, target_backend);
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
