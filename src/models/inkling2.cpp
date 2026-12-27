#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

#include <algorithm>
#include <cstring>
#include <vector>

// max elements of the dense relative bias per attention call, and max chunks per layer
static constexpr int64_t n_kq_bias_max  = int64_t(1) << 29;
static constexpr int64_t n_kq_chunk_max = 64;
// ubatches up to this many tokens take the banded path over the padded n_kv
static constexpr int64_t n_tokens_banded_min = 32;

// the banded attention takes the distances from the positions when the cells are not the positions
// (several sequences in a unified cache, a wrapped SWA cache); LLAMA_INKLING_BANDED_POS=0 keeps those dense,
// =2 takes the positions for every banded ubatch (a check: the cells that are the positions give the same result)
// LLAMA_INKLING_BANDED_CAUSAL=0 keeps the mask input of the full-attention layers when the cache holds one sequence
static bool inkling2_banded_causal_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("LLAMA_INKLING_BANDED_CAUSAL");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

// ubatches of 2 to this many tokens over at most n_kv_dense_max cells take the dense attention with the indexed
// relative bias (one FA tile kernel), not the banded op and its merge. On a B200 the dense path is faster for 2 to 8
// tokens up to 128K cells; 16 tokens lose from 64K cells. LLAMA_INKLING_DENSE_NMAX and LLAMA_INKLING_DENSE_KV_MAX
// override them (for sweeps; NMAX=1 restores the banded path for every ubatch of 2+ tokens)
static constexpr int64_t n_tokens_dense_max = 8;
static constexpr int64_t n_kv_dense_max     = INT64_MAX;

// The FA tile kernel of CUDA reads F16 only. K and V of another type are copied to F16, all n_kv cells, by every such
// ubatch: 2 bytes per value, 4096 bytes per cell for Inkling 2 Mini with q4_0 K and V (625 MiB at 160K cells). The copy
// lies behind the output of the attention op (ggml_cuda_flash_attn_ext_get_alloc_size), in the compute buffer, and the
// graphs reserved at load do not hold it: a graph that needs more than they do makes the buffer grow, for good.
// Such caches stay dense only while the copy is at most this many bytes (8192 cells for the Mini), F16 K and V have no
// limit. LLAMA_INKLING_DENSE_COPY_MAX_MIB overrides the bytes (0: never dense with a copy), and LLAMA_INKLING_DENSE_KV_MAX,
// if set, is the limit in cells for every cache type
static constexpr int64_t n_dense_copy_max = int64_t(32) << 20;

// q4_0 K and V: a decode step over at least this many cells takes the banded attention in the full-attention layers on
// CUDA. Dense FA reads q4_0 in place, but with one block per Q head: each K/V row is read and unpacked once per Q head
// of its GQA group (3 times for Inkling 2 Mini). The banded decode kernel reads it once per group. The banded path has
// one more kernel per layer, the merge of the chunks (with LLAMA_KV_QPOS_DISABLE also the row gather of the shifted
// bias), and was about 30% slower at short context (unslothai/llama.cpp#386), so short chats stay dense. At 32K cells its op time was lower with a
// quantized cache (B200, q8_0: 56 us against 87 us, unslothai/llama.cpp commit 566ef55ac); q4_0 was not measured there.
// LLAMA_INKLING_BANDED_Q4_MIN_KV overrides the cells: 0 for every length, negative for never
static constexpr int64_t n_kv_banded_q4_min = 32768;

static int64_t inkling2_env_i64(const char * name, int64_t def) {
    const char * env = getenv(name);
    return env == nullptr ? def : std::max<int64_t>(0, atoll(env));
}

// the default holds on CUDA only: on Metal (M5 Max) the dense path is 2-3% slower at 3-16 tokens and 10-12% at 32K
// cells, and other backends were not measured, so they keep the banded path unless LLAMA_INKLING_DENSE_NMAX is set
static int64_t inkling2_dense_n_max(bool cuda) {
    static const int64_t v = inkling2_env_i64("LLAMA_INKLING_DENSE_NMAX", -1);
    return getenv("LLAMA_INKLING_DENSE_NMAX") ? v : (cuda ? n_tokens_dense_max : 1);
}

// the cells a dense few-token ubatch may span. n_copy_cell: bytes per cell of the F16 copy of K and V, 0 without a copy
// LLAMA_INKLING_DENSE_KV_MAX is read once, LLAMA_INKLING_DENSE_COPY_MAX_MIB at each graph build, so that a test can change it
static int64_t inkling2_dense_kv_max(int64_t n_copy_cell) {
    static const bool    is_set = getenv("LLAMA_INKLING_DENSE_KV_MAX") != nullptr;
    static const int64_t v      = inkling2_env_i64("LLAMA_INKLING_DENSE_KV_MAX", n_kv_dense_max);
    if (is_set || n_copy_cell <= 0) {
        return v;
    }
    const char *  env        = getenv("LLAMA_INKLING_DENSE_COPY_MAX_MIB");
    const int64_t n_copy_max = env == nullptr ? n_dense_copy_max : std::clamp<int64_t>(atoll(env), 0, INT64_MAX >> 20) << 20;
    return n_copy_max/n_copy_cell;
}

// read at each graph build, so that a test can change it
static int64_t inkling2_banded_q4_min_kv() {
    const char *  env = getenv("LLAMA_INKLING_BANDED_Q4_MIN_KV");
    const int64_t v   = env == nullptr ? n_kv_banded_q4_min : atoll(env);
    return v < 0 ? INT64_MAX : v;
}

// the cache types that dense CUDA FA converts to F16 whole at every decode step
static bool inkling2_kv_converted(ggml_type tk, ggml_type tv) {
    return tk == tv ?
        tk == GGML_TYPE_Q4_1 || tk == GGML_TYPE_Q5_0 || tk == GGML_TYPE_Q5_1 :
        tk == GGML_TYPE_Q8_0 && (tv == GGML_TYPE_Q4_0 || tv == GGML_TYPE_F16);
}

// LLAMA_INKLING_AS_CUDA=1: every layer takes the graph choices that are made for a layer on CUDA only: the banded decode
// step, the limit of the F16 copy, the node order of the dense bias, the exact bias product of the banded attention and the order of
// the depth mixes, and the message queries of a looped model are merged in host memory too (for tests of the graph without a CUDA
// device)
bool llama_model_inkling2::env_as_cuda() {
    const char * env = getenv("LLAMA_INKLING_AS_CUDA");
    return env != nullptr && atoi(env) != 0;
}

// LLAMA_INKLING_BANDED_BIAS_TF32=n: ubatches of n tokens or more have the bias product of the banded attention without the request for
// exact FP32 (1: every ubatch, 0: none; to measure what the request costs)
static bool inkling2_banded_bias_tf32(int64_t n_tokens) {
    static const int64_t n_min = inkling2_env_i64("LLAMA_INKLING_BANDED_BIAS_TF32", 0);
    return n_min > 0 && n_tokens >= n_min;
}

static int inkling2_banded_pos_mode() {
    static const int mode = [] {
        const char * env = getenv("LLAMA_INKLING_BANDED_POS");
        return env == nullptr ? 1 : std::clamp(atoi(env), 0, 2);
    }();
    return mode;
}

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        // tensors are allocated in the order they are created: these six in the order of attn_stack::run, so that post_load_data can
        // merge them. The sinks last, their few rows may not end on the alignment of the buffer
        layer.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk             = create_tensor(tn(LLM_TENSOR_ATTN_K,         "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv             = create_tensor(tn(LLM_TENSOR_ATTN_V,         "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.attn_rel       = create_tensor(tn(LLM_TENSOR_ATTN_REL,       "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.attn_q_clip = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP, "weight", i), {n_embd_head, n_head}, 0);

        // relative-position bias
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms (adjacent, for attn_stack::qkv_norm), and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

bool llama_model_inkling2::can_merge_weights(const std::vector<ggml_tensor *> & parts, ggml_type type) const {
    const ggml_tensor * first = parts[0];
    if (split_mode() == LLAMA_SPLIT_MODE_TENSOR || !first || !first->buffer || !first->data) {
        return false;
    }
    // the default buffer type of a device: the extra CPU types may store the weights in another layout
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(first->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!dev || buft != ggml_backend_dev_buffer_type(dev)) {
        return false;
    }
    for (const ggml_tensor * w : parts) {
        // build_lora_mm looks scales, rotations and precisions up by weight
        if (!w || w->type != type || w->ne[0] != first->ne[0] || !ggml_is_contiguous(w) || w->view_src || w->buffer != first->buffer ||
                w_scales.get(w) || w_scales.get_input(w) || hdmd.rot.count(w) ||
                prec_policy.prec_acc.count(w) || prec_policy.prec_src1.count(w)) {
            return false;
        }
    }
    return true;
}

ggml_tensor * llama_model_inkling2::merge_weights(ggml_context * ctx, const ggml_tensor * first, int64_t n_rows, int64_t n_batch, const char * name, int il) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, first->type, first->ne[0], n_rows, n_batch);
    ggml_format_name(t, "blk.%d.%s.merged", il, name);
    if (ggml_backend_tensor_alloc(first->buffer, t, first->data) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error(format("failed to initialize tensor %s", t->name));
    }
    return t;
}

// whether the weights follow each other in their buffer with nothing but the padding of the allocator between them, and
// would still start on its alignment without that padding
static bool inkling2_weights_in_sequence(const std::vector<ggml_tensor *> & parts) {
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(parts[0]->buffer);
    const size_t align = ggml_backend_buft_get_alignment(buft);

    const char * next = (const char *) parts[0]->data;
    size_t       offs = 0;
    for (const ggml_tensor * w : parts) {
        if (w->data != next || offs % align != 0) {
            return false;
        }
        next += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, w), align);
        offs += ggml_nbytes(w);
    }
    return true;
}

// move weights that are in sequence together. CUDA pads the last row of each quantized weight to MATRIX_ROW_PADDING values; between
// merged rows there is no padding, and behind the last weight the merged tensor clears its own (merge_weights)
static void inkling2_close_gaps(const std::vector<ggml_tensor *> & parts) {
    char * data = (char *) parts[0]->data;
    std::vector<uint8_t> buf;
    for (ggml_tensor * w : parts) {
        const size_t size = ggml_nbytes(w);
        if (w->data != data) {
            // to a lower address, over the padding and the old place of this weight only
            buf.resize(size);
            ggml_backend_tensor_get(w, buf.data(), 0, size);
            w->data = data;
            ggml_backend_tensor_set(w, buf.data(), 0, size);
        }
        data += size;
    }
}

// Stacked attention projections: one matmul for the q, gate, k, v, relative-position and sink projections of a token instead of six.
// Every output row keeps its own dot product. Where q, k and v have inputs of their own, these are the three columns of the
// matmul, and each projection is read from the column of its input.
// Where the types are mixed, each run of neighbours in Q8_0 is one matmul, with one column if its projections share an input.
// The approach (stacked weights, the inputs as columns, one norm for the q, k and v inputs) comes from TernaryNet's llama.cpp fork (MIT).
// There the loader places the weights in a stack; here they are created in stack order and moved together after loading, which takes no
// device memory. A layer that does not qualify keeps its separate matmuls, as do larger batches and LoRA adapters (build_layer).
// LLAMA_STACKED_ATTN_DISABLE=1 at load: none are stacked
void llama_model_inkling2::post_load_data() {
    const int n_layer = n_layer_phys();
    attn_stacks.assign(n_layer, {});

    const char * disable = getenv("LLAMA_STACKED_ATTN_DISABLE");
    if (disable && atoi(disable) != 0) {
        LLAMA_LOG_INFO("%s: stacked the attention projections of 0 layers in 0 runs, kept %d separate (LLAMA_STACKED_ATTN_DISABLE)\n", __func__, n_layer);
        return;
    }

    ggml_init_params ctx_params = {
        /*.mem_size   =*/ 4*n_layer*ggml_tensor_overhead(), // up to three runs and the norm
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_attn_stacks.reset(ggml_init(ctx_params));
    if (!ctx_attn_stacks) {
        throw std::runtime_error("failed to create the context for the stacked attention weights");
    }

    // whether the weights can be one matmul.
    // Q8_0 only: up to 4 columns CUDA computes each row and column as it does a single column (mul_mat_vec_q), while some
    // other types change to another kernel at 3 columns (ggml_cuda_mmq_few_min_ncols). Not so on NVIDIA compute capability
    // 10.0 and above: there a single Q8_0 column is multiplied with F32 activations (ggml_cuda_should_use_mmvq_f32) and
    // the three columns of a stack with activations rounded to 8 bits, so the stacked path is the coarser one
    auto stackable = [&](const std::vector<ggml_tensor *> & parts) {
        if (!can_merge_weights(parts, GGML_TYPE_Q8_0) || !inkling2_weights_in_sequence(parts)) {
            return false;
        }
        // backends that read the weights as the loader wrote them: some others rearrange quantized weights in place. Not the CPU, where
        // three columns are three times the work
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(parts[0]->buffer));
        const std::string reg = dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "";
        return reg == "CUDA" || reg == "MTL";
    };

    int n_stacked = 0;
    int n_runs    = 0;
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = layers[il];

        const std::vector<ggml_tensor *> proj = { l.wq, l.wqkv_gate, l.wk, l.wv, l.attn_rel, l.attn_sink_proj };

        const bool is_swa = hparams.is_swa(il);
        if (!is_swa) {
            // the graph gives the stack the q, k and v inputs as one tensor, which a layer without attn_res_query does not have
            // (build_layer; the first layer, which no loop visits)
            if (!l.attn_res_query) {
                continue;
            }
            const std::vector<ggml_tensor *> norm = { l.attn_q_inp_norm, l.attn_k_inp_norm, l.attn_v_inp_norm };
            if (!can_merge_weights(norm, GGML_TYPE_F32) || !inkling2_weights_in_sequence(norm)) {
                continue;
            }
            // nothing to move: CUDA and Metal put no padding between F32 weights that are in sequence
            if ((const char *) norm[2]->data - (const char *) norm[0]->data != (ptrdiff_t) (2*ggml_nbytes(norm[0]))) {
                continue;
            }
        }

        // the longest runs of neighbours that can be one matmul
        auto & stack = attn_stacks[il];
        for (size_t first = 0, end; first < proj.size(); first = end) {
            std::vector<ggml_tensor *> run = { proj[first] };
            for (end = first + 1; end < proj.size(); ++end) {
                run.push_back(proj[end]);
                if (!stackable(run)) {
                    run.pop_back();
                    break;
                }
            }
            if (run.size() == 1) {
                continue;
            }
            inkling2_close_gaps(run);
            int64_t n_rows = 0;
            for (const ggml_tensor * w : run) {
                n_rows += w->ne[1];
            }
            stack.runs.push_back({ merge_weights(ctx_attn_stacks.get(), run[0], n_rows, 1, "attn_proj", il), (int) first, (int) run.size() });
        }
        if (stack.runs.empty()) {
            continue;
        }
        if (!is_swa) {
            stack.qkv_norm = merge_weights(ctx_attn_stacks.get(), l.attn_q_inp_norm, 3, 1, "attn_qkv_inp_norm", il);
        }
        n_runs += stack.runs.size();
        n_stacked++;
    }

    // a looped visit of a stacked layer takes the stack only with merged loop controls (build_layer)
    LLAMA_LOG_INFO("%s: stacked the attention projections of %d layers in %d runs, kept %d separate (a looped visit needs merged loop controls too)\n",
            __func__, n_stacked, n_runs, n_layer - n_stacked);
}

// the banded decode step (decode_banded in build_inputs) needs a context of one sequence: say so where nothing else keeps it off
void llama_model_inkling2::log_context_hints(const llama_cparams & cparams, ggml_type type_k, ggml_type type_v) const {
    const bool q4_banded = type_k == GGML_TYPE_Q4_0 && type_v == GGML_TYPE_Q4_0 && (int64_t) cparams.n_ctx >= inkling2_banded_q4_min_kv();
    if (cparams.n_seq_max == 1 || !cparams.flash_attn || !(inkling2_kv_converted(type_k, type_v) || q4_banded)) {
        return;
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t     hd  = hparams.n_embd_head_k(il);
        ggml_backend_dev_t dev = dev_layer(il);
        if (!hparams.is_swa(il) && (hd == 64 || hd == 128) && dev &&
                (env_as_cuda() || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0)) {
            LLAMA_LOG_WARN("%s: n_seq_max = %u turns off the faster decoding of long chats with a %s / %s KV cache, use -np 1 to turn it on\n",
                    __func__, cparams.n_seq_max, ggml_type_name(type_k), ggml_type_name(type_v));
            return;
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    return ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
// the normalized blocks, newest first, [n_embd, n, n_tokens] and transposed [n, n_embd, n_tokens]
// a block is normalized once per graph, and each block list is stacked once and shared by every mix over it
const llama_model_inkling2::graph::block_stack * llama_model_inkling2::graph::stack(const std::vector<ggml_tensor *> & blocks, ggml_backend_dev_t dev) {
    if (blocks.empty()) {
        return nullptr;
    }
    // one stack per device, so that a split does not pull another device's stack
    const auto key = std::make_pair(dev, blocks);
    auto it = block_stacks.find(key);
    if (it != block_stacks.end()) {
        return &it->second;
    }
    const std::vector<ggml_tensor *> prefix(blocks.begin(), blocks.end() - 1);
    const block_stack * prev = stack(prefix, dev);

    ggml_tensor * normed = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, blocks.back(), n_embd, 1, n_tokens), 1e-6f);
    ggml_tensor * normed_t = ggml_reshape_3d(ctx0, normed, 1, n_embd, n_tokens);

    block_stack st;
    st.states   = prev ? ggml_concat(ctx0, normed,   prev->states,   1) : normed;
    st.states_t = prev ? ggml_concat(ctx0, normed_t, prev->states_t, 0) : normed_t;
    return &block_stacks.emplace(key, st).first->second;
}

// rows [blocks.back(), ..., blocks.front(), cur], each RMS-normalized; shared by every mix over the same blocks and cur
const llama_model_inkling2::graph::block_stack & llama_model_inkling2::graph::mix_rows(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_backend_dev_t dev) {
    auto key = std::make_pair(dev, blocks);
    key.second.push_back(cur);
    block_stack & all = mix_states[key];
    if (!all.states) {
        ggml_tensor * normed   = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), 1e-6f);
        ggml_tensor * normed_t = ggml_reshape_3d(ctx0, normed, 1, n_embd, n_tokens);

        const block_stack * st = stack(blocks, dev);
        all.states   = st ? ggml_concat(ctx0, st->states,   normed,   1) : normed;
        all.states_t = st ? ggml_concat(ctx0, st->states_t, normed_t, 0) : normed_t;
    }
    return all;
}

// LLAMA_DEPTH_MIX_REUSE_DISABLE=1: the mixes of one token on CUDA as those of a larger batch: with a transposed stack, a stack of its
// own for the output, and every mix computed where it is used. Read at each graph build, so that a test can change it
static bool inkling2_depth_mix_reuse() {
    const char * env = getenv("LLAMA_DEPTH_MIX_REUSE_DISABLE");
    return env == nullptr || atoi(env) == 0;
}

ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query, int il, bool share_rows) {
    ggml_backend_dev_t dev = il < 0 ? nullptr : model.dev_layer(il);

    // One token on CUDA: the transposed rows are a copy of the plain ones, made right before the weighted sum. This is the chain that
    // the backend fuses with the norm of cur (ggml_cuda_match_depth_mix). The kernel reads the plain rows and leaves the copy out, so
    // no transposed stack is computed. The output takes the stack of the layers on its device
    ggml_backend_dev_t dev_mix = il < 0 ? model.dev_output() : dev;
    const bool reuse = n_tokens == 1 && !share_rows && !blocks.empty() && as_cuda(dev_mix) && inkling2_depth_mix_reuse();
    if (reuse) {
        dev = dev_mix;
    }

    const block_stack & all = mix_rows(blocks, cur, dev);

    // every pass of a looped model starts with the same mix: the prelude, its blocks and the query of the first core layer. A weight
    // in host memory is a view of its own in each visit (llama_model_shared_host_views)
    const bool is_whole_view = query->view_src && query->view_offs == 0 && ggml_are_same_shape(query, query->view_src);
    auto key = std::make_pair(std::make_pair(dev, blocks), is_whole_view ? query->view_src : query);
    key.first.second.push_back(cur);
    if (reuse) {
        auto it = mixes.find(key);
        if (it != mixes.end()) {
            return it->second;
        }
    }

    ggml_tensor * states   = all.states;
    ggml_tensor * states_t = reuse ? ggml_cont(ctx0, ggml_transpose(ctx0, all.states)) : all.states_t;

    // one token: the query broadcasts as is
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    ggml_tensor * res = ggml_mul_mat(ctx0, scores, states_t); // [n_queries, n_embd, n_tokens]
    if (reuse) {
        mixes.emplace(std::move(key), res);
    }
    return res;
}

ggml_tensor * llama_model_inkling2::graph::mix_queries(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * queries, ggml_backend_dev_t dev) {
    GGML_ASSERT(n_tokens == 1);
    const block_stack & all = mix_rows(blocks, cur, dev);

    ggml_tensor * scores = ggml_mul_mat(ctx0, all.states, queries); // [n_rows, n_queries]
    ggml_tensor * p      = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);
    ggml_tensor * res    = ggml_mul_mat(ctx0, all.states_t, p);

    // the CUDA backend has cuBLAS compute these two products, by default with TF32, which rounds the factors to 11 bits
    if (as_cuda(dev)) {
        ggml_prec_set_acc(scores, GGML_PREC_F32_PEDANTIC);
        ggml_prec_set_acc(res,    GGML_PREC_F32_PEDANTIC);
    }
    return res;
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // the inputs first, so that the conv chain from the concat to the scale is consecutive in the graph
    ggml_build_forward_expand(gf, cur);
    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        // the inputs channel-major once, [n_channels, n_conv - 1 + n_seq_tokens, n_seqs]: each lag is a row offset
        ggml_tensor * xt = ggml_cont(ctx0, ggml_transpose(ctx0, x));

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_4d(ctx0, dynamic, 1, n_heads, n_seq_tokens, n_seqs,
                    dynamic->nb[1], dynamic->nb[2], n_seq_tokens*dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_4d(ctx0, xt, n_channels/n_heads, n_heads, n_seq_tokens, n_seqs,
                    (n_channels/n_heads)*xt->nb[0], xt->nb[1], xt->nb[2], (n_conv - 1 - lag)*xt->nb[1]);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1));
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
// cur_norm and message_norm are cur and message RMS-normalized
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * cur_norm, ggml_tensor * message, ggml_tensor * message_norm,
        const loop_layer & loop, int ctrl) {
    // LoRA adapters are looked up by weight
    if (ctrl == LOOP_CTRL_FFN && loop.ctrl_fg_ffn && n_tokens == 1 && loras->empty()) {
        // the down weight is as loaded, not checked by can_merge_weights: it may have a scale, a rotation or a precision
        ggml_tensor * gate = build_lora_mm(loop.ctrl_down[ctrl], control_input(cur, message));
        ggml_tensor * fg   = ggml_mul_mat(ctx0, loop.ctrl_fg_ffn, gate); // [2*n_embd, 1]
        return control_update(cur, message,
                ggml_view_2d(ctx0, fg, n_embd, 1, fg->nb[1], 0),
                ggml_view_2d(ctx0, fg, n_embd, 1, fg->nb[1], n_embd*fg->nb[0]));
    }

    ggml_tensor * gate = ggml_concat(ctx0, cur_norm, message_norm, 0);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    return control_update(cur, message, build_lora_mm(loop.ctrl_forget[ctrl], gate), build_lora_mm(loop.ctrl_gain[ctrl], gate));
}

ggml_tensor * llama_model_inkling2::graph::control_update(ggml_tensor * cur, ggml_tensor * message, ggml_tensor * forget, ggml_tensor * gain) {
    forget = ggml_tanh(ctx0, forget);
    gain   = ggml_tanh(ctx0, gain);

    // backends fuse this chain by the order of its ops
    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

// cur and message [n_embd, n] RMS-normalized and joined, [2*n_embd, 1, n]: one norm over the rows of both
ggml_tensor * llama_model_inkling2::graph::control_input(ggml_tensor * cur, ggml_tensor * message) {
    const int64_t n = cur->ne[1];
    ggml_tensor * rows = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n), ggml_reshape_3d(ctx0, message, n_embd, 1, n), 1);
    return ggml_reshape_3d(ctx0, ggml_rms_norm(ctx0, rows, 1e-6f), 2*n_embd, 1, n);
}

// control() for q, k and v at once, with the merged weights: row j of the result is the input of control j
ggml_tensor * llama_model_inkling2::graph::control_qkv(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop) {
    // matrix j of the merged weights times row j
    ggml_tensor * gate = ggml_mul_mat(ctx0, loop.ctrl_down_qkv, control_input(cur, message)); // [rank, 1, 3]
    ggml_tensor * fg   = ggml_mul_mat(ctx0, loop.ctrl_fg_qkv, gate);                          // [2*n_embd, 1, 3]
    fg = ggml_reshape_2d(ctx0, fg, 2*n_embd, 3);

    return control_update(cur, message,
            ggml_view_2d(ctx0, fg, n_embd, 3, fg->nb[1], 0),
            ggml_view_2d(ctx0, fg, n_embd, 3, fg->nb[1], n_embd*fg->nb[0]));
}

bool llama_model_inkling2::graph::as_cuda(ggml_backend_dev_t dev) const {
    return all_as_cuda || (dev && strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0);
}

bool llama_model_inkling2::graph::use_banded(int il, bool swa) {
    const auto * cache = swa ? attn->mctx->get_swa() : attn->mctx->get_base();
    const int64_t hd = hparams.n_embd_head_k(il);
    // quantized K/V too: the dense fallback materializes an n_kv x n_tokens x n_head bias, far more than the cache saves
    const auto type_ok = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || ggml_is_quantized(t);
    };
    if (!(inp->n_kv_banded[swa] > 0 && (hd == 64 || hd == 128) && hparams.n_embd_head_v(il) == hd &&
            type_ok(cache->type_k()) && type_ok(cache->type_v()) && !cache->get_k_scale(il) && !cache->get_v_scale(il) &&
            (swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw)->ne[3] == 1)) {
        return false;
    }
    ggml_backend_dev_t dev = model.dev_layer(il);
    if (!dev) {
        return false;
    }
    if (decode_banded && !as_cuda(dev)) {
        return false;
    }
    for (const auto & [key, ok] : banded_dev_ok) {
        if (key.first == swa && key.second == dev) {
            return ok;
        }
    }
    const int64_t nh  = hparams.n_head(il);
    const int64_t nkv = hparams.n_head_kv(il);
    ggml_tensor * pq = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, hd, 1, nh, 1);
    ggml_tensor * pk = ggml_new_tensor_4d(ctx0, cache->type_k(), hd, 1, nkv, 1);
    ggml_tensor * pv = ggml_new_tensor_4d(ctx0, cache->type_v(), hd, 1, nkv, 1);
    ggml_tensor * pm = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, 1, 1, 1, 1);
    ggml_tensor * pr = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, nh, 1, 1);
    ggml_tensor * op = ggml_flash_attn_ext_banded(ctx0, pq, pk, pv, pm, pr, 1.0f, 1);
    ggml_flash_attn_ext_add_sinks(op, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, nh, 1, 1));
    if (inp->self_k_pos[swa]) {
        ggml_flash_attn_ext_banded_set_pos(op, ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1), ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1));
    } else if (!swa && inp->banded_q_pos) {
        ggml_flash_attn_ext_banded_set_pos(op, nullptr, ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1));
    }
    ggml_prec_set_acc(op, GGML_PREC_F32);
    const bool ok = ggml_backend_dev_supports_op(dev, op);
    banded_dev_ok.push_back({ { swa, dev }, ok });
    return ok;
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    attn = inp->get_attn();
    recr = inp->get_recr();

    // banded FA. Ubatches of 2 to n_tokens_banded_min tokens (drafts, prompt tails) span the padded n_kv, which changes
    // only every 256 cells, so that their graph is reused. A decode step stays dense: the FA vec kernel is faster there,
    // and the reserved tg graph (one token over the whole cache) holds its bias, except with a cache type that dense
    // CUDA FA converts to F16 whole every step (it reads F16 / BF16 / q8_0 / q4_0 in place), or with q4_0 over a long
    // chat (n_kv_banded_q4_min): then the full-attention layers of a single-sequence context take the banded kernel
    const auto * base = attn->mctx->get_base();
    const ggml_type tk = base->type_k();
    const ggml_type tv = base->type_v();
    const bool kv_converted = inkling2_kv_converted(tk, tv);
    all_as_cuda = llama_model_inkling2::env_as_cuda();
    // the values per cell of the K and V that the full-attention layers on CUDA read: of the widest such layer, 0 if none
    int64_t n_k_cuda = 0;
    int64_t n_v_cuda = 0;
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.is_swa(il) && as_cuda(model.dev_layer(il))) {
            n_k_cuda = std::max<int64_t>(n_k_cuda, hparams.n_embd_k_gqa(il));
            n_v_cuda = std::max<int64_t>(n_v_cuda, hparams.n_embd_v_gqa(il));
        }
    }
    // q4_0: only where a full-attention layer runs on CUDA, the other backends keep their dense graph. The padded n_kv
    // is part of can_reuse(), so a reused graph made the same choice
    const bool q4_banded = tk == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q4_0 && n_k_cuda > 0 &&
        (int64_t) base->get_n_kv() >= inkling2_banded_q4_min_kv();
    decode_banded = n_tokens == 1 && cparams.n_seq_max == 1 && (kv_converted || q4_banded);
    // a few-token ubatch (speculative verify, prompt tails) over a short enough cache stays dense too: the FA tile
    // kernel with the indexed bias beats the banded op plus its merge there. n_kv is part of can_reuse(), so a reused
    // graph made the same choice
    // layers left on the CPU keep the CUDA choice of a partly offloaded model; any other GPU backend turns it off
    bool dense_cuda = true;
    for (uint32_t il = 0; il < hparams.n_layer() && dense_cuda; ++il) {
        ggml_backend_dev_t dev = model.dev_layer(il);
        const char * reg = dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "CPU";
        dense_cuda = strcmp(reg, "CUDA") == 0 || strcmp(reg, "CPU") == 0;
    }
    // the bytes per cell of the F16 copy that the FA tile kernel makes, see n_dense_copy_max: only on CUDA
    const int64_t n_copy_cell = sizeof(ggml_fp16_t)*((tk == GGML_TYPE_F16 ? 0 : n_k_cuda) + (tv == GGML_TYPE_F16 ? 0 : n_v_cuda));
    const bool small_dense = n_tokens > 1 && n_tokens <= inkling2_dense_n_max(dense_cuda) && !kv_converted &&
        (int64_t) base->get_n_kv() <= inkling2_dense_kv_max(n_copy_cell);
    inp->banded     = cparams.flash_attn && ((n_tokens > 1 && !small_dense) || decode_banded);
    inp->banded_pad = n_tokens <= n_tokens_banded_min;
    // the cells of several sequences, or of a wrapped cache, are not the positions: the banded attention then
    // takes the distances from the positions of the cells and the queries; disabled, those ubatches are dense
    inp->banded_pos = inp->banded ? inkling2_banded_pos_mode() : 0;
    // the positions of the n_kv_banded cells of a cache, filled at set_input
    auto k_pos = [&](int i) {
        inp->self_k_pos[i] = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp->n_kv_banded[i]);
        ggml_set_input(inp->self_k_pos[i]);
        ggml_set_name(inp->self_k_pos[i], i ? "attn_inp_k_pos_swa" : "attn_inp_k_pos");
    };
    // that decode step keeps the small SWA view dense, in the reserve too
    inp->banded_swa_dense = decode_banded;
    // the causal attention without a mask (below) runs on the CUDA and CPU kernels only
    bool causal_devs = true;
    for (uint32_t il = 0; il < hparams.n_layer() && causal_devs; ++il) {
        if (hparams.is_swa(il)) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer(il);
        const char * reg = dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "";
        causal_devs = strcmp(reg, "CUDA") == 0 || strcmp(reg, "CPU") == 0;
    }
    const bool causal_ok = inp->banded && cparams.n_seq_max == 1 && cparams.causal_attn && n_tokens <= 65535 &&
        causal_devs && inkling2_banded_causal_enabled();
    inp->banded_causal_ok = causal_ok;
    // the cells of each cache and whether they take the positions, the decision can_reuse() repeats
    bool use_pos[2];
    inp->get_n_kv_banded(attn->mctx, ubatch, inp->n_kv_banded, use_pos, inp->banded_q_pos);
    for (int i = 0; i < 2; ++i) {
        if (use_pos[i]) {
            k_pos(i);
        }
    }
    // the band of a padded span is shifted by the padding; with the positions the distances need no shift
    for (int i = 0; i < 2 && inp->banded_pad; ++i) {
        if (inp->n_kv_banded[i] > 0 && !inp->self_k_pos[i] && !(i == 0 && inp->banded_q_pos)) {
            ggml_tensor *& shift = inp->self_rel_shift[i];
            shift = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (i ? hparams.n_swa : hparams.n_relative_extent) + inp->n_rel_pad);
            ggml_set_input(shift);
            ggml_set_name(shift, i ? "attn_inp_rel_shift_swa" : "attn_inp_rel_shift");
        }
    }

    // a cache of one sequence: a cell is visible iff its distance to the query is not negative (empty cells have no
    // position), so the full-attention layers need no mask, an n_kv x n_tokens F16 input (1 GiB at 1M cells and 512
    // tokens, on the host and on the device). Without the positions the distance is a cell difference, which hides
    // nothing before the sequence: it must start at cell 0 (n_kv_banded is then pos_max + 1, the cells before a later
    // start are masked by the mask path); padded spans without the positions measure the distance from the padded tail
    // and keep the mask, unless they have the position of the query
    banded_causal = causal_ok && inp->n_kv_banded[0] > 0 &&
        (inp->self_k_pos[0] || inp->banded_q_pos || (!inp->banded_pad && ubatch.pos != nullptr &&
            inp->n_kv_banded[0] == (uint32_t) ubatch.pos[n_tokens - 1] + 1));

    ggml_tensor * inp_pos = build_inp_pos();
    // the query positions of the banded attention
    q_pos_banded = ggml_view_1d(ctx0, inp_pos, n_tokens, 0);
    if (inp->banded_q_pos) {
        // the input itself, which the device gets for tau anyway: a view of it would be a second copy
        GGML_ASSERT(inp_pos->ne[0] == n_tokens);
        q_pos_banded = inp_pos;
    }
    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages_rows, const loop_layer * loop) {
    GGML_ASSERT(!messages_rows == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the messages, and their rows RMS-normalized once; the message of controller ctrl, [n_embd, n_tokens], is a view of either
    ggml_tensor * messages_norm = messages_rows ? ggml_rms_norm(ctx0, messages_rows, 1e-6f) : nullptr;
    auto message = [&](ggml_tensor * t, int ctrl) {
        return ggml_view_2d(ctx0, t, n_embd, n_tokens, t->nb[2], ctrl*t->nb[1]);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // one token: the q, k and v controls as one batch; LoRA adapters are looked up by weight
    const bool merged_ctrl = messages_rows && n_tokens == 1 && loop->ctrl_down_qkv && loop->ctrl_fg_qkv && loras->empty();

    // one token: the projections as one matmul, see llama_model_inkling2::post_load_data
    const auto & stacks = static_cast<const llama_model_inkling2 &>(model).attn_stacks;
    const llama_model_inkling2::attn_stack * merged = n_tokens == 1 && loras->empty() && (size_t) ip < stacks.size() ? &stacks[ip] : nullptr;
    const bool stacked = merged && !merged->runs.empty();

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    ggml_tensor * inputs_qkv = nullptr; // one token, merged_ctrl or stacked: the Q, K and V inputs as the rows of [n_embd, 3]
    auto split_inputs = [&]() {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = ggml_view_2d(ctx0, inputs_qkv, n_embd, 1, inputs_qkv->nb[1], j*inputs_qkv->nb[1]);
        }
    };
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query, il);
        if (!is_swa && (merged_ctrl || (stacked && !messages_rows))) {
            inputs_qkv = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, mixed)), n_embd, 3);
        } else if (is_swa) {
            // one query, already contiguous
            inputs[0] = inputs[1] = inputs[2] = ggml_reshape_2d(ctx0, mixed, n_embd, n_tokens);
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], j*mixed->nb[0])), n_embd, n_tokens);
            }
        }
    }

    if (merged_ctrl) {
        if (!inputs_qkv) {
            inputs_qkv = ggml_repeat_4d(ctx0, inputs[0], n_embd, 3, 1, 1);
        }
        // the q, k and v messages are adjacent rows
        static_assert(LOOP_CTRL_K == LOOP_CTRL_Q + 1 && LOOP_CTRL_V == LOOP_CTRL_Q + 2, "the q, k and v controls must be adjacent");
        inputs_qkv = control_qkv(inputs_qkv, ggml_view_2d(ctx0, messages_rows, n_embd, 3, messages_rows->nb[1], LOOP_CTRL_Q*messages_rows->nb[1]), *loop);
        if (is_swa) {
            // one norm weight for the three rows
            inputs_qkv = build_norm(inputs_qkv, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
        // a full-attention layer with a stack splits after its norm, below
        if (is_swa || !stacked) {
            split_inputs();
        }
    } else if (messages_rows) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        ggml_tensor * inputs_norm[3] = {};
        for (int j = 0; j < 3; ++j) {
            // a SWA layer normalizes its one input once
            inputs_norm[j] = j > 0 && inputs[j] == inputs[0] ? inputs_norm[0] : ggml_rms_norm(ctx0, inputs[j], 1e-6f);
        }
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], inputs_norm[j], message(messages_rows, LOOP_CTRL_Q + j), message(messages_norm, LOOP_CTRL_Q + j),
                    *loop, LOOP_CTRL_Q + j);
            if (is_swa) {
                inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
            }
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    }

    // SWA layers are normalized above
    if (!is_swa && stacked && inputs_qkv) {
        inputs_qkv = build_norm(inputs_qkv, merged->qkv_norm, nullptr, LLM_NORM_RMS, il);
        split_inputs();
    } else if (!is_swa) {
        inputs_qkv = nullptr;
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // the projections of the normalized inputs: rows of the matmul of their run, at the column of their input, or a matmul each.
    // In the order of attn_stack::run, with the input of each; the order of the ops is that of their first use below
    const std::pair<ggml_tensor *, int> weights[] = {
        { layer.wq, 0 }, { layer.wqkv_gate, 0 }, { layer.wk, 1 }, { layer.wv, 2 }, { layer.attn_rel, 0 }, { layer.attn_sink_proj, 0 },
    };
    ggml_tensor * proj[6] = {};
    for (size_t r = 0; stacked && r < merged->runs.size(); ++r) {
        const auto & run = merged->runs[r];
        ggml_tensor * inp = inputs[weights[run.first].second];
        for (int i = run.first; i < run.first + run.count; ++i) {
            if (inputs[weights[i].second] != inp) {
                inp = inputs_qkv;
                break;
            }
        }
        if (!inp) {
            continue; // different inputs that are not rows of one tensor
        }
        ggml_tensor * out = ggml_mul_mat(ctx0, run.proj, inp);
        int64_t       row = 0;
        for (int i = run.first; i < run.first + run.count; ++i) {
            const int64_t n_rows = weights[i].first->ne[1];
            const int64_t col    = inp == inputs_qkv ? weights[i].second : 0;
            proj[i] = ggml_view_2d(ctx0, out, n_rows, 1, out->nb[1], col*out->nb[1] + row*out->nb[0]);
            row += n_rows;
        }
        GGML_ASSERT(row == out->ne[0]);
    }
    for (int i = 0; i < 6; ++i) {
        if (!proj[i]) {
            proj[i] = build_lora_mm(weights[i].first, inputs[weights[i].second]);
        }
    }
    ggml_tensor * q_proj    = proj[0];
    ggml_tensor * gate_proj = proj[1];
    ggml_tensor * k_proj    = proj[2];
    ggml_tensor * v_proj    = proj[3];
    ggml_tensor * rel_proj  = proj[4];
    ggml_tensor * sinks     = proj[5];

    // self-attention
    {
        ggml_tensor * Qcur = q_proj;
        // the taps stay a matmul of their own: the fused conv chain of the CUDA backend takes them as a whole tensor
        ggml_tensor * Kcur = convolve(k_proj, layer.attn_k_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_k_conv_proj, inputs[1]), state, history, recr, 0);
        ggml_build_forward_expand(gf, Kcur);
        ggml_tensor * Vcur = convolve(v_proj, layer.attn_v_conv,
                is_swa ? nullptr : build_lora_mm(layer.attn_v_conv_proj, inputs[2]), state, history, recr, n_embd_k_gqa);
        ggml_build_forward_expand(gf, Vcur);
        ggml_tensor * Rcur = rel_proj;

        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip);

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        if (use_banded(il, is_swa)) {
            const auto * cache = is_swa ? attn->mctx->get_swa() : attn->mctx->get_base();
            auto * k_rot = is_swa ? attn->self_k_rot_swa[il] : attn->self_k_rot[il];
            auto * v_rot = is_swa ? attn->self_v_rot_swa[il] : attn->self_v_rot[il];
            if (k_rot) {
                Qcur = llama_mul_mat_hadamard(ctx0, Qcur, k_rot);
                Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
            }
            if (v_rot) {
                Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
            }
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, Kcur);
            ggml_build_forward_expand(gf, Vcur);
            ggml_build_forward_expand(gf, cache->cpy_k(ctx0, Kcur, is_swa ? attn->get_k_idxs_swa() : attn->get_k_idxs(), il));
            ggml_build_forward_expand(gf, cache->cpy_v(ctx0, Vcur, is_swa ? attn->get_v_idxs_swa() : attn->get_v_idxs(), il));

            const int64_t n_kv_b = inp->n_kv_banded[is_swa];
            ggml_tensor * k_all = cache->get_k(ctx0, il);
            ggml_tensor * v_all = cache->get_v(ctx0, il);
            GGML_ASSERT(n_kv_b <= k_all->ne[2]);
            ggml_tensor * q_fa = ggml_permute(ctx0, ggml_reshape_4d(ctx0, Qcur, n_embd_head, n_head, n_tokens, 1), 0, 2, 1, 3);
            ggml_tensor * k_fa = ggml_permute(ctx0, ggml_view_4d(ctx0, k_all, k_all->ne[0], k_all->ne[1], n_kv_b, k_all->ne[3],
                    k_all->nb[1], k_all->nb[2], k_all->nb[3], 0), 0, 2, 1, 3);
            ggml_tensor * v_fa;
            if (v_all->nb[1] > v_all->nb[2]) { // transposed V
                v_fa = ggml_view_4d(ctx0, v_all, n_kv_b, v_all->ne[1], v_all->ne[2], v_all->ne[3],
                        v_all->nb[1], v_all->nb[2], v_all->nb[3], 0);
                v_fa = ggml_transpose(ctx0, ggml_permute(ctx0, v_fa, 0, 2, 1, 3));
            } else {
                v_fa = ggml_permute(ctx0, ggml_view_4d(ctx0, v_all, v_all->ne[0], v_all->ne[1], n_kv_b, v_all->ne[3],
                        v_all->nb[1], v_all->nb[2], v_all->nb[3], 0), 0, 2, 1, 3);
            }
            // the causal attention without a mask runs on the CUDA and CPU kernels only
            ggml_backend_dev_t dev = model.dev_layer(il);
            const char * reg = dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "";
            const bool causal = !is_swa && banded_causal && (strcmp(reg, "CUDA") == 0 || strcmp(reg, "CPU") == 0);
            ggml_tensor * m = nullptr;
            if (!causal) {
                ggml_tensor * mask = is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw;
                // one banded mask per graph and cache, the first n_kv_b cells of each row read in place
                ggml_tensor *& mb = mask_banded[is_swa];
                if (!mb) {
                    mb = ggml_view_4d(ctx0, mask, n_kv_b, mask->ne[1], mask->ne[2], mask->ne[3],
                            mask->nb[1], mask->nb[2], mask->nb[3], 0);
                }
                m = mb;
            }
            // exp(s + b)/(exp(t) + sum(exp(s + b))): the dense mask b - t with a zero sink
            ggml_tensor * rel_bias = layer.attn_rel_bias;
            if (ggml_tensor * shift = inp->self_rel_shift[is_swa]) {
                // padded span: the band shifted by the padding, zero (the padded row) past the extent
                rel_bias = ggml_get_rows(ctx0, ggml_pad(ctx0, rel_bias, 0, 1, 0, 0), shift);
            }
            // The product in exact FP32, as in inkling.cpp: without the request the CUDA backend gives it to cuBLAS with TF32
            // (unless it is small enough for its float vector kernel), which rounds the table and Rcur to 11 bits and moves a
            // bias by up to 1e-3 of its size, while the dense attention has its bias from an FP32 kernel. One matrix for all
            // tokens, so that cuBLAS gets one GEMM. Only for a layer on CUDA: the other backends compute it in FP32 anyway, and
            // the scheduler moves a product of n_head*n_tokens columns from a layer on the CPU to the GPU, which splits the graph
            ggml_tensor * rel_b;
            if (!as_cuda(dev) || inkling2_banded_bias_tf32(n_tokens)) {
                rel_b = ggml_mul_mat(ctx0, rel_bias, Rcur);
            } else {
                rel_b = ggml_mul_mat(ctx0, rel_bias, ggml_reshape_2d(ctx0, Rcur, Rcur->ne[0], n_head*n_tokens));
                ggml_prec_set_acc(rel_b, GGML_PREC_F32_PEDANTIC);
            }
            rel_b = ggml_reshape_4d(ctx0, rel_b, rel_b->ne[0], n_head, n_tokens, 1);
            cur = ggml_flash_attn_ext_banded(ctx0, q_fa, k_fa, v_fa, m, rel_b, 1.0f/sqrtf(n_embd_head), rel_b->ne[0]);
            ggml_flash_attn_ext_add_sinks(cur, ggml_reshape_3d(ctx0, sinks, n_head, n_tokens, 1));
            if (inp->self_k_pos[is_swa]) {
                ggml_flash_attn_ext_banded_set_pos(cur, inp->self_k_pos[is_swa], q_pos_banded);
            } else if (!is_swa && inp->banded_q_pos) {
                // the cells are the positions: the kernel masks the cells after the query and finds the band by itself, for
                // the padded n_kv, so the graph is reused and has no input as long as the chat
                GGML_ASSERT(causal);
                ggml_flash_attn_ext_banded_set_pos(cur, nullptr, q_pos_banded);
            }
            if (causal) {
                ggml_flash_attn_ext_banded_set_causal(cur, true);
            }
            ggml_prec_set_acc(cur, GGML_PREC_F32);
            res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN, cur, il});
            cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
            cb(cur, "kqv_out", il);
            if (v_rot) {
                cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
            }
        } else {
            // A layer on CUDA: Rcur and the sinks first, so that the PAD, MUL_MAT and SUB below are consecutive and the
            // backend can fuse them, and the bias before the K/V stores (the order of ggml-org/llama.cpp#33726).
            // The other layers keep their order: with partial offload on Metal the new one adds graph splits
            const bool   fuse_order = as_cuda(model.dev_layer(il));
            ggml_tensor * sinks_row = ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens);
            if (fuse_order) {
                ggml_build_forward_expand(gf, Rcur);
                ggml_build_forward_expand(gf, sinks_row);
            }

            // project before gathering: only the gathered bias is n_kv x n_tokens x n_head
            ggml_tensor * table = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);

            // per-query sink t: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s)))
            table = ggml_sub(ctx0, table, sinks_row);

            if (fuse_order) {
                ggml_build_forward_expand(gf, table);
            }

            // zero sinks, filled once per graph and layer device
            ggml_tensor *& zero = clip_limits[{ { model.dev_layer(il), -n_head }, 0.0f }];
            if (!zero) {
                zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
            }
            sinks = zero;

            // the bias is n_kv x n_tokens x n_head wherever it is made dense: chunk query rows past the budget
            const int64_t n_stream     = (is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw)->ne[3];
            const int64_t n_kv         = (is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos)->ne[0];
            const int64_t n_seq_tokens = n_tokens/n_stream;
            // sized for a full cache, and the chunk never shrinks as n_tokens grows, so the graph reserved
            // at load (full cache, full ubatch) has the largest chunk any later ubatch builds
            const int64_t n_kv_max = std::max<int64_t>(n_kv, (is_swa ? attn->mctx->get_swa() : attn->mctx->get_base())->get_size());
            // query rows per chunk over all streams: whole 64-row tiles in the budget, at most n_kq_chunk_max chunks
            const int64_t n_rows_all = std::max({ int64_t(64), n_kq_bias_max/(n_kv_max*n_head)/64*64,
                    GGML_PAD((n_tokens + n_kq_chunk_max - 1)/n_kq_chunk_max, 64) });
            const int64_t n_rows_max = std::min(n_seq_tokens, (n_rows_all + n_stream - 1)/n_stream);
            if (n_rows_max == n_seq_tokens) {
                cur = build_attn(inp,
                        nullptr, nullptr,
                        Qcur, Kcur, Vcur, table, sinks, 1.0f/sqrtf(n_embd_head), il);
            } else {
                auto rows = [&](ggml_tensor * t, int d, int64_t r0, int64_t nr) {
                    int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
                    ne[d] = nr;
                    return ggml_cont(ctx0, ggml_view_4d(ctx0, t, ne[0], ne[1], ne[2], ne[3], t->nb[1], t->nb[2], t->nb[3], r0*t->nb[d]));
                };
                // the chunks write their rows into one output made before their biases: outputs that stayed live until
                // a final concatenation split the region the next chunk's bias reuses, and the buffer grew with each chunk
                ggml_tensor * out_all = ggml_cont(ctx0, ggml_reshape_3d(ctx0, Qcur, n_embd_head*n_head, n_seq_tokens, n_stream));
                ggml_build_forward_expand(gf, out_all);
                for (int64_t r0 = 0; r0 < n_seq_tokens; r0 += n_rows_max) {
                    const int64_t nr = std::min(n_rows_max, n_seq_tokens - r0);
                    ggml_tensor * q_c = ggml_reshape_3d(ctx0,
                            rows(ggml_reshape_4d(ctx0, Qcur, n_embd_head, n_head, n_seq_tokens, n_stream), 2, r0, nr),
                            n_embd_head, n_head, nr*n_stream);
                    ggml_tensor * table_c = ggml_reshape_3d(ctx0,
                            rows(ggml_reshape_4d(ctx0, table, table->ne[0], table->ne[1], n_seq_tokens, n_stream), 2, r0, nr),
                            table->ne[0], table->ne[1], nr*n_stream);

                    // only the first chunk stores K and V
                    ggml_tensor * out = build_attn(inp,
                            nullptr, nullptr,
                            q_c, r0 == 0 ? Kcur : nullptr, r0 == 0 ? Vcur : nullptr, table_c, sinks, 1.0f/sqrtf(n_embd_head), il, r0);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_3d(ctx0, out, out->ne[0], nr, n_stream),
                            ggml_view_3d(ctx0, out_all, out_all->ne[0], nr, n_stream, out_all->nb[1], out_all->nb[2], r0*out_all->nb[1])));
                }
                cur = ggml_reshape_2d(ctx0, out_all, out_all->ne[0], n_tokens);
            }
        }

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate_proj));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        ggml_build_forward_expand(gf, cur);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query, il), n_embd, n_tokens);
    if (messages_rows) {
        cur = control(cur, ggml_rms_norm(ctx0, cur, 1e-6f), message(messages_rows, LOOP_CTRL_FFN), message(messages_norm, LOOP_CTRL_FFN),
                *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    ggml_build_forward_expand(gf, cur);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    ggml_build_forward_expand(gf, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
