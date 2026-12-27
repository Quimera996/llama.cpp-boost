#pragma once

#include "common.cuh"

// the last steps of the queries, keys and values of one token before the attention, with a rotated q4_0 K/V cache (Inkling 2):
//   Q: l2_norm(x*w, eps)*scale [*f] -> Hadamard transform of the whole head -> dst
//   K: l2_norm(x, eps)*scale        -> Hadamard transform of the whole head -> a q4_0 row of the K cache
//   V: rms_norm(x)                  -> Hadamard transforms of 64 values     -> a q4_0 row of the V cache

// the width of the transforms of V (n_rot_v in llama-kv-cache.cpp)
#define GGML_CUDA_KV_STORE_ROT_V 64

struct ggml_cuda_kv_store_args {
    int                 n_embd_head; // 64 or 128, the same for Q, K and V

    const ggml_tensor * q;     // [n_embd_head, n_head], contiguous like the other inputs
    const ggml_tensor * q_w;   // [n_embd_head, n_head]
    const ggml_tensor * q_f;   // one value, or nullptr
    ggml_tensor       * q_dst; // n_embd_head*n_head values, may be q
    float               q_eps;
    float               q_scale;

    const ggml_tensor * k;     // [n_embd_head, n_head_k]
    ggml_tensor       * k_set; // the SET_ROWS into the K cache: src[1] is the row, one I64
    float               k_eps;
    float               k_scale;

    const ggml_tensor * v;     // [n_embd_head, n_head_v], aligned to 16 bytes
    ggml_tensor       * v_set;
    float               v_eps;
};

void ggml_cuda_op_kv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_kv_store_args & args);
