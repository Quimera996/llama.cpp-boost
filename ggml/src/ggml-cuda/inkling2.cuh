#pragma once

#include "common.cuh"

// fused op chains of the Inkling 2 graph

// largest conv width and stack depth the fused kernels handle
#define GGML_CUDA_SHORT_CONV_MAX_K   8
#define GGML_CUDA_DEPTH_MIX_MAX_ROWS 16

// the most rows (tokens, or controllers of one token) the fused loop controller handles, larger batches use the matrix multiplications
#define GGML_CUDA_LOOP_CTRL_MAX_ROWS 8

// the longest relative-position vector the fused bias kernel handles, Inkling 2's n_relative
#define GGML_CUDA_REL_BIAS_MAX_K 16

// situ(g, u) = (s1*tanh(s0*g + b0) + b1)*sigmoid(g)*(s3*tanh(s2*u + b2) + b3), with s and b of the four SCALE nodes
void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst);

// causal short conv: x = [past; cur^T], y = conv(x, w) (+ input-dependent taps per head), dst = s*(cur + y) + b (+ res)
// the K - 1 columns of x that end at token Ts - 1 - slot are the conv state of slot, for the last kw slots (kw = 1 without rollback)
// each thread does `run` tokens of a sequence in order, run == Ts lets dst be cur
struct ggml_cuda_short_conv_args {
    const float * past;    // [K - 1, C, S], strides in elements
    int64_t       past_s1;
    int64_t       past_s2;
    const float * cur;     // [C, Ts*S], contiguous
    const float * w;       // [K, C], contiguous
    const float * dyn;     // [K*H, Ts*S] taps or nullptr
    int64_t       dyn_s1;
    int           n_heads;
    const float * res;     // [C, Ts*S], contiguous, or nullptr
    float       * dst;     // [C, Ts*S], contiguous
    float       * state;    // [K - 1, slot, C, S], strides in elements
    int64_t       state_slot_s;
    int64_t       state_ch_s;
    int64_t       state_seq_s;
    int           kw;
    int           run;
    int           C;
    int           K;
    int           Ts;
    int           S;
    float         scale;
    float         bias;
};

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & args);

// depth mix: states = [stack; rms_norm(cur)], p = softmax(scale*(states . query)), dst = p . states, written as [Q, n, T]
// norm_cur false: cur is already normalized
void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst);

// loop controller, one row per token, or one per controller of a single token:
//   gate = w_down . [x_cur; x_msg], dst = cur - tanh(w_forget . gate)*cur + tanh(w_gain . gate)*msg
struct ggml_cuda_loop_ctrl_args {
    const ggml_tensor * x_cur;    // the inputs of the down product, [n, n_rows] with the row strides x_cur_s1 and x_msg_s1 (elements)
    const ggml_tensor * x_msg;
    int64_t             x_cur_s1;
    int64_t             x_msg_s1;
    bool                norm;     // x_cur and x_msg are raw, the kernel RMS-normalizes each row with eps
    float               eps;
    const ggml_tensor * cur;      // [n, n_rows]
    const ggml_tensor * msg;      // [n, n_rows]
    const ggml_tensor * w_down;   // [2*n, rank, n_mat], n_mat is 1 or n_rows
    const ggml_tensor * w_forget; // [rank, n or 2*n, n_mat], the n rows from forget_row0 on
    const ggml_tensor * w_gain;   // [rank, n or 2*n, n_mat], the n rows from gain_row0 on
    int64_t             forget_row0;
    int64_t             gain_row0;
    bool                per_row;  // row j uses matrix j of the weights
    ggml_tensor       * gate;     // [rank, n_rows], contiguous
    ggml_tensor       * dst;      // [n, n_rows], contiguous, may be cur or msg
};

void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_cuda_loop_ctrl_args & args);

// relative-position bias: dst[j, c] = w[:, j] . r[:, c] - s[c] for the rows j of w, -s[c] for the zero rows padded after them
void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst);
