#include "kv-store.cuh"
#include "fwht.cuh"

// One warp per head, and the head stays in its registers from the input to the cache: value i*32 + lane is reg[i], as in the
// kernels that this one replaces, and the 32 lanes of a register are one q4_0 block.
//
// The bytes in the cache must be those of the separate kernels, as q4_0 turns a difference of the last bit into a whole step now
// and then. So the norms, the transform and the quantization have the expressions of l2_clip_f32 and rms_norm_f32 (norm.cu),
// fwht_cuda (fwht.cu) and quantize_f32_q4_0_block (cpy-utils.cuh): keep them in sync. __fmul_rn stands where a kernel stored a
// product to memory: without it the compiler may merge the product with the next kernel's first operation.
// The same expressions give the same bits only if the compiler also merges the same products and sums in both places. That holds for
// the separate kernels as they are, which other models use too, and is not guaranteed: test-backend-ops (KV_STORE) and
// test-llama-archs compare the bytes on compute capability 8.9, where they were measured, and allow a few other quants elsewhere

// HIP can have warps of 64 lanes, and nothing was tested there or on MUSA: ggml_cuda_match_kv_store does not match on them
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

struct kv_store_params {
    const float * q;
    const float * q_w;
    const float * q_f;
    float       * q_dst;
    const float * k;
    const float * v;
    const int64_t * k_row;
    const int64_t * v_row;
    char  * k_dst;
    char  * v_dst;
    int64_t k_nb1;
    int64_t v_nb1;
    int     n_q; // heads
    int     n_k;
    int     n_v;
    int     n_embd_head;
    float   q_eps;
    float   q_scale;
    float   k_eps;
    float   k_scale;
    float   v_eps;
    float   bias;        // 0, of the SCALE nodes: a constant would let the compiler drop the sum, which turns -0 into 0
    float   rot_scale;   // 1/sqrt of the width of the transforms
    float   rot_scale_v;
};

// l2_clip_f32 for the row x*w
// ncols is EL*WARP_SIZE, but the compiler must not know: it would unroll the sum, and it may then square the first value in the
// multiply-add of the second one, which rounds in another way than the loop of l2_clip_f32
template <bool has_w, int EL>
static __device__ __forceinline__ void kv_store_l2_clip(float (&reg)[EL], const float * x, const float * w, const int ncols,
        const float eps, const float scale, const float bias) {
    const int lane = threadIdx.x;

    float tmp = 0.0f;
    for (int col = lane; col < ncols; col += WARP_SIZE) {
        const float xi = has_w ? x[col]*w[col] : x[col];
        tmp += xi * xi;
    }
    tmp = warp_reduce_sum(tmp);

    const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
#pragma unroll
    for (int i = 0; i < EL; ++i) {
        const int   col = i*WARP_SIZE + lane;
        const float xi  = has_w ? x[col]*w[col] : x[col];
        reg[i] = scale*(l2*xi) + bias;
    }
}

// the vector path of rms_norm_f32: a lane sums 4 consecutive values, so each lane reads the values that it keeps again
template <int EL>
static __device__ __forceinline__ void kv_store_rms_norm(float (&reg)[EL], const float * x, const int ncols, const float eps) {
    const int lane = threadIdx.x;

    float tmp = 0.0f;
    if (lane < ncols/4) {
        const float4 xs = ((const float4 *) x)[lane];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = warp_reduce_sum(tmp);

    const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
    for (int i = 0; i < EL; ++i) {
        reg[i] = __fmul_rn(scale, x[i*WARP_SIZE + lane]);
    }
}

// quantize_f32_q4_0_block for the block whose value j is in lane j
static __device__ __forceinline__ void kv_store_q4_0(const float x, block_q4_0 * y) {
    const int lane = threadIdx.x;

    // the value with the largest magnitude, the first one of several: after each step 2*h neighbours agree on theirs. A NaN and a
    // zero never win there, so they start as 0
    float vmax = fabsf(x) > 0.0f ? x : 0.0f;
#pragma unroll
    for (int h = 1; h < WARP_SIZE; h *= 2) {
        const float other = ggml_cuda_shfl_xor(vmax, h, WARP_SIZE);
        const float lower = (lane & h) == 0 ? vmax : other; // of the lanes with the lower numbers
        const float upper = (lane & h) == 0 ? other : vmax;
        vmax = fabsf(lower) < fabsf(upper) ? upper : lower;
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    const float   x0 = x*id;
    const uint8_t xi = min(15, (int8_t)(x0 + 8.5f));

    const uint32_t hi = ggml_cuda_shfl_xor((uint32_t) xi, QK4_0/2, WARP_SIZE);
    if (lane < QK4_0/2) {
        y->qs[lane] = xi | (hi << 4);
    }
    if (lane == 0) {
        y->d = d;
    }
}

template <int H>
static __global__ void kv_store_f32(const kv_store_params p) {
    static_assert(QK4_0 == WARP_SIZE && H % GGML_CUDA_KV_STORE_ROT_V == 0, "bad head size");
    constexpr int EL   = H/WARP_SIZE;
    constexpr int EL_V = GGML_CUDA_KV_STORE_ROT_V/WARP_SIZE;

    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    int       head = blockIdx.x;

    ggml_cuda_pdl_sync();

    float reg[EL];

    if (head < p.n_q) {
        kv_store_l2_clip<true>(reg, p.q + head*H, p.q_w + head*H, p.n_embd_head, p.q_eps, p.q_scale, p.bias);

        const float f = p.q_f ? *p.q_f : 1.0f;
#pragma unroll
        for (int i = 0; i < EL; ++i) {
            reg[i] = __fmul_rn(reg[i], f) * p.rot_scale;
        }
        ggml_cuda_fwht_warp<H>(reg, lane);

        // the lanes have read the row of q, which may be this one
#pragma unroll
        for (int i = 0; i < EL; ++i) {
            p.q_dst[head*H + i*WARP_SIZE + lane] = reg[i];
        }
        return;
    }
    head -= p.n_q;

    block_q4_0 * dst;
    if (head < p.n_k) {
        kv_store_l2_clip<false>(reg, p.k + head*H, nullptr, p.n_embd_head, p.k_eps, p.k_scale, p.bias);
#pragma unroll
        for (int i = 0; i < EL; ++i) {
            reg[i] = reg[i] * p.rot_scale;
        }
        ggml_cuda_fwht_warp<H>(reg, lane);

        dst = (block_q4_0 *) (p.k_dst + *p.k_row*p.k_nb1) + head*EL;
    } else {
        head -= p.n_k;

        kv_store_rms_norm(reg, p.v + head*H, p.n_embd_head, p.v_eps);
#pragma unroll
        for (int i0 = 0; i0 < EL; i0 += EL_V) {
            float part[EL_V];
#pragma unroll
            for (int i = 0; i < EL_V; ++i) {
                part[i] = reg[i0 + i] * p.rot_scale_v;
            }
            ggml_cuda_fwht_warp<GGML_CUDA_KV_STORE_ROT_V>(part, lane);
#pragma unroll
            for (int i = 0; i < EL_V; ++i) {
                reg[i0 + i] = part[i];
            }
        }

        dst = (block_q4_0 *) (p.v_dst + *p.v_row*p.v_nb1) + head*EL;
    }

#pragma unroll
    for (int i = 0; i < EL; ++i) {
        kv_store_q4_0(reg[i], dst + i);
    }
}

void ggml_cuda_op_kv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_kv_store_args & args) {
    const int H = args.n_embd_head;

    kv_store_params p = {};
    p.q           = (const float *) args.q->data;
    p.q_w         = (const float *) args.q_w->data;
    p.q_f         = args.q_f ? (const float *) args.q_f->data : nullptr;
    p.q_dst       = (float *) args.q_dst->data;
    p.n_q         = (int) (ggml_nelements(args.q)/H);
    p.q_eps       = args.q_eps;
    p.q_scale     = args.q_scale;
    p.k           = (const float *) args.k->data;
    p.v           = (const float *) args.v->data;
    p.k_row       = (const int64_t *) args.k_set->src[1]->data;
    p.v_row       = (const int64_t *) args.v_set->src[1]->data;
    p.k_dst       = (char *) args.k_set->data;
    p.v_dst       = (char *) args.v_set->data;
    p.k_nb1       = args.k_set->nb[1];
    p.v_nb1       = args.v_set->nb[1];
    p.n_k         = (int) (ggml_nelements(args.k)/H);
    p.n_v         = (int) (ggml_nelements(args.v)/H);
    p.n_embd_head = H;
    p.k_eps       = args.k_eps;
    p.k_scale     = args.k_scale;
    p.v_eps       = args.v_eps;
    p.bias        = 0.0f;
    // as ggml_cuda_op_fwht computes them
    p.rot_scale   = 1 / sqrtf(H);
    p.rot_scale_v = 1 / sqrtf(GGML_CUDA_KV_STORE_ROT_V);

    const ggml_cuda_kernel_launch_params params(dim3(p.n_q + p.n_k + p.n_v, 1, 1), dim3(WARP_SIZE, 1, 1), 0, ctx.stream());
    switch (H) {
        case 64:
            ggml_cuda_kernel_launch(kv_store_f32<64>, params, p);
            break;
        case 128:
            ggml_cuda_kernel_launch(kv_store_f32<128>, params, p);
            break;
        default:
            GGML_ABORT("unsupported head size %d", H);
    }
}

#else

void ggml_cuda_op_kv_store(ggml_backend_cuda_context & ctx, const ggml_cuda_kv_store_args & args) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(args);
    GGML_ABORT("not supported");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
