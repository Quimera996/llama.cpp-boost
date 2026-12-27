#pragma once

// Vector passes over the candidate array for the samplers (llama-sampler.cpp), on by default with MSVC for x86-64 only: it compiles these loops one candidate at a time, and the gain was
// measured with it. Other x86-64 compilers get them with LLAMA_SAMPLER_FORCE_VEC defined for the whole build (-DCMAKE_CXX_FLAGS=-DLLAMA_SAMPLER_FORCE_VEC), which is how the test runs
// elsewhere. Not for MinGW: GCC does not align the stack to 32 bytes on Windows, and a spilled AVX register crashes.
// Only maxima and divisions, which IEEE 754 defines to the last bit: the results are the ones of the scalar loops. Included by tests/test-sampler-dist-vec.cpp too.

#include "llama.h"

#include <cstddef>

#if (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))) && (defined(_MSC_VER) || defined(LLAMA_SAMPLER_FORCE_VEC))
#define LLAMA_SAMPLER_VEC 1

#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

// AVX instructions only, and vzeroupper at the end: the callers are compiled without /arch:AVX
#if defined(__GNUC__) || defined(__clang__)
#define LLAMA_SAMPLER_AVX __attribute__((target("avx"), noinline))
#else
#define LLAMA_SAMPLER_AVX __declspec(noinline)
#endif

static_assert(sizeof(llama_token_data) == 12 && offsetof(llama_token_data, logit) == 4 && offsetof(llama_token_data, p) == 8, "the passes read 8 candidates as 24 floats");

static inline bool llama_sampler_cpu_avx() {
#if defined(_MSC_VER) // clang for MSVC too: its __builtin_cpu_supports needs compiler-rt, which is not linked there
    int r[4];
    __cpuid(r, 1);
    return (r[2] & 0x18000000) == 0x18000000 && (_xgetbv(0) & 6) == 6; // AVX and OSXSAVE, and the OS saves the YMM registers
#else
    return __builtin_cpu_supports("avx");
#endif
}

// 8 candidates in 3 registers a, b, c: the logits are in lanes 1 4 7 of a, 2 5 of b, 0 3 6 of c, and the probabilities in lanes 2 5 of a, 0 3 6 of b, 1 4 7 of c.
// No lane occurs twice, so two blends collect either of them in one register; the order in it does not matter below.

// m[j] = std::max(m[j], logit) for 8 running maxima over the first n/8*8 candidates; returns that number
LLAMA_SAMPLER_AVX static inline size_t llama_sampler_vec_max(const llama_token_data * data, size_t n, float * m) {
    const float * f = (const float *) data;
    __m256 vm = _mm256_loadu_ps(m);
    size_t i = 0;
    for (; i + 8 <= n; i += 8, f += 24) {
        const __m256 ab = _mm256_blend_ps(_mm256_loadu_ps(f), _mm256_loadu_ps(f + 8), 0x24);
        vm = _mm256_max_ps(_mm256_blend_ps(ab, _mm256_loadu_ps(f + 16), 0x49), vm); // x > m ? x : m, also for a NaN
    }
    _mm256_storeu_ps(m, vm);
    _mm256_zeroupper();
    return i;
}

// data[i].p /= sum (in double, as the scalar expression) for the first n/8*8 candidates; returns that number
LLAMA_SAMPLER_AVX static inline size_t llama_sampler_vec_div(llama_token_data * data, size_t n, double sum) {
    float * f = (float *) data;
    const __m256d s = _mm256_broadcast_sd(&sum);
    size_t i = 0;
    for (; i + 8 <= n; i += 8, f += 24) {
        const __m256 a  = _mm256_loadu_ps(f);
        const __m256 b  = _mm256_loadu_ps(f + 8);
        const __m256 c  = _mm256_loadu_ps(f + 16);
        const __m256 p  = _mm256_blend_ps(_mm256_blend_ps(a, b, 0x49), c, 0x92);
        const __m128 lo = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(p)), s));
        const __m128 hi = _mm256_cvtpd_ps(_mm256_div_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)), s));
        const __m256 q  = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
        _mm256_storeu_ps(f,      _mm256_blend_ps(a, q, 0x24));
        _mm256_storeu_ps(f + 8,  _mm256_blend_ps(b, q, 0x49));
        _mm256_storeu_ps(f + 16, _mm256_blend_ps(c, q, 0x92));
    }
    _mm256_zeroupper();
    return i;
}
#endif
