// The vector passes of the samplers (src/llama-sampler-vec.h, common_fill_candidates) against the scalar loops they replace.
//
//   test-sampler-dist-vec                    the test: the same bits everywhere, and the vector passes were used if this machine should use them
//   test-sampler-dist-vec --bench [samples]  microseconds per sample, for every pass and for the sampler presets
//
// LLAMA_SAMPLER_DISABLE_VEC_DIST=1 in the environment (read once per process) runs either of them on the scalar path.
// The passes are compiled in with MSVC, elsewhere only with LLAMA_SAMPLER_FORCE_VEC (see llama-sampler-vec.h); without them the test compares the scalar paths.
//
// Not covered: the results of min-p are compared, but not whether its maximum took the vector pass (nor for the softmax of the other samplers, which share that function);
// and common_fill_candidates is called directly, not through common_sampler_sample, which needs a model.

#include "llama.h"
#include "sampling.h"
#include "../src/llama-sampler.h"
#include "../src/llama-sampler-vec.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#if defined(_MSC_VER)
#define TEST_NOINLINE __declspec(noinline)
#else
#define TEST_NOINLINE __attribute__((noinline))
#endif

typedef std::vector<llama_token_data> candidates;

static const size_t N_VOCAB = 200058; // Inkling 2

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    if (!ok && n_fail++ < 20) {
        printf("  FAIL %s\n", what.c_str());
    }
}

static float float_of(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// whether the vector passes should be compiled in and are not switched off; written out here again, so that a wrong condition in the library shows
static bool vec_enabled() {
#if (defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC)) || (defined(__x86_64__) && defined(LLAMA_SAMPLER_FORCE_VEC))
    return getenv("LLAMA_SAMPLER_DISABLE_VEC_DIST") == nullptr;
#else
    return false;
#endif
}

// whether this machine has AVX, without the library's own check
static bool cpu_has_avx() {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC)
    int r[4];
    __cpuid(r, 1);
    const bool cpuid = (r[2] & (1 << 27)) && (r[2] & (1 << 28)) && (_xgetbv(0) & 6) == 6;
    // PF_AVX_INSTRUCTIONS_AVAILABLE: older versions of Windows do not know the number and answer 0, so only a yes counts
    const bool windows = IsProcessorFeaturePresent(39) != 0;
    static const int once = printf("AVX: CPUID says %s, Windows says %s\n", cpuid ? "yes" : "no", windows ? "yes" : "no or unknown");
    (void) once;
    return cpuid || windows;
#elif defined(__x86_64__)
    return __builtin_cpu_supports("avx");
#else
    return false;
#endif
}

// the maximum and the division need AVX, the fill of the candidate array does not
static bool vec_expected() {
    return vec_enabled() && cpu_has_avx();
}

//
// the scalar loops
//

TEST_NOINLINE static void ref_fill(llama_token_data * data, const float * logits, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        data[i] = llama_token_data{ (llama_token) i, logits[i], 0.0f };
    }
}

TEST_NOINLINE static void ref_max(const llama_token_data * data, size_t n, float * m) {
    for (size_t i = 0; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; ++j) {
            m[j] = std::max(m[j], data[i + j].logit);
        }
    }
}

TEST_NOINLINE static void ref_div(llama_token_data * data, size_t n, double sum) {
    for (size_t i = 0; i < n; ++i) {
        data[i].p /= sum;
    }
}

TEST_NOINLINE static double ref_exp(llama_token_data * data, size_t n, float max_l) {
    double sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float p = expf(data[i].logit - max_l);
        data[i].p = p;
        sum += p;
    }
    return sum;
}

// one call per candidate: a compiler may turn a loop over expf into a vector math routine with other bits
TEST_NOINLINE static float ref_expf(float x) {
    return expf(x);
}

// the dist sampler of upstream llama.cpp; sums receives the running sum before every 64th candidate and the total
static size_t ref_dist(candidates & data, bool sorted, std::mt19937 & rng, std::vector<double> & sums) {
    std::uniform_real_distribution<double> dist(0.0f, 1.0f);
    const size_t n = data.size();
    sums.clear();
    if (n == 1) {
        (void) dist(rng);
        data[0].p = 1.0f;
        return 0;
    }
    float max_l = data[0].logit;
    for (size_t i = 1; i < n && !sorted; ++i) {
        max_l = std::max(max_l, data[i].logit);
    }
    double sum_cum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (i % 64 == 0) {
            sums.push_back(sum_cum);
        }
        float p = ref_expf(data[i].logit - max_l);
        data[i].p = p;
        sum_cum += p;
    }
    sums.push_back(sum_cum);
    const double sum_tgt = sum_cum*dist(rng);
    double sum_run  = 0.0f;
    size_t selected = n - 1;
    for (size_t i = 0; i < n; ++i) {
        sum_run += data[i].p;
        if (sum_run >= sum_tgt) {
            selected = i;
            break;
        }
    }
    ref_div(data.data(), n, sum_cum);
    return selected;
}

static candidates ref_min_p(const candidates & data, float p) {
    float max_l = -FLT_MAX;
    for (const auto & c : data) {
        max_l = std::max(max_l, c.logit);
    }
    candidates res;
    for (const auto & c : data) {
        if (c.logit >= max_l + logf(p)) {
            res.push_back(c);
        }
    }
    return res;
}

//
// the test
//

static std::vector<float> normal_logits(size_t n, float mean, float sigma, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(mean, sigma);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = d(rng);
    }
    return v;
}

// what a language model gives: most of the vocabulary far below a few likely tokens
static std::vector<float> llm_logits(size_t n, uint32_t seed) {
    std::vector<float> v = normal_logits(n, -2.0f, 2.5f, seed);
    std::mt19937 rng(seed ^ 0x5bd1e995u);
    v[rng() % n] = 21.5f;
    for (int k = 0; k < 12; ++k) {
        v[rng() % n] = 11.0f + 0.7f*k;
    }
    return v;
}

// the same bits; a NaN probability or sum may be any NaN, its sign and payload depend on the operand order the compiler chose for the scalar additions
static bool same(const llama_token_data * a, const llama_token_data * b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (memcmp((const void *) &a[i], (const void *) &b[i], offsetof(llama_token_data, p)) != 0 ||
            (memcmp(&a[i].p, &b[i].p, sizeof(float)) != 0 && !(std::isnan(a[i].p) && std::isnan(b[i].p)))) {
            return false;
        }
    }
    return true;
}

static bool same(const double * a, const double * b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], sizeof(double)) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]))) {
            return false;
        }
    }
    return true;
}

// one vector of logits through the candidate array and the presets, everything compared bit by bit
static void check_logits(const std::string & name, const std::vector<float> & logits, bool sorted = false) {
    const size_t n = logits.size();

    candidates init(n);
    candidates cur (n + 1, llama_token_data{ -7, 7.0f, 7.0f });
    ref_fill(init.data(), logits.data(), n);
    const size_t n_fill = common_fill_candidates(cur.data(), logits.data(), n);
    check(n_fill == (vec_enabled() ? n/4*4 : 0), name + ": the vector fill of the candidate array was " + (n_fill ? "used" : "NOT used"));
    check(same(cur.data(), init.data(), n) && cur[n].id == -7, name + ": candidate array");

    for (uint32_t seed : { 1u, 1234u, 0xdeadbeefu }) {
        std::mt19937 rng(seed);
        llama_sampler * smpl = llama_sampler_init_dist(seed);
        for (int s = 0; s < (n > 5000 ? 3 : 20); ++s) {
            std::vector<double> sums_ref;
            candidates ref = init;
            const size_t sel_ref = ref_dist(ref, sorted, rng, sums_ref);

            cur = init;
            llama_token_data_array arr = { cur.data(), n, -1, sorted };
            llama_sampler_apply(smpl, &arr);
            check(arr.selected == (int64_t) sel_ref, name + ": token");
            check(arr.size == n && same(cur.data(), ref.data(), n), name + ": probabilities");

            if (n > 1 && getenv("LLAMA_SAMPLER_DISABLE_FAST_DIST") == nullptr) {
                size_t n_sums;
                size_t n_vec[2];
                const double * sums = llama_sampler_dist_testing(smpl, &n_sums, n_vec);
                check(n_sums == sums_ref.size() && same(sums, sums_ref.data(), n_sums), name + ": running sums");

                // the maximum starts from candidate 0 (and stays there if that is a NaN) and looks at the n - 1 others
                const bool vec = vec_expected();
                check(n_vec[0] == (vec && !sorted && n >= 65 && !std::isnan(logits[0]) ? (n - 1)/8*8 : 0), name + ": the vector maximum was " + (n_vec[0] ? "used" : "NOT used"));
                check(n_vec[1] == (vec && n >= 64 ? n/8*8 : 0),                  name + ": the vector division was " + (n_vec[1] ? "used" : "NOT used"));
            }
        }
        llama_sampler_free(smpl);
    }

    if (!sorted) {
        const candidates ref = ref_min_p(init, 0.05f);
        if (!ref.empty()) { // else the sampler sorts
            cur = init;
            llama_token_data_array arr = { cur.data(), n, -1, false };
            llama_sampler * min_p = llama_sampler_init_min_p(0.05f, 0);
            llama_sampler_apply(min_p, &arr);
            check(arr.size == ref.size() && same(cur.data(), ref.data(), ref.size()), name + ": min-p");
            llama_sampler_free(min_p);
        }
    }
}

static void check_all_logits() {
    const size_t n = N_VOCAB;

    check_logits("normal, sigma 3",      normal_logits(n, 0.0f, 3.0f, 2));
    check_logits("normal, sigma 10",     normal_logits(n, 5.0f, 10.0f, 3));
    check_logits("language model like",  llm_logits(n, 4));
    check_logits("all below zero",       normal_logits(5000, -30.0f, 3.0f, 5));
    for (size_t m = 1; m <= 200; ++m) {
        check_logits("n = " + std::to_string(m), normal_logits(m, 0.0f, 3.0f, 100 + (uint32_t) m));
    }
    for (size_t pos = 0; pos < 80; ++pos) {
        // the maximum in every lane, in the first candidate and in the scalar rest; the others masked
        std::vector<float> v(80, -INFINITY);
        v[pos] = 1.5f;
        check_logits("all -inf but candidate " + std::to_string(pos), v);
    }

    std::vector<float> v = normal_logits(n, 0.0f, 3.0f, 13);
    std::sort(v.begin(), v.end(), std::greater<float>());
    check_logits("sorted, marked sorted", v, true);
    v[0] = -160.0f;
    check_logits("marked sorted wrongly, expf overflows", v, true);

    v = normal_logits(n, 0.0f, 3.0f, 12);
    for (auto & x : v) {
        x *= 1e30f;
    }
    check_logits("huge logits", v);
    v = normal_logits(n, 0.0f, 0.3f, 11);
    for (auto & x : v) {
        x *= 1e-40f;
    }
    check_logits("subnormal logits", v);
    check_logits("all equal", std::vector<float>(1001, 0.25f));

    std::mt19937 rng(9);
    for (int it = 0; it < 200; ++it) {
        // the maximum is a zero, of either sign
        v = normal_logits(131, -3.0f, 0.5f, 1000 + it);
        for (int k = 0; k < 6; ++k) {
            v[rng() % v.size()] = k % 2 ? 0.0f : -0.0f;
        }
        check_logits("maximum +0 or -0, " + std::to_string(it), v);
    }
#ifdef NDEBUG // else the sampler asserts that a token was found
    for (int it = 0; it < 200; ++it) {
        v = normal_logits(131, 0.0f, 3.0f, 2000 + it);
        for (int k = 0; k < 3; ++k) {
            v[rng() % v.size()] = float_of(0x7fc00000u | (rng() & 0x803fffffu));
        }
        if (it % 4 == 0) {
            v[0] = NAN;
        }
        check_logits("NaN, " + std::to_string(it), v);
    }
    check_logits("all -inf", std::vector<float>(100, -INFINITY));
    check_logits("all NaN",  std::vector<float>(100, NAN));
#endif
}

// the two passes themselves, on what a sampler run hardly ever contains
static void check_passes() {
#ifdef LLAMA_SAMPLER_VEC
    if (!llama_sampler_cpu_avx()) {
        return;
    }
    std::mt19937 rng(4321);
    for (int it = 0; it < 100000; ++it) {
        // quotients next to the middle between two floats, where the last bit of the double decides (a multiplication with 1/sum fails here and nowhere else)
        const double mid = (double) float_of(0x3f000000u + (rng() & 0x7fffffu)) + std::ldexp(1.0, -25); // between a float in [0.5, 1) and the next one
        const float  p   = float_of(0x3f000000u + (rng() & 0x7fffffu));
        double sum = (double) p/mid;
        switch (it % 5) {
            case 1: sum = std::nextafter(sum, 0.0);                      break;
            case 2: sum = std::nextafter(sum, 4.0);                      break;
            case 3: sum = 1.0 + (double) (rng() >> 8)/1048576.0;         break;
            case 4: sum = it % 2 ? (double) INFINITY : 3.0e-310;         break;
            default:                                                     break;
        }
        const size_t n = 24 + rng() % 9;
        candidates cur(n);
        for (size_t k = 0; k < n; ++k) {
            // any bits in id and logit: they have to stay
            cur[k] = llama_token_data{ (llama_token) rng(), float_of((uint32_t) rng()), it % 5 == 3 ? float_of(rng() % 0x3f800000u) : std::ldexp(p, -(int) (rng() % 40)) };
        }
        if (it % 97 == 0) {
            cur[5].p = 0.0f;
            cur[7].p = INFINITY;
        }
        candidates ref = cur;
        ref_div(ref.data(), n/8*8, sum);
        check(llama_sampler_vec_div(cur.data(), n, sum) == n/8*8 && same(cur.data(), ref.data(), n), "vector division");
    }
#endif
}

//
// the bench
//

static void bench(const char * name, int n_samples, const std::function<void()> & setup, const std::function<void()> & fn) {
    std::vector<double> us;
    for (int i = 0; i < n_samples + 20; ++i) {
        setup();
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        if (i >= 20) {
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    std::sort(us.begin(), us.end());
    printf("  %-72s %8.1f (%.1f)\n", name, us[us.size()/2], us[0]);
    fflush(stdout);
}

TEST_NOINLINE static void plain_fill(llama_token_data * data, const float * logits, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        data[i].id    = (llama_token) i;
        data[i].logit = logits[i];
        data[i].p     = 0.0f;
    }
}

static void main_bench(int ns) {
    const size_t n = N_VOCAB;
    const std::vector<float> logits = llm_logits(n, 4);
    candidates cur(n);
    volatile double sink = 0.0;

    printf("vocabulary %zu, %d samples per row, microseconds per sample: median (min); vector passes %s\n", n, ns, vec_expected() ? "ON" : "OFF");

    const auto none  = [&]() {};
    const auto build = [&]() { common_fill_candidates(cur.data(), logits.data(), n); };
    const float max_l = *std::max_element(logits.begin(), logits.end());

    printf("the passes alone (the array was just written, as in a sampler run)\n");
    bench("candidate array: before",                          ns, none, [&]() { ref_fill  (cur.data(), logits.data(), n); });
    bench("candidate array: scalar, field by field",          ns, none, [&]() { plain_fill(cur.data(), logits.data(), n); });
    bench("candidate array: common_fill_candidates",          ns, none, build);
    float m[8] = { 0 };
    bench("maximum: before",                                  ns, build, [&]() { ref_max(cur.data(), n, m); sink = sink + m[0]; });
#ifdef LLAMA_SAMPLER_VEC
    if (llama_sampler_cpu_avx()) {
        bench("maximum: vector",                              ns, build, [&]() { llama_sampler_vec_max(cur.data(), n, m); sink = sink + m[0]; });
    }
#endif
    double sum = 0.0;
    bench("expf and running sum: not changed",                ns, build, [&]() { sum = ref_exp(cur.data(), n, max_l); });
    const auto expd = [&]() { build(); sum = ref_exp(cur.data(), n, max_l); };
    bench("division: before",                                 ns, expd, [&]() { ref_div(cur.data(), n, sum); });
#ifdef LLAMA_SAMPLER_VEC
    if (llama_sampler_cpu_avx()) {
        bench("division: vector",                             ns, expd, [&]() { llama_sampler_vec_div(cur.data(), n, sum); });
    }
#endif

    printf("presets, with the candidate array\n");
    const auto preset = [&](const char * name, const std::vector<llama_sampler *> & samplers) {
        auto params = llama_sampler_chain_default_params();
        params.no_perf = true;
        llama_sampler * chain = llama_sampler_chain_init(params);
        for (auto * s : samplers) {
            llama_sampler_chain_add(chain, s);
        }
        bench(name, ns, none, [&]() {
            build();
            llama_token_data_array arr = { cur.data(), n, -1, false };
            llama_sampler_apply(chain, &arr);
            sink = sink + (double) arr.selected;
        });
        llama_sampler_free(chain);
    };
    preset("greedy (temperature 0)",                          { llama_sampler_init_temp_ext(0.0f, 0.0f, 1.0f), llama_sampler_init_greedy() });
    preset("temperature 1, top-k 20, top-p 0.95",             { llama_sampler_init_top_k(20), llama_sampler_init_top_p(0.95f, 0), llama_sampler_init_dist(1234) });
    preset("temperature 1, min-p 0.05",                       { llama_sampler_init_min_p(0.05f, 0), llama_sampler_init_dist(1234) });
    preset("temperature 1, top-k 0, top-p 1, min-p 0",        { llama_sampler_init_dist(1234) });
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        main_bench(argc > 2 ? std::max(10, atoi(argv[2])) : 400);
        return 0;
    }
    if (argc > 1) {
        printf("usage: %s [--bench [samples]]\n", argv[0]);
        return 2;
    }
    printf("vector passes expected: %s\n", vec_expected() ? "yes" : "no");
    check_passes();
    check_all_logits();
    printf("%s (%d failed checks)\n", n_fail ? "FAIL" : "ok: tokens, probabilities, running sums and candidates have the bits of the scalar loops", n_fail);
    return n_fail ? 1 : 0;
}
