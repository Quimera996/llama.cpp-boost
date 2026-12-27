// Evaluates a graph that updates a tensor in place, while GGML_CUDA_GRAPH_TEST_OOM makes every Nth step that can need memory for a
// CUDA graph fail. The result has the same bits only if every node ran exactly once and in order.
// The backend logs each failure, so their number shows when it tried to capture.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static constexpr int N_ELEMENTS = 1000;
static constexpr int N_LAYER    = 20; // 2 nodes per layer
static constexpr int N_EVAL     = 12; // CUDA graphs are captured at the second evaluation and replayed after it

static int n_failures = 0;
static int n_warnings = 0;

static void set_env(const char * name, int value) {
#ifdef _WIN32
    _putenv_s(name, std::to_string(value).c_str());
#else
    setenv(name, std::to_string(value).c_str(), 1);
#endif
}

static void log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (strstr(text, "for the CUDA graphs") != nullptr) {
        n_failures++;
        n_warnings += level == GGML_LOG_LEVEL_WARN;
    } else if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

// sleep_ms: before the last evaluation
static std::vector<float> run(ggml_backend_dev_t dev, int test_oom, int retry_ms, int sleep_ms) {
    set_env("GGML_CUDA_GRAPH_TEST_OOM", test_oom);
    set_env("GGML_CUDA_GRAPH_RETRY_MS", retry_ms);
    n_failures = 0;
    n_warnings = 0;

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_context_ptr ctx(ggml_init({ (3*N_LAYER + 1)*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));

    ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N_ELEMENTS);
    std::vector<ggml_tensor *> w;

    ggml_cgraph * gf  = ggml_new_graph(ctx.get());
    ggml_tensor * cur = x;
    for (int il = 0; il < N_LAYER; ++il) {
        w.push_back(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N_ELEMENTS));
        cur = ggml_scale_inplace(ctx.get(), cur, il % 2 == 0 ? 1.25f : 0.75f);
        cur = ggml_add_inplace(ctx.get(), cur, w.back());
    }
    ggml_build_forward_expand(gf, cur);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));

    std::vector<float> data(N_ELEMENTS);
    const auto fill = [&](ggml_tensor * t, int seed) {
        for (int i = 0; i < N_ELEMENTS; ++i) {
            data[i] = 0.001f*((i*37 + seed*101) % 1999 - 999);
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    };
    fill(x, 0);
    for (int il = 0; il < N_LAYER; ++il) {
        fill(w[il], il + 1);
    }

    for (int i = 0; i < N_EVAL; ++i) {
        if (i == N_EVAL - 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        }
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_tensor_get(x, data.data(), 0, ggml_nbytes(x));
    return data;
}

static bool has_cuda_graphs(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (strcmp(ggml_backend_reg_name(reg), "CUDA") != 0) {
        return false;
    }
    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    for (ggml_backend_feature * f = get_features ? get_features(reg) : nullptr; f != nullptr && f->name != nullptr; ++f) {
        if (strcmp(f->name, "USE_GRAPHS") == 0) {
            return true;
        }
    }
    return false;
}

int main() {
    if (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr) {
        printf("GGML_CUDA_DISABLE_GRAPHS is set, nothing tested\n");
        return 0;
    }
    set_env("GGML_CUDA_GRAPH_CHUNK_SIZE", 8); // 5 CUDA graphs per evaluation, read once
    ggml_log_set(log_callback, nullptr);
    ggml_backend_load_all();

    bool ok     = true;
    int  n_devs = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!has_cuda_graphs(dev)) {
            continue;
        }
        n_devs++;

        const std::vector<float> expected = run(dev, 0, 0, 0);
        ok = ok && n_failures == 0;

        // n_expected: the number of failures, 0: at least one
        const auto test = [&](int test_oom, int retry_ms, int sleep_ms, int n_expected) {
            const std::vector<float> result = run(dev, test_oom, retry_ms, sleep_ms);
            const bool same  = memcmp(result.data(), expected.data(), N_ELEMENTS*sizeof(float)) == 0;
            const bool count = (n_expected == 0 ? n_failures > 0 : n_failures == n_expected) && n_warnings == (n_failures + 9)/10;
            printf("%s, every step number %d fails, pause %d ms: %s, %d failures, %d warnings: %s\n", ggml_backend_dev_name(dev), test_oom,
                    retry_ms, same ? "same result" : "DIFFERENT RESULT", n_failures, n_warnings, same && count ? "OK" : "FAIL");
            ok = ok && same && count;
        };

        // a chunk has 3 steps: begin of the capture, instantiation, upload
        for (int test_oom : { 2, 3, 4, 5, 6, 7, 8, 11 }) {
            test(test_oom, 0, 0, 0);
        }
        // the begin of each capture fails: one failure for each evaluation that tries to capture
        test(1, 0,         0,    N_EVAL - 1);
        test(1, 1000*1000, 0,    1);          // all evaluations after the first failure are in the pause
        test(1, 5000,      5500, 2);          // the last one is after it
    }
    printf("%s\n", !ok ? "FAILED" : n_devs == 0 ? "no device with CUDA graphs, nothing tested" : "all tests passed");
    return ok ? 0 : 1;
}
