// A hyper-connection mixer, a gated norm and a shared expert as in qwen4exp, evaluated through the scheduler in two forms:
// as the model builds them, and with a copy after every node that a CUDA fusion could take or that could write the q8_1 rows of
// a matmul ([TAG_CONVERT_SCRATCH] in ggml-cuda). Both forms must give the same bits on the same device.
// test-backend-ops does not run graph_optimize, so it does not cover this.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t N_HC   = 4;
static constexpr int64_t N_LOW  = 256; // low rank of the mixer
static constexpr int64_t N_HEAD = 8;   // heads of 128 values of the gated norm

static constexpr int N_EVAL = 4; // CUDA graphs are captured at the second evaluation and replayed after it

struct test_model {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    std::map<std::string, ggml_tensor *> w;

    test_model(ggml_backend_t backend, int64_t n_embd, std::mt19937 & rng) {
        const int64_t n_v = 128*N_HEAD;

        ctx.reset(ggml_init({ 32*ggml_tensor_overhead(), nullptr, true }));
        const auto add = [&](const char * name, ggml_type type, int64_t ne0, int64_t ne1) {
            w[name] = ggml_new_tensor_2d(ctx.get(), type, ne0, ne1);
        };
        add("norm",        GGML_TYPE_F32,  n_embd,      N_HC);
        add("down_inject", GGML_TYPE_Q8_0, n_embd*N_HC, N_LOW + N_HC);
        add("up",          GGML_TYPE_Q4_K, N_LOW,       n_embd*N_HC);
        add("core",        GGML_TYPE_Q6_K, n_embd,      n_v);
        add("z",           GGML_TYPE_Q4_K, n_embd,      n_v);
        add("norm_v",      GGML_TYPE_F32,  128,         1);
        add("out",         GGML_TYPE_Q6_K, n_v,         n_embd);
        add("shexp",       GGML_TYPE_Q8_0, n_embd,      n_embd);
        add("shexp_gate",  GGML_TYPE_F32,  n_embd,      1);

        buf.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        std::normal_distribution<float> dist(0.0f, 0.1f);
        for (auto & [name, t] : w) {
            std::vector<float> data(ggml_nelements(t));
            for (float & v : data) {
                v = dist(rng);
            }
            std::vector<uint8_t> bytes(ggml_nbytes(t));
            if (t->type == GGML_TYPE_F32) {
                memcpy(bytes.data(), data.data(), bytes.size());
            } else {
                ggml_quantize_chunk(t->type, data.data(), bytes.data(), 0, t->ne[1], t->ne[0], nullptr);
            }
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
    }
};

struct test_graph {
    ggml_context_ptr       ctx;
    ggml_backend_sched_ptr sched;
    ggml_cgraph *          gf  = nullptr;
    ggml_tensor *          inp = nullptr;
    std::vector<ggml_tensor *> outs;

    // separate: a copy after every node that could be fused or write converted rows
    test_graph(std::vector<ggml_backend_t> backends, const test_model & model, int64_t n_embd, int64_t n_tokens, bool separate) {
        ctx.reset(ggml_init({ 128*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        ggml_context * c = ctx.get();
        const auto & w   = model.w;
        const auto   sep = [&](ggml_tensor * t) { return separate ? ggml_cont(c, t) : t; };

        inp = ggml_new_tensor_3d(c, GGML_TYPE_F32, n_embd, N_HC, n_tokens);
        ggml_set_input(inp);

        // the mixer
        ggml_tensor * xn     = sep(ggml_mul(c, ggml_rms_norm(c, inp, 1e-6f), w.at("norm")));
        ggml_tensor * scaled = sep(ggml_scale(c, ggml_mul_mat(c, w.at("down_inject"), ggml_reshape_2d(c, xn, n_embd*N_HC, n_tokens)), 1.0f/N_HC));
        ggml_tensor * low    = sep(ggml_silu(c, ggml_view_2d(c, scaled, N_LOW, n_tokens, scaled->nb[1], 0)));
        ggml_tensor * inject = ggml_view_2d(c, scaled, N_HC, n_tokens, scaled->nb[1], N_LOW*sizeof(float));
        ggml_tensor * gate   = ggml_mul_mat(c, w.at("up"), low);
        ggml_tensor * mixed  = sep(ggml_dsv4_hc_pre_gated(c, xn, ggml_reshape_3d(c, gate, n_embd, N_HC, n_tokens), 1.0f/N_HC));

        // the gated norm over heads, read as one row by the matmul after it
        ggml_tensor * core  = ggml_reshape_3d(c, ggml_mul_mat(c, w.at("core"), mixed), 128, N_HEAD, n_tokens);
        ggml_tensor * z     = ggml_reshape_3d(c, ggml_mul_mat(c, w.at("z"),    mixed), 128, N_HEAD, n_tokens);
        ggml_tensor * gated = sep(ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, core, 1e-6f), w.at("norm_v")), sep(ggml_sigmoid(c, z))));
        ggml_tensor * cur   = ggml_mul_mat(c, w.at("out"), ggml_reshape_2d(c, gated, 128*N_HEAD, n_tokens));

        // the shared expert
        ggml_tensor * shexp = ggml_mul_mat(c, w.at("shexp"), mixed);
        ggml_tensor * sg    = sep(ggml_sigmoid(c, ggml_mul_mat(c, w.at("shexp_gate"), mixed)));
        cur = ggml_add(c, cur, sep(ggml_mul(c, shexp, sg)));

        ggml_tensor * res = ggml_dsv4_hc_post(c, cur, inp, ggml_scale(c, ggml_sigmoid(c, inject), 2.0f), nullptr);

        // last, the mixer output changed in place: a view of it must not get the rows written before the change
        ggml_tensor * changed = ggml_mul_mat(c, w.at("shexp"), ggml_reshape_2d(c, ggml_scale_inplace(c, mixed, 2.0f), n_embd, n_tokens));

        outs = { cur, res, changed };
        gf   = ggml_new_graph(c);
        for (ggml_tensor * t : outs) {
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }

        sched.reset(ggml_backend_sched_new(backends.data(), nullptr, backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true));
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), gf));
    }

    std::vector<uint8_t> eval(const std::vector<float> & data) {
        ggml_backend_tensor_set(inp, data.data(), 0, ggml_nbytes(inp));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
        std::vector<uint8_t> res;
        for (ggml_tensor * t : outs) {
            res.resize(res.size() + ggml_nbytes(t));
            ggml_backend_tensor_get(t, res.data() + res.size() - ggml_nbytes(t), 0, ggml_nbytes(t));
        }
        return res;
    }
};

int main() {
    ggml_backend_load_all();

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_ptr gpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));

    std::vector<ggml_backend_t> backends = { cpu.get() };
    // CUDA only: count the matmuls that took their q8_1 rows from the producer, and the fused SIGMOID -> MUL -> ADD
    typedef uint64_t (*counter_t)();
    counter_t reuses   = nullptr;
    counter_t launches = nullptr;
    if (gpu) {
        backends.insert(backends.begin(), gpu.get());
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(gpu.get()));
        reuses   = (counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmvq_src1_reuses");
        launches = (counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sigmoid_mul_add_launches");
        if (strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && (!reuses || !launches)) {
            printf("FAILED: no counters\n");
            return 1;
        }
    }
    printf("device: %s\n", ggml_backend_name(backends[0]));

    // the counts are only checked without the switches that change them; GGML_CUDA_GRAPH_OPT=1 reserves no scratch
    const auto any_set = [](std::vector<const char *> names) {
        bool res = false;
        for (const char * name : names) {
            res = res || getenv(name) != nullptr;
        }
        return res;
    };
    const bool check_reuses   = reuses && !any_set({ "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_GRAPH_OPT", "GGML_CUDA_CONVERT_SCRATCH",
        "GGML_CUDA_DISABLE_CONVERT_HC", "GGML_CUDA_DISABLE_SCALE_SILU_FUSION" });
    const bool check_launches = launches && !any_set({ "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_GRAPH_OPT", "GGML_CUDA_DISABLE_SIGMOID_MUL_ADD_FUSION" });

    int n_fail = 0;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist;
    // 768: rows with padding, only a single row can be shared
    for (int64_t n_embd : { 512, 768, 2048 }) {
        const test_model model(backends[0], n_embd, rng);
        for (int64_t n_tokens : { 1, 2, 3, 8, 9 }) {
            test_graph fused   (backends, model, n_embd, n_tokens, false);
            test_graph separate(backends, model, n_embd, n_tokens, true);

            bool     ok         = true;
            uint64_t n_reuses   = 0;
            uint64_t n_launches = 0;
            for (int i = 0; i < N_EVAL; ++i) {
                std::vector<float> data(ggml_nelements(fused.inp));
                for (float & v : data) {
                    v = dist(rng);
                }
                const uint64_t r0 = reuses   ? reuses()   : 0;
                const uint64_t l0 = launches ? launches() : 0;
                const auto     a  = fused.eval(data);
                const uint64_t r1 = reuses   ? reuses()   : 0;
                const uint64_t l1 = launches ? launches() : 0;
                const auto     b  = separate.eval(data);
                // the later evaluations can replay a CUDA graph, which launches without the counters
                if (i == 0) {
                    n_reuses   = r1 - r0;
                    n_launches = l1 - l0;
                }
                ok = ok && a == b && (!reuses || reuses() == r1) && (!launches || launches() == l1);
            }
            // the norm, the SILU, the mixer output (its three matmuls are one group) and the gated norm
            if (check_reuses && n_tokens == 1 && n_embd % 512 == 0) {
                ok = ok && n_reuses == 4;
            }
            // with more tokens it depends on the GPU how many of them MMVQ still computes, but some do
            if (check_reuses && ((n_tokens > 1 && n_tokens <= 3 && n_embd % 512 == 0) || (n_tokens == 8 && n_embd == 512))) {
                ok = ok && n_reuses > 0;
            }
            if (check_launches) {
                ok = ok && n_launches == 1;
            }
            printf("n_embd %4d, n_tokens %d: %s, q8_1 rows reused by %d matmuls, %d fused shared expert\n",
                (int) n_embd, (int) n_tokens, ok ? "OK" : "FAIL", (int) n_reuses, (int) n_launches);
            n_fail += !ok;
        }
    }

    printf("%s\n", n_fail == 0 ? "all tests passed" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
