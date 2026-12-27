// MoE cache internal ops and compute buffer borrowing, against a reference on the host
// ggml_internal_cache_assign, ggml_internal_cache_fill, ggml_internal_cache_fill_staged, ggml_internal_cache_book, ggml_internal_host_call
// and ggml_internal_host_add (see ggml-cuda/internal-ops.cu)
// and the thread that serves the staged copies (see llama-moe-stage.h), also without a device

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-moe-stage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

enum test_result {
    TEST_OK,
    TEST_FAIL,
    TEST_NOT_SUPPORTED,
};

// the state of a cache as the ops keep it, each vector has the layout of its tensor
struct cache_ref {
    int n_expert;
    int n_layer;
    int n_slots;
    int n_class;
    int n_decay;

    std::vector<int32_t> map;      // [n_expert, n_layer] slot of each expert, -1 if not cached
    std::vector<int32_t> lru;      // [4*n_slots + 2*n_class + 4 + 2*n_log] see below
    std::vector<float>   crf;      // [n_expert, n_layer] decayed number of uses of each expert
    std::vector<int64_t> last_use; // [n_expert, n_layer] clock of the layer at the last use of each expert, -1 if not used
    std::vector<int64_t> clock;    // [n_layer + 2] tokens seen by each layer, then the hits and the misses of all layers
    std::vector<float>   decay;    // [n_decay + n_class] decay of the CRF after d tokens, then the least CRF of each class
    std::vector<int32_t> carry;    // [n_layer] fraction of a miss that each layer carries to its next assign with a share, in 1/65536

    int32_t * key_of()   { return lru.data(); }             // key (layer*n_expert + expert) of the expert in each slot, -1 if empty
    int32_t * prev()     { return lru.data() + 1*n_slots; } // one LRU list per class, the head is the least recently used end
    int32_t * next()     { return lru.data() + 2*n_slots; }
    int32_t * list_of()  { return lru.data() + 3*n_slots; } // class list of each slot
    int32_t * head()     { return lru.data() + 4*n_slots; }
    int32_t * tail()     { return head() + n_class; }
    int32_t * n_filled() { return tail() + n_class; }       // slots that hold an expert
    int32_t * log()      { return n_filled() + 1; }         // of the last assign: hits, misses, tokens, then (expert, slot) of each hit and of each miss

    // an empty cache: all the slots are in the list of class 0
    cache_ref(int n_expert, int n_layer, int n_slots, int n_class, int n_decay, int n_log)
        : n_expert(n_expert), n_layer(n_layer), n_slots(n_slots), n_class(n_class), n_decay(n_decay),
          map(n_expert*n_layer, -1), lru(4*n_slots + 2*n_class + 4 + 2*n_log, -1), crf(n_expert*n_layer, 0.0f),
          last_use(n_expert*n_layer, -1), clock(n_layer + 2, 0), decay(n_decay + n_class), carry(n_layer, 0) {
        for (int s = 0; s < n_slots; s++) {
            prev()[s]    = s - 1;
            next()[s]    = s + 1 < n_slots ? s + 1 : -1;
            list_of()[s] = 0;
        }
        head()[0] = 0;
        tail()[0] = n_slots - 1;
        std::fill(n_filled(), lru.data() + lru.size(), 0);

        // half-life of 4 tokens, class = floor(log2(CRF))
        for (int d = 0; d < n_decay; d++) {
            decay[d] = std::exp2(-d/4.0f);
        }
        for (int c = 0; c < n_class; c++) {
            decay[n_decay + c] = c == 0 ? 0.0f : std::ldexp(1.0f, c);
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of()[s];
        if (from == c && s == tail()[from]) {
            return;
        }
        if (prev()[s] >= 0) {
            next()[prev()[s]] = next()[s];
        } else {
            head()[from] = next()[s];
        }
        if (next()[s] >= 0) {
            prev()[next()[s]] = prev()[s];
        } else {
            tail()[from] = prev()[s];
        }
        prev()[s] = tail()[c];
        next()[s] = -1;
        if (tail()[c] >= 0) {
            next()[tail()[c]] = s;
        } else {
            head()[c] = s;
        }
        tail()[c]    = s;
        list_of()[s] = c;
    }

    // update the CRF of a key at its use, fma rounds the same on the host and on the devices
    void use(int il, int32_t key) {
        const int64_t d = clock[il] - last_use[key];
        crf[key]      = fmaf(crf[key], d < n_decay ? decay[d] : 0.0f, 1.0f);
        last_use[key] = clock[il];
    }

    int class_of(int32_t key) const {
        int c = 0;
        for (int i = 1; i < n_class; i++) {
            c += crf[key] >= decay[n_decay + i];
        }
        return c;
    }

    // ggml_internal_cache_assign: the result for the selected experts ids [n_used, n_tokens] of layer il
    // share: with a share of share_q/65536 of the misses left to the host and n_zero slots for them
    std::vector<int32_t> assign(int il, const std::vector<int32_t> & ids, int n_tokens, bool share = false, uint32_t share_q = 0, int n_zero = 0) {
        const int n_ids = (int) ids.size();
        int32_t * map_l = map.data() + il*n_expert;

        GGML_ASSERT(log()[0] == 0 && log()[1] == 0); // the book op of the last assign ran

        std::vector<int32_t> res((share ? 5 : 4)*n_ids, -1);
        std::vector<int32_t> first(n_expert, -1); // index in ids of the first use of each expert
        std::vector<int32_t> misses;

        int32_t n_hit = 0;
        for (int i = 0; i < n_ids; i++) {
            const int32_t e = ids[i];
            if (first[e] >= 0) {
                continue;
            }
            first[e] = i;
            if (map_l[e] >= 0) {
                log()[3 + 2*n_hit + 0] = e;
                log()[3 + 2*n_hit + 1] = map_l[e];
                n_hit++;
            } else {
                use(il, il*n_expert + e);
                misses.push_back(e);
            }
        }

        // once all the slots are in use, the share of the misses with the lowest CRF is left to the host, the rest of a miss is carried over
        std::vector<int32_t> zero(n_expert, -1); // the slot after the cached ones of each expert of the host
        if (share) {
            const uint64_t acc = (uint64_t) misses.size()*(*n_filled() == n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            size_t n_keep = std::min<uint64_t>(acc >> 16, misses.size());
            if (n_keep > 0) {
                std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                    const float crf_a = crf[il*n_expert + a];
                    const float crf_b = crf[il*n_expert + b];
                    return crf_a != crf_b ? crf_a < crf_b : a < b;
                });
                // each gets a slot that no other expert of its tokens has, a miss that gets none is copied
                const int n_used = n_ids/n_tokens;
                std::vector<uint64_t> token_zero(n_tokens, 0);
                for (size_t i = 0; i < n_keep; ) {
                    const int32_t e = misses[i];
                    uint64_t used = 0;
                    for (int k = 0; k < n_ids; k++) {
                        if (ids[k] == e) {
                            used |= token_zero[k/n_used];
                        }
                    }
                    int z = 0;
                    while (z < 64 && (used >> z & 1)) {
                        z++;
                    }
                    if (z >= n_zero) {
                        std::swap(misses[i], misses[--n_keep]);
                        continue;
                    }
                    for (int k = 0; k < n_ids; k++) {
                        if (ids[k] == e) {
                            token_zero[k/n_used] |= 1ull << z;
                        }
                    }
                    zero[e] = n_slots + z;
                    i++;
                }
                misses.erase(misses.begin(), misses.begin() + n_keep);
            }
        }

        // in expert order, so that consecutive experts often get consecutive slots
        std::sort(misses.begin(), misses.end());
        int32_t n_miss = 0;
        for (int32_t e : misses) {
            // an empty slot, else the least recently used slot of each class with the max age/2^class
            int32_t v       = -1;
            int64_t v_score = -1;
            for (int c = 0; c < n_class; c++) {
                // the selected experts of this layer keep their slots
                int32_t s = head()[c];
                while (s >= 0 && key_of()[s] >= 0 && key_of()[s] / n_expert == il && first[key_of()[s] % n_expert] >= 0) {
                    s = next()[s];
                }
                if (s < 0) {
                    continue;
                }
                const int32_t key = key_of()[s];
                if (key < 0) {
                    v = s;
                    break;
                }
                // age/2^class, times 2^(n_class - 1)
                const int64_t score = (clock[key / n_expert] - last_use[key]) << (n_class - 1 - c);
                if (score > v_score) {
                    v       = s;
                    v_score = score;
                }
            }
            GGML_ASSERT(v >= 0);

            if (key_of()[v] >= 0) {
                map[key_of()[v]] = -1;
            } else {
                (*n_filled())++;
            }
            const int32_t key = il*n_expert + e;
            key_of()[v] = key;
            map_l[e]    = v;
            move(v, class_of(key));
            log()[3 + 2*(n_hit + n_miss) + 0] = e;
            log()[3 + 2*(n_hit + n_miss) + 1] = v;
            n_miss++;
            res[n_ids + first[e]] = e;
        }

        for (int i = 0; i < n_ids; i++) {
            const bool    host   = zero[ids[i]] >= 0;
            const int32_t s      = host ? zero[ids[i]] : map_l[ids[i]];
            const bool    copied = res[n_ids + first[ids[i]]] >= 0;
            res[i]           = s;
            res[2*n_ids + i] = copied || host ? -1 : s;
            res[3*n_ids + i] = copied ? s : -1;
            if (share) {
                res[4*n_ids + i] = host ? ids[i] : -1;
            }
        }

        log()[0] = n_hit;
        log()[1] = n_miss;
        log()[2] = n_tokens;

        return res;
    }

    // ggml_internal_cache_book: the CRF and the promotion of the hits, then the misses again, the clock, the counters
    void book(int il) {
        const int32_t n_hit  = log()[0];
        const int32_t n_miss = log()[1];

        for (int32_t k = 0; k < n_hit + n_miss; k++) {
            const int32_t key = il*n_expert + log()[3 + 2*k];
            if (k < n_hit) {
                use(il, key);
            }
            move(log()[3 + 2*k + 1], class_of(key));
        }

        clock[il]          += log()[2];
        clock[n_layer + 0] += n_hit;
        clock[n_layer + 1] += n_miss;
        log()[0] = 0;
        log()[1] = 0;
        log()[2] = 0;
    }
};

// memory that the device reads at its host address, in its host buffer type if it has one
struct host_memory {
    ggml_backend_buffer_ptr buf;
    std::vector<uint8_t>    vec;

    uint8_t * alloc(ggml_backend_dev_t dev, size_t size) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        if (buft != nullptr) {
            buf.reset(ggml_backend_buft_alloc_buffer(buft, size));
        }
        if (buf) {
            return (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        }
        vec.resize(size);
        return vec.data();
    }
};

static ggml_context_ptr make_context(size_t n_tensors) {
    ggml_init_params params = { ggml_tensor_overhead()*n_tensors + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    return ggml_context_ptr(ggml_init(params));
}

static bool supported(ggml_backend_t backend, ggml_cgraph * gf) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            return false;
        }
    }
    return true;
}

// the i-th address of the params of an op
static void set_address(ggml_tensor * op, int i, const void * addr) {
    const int64_t a = (intptr_t) addr;
    memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], &a, sizeof(a));
}

static void set_host(ggml_tensor * fill, const void * host) {
    set_address(fill, 0, host);
}

template <typename T>
static void set_tensor(ggml_tensor * t, const std::vector<T> & data) {
    GGML_ASSERT(data.size()*sizeof(T) == ggml_nbytes(t));
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

// false and the first difference in err if the tensor is not the reference
template <typename T>
static bool check(std::string & err, const std::string & what, const ggml_tensor * t, const std::vector<T> & ref) {
    GGML_ASSERT(ref.size()*sizeof(T) == ggml_nbytes(t));
    std::vector<T> data(ref.size());
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < ref.size(); i++) {
        if (memcmp(&data[i], &ref[i], sizeof(T)) != 0) {
            err = what + ": element " + std::to_string(i) + " of " + std::to_string(ref.size()) + " differs";
            return false;
        }
    }
    return true;
}

// rows of valid data of the type
static std::vector<uint8_t> random_rows(ggml_type type, int64_t n_per_row, int64_t n_rows, int seed) {
    std::vector<float> data(n_per_row*n_rows);
    std::default_random_engine rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float & x : data) {
        x = dist(rng);
    }
    std::vector<uint8_t> res(ggml_row_size(type, n_per_row)*n_rows);
    if (type == GGML_TYPE_F32) {
        memcpy(res.data(), data.data(), res.size());
    } else {
        ggml_quantize_chunk(type, data.data(), res.data(), 0, n_rows, n_per_row, nullptr);
    }
    return res;
}

// ggml_internal_cache_fill: rows copied from host memory, then all the rows read by their rows in the result
// ne: of the destination, dim: dimension of its rows, n_src: rows in host memory
static test_result test_fill(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, ggml_type type, std::array<int64_t, 3> ne, int dim, int n_src, int n_fill) {
    ggml_context_ptr ctx_ptr = make_context(16);
    ggml_context *   ctx     = ctx_ptr.get();

    const int64_t n = ne[dim];

    ggml_tensor * dst = ggml_new_tensor_3d(ctx, type, ne[0], ne[1], ne[2]);

    // a list of all the rows, the first n_fill of them are copied
    ggml_tensor * fills = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, 2);

    ggml_tensor * filled = ggml_custom_inplace(ctx, fills, &dst, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
    set_host(filled, nullptr);
    filled->op_params[GGML_INTERNAL_OP_PARAMS + 2] = dim;

    // the read takes the rows from the result, so it follows the copy
    ggml_tensor * out = ggml_get_rows(ctx, ggml_reshape_2d(ctx, dst, ggml_nelements(dst)/n, n), ggml_view_1d(ctx, filled, n, 0));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    const size_t row_size = dst->nb[dim];

    const std::vector<uint8_t> src_data = random_rows(type, ne[0], row_size/dst->nb[1]*n_src, 1);
    const std::vector<uint8_t> dst_data = random_rows(type, ne[0], ne[1]*ne[2], 2);

    host_memory host;
    uint8_t * host_data = host.alloc(dev, src_data.size());
    memcpy(host_data, src_data.data(), src_data.size());

    // false if the device cannot read the memory
    set_host(filled, host_data);
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    // the rows of the destination in a random order, every third of the first n_fill entries and the rest copy nothing
    std::default_random_engine rng(n_fill);
    std::vector<int32_t> list(2*n);
    for (int i = 0; i < n; i++) {
        list[i] = i;
    }
    std::shuffle(list.begin(), list.begin() + n, rng);
    for (int i = 0; i < n; i++) {
        list[n + i] = i >= n_fill || i % 3 == 2 ? -1 : (int32_t) (rng() % n_src);
    }

    std::vector<uint8_t> ref = dst_data;
    for (int i = 0; i < n; i++) {
        if (list[n + i] >= 0) {
            memcpy(ref.data() + list[i]*row_size, src_data.data() + list[n + i]*row_size, row_size);
        }
    }

    const int64_t n_per_row = ggml_nelements(dst)/n;
    std::vector<float> ref_out(n*n_per_row);
    for (int i = 0; i < n; i++) {
        const uint8_t * row = ref.data() + list[i]*row_size;
        if (type == GGML_TYPE_F32) {
            memcpy(ref_out.data() + i*n_per_row, row, row_size);
        } else {
            ggml_get_type_traits(type)->to_float(row, ref_out.data() + i*n_per_row, n_per_row);
        }
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    set_tensor(dst,   dst_data);
    set_tensor(fills, list);

    // again as a captured graph, a copy leaves the same rows when it runs again
    bool ok = true;
    for (int run = 0; run < 3 && ok; run++) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        const std::string at = "run " + std::to_string(run) + ": ";
        ok = ok && check(err, at + "rows of the tensor", dst, ref);
        ok = ok && check(err, at + "rows that were read", out, ref_out);
        ok = ok && check(err, at + "list", fills, list);
    }

    return ok ? TEST_OK : TEST_FAIL;
}

// a shared expert next to experts that are copied: the CUDA backend computes it during the copy, but its gate, the product and the sum
// are still one kernel (GGML_CUDA_DISABLE_OVERLAP_KEEP_GATE). the same bits as with a copy of the gate, which prevents that fusion
static test_result test_shared_expert(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
    constexpr int64_t n_embd   = 64;
    constexpr int64_t n_tokens = 4;

    ggml_context_ptr ctx_ptr = make_context(16);
    ggml_context *   ctx     = ctx_ptr.get();

    ggml_tensor * bank  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * fills = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tokens, 2);
    ggml_tensor * shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_embd);
    ggml_tensor * gate  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, 1);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);

    const std::vector<uint8_t> src_data = random_rows(GGML_TYPE_F32, n_embd, n_tokens, 1);
    host_memory host;
    uint8_t * host_data = host.alloc(dev, src_data.size());
    memcpy(host_data, src_data.data(), src_data.size());

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);
    set_tensor(bank,  random_rows(GGML_TYPE_F32, n_embd, n_tokens, 2));
    set_tensor(shexp, random_rows(GGML_TYPE_F32, n_embd, n_embd,   3));
    set_tensor(gate,  random_rows(GGML_TYPE_F32, n_embd, 1,        4));
    set_tensor(x,     random_rows(GGML_TYPE_F32, n_embd, n_tokens, 5));
    set_tensor(fills, std::vector<int32_t>{ 0, 1, 2, 3, 3, -1, 0, 1 });

    typedef uint64_t (*counter_t)();
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const auto launches = (counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sigmoid_mul_add_launches");

    bool can_fuse = strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    for (const char * name : { "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_GRAPH_OPT", "GGML_CUDA_DISABLE_SIGMOID_MUL_ADD_FUSION",
            "GGML_CUDA_CACHE_OVERLAP", "GGML_CUDA_DISABLE_OVERLAP_KEEP_GATE" }) {
        can_fuse = can_fuse && getenv(name) == nullptr;
    }

    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));

    std::vector<uint8_t> res[2];
    for (bool separate : { false, true }) {
        ggml_context_ptr ctx_gf = make_context(32);
        ggml_context *   c      = ctx_gf.get();

        ggml_tensor * filled = ggml_custom_inplace(c, fills, &bank, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        set_host(filled, host_data);
        filled->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1;

        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_tensor * routed = ggml_get_rows(c, bank, ggml_view_1d(c, filled, n_tokens, 0));
        ggml_build_forward_expand(gf, routed);

        ggml_tensor * shared = ggml_mul_mat(c, shexp, x);
        ggml_build_forward_expand(gf, shared);
        ggml_tensor * g = ggml_sigmoid(c, ggml_mul_mat(c, gate, x));
        shared = ggml_mul(c, shared, separate ? ggml_cont(c, g) : g);
        ggml_tensor * out = ggml_add(c, routed, shared);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        if (!supported(backend, gf)) {
            return TEST_NOT_SUPPORTED;
        }

        // only the scheduler lets the backend reorder the graph
        std::vector<ggml_backend_t> backends = { backend, cpu.get() };
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends.data(), nullptr, backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true));
        const uint64_t n_start = launches ? launches() : 0;
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS);
        const int n_launches = launches ? (int) (launches() - n_start) : 0;
        if (n_launches != (can_fuse && !separate)) {
            err = std::string(separate ? "with" : "without") + " a copy of the gate: " + std::to_string(n_launches) + " fused shared experts";
            return TEST_FAIL;
        }
        res[separate].resize(ggml_nbytes(out));
        ggml_backend_tensor_get(out, res[separate].data(), 0, ggml_nbytes(out));
    }
    if (res[0] != res[1]) {
        err = "the results differ";
        return TEST_FAIL;
    }
    return TEST_OK;
}

// the ops as a model uses them, for several rounds on the same caches:
// ggml_internal_cache_assign, ggml_internal_cache_fill of each bank with its result, ggml_internal_cache_book, then a read of the copied rows
// n_banks: tensors per expert, n_caches: each with its own state, used in turn
// share_q: if not 0, the assign leaves this share of the misses to the host, in 1/65536, with n_zero slots for them after the cached ones
static test_result test_cache(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks, int n_caches,
        uint32_t share_q, int n_zero) {
    const bool share    = share_q > 0;
    const int n_planes  = share ? 5 : 4;
    const int n_class   = 8;
    const int n_decay   = 16;
    const int n_per_row = 6;
    const int n_rounds  = 8;
    const int n_runs    = 3;

    const int n_ids = n_used*n_tokens;
    const int n_log = std::min(n_ids, n_expert);

    ggml_context_ptr ctx_ptr = make_context(256);
    ggml_context *   ctx     = ctx_ptr.get();

    struct cache {
        cache_ref ref;
        std::vector<std::vector<float>> ref_banks;

        ggml_tensor * map      = nullptr;
        ggml_tensor * lru      = nullptr;
        ggml_tensor * crf      = nullptr;
        ggml_tensor * last_use = nullptr;
        ggml_tensor * clock    = nullptr;
        ggml_tensor * carry    = nullptr;
        ggml_tensor * lru_last = nullptr; // result of the last book op
        ggml_tensor * crf_read = nullptr;
        std::vector<ggml_tensor *> banks;

        explicit cache(const cache_ref & ref) : ref(ref) {}
    };

    std::vector<cache> caches;
    for (int ic = 0; ic < n_caches; ic++) {
        cache c(cache_ref(n_expert, n_layer, n_slots, n_class, n_decay, n_log));
        c.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        c.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.ref.lru.size());
        c.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        c.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        c.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        c.carry    = share ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer) : nullptr;
        c.lru_last = c.lru;
        for (int b = 0; b < n_banks; b++) {
            c.banks.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, n_slots + n_zero));
            c.ref_banks.emplace_back(n_per_row*(n_slots + n_zero), -1.0f);
        }
        caches.push_back(c);
    }
    ggml_tensor * decay = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_decay + n_class);

    // each expert of each layer, bank and cache has its own row in host memory
    const auto host_row = [&](int ic, int b, int il, int e) {
        return (size_t) (((ic*n_banks + b)*n_layer + il)*n_expert + e)*n_per_row;
    };

    struct round {
        int ic;
        int il;
        ggml_tensor * ids;
        ggml_tensor * slots;
        ggml_tensor * rows;
        std::vector<ggml_tensor *> fills;
    };
    std::vector<round> rounds;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int r = 0; r < n_rounds; r++) {
        round rd;
        rd.ic = r % n_caches;
        rd.il = (r / n_caches) % n_layer;
        cache & c = caches[rd.ic];

        rd.ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);

        // the assign takes the lists from the last book op of the cache, so the two are computed in order
        ggml_tensor * args[] = { rd.ids, c.map, c.lru_last, c.crf, c.last_use, c.clock, decay, c.carry };
        rd.slots = ggml_custom_4d(ctx, GGML_TYPE_I32, n_ids, n_planes, 1, 1, args, share ? 8 : 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 0] = rd.il;
        rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_slots;
        rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
        if (share) {
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) share_q;
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
        }

        // all the copies of a round, then the book op, then the read: as many ops as possible run next to each other
        // each copy passes the slots on
        ggml_tensor * filled = rd.slots;
        for (int b = 0; b < n_banks; b++) {
            filled = ggml_custom_inplace(ctx, filled, &c.banks[b], 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
            set_host(filled, nullptr);
            filled->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1;
            rd.fills.push_back(filled);
        }
        ggml_build_forward_expand(gf, filled);

        ggml_tensor * book_args[] = { rd.slots, c.crf, c.last_use, c.clock, decay };
        c.lru_last = ggml_custom_inplace(ctx, c.lru_last, book_args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        c.lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 0] = rd.il;
        c.lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_slots;
        c.lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
        ggml_build_forward_expand(gf, c.lru_last);

        // the rows of the selected experts by their slots in the result of the copies, every other round through a reshape of it
        if (r % 2 == 1) {
            filled = ggml_reshape_1d(ctx, filled, n_planes*n_ids);
        }
        rd.rows = ggml_get_rows(ctx, c.banks[r % n_banks], ggml_view_1d(ctx, filled, n_ids, 0));
        ggml_build_forward_expand(gf, rd.rows);

        rounds.push_back(rd);
    }

    // a node that reads the state follows the last book op
    for (cache & c : caches) {
        c.crf_read = ggml_scale(ctx, c.crf, 1.0f);
        ggml_build_forward_expand(gf, c.crf_read);
    }

    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    const size_t n_host = host_row(n_caches, 0, 0, 0);
    host_memory host;
    float * host_data = (float *) host.alloc(dev, n_host*sizeof(float));
    for (size_t i = 0; i < n_host; i++) {
        host_data[i] = (float) i;
    }

    // false if the device cannot read the memory
    for (round & rd : rounds) {
        for (int b = 0; b < n_banks; b++) {
            set_host(rd.fills[b], host_data + host_row(rd.ic, b, rd.il, 0));
        }
    }
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    set_tensor(decay, caches[0].ref.decay);
    for (cache & c : caches) {
        set_tensor(c.map,      c.ref.map);
        set_tensor(c.lru,      c.ref.lru);
        set_tensor(c.crf,      c.ref.crf);
        set_tensor(c.last_use, c.ref.last_use);
        set_tensor(c.clock,    c.ref.clock);
        if (share) {
            set_tensor(c.carry, c.ref.carry);
        }
        for (int b = 0; b < n_banks; b++) {
            set_tensor(c.banks[b], c.ref_banks[b]);
        }
    }

    // the graph is run again from the state that it left, also as a captured graph
    std::default_random_engine rng(n_expert + n_slots + n_ids);
    bool ok = true;
    int n_left = 0; // misses left to the host
    for (int run = 0; run < n_runs && ok; run++) {
        // distinct experts per token, the low experts are selected more often
        std::vector<std::vector<int32_t>> ids(n_rounds);
        for (int r = 0; r < n_rounds; r++) {
            for (int it = 0; it < n_tokens; it++) {
                std::vector<int32_t> token;
                while ((int) token.size() < n_used) {
                    const int32_t e = std::min(rng() % n_expert, rng() % n_expert);
                    if (std::find(token.begin(), token.end(), e) == token.end()) {
                        token.push_back(e);
                    }
                }
                ids[r].insert(ids[r].end(), token.begin(), token.end());
            }
            set_tensor(rounds[r].ids, ids[r]);
        }

        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        for (int r = 0; r < n_rounds && ok; r++) {
            const round & rd = rounds[r];
            cache & c = caches[rd.ic];
            const std::string at = "run " + std::to_string(run) + ", round " + std::to_string(r) + ": ";

            const std::vector<int32_t> slots = c.ref.assign(rd.il, ids[r], n_tokens, share, share_q, n_zero);
            if (share) {
                n_left += std::count_if(slots.begin() + 4*n_ids, slots.end(), [](int32_t e) { return e >= 0; });
            }
            for (int b = 0; b < n_banks; b++) {
                for (int i = 0; i < n_ids; i++) {
                    if (slots[n_ids + i] >= 0) {
                        const float * row = host_data + host_row(rd.ic, b, rd.il, slots[n_ids + i]);
                        std::copy(row, row + n_per_row, c.ref_banks[b].begin() + slots[i]*n_per_row);
                    }
                }
            }
            c.ref.book(rd.il);

            // every selected expert is cached after its round, but for the ones left to the host: their slots are never filled
            std::vector<float> rows(n_ids*n_per_row);
            for (int i = 0; i < n_ids; i++) {
                const float * row = slots[i] < n_slots ? host_data + host_row(rd.ic, r % n_banks, rd.il, ids[r][i]) :
                    c.ref_banks[r % n_banks].data() + slots[i]*n_per_row;
                std::copy(row, row + n_per_row, rows.begin() + i*n_per_row);
            }

            ok = ok && check(err, at + "slots", rd.slots, slots);
            ok = ok && check(err, at + "rows of the selected experts", rd.rows, rows);
        }

        for (int ic = 0; ic < n_caches && ok; ic++) {
            cache & c = caches[ic];
            const std::string at = "run " + std::to_string(run) + ", cache " + std::to_string(ic) + ": ";
            ok = ok && check(err, at + "map",      c.map,      c.ref.map);
            ok = ok && check(err, at + "lru",      c.lru,      c.ref.lru);
            ok = ok && check(err, at + "crf",      c.crf,      c.ref.crf);
            ok = ok && check(err, at + "crf read", c.crf_read, c.ref.crf);
            ok = ok && check(err, at + "last_use", c.last_use, c.ref.last_use);
            ok = ok && check(err, at + "clock",    c.clock,    c.ref.clock);
            if (share) {
                ok = ok && check(err, at + "carry", c.carry, c.ref.carry);
            }
            for (int b = 0; b < n_banks; b++) {
                ok = ok && check(err, at + "bank " + std::to_string(b), c.banks[b], c.ref_banks[b]);
            }
        }
    }

    if (ok && share && n_left == 0) {
        err = "no miss was left to the host";
        ok  = false;
    }

    return ok ? TEST_OK : TEST_FAIL;
}

// the CUDA backend has the staged ops: they must not be off without a word
static test_result staged_not_supported(ggml_backend_dev_t dev, std::string & err) {
    if (strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0) {
        err = "the staged lookups are off on a CUDA device";
        return TEST_FAIL;
    }
    return TEST_NOT_SUPPORTED;
}

// a graph of lookups with experts in pageable memory: ggml_internal_cache_assign asks the thread of a llama_moe_stage for the missing experts,
// ggml_internal_cache_fill_staged waits for them, then the rows of the selected experts are read. The layers are used in turn
struct staged_graph {
    static constexpr int n_class = 8;
    static constexpr int n_decay = 16;

    // the rows of the banks have different sizes, the first one is not a multiple of 16 bytes, the second one is large
    static constexpr int64_t ne_banks[3][2] = { { 3, 5 }, { 128, 60 }, { 16, 3 } };

    static size_t row_nelements(int b) {
        return ne_banks[b][0]*ne_banks[b][1];
    }

    struct round {
        int il;
        ggml_tensor * ids;
        ggml_tensor * slots;
        ggml_tensor * fill;
        std::vector<ggml_tensor *> rows;
    };

    int n_expert;
    int n_layer;
    int n_slots;
    int n_ids;
    int n_banks;

    cache_ref ref;
    std::vector<std::vector<float>> experts; // [n_layer*n_banks] in pageable memory
    std::vector<std::vector<float>> ref_banks;

    ggml_context_ptr ctx_ptr = make_context(256);
    ggml_cgraph    * gf      = nullptr;
    ggml_tensor    * map      = nullptr;
    ggml_tensor    * lru      = nullptr;
    ggml_tensor    * crf      = nullptr;
    ggml_tensor    * last_use = nullptr;
    ggml_tensor    * clock    = nullptr;
    std::vector<ggml_tensor *> banks;
    std::vector<round> rounds;

    host_memory host;
    ggml_backend_buffer_ptr buf;
    std::unique_ptr<llama_moe_stage> stage;

    staged_graph(int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks) :
            n_expert(n_expert), n_layer(n_layer), n_slots(n_slots), n_ids(n_used*n_tokens), n_banks(n_banks),
            ref(n_expert, n_layer, n_slots, n_class, n_decay, std::min(n_used*n_tokens, n_expert)) {}

    // false if the device does not support the ops, or the memory
    bool init(ggml_backend_t backend, ggml_backend_dev_t dev, int n_used, int n_rounds) {
        ggml_context * ctx = ctx_ptr.get();
        const int n_log = std::min(n_ids, n_expert);

        map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ref.lru.size());
        crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        ggml_tensor * decay = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_decay + n_class);

        // pageable memory of the host with the experts of each layer and bank
        std::vector<llama_moe_stage::layer> layers(n_layer);
        experts.resize(n_layer*n_banks);
        size_t stride = 0;
        for (int b = 0; b < n_banks; b++) {
            const size_t n_row = row_nelements(b);
            banks.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne_banks[b][0], ne_banks[b][1], n_slots));
            ref_banks.emplace_back(n_row*n_slots, -1.0f);
            for (int il = 0; il < n_layer; il++) {
                std::vector<float> & w = experts[il*n_banks + b];
                w.resize(n_row*n_expert);
                for (size_t i = 0; i < w.size(); i++) {
                    w[i] = (float) (i + 1000*il) + 0.25f*b;
                }
                layers[il].banks.push_back({ (const uint8_t *) w.data(), n_row*sizeof(float), stride });
                layers[il].n_expert = n_expert;
            }
            stride += llama_moe_stage::row_part(n_row*sizeof(float));
        }

        const auto set_param_address = [](ggml_tensor * op, int i, const void * ptr) {
            const int64_t addr = (intptr_t) ptr;
            memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + i], &addr, sizeof(addr));
        };

        gf = ggml_new_graph(ctx);
        ggml_tensor * lru_last = lru;
        for (int r = 0; r < n_rounds; r++) {
            round rd;
            rd.il  = r % n_layer;
            rd.ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_ids/n_used);

            ggml_tensor * args[] = { rd.ids, map, lru_last, crf, last_use, clock, decay };
            rd.slots = ggml_custom_4d(ctx, GGML_TYPE_I32, n_ids, 5, 1, 1, args, 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 0] = rd.il;
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_slots;
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
            set_param_address(rd.slots, 5, nullptr);

            rd.fill = ggml_custom_inplace(ctx, rd.slots, banks.data(), n_banks, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill_staged"));
            set_param_address(rd.fill, 0, nullptr);
            rd.fill->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) stride;
            set_param_address(rd.fill, 5, nullptr);
            ggml_build_forward_expand(gf, rd.fill);

            ggml_tensor * book_args[] = { rd.slots, crf, last_use, clock, decay };
            lru_last = ggml_custom_inplace(ctx, lru_last, book_args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
            lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 0] = rd.il;
            lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_slots;
            lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
            ggml_build_forward_expand(gf, lru_last);

            for (int b = 0; b < n_banks; b++) {
                rd.rows.push_back(ggml_get_rows(ctx, ggml_reshape_2d(ctx, banks[b], row_nelements(b), n_slots), ggml_view_1d(ctx, rd.fill, n_ids, 0)));
                ggml_build_forward_expand(gf, rd.rows.back());
            }
            rounds.push_back(rd);
        }

        if (!supported(backend, gf)) {
            return false;
        }

        uint8_t * base = host.alloc(dev, llama_moe_stage::buffer_size(stride, n_log));
        stage = std::make_unique<llama_moe_stage>(base, stride, n_log, layers);
        for (round & rd : rounds) {
            set_param_address(rd.slots, 5, stage->get_stage());
            set_param_address(rd.fill,  0, stage->get_rows());
            set_param_address(rd.fill,  5, stage->get_stage());
        }
        // false if the device cannot read and write the memory
        if (!supported(backend, gf)) {
            return false;
        }

        buf.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
        GGML_ASSERT(buf);

        set_tensor(decay,    ref.decay);
        set_tensor(map,      ref.map);
        set_tensor(lru,      ref.lru);
        set_tensor(crf,      ref.crf);
        set_tensor(last_use, ref.last_use);
        set_tensor(clock,    ref.clock);
        for (int b = 0; b < n_banks; b++) {
            set_tensor(banks[b], ref_banks[b]);
        }
        return true;
    }
};

// the state, the slots and the rows of staged_graph against the reference
// each layer is looked up twice per graph and with the same experts both times: with few slots, the experts of a layer are evicted by
// the others and copied again within the graph
static test_result test_staged(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks) {
    const int n_rounds = 2*n_layer;
    const int n_runs   = 6;
    const int n_ids    = n_used*n_tokens;

    staged_graph g(n_expert, n_layer, n_slots, n_used, n_tokens, n_banks);
    if (!g.init(backend, dev, n_used, n_rounds)) {
        return staged_not_supported(dev, err);
    }
    cache_ref       & ref   = g.ref;
    llama_moe_stage & stage = *g.stage;

    // run again also as a captured graph. Runs 3 and 4 select the experts of run 2: with enough slots nothing is copied, and the thread is
    // asleep before run 4
    std::default_random_engine rng(n_expert + n_slots + n_ids);
    std::vector<std::vector<int32_t>> ids(n_layer);
    int32_t n_ticket  = 0;
    int64_t n_staged  = 0;
    int     n_none    = 0; // lookups without a copy
    int     n_again   = 0; // experts copied twice in a graph
    bool ok = true;
    for (int run = 0; run < n_runs && ok; run++) {
        for (int il = 0; il < n_layer && run != 3 && run != 4; il++) {
            ids[il].clear();
            for (int it = 0; it < n_tokens; it++) {
                std::vector<int32_t> token;
                while ((int) token.size() < n_used) {
                    const int32_t e = std::min(rng() % n_expert, rng() % n_expert);
                    if (std::find(token.begin(), token.end(), e) == token.end()) {
                        token.push_back(e);
                    }
                }
                ids[il].insert(ids[il].end(), token.begin(), token.end());
            }
        }
        for (const auto & rd : g.rounds) {
            set_tensor(rd.ids, ids[rd.il]);
        }
        if (run == 4) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }

        // the thread is slower than the device in the odd runs, by up to 40 ms per lookup
        stage.set_delay_us(run % 2 == 1 ? 200 : 0);

        stage.begin();
        GGML_ASSERT(ggml_backend_graph_compute(backend, g.gf) == GGML_STATUS_SUCCESS);
        stage.end();
        if (stage.failed()) {
            err = "run " + std::to_string(run) + ": the experts did not get to the device in time";
            return TEST_FAIL;
        }

        std::vector<uint8_t> copied(n_layer*n_expert, 0);
        for (int r = 0; r < n_rounds && ok; r++) {
            const auto & rd = g.rounds[r];
            const std::string at = "run " + std::to_string(run) + ", round " + std::to_string(r) + ": ";

            std::vector<int32_t> slots = ref.assign(rd.il, ids[rd.il], n_tokens);
            int n_copy = 0;
            for (int i = 0; i < n_ids; i++) {
                const int32_t e = slots[n_ids + i];
                if (e < 0) {
                    continue;
                }
                n_copy++;
                n_again += copied[rd.il*n_expert + e]++;
                for (int b = 0; b < n_banks; b++) {
                    const size_t  n_row = staged_graph::row_nelements(b);
                    const float * row   = g.experts[rd.il*n_banks + b].data() + e*n_row;
                    std::copy(row, row + n_row, g.ref_banks[b].begin() + slots[i]*n_row);
                }
            }
            n_none   += n_copy == 0;
            n_staged += n_copy;
            slots.resize(5*n_ids, 0);
            slots[4*n_ids] = n_copy > 0 ? ++n_ticket : 0;
            ref.book(rd.il);

            ok = ok && check(err, at + "slots", rd.slots, slots);
            for (int b = 0; b < n_banks; b++) {
                const size_t n_row = staged_graph::row_nelements(b);
                std::vector<float> rows;
                for (int32_t e : ids[rd.il]) {
                    const float * row = g.experts[rd.il*n_banks + b].data() + e*n_row;
                    rows.insert(rows.end(), row, row + n_row);
                }
                ok = ok && check(err, at + "rows of the selected experts in bank " + std::to_string(b), rd.rows[b], rows);
            }
        }

        const std::string at = "run " + std::to_string(run) + ": ";
        ok = ok && check(err, at + "map",      g.map,      ref.map);
        ok = ok && check(err, at + "lru",      g.lru,      ref.lru);
        ok = ok && check(err, at + "crf",      g.crf,      ref.crf);
        ok = ok && check(err, at + "last_use", g.last_use, ref.last_use);
        ok = ok && check(err, at + "clock",    g.clock,    ref.clock);
        for (int b = 0; b < n_banks; b++) {
            ok = ok && check(err, at + "bank " + std::to_string(b), g.banks[b], g.ref_banks[b]);
        }
    }
    if (!ok) {
        return TEST_FAIL;
    }
    if ((int64_t) stage.get_stats().n_experts != n_staged) {
        err = "the thread copied " + std::to_string(stage.get_stats().n_experts) + " experts instead of " + std::to_string(n_staged);
        return TEST_FAIL;
    }
    // the cases are chosen to have one of the two
    if (n_none == 0 && n_again == 0) {
        err = "no lookup without a copy and no expert copied twice in a graph";
        return TEST_FAIL;
    }
    return TEST_OK;
}

// the copies of a graph take long: they share GGML_CACHE_STAGE_BUDGET_US, whatever the number of pieces, lookups and kernels
// n_miss experts of each of n_layer layers are copied, 3 pieces each, and each piece takes delay_ms
static test_result test_staged_slow(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, int n_layer, int n_miss, int delay_ms) {
    const int n_banks   = 3;
    const int n_expert  = 4*n_miss;
    const int budget_ms = GGML_CACHE_STAGE_BUDGET_US/1000;
    const int total_ms  = n_layer*n_miss*n_banks*delay_ms;

    staged_graph g(n_expert, n_layer, n_layer*n_miss, n_miss, 1, n_banks);
    if (!g.init(backend, dev, n_miss, n_layer)) {
        return staged_not_supported(dev, err);
    }

    // the slow run is the third one, a replay of a captured graph. Every run selects other experts
    for (int run = 0; run < 3; run++) {
        std::vector<int32_t> ids(n_miss);
        for (int i = 0; i < n_miss; i++) {
            ids[i] = run*n_miss + i;
        }
        for (const auto & rd : g.rounds) {
            set_tensor(rd.ids, ids);
        }
        g.stage->set_delay_us(run == 2 ? delay_ms*1000 : 0);
        g.stage->begin();
        const auto t0 = std::chrono::steady_clock::now();
        GGML_ASSERT(ggml_backend_graph_compute(backend, g.gf) == GGML_STATUS_SUCCESS);
        const int t_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        g.stage->end();

        const bool gives_up = run == 2 && total_ms > budget_ms;
        if (run == 2) {
            printf("  staged, slow: %d lookups of %d experts, %d ms per piece, %d ms in total: the graph took %d ms, %s\n",
                n_layer, n_miss, delay_ms, total_ms, t_ms, g.stage->failed() ? "the device gave up" : "served");
        }
        if (g.stage->failed() != gives_up) {
            err = "run " + std::to_string(run) + (gives_up ? ": the device did not give up" : ": the device gave up");
            return TEST_FAIL;
        }
        // Windows resets the device after 2 s
        if (t_ms > budget_ms + 400 || (gives_up && t_ms < budget_ms/2)) {
            err = "the graph took " + std::to_string(t_ms) + " ms, the budget is " + std::to_string(budget_ms) + " ms";
            return TEST_FAIL;
        }
        if (gives_up) {
            break;
        }
        for (const auto & rd : g.rounds) {
            for (int b = 0; b < n_banks; b++) {
                const size_t n_row = staged_graph::row_nelements(b);
                const float * first = g.experts[rd.il*n_banks + b].data() + ids[0]*n_row;
                if (!check(err, "run " + std::to_string(run) + ": rows of layer " + std::to_string(rd.il), rd.rows[b], std::vector<float>(first, first + n_miss*n_row))) {
                    return TEST_FAIL;
                }
            }
        }
        const int64_t busy_ms = g.stage->take_busy_us()/1000;
        if (run == 2 && busy_ms < total_ms) {
            err = "the thread reports " + std::to_string(busy_ms) + " ms";
            return TEST_FAIL;
        }
    }
    return TEST_OK;
}

// the thread of a llama_moe_stage, with this thread in the place of the device
static test_result test_stage_thread(std::string & err) {
    const int     n_layer  = 3;
    const int     n_expert = 40;
    const int     n_rows   = 16;
    const size_t  sizes[]  = { 100, 70000, 4096 };

    std::vector<std::vector<uint8_t>>   data;
    std::vector<llama_moe_stage::layer> layers(n_layer + 1); // the last one has no experts
    size_t stride = 0;
    std::default_random_engine rng(7);
    for (size_t size : sizes) {
        for (int il = 0; il < n_layer; il++) {
            std::vector<uint8_t> & w = data.emplace_back(size*n_expert);
            for (uint8_t & x : w) {
                x = (uint8_t) rng();
            }
            layers[il].banks.push_back({ w.data(), size, stride });
            layers[il].n_expert = n_expert;
        }
        stride += llama_moe_stage::row_part(size);
    }

    std::vector<uint8_t> mem(llama_moe_stage::buffer_size(stride, n_rows) + 64);
    void * base = (void *) GGML_PAD((uintptr_t) mem.data(), 64);

    // as cache_stage_request and cache_stage_wait do
    const auto request = [&](ggml_cache_stage * st, int il, const std::vector<int32_t> & experts) {
        const uint32_t t = st->ticket + 1;
        std::copy(experts.begin(), experts.end(), st->experts);
        st->layer  = il;
        st->n_rows = (int32_t) experts.size();
        ((std::atomic<uint32_t> *) &st->ticket)->store(t);
        return t;
    };
    const auto n_done = [&](const ggml_cache_stage * st, uint32_t t) {
        const uint64_t done = ((const std::atomic<uint64_t> *) &st->done)->load();
        return (uint32_t) (done >> 32) == t ? (uint32_t) done : 0;
    };
    const auto check_piece = [&](const uint8_t * rows, int il, int32_t e, int k, int b) {
        const auto & bank = layers[il].banks[b];
        return memcmp(rows + k*stride + bank.offs, bank.data + e*bank.size, bank.size) == 0;
    };
    const auto pick = [&](int n) {
        std::vector<int32_t> res(n);
        for (int32_t & e : res) {
            e = (int32_t) (rng() % n_expert);
        }
        return res;
    };

    {
        llama_moe_stage stage(base, stride, n_rows, layers);
        ggml_cache_stage * st = stage.get_stage();
        for (int i = 0; i < 300; i++) {
            const int  il      = rng() % n_layer;
            const auto experts = pick(1 + rng() % n_rows);

            // awake, after a short pause, asleep, and with the polls far apart
            if (i % 100 == 99) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            stage.begin();
            if (i == 150) {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
            const uint32_t t = request(st, il, experts);
            // each piece is there when it is announced, before the others are
            for (uint32_t n = 0; n < experts.size()*std::size(sizes); n++) {
                const auto t0 = std::chrono::steady_clock::now();
                while (n_done(st, t) <= n) {
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) {
                        err = "request " + std::to_string(i) + " is not served";
                        return TEST_FAIL;
                    }
                }
                const int k = n / std::size(sizes);
                if (!check_piece(stage.get_rows(), il, experts[k], k, n % std::size(sizes))) {
                    err = "request " + std::to_string(i) + ": wrong data in piece " + std::to_string(n);
                    return TEST_FAIL;
                }
            }
            stage.end();
        }
        if (stage.failed()) {
            err = "failed without a failure";
            return TEST_FAIL;
        }
        st->failed = 5;
        if (!stage.failed()) {
            err = "the failure of the device is not seen";
            return TEST_FAIL;
        }
    }

    // the device gives up during a request: the thread leaves it
    {
        const auto t0 = std::chrono::steady_clock::now();
        {
            llama_moe_stage stage(base, stride, n_rows, layers);
            stage.set_delay_us(10*1000*1000);
            stage.begin();
            request(stage.get_stage(), 0, pick(n_rows));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            ((std::atomic<uint32_t> *) &stage.get_stage()->failed)->store(1);
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
            err = "the thread did not leave the request that failed";
            return TEST_FAIL;
        }
    }

    // stopped with an open request, which is served before the thread ends, and stopped in its sleep
    for (int i = 0; i < 50; i++) {
        const auto experts = pick(n_rows);
        uint32_t t = 0;
        {
            llama_moe_stage stage(base, stride, n_rows, layers);
            stage.begin();
            if (i % 5 == 4) {
                stage.end();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } else {
                t = request(stage.get_stage(), i % n_layer, experts);
            }
        }
        const ggml_cache_stage * st = (const ggml_cache_stage *) base;
        if (t != 0 && n_done(st, t) != experts.size()*std::size(sizes)) {
            err = "a request was open when the thread ended";
            return TEST_FAIL;
        }
        for (size_t k = 0; t != 0 && k < experts.size(); k++) {
            for (size_t b = 0; b < std::size(sizes); b++) {
                if (!check_piece((const uint8_t *) base + GGML_CACHE_STAGE_ROWS_OFFSET, i % n_layer, experts[k], (int) k, (int) b)) {
                    err = "wrong data in the last request";
                    return TEST_FAIL;
                }
            }
        }
    }
    return TEST_OK;
}

// a call of test_host: the function gets the arguments in the host memory and leaves rows after them
struct host_call {
    uint8_t * host    = nullptr;
    size_t    off_res = 0;
    int       n_rows  = 0;
    int       n_a     = 0;
    int       n_b     = 0;
    int       n_res   = 0;

    int     n_calls = 0;
    int32_t count   = -1;
    std::vector<int32_t> cond;
    std::vector<int32_t> a;
    std::vector<float>   b;
    std::vector<float>   res;
};

static size_t pad64(size_t n) {
    return (n + 63)/64*64;
}

static void host_fn(void * user) {
    host_call & hc = *(host_call *) user;
    hc.n_calls++;
    memcpy(&hc.count, hc.host, sizeof(hc.count));
    if (hc.count == 0) {
        return;
    }
    const int32_t * cond = (const int32_t *) (hc.host + 64);
    const int32_t * a    = (const int32_t *) (hc.host + 64 + pad64(hc.n_rows*sizeof(int32_t)));
    const float   * b    = (const float *)   (hc.host + 64 + pad64(hc.n_rows*sizeof(int32_t)) + pad64(hc.n_a*sizeof(int32_t)));
    hc.cond.assign(cond, cond + hc.n_rows);
    hc.a.assign(a, a + hc.n_a);
    hc.b.assign(b, b + hc.n_b);

    hc.res.resize(hc.n_res);
    for (int i = 0; i < hc.n_res; i++) {
        hc.res[i] = 2.0f*b[(7*i) % hc.n_b] + (float) a[i % hc.n_a];
    }
    memcpy(hc.host + hc.off_res, hc.res.data(), hc.n_res*sizeof(float));
}

// ggml_internal_host_call and ggml_internal_host_add, for several rounds on the same host memory:
// the function gets a condition and two more arguments and leaves rows, which are added to x after other nodes
// n_per_row, n_rows: of x; use_rows: the add takes the rows where the condition is not negative, else all of them;
// every third round has a condition without such an element: nothing is added
static test_result test_host(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, int n_per_row, int n_rows, bool use_rows) {
    const int n_rounds = 6;
    const int n_runs   = 3;
    const int n_a      = 5;
    const int n_b      = 37;

    ggml_context_ptr ctx_ptr = make_context(128);
    ggml_context *   ctx     = ctx_ptr.get();

    const size_t off_res = 64 + pad64(n_rows*sizeof(int32_t)) + pad64(n_a*sizeof(int32_t)) + pad64(n_b*sizeof(float));
    const size_t size    = off_res + pad64((size_t) n_per_row*n_rows*sizeof(float));

    struct round {
        ggml_tensor * cond;
        ggml_tensor * a;
        ggml_tensor * b;
        ggml_tensor * x;
        ggml_tensor * call;
        ggml_tensor * add;
        ggml_tensor * other;
    };
    std::vector<round>     rounds(n_rounds);
    std::vector<host_call> calls(n_rounds);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int r = 0; r < n_rounds; r++) {
        round & rd = rounds[r];
        rd.cond = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
        rd.a    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_a);
        rd.b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_b);
        rd.x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, n_rows);

        ggml_tensor * args[] = { rd.cond, rd.a, rd.b };
        rd.call = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        ggml_build_forward_expand(gf, rd.call);

        // nodes that run next to the function
        rd.other = ggml_scale(ctx, rd.b, 3.0f);
        ggml_build_forward_expand(gf, rd.other);

        ggml_tensor * add_args[] = { rd.call, rd.cond };
        rd.add = ggml_custom_inplace(ctx, ggml_scale(ctx, rd.x, 1.0f), add_args, use_rows ? 2 : 1, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        ggml_build_forward_expand(gf, rd.add);
    }

    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    host_memory host;
    uint8_t * host_data = host.alloc(dev, size);
    memset(host_data, 0, size);

    // false if the device cannot read and write the memory
    for (int r = 0; r < n_rounds; r++) {
        calls[r].host    = host_data;
        calls[r].off_res = off_res;
        calls[r].n_rows  = n_rows;
        calls[r].n_a     = n_a;
        calls[r].n_b     = n_b;
        calls[r].n_res   = n_per_row*n_rows;
        set_address(rounds[r].call, 0, host_data);
        set_address(rounds[r].call, 1, (const void *) host_fn);
        set_address(rounds[r].call, 2, &calls[r]);
        set_address(rounds[r].add,  0, host_data + off_res);
    }
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    // the graph is run again, also as a captured graph
    std::default_random_engine rng(n_per_row + n_rows);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;
    for (int run = 0; run < n_runs && ok; run++) {
        std::vector<std::vector<int32_t>> cond(n_rounds, std::vector<int32_t>(n_rows));
        std::vector<std::vector<int32_t>> a(n_rounds, std::vector<int32_t>(n_a));
        std::vector<std::vector<float>>   b(n_rounds, std::vector<float>(n_b));
        std::vector<std::vector<float>>   x(n_rounds, std::vector<float>(n_per_row*n_rows));
        for (int r = 0; r < n_rounds; r++) {
            for (int32_t & v : cond[r]) {
                v = r % 3 == 2 || rng() % 3 == 0 ? -1 : (int32_t) (rng() % 100);
            }
            for (int32_t & v : a[r]) {
                v = (int32_t) (rng() % 1000);
            }
            for (float & v : b[r]) {
                v = dist(rng);
            }
            for (float & v : x[r]) {
                v = dist(rng);
            }
            set_tensor(rounds[r].cond, cond[r]);
            set_tensor(rounds[r].a,    a[r]);
            set_tensor(rounds[r].b,    b[r]);
            set_tensor(rounds[r].x,    x[r]);
            calls[r].n_calls = 0;
            calls[r].count   = -1;
        }

        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        for (int r = 0; r < n_rounds && ok; r++) {
            const host_call & hc = calls[r];
            const std::string at = "run " + std::to_string(run) + ", round " + std::to_string(r) + ": ";

            const int32_t count = (int32_t) std::count_if(cond[r].begin(), cond[r].end(), [](int32_t v) { return v >= 0; });
            if (hc.n_calls != 1 || hc.count != count) {
                err = at + "the function was called " + std::to_string(hc.n_calls) + " times, with the count " + std::to_string(hc.count) + " instead of " + std::to_string(count);
                return TEST_FAIL;
            }
            if (count > 0 && (hc.cond != cond[r] || hc.a != a[r] || hc.b != b[r])) {
                err = at + "the function got other arguments";
                return TEST_FAIL;
            }

            std::vector<float> sum = x[r];
            for (int k = 0; k < n_rows && count > 0; k++) {
                if (use_rows && cond[r][k] < 0) {
                    continue;
                }
                for (int i = 0; i < n_per_row; i++) {
                    sum[k*n_per_row + i] += hc.res[k*n_per_row + i];
                }
            }
            std::vector<float> other(n_b);
            for (int i = 0; i < n_b; i++) {
                other[i] = b[r][i]*3.0f;
            }
            ok = ok && check(err, at + "count", rounds[r].call,  std::vector<int32_t>{ count });
            ok = ok && check(err, at + "sum",   rounds[r].add,   sum);
            ok = ok && check(err, at + "other", rounds[r].other, other);
        }
    }

    return ok ? TEST_OK : TEST_FAIL;
}

static void set_borrow_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    // keep the router's top-k the same across backends
    const bool bias = strstr(t->name, "exp_probs_b") != nullptr;
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = bias ? 2.0f*i : dist(gen);
    }
    set_tensor(t, data);
}

// the router is not biased to the same experts for all the tokens
static void set_staged_tensor(ggml_tensor * t, void * user_data) {
    if (t->type == GGML_TYPE_F16) {
        // see mtp_f16 of staged_context
        set_tensor(t, std::vector<ggml_fp16_t>(ggml_nelements(t), ggml_fp32_to_fp16(0.01f)));
    } else if (strstr(t->name, "exp_probs_b") != nullptr) {
        set_tensor(t, std::vector<float>(ggml_nelements(t), 0.0f));
    } else {
        set_borrow_tensor(t, user_data);
    }
}

static gguf_context_ptr borrow_model_meta() {
    // four main MoE layers and one MTP layer
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                       "deepseek2");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                       "none");
    gguf_set_val_u32(meta.get(), "deepseek2.vocab_size",                       128);
    gguf_set_val_u32(meta.get(), "deepseek2.context_length",                   256);
    gguf_set_val_u32(meta.get(), "deepseek2.embedding_length",                 128);
    gguf_set_val_u32(meta.get(), "deepseek2.feed_forward_length",              192);
    gguf_set_val_u32(meta.get(), "deepseek2.block_count",                      6);
    gguf_set_val_u32(meta.get(), "deepseek2.nextn_predict_layers",             1);
    gguf_set_val_u32(meta.get(), "deepseek2.leading_dense_block_count",        1);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.head_count",             1);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.q_lora_rank",            512);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.kv_lora_rank",           512);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.key_length",             576);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.value_length",           512);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.key_length_mla",         192);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.value_length_mla",       128);
    gguf_set_val_f32(meta.get(), "deepseek2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "deepseek2.rope.dimension_count",             64);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_feed_forward_length",       192);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_count",                     64);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_used_count",                2);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_shared_count",              1);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_gating_func",               2);
    return meta;
}

static test_result test_borrow(ggml_backend_dev_t dev, std::string & err) {
    gguf_context_ptr meta = borrow_model_meta();
    ggml_backend_dev_t cpu[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices  = cpu;
    mp.load_mtp = true;
    llama_model_ptr model_cpu(llama_model_init_from_user(meta.get(), set_borrow_tensor, nullptr, mp));

    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_borrow_tensor, nullptr, mp));
    if (!model_cpu || !model) {
        err = "failed to create model";
        return TEST_FAIL;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.n_ctx           = 256;
    cp.n_ubatch        = 64;
    llama_context_ptr ctx_cpu(llama_init_from_model(model_cpu.get(), cp));

    // the layer that stays in the regular cache has 20 slots, enough for ubatches of 9 tokens
    cp.moe_cache_size = 6144*1024;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx_cpu || !ctx) {
        err = "failed to create context";
        return TEST_FAIL;
    }

    // every ubatch copies the host experts (GGML_OP_OFFLOAD_MIN_BATCH=1), so no ubatch keeps the banks
    const uint32_t n_small = llama_test_get_moe_cache_borrow_info(ctx.get(), dev).n_tokens;
    if (n_small == 0) {
        return TEST_NOT_SUPPORTED;
    }

    // an MTP context with its own cache never runs the main layers
    {
        llama_context_params cp_mtp = cp;
        cp_mtp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context_ptr mtp(llama_init_from_model(model.get(), cp_mtp));
        if (!mtp) {
            err = "failed to create MTP context";
            return TEST_FAIL;
        }
        if (llama_test_get_moe_cache_borrow_info(mtp.get(), dev).n_layers != 0) {
            err = "MTP context borrowed main layers";
            return TEST_FAIL;
        }
    }

    llama_context_params cp_draft = cp;
    cp_draft.moe_cache_size = 0;
    cp_draft.ctx_other      = ctx.get();
    llama_context_ptr draft(llama_init_from_model(model.get(), cp_draft));
    if (!draft) {
        err = "failed to create draft context";
        return TEST_FAIL;
    }

    // 70 splits into 64 + 6, 33 overwrites the banks even when 32 tokens fit
    // the shift before the 9 runs a graph without the banks after lookups within the graph, then the 9 fills the banks and looks up the cache on the host
    const uint32_t chunks[] = { 70, 1, 1, 1, 8, 33, 8, 1, 9, 1 };
    const size_t i_shift = std::size(chunks) - 2;
    const int shift = 3;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    int pos    = 0;
    int n_fill = 0;
    bool kept = false;
    for (size_t c = 0; c < std::size(chunks); ++c) {
        const uint32_t n = chunks[c];
        if (c == i_shift) {
            llama_memory_seq_add(llama_get_memory(ctx_cpu.get()), 0, 0, -1, shift);
            llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 0, -1, shift);
            kept = false;
        }

        // run a draft step between two small target steps that use the same experts
        if (c == 2 && !common_replay_last_token(draft.get(), 90, 0)) {
            err = "failed to decode draft";
            return TEST_FAIL;
        }
        for (llama_context * cur : { ctx_cpu.get(), ctx.get() }) {
            common_batch batch(cur);
            for (uint32_t i = 0; i < n; ++i) {
                const int idx = pos + i;
                batch.add(idx % n_vocab, idx + (c >= i_shift ? shift : 0), 0, true);
            }
            if (llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                err = "failed to decode at position " + std::to_string(pos);
                return TEST_FAIL;
            }
        }
        for (uint32_t i = 0; i < n; i += cp.n_ubatch) {
            const bool small = std::min(cp.n_ubatch, n - i) <= n_small;
            n_fill += small && !kept;
            kept = small;
        }
        const auto info = llama_test_get_moe_cache_borrow_info(ctx.get(), dev);
        if (info.n_layers == 0 || info.n_fill != n_fill) {
            err = "at position " + std::to_string(pos) + ": borrowed " + std::to_string(info.n_layers) + " layers, expected " +
                std::to_string(n_fill) + " fills, got " + std::to_string(info.n_fill);
            return TEST_FAIL;
        }

        double error = 0.0;
        double norm  = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const float * out = llama_get_logits_ith(ctx.get(), i);
            const float * r = llama_get_logits_ith(ctx_cpu.get(), i);
            if (!out || !r) {
                err = "missing logits at position " + std::to_string(pos + i);
                return TEST_FAIL;
            }
            for (int j = 0; j < n_vocab; ++j) {
                error += (out[j] - r[j])*(out[j] - r[j]);
                norm  += r[j]*r[j];
            }
        }
        if (!(error/norm <= 1e-4)) {
            err = "logits at position " + std::to_string(pos) + ": NMSE " + std::to_string(error/norm);
            return TEST_FAIL;
        }
        pos += n;
    }
    return TEST_OK;
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value); // an empty value removes it
#else
    if (*value != '\0') {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// a LoRA of all the expert tensors of borrow_model_meta
static bool write_expert_lora(const char * path) {
    const int64_t n_embd = 128, n_ff = 192, n_expert = 64, n_rank = 4;
    ggml_init_params params = { 32*ggml_tensor_overhead() + 32*1024*1024, nullptr, /* no_alloc */ false };
    ggml_context_ptr ctx(ggml_init(params));
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.type",         "adapter");
    gguf_set_val_str(gguf.get(), "general.architecture", "deepseek2");
    gguf_set_val_str(gguf.get(), "adapter.type",         "lora");
    gguf_set_val_f32(gguf.get(), "adapter.lora.alpha",   4.0f);
    std::default_random_engine rng(3);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    for (int il = 1; il < 5; il++) {
        // the gate and up projections are one tensor in a model without a file
        for (const char * name : { "ffn_gate_up_exps", "ffn_down_exps" }) {
            const bool down = strcmp(name, "ffn_down_exps") == 0;
            const std::string base = "blk." + std::to_string(il) + "." + name + ".weight";
            ggml_tensor * a = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, down ? n_ff : n_embd, n_rank, n_expert);
            ggml_tensor * b = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_rank, down ? n_embd : 2*n_ff, n_expert);
            ggml_set_name(a, (base + ".lora_a").c_str());
            ggml_set_name(b, (base + ".lora_b").c_str());
            for (ggml_tensor * t : { a, b }) {
                for (int64_t i = 0; i < ggml_nelements(t); i++) {
                    ((float *) t->data)[i] = dist(rng);
                }
                gguf_add_tensor(gguf.get(), t);
            }
        }
    }
    return gguf_write_to_file(gguf.get(), path, false);
}

// decode n tokens from position pos on and add their logits to logits
static bool decode_staged(llama_context * ctx, int pos, uint32_t n, std::vector<std::vector<float>> & logits) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    common_batch batch(ctx);
    for (uint32_t i = 0; i < n; ++i) {
        const int idx = pos + (int) i;
        batch.add((7*idx*idx + 3) % n_vocab, idx, 0, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const float * out = llama_get_logits_ith(ctx, i);
        logits.emplace_back(out, out + n_vocab);
    }
    return true;
}

static bool same_logits(const std::vector<std::vector<float>> & ref, const std::vector<std::vector<float>> & res, std::string & err) {
    GGML_ASSERT(ref.size() == res.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        for (size_t j = 0; j < ref[i].size(); ++j) {
            if (memcmp(&ref[i][j], &res[i][j], sizeof(float)) != 0) {
                err = "logit " + std::to_string(j) + " at position " + std::to_string(i) + " is " + std::to_string(res[i][j]) + " instead of " + std::to_string(ref[i][j]);
                return false;
            }
        }
    }
    return true;
}

// a model with its experts in pageable memory: the lookups within the graph give the same bits as the lookups of the host
// LLAMA_MOE_CACHE_CHECK compares the state of the cache and the cached experts with those of the host after each ubatch
static test_result test_staged_model(ggml_backend_dev_t dev, std::string & err, bool lora) {
    gguf_context_ptr meta = borrow_model_meta();
    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    mp.no_host               = true;
    mp.load_mtp              = true;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_staged_tensor, nullptr, mp));
    if (!model) {
        err = "failed to create model";
        return TEST_FAIL;
    }

    llama_adapter_lora * adapter = nullptr;
    if (lora) {
        const char * path = "test-moe-cache-ops-lora.gguf";
        if (write_expert_lora(path)) {
            adapter = llama_adapter_lora_init(model.get(), path); // freed with the model
        }
        std::remove(path);
        if (adapter == nullptr) {
            err = "failed to create the LoRA";
            return TEST_FAIL;
        }
    }

    // some ubatches are too large for the lookup within the graph, so the state of the cache moves between the device and the host
    const uint32_t chunks[] = { 1, 1, 1, 8, 1, 3, 9, 1, 1, 40, 1, 5, 1, 1, 1, 1 };

    // few slots, so that the layers evict the experts of each other, and all the experts
    for (const size_t cache_size : { (size_t) 6144*1024, (size_t) 32*1024*1024 }) {
        std::vector<std::vector<float>> logits[2];
        for (const int staged : { 0, 1 }) {
            llama_context_params cp = llama_context_default_params();
            cp.n_threads       = 4;
            cp.n_threads_batch = 4;
            cp.n_ctx           = 256;
            cp.n_ubatch        = 64;
            cp.moe_cache_size  = cache_size;
            set_env("LLAMA_MOE_CACHE_IN_GRAPH", staged ? "" : "0");
            set_env("LLAMA_MOE_CACHE_CHECK",    staged ? "2" : "");
            set_env("LLAMA_MOE_CACHE_WARMUP",   lora ? "0" : ""); // start with an empty cache
            set_env("LLAMA_MOE_CACHE_STAGED",   staged ? "2" : ""); // from the first graph on
            llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
            for (const char * name : { "LLAMA_MOE_CACHE_IN_GRAPH", "LLAMA_MOE_CACHE_CHECK", "LLAMA_MOE_CACHE_WARMUP", "LLAMA_MOE_CACHE_STAGED" }) {
                set_env(name, "");
            }
            if (!ctx) {
                err = "failed to create context";
                return TEST_FAIL;
            }
            if (adapter != nullptr) {
                float scale = 1.0f;
                llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale);
            }
            int pos = 0;
            for (const uint32_t n : chunks) {
                if (!decode_staged(ctx.get(), pos, n, logits[staged])) {
                    err = "failed to decode at position " + std::to_string(pos);
                    return TEST_FAIL;
                }
                pos += n;
            }
            const int64_t n_staged = llama_test_get_moe_cache_borrow_info(ctx.get(), dev).n_staged;
            if (staged && n_staged == 0) {
                return staged_not_supported(dev, err);
            }
            if (!staged && n_staged != 0) {
                err = "LLAMA_MOE_CACHE_IN_GRAPH=0 does not turn off the lookups within the graph";
                return TEST_FAIL;
            }

            // the context is freed while the device computes and may wait for experts
            common_batch batch(ctx.get());
            batch.add(5, pos, 0, true);
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                err = "failed to decode the last token";
                return TEST_FAIL;
            }
        }
        if (!same_logits(logits[0], logits[1], err)) {
            err = "cache of " + std::to_string(cache_size/1024/1024) + " MiB: " + err;
            return TEST_FAIL;
        }
    }
    return TEST_OK;
}

// a model with its experts in pageable memory and a context with a MoE cache, for the tests of the time that the host looks up the cache
struct staged_context {
    gguf_context_ptr  meta = borrow_model_meta();
    llama_model_ptr   model;
    llama_context_ptr ctx;
    ggml_backend_dev_t dev;
    std::vector<std::vector<float>> logits;

    // mtp_f16: the experts of the MTP layer, which the context does not run, have another type and so their own slots
    bool load(ggml_backend_dev_t dev, bool mtp_f16 = false) {
        this->dev = dev;
        if (mtp_f16) {
            ggml_context_ptr ctx_types = make_context(2);
            for (const char * name : { "blk.5.ffn_gate_up_exps.weight", "blk.5.ffn_down_exps.weight" }) {
                ggml_tensor * t = ggml_new_tensor_1d(ctx_types.get(), GGML_TYPE_F16, 1);
                ggml_set_name(t, name);
                gguf_add_tensor(meta.get(), t);
            }
        }
        ggml_backend_dev_t devs[] = { dev, nullptr };
        const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
        llama_model_params mp = llama_model_default_params();
        mp.devices               = devs;
        mp.tensor_buft_overrides = overrides;
        mp.no_host               = true;
        mp.load_mtp              = true;
        model.reset(llama_model_init_from_user(meta.get(), set_staged_tensor, nullptr, mp));
        return model != nullptr;
    }

    // staged: LLAMA_MOE_CACHE_STAGED, handled: the application says that it handles a failed graph
    bool init(size_t cache_size, const char * staged, const char * warmup, bool handled = true, int32_t n_threads = 4) {
        llama_context_params cp = llama_context_default_params();
        cp.moe_cache_staged = handled;
        cp.n_threads       = n_threads;
        cp.n_threads_batch = 4;
        cp.n_ctx           = 1024;
        cp.n_ubatch        = 64;
        cp.moe_cache_size  = cache_size;
        const bool check = strcmp(staged, "0") != 0;
        set_env("LLAMA_MOE_CACHE_STAGED", staged);
        set_env("LLAMA_MOE_CACHE_CHECK",  check ? "2" : "");
        set_env("LLAMA_MOE_CACHE_WARMUP", warmup);
        ctx.reset();
        ctx.reset(llama_init_from_model(model.get(), cp));
        for (const char * name : { "LLAMA_MOE_CACHE_STAGED", "LLAMA_MOE_CACHE_CHECK", "LLAMA_MOE_CACHE_WARMUP" }) {
            set_env(name, "");
        }
        logits.clear();
        return ctx != nullptr;
    }

    llama_test_moe_cache_borrow_info info() const {
        return llama_test_get_moe_cache_borrow_info(ctx.get(), dev);
    }

    bool decode() {
        return decode_staged(ctx.get(), (int) logits.size(), 1, logits);
    }

    // decode until a missing expert is copied
    bool decode_until_staged() {
        const int64_t n = info().n_staged;
        while (logits.size() < 900) {
            if (!decode()) {
                return false;
            }
            if (info().n_staged > n) {
                return true;
            }
        }
        return false;
    }
};

static void sleep_us(int64_t t) {
    std::this_thread::sleep_for(std::chrono::microseconds(t));
}

// decode one token. After a timeout, the state of the sequence from before it is restored and the token is decoded again
static bool decode_recover(staged_context & sc, int & n_failed, std::string & err) {
    std::vector<uint8_t> state(llama_state_seq_get_size(sc.ctx.get(), 0));
    llama_state_seq_get_data(sc.ctx.get(), state.data(), state.size(), 0);
    if (sc.decode()) {
        return true;
    }
    n_failed++;
    if (!sc.info().stage_paused && sc.info().n_staged == 0) {
        err = "failed to decode without a staged copy";
        return false;
    }
    llama_memory_seq_rm(llama_get_memory(sc.ctx.get()), 0, -1, -1);
    if (!sc.logits.empty() && llama_state_seq_set_data(sc.ctx.get(), state.data(), state.size(), 0) == 0) {
        err = "failed to restore the state";
        return false;
    }
    // the host looks up the cache now
    if (!sc.decode()) {
        err = "failed to decode after a timeout";
        return false;
    }
    return true;
}

// the missing experts do not get to the device in time, several times: llama_process fails, and with the memory from before the batch
// the logits are those of a context without staged copies. LLAMA_MOE_CACHE_CHECK compares all the cached experts after it
static test_result test_staged_timeout(ggml_backend_dev_t dev, std::string & err) {
    staged_context sc;
    if (!sc.load(dev) || !sc.init(6144*1024, "2", "")) {
        err = "failed to create the context";
        return TEST_FAIL;
    }
    const llama_test_moe_cache_stage_params fast = { 0,            0, 3, 3600ll*1000*1000 };
    const llama_test_moe_cache_stage_params slow = { 5*1000*1000,  0, 3, 3600ll*1000*1000 };

    llama_test_set_moe_cache_stage(sc.ctx.get(), fast);
    if (!sc.decode_until_staged()) {
        return staged_not_supported(dev, err);
    }
    int n_failed = 0;
    for (int i = 0; i < 3; i++) {
        llama_test_set_moe_cache_stage(sc.ctx.get(), slow);
        while (n_failed == i) {
            const auto t0 = std::chrono::steady_clock::now();
            if (sc.logits.size() > 900 || !decode_recover(sc, n_failed, err)) {
                err = "timeout " + std::to_string(i) + ": " + (err.empty() ? "it does not happen" : err);
                return TEST_FAIL;
            }
            if (n_failed > i) {
                printf("  staged timeout %d at token %d: %d ms with the second try\n", i, (int) sc.logits.size(),
                    (int) std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        llama_test_set_moe_cache_stage(sc.ctx.get(), fast);
        // the second timeout comes as soon as the device looks up the cache again, the third one later
        for (int k = 0; k < 30 && i > 0; k++) {
            if (!sc.decode()) {
                err = "failed to decode after timeout " + std::to_string(i);
                return TEST_FAIL;
            }
        }
    }

    // a graph that is aborted after its inputs were set, if a part of it runs on the CPU: the next one works
    bool abort_graph = true;
    llama_set_abort_callback(sc.ctx.get(), [](void * data) { return *(bool *) data; }, &abort_graph);
    const bool aborted = !sc.decode();
    abort_graph = false;
    printf("  staged, aborted graph: %s\n", aborted ? "tested" : "no part of the graph can be aborted");
    for (int k = 0; k < 5; k++) {
        if (!sc.decode()) {
            err = "failed to decode after an aborted graph";
            return TEST_FAIL;
        }
    }
    llama_set_abort_callback(sc.ctx.get(), nullptr, nullptr);

    const auto logits = std::move(sc.logits);
    if (!sc.init(6144*1024, "0", "")) {
        err = "failed to create the context without staged copies";
        return TEST_FAIL;
    }
    while (sc.logits.size() < logits.size()) {
        if (!sc.decode()) {
            err = "failed to decode";
            return TEST_FAIL;
        }
    }
    return same_logits(sc.logits, logits, err) ? TEST_OK : TEST_FAIL;
}

// the device looks up the cache only after n_fast graphs of the host without a slow one, the host takes over at the first slow graph of the device
static test_result test_staged_evidence(ggml_backend_dev_t dev, std::string & err) {
    const int     n_fast  = 6;
    const int64_t idle_us = 1000*1000;
    const llama_test_moe_cache_stage_params fast      = { 0,       0,       n_fast, idle_us };
    const llama_test_moe_cache_stage_params slow_host = { 0,       60*1000, 20,     idle_us }; // one copy is above the limit of 50 ms
    const llama_test_moe_cache_stage_params slow_dev  = { 30*1000, 0,       n_fast, idle_us }; // so are the 2 pieces of one expert, 8 experts are within the time limit
    const llama_test_moe_cache_stage_params some_dev  = { 2*1000,  0,       n_fast, idle_us }; // 8 experts are below it

    staged_context sc;
    if (!sc.load(dev) || !sc.init(6144*1024, "", "")) {
        err = "failed to create the context";
        return TEST_FAIL;
    }
    // decode until the device looks up the cache, after at least n_min graphs of the host
    const auto wait_device = [&](const char * at, int n_min) {
        int n = 0;
        do {
            if (!sc.decode() || ++n > 300) {
                err = std::string(at) + ": the device does not look up the cache";
                return false;
            }
        } while (sc.info().stage_paused);
        if (n <= n_min) {
            err = std::string(at) + ": the device looks up the cache after " + std::to_string(n) + " graphs";
            return false;
        }
        return true;
    };

    // with the context
    llama_test_set_moe_cache_stage(sc.ctx.get(), fast);
    if (!sc.decode()) {
        err = "failed to decode";
        return TEST_FAIL;
    }
    if (!sc.info().stage_paused) {
        return staged_not_supported(dev, err);
    }
    sleep_us(idle_us + 100*1000); // the count starts again
    if (!wait_device("after an idle time", n_fast)) {
        return TEST_FAIL;
    }

    // copies that take some time do not matter
    llama_test_set_moe_cache_stage(sc.ctx.get(), some_dev);
    if (!sc.decode_until_staged() || !sc.decode() || sc.info().stage_paused) {
        err = "the host takes over after a copy of a few ms";
        return TEST_FAIL;
    }

    // a slow graph of the device
    llama_test_set_moe_cache_stage(sc.ctx.get(), slow_dev);
    int64_t n_staged = sc.info().n_staged;
    while (sc.info().n_staged == n_staged) {
        if (sc.logits.size() > 900 || !sc.decode()) {
            err = "no staged copy";
            return TEST_FAIL;
        }
    }

    n_staged = sc.info().n_staged;
    if (!sc.decode() || !sc.info().stage_paused || sc.info().n_staged != n_staged) {
        err = "the host does not take over after a slow copy";
        return TEST_FAIL;
    }
    llama_test_set_moe_cache_stage(sc.ctx.get(), fast);
    if (!wait_device("after a slow copy", n_fast - 1)) {
        return TEST_FAIL;
    }

    // slow copies of the host: the count starts again at each of them, and some of the first tokens have a missing expert
    sleep_us(idle_us + 100*1000);
    llama_test_set_moe_cache_stage(sc.ctx.get(), slow_host);
    if (!wait_device("with slow copies of the host", (int) slow_host.n_fast + 1)) {
        return TEST_FAIL;
    }

    // without free CPUs for the thread that copies the experts the host looks up the cache, also when that changes later
    const int32_t n_cpu = (int32_t) std::thread::hardware_concurrency();
    llama_set_n_threads(sc.ctx.get(), n_cpu, n_cpu);
    n_staged = sc.info().n_staged;
    for (int i = 0; i < 30; i++) {
        if (!sc.decode()) {
            err = "failed to decode with all the CPUs";
            return TEST_FAIL;
        }
    }
    if (sc.info().n_staged != n_staged) {
        err = "staged copies without free CPUs";
        return TEST_FAIL;
    }
    llama_set_n_threads(sc.ctx.get(), 4, 4);
    if (!sc.decode_until_staged()) {
        err = "no staged copies after CPUs are free again";
        return TEST_FAIL;
    }

    // small batches are looked up by the host
    n_staged = sc.info().n_staged;
    std::vector<std::vector<float>> logits;
    if (!decode_staged(sc.ctx.get(), (int) sc.logits.size(), 8, logits) || sc.info().n_staged != n_staged) {
        err = "a batch of 8 tokens is looked up by the device";
        return TEST_FAIL;
    }
    return TEST_OK;
}

// an application that does not say that it handles a failed graph never gets one, and never staged copies
static test_result test_staged_not_handled(ggml_backend_dev_t dev, std::string & err) {
    staged_context sc;
    if (!sc.load(dev)) {
        err = "failed to create model";
        return TEST_FAIL;
    }
    for (const bool handled : { true, false }) {
        // each staged copy times out
        set_env("LLAMA_MOE_CACHE_FAIL_EVERY", "1");
        const bool ok = sc.init(6144*1024, "", "", handled);
        set_env("LLAMA_MOE_CACHE_FAIL_EVERY", "");
        if (!ok) {
            err = "failed to create the context";
            return TEST_FAIL;
        }
        llama_test_set_moe_cache_stage(sc.ctx.get(), { 0, 0, 3, 3600ll*1000*1000 });
        int n_failed = 0;
        for (int i = 0; i < 100 && n_failed == 0; i++) {
            n_failed += !sc.decode();
        }
        if (handled && n_failed == 0) {
            err = "no staged copy timed out";
            return staged_not_supported(dev, err);
        }
        if (!handled && (n_failed != 0 || sc.info().n_staged != 0)) {
            err = "staged copies in an application that does not handle a failed graph";
            return TEST_FAIL;
        }
    }
    return TEST_OK;
}

struct test_case {
    std::string name;
    std::function<test_result(ggml_backend_t, ggml_backend_dev_t, std::string &)> run;
};

static test_case fill_case(ggml_type type, std::array<int64_t, 3> ne, int dim, int n_src, int n_fill) {
    const std::string name = std::string("fill: type=") + ggml_type_name(type) +
        ", ne=[" + std::to_string(ne[0]) + "," + std::to_string(ne[1]) + "," + std::to_string(ne[2]) + "]" +
        ", dim=" + std::to_string(dim) + ", n_src=" + std::to_string(n_src) + ", n_fill=" + std::to_string(n_fill);
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_fill(backend, dev, err, type, ne, dim, n_src, n_fill);
    } };
}

static test_case cache_case(int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks = 1, int n_caches = 1, float share = 0.0f, int n_zero = 0) {
    const uint32_t share_q = (uint32_t) std::lround(share*65536.0f);
    const std::string name = "cache: n_expert=" + std::to_string(n_expert) + ", n_layer=" + std::to_string(n_layer) +
        ", n_slots=" + std::to_string(n_slots) + ", n_used=" + std::to_string(n_used) + ", n_tokens=" + std::to_string(n_tokens) +
        ", n_banks=" + std::to_string(n_banks) + ", n_caches=" + std::to_string(n_caches) +
        (share_q > 0 ? ", share=" + std::to_string(share_q) + "/65536, n_zero=" + std::to_string(n_zero) : "");
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_cache(backend, dev, err, n_expert, n_layer, n_slots, n_used, n_tokens, n_banks, n_caches, share_q, n_zero);
    } };
}

static test_case staged_case(int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks) {
    const std::string name = "staged: n_expert=" + std::to_string(n_expert) + ", n_layer=" + std::to_string(n_layer) +
        ", n_slots=" + std::to_string(n_slots) + ", n_used=" + std::to_string(n_used) + ", n_tokens=" + std::to_string(n_tokens) + ", n_banks=" + std::to_string(n_banks);
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_staged(backend, dev, err, n_expert, n_layer, n_slots, n_used, n_tokens, n_banks);
    } };
}

static test_case staged_slow_case(int n_layer, int n_miss, int delay_ms) {
    const std::string name = "staged, slow: n_layer=" + std::to_string(n_layer) + ", n_miss=" + std::to_string(n_miss) + ", delay_ms=" + std::to_string(delay_ms);
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_staged_slow(backend, dev, err, n_layer, n_miss, delay_ms);
    } };
}

static test_case staged_timeout_case() {
    return { "staged model, timeouts", [](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
        return test_staged_timeout(dev, err);
    } };
}

static test_case staged_evidence_case() {
    return { "staged model, slow and fast copies", [](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
        return test_staged_evidence(dev, err);
    } };
}

static test_case staged_model_case(bool lora) {
    return { std::string("staged model") + (lora ? ", LoRA" : ""), [=](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
        return test_staged_model(dev, err, lora);
    } };
}

static test_case host_case(int n_per_row, int n_rows, bool use_rows) {
    const std::string name = "host call: n_per_row=" + std::to_string(n_per_row) + ", n_rows=" + std::to_string(n_rows) + ", rows=" + std::to_string(use_rows);
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_host(backend, dev, err, n_per_row, n_rows, use_rows);
    } };
}

// the room to borrow comes from the host experts that the device copies to its compute buffer for the large ubatches
static bool copies_host_experts(ggml_backend_dev_t dev) {
    ggml_tensor probe = {};
    probe.op    = GGML_OP_MUL_MAT_ID;
    probe.type  = GGML_TYPE_F32;
    probe.ne[0] = 1;
    probe.ne[1] = 2;  // the experts used per token (see borrow_model_meta)
    probe.ne[2] = 64; // the tokens of a large ubatch (see test_borrow)
    probe.ne[3] = 1;
    return ggml_backend_dev_offload_op(dev, &probe);
}

static test_case borrow_case() {
    return { "borrow", [](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
        return test_borrow(dev, err);
    } };
}

int main(void) {
    ggml_backend_load_all();
    llama_backend_init();
    if (!getenv("LLAMA_TEST_VERBOSE")) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                fputs(text, stderr);
            }
        }, nullptr);
    }

    const std::vector<test_case> ops = {
        fill_case(GGML_TYPE_F32,  { 10, 3, 12 }, 2, 20, 8),
        fill_case(GGML_TYPE_F32,  { 7, 10, 1 },  1, 5,  4),
        fill_case(GGML_TYPE_F32,  { 3, 5, 9 },   2, 16, 9),
        fill_case(GGML_TYPE_Q4_0, { 64, 6, 9 },  2, 16, 6),
        fill_case(GGML_TYPE_Q8_0, { 32, 3, 9 },  2, 16, 6),

        { "shared expert during a copy", test_shared_expert },

        cache_case(16,  2, 12, 4, 1),
        cache_case(16,  2, 12, 4, 3),
        cache_case(64,  3, 24, 8, 1, 3),
        cache_case(64,  1, 40, 8, 4, 2),
        cache_case(300, 1, 16, 8, 2),
        cache_case(300, 1, 70, 8, 8, 3),
        cache_case(8,   2, 8,  4, 4), // more ids than slots
        cache_case(16,  2, 12, 4, 2, 1, 2),
        cache_case(64,  2, 24, 8, 1, 3, 2),

        // with a share of the misses left to the host
        cache_case(16,  2, 12, 4, 1, 1, 1, 0.5f,  4),
        cache_case(64,  3, 24, 8, 1, 3, 1, 0.25f, 8),
        cache_case(64,  1, 40, 8, 4, 2, 1, 0.5f,  8),
        cache_case(300, 1, 16, 8, 2, 1, 1, 0.9f,  2), // fewer slots for the host than experts per token
        cache_case(300, 1, 70, 8, 8, 3, 1, 1.0f,  8),
        cache_case(16,  2, 12, 4, 2, 1, 2, 0.75f, 4),

        // experts in pageable memory
        staged_case(16, 3, 12, 4, 1, 3),  // the layers evict each other within a graph
        staged_case(16, 2, 4,  4, 1, 1),  // every lookup replaces all the experts
        staged_case(64, 5, 30, 8, 1, 3),
        staged_case(16, 2, 32, 4, 1, 2),  // room for all the experts
        staged_case(64, 3, 70, 8, 8, 3),
        staged_case(8,  2, 8,  4, 4, 2),  // more ids than slots

        // the budget of the staged copies of a graph is 800 ms
        staged_slow_case(1, 8, 20),   // 480 ms in one kernel
        staged_slow_case(4, 4, 10),   // 480 ms in four kernels
        staged_slow_case(1, 8, 50),   // no piece is slow, but one kernel has 1200 ms of them
        staged_slow_case(6, 4, 25),   // no kernel is slow, but the graph has 1800 ms of them
        staged_slow_case(2, 1, 5000), // the host does not come

        host_case(64,   8,  true),
        host_case(301,  5,  true),
        host_case(2048, 16, true),
        host_case(96,   3,  false),
    };

    int n_ok   = 0;
    int n_fail = 0;
    {
        std::string err;
        const bool ok = test_stage_thread(err) == TEST_OK;
        printf("stage thread: %s\n", ok ? "OK" : ("FAIL\n    " + err).c_str());
        (ok ? n_ok : n_fail)++;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("%s: failed to init, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }

        auto tests = ops;
        const auto type = ggml_backend_dev_type(dev);
        if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) == SIZE_MAX && copies_host_experts(dev)) {
            tests.push_back(borrow_case());
        }
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            tests.push_back(staged_model_case(false));
            tests.push_back(staged_model_case(true));
            tests.push_back(staged_timeout_case());
            tests.push_back(staged_evidence_case());
            tests.push_back({ "staged model, failures not handled", [](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
                return test_staged_not_handled(dev, err);
            } });
        }

        printf("%s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        int n_skip = 0;
        for (const test_case & test : tests) {
            std::string err;
            switch (test.run(backend.get(), dev, err)) {
                case TEST_OK:
                    printf("  %s: OK\n", test.name.c_str());
                    n_ok++;
                    break;
                case TEST_FAIL:
                    printf("  %s: FAIL\n    %s\n", test.name.c_str(), err.c_str());
                    n_fail++;
                    break;
                case TEST_NOT_SUPPORTED:
                    n_skip++;
                    break;
            }
        }
        if (n_skip > 0) {
            printf("  %d of %d not supported\n", n_skip, (int) tests.size());
        }
    }

    llama_backend_free();
    printf("%d passed, %d failed\n", n_ok, n_fail);

    return n_fail == 0 ? 0 : 1;
}
