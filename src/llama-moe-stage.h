#pragma once

#include "ggml.h"
#include "ggml-cache-stage.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

// serves the requests of a device for experts in pageable memory (see ggml-cache-stage.h): a thread copies them to the staging rows
//
// a kernel waits for the copy, so the thread never waits for the device or for a thread that may: it calls no function of a backend
// it polls between begin() and end(), and sleeps when no graph that can ask runs
// the device gives up when the copies of a graph take too long (see GGML_CACHE_STAGE_BUDGET_US), then failed() is true until reset()
class llama_moe_stage {
public:
    // an expert tensor of a layer
    struct bank {
        const uint8_t * data;
        size_t          size; // of an expert
        size_t          offs; // in a staging row
    };

    struct layer {
        std::vector<bank> banks; // none if the device does not ask for experts of the layer
        int32_t n_expert = 0;
    };

    struct stats {
        size_t  n_requests = 0;
        size_t  n_experts  = 0;
        size_t  n_bytes    = 0;
        int64_t t_copy_us  = 0;
        int64_t t_max_us   = 0; // of a request
    };

    static size_t row_part(size_t size) {
        return GGML_PAD(size, GGML_CACHE_STAGE_ALIGN);
    }

    static size_t buffer_size(size_t stride, size_t n_rows) {
        return GGML_CACHE_STAGE_ROWS_OFFSET + stride*n_rows;
    }

    // base: pinned memory of buffer_size(stride, n_rows) bytes
    llama_moe_stage(void * base, size_t stride, int32_t n_rows, std::vector<layer> layers) :
            stage((ggml_cache_stage *) base), rows((uint8_t *) base + GGML_CACHE_STAGE_ROWS_OFFSET), stride(stride), n_rows(n_rows), layers(std::move(layers)) {
        GGML_ASSERT((uintptr_t) base % alignof(ggml_cache_stage) == 0 && n_rows <= GGML_CACHE_STAGE_MAX_ROWS);
        memset((void *) stage, 0, sizeof(*stage));
        thread = std::thread([this] { run(); });
    }

    llama_moe_stage(const llama_moe_stage &) = delete;
    llama_moe_stage & operator=(const llama_moe_stage &) = delete;

    // the device must be done, a request that it left is served
    ~llama_moe_stage() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop.store(true);
        }
        cv.notify_one();
        thread.join();
    }

    ggml_cache_stage * get_stage() const { return stage; }
    uint8_t          * get_rows()  const { return rows; }

    // before a graph that can ask for experts is computed, the device must be done with the one before it
    void begin() {
        ((std::atomic<uint32_t> *) &stage->spent_us)->store(0);
        n_begin.fetch_add(1);
        active.store(true);
        if (asleep.load()) {
            { std::lock_guard<std::mutex> lock(mutex); }
            cv.notify_one();
        }
    }

    // a graph that can ask for experts was computed
    bool used() const {
        return n_begin.load() != 0;
    }

    // the device has computed the graph
    void end() {
        active.store(false);
    }

    // between begin() and end()
    bool is_active() const {
        return active.load();
    }

    // time that the requests took since the last call, complete once the device is done
    int64_t take_busy_us() {
        return busy_us.exchange(0);
    }

    // after a failure, once the device is done: wait until the thread has left the request, then the device can ask again
    void reset() {
        while (served.load() != ticket()) {
            std::this_thread::yield();
        }
        ((std::atomic<uint32_t> *) &stage->failed)->store(0);
        busy_us.store(0);
    }

    // the device gave up a request, what it computed after that is invalid
    bool failed() const {
        return ((const std::atomic<uint32_t> *) &stage->failed)->load(std::memory_order_acquire) != 0;
    }

    // for tests: each piece is copied this much later, so that a device that does not wait for it reads something else
    void set_delay_us(int32_t t) {
        delay_us.store(t);
    }

    // complete once the device is done
    stats get_stats() const {
        std::lock_guard<std::mutex> lock(mutex_stats);
        return st;
    }

private:
    using clock = std::chrono::steady_clock;

    // the thread sleeps this long after end(), so that it does between the tokens of a generation only when they are far apart
    static constexpr auto t_grace = std::chrono::milliseconds(5);

    // this long after the last begin() or request the polls are far apart, e.g. when the application does not wait for the graph
    static constexpr auto t_relax = std::chrono::milliseconds(200);

    ggml_cache_stage * stage;
    uint8_t          * rows;
    size_t             stride;
    int32_t            n_rows;
    std::vector<layer> layers;

    std::atomic<bool> active{false};
    std::atomic<uint32_t> n_begin{0};
    std::atomic<int32_t>  delay_us{0};
    std::atomic<int64_t>  busy_us{0};
    std::atomic<uint32_t> served{0}; // the last ticket that the thread is done with
    std::atomic<bool> asleep{false};
    std::atomic<bool> stop{false};
    std::mutex              mutex;
    std::condition_variable cv;
    std::thread             thread;

    mutable std::mutex mutex_stats;
    stats st;

    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && sizeof(std::atomic<uint64_t>) == sizeof(uint64_t), "the fields of the stage are not atomic");

    static void relax() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
        __asm__ __volatile__("yield" ::: "memory");
#endif
    }

    uint32_t ticket() const {
        return ((const std::atomic<uint32_t> *) &stage->ticket)->load(std::memory_order_acquire);
    }

    void run() {
        uint32_t begun = 0;
        auto t_last   = clock::now(); // the last begin() or request
        auto t_active = t_last;       // the last time a graph was running
        for (uint32_t i = 1; ; ++i) {
            const uint32_t t = ticket();
            if (t != served.load()) {
                serve(t);
                served.store(t);
                t_last = clock::now();
                continue;
            }
            relax();
            if (i % 256 != 0) {
                continue;
            }
            if (stop.load()) {
                // a request that came before the stop
                if (ticket() == served.load()) {
                    return;
                }
                continue;
            }
            const auto now = clock::now();
            if (const uint32_t n = n_begin.load(); n != begun) {
                begun  = n;
                t_last = now;
            }
            if (!active.load()) {
                if (now - t_active > t_grace) {
                    std::unique_lock<std::mutex> lock(mutex);
                    asleep.store(true);
                    cv.wait(lock, [this] { return active.load() || stop.load(); });
                    asleep.store(false);
                    t_active = clock::now();
                }
                continue;
            }
            t_active = now;
            if (now - t_last > t_relax) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    // on the clock: a sleep can take up to 16 ms on Windows
    void delay() const {
        const auto t_end = clock::now() + std::chrono::microseconds(delay_us.load());
        while (clock::now() < t_end && !failed()) {
            relax();
        }
    }

    void serve(uint32_t t) {
        const auto t0 = clock::now();

        const int32_t il = stage->layer;
        const int32_t n  = stage->n_rows;
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].banks.empty() || n <= 0 || n > n_rows) {
            GGML_ABORT("invalid request %u of the MoE cache: %d experts of layer %d", t, n, il);
        }
        const layer & l = layers[il];

        size_t   n_bytes = 0;
        uint32_t n_done  = 0;
        for (int32_t k = 0; k < n; ++k) {
            const int32_t e = stage->experts[k];
            if (e < 0 || e >= l.n_expert) {
                GGML_ABORT("invalid request %u of the MoE cache: expert %d of layer %d", t, e, il);
            }
            for (const bank & b : l.banks) {
                delay();
                // the device gave up, nothing reads the rows
                if (failed()) {
                    return;
                }
                memcpy(rows + k*stride + b.offs, b.data + e*b.size, b.size);
                n_bytes += b.size;
                // before the last piece, so that they are complete when the device is done
                if (n_done + 1 == n*l.banks.size()) {
                    add_stats(n, n_bytes, std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - t0).count());
                }
                // a full fence: memcpy may use non-temporal stores, which a release does not order
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ((std::atomic<uint64_t> *) &stage->done)->store((uint64_t) t << 32 | ++n_done, std::memory_order_release);
            }
        }
    }

    void add_stats(int32_t n, size_t n_bytes, int64_t t_us) {
        busy_us.fetch_add(t_us);
        std::lock_guard<std::mutex> lock(mutex_stats);
        st.n_requests++;
        st.n_experts += n;
        st.n_bytes   += n_bytes;
        st.t_copy_us += t_us;
        st.t_max_us   = std::max(st.t_max_us, t_us);
    }
};
