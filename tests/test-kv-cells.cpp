// llama_kv_cells::seq_rm_range() must do the same as a scan over all used cells (LLAMA_KV_SEQ_RM_RANGE_DISABLE=1 in llama_kv_cache::seq_rm())

#undef NDEBUG

#include "../src/llama-kv-cells.h"

#include <cassert>
#include <cstdio>
#include <random>

static uint32_t seq_rm_scan(llama_kv_cells & cells, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t res = cells.size();

    for (uint32_t i = cells.used_min(), i_end = cells.used_max_p1(); i < i_end; ++i) {
        if (cells.pos_in(i, p0, p1) && cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id) && res == cells.size()) {
            res = i;
        }
    }

    return res;
}

static void assert_same(const llama_kv_cells & a, const llama_kv_cells & b, int n_seq) {
    assert(a.get_used()    == b.get_used());
    assert(a.used_min()    == b.used_min());
    assert(a.used_max_p1() == b.used_max_p1());

    for (uint32_t i = 0; i < a.size(); ++i) {
        assert(a.is_empty(i) == b.is_empty(i));
        assert(a.seq_get_all(i) == b.seq_get_all(i));
        if (!a.is_empty(i)) {
            assert(a.pos_get(i)   == b.pos_get(i));
            assert(a.get_shift(i) == b.get_shift(i));
        }
    }

    for (int s = 0; s < n_seq; ++s) {
        assert(a.seq_pos_get(s) == b.seq_pos_get(s));
    }
}

int main() {
    const int n_seq   = 4;
    const int n_cells = 64;

    std::mt19937 rng(42);
    auto rnd = [&](int n) { return (int) (rng() % n); };

    int n_freed = 0; // removals that emptied a cell
    int n_kept  = 0; // removals that did not, e.g. the cell is shared with another sequence

    for (int iter = 0; iter < 200; ++iter) {
        llama_kv_cells a;
        llama_kv_cells b;
        a.resize(n_cells);
        b.resize(n_cells);

        for (int step = 0; step < 200; ++step) {
            const uint32_t     i = rnd(n_cells);
            const llama_seq_id s = rnd(n_seq);
            const int          d = rnd(9) - 4;

            for (auto * c : { &a, &b }) {
                if (c->is_empty(i)) {
                    // positions repeat and are not in the order of the cells
                    c->pos_set(i, (i*7 + step) % 40);
                    c->seq_add(i, s);
                } else if (!c->seq_has(i, s)) {
                    c->seq_add(i, s);
                } else if (step % 5 == 0) {
                    c->pos_add(i, d);
                }
            }

            if (step % 4 == 0) {
                const llama_pos p0 = rnd(40);
                const llama_pos p1 = step % 8 == 0 ? std::numeric_limits<llama_pos>::max() : p0 + rnd(6);

                const uint32_t res = seq_rm_scan(a, s, p0, p1);
                assert(b.seq_rm_range(s, p0, p1) == res);

                (res == a.size() ? n_kept : n_freed)++;
            }

            assert_same(a, b, n_seq);
        }
    }

    assert(n_freed > 1000 && n_kept > 1000);

    printf("ok: %d removals freed cells, %d did not\n", n_freed, n_kept);

    return 0;
}
