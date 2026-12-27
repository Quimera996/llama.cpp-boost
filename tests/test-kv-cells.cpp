// llama_kv_cells::seq_n_cells_at_pos() against a scan of the cells, after random changes through every function that changes a cell
// The count tells whether the cells of a sequence are its positions (llama_kv_cache::get_n_kv_pos_contiguous, get_cells_are_pos): a
// wrong one would give the attention the wrong distances and the wrong mask

#include "../src/llama-kv-cells.h"

#include "ggml.h"

#include <cstdio>
#include <random>
#include <vector>

static const int      n_seq  = 3;
static const uint32_t n_cell = 48;

static void check(const llama_kv_cells & cells, const char * what, int step) {
    for (llama_seq_id s = 0; s < n_seq; ++s) {
        uint32_t n_at_pos = 0;
        uint32_t n_cells  = 0;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, s)) {
                n_cells++;
                n_at_pos += cells.pos_get(i) == (llama_pos) i;
            }
        }
        if (cells.seq_n_cells_at_pos(s) != n_at_pos || cells.seq_n_cells(s) != n_cells) {
            fprintf(stderr, "step %d, after %s, sequence %d: %u cells at their positions of %u, the scan gives %u of %u\n",
                    step, what, s, cells.seq_n_cells_at_pos(s), cells.seq_n_cells(s), n_at_pos, n_cells);
            GGML_ABORT("the count of the cells is wrong");
        }

        // what the count is used for
        bool run = n_cells > 0;
        for (llama_pos p = 0; run && p <= cells.seq_pos_max(s); ++p) {
            run = p < (llama_pos) cells.size() && !cells.is_empty(p) && cells.pos_get(p) == p && cells.seq_has(p, s);
        }
        GGML_ASSERT(run == (n_cells > 0 && cells.seq_n_cells_at_pos(s) == (uint32_t) cells.seq_pos_max(s) + 1));
    }
}

int main() {
    std::mt19937 rng(1234);
    auto rnd = [&](uint32_t n) { return (uint32_t) (rng() % n); };

    llama_kv_cells cells;
    cells.resize(n_cell);
    check(cells, "resize", -1);

    int n_run = 0; // the states in which sequence 0 is one run from cell 0

    for (int step = 0; step < 200000; ++step) {
        const char * what = "";
        const uint32_t     i = rnd(n_cell);
        const llama_seq_id s = rnd(n_seq);
        switch (rnd(12)) {
            case 0:
            case 1:
            case 2:
                {
                    what = "pos_set and seq_add";
                    if (cells.is_empty(i)) {
                        cells.pos_set(i, rnd(4) ? i : rnd(n_cell + 8));
                        cells.seq_add(i, s);
                    } else if (!cells.seq_has(i, s)) {
                        cells.seq_add(i, s);
                    }
                } break;
            case 3:
                {
                    // the next tokens of a sequence, as a decode places them
                    what = "a run";
                    if (rnd(4) == 0) {
                        cells.reset();
                    }
                    for (uint32_t j = 0; j < n_cell && rnd(24) != 0; ++j) {
                        if (cells.is_empty(j)) {
                            cells.pos_set(j, j);
                            cells.seq_add(j, 0);
                        }
                    }
                } break;
            case 4:
                {
                    what = "rm";
                    if (!cells.is_empty(i)) {
                        cells.rm(i);
                    }
                } break;
            case 5:
                {
                    what = "seq_rm of a cell";
                    if (!cells.is_empty(i) && cells.seq_has(i, s)) {
                        cells.seq_rm(i, s);
                    }
                } break;
            case 6:
                {
                    what = "seq_rm of a range";
                    const llama_pos p0 = rnd(n_cell);
                    cells.seq_rm(s, p0, p0 + 1 + rnd(8));
                } break;
            case 7:
                {
                    what = "seq_keep";
                    if (rnd(16) == 0) {
                        for (uint32_t j = 0; j < n_cell; ++j) {
                            cells.seq_keep(j, s);
                        }
                    }
                } break;
            case 8:
                {
                    // a context shift, down or up; a position below 0 empties the cell
                    what = "pos_add";
                    const llama_pos p0 = rnd(n_cell);
                    const llama_pos d  = (llama_pos) rnd(9) - 4;
                    for (uint32_t j = 0; j < n_cell; ++j) {
                        if (!cells.is_empty(j) && cells.seq_has(j, s) && cells.pos_get(j) >= p0) {
                            cells.pos_add(j, d);
                        }
                    }
                    cells.reset_shift();
                } break;
            case 9:
                {
                    what = "pos_div";
                    if (rnd(8) == 0 && !cells.is_empty(i)) {
                        cells.pos_div(i, 2);
                        cells.reset_shift();
                    }
                } break;
            case 10:
                {
                    // the copy and restore of prepare(), with changes between them
                    what = "cp and set of a range";
                    const uint32_t n = 1 + rnd(n_cell - i);
                    const llama_kv_cells old = cells.cp(i, n);
                    for (uint32_t j = i; j < i + n; ++j) {
                        if (!cells.is_empty(j)) {
                            cells.rm(j);
                        }
                        if (rnd(2)) {
                            cells.pos_set(j, j);
                            cells.seq_add(j, s);
                        }
                    }
                    check(cells, "changes before set", step);
                    cells.set(i, old);
                } break;
            case 11:
                {
                    what = "cp and set of cells";
                    std::vector<uint32_t> idxs;
                    for (uint32_t j = 0; j < n_cell; ++j) {
                        if (rnd(3) == 0) {
                            idxs.push_back(j);
                        }
                    }
                    const llama_kv_cells old = cells.cp(idxs);
                    for (const uint32_t j : idxs) {
                        if (!cells.is_empty(j)) {
                            cells.rm(j);
                        }
                    }
                    check(cells, "changes before set", step);
                    cells.set(idxs, old);
                } break;
        }
        check(cells, what, step);

        // a copy of the object counts for itself
        if (step % 1000 == 0) {
            llama_kv_cells copy = cells;
            check(copy, "a copy", step);
            copy.reset();
            check(copy, "a reset of the copy", step);
            check(cells, "a reset of a copy", step);
        }

        n_run += cells.seq_n_cells(0) > 0 && cells.seq_n_cells_at_pos(0) == (uint32_t) cells.seq_pos_max(0) + 1;
    }

    printf("200000 changes, the cells of sequence 0 were its positions after %d of them\n", n_run);
    GGML_ASSERT(n_run > 1000);

    return 0;
}
