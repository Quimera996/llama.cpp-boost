#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// for tests/test-sampler-dist-vec.cpp (exported, so that it links against a Windows DLL): what the last llama_sampler_apply of a dist sampler on 2 or more candidates did
// returns the running sums before every 64th candidate and the total (n_sums of them); n_vec[0], n_vec[1]: the candidates the vector maximum and the vector division handled
LLAMA_API const double * llama_sampler_dist_testing(const struct llama_sampler * smpl, size_t * n_sums, size_t * n_vec);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
