// The candidates selected before the sampler chain (common_top_k_select) must give the same words, candidates and
// probabilities as the full list, and must really be used.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "reasoning-budget.h"
#include "sampling.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static void set_disabled(const char * value) {
#ifdef _WIN32
    _putenv_s("LLAMA_TOP_K_PRESELECT_DISABLE", value);
#else
    setenv("LLAMA_TOP_K_PRESELECT_DISABLE", value, 1);
#endif
}

// against the top-k sampler, vocabularies that are no multiple of the block length included
static void test_select() {
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    std::vector<llama_token_data> res;
    int n_same = 0;
    int n_open = 0;
    for (int it = 0; it < 4000; ++it) {
        const int32_t n = 1 + rng() % 300;
        const int32_t k = rng() % 41;

        // rounded logits give ties, inside the k largest, at the border and below it
        const int kind = it % 4;
        std::vector<float> logits(n);
        for (auto & x : logits) {
            x = nd(rng);
            x = kind == 1 ? std::round(x*50.0f)/50.0f : kind == 2 ? std::round(x) : x;
            if (kind == 3 && rng() % 3 != 0) {
                x = -INFINITY;
            }
        }

        std::vector<float> sorted = logits;
        std::sort(sorted.begin(), sorted.end(), std::greater<float>());
        bool unique = k > 0 && k < n;
        for (int32_t j = 0; unique && j < k; ++j) {
            unique = sorted[j] != sorted[j + 1];
        }

        assert(common_top_k_select(logits.data(), n, k, res) == unique);
        if (!unique) {
            n_open++;
            continue;
        }

        std::vector<llama_token_data> cur(n);
        for (int32_t i = 0; i < n; ++i) {
            cur[i] = { i, logits[i], 0.0f };
        }
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler * top_k = llama_sampler_init_top_k(k);
        llama_sampler_apply(top_k, &cur_p);
        llama_sampler_free(top_k);

        assert(res.size() == (size_t) k && cur_p.size == (size_t) k);
        for (int32_t j = 0; j < k; ++j) {
            assert(res[j].id == cur_p.data[j].id && res[j].logit == cur_p.data[j].logit && res[j].p == cur_p.data[j].p);
        }
        n_same++;
    }
    assert(n_same > 1000 && n_open > 500);

    for (const int pos : { 0, 5, 16, 95, 99 }) {
        std::vector<float> logits(100);
        for (int i = 0; i < 100; ++i) {
            logits[i] = (float) i;
        }
        assert( common_top_k_select(logits.data(), 100, 20, res));
        logits[pos] = NAN;
        assert(!common_top_k_select(logits.data(), 100, 20, res));
    }
    printf("select: %d selections equal to the top-k sampler, %d left to it\n", n_same, n_open);
}

struct test_model {
    llama_model   * model;
    llama_context * ctx;
    int32_t         n_vocab;

    std::vector<llama_token> words; // of the last run

    // Samples `n_words` words with and without the step, from the same logits. Returns how often the step was used.
    int64_t run(const char * name, common_params_sampling params, int n_words, bool ties = false, bool grammar_first = false,
            const std::function<void(common_sampler *, int)> & before = nullptr) {
        set_disabled("1");
        common_params_sampling params_ref = params;
        common_sampler_ptr ref(common_sampler_init(model, params_ref));
        set_disabled("0"); // the same as unset
        common_sampler_ptr cur(common_sampler_init(model, params));
        assert(ref && cur);

        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        float * logits = llama_get_logits_ith(ctx, -1);

        words.clear();
        for (int i = 0; i < n_words; ++i) {
            for (int32_t j = 0; j < n_vocab; ++j) {
                logits[j] = ties ? std::round(nd(rng)*20.0f)/20.0f : nd(rng);
            }
            if (before) {
                before(ref.get(), i);
                before(cur.get(), i);
            }
            if (i % 50 == 25) {
                // a copied and a cloned sampler go on in the same way
                common_sampler_ptr other(common_sampler_clone(cur.get()));
                common_sampler_copy(cur.get(), other.get());
                const int64_t n = common_sampler_n_preselected(cur.get());
                assert(common_sampler_sample(other.get(), ctx, -1, grammar_first) == common_sampler_sample(cur.get(), ctx, -1, grammar_first));
                (void) common_sampler_sample(ref.get(), ctx, -1, grammar_first);
                assert(common_sampler_n_preselected(other.get()) == common_sampler_n_preselected(cur.get()) - n);
            }

            const llama_token id_ref = common_sampler_sample(ref.get(), ctx, -1, grammar_first);
            const llama_token id_cur = common_sampler_sample(cur.get(), ctx, -1, grammar_first);
            assert(id_ref == id_cur);
            words.push_back(id_cur);

            const auto * p_ref = common_sampler_get_candidates(ref.get(), true);
            const auto * p_cur = common_sampler_get_candidates(cur.get(), true);
            assert(p_ref->size == p_cur->size && p_ref->selected == p_cur->selected && p_ref->sorted == p_cur->sorted);
            for (size_t j = 0; j < p_ref->size; ++j) {
                assert(p_ref->data[j].id == p_cur->data[j].id);
                assert(p_ref->data[j].logit == p_cur->data[j].logit || (std::isnan(p_ref->data[j].logit) && std::isnan(p_cur->data[j].logit)));
                assert(p_ref->data[j].p == p_cur->data[j].p);
            }

            common_sampler_accept(ref.get(), id_ref, true);
            common_sampler_accept(cur.get(), id_cur, true);
        }
        assert(common_sampler_n_preselected(ref.get()) == 0);

        const int64_t n = common_sampler_n_preselected(cur.get());
        printf("%-28s %4d words equal, %4d preselected\n", name, n_words, (int) n);
        return n;
    }
};

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    test_select();

    common_params params;
    params.n_ctx = 256;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    params.sampling.backend_sampling = false;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    test_model tm = { llama_init->model(), llama_init->context(), 0, {} };
    assert(tm.model && tm.ctx);
    tm.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tm.model));

    common_batch batch = common_batch_get_one(tm.ctx, { 1, 2, 3 });
    assert(llama_process(tm.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

    const int n = 300;
    const int n_all = n + n/50; // the clone test samples some words twice

    common_params_sampling base;
    base.seed  = 7;
    base.top_k = 20;
    base.top_p = 0.95f;
    base.min_p = 0.0f;
    base.temp  = 1.0f;

    assert(tm.run("top-k 20, top-p", base, n) == n_all);
    const auto words = tm.words;
    {
        auto p = base; p.top_k = 1;
        assert(tm.run("top-k 1", p, n) == n_all);
        p = base; p.temp = 0.0f;
        assert(tm.run("greedy", p, n) == n_all);
        p = base; p.temp = 0.7f; p.min_p = 0.05f; p.typ_p = 0.9f; p.xtc_probability = 0.5f; p.xtc_threshold = 0.05f; p.dynatemp_range = 0.3f;
        assert(tm.run("all samplers after top-k", p, n) == n_all);
        p = base; p.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_PENALTIES, COMMON_SAMPLER_TYPE_TEMPERATURE }; p.penalty_repeat = 1.3f;
        assert(tm.run("penalties after top-k", p, n) == n_all);
    }
    {
        const int64_t n_ties = tm.run("ties", base, n, true);
        assert(n_ties > 0 && n_ties < n);
    }

    // everything that needs the full list
    {
        auto p = base; p.top_k = 0;
        assert(tm.run("no top-k", p, n) == 0);
        p = base; p.top_k = tm.n_vocab;
        assert(tm.run("top-k of all", p, n) == 0);
        p = base; p.penalty_repeat = 1.2f;
        assert(tm.run("repeat penalty", p, n) == 0);
        p = base; p.dry_multiplier = 0.8f;
        assert(tm.run("DRY", p, n) == 0);
        p = base; p.top_n_sigma = 1.0f;
        assert(tm.run("top-n-sigma", p, n) == 0);
        p = base; p.logit_bias = { { 5, 4.0f }, { 6, -INFINITY } };
        assert(tm.run("logit bias", p, n) == 0);
        p = base; p.n_probs = 5;
        assert(tm.run("probabilities", p, n) == 0);
        p = base; p.mirostat = 2;
        assert(tm.run("mirostat", p, n) == 0);
        p = base; p.temp = 0.7f; p.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE, COMMON_SAMPLER_TYPE_TOP_K };
        assert(tm.run("temperature before top-k", p, n) == 0);
    }

    // a grammar: the first try is preselected, a rejected word is sampled again from the full list
    {
        auto p = base;
        p.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= [0-9 ]*" };
        assert(tm.run("grammar", p, n) == n_all);
        assert(tm.words != words); // it rejected some
        assert(tm.run("grammar first", p, n, false, true) == 0);
    }

    // thinking budget: 30 words, then 3 forced ones
    {
        auto p = base;
        p.reasoning_budget_tokens = 30;
        p.reasoning_budget_start  = { 10 };
        p.reasoning_budget_end    = { { 11 } };
        p.reasoning_budget_forced = { 12, 13, 11 };
        const int64_t n_pre = tm.run("thinking budget", p, n, false, false, [&](common_sampler * smpl, int i) {
            if (i == 0) {
                common_sampler_accept(smpl, 10, true);
            }
        });
        assert(n_pre < n_all && n_pre >= n_all - 40);
        assert(tm.words != words);
    }

    // minimum length of a thinking block: until it has 30 words with text, the full list is needed and the end is held back
    {
        auto p = base;
        p.reasoning_min_tokens   = 30;
        p.reasoning_budget_start = { 10 };
        p.reasoning_budget_end   = { { 11 } };
        p.logit_bias_eog         = { { 12, -INFINITY } };
        const int64_t n_pre = tm.run("thinking minimum", p, n, false, false, [&](common_sampler * smpl, int i) {
            if (i == 0) {
                common_sampler_accept(smpl, 10, true);
            }
            llama_get_logits_ith(tm.ctx, -1)[11] = 100.0f;
            llama_get_logits_ith(tm.ctx, -1)[12] =  90.0f;
        });

        const auto end = std::find(tm.words.begin(), tm.words.end(), 11);
        const int  n_held = end - tm.words.begin();
        assert(n_held >= 30 && n_held < n);
        assert(std::find(tm.words.begin(), end, 12) == end);
        assert(30 == std::count_if(tm.words.begin(), end, [&](llama_token word) {
            return common_token_to_piece(tm.ctx, word, false).find_first_not_of(" \t\r\n") != std::string::npos;
        }));
        // the clone test samples some words twice, see above
        assert(n_pre == n_all - n_held - (n_held + 24)/50);
    }

    llama_init.reset();
    llama_backend_free();
    printf("OK\n");
    return 0;
}
