// Host-only bounds for draft-mtp's first decode: deferred catch-up plus one
// anchor per drafting sequence must fit in llama_n_batch(ctx_dft). Also which drafters read the prompt.
#include "common.h"
#include "speculative.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>

int main() {
    // full-prefill boundary: n_max=31, n_batch=32, one 32-token prompt stash
    assert(common_speculative_mtp_first_decode_fits(32, 31, 1));
    assert(!common_speculative_mtp_first_decode_fits(32, 32, 1));

    // two sequences, combined catch-up plus two anchors
    assert(common_speculative_mtp_first_decode_fits(32, 15 + 15, 2));
    assert(!common_speculative_mtp_first_decode_fits(32, 16 + 16, 2));

    assert(!common_speculative_mtp_first_decode_fits(0, 0, 0));
    assert(!common_speculative_mtp_first_decode_fits(32, -1, 1));

    // the server copies the text of the chat for every draft only if a drafter reads it: n-gram drafters do
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE };
    common_speculative * spec = common_speculative_init(params, 1);
    assert(spec != nullptr);
    assert(common_speculative_need_prompt(spec));
    common_speculative_free(spec);
    assert(!common_speculative_need_prompt(nullptr));

    printf("ok\n");
    return 0;
}
