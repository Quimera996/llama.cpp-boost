// Texts that share their start with an earlier one (llama_vocab::impl::known_texts) must get the same tokens as without the
// earlier ones, and the known tokens must really be used: growing chats, edits at random places, several chats, Unicode,
// broken UTF-8, special tokens inside the text and cut in half, from several threads.
// A vocabulary with a special token that strips the spaces around it must not use them.

#include "../src/llama-vocab.h"

#include "common.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

#undef NDEBUG
#include <cassert>

static void set_disabled(bool disabled) {
#ifdef _WIN32
    _putenv_s("LLAMA_TOKENIZE_KNOWN_TEXTS_DISABLE", disabled ? "1" : "0");
#else
    setenv("LLAMA_TOKENIZE_KNOWN_TEXTS_DISABLE", disabled ? "1" : "0", 1);
#endif
}

struct text_gen {
    std::mt19937 rng;
    std::vector<std::string> special; // of the vocabulary

    text_gen(const llama_vocab * vocab, uint32_t seed) : rng(seed) {
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
            if (llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) {
                special.push_back(llama_vocab_get_text(vocab, id));
            }
        }
        assert(!special.empty());
    }

    const std::string & any_special() {
        return special[rng() % std::min<size_t>(special.size(), 40)];
    }

    std::string piece() {
        static const std::vector<std::string> words = {
            "the", " cache", " of", "\n", "\n\n", "  ", "    ", "\t", " \n", "return", " x", "_y", "0", "12345", "3.14", "'s", "'LL", "!!", "()", "{\n", "};\n",
            "<", "<|", "|>", ">", "</", "[", "]", "[PAD", "<|im_", "end|>", "<think", "é", "ü", "e\xCC\x81", "日本語", "漢", "العربية", "Привет", "👍", "👨‍👩‍👧", "\u00a0", "\u2028",
            "\r\n", "\r", "\"path\": \"src/a.cpp\"", "\\n", "http://a.b/c?d=e", "ﬁ", "\xEF\xBB\xBF",
        };
        const int kind = rng() % 40;
        if (kind == 0) {
            return any_special();
        }
        if (kind == 1) {
            // cut in half
            const std::string & s = any_special();
            const size_t i = rng() % s.size();
            return rng() % 2 ? s.substr(0, i) : s.substr(i);
        }
        if (kind == 2) {
            // any bytes, mostly no valid UTF-8, zeros included
            std::string s;
            for (int i = rng() % 4; i >= 0; --i) {
                s += (char) (rng() % 256);
            }
            return s;
        }
        return words[rng() % words.size()];
    }

    std::string text(int n) {
        std::string res;
        for (int i = 0; i < n; ++i) {
            res += piece();
        }
        return res;
    }

    std::string turn() {
        std::string res = "<|im_start|>assistant\n<think>\n" + text(rng() % 40) + "\n</think>\n\n";
        if (rng() % 2) {
            res += "<tool_call>\n<function=read>\n<parameter=path>\n" + text(3) + "\n</parameter>\n</function>\n</tool_call>";
        }
        return res + any_special() + "\n<|im_start|>user\n<tool_response>\n" + text(rng() % 200) + "\n</tool_response><|im_end|>\n";
    }
};

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special, bool disabled) {
    set_disabled(disabled);
    return common_tokenize(vocab, text, add_special, true);
}

static void test(const std::string & path, bool used) {
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());

    text_gen gen(vocab, 1);

    // several chats that take turns, more than are kept
    std::vector<std::string> chats(6);
    for (auto & chat : chats) {
        chat = "<|im_start|>system\n" + gen.text(1200) + "<|im_end|>\n";
    }

    size_t n_bytes = 0;
    for (int step = 0; step < 300; ++step) {
        std::string & chat = chats[gen.rng() % (step < 150 ? 2 : chats.size())];
        const int op = gen.rng() % 20;
        if (op == 0) {
            // an edit at any byte: other, more or fewer bytes
            const size_t pos = gen.rng() % chat.size();
            chat = chat.substr(0, pos) + gen.piece() + chat.substr(std::min(chat.size(), pos + gen.rng() % 20));
        } else if (op == 1) {
            chat.resize(chat.size() - gen.rng() % (chat.size()/2)); // any cut
        } else if (op == 2) {
            chat = chats[gen.rng() % chats.size()]; // a branch
        } else {
            chat += gen.turn();
        }
        if (chat.size() > 30000) {
            chat.resize(5000);
        }

        // the last lines of a request are not in the next one
        const std::string text = chat + (op % 3 == 0 ? "" : op % 3 == 1 ? "<|im_start|>assistant\n<think>\n" : gen.any_special().substr(0, 5));
        const bool add_special = gen.rng() % 10 != 0;
        assert(tokenize(vocab, text, add_special, false) == tokenize(vocab, text, add_special, true));
        n_bytes += text.size();
    }

    const size_t n_reused = vocab->tokenize_reused();
    printf("%-34s 300 texts with the same tokens, %5.1f%% of the bytes known\n", path.substr(path.find_last_of('/') + 1).c_str(), 100.0*n_reused/n_bytes);
    assert(used ? n_reused > n_bytes/2 : n_reused == 0);

    // not for text with unparsed special tokens
    set_disabled(false);
    common_tokenize(vocab, chats[0], true, false);
    common_tokenize(vocab, chats[0], true, false);
    assert(vocab->tokenize_reused() == n_reused);

    if (!used) {
        return;
    }

    // requests from several threads
    std::vector<std::vector<std::string>> texts(4);
    std::vector<std::vector<std::vector<llama_token>>> expected(4);
    for (size_t t = 0; t < texts.size(); ++t) {
        std::string chat = chats[t % 2];
        for (int i = 0; i < 20; ++i) {
            chat += gen.turn();
            texts[t].push_back(chat);
            expected[t].push_back(tokenize(vocab, chat, true, true));
        }
    }
    set_disabled(false);
    std::atomic<int> n_failed = 0;
    std::vector<std::thread> threads;
    for (size_t t = 0; t < texts.size(); ++t) {
        threads.emplace_back([&, t]() {
            for (size_t i = 0; i < texts[t].size(); ++i) {
                n_failed += common_tokenize(vocab, texts[t][i], true, true) != expected[t][i];
            }
        });
    }
    for (auto & thread : threads) {
        thread.join();
    }
    assert(n_failed == 0);
    assert(vocab->tokenize_reused() > n_reused);
}

// a BPE vocabulary with a [MASK] token that strips the spaces before it: the attribute comes from the name of the model
static void write_strip_vocab(const std::string & path_src, const std::string & path_dst) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context_ptr gguf(gguf_init_from_file(path_src.c_str(), params));
    assert(gguf);

    const int64_t key = gguf_find_key(gguf.get(), "tokenizer.ggml.tokens");
    assert(key >= 0);
    std::vector<std::string> tokens;
    for (size_t i = 0; i < gguf_get_arr_n(gguf.get(), key); ++i) {
        tokens.push_back(gguf_get_arr_str(gguf.get(), key, i));
    }
    const auto unused = std::find(tokens.begin(), tokens.end(), "[PAD151646]");
    assert(unused != tokens.end());
    *unused = "[MASK]";

    std::vector<const char *> data;
    for (const auto & token : tokens) {
        data.push_back(token.c_str());
    }
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", data.data(), data.size());
    gguf_set_val_str(gguf.get(), "general.name", "modern-bert");
    assert(gguf_write_to_file(gguf.get(), path_dst.c_str(), true));
}

static void test_strip(const std::string & path_src) {
    const std::string path = "test-tokenizer-known-texts-strip.gguf";
    write_strip_vocab(path_src, path);
    {
        llama_model_params params = llama_model_default_params();
        params.vocab_only = true;
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
        assert(model);
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        // the spaces belong to the token, so the tokens before it depend on it
        assert(common_tokenize(vocab, "x  [MASK]", false, true) == common_tokenize(vocab, "x[MASK]", false, true));
        assert(common_tokenize(vocab, "x  <|im_end|>", false, true) != common_tokenize(vocab, "x<|im_end|>", false, true));
    }
    test(path, false);
    std::remove(path.c_str());
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s DIR (with the ggml-vocab-*.gguf files)\n", argv[0]);
        return 1;
    }

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    const std::string prefix = std::string(argv[1]) + "/ggml-vocab-";
    test(prefix + "qwen35.gguf",         true);
    test(prefix + "qwen2.gguf",          true);
    test(prefix + "llama-bpe.gguf",      true); // adds BOS
    test(prefix + "deepseek-coder.gguf", true); // special tokens that are single letters
    test(prefix + "gemma-4.gguf",        true);
    test(prefix + "falcon.gguf",         false); // special tokens that can overlap
    test(prefix + "gpt-neox.gguf",       false); // special tokens of spaces
    test(prefix + "phi-3.gguf",          false); // no BPE, strips spaces
    test(prefix + "llama-spm.gguf",      false);
    test_strip(prefix + "qwen2.gguf");

    llama_backend_free();
    printf("OK\n");
    return 0;
}
