# Branch `inkling`: Inkling 2 Mini on a 12 GB card

Unsloth's llama.cpp b12858-mix plus 19 commits. They make Inkling 2 write faster, for one user with one long chat. With about 295k tokens of context the whole model is on the card. We measured only an RTX 4070 12 GB.

## Build

You need CMake, Ninja, a C++ compiler that your CUDA version supports, and CUDA.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j 8 --target llama-server
```

- `89` is the RTX 40 series. For another card use `native`.
- CUDA is not found: add `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` (Arch) or `/usr/local/cuda/bin/nvcc` (NVIDIA's installer).
- nvcc rejects your compiler: install an older GCC and add `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`.
- 16 GB of RAM are enough for about 10 jobs (`-j 10`), use fewer if the build runs out of memory.

We built on CachyOS with CUDA 13.5.1 and GCC 16.2, with these flags for a Zen 4 processor instead of the default (`GGML_NATIVE`): `-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON`. All commits but the last were also measured on Windows 11 with CUDA 12.9 and MSVC 2022. Not tested: other distributions, other processors, the build with `GGML_NATIVE`, other cards.

## Model

[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), the file `Inkling-2-Mini-UD-Q2_K_XL.gguf`.

```bash
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q2_K_XL.gguf --local-dir models
```

## Start (12 GB card, 16 GB of RAM, 295k context)

```bash
build/bin/llama-server -m models/Inkling-2-Mini-UD-Q2_K_XL.gguf --jinja -np 1 -c 294912 -ngl 99 -fa on --fit off \
  -ctk q4_0 -ctv q4_0 -ub 256 -t 6 --cache-ram 2048 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 \
  --reasoning-budget 16384 --reasoning-budget-per-reply --reasoning-budget-message "Enough thinking, act now."
```

- **Keep `-np 1`.** With more slots the fast path for long chats is off, and the server logs a warning.
- Nothing is locked in RAM. `--cache-ram 2048` keeps earlier chats in up to 2 GB of RAM (we use 4096, the default is 8192), `0` turns it off.
- Leave about 300 MiB of the card free (`nvidia-smi`). On Linux the server stops when the card is full, and a browser or a game also takes card memory. If it is too tight, lower `-c`.
- The last line stops endless thinking after 16,384 tokens. It is our choice and has nothing to do with speed.
- `-ub 512` reads faster and needs about 100 MiB more on the card.

For about 500k tokens, six of the 24 layers can keep their experts in RAM: `-c 499712 -ub 512 --cache-ram 0 -lm none -ot 'blk\.(18|19|20|21|22|23)\.ffn_.*_exps=CPU'`. **`-lm none` locks these experts in RAM**, so look at `free -m` before and after. This wrote about 68 tokens per second at 46k tokens on our PC.

What to expect on our PC: 103 to 108 tokens per second in a short chat, 89 at 46k tokens, 78 at 100k, 64 at 200k. The original wrote 87 to 88, 73, 61 and 46 on the same system. It reads long chats a little faster: 764 instead of 741 tokens per second between 100k and 200k. Our card is overclocked. An earlier state of this branch wrote 92 instead of 102 tokens per second in a short chat without the overclock.

## Switches

`1` turns a change off, except where the table says something else. Details are in `docs/inkling.md`.

| Variable | What it turns off | Same bits |
|---|---|---|
| `LLAMA_MERGED_CTRL_DISABLE` | the small loop control matrices as one product | the same answers, bits not compared |
| `GGML_CUDA_DISABLE_LOOP_CTRL_FUSION` | the loop controller in two kernels | **no** |
| `LLAMA_STACKED_ATTN_DISABLE` | several attention projections as one product | yes on RTX 40 |
| `GGML_CUDA_DISABLE_REL_BIAS_FUSION` | the relative-position bias in one kernel | **no** |
| `LLAMA_INKLING_DENSE_COPY_MAX_MIB=100000` | small batches in long chats without a copy of the chat memory. The copy can fill the card | **no** |
| `LLAMA_INKLING_BANDED_BIAS_TF32` | the exact bias product in long chats | **no** |
| `LLAMA_INKLING_BANDED_Q4_MIN_KV=-1` | the other attention kernel from 32,768 tokens on | **no** |
| `GGML_CUDA_BANDED_VEC_BLOCKS_PER_SM=2` | the grid of that kernel fitted to the card | **no** |
| `LLAMA_KV_QPOS_DISABLE` | masks and distances worked out on the card | **no** |
| `GGML_CUDA_DISABLE_MOE_VEC_SMALL_K` (any value, also `0`) | the faster kernel for the experts | yes |
| `GGML_CUDA_DISABLE_MOE_SCALE_FOLD` | the scale of an expert inside that kernel | yes |
| `GGML_CUDA_DISABLE_KV_STORE_FUSION` | Q, K and V prepared and stored in one kernel | yes on RTX 40 |
| `LLAMA_MERGED_LOOP_MSG_DISABLE` | the loop messages computed once per pass | **no** |
| `LLAMA_DEPTH_MIX_REUSE_DISABLE` | shared depth mixes. Set it together with the one above for the old graph | **no** |
| `GGML_CUDA_DISABLE_INKLING2_MIX_FUSION` | the depth mixes in one kernel | **no** |
| `LLAMA_SAMPLER_DISABLE_VEC_DIST` (any value, also `0`) | vector code in the sampler. Only built with MSVC, no effect on Linux | yes |

| Setting | Effect |
|---|---|
| `GGML_CUDA_GRAPH_RETRY_MS` | pause after the card had no memory for a CUDA graph (default 60000) |
| `--reasoning-budget-per-reply` | one thinking budget for the whole reply, off by default |
| `--slot-restore FILE` | loads a saved chat when the model is loaded, off by default |

Three things have no switch: the shorter code for the signs of the IQ2 weights, a fix for a write past the end of a result, and going on without CUDA graphs when the card is full instead of stopping.

## Measure it yourself

Save this as `speed.py`. It prints the timings of llama-server for four requests.

```python
import json, sys, urllib.request
text = open(sys.argv[1]).read() if len(sys.argv) > 1 else ""   # a long text file for a long chat
body = {"prompt": text + "\n\nExplain what a database index is.\n", "n_predict": 300, "ignore_eos": True, "cache_prompt": False, "seed": 1}
for _ in range(4):
    r = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r))["timings"]
    print(f"read {t['prompt_n']} at {t['prompt_per_second']:.0f} tok/s, wrote {t['predicted_n']} at {t['predicted_per_second']:.1f} tok/s")
```

Run it, stop the server, put switches in front of the start command (`LLAMA_STACKED_ATTN_DISABLE=1 build/bin/llama-server ...`) and run it again. For the difference to the original, build Unsloth's b12858-mix with the same flags. Set `LLAMA_INKLING_DENSE_NMAX=1` for it in long chats, or it can run out of card memory.

## Do the answers stay the same?

Not to the last digit. The changes marked **no** add the same numbers in another order or with another precision, so a text can differ after a while.

We compared the next-token probabilities of the original and of this branch (without commits 16 to 19, which gave the same scores with the change on and off) on real text, one token at a time, with the model from above. As a yardstick we compared the original with itself, with `-ub 512` instead of 256:

| Tokens before | Original against itself | Original against this branch |
|---:|---:|---:|
| 300 | KL 0.0069 | KL 0.0063 |
| 34,000 | KL 0.0165 | KL 0.0163 |

Both predicted the text equally well within the error of the test.
