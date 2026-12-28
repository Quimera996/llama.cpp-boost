# Branch `qwen4`: Qwen4 35B-A3B on a 12 GB card

llama.cpp b13718 plus 20 commits. They make Qwen4 write faster when a part of its experts stays in RAM, above all in long chats. We measured only an RTX 4070 12 GB. Most new kernels are used on RTX 40 cards only (compute capability 8.9), other cards keep the original ones.

## Build

You need CMake, Ninja, a C++ compiler that your CUDA version supports, and CUDA.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j 8 --target llama-server llama-gguf-split
```

- `89` is the RTX 40 series. For another card use `native`.
- CUDA is not found: add `-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` (Arch) or `/usr/local/cuda/bin/nvcc` (NVIDIA's installer).
- nvcc rejects your compiler: install an older GCC and add `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15`.
- 16 GB of RAM are enough for about 10 jobs (`-j 10`), use fewer if the build runs out of memory.

We built on CachyOS with CUDA 13.5.1 and GCC 16.2, with these flags for a Zen 4 processor instead of the default (`GGML_NATIVE`): `-DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON`. The first 10 commits were also measured on Windows 11 with CUDA 12.9 and MSVC 2022. Not tested: other distributions, other processors, the build with `GGML_NATIVE`, AMD and Intel cards.

## Model

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ2_XXS`, about 22 GB in two parts. Merge them: loaded as two parts the model wrote garbage on our PC.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ2_XXS/*" --local-dir models
build/bin/llama-gguf-split --merge models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf models/qwen4.gguf
```

## Start (12 GB card, 16 GB of RAM, 450k context)

**This locks about 7 GB of RAM** (`-lm none` with the experts of 32 layers). Look at `free -m` first: when we tried it with a larger model file, the PC ran out of memory and the desktop closed. On our PC 5 GB of RAM and about 500 MiB of the card stayed free.

```bash
build/bin/llama-server -m models/qwen4.gguf --jinja -np 1 -c 450560 -ngl 99 -fa on --fit off \
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 2048 -t 1 -tb 6 --cache-ram 0 --ctx-checkpoints 8 \
  -ncmoe 32 --moe-cache-mib 2380 -lm none --lazy-mode on -ot per_layer_token_embd=CPU \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

- The card runs out of memory: lower `--moe-cache-mib` first, then `-c`.
- **Keep `--ctx-checkpoints 8` with 16 GB of RAM.** The server saves its state after each step so that it can go back. For Qwen4 with this context one checkpoint is 63 MiB, and llama.cpp keeps up to 32 of them: 2 GB. In long sessions with a coding agent that filled our RAM twice. With 8 the memory stayed flat. The price: after a change far back in the chat the server may have to read more of it again.
- Less RAM locked: `-lm mmap -ncmoe 40 --moe-cache-mib 5050 -ub 1024`. An earlier state of this branch wrote 130 tokens per second in a short chat, 120 at 35k and 113 at 100k with it.
- `-ctk q8_0 -ctv q8_0 -ncmoe 40 --moe-cache-mib 1500` keeps the chat memory more exact. It locks about 9 GB and wrote 120 tokens per second in a short chat, 119 at 35k and 88 at 430k.
- `--reasoning-min 32`: the model has to think for at least 32 tokens. Use it if the model repeats the same failed tool call.
- `-ot per_layer_token_embd=CPU --lazy-mode on` reads one large table from the disk on demand. Keep the file on an SSD.

What to expect on our PC: 128 to 132 tokens per second in a short chat, 125 at 100k tokens, 116 at 430k.

## Switches

`1` turns a change off, except where the table says something else. More in `docs/build.md` and `docs/moe-cache.md`.

| Variable | What it turns off |
|---|---|
| `GGML_CUDA_DISABLE_MOE_VEC_SMALL_K` | faster kernel for the experts of one token |
| `GGML_CUDA_DISABLE_MM_VEC_SMALL_K` | the same for other small matrices |
| `GGML_CUDA_DISABLE_IQ_SIGN_TABLE` | signs of the 2 and 3 bit weights from a table |
| `GGML_CUDA_DISABLE_CONVERT_HC` | 8-bit rows of the hyper-connections written only once |
| `GGML_CUDA_DISABLE_SCALE_SILU_FUSION` | SCALE and SILU in one kernel |
| `GGML_CUDA_DISABLE_SIGMOID_MUL_ADD_FUSION` | gate, product and sum of the shared expert in one kernel |
| `GGML_CUDA_DISABLE_OVERLAP_KEEP_GATE` | keeping that gate next to its sum while experts are copied |
| `GGML_CUDA_DISABLE_TOP_K_ROWS_WARP` | faster row lists of the sparse attention |
| `LLAMA_QSA_POOL_TABLES_DISABLE` | tables of the sparse attention computed on the card (also turns off the next one) |
| `LLAMA_QSA_POOL_VIEW_DISABLE` | keys of the sparse attention read in place, without a copy. Without this change the server needs more card memory: lower `--moe-cache-mib` to 1550 |
| `LLAMA_QSA_POOL_LIST_DISABLE` | list of the new blocks instead of a pass over the whole chat |
| `LLAMA_TOP_K_PRESELECT_DISABLE` | choosing the top-k tokens before the sampler chain |
| `LLAMA_SERVER_LAZY_WORKER_DISABLE` | waking the queue thread only when there is a task |
| `LLAMA_TOKENIZE_KNOWN_TEXTS_DISABLE` | tokenizing only the new part of a chat |
| `LLAMA_MOE_CACHE_STAGED=0` | expert lookup on the card when the experts are not locked in RAM. No effect with `-lm none` |

| Setting | Effect |
|---|---|
| `LLAMA_MOE_CACHE_SLOW_MS` | time for copying missing experts, per token, above which the CPU does the lookup (default 50) |
| `LLAMA_MOE_CACHE_CHECK=1` | checks the expert cache after every step, very slow |
| `GGML_CUDA_GRAPH_RETRY_MS` | pause after the card had no memory for a CUDA graph (default 60000) |
| `--reasoning-min N` | minimum length of a thinking block, off by default |

Two things have no switch: the shorter code for the signs of the 2 and 3 bit weights, and going on without CUDA graphs when the card is full instead of stopping.

## Measure it yourself

Save this as `speed.py`. It prints the timings of llama-server for four requests. Ignore the first one, the expert cache is still filling.

```python
import json, sys, urllib.request
text = open(sys.argv[1]).read() if len(sys.argv) > 1 else ""   # a long text file for a long chat
body = {"prompt": text + "\n\nExplain what a database index is.\n", "n_predict": 300, "ignore_eos": True, "cache_prompt": False, "seed": 1}
for _ in range(4):
    r = urllib.request.Request("http://127.0.0.1:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(r))["timings"]
    print(f"read {t['prompt_n']} at {t['prompt_per_second']:.0f} tok/s, wrote {t['predicted_n']} at {t['predicted_per_second']:.1f} tok/s")
```

Run it, stop the server, put switches in front of the start command (`GGML_CUDA_DISABLE_CONVERT_HC=1 build/bin/llama-server ...`) and run it again. Runs differ by 1 to 3 tokens per second, so repeat them. For the difference to the original, build llama.cpp b13718 with the same flags.

## Do the answers stay the same?

On the RTX 4070 yes: the changes are made to give the same bits, and the texts and next-token scores were the same with the changes on and off, in short chats and after 35k tokens. These can change the last digits or the text:

- another `-ub`, another K/V type or another card, as in the original
- `--reasoning-min`, on purpose
- a very slow disk without `-lm none`: after a copy that came too late, the server computes a part again in larger batches
